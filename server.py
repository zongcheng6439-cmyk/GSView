#!/usr/bin/env python3
"""GSView server: list 3DGS PLY files and stream them to the browser viewer.

用途: 提供静态网页 (static/) 和两个接口:
  GET /api/list                      -> 允许目录下的 3DGS PLY 列表 (只列含高斯属性的 PLY, 按训练 run 分组,
                                        带 step / 高斯数 / SH 阶数; LiDAR 点云和 mesh 不列出)
  GET /api/splat?path=..&max=..&sample=importance|random&min_opacity=..
                                     -> 打包好的高斯数据 (二进制, 格式见 pack_splats);
                                        max=0 或不传表示不限制数量, 全部返回 (能否放进显存由前端检查)
  只读; path 必须位于 --roots 指定的目录之内, 否则 403.
输入: 标准 3DGS PLY (x,y,z, f_dc_0..2, f_rest_*, opacity(logit), scale_0..2(log), rot_0..3(wxyz));
      颜色用 SH0 + SH1 (SH1 在浏览器 shader 里按视角求值, 与 gsplat 一致), 更高阶忽略.
输出: HTTP 服务, 默认 0.0.0.0:8890.
运行 (服务器1 宿主机, 需 Python>=3.8 + numpy; 不占 GPU):
  /usr/local/bin/python3 /home/lizongcheng/3dGS/code/GSView/server.py \
      --roots /home/lizongcheng/3dGS/output /home/lizongcheng/3dGS/data/parking --port 8890
  Mac 上访问 (经服务器3 跳板转发端口), 然后浏览器打开 http://localhost:8890 :
  ssh -N -L 8890:localhost:8890 -J byd_parking_deploy@172.21.41.21:8022 -p 8022 lizongcheng@172.21.41.185
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import time
from functools import lru_cache
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

SH_C0 = 0.28209479177387814
PLY_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
    "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
}
REQUIRED = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def read_header(path: Path):
    """Parse a PLY header; return (format, [(element, count)], vertex props, data offset)."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("not a PLY file")
        fmt, elements, props = None, [], []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("unterminated PLY header")
            tok = line.decode("ascii", "replace").split()
            if not tok or tok[0] in ("comment", "obj_info"):
                continue
            if tok[0] == "end_header":
                break
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                elements.append((tok[1], int(tok[2])))
            elif tok[0] == "property" and elements and elements[-1][0] == "vertex":
                if tok[1] == "list":
                    raise ValueError("list properties in vertex element are not supported")
                props.append((tok[2], "<" + PLY_TYPES[tok[1]]))
        return fmt, elements, props, f.tell()


def read_gaussian_ply(path: Path) -> np.ndarray:
    """Memory-map the vertex element of a binary little-endian 3DGS PLY."""
    fmt, elements, props, offset = read_header(path)
    if fmt != "binary_little_endian":
        raise ValueError(f"only binary_little_endian PLY is supported, got {fmt}")
    if not elements or elements[0][0] != "vertex":
        raise ValueError("vertex must be the first PLY element")
    missing = [n for n in REQUIRED if n not in dict(props)]
    if missing:
        raise ValueError(f"not a 3DGS PLY, missing properties: {missing}")
    return np.memmap(path, dtype=np.dtype(props), mode="r", offset=offset, shape=(elements[0][1],))


@lru_cache(maxsize=4096)
def gaussian_info(path: str, mtime: float):
    """Header-only check used by /api/list; None for plain point clouds / meshes."""
    del mtime  # cache key only
    try:
        fmt, elements, props, _ = read_header(Path(path))
    except (OSError, ValueError, KeyError):
        return None
    names = {n for n, _ in props}
    if fmt != "binary_little_endian" or not elements or elements[0][0] != "vertex" or not set(REQUIRED) <= names:
        return None
    rest = sum(1 for n in names if n.startswith("f_rest_"))
    return {"count": elements[0][1], "sh_degree": int(round(math.sqrt(rest // 3 + 1))) - 1}


def describe(path: Path, root: Path) -> dict:
    """Group checkpoints by training run so the UI can show short, unambiguous names.

    .../<run>/ply/gsplat_point_cloud_29999.ply      -> group <run>, step 29999
    .../<run>/point_cloud/iteration_60000/*.ply     -> group <run>, step 60000
    anything else                                   -> group = parent directory, step None
    """
    parent = path.parent
    step = None
    m = re.search(r"(\d+)$", path.stem)
    if parent.name == "ply" and m:
        run, step = parent.parent, int(m.group(1))
    elif parent.name.startswith("iteration_") and parent.parent.name == "point_cloud":
        run, step = parent.parent.parent, int(parent.name.split("_")[1])
    else:
        run = parent
    rel = run.relative_to(root)
    group = f"{root.name}/{rel}" if str(rel) != "." else root.name
    return {"group": group, "name": path.name, "step": step}


def pack_splats(v: np.ndarray, max_count: int, sample: str, min_opacity: float, seed: int = 0,
                *, float_color: bool = False, capacity=None) -> bytes:
    """Return b'GSV1' + u32 header_len + JSON header + float32 data.

    max_count <= 0 keeps every splat that passes min_opacity.
    Data layout per splat (little endian): position xyz (3 f32), covariance
    c00 c01 c02 c11 c12 c22 (6 f32), rgba (4 u8, packed as one u32), then for
    PLYs with SH degree >= 1 the SH1 coefficients ordered [k1 rgb, k2 rgb, k3 rgb]
    (9 f32; PLY f_rest is channel-major, f_rest_{c*K+k}). stride_floats is 10 or 19.
    With color=float, SH1 replaces packed rgba with four floats (alpha, unclipped
    base r,g,b), stride 22. SH0 and clients without the option stay unchanged.
    """
    n_rest = sum(1 for n in v.dtype.names if n.startswith("f_rest_"))
    if n_rest % 3:
        raise ValueError(f"f_rest count must be a multiple of 3, got {n_rest}")
    K = n_rest // 3
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float32)))
    keep = np.flatnonzero(opacity >= min_opacity)
    if capacity is not None:
        limit = capacity[int(K >= 3)]
        if (min(len(keep), max_count) if max_count else len(keep)) > limit:
            raise ValueError(f"超过本机 GPU 纹理上限 {limit:,}，请减小最多高斯")
    if 0 < max_count < len(keep):
        if sample == "random":
            keep = np.sort(np.random.default_rng(seed).choice(keep, max_count, replace=False))
        else:  # importance: opacity * largest axis, keeps visually dominant splats
            scale_max = np.max(np.stack([np.asarray(v[f"scale_{i}"], np.float32)[keep] for i in range(3)]), 0)
            score = opacity[keep] * np.exp(scale_max)
            keep = np.sort(keep[np.argpartition(-score, max_count - 1)[:max_count]])
    sub = v if len(keep) == len(v) else v[keep]
    pos = np.stack([sub["x"], sub["y"], sub["z"]], 1).astype(np.float32)
    s = np.exp(np.stack([sub[f"scale_{i}"] for i in range(3)], 1).astype(np.float32))
    q = np.stack([sub[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1).reshape(-1, 3, 3)
    M = R * s[:, None, :]
    cov = M @ M.transpose(0, 2, 1)
    cov6 = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]].astype(np.float32)
    del R, M, cov, w, x, y, z, q, s
    finite = np.isfinite(pos).all(1) & np.isfinite(cov6).all(1)
    if not finite.all():
        pos, cov6, keep, sub = pos[finite], cov6[finite], keep[finite], sub[finite]
    if len(pos) == 0:
        raise ValueError("no splats left after filtering")
    stride = (22 if float_color else 19) if K >= 3 else 10
    data = np.empty((len(pos), stride), np.float32)
    data[:, :3], data[:, 3:9] = pos, cov6
    if stride == 22:
        data[:, 9] = opacity[keep]
        for c in range(3):
            data[:, 10 + c] = 0.5 + SH_C0 * sub[f"f_dc_{c}"]
    else:
        rgba = data.view(np.uint8)[:, 36:40]
        for c in range(3):
            rgba[:, c] = np.clip(0.5 + SH_C0 * sub[f"f_dc_{c}"], 0, 1) * 255 + 0.5
        rgba[:, 3] = opacity[keep] * 255 + 0.5
    if K >= 3:
        for k in range(3):
            for c in range(3):
                data[:, stride - 9 + 3 * k + c] = sub[f"f_rest_{c * K + k}"]
    lo, hi = np.percentile(pos, 1, 0), np.percentile(pos, 99, 0)
    header = json.dumps({
        "count": int(len(pos)), "total": int(len(v)), "stride_floats": stride,
        "bbox_min": lo.tolist(), "bbox_max": hi.tolist(),
        "center": np.median(pos, 0).tolist(), "sample": sample, "min_opacity": min_opacity,
    }).encode()
    header += b" " * (-len(header) % 4)
    return b"".join((b"GSV1", struct.pack("<I", len(header)), header, memoryview(data)))


class Handler(SimpleHTTPRequestHandler):
    roots: list = []

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send(self, status, body: bytes, ctype: str):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, msg):
        self._send(status, json.dumps({"error": msg}).encode(), "application/json")

    def _allowed(self, raw: str) -> Path | None:
        path = Path(raw).resolve()
        if path.suffix.lower() != ".ply" or not path.is_file():
            return None
        return path if any(path.is_relative_to(r) for r in self.roots) else None

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/list":
            files = []
            for root in self.roots:
                for dirpath, dirnames, names in os.walk(root):
                    dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                    for n in names:
                        if not n.lower().endswith(".ply"):
                            continue
                        p = Path(dirpath) / n
                        st = p.stat()
                        info = gaussian_info(str(p), st.st_mtime)
                        if info is None:  # LiDAR clouds, meshes, anchors: not Gaussians
                            continue
                        files.append({"path": str(p), "size": st.st_size, "mtime": st.st_mtime,
                                      **info, **describe(p, root)})
            files.sort(key=lambda f: (f["group"], f["step"] if f["step"] is not None else -1))
            return self._send(HTTPStatus.OK, json.dumps({"roots": [str(r) for r in self.roots], "files": files}).encode(),
                              "application/json")
        if url.path == "/api/splat":
            q = parse_qs(url.query)
            path = self._allowed(q.get("path", [""])[0])
            if path is None:
                return self._error(HTTPStatus.FORBIDDEN, "path must be an existing .ply inside --roots")
            try:
                max_count = int(q.get("max", ["0"])[0] or 0)
                min_opacity = float(q.get("min_opacity", ["0.0"])[0])
                sample = q.get("sample", ["importance"])[0]
                if max_count < 0 or not (0 <= min_opacity < 1) or sample not in ("importance", "random"):
                    raise ValueError("max >= 0 (0 = all), min_opacity in [0, 1), sample in {importance, random}")
                t0 = time.time()
                capacity = None
                if "capacity" in q:
                    capacity = tuple(map(int, q["capacity"][0].split(",")))
                    if len(capacity) != 2 or min(capacity) <= 0:
                        raise ValueError("invalid texture capacity")
                body = pack_splats(read_gaussian_ply(path), max_count, sample, min_opacity,
                                   float_color=q.get("color") == ["float"], capacity=capacity)
                self.log_message("packed %s in %.1fs (%.0f MB)", path.name, time.time() - t0, len(body) / 1e6)
            except ValueError as e:
                return self._error(HTTPStatus.BAD_REQUEST, str(e))
            return self._send(HTTPStatus.OK, body, "application/octet-stream")
        if url.path.startswith("/api/"):
            return self._error(HTTPStatus.NOT_FOUND, "unknown endpoint")
        return super().do_GET()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, type=Path, help="directories whose .ply files may be served")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8890)
    args = ap.parse_args()
    roots = [r.resolve() for r in args.roots]
    for r in roots:
        if not r.is_dir():
            raise SystemExit(f"root is not a directory: {r}")
    Handler.roots = roots
    static = Path(__file__).resolve().parent / "static"
    handler = lambda *a, **k: Handler(*a, directory=str(static), **k)  # noqa: E731
    print(f"GSView on http://{args.host}:{args.port}  roots={[str(r) for r in roots]}", flush=True)
    ThreadingHTTPServer((args.host, args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
