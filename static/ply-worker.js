// ---- local PLY: read a 3DGS PLY from this computer in the browser, same filtering/packing as server.py ----
const PLY_TYPES = {
  char: "Int8", uchar: "Uint8", short: "Int16", ushort: "Uint16", int: "Int32", uint: "Uint32",
  float: "Float32", double: "Float64", int8: "Int8", uint8: "Uint8", int16: "Int16", uint16: "Uint16",
  int32: "Int32", uint32: "Uint32", float32: "Float32", float64: "Float64",
};
const PLY_SIZES = { Int8: 1, Uint8: 1, Int16: 2, Uint16: 2, Int32: 4, Uint32: 4, Float32: 4, Float64: 8 };
const REQUIRED = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
  "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
const SH_C0 = 0.28209479177387814;

async function readPlyHeader(file) {
  const text = new TextDecoder("latin1").decode(await file.slice(0, 1 << 16).arrayBuffer()); // 1 char per byte
  const end = text.indexOf("end_header");
  if (!text.startsWith("ply") || end < 0) throw new Error("不是 PLY 文件 (或文件头超过 64 KB)");
  let fmt = null, stride = 0;
  const elements = [], props = {};
  for (const line of text.slice(0, end).split(/\r?\n/)) {
    const tok = line.trim().split(/\s+/);
    if (tok[0] === "format") fmt = tok[1];
    else if (tok[0] === "element") elements.push([tok[1], +tok[2]]);
    else if (tok[0] === "property" && elements.length && elements.at(-1)[0] === "vertex") {
      if (tok[1] === "list") throw new Error("vertex 里的 list 属性不支持");
      const type = PLY_TYPES[tok[1]];
      if (!type) throw new Error("未知 PLY 属性类型 " + tok[1]);
      props[tok[2]] = { type, off: stride };
      stride += PLY_SIZES[type];
    }
  }
  if (fmt !== "binary_little_endian") throw new Error("只支持 binary_little_endian PLY, 这个是 " + fmt);
  if (!elements.length || elements[0][0] !== "vertex") throw new Error("PLY 的第一个 element 必须是 vertex");
  const missing = REQUIRED.filter((n) => !(n in props));
  if (missing.length) throw new Error("不是 3DGS PLY, 缺少属性: " + missing.join(", "));
  const nRest = Object.keys(props).filter((n) => n.startsWith("f_rest_")).length;
  if (nRest % 3) throw new Error("f_rest 属性数不是 3 的倍数: " + nRest);
  return { count: elements[0][1], props, stride, K: nRest / 3, offset: text.indexOf("\n", end) + 1 };
}

// Worker termination cancels both reads and synchronous CPU work.
async function scanRows(file, h, fn) {
  const rowsPerChunk = Math.max(1, Math.floor((4 << 20) / h.stride));
  for (let i0 = 0; i0 < h.count; i0 += rowsPerChunk) {
    const n = Math.min(rowsPerChunk, h.count - i0), start = h.offset + i0 * h.stride;
    const dv = new DataView(await file.slice(start, start + n * h.stride).arrayBuffer());
    if (dv.byteLength < n * h.stride) throw new Error("PLY 文件不完整");
    for (let r = 0; r < n; r++) fn(dv, r * h.stride, i0 + r);
  }
}

async function readLocalPly({ file, maxCount, sample, minOpacity, capacity }) {
  const h = await readPlyHeader(file);
  if (!Number.isSafeInteger(h.count) || h.count < 0 || !h.offset || h.offset + h.count * h.stride > file.size)
    throw new Error("PLY 文件不完整");
  const limit = h.K >= 3 ? capacity.sh1 : capacity.sh0;
  const checkSize = (n) => {
    if ((maxCount ? Math.min(maxCount, n) : n) > limit)
      throw new Error(`超过本机 GPU 纹理上限 ${limit.toLocaleString()}，请减小最多高斯`);
  };
  if (!minOpacity) checkSize(h.count);
  const g = {};
  for (const name of REQUIRED) {
    const { type, off } = h.props[name], getter = DataView.prototype["get" + type];
    g[name] = (dv, b) => getter.call(dv, b + off, true);
  }
  // pass 1: opacity (and importance score) of every splat, then pick which ones to keep
  const reduce = maxCount > 0 && maxCount < h.count;
  const score = reduce && sample === "importance" ? new Float32Array(h.count) : null;
  let keep = null;
  if (reduce || minOpacity > 0) {
    keep = new Uint32Array(h.count);
    let k = 0;
    await scanRows(file, h, (dv, b, i) => {
      const o = Math.fround(1 / (1 + Math.exp(-g.opacity(dv, b))));
      if (o >= minOpacity) keep[k++] = i;
      if (score) score[i] = o * Math.exp(Math.max(g.scale_0(dv, b), g.scale_1(dv, b), g.scale_2(dv, b)));
    });
    keep = keep.subarray(0, k);
    checkSize(k);
  }
  const k = keep ? keep.length : h.count;
  if (maxCount > 0 && k > maxCount) { // maxCount 0 = keep all
    if (sample === "random") { // partial Fisher-Yates
      let seed = 0;
      for (let i = 0; i < maxCount; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const j = i + Math.floor(seed / 4294967296 * (k - i));
        const t = keep[i]; keep[i] = keep[j]; keep[j] = t;
      }
      keep = keep.subarray(0, maxCount).sort();
    } else { // importance: opacity * largest axis, keeps visually dominant splats
      const thr = Float32Array.from(keep, (i) => score[i]).sort()[k - maxCount];
      let above = 0;
      for (const i of keep) if (score[i] > thr) above++;
      let ties = maxCount - above, m = 0;
      for (const i of keep) if (score[i] > thr || (score[i] === thr && ties-- > 0)) keep[m++] = i;
      keep = keep.subarray(0, m);
    }
  }
  // SH1 getters in output order [k1 rgb, k2 rgb, k3 rgb]; PLY f_rest is channel-major f_rest_{c*K+k}
  const S = h.K >= 3 ? 22 : 10, sh1 = [];
  if (S === 22)
    for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) {
      const { type, off } = h.props[`f_rest_${c * h.K + k}`], getter = DataView.prototype["get" + type];
      sh1.push((dv, b) => getter.call(dv, b + off, true));
    }
  // pass 2: position, covariance R S S^T R^T, packed rgba and SH1 of the kept splats
  const out = new Float32Array((keep ? keep.length : h.count) * S), u = new Uint32Array(out.buffer);
  let n = 0, cursor = 0;
  await scanRows(file, h, (dv, b, i) => {
    if (keep && keep[cursor] !== i) return;
    cursor++;
    const s0 = Math.exp(g.scale_0(dv, b)), s1 = Math.exp(g.scale_1(dv, b)), s2 = Math.exp(g.scale_2(dv, b));
    let w = g.rot_0(dv, b), x = g.rot_1(dv, b), y = g.rot_2(dv, b), z = g.rot_3(dv, b);
    const ql = Math.max(Math.hypot(w, x, y, z), 1e-12);
    w /= ql; x /= ql; y /= ql; z /= ql;
    const M = [ // R * diag(s)
      (1 - 2 * (y * y + z * z)) * s0, 2 * (x * y - w * z) * s1, 2 * (x * z + w * y) * s2,
      2 * (x * y + w * z) * s0, (1 - 2 * (x * x + z * z)) * s1, 2 * (y * z - w * x) * s2,
      2 * (x * z - w * y) * s0, 2 * (y * z + w * x) * s1, (1 - 2 * (x * x + y * y)) * s2,
    ];
    const c = (r, q) => M[3 * r] * M[3 * q] + M[3 * r + 1] * M[3 * q + 1] + M[3 * r + 2] * M[3 * q + 2];
    const row = [g.x(dv, b), g.y(dv, b), g.z(dv, b), c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)];
    if (!row.every(Number.isFinite)) return;
    out.set(row, n * S);
    const ch = (v) => Math.round(Math.min(1, Math.max(0, v)) * 255);
    const alpha = 1 / (1 + Math.exp(-g.opacity(dv, b)));
    const r = 0.5 + SH_C0 * g.f_dc_0(dv, b), green = 0.5 + SH_C0 * g.f_dc_1(dv, b), blue = 0.5 + SH_C0 * g.f_dc_2(dv, b);
    if (S === 10) u[n * S + 9] = ch(r) | (ch(green) << 8) | (ch(blue) << 16) | (ch(alpha) << 24);
    else {
      out.set([alpha, r, green, blue], n * S + 9);
      for (let j = 0; j < sh1.length; j++) out[n * S + 13 + j] = sh1[j](dv, b);
    }
    n++;
  });
  if (!n) throw new Error("过滤后没有剩下高斯");
  // view center = per-axis median of (at most ~200k) kept positions, like server.py
  const step = Math.max(1, Math.floor(n / 200000)), center = [];
  for (let a = 0; a < 3; a++) {
    const v = new Float32Array(Math.ceil(n / step));
    for (let i = 0, j = 0; i < n; i += step) v[j++] = out[i * S + a];
    center.push(v.sort()[v.length >> 1]);
  }
  return { data: out.subarray(0, n * S), meta: { count: n, total: h.count, stride_floats: S, center } };
}

self.onmessage = async ({ data }) => {
  try {
    const result = await readLocalPly(data);
    self.postMessage(result, [result.data.buffer]);
  } catch (e) {
    self.postMessage({ error: e.message, name: e.name });
  }
};
