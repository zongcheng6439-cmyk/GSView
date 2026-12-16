/*
 * GSView 主程序 (ES module), 由 index.html 加载; 数据来自 server.py 的 /api/list 与 /api/splat,
 * 或者用户在浏览器里选中/拖入的本机 PLY (readLocalPly, 在浏览器内解析, 不经过服务器).
 * 三种显示: 0 点云 (高斯中心, 深度测试) / 1 椭球 (2σ 实心椭圆+明暗, 按深度混合) / 2 渲染 (标准 3DGS splatting).
 * 相机为 OpenCV 约定 (x 右, y 下, z 前); 键盘 WASD+QE 平移, IJKL 旋转; 排序在 sort-worker.js.
 */
const $ = (id) => document.getElementById(id);
const canvas = $("gl");
const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true });
if (!gl) throw new Error("WebGL2 is not available in this browser");
const maxSide = gl.getParameter(gl.MAX_TEXTURE_SIZE);
const TEX_W = maxSide - maxSide % 6; // whole splats per row, 3 or 6 texels each
const capacity = { sh0: TEX_W / 3 * maxSide, sh1: TEX_W / 6 * maxSide };

const VS = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D u_tex; uniform mat4 u_view, u_proj;
uniform vec2 u_focal, u_viewport; uniform float u_scale, u_pointSize, u_minAlpha; uniform int u_mode;
uniform uint u_tps; uniform vec3 u_campos;
in vec2 a_pos; in uint a_index;
out vec4 v_color; out vec2 v_pos;
ivec2 texel(uint i) { return ivec2(int(i % ${TEX_W}u), int(i / ${TEX_W}u)); }
void main() {
  uint b = a_index * u_tps;
  uvec4 t0 = texelFetch(u_tex, texel(b), 0);
  vec3 center = uintBitsToFloat(t0.xyz);
  vec4 cam = u_view * vec4(center, 1.0);
  vec4 clip = u_proj * cam;
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
  gl_PointSize = u_pointSize;
  v_pos = vec2(0.0);
  v_color = vec4(0.0);
  if (cam.z < 0.05) return;
  if (u_mode == 0 && any(greaterThan(abs(clip.xy), vec2(clip.w)))) return;
  float alpha = u_tps == 6u ? uintBitsToFloat(t0.w) : float(t0.w >> 24) / 255.0;
  if (u_mode == 1 && alpha < u_minAlpha) return;
  vec3 rgb = vec3(float(t0.w & 255u), float((t0.w >> 8) & 255u), float((t0.w >> 16) & 255u)) / 255.0;
  vec3 dir = center - u_campos;
  if (u_tps == 6u) {
    // SH1 on the world-space view direction, as in gsplat: dirs = means - camera.
    vec3 n = dir * inversesqrt(max(dot(dir, dir), 1e-16));
    vec4 t3 = uintBitsToFloat(texelFetch(u_tex, texel(b + 3u), 0));
    rgb = vec3(uintBitsToFloat(texelFetch(u_tex, texel(b + 2u), 0).zw), t3.w);
    vec3 k1 = t3.xyz;
    vec3 k2 = uintBitsToFloat(texelFetch(u_tex, texel(b + 4u), 0).xyz);
    vec3 k3 = uintBitsToFloat(texelFetch(u_tex, texel(b + 5u), 0).xyz);
    rgb = clamp(rgb + 0.4886025119029199 * (-n.y * k1 + n.z * k2 - n.x * k3), 0.0, 1.0);
  }
  v_color = vec4(rgb, alpha);
  if (u_mode == 0) { gl_Position = clip; return; }
  uvec4 t1 = texelFetch(u_tex, texel(b + 1u), 0), t2 = texelFetch(u_tex, texel(b + 2u), 0);
  vec4 c1 = uintBitsToFloat(t1); vec2 c2 = uintBitsToFloat(t2.xy);
  mat3 V = mat3(c1.x, c1.y, c1.z, c1.y, c1.w, c2.x, c1.z, c2.x, c2.y) * (u_scale * u_scale);
  float z = cam.z;
  mat3 J = mat3(u_focal.x / z, 0.0, 0.0, 0.0, u_focal.y / z, 0.0,
                -u_focal.x * cam.x / (z * z), -u_focal.y * cam.y / (z * z), 0.0);
  mat3 T = J * mat3(u_view);
  mat3 C = T * V * transpose(T);
  float a = C[0][0] + 0.3, bb = C[0][1], c = C[1][1] + 0.3;
  float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), bb));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 d = abs(bb) > 1e-8 ? normalize(vec2(bb, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 major = min(sqrt(2.0 * l1), 1024.0) * d;
  vec2 minor = min(sqrt(2.0 * l2), 1024.0) * vec2(d.y, -d.x);
  // Axis-aligned support of the rotated ellipse, using the fragment cutoff.
  vec2 extent = sqrt((major * major + minor * minor) * (u_mode == 1 ? 2.0 : 4.0));
  if (any(greaterThan(abs(clip.xy / clip.w), 1.0 + 2.0 * extent / u_viewport))) return;
  vec2 px = a_pos.x * major + a_pos.y * minor;            // pixel offset, y down
  vec2 ndc = clip.xy / clip.w + vec2(px.x, -px.y) * 2.0 / u_viewport;
  gl_Position = vec4(ndc, 0.0, 1.0);
  v_pos = a_pos;
}`;

const FS = `#version 300 es
precision highp float; precision highp int;
uniform int u_mode;
in vec4 v_color; in vec2 v_pos;
out vec4 fragColor;
void main() {
  if (u_mode == 0) { fragColor = vec4(v_color.rgb, 1.0); return; }
  float r2 = dot(v_pos, v_pos);
  if (u_mode == 1) {                       // 2-sigma ellipse (r2 = 2), shaded like a sphere
    if (r2 > 2.0) discard;
    float shade = sqrt(1.0 - 0.5 * r2);
    float edge = smoothstep(1.6, 2.0, r2);
    vec3 col = mix(v_color.rgb * (0.35 + 0.65 * shade), vec3(0.0), 0.7 * edge);
    fragColor = vec4(col * 0.95, 0.95);
    return;
  }
  if (r2 > 4.0) discard;
  float alpha = exp(-r2) * v_color.a;
  if (alpha < 1.0 / 255.0) discard;
  fragColor = vec4(v_color.rgb * alpha, alpha);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);
const U = {};
for (const n of ["u_tex", "u_view", "u_proj", "u_focal", "u_viewport", "u_scale", "u_pointSize", "u_minAlpha", "u_mode", "u_tps", "u_campos"])
  U[n] = gl.getUniformLocation(prog, n);

// ---- geometry: one quad (or one point) per splat, splat id from a sorted instance buffer ----
const vao = gl.createVertexArray();
gl.bindVertexArray(vao);
const quad = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quad);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, -2, 2, 2, 2]), gl.STATIC_DRAW);
const aPos = gl.getAttribLocation(prog, "a_pos");
gl.enableVertexAttribArray(aPos);
gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
const indexBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf);
const aIndex = gl.getAttribLocation(prog, "a_index");
gl.enableVertexAttribArray(aIndex);
gl.vertexAttribIPointer(aIndex, 1, gl.UNSIGNED_INT, 0, 0);
gl.vertexAttribDivisor(aIndex, 1);
const tex = gl.createTexture();

const scene = { count: 0, visible: 0, meta: null, tps: 3 };
let loadId = 0, activeLoadController = null;
function beginLoad(message) {
  activeLoadController?.abort();
  const controller = new AbortController();
  activeLoadController = controller;
  const id = ++loadId;
  $("loadStatus").textContent = message;
  return { id, controller };
}
function isCurrentLoad(id) { return id === loadId; }
function finishLoad(id) {
  if (!isCurrentLoad(id)) return;
  activeLoadController = null;
}
const worker = new Worker("sort-worker.js");
worker.onerror = (e) => { console.error("sort worker:", e.message); $("loadStatus").textContent = "排序线程出错: " + e.message; };
let sortPending = false, sortDirty = true, sortId = 0, sortStart = 0, sortMs = 0;
worker.onmessage = (e) => {
  sortPending = false;
  if (e.data.id !== sortId) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf);
  gl.bufferData(gl.ARRAY_BUFFER, e.data.indices, gl.DYNAMIC_DRAW);
  scene.visible = e.data.visible;
  sortMs = performance.now() - sortStart;
};

function upload(buffer) {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== "GSV1") throw new Error("bad payload from server");
  const hlen = new DataView(buffer).getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, hlen)));
  const off = 8 + hlen;
  if (buffer.byteLength - off !== meta.count * meta.stride_floats * 4) throw new Error("服务数据长度错误");
  // Old GSV1 headers were not padded. Align in place without another payload allocation.
  const aligned = off - off % 4;
  if (aligned !== off) new Uint8Array(buffer).copyWithin(aligned, off);
  uploadSplats(new Float32Array(buffer, aligned, meta.count * meta.stride_floats), meta);
}

// GSV1: SH0 packed (10), legacy SH1 packed (19), or SH1 alpha + float base RGB (22).
function uploadSplats(f, meta) {
  const n = meta.count, stride = meta.stride_floats, tps = stride >= 19 ? 6 : 3;
  const u = new Uint32Array(f.buffer, f.byteOffset, f.length);
  const rows = Math.ceil((n * tps) / TEX_W);
  if (![10, 19, 22].includes(stride) || !Number.isSafeInteger(n) || n <= 0 || f.length !== n * stride)
    throw new Error("无效的高斯数据布局");
  const limit = tps === 6 ? capacity.sh1 : capacity.sh0;
  if (n > limit) throw new Error(`超过本机 GPU 纹理上限 ${limit.toLocaleString()}，请减小最多高斯`);
  const chunkRows = Math.min(rows, Math.max(1, Math.floor((4 << 20) / (16 * TEX_W))));
  const texData = new Uint32Array(chunkRows * TEX_W * 4), floats = new Float32Array(texData.buffer);
  const positions = new Float32Array(n * 3);
  const identity = new Uint32Array(n);
  while (gl.getError() !== gl.NO_ERROR); // clear stale errors so the check below is about this upload
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, TEX_W, rows, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, null);
  let err = gl.getError();
  for (let y = 0; y < rows && !err; y += chunkRows) {
    const height = Math.min(chunkRows, rows - y);
    const end = Math.min(n, (y + height) * TEX_W / tps);
    for (let i = y * TEX_W / tps, t = 0; i < end; i++, t += tps * 4) {
      const s = i * stride;
      identity[i] = i;
      for (let j = 0; j < 3; j++) {
        positions[3 * i + j] = f[s + j];
        texData[t + j] = u[s + j];
      }
      texData[t + 3] = u[s + 9];
      for (let j = 0; j < 6; j++) texData[t + 4 + j] = u[s + 3 + j];
      if (tps === 6) {
        // Base RGB occupies otherwise unused lanes of texels 2 and 3.
        if (stride === 22) {
          texData[t + 10] = u[s + 10]; texData[t + 11] = u[s + 11]; texData[t + 15] = u[s + 12];
        } else {
          const rgba = u[s + 9];
          floats[t + 3] = (rgba >>> 24) / 255;
          floats[t + 10] = (rgba & 255) / 255; floats[t + 11] = ((rgba >>> 8) & 255) / 255;
          floats[t + 15] = ((rgba >>> 16) & 255) / 255;
        }
        for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++)
          texData[t + 12 + 4 * k + c] = u[s + stride - 9 + 3 * k + c];
      }
    }
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y, TEX_W, height, gl.RGBA_INTEGER, gl.UNSIGNED_INT, texData);
    err = gl.getError();
  }
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf);
  if (!err) gl.bufferData(gl.ARRAY_BUFFER, identity, gl.DYNAMIC_DRAW);
  err ||= gl.getError();
  if (err !== gl.NO_ERROR) {
    // Drop the half-uploaded scene so the previous model is not drawn with a broken texture.
    Object.assign(scene, { count: 0, visible: 0, meta: null });
    const mb = ((rows * TEX_W * 16 + n * 4) / 1e6).toFixed(0);
    throw new Error(err === gl.OUT_OF_MEMORY
      ? `显存不足: ${n.toLocaleString()} 个高斯需要约 ${mb} MB 显存, 请减小"最多高斯"`
      : `WebGL 上传失败 (错误码 ${err}), 高斯数 ${n.toLocaleString()}`);
  }
  worker.postMessage({ positions }, [positions.buffer]);
  sortId++; // drop a sort result of the previous scene that may still be in flight
  Object.assign(scene, { count: n, visible: 0, meta, tps });
  resetView();
}

// ---- camera: position + yaw/pitch around a selectable world up axis ----
const UP_BASES = { // [E1, E2, U] with E1 x E2 = U
  z: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "-y": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
  y: [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
};
const cam = { pos: [0, 0, 0], yaw: 0, pitch: 0 };
const add = (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function basis() {
  const [e1, e2, up] = UP_BASES[$("up").value];
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const fwd = norm(add(add(e1.map((x) => x * cp * Math.cos(cam.yaw)), e2, cp * Math.sin(cam.yaw)), up, sp));
  const right = norm(cross(fwd, up));
  const down = cross(fwd, right);
  return { fwd, right, down, up };
}

function viewMatrix() { // column-major world-to-camera (OpenCV)
  const { fwd, right, down } = basis();
  const t = [-dot(right, cam.pos), -dot(down, cam.pos), -dot(fwd, cam.pos)];
  return new Float32Array([right[0], down[0], fwd[0], 0, right[1], down[1], fwd[1], 0,
    right[2], down[2], fwd[2], 0, t[0], t[1], t[2], 1]);
}

function resetView() {
  if (!scene.meta) return;
  cam.pos = scene.meta.center.slice();
  cam.yaw = 0; cam.pitch = 0;
  sortDirty = true;
}

// ---- input ----
const keys = new Set();
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  if (k === "1" || k === "2" || k === "3") document.querySelector(`input[name=mode][value="${+k - 1}"]`).checked = true;
  else if (k === "r") resetView();
  else if (k === "h") $("panel").classList.toggle("hidden");
  else keys.add(k);
});
window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
window.addEventListener("blur", () => keys.clear());
let drag = null;
canvas.addEventListener("mousedown", (e) => { drag = [e.clientX, e.clientY]; });
window.addEventListener("mouseup", () => { drag = null; });
window.addEventListener("mousemove", (e) => {
  if (!drag) return;
  cam.yaw -= (e.clientX - drag[0]) * 0.003;
  cam.pitch = Math.max(-1.55, Math.min(1.55, cam.pitch - (e.clientY - drag[1]) * 0.003));
  drag = [e.clientX, e.clientY];
  sortDirty = true;
});
$("up").addEventListener("change", () => { sortDirty = true; });
for (const id of ["splatScale", "pointSize", "ellipseAlpha", "speed", "fov"]) {
  const el = $(id), out = el.nextElementSibling;
  const show = () => { out.textContent = " " + el.value; };
  el.addEventListener("input", show);
  show();
}
$("reset").onclick = resetView;

function step(dt) {
  const fast = keys.has("shift") ? 4 : 1;
  const v = parseFloat($("speed").value) * fast * dt, rot = 1.2 * dt;
  const { fwd, right, up } = basis();
  let moved = false;
  const move = (dir, s) => { cam.pos = add(cam.pos, dir, s); moved = true; };
  if (keys.has("w")) move(fwd, v);
  if (keys.has("s")) move(fwd, -v);
  if (keys.has("d")) move(right, v);
  if (keys.has("a")) move(right, -v);
  if (keys.has("e")) move(up, v);
  if (keys.has("q")) move(up, -v);
  if (keys.has("j")) { cam.yaw += rot; moved = true; }
  if (keys.has("l")) { cam.yaw -= rot; moved = true; }
  if (keys.has("i")) { cam.pitch = Math.min(1.55, cam.pitch + rot); moved = true; }
  if (keys.has("k")) { cam.pitch = Math.max(-1.55, cam.pitch - rot); moved = true; }
  if (moved) sortDirty = true;
}

// ---- file list and loading ----
let allFiles = [];
function fmtSize(b) { return b > 1e9 ? (b / 1e9).toFixed(1) + " GB" : (b / 1e6).toFixed(0) + " MB"; }
function fmtCount(n) { return n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : (n / 1e3).toFixed(0) + "k"; }
function renderList() {
  const q = $("filter").value.trim().toLowerCase();
  const sel = $("files"), keep = sel.value;
  let files = allFiles.filter((f) => !q || f.path.toLowerCase().includes(q));
  if ($("latestOnly").checked) { // keep the highest step of every run; un-stepped files stay
    const best = new Map();
    for (const f of files) if (f.step !== null && (!best.has(f.group) || f.step > best.get(f.group).step)) best.set(f.group, f);
    files = files.filter((f) => f.step === null || best.get(f.group) === f);
  }
  sel.innerHTML = "";
  let group = null, og = null;
  for (const f of files) {
    if (f.group !== group) {
      group = f.group;
      og = document.createElement("optgroup");
      og.label = group;
      sel.appendChild(og);
    }
    const o = document.createElement("option");
    o.value = f.path;
    o.title = f.path;
    const what = f.step !== null ? `step ${f.step}` : f.name;
    o.textContent = `${what} · ${fmtCount(f.count)} GS · SH${f.sh_degree} · ${fmtSize(f.size)}`;
    og.appendChild(o);
  }
  if (keep) sel.value = keep;
  $("picked").textContent = sel.value || `共 ${files.length} 个 3DGS 模型`;
}
$("filter").addEventListener("input", renderList);
$("latestOnly").addEventListener("change", renderList);
$("files").addEventListener("change", () => { $("picked").textContent = $("files").value; });
$("files").addEventListener("dblclick", () => $("load").click());
// The list is fetched here and on the refresh button only, so models trained
// after the page was opened stay invisible until the list is reloaded.
async function loadList(announce) {
  const initialId = loadId;
  try {
    const r = await fetch("/api/list");
    if (!r.ok) throw new Error(`/api/list 返回 ${r.status} (不是 server.py 提供的页面?), 可以用"本地文件"加载`);
    const d = await r.json();
    allFiles = d.files;
    renderList(); // keeps the filter text and re-selects the previous model if it still exists
    if (announce && isCurrentLoad(initialId) && !activeLoadController)
      $("loadStatus").textContent = `列表已刷新，共 ${allFiles.length} 个模型`;
    return true;
  } catch (e) {
    if (isCurrentLoad(initialId) && !activeLoadController) $("loadStatus").textContent = "列表加载失败: " + e;
    return false;
  }
}
$("refreshList").onclick = () => loadList(true);
loadList(false).then((ok) => {
  if (!ok || loadId !== 0) return; // a manual selection supersedes the initial deep link
  // Optional deep link: ?path=/abs/file.ply&mode=0|1|2&max=N&min_opacity=a loads immediately (max empty/0 = all).
  const url = new URLSearchParams(location.search);
  if (url.get("mode")) document.querySelector(`input[name=mode][value="${url.get("mode")}"]`).checked = true;
  if (url.get("max")) $("max").value = url.get("max");
  if (url.get("min_opacity")) $("minOpacity").value = url.get("min_opacity");
  if (url.get("path")) {
    const o = document.createElement("option");
    o.value = url.get("path"); o.textContent = url.get("path");
    $("files").appendChild(o); $("files").value = o.value;
    $("load").click();
  }
});

$("load").onclick = async () => {
  const path = $("files").value;
  if (!path) { $("loadStatus").textContent = "先在列表里选一个 PLY"; return; }
  const q = new URLSearchParams({ path, max: $("max").value, sample: $("sample").value, min_opacity: $("minOpacity").value });
  q.set("color", "float");
  q.set("capacity", `${capacity.sh0},${capacity.sh1}`);
  const { id, controller } = beginLoad(`正在读取服务器文件 ${path} ...`);
  try {
    const r = await fetch("/api/splat?" + q, { signal: controller.signal });
    if (!r.ok) throw new Error((await r.json()).error || r.statusText);
    if (!isCurrentLoad(id)) return;
    $("loadStatus").textContent = "文件已读入，正在上传到 GPU...";
    const buffer = await r.arrayBuffer();
    if (!isCurrentLoad(id)) return;
    upload(buffer);
    $("picked").textContent = path;
    $("loadStatus").textContent = `加载完成：${path}`;
  } catch (e) {
    if (isCurrentLoad(id) && e.name !== "AbortError")
      $("loadStatus").textContent = "加载失败: " + (e instanceof RangeError ? `浏览器内存不足 (${e.message}), 请减小"最多高斯"` : e.message);
  } finally {
    finishLoad(id);
  }
};

function readLocalPly(file, maxCount, sample, minOpacity, signal) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const parser = new Worker("ply-worker.js");
    const finish = (error, result) => {
      signal.removeEventListener("abort", abort);
      parser.terminate();
      if (error) reject(error); else resolve(result);
    };
    const abort = () => finish(signal.reason);
    signal.addEventListener("abort", abort, { once: true });
    parser.onerror = (e) => finish(new Error(e.message || "解析线程出错"));
    parser.onmessageerror = () => finish(new Error("解析结果传输失败"));
    parser.onmessage = ({ data }) => {
      if (data.error) finish(data.name === "RangeError" ? new RangeError(data.error) : new Error(data.error));
      else finish(null, data);
    };
    try { parser.postMessage({ file, maxCount, sample, minOpacity, capacity }); }
    catch (e) { finish(e); }
  });
}

async function loadLocal(file) {
  if (!file) return;
  const { id, controller } = beginLoad(`正在读取本地文件 ${file.name} ...`);
  try {
    const max = Math.max(0, Math.floor(+$("max").value || 0)); // 0 = no limit
    const minOpacity = Math.min(0.99, Math.max(0, +$("minOpacity").value || 0));
    const { data, meta } = await readLocalPly(file, max, $("sample").value, minOpacity, controller.signal);
    if (!isCurrentLoad(id)) return;
    $("loadStatus").textContent = "文件已解析，正在上传到 GPU...";
    uploadSplats(data, meta);
    if (!isCurrentLoad(id)) return;
    $("picked").textContent = "本地文件: " + file.name;
    $("loadStatus").textContent = `加载完成：${file.name}`;
  } catch (e) {
    if (isCurrentLoad(id) && e.name !== "AbortError")
      $("loadStatus").textContent = "加载失败: " + (e instanceof RangeError ? `浏览器内存不足 (${e.message}), 请减小"最多高斯"` : e.message);
  } finally {
    finishLoad(id);
  }
}
$("localFile").addEventListener("change", (e) => { loadLocal(e.target.files[0]); e.target.value = ""; e.target.blur(); });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => { e.preventDefault(); loadLocal(e.dataTransfer.files[0]); });

// ---- render loop ----
let last = performance.now(), fps = 0;
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  fps = 0.9 * fps + 0.1 / Math.max(dt, 1e-3);
  step(dt);
  const dpr = window.devicePixelRatio || 1;
  const W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; sortDirty = true; }
  gl.viewport(0, 0, W, H);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const mode = +document.querySelector("input[name=mode]:checked").value;
  if (scene.count) {
    const view = viewMatrix();
    if (sortDirty && !sortPending && mode !== 0) {
      sortPending = true; sortDirty = false; sortId++; sortStart = performance.now();
      worker.postMessage({ view, id: sortId });
    }
    const fy = H / (2 * Math.tan((parseFloat($("fov").value) * Math.PI) / 360));
    const n = 0.05, fa = 2000;
    const proj = new Float32Array([2 * fy / W, 0, 0, 0, 0, -2 * fy / H, 0, 0, 0, 0, (fa + n) / (fa - n), 1, 0, 0, -2 * fa * n / (fa - n), 0]);
    gl.uniformMatrix4fv(U.u_view, false, view);
    gl.uniformMatrix4fv(U.u_proj, false, proj);
    gl.uniform2f(U.u_focal, fy, fy);
    gl.uniform2f(U.u_viewport, W, H);
    gl.uniform1f(U.u_scale, parseFloat($("splatScale").value));
    gl.uniform1f(U.u_pointSize, parseFloat($("pointSize").value) * dpr);
    gl.uniform1f(U.u_minAlpha, parseFloat($("ellipseAlpha").value));
    gl.uniform1i(U.u_mode, mode);
    gl.uniform1ui(U.u_tps, scene.tps);
    gl.uniform3f(U.u_campos, cam.pos[0], cam.pos[1], cam.pos[2]);
    gl.uniform1i(U.u_tex, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.bindVertexArray(vao);
    if (mode === 0) {
      gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST);
      gl.drawArraysInstanced(gl.POINTS, 0, 1, scene.count);
    } else if (scene.visible) {
      gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE); // front-to-back
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, scene.visible);
    }
    const p = cam.pos.map((x) => x.toFixed(2)).join(", ");
  $("stats").textContent =
      `高斯 ${scene.count.toLocaleString()} / 原始 ${scene.meta.total.toLocaleString()}\n` +
      `可见 ${scene.visible.toLocaleString()}  排序 ${sortMs.toFixed(0)} ms\n` +
      `FPS ${fps.toFixed(0)}  位置 (${p})\n` +
      `yaw ${(cam.yaw * 57.3).toFixed(0)}°  pitch ${(cam.pitch * 57.3).toFixed(0)}°`;
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
