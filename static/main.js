/*
 * GSView 主程序 (ES module), 由 index.html 加载; 数据来自 server.py 的 /api/list 与 /api/splat,
 * 或者用户在浏览器里选中/拖入的本机 PLY (readLocalPly, 在浏览器内解析, 不经过服务器).
 * 三种显示: 0 点云 (高斯中心, 深度测试) / 1 椭球 (2σ 实心椭圆+明暗, 按深度混合) / 2 渲染 (标准 3DGS splatting).
 * 相机为 OpenCV 约定 (x 右, y 下, z 前); 键盘 WASD+QE 平移, IJKL 旋转; 排序在 sort-worker.js.
 */
const TEX_W = 4096; // texels per row; each splat uses 3 RGBA32UI texels, 6 with SH1
const $ = (id) => document.getElementById(id);
const canvas = $("gl");
const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true });
if (!gl) throw new Error("WebGL2 is not available in this browser");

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
  float lim = 1.2 * clip.w;
  vec3 rgb = vec3(float(t0.w & 255u), float((t0.w >> 8) & 255u), float((t0.w >> 16) & 255u)) / 255.0;
  vec3 dir = center - u_campos;
  if (u_tps == 6u && dot(dir, dir) > 1e-16) {
    // SH1 on the world-space view direction, as in gsplat: dirs = means - camera.
    vec3 n = normalize(dir);
    vec3 k1 = uintBitsToFloat(texelFetch(u_tex, texel(b + 3u), 0).xyz);
    vec3 k2 = uintBitsToFloat(texelFetch(u_tex, texel(b + 4u), 0).xyz);
    vec3 k3 = uintBitsToFloat(texelFetch(u_tex, texel(b + 5u), 0).xyz);
    rgb = clamp(rgb + 0.4886025119029199 * (-n.y * k1 + n.z * k2 - n.x * k3), 0.0, 1.0);
  }
  v_color = vec4(rgb, float(t0.w >> 24) / 255.0);
  if (cam.z < 0.05 || abs(clip.x) > lim || abs(clip.y) > lim || (u_mode == 1 && v_color.a < u_minAlpha)) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return;
  }
  if (u_mode == 0) { gl_Position = clip; gl_PointSize = u_pointSize; return; }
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

const scene = { count: 0, visible: 0, positions: null, meta: null, tps: 3 };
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
  uploadSplats(new Float32Array(buffer.slice(off, off + meta.count * meta.stride_floats * 4)), meta);
}

// f: meta.count rows of meta.stride_floats floats (10, or 19 with SH1), layout as in server.py pack_splats.
function uploadSplats(f, meta) {
  const n = meta.count, stride = meta.stride_floats, tps = stride >= 19 ? 6 : 3;
  const u = new Uint32Array(f.buffer, f.byteOffset, f.length);
  const rows = Math.ceil((n * tps) / TEX_W);
  const capacity = Math.floor((gl.getParameter(gl.MAX_TEXTURE_SIZE) * TEX_W) / tps);
  if (rows > gl.getParameter(gl.MAX_TEXTURE_SIZE))
    throw new Error(`高斯数 ${n.toLocaleString()} 超过本机 GPU 纹理上限 ${capacity.toLocaleString()}, 请把"最多高斯"设为不超过该值`);
  const texData = new Uint32Array(rows * TEX_W * 4);
  const positions = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const s = i * stride, t = i * tps * 4;
    texData[t] = u[s]; texData[t + 1] = u[s + 1]; texData[t + 2] = u[s + 2]; texData[t + 3] = u[s + 9];
    texData[t + 4] = u[s + 3]; texData[t + 5] = u[s + 4]; texData[t + 6] = u[s + 5]; texData[t + 7] = u[s + 6];
    texData[t + 8] = u[s + 7]; texData[t + 9] = u[s + 8];
    if (tps === 6) // texels 3..5: SH1 k1, k2, k3 (rgb each)
      for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) texData[t + 12 + 4 * k + c] = u[s + 10 + 3 * k + c];
    positions[3 * i] = f[s]; positions[3 * i + 1] = f[s + 1]; positions[3 * i + 2] = f[s + 2];
  }
  while (gl.getError() !== gl.NO_ERROR); // clear stale errors so the check below is about this upload
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, TEX_W, rows, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, texData);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const identity = new Uint32Array(n);
  for (let i = 0; i < n; i++) identity[i] = i;
  gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf);
  gl.bufferData(gl.ARRAY_BUFFER, identity, gl.DYNAMIC_DRAW);
  const err = gl.getError();
  if (err !== gl.NO_ERROR) {
    // Drop the half-uploaded scene so the previous model is not drawn with a broken texture.
    Object.assign(scene, { count: 0, visible: 0, positions: null, meta: null });
    const mb = ((rows * TEX_W * 16 + n * 4) / 1e6).toFixed(0);
    throw new Error(err === gl.OUT_OF_MEMORY
      ? `显存不足: ${n.toLocaleString()} 个高斯需要约 ${mb} MB 显存, 请减小"最多高斯"`
      : `WebGL 上传失败 (错误码 ${err}), 高斯数 ${n.toLocaleString()}`);
  }
  worker.postMessage({ positions: positions.slice() });
  sortId++; // drop a sort result of the previous scene that may still be in flight
  Object.assign(scene, { count: n, visible: 0, positions, meta, tps });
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
  try {
    const r = await fetch("/api/list");
    if (!r.ok) throw new Error(`/api/list 返回 ${r.status} (不是 server.py 提供的页面?), 可以用"本地文件"加载`);
    const d = await r.json();
    allFiles = d.files;
    renderList(); // keeps the filter text and re-selects the previous model if it still exists
    if (announce) $("loadStatus").textContent = `列表已刷新，共 ${allFiles.length} 个模型`;
    return true;
  } catch (e) {
    if (!activeLoadController) $("loadStatus").textContent = "列表加载失败: " + e;
    return false;
  }
}
$("refreshList").onclick = () => loadList(true);
loadList(false).then((ok) => {
  if (!ok) return;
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
  const { id, controller } = beginLoad(`正在读取服务器文件 ${path} ...`);
  try {
    const r = await fetch("/api/splat?" + q, { signal: controller.signal });
    if (!r.ok) throw new Error((await r.json()).error || r.statusText);
    if (!isCurrentLoad(id)) return;
    $("loadStatus").textContent = "文件已读入，正在上传到 GPU...";
    const buffer = await r.arrayBuffer();
    if (!isCurrentLoad(id)) return;
    upload(buffer);
    $("loadStatus").textContent = `加载完成：${path}`;
  } catch (e) {
    if (isCurrentLoad(id) && e.name !== "AbortError")
      $("loadStatus").textContent = "加载失败: " + (e instanceof RangeError ? `浏览器内存不足 (${e.message}), 请减小"最多高斯"` : e.message);
  } finally {
    finishLoad(id);
  }
};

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

// Calls fn(dataView, rowByteOffset, rowIndex) for every vertex, reading the file in ~64 MB slices.
async function scanRows(file, h, fn, signal) {
  const rowsPerChunk = Math.max(1, Math.floor((4 << 20) / h.stride));
  const yieldEvery = 16384;
  for (let i0 = 0; i0 < h.count; i0 += rowsPerChunk) {
    if (signal?.aborted) throw new DOMException("加载已被新选择替代", "AbortError");
    const n = Math.min(rowsPerChunk, h.count - i0), start = h.offset + i0 * h.stride;
    const dv = new DataView(await file.slice(start, start + n * h.stride).arrayBuffer());
    if (dv.byteLength < n * h.stride) throw new Error("PLY 文件不完整");
    for (let r0 = 0; r0 < n; r0 += yieldEvery) {
      if (signal?.aborted) throw new DOMException("加载已被新选择替代", "AbortError");
      const r1 = Math.min(n, r0 + yieldEvery);
      for (let r = r0; r < r1; r++) fn(dv, r * h.stride, i0 + r);
      if (r1 < n) await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
}

async function readLocalPly(file, maxCount, sample, minOpacity, signal) {
  const h = await readPlyHeader(file);
  const g = {};
  for (const name of REQUIRED) {
    const { type, off } = h.props[name], getter = DataView.prototype["get" + type];
    g[name] = (dv, b) => getter.call(dv, b + off, true);
  }
  // pass 1: opacity (and importance score) of every splat, then pick which ones to keep
  const opacity = new Float32Array(h.count), score = sample === "importance" ? new Float32Array(h.count) : null;
  await scanRows(file, h, (dv, b, i) => {
    const o = 1 / (1 + Math.exp(-g.opacity(dv, b)));
    opacity[i] = o;
    if (score) score[i] = o * Math.exp(Math.max(g.scale_0(dv, b), g.scale_1(dv, b), g.scale_2(dv, b)));
  }, signal);
  let keep = new Uint32Array(h.count), k = 0;
  for (let i = 0; i < h.count; i++) if (opacity[i] >= minOpacity) keep[k++] = i;
  keep = keep.subarray(0, k);
  if (maxCount > 0 && k > maxCount) { // maxCount 0 = keep all
    if (sample === "random") { // partial Fisher-Yates
      for (let i = 0; i < maxCount; i++) {
        const j = i + Math.floor(Math.random() * (k - i));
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
  const selected = new Uint8Array(h.count);
  for (const i of keep) selected[i] = 1;
  // SH1 getters in output order [k1 rgb, k2 rgb, k3 rgb]; PLY f_rest is channel-major f_rest_{c*K+k}
  const S = h.K >= 3 ? 19 : 10, sh1 = [];
  if (S === 19)
    for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) {
      const { type, off } = h.props[`f_rest_${c * h.K + k}`], getter = DataView.prototype["get" + type];
      sh1.push((dv, b) => getter.call(dv, b + off, true));
    }
  // pass 2: position, covariance R S S^T R^T, packed rgba and SH1 of the kept splats
  const out = new Float32Array(keep.length * S), u = new Uint32Array(out.buffer);
  let n = 0;
  await scanRows(file, h, (dv, b, i) => {
    if (!selected[i]) return;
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
    u[n * S + 9] = (ch(0.5 + SH_C0 * g.f_dc_0(dv, b)) | (ch(0.5 + SH_C0 * g.f_dc_1(dv, b)) << 8) |
      (ch(0.5 + SH_C0 * g.f_dc_2(dv, b)) << 16) | (ch(opacity[i]) << 24)) >>> 0;
    for (let j = 0; j < sh1.length; j++) out[n * S + 10 + j] = sh1[j](dv, b);
    n++;
  }, signal);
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

async function loadLocal(file) {
  if (!file) return;
  const { id, controller } = beginLoad(`正在读取本地文件 ${file.name} ...`);
  try {
    const max = Math.max(0, +$("max").value || 0); // 0 = no limit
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
