/*
 * GSView 排序 worker, 由 main.js 创建 (new Worker("sort-worker.js")).
 * 输入: {positions: Float32Array(N*3)} 一次; 之后 {view: Float32Array(16), id} (OpenCV 相机, 列主序 w2c).
 * 输出: {indices: Uint32Array(N), visible, id}: 前 visible 个是相机前方的高斯, 按深度从近到远;
 *       其后是相机后方的高斯 (main.js 只画前 visible 个).
 * 方法: 16 位计数排序, O(N), 2M 个高斯约 30~60 ms.
 */
const NEAR = 0.05;
let positions = null;
let z = null;
let keys = null;
const counts = new Uint32Array(65536);

self.onmessage = (e) => {
  if (e.data.positions) {
    positions = e.data.positions;
    z = new Float32Array(positions.length / 3);
    keys = new Uint16Array(positions.length / 3);
    return;
  }
  if (!positions) return;
  const v = e.data.view;
  const n = z.length;
  // camera-space z = row 2 of w2c (column-major: v[2], v[6], v[10], v[14]).
  const r0 = v[2], r1 = v[6], r2 = v[10], r3 = v[14];
  let zmin = Infinity, zmax = -Infinity, visible = 0;
  for (let i = 0; i < n; i++) {
    const d = r0 * positions[3 * i] + r1 * positions[3 * i + 1] + r2 * positions[3 * i + 2] + r3;
    z[i] = d;
    if (d > NEAR) { visible++; if (d < zmin) zmin = d; if (d > zmax) zmax = d; }
  }
  counts.fill(0);
  const scale = 65535 / Math.max(zmax - zmin, 1e-6);
  for (let i = 0; i < n; i++) {
    if (z[i] > NEAR) {
      const k = Math.min(65535, ((z[i] - zmin) * scale) | 0);
      keys[i] = k;
      counts[k]++;
    }
  }
  let acc = 0;
  for (let k = 0; k < 65536; k++) { const c = counts[k]; counts[k] = acc; acc += c; }
  const out = new Uint32Array(n);
  let tail = visible;
  for (let i = 0; i < n; i++) {
    if (z[i] > NEAR) out[counts[keys[i]]++] = i; else out[tail++] = i;
  }
  self.postMessage({ indices: out, visible, id: e.data.id }, [out.buffer]);
};
