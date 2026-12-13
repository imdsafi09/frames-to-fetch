// Depth Lab: Lesson 12.4
//   Tab 1  "Stereo"    two cameras seen from above: drag a point, watch its disparity, its depth error and the depths
//                      that whole-pixel disparities can express
//   Tab 2  "Matching"  block matching on a rendered stereo pair: click a pixel for its window and cost curve; window
//                      size, texture, noise and the left-right check
//   Tab 3  "Cloud"     a depth camera's point cloud in 3D: voxel downsampling, normals, RANSAC planes, Euclidean clusters

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, segmented, toggle, button, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#8250df", INK = "#1b1f24", GREY = "#9aa2ad";
const D2R = Math.PI / 180;
let tab = 0;

// ------------------------------------------------------------------ helpers
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const nrm = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const l = nrm(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const VIR = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function viridis(t) {
  t = Math.min(1, Math.max(0, t)) * (VIR.length - 1);
  const i = Math.min(VIR.length - 2, Math.floor(t)), f = t - i;
  return VIR[i].map((v, k) => Math.round(v + f * (VIR[i + 1][k] - v)));
}
// eigen-decomposition of a symmetric 3x3 matrix (Jacobi): {w ascending, V columns}
function eig3(A) {
  const a = A.map((r) => r.slice()), V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let it = 0; it < 30; it++) {
    let p = 0, q = 1;
    if (Math.abs(a[0][2]) > Math.abs(a[p][q])) { p = 0; q = 2; }
    if (Math.abs(a[1][2]) > Math.abs(a[p][q])) { p = 1; q = 2; }
    if (Math.abs(a[p][q]) < 1e-15) break;
    const th = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]), c = Math.cos(th), s = Math.sin(th);
    for (let k = 0; k < 3; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
    for (let k = 0; k < 3; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
    for (let k = 0; k < 3; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
  }
  const ord = [0, 1, 2].sort((i, j) => a[i][i] - a[j][j]);
  return { w: ord.map((i) => a[i][i]), V: ord.map((i) => [V[0][i], V[1][i], V[2][i]]) };
}
function chartCanvas(el) {
  const r = el.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  el.width = Math.round(r.width * dpr); el.height = Math.round(r.height * dpr);
  const ctx = el.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

// ------------------------------------------------------------------ the room (world: x right, y forward, z up; metres)
const BOX1 = [[-0.9, 2.0, 0], [-0.3, 2.5, 0.6]], BOX2 = [[0.4, 3.0, 0], [0.9, 3.4, 0.9]], BALL = { c: [0.1, 2.6, 0.25], r: 0.25 };
const WALL_Y = 5, POSTER = [0.3, 1.3, 0.95, 1.55];
const ALB = { 1: [0.25, 0.55], 2: [0.35, 0.5], 3: [0.15, 0.6], 4: [0.3, 0.6], 5: [0.2, 0.7] };
const NAMES = { 1: "floor", 2: "wall", 3: "box 0.6 m", 4: "box 0.9 m", 5: "ball", 6: "poster" };
const LAT = new Float64Array(256), PERM = new Uint8Array(256);
{
  const r = rng(12345);
  for (let i = 0; i < 256; i++) { LAT[i] = r.u(); PERM[i] = i; }
  for (let i = 255; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [PERM[i], PERM[j]] = [PERM[j], PERM[i]]; }
}
const hash = (x, y, z) => LAT[PERM[(PERM[(PERM[x & 255] + y) & 255] + z) & 255]];
function vnoise(p, fr) {
  const qx = p[0] * fr, qy = p[1] * fr, qz = p[2] * fr, ix = Math.floor(qx), iy = Math.floor(qy), iz = Math.floor(qz);
  let fx = qx - ix, fy = qy - iy, fz = qz - iz;
  fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
  let s = 0;
  for (let dx = 0; dx < 2; dx++) for (let dy = 0; dy < 2; dy++) for (let dz = 0; dz < 2; dz++)
    s += (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz) * hash(ix + dx, iy + dy, iz + dz);
  return s;
}
const texture = (p) => 0.5 * vnoise(p, 9) + 0.3 * vnoise(p, 21) + 0.2 * vnoise(p, 47);
function boxHit(o, d, lo, hi) {
  let tmin = -Infinity, tmax = Infinity;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(d[i]) < 1e-12) { if (o[i] < lo[i] || o[i] > hi[i]) return Infinity; continue; }
    const t1 = (lo[i] - o[i]) / d[i], t2 = (hi[i] - o[i]) / d[i];
    tmin = Math.max(tmin, Math.min(t1, t2)); tmax = Math.min(tmax, Math.max(t1, t2));
  }
  return tmax >= tmin && tmin > 1e-6 ? tmin : Infinity;
}
function raycast(o, d) {
  let best = Infinity, id = 0;
  const tf = -o[2] / d[2];
  if (tf > 1e-6) { const x = o[0] + tf * d[0], y = o[1] + tf * d[1]; if (Math.abs(x) <= 3 && y >= -1 && y <= WALL_Y) { best = tf; id = 1; } }
  const tw = (WALL_Y - o[1]) / d[1];
  if (tw > 1e-6 && tw < best) { const x = o[0] + tw * d[0], z = o[2] + tw * d[2]; if (Math.abs(x) <= 3 && z >= 0 && z <= 3) { best = tw; id = 2; } }
  let t = boxHit(o, d, BOX1[0], BOX1[1]); if (t < best) { best = t; id = 3; }
  t = boxHit(o, d, BOX2[0], BOX2[1]); if (t < best) { best = t; id = 4; }
  const oc = sub(o, BALL.c), a = dot(d, d), b = 2 * dot(d, oc), disc = b * b - 4 * a * (dot(oc, oc) - BALL.r ** 2);
  if (disc > 0) { t = (-b - Math.sqrt(disc)) / (2 * a); if (t > 1e-6 && t < best) { best = t; id = 5; } }
  return { t: best, id };
}
function camPose(x, y, z, pitch, yaw = 0) {
  const p = pitch * D2R, w = yaw * D2R;
  const zc = [-Math.sin(w) * Math.cos(p), Math.cos(w) * Math.cos(p), -Math.sin(p)], xc = [Math.cos(w), Math.sin(w), 0];
  return { xc, yc: cross(zc, xc), zc, C: [x, y, z] };
}
// per pixel: texture value, object id (6 = the blank poster) and depth (camera z; NaN for no hit)
function renderView(pose, f, W, H) {
  const T = new Float32Array(W * H), id = new Uint8Array(W * H), Z = new Float32Array(W * H), cx = (W - 1) / 2, cy = (H - 1) / 2;
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    const xn = (u - cx) / f, yn = (v - cy) / f, i = v * W + u;
    const d = [0, 1, 2].map((k) => pose.xc[k] * xn + pose.yc[k] * yn + pose.zc[k]);
    const h = raycast(pose.C, d);
    if (!isFinite(h.t)) { Z[i] = NaN; continue; }
    const P = [0, 1, 2].map((k) => pose.C[k] + h.t * d[k]);
    let k = h.id;
    if (k === 2 && P[0] >= POSTER[0] && P[0] <= POSTER[1] && P[2] >= POSTER[2] && P[2] <= POSTER[3]) k = 6;
    id[i] = k; Z[i] = h.t; T[i] = k === 6 ? 0.5 : texture(P);
  }
  return { T, id, Z, W, H };
}

// ==========================================================================
// Tab 1: Stereo geometry

const S1 = { B: 0.12, f: 400, sd: 0.25, P: [0.4, 3.0], ticks: true };
const ZMAX = 10, STRETCH = 4;
const L1 = {};
function zErr(Z) { return (Z * Z * S1.sd) / (S1.f * S1.B); }
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st) return;
  const [X, Z] = S1.P, d = (S1.f * S1.B) / Z, s = zErr(Z);
  const zn = (S1.f * S1.B) / (d + 2 * S1.sd), zf = d > 2 * S1.sd ? (S1.f * S1.B) / (d - 2 * S1.sd) : Infinity;
  const z1 = (0.01 * S1.f * S1.B) / S1.sd;
  st.innerHTML = `<div class="stats"><span class="hd">depth Z</span><span>${num(Z, 2)} m</span><span>x ${num(X, 2)} m</span>
    <span class="hd">disparity</span><span>${num(d, 2)} px</span><span>f B / Z</span>
    <span class="hd">σ of depth</span><span>${s < 0.1 ? num(s * 1000, 1) + " mm" : num(s * 100, 1) + " cm"}</span><span>${num((100 * s) / Z, 2)} % of Z</span>
    <span class="hd">±2σ range</span><span>${num(zn, 2)} m</span><span>to ${isFinite(zf) ? num(zf, 2) + " m" : "∞"}</span>
    <span class="hd">1 % error</span><span>out to ${num(z1, 1)} m</span><span></span></div>`;
  drawChart1();
}
function drawChart1() {
  const el = panel.querySelector("#ch1");
  if (!el) return;
  const { ctx, w, h } = chartCanvas(el), l = 40, b = 20, t = 10, r = 8;
  const ymax = Math.max(zErr(ZMAX), 1e-3), X = (z) => l + ((w - l - r) * z) / ZMAX, Y = (s) => h - b - ((h - b - t) * s) / ymax;
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.strokeStyle = "#d6dbe1"; ctx.lineWidth = 1;
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let z = 0; z <= ZMAX; z += 2) { ctx.beginPath(); ctx.moveTo(X(z), t); ctx.lineTo(X(z), h - b); ctx.stroke(); ctx.fillText(`${z} m`, X(z), h - b + 4); }
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  const unitCm = ymax < 0.5;
  for (const fr of [0, 0.5, 1]) { const s = fr * ymax; ctx.fillText(unitCm ? `${num(s * 100, 1)} cm` : `${num(s, 2)} m`, l - 4, Y(s)); }
  ctx.strokeStyle = RED; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i <= 100; i++) { const z = (ZMAX * i) / 100; i ? ctx.lineTo(X(z), Y(zErr(z))) : ctx.moveTo(X(z), Y(zErr(z))); }
  ctx.stroke();
  ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(X(S1.P[1]), Y(zErr(S1.P[1])), 4, 0, 7); ctx.fill();
  ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillStyle = "#59636e"; ctx.fillText("σ of depth against depth", l + 4, t);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Depth from two cameras</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Two cameras a baseline B apart see the point at columns that differ by the <b>disparity</b> d = f B / Z. Each column is uncertain by σ<sub>d</sub>; the shaded wedges are ±2σ<sub>d</sub>, and where they cross is where the point could be.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="t1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1"></canvas>
    <p class="note">Drag the point away: the error grows as Z², four times for twice the distance. Double <b>B</b> or <b>f</b> to halve it. The ticks are the depths a whole-pixel disparity can say: dense near the cameras, sparse far away.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "B", min: 0.02, max: 0.6, step: 0.01, value: S1.B, unit: " m", decimals: 2, onInput: (v) => { S1.B = v; refresh1(); stage.draw(); } });
  slider(sl, { label: "f", min: 150, max: 1500, step: 10, value: S1.f, unit: " px", decimals: 0, onInput: (v) => { S1.f = v; refresh1(); stage.draw(); } });
  slider(sl, { label: "σ", min: 0.05, max: 1, step: 0.05, value: S1.sd, unit: " px", decimals: 2, color: RED, onInput: (v) => { S1.sd = v; refresh1(); stage.draw(); } });
  toggle(panel.querySelector("#t1"), "pixel depths", S1.ticks, (v) => { S1.ticks = v; stage.draw(); });
  caption.innerHTML = `<b>Stereo</b>: seen from above, sideways stretched ×${STRETCH} so the baseline shows. <span style="color:${BLUE}">Left</span> and <span style="color:${ORANGE}">right</span> camera rays, and the point's <span style="color:${RED}">±2σ depth range</span>.`;
  hint.textContent = "Drag the point";
  ptr = {
    down(p) { const q = fromScreen1(p); if (q) { drag = {}; S1.P = q; refresh1(); stage.draw(); } },
    move(p) { if (!drag) return; const q = fromScreen1(p); if (q) { S1.P = q; refresh1(); stage.draw(); } },
    up() {},
  };
  refresh1();
}
const fromScreen1 = (p) => {
  if (!L1.kz) return null;
  const Z = (L1.y0 - p[1]) / L1.kz, X = (p[0] - L1.cx) / (L1.kz * STRETCH);
  return [Math.max(-1.6, Math.min(1.6, X)), Math.max(0.25, Math.min(ZMAX, Z))];
};
function draw1(s) {
  const { ctx } = s, top = 100, bottom = s.h - 34;
  L1.kz = (bottom - top) / ZMAX; L1.y0 = bottom; L1.cx = s.w / 2;
  const P = (x, z) => [L1.cx + x * L1.kz * STRETCH, L1.y0 - z * L1.kz];
  // depth grid
  ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let z = 0; z <= ZMAX; z++) {
    const [, y] = P(0, z);
    ctx.strokeStyle = z % 2 ? "#eef1f4" : "#dde2e7"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(52, y); ctx.lineTo(s.w - 14, y); ctx.stroke();
    if (z % 2 === 0) { ctx.fillStyle = "#59636e"; ctx.fillText(`${z} m`, 38, y); }
  }
  const [X, Z] = S1.P, B = S1.B, cams = [[-B / 2, BLUE], [B / 2, ORANGE]], dx = (2 * S1.sd) / S1.f;
  // wedges: the rays through the point's pixel ±2σ_d, from each camera, out to ZMAX
  for (const [c, col] of cams) {
    const xn = (X - c) / Z;
    ctx.fillStyle = col === BLUE ? "rgba(36,87,214,.16)" : "rgba(217,130,43,.18)";
    ctx.beginPath(); ctx.moveTo(...P(c, 0)); ctx.lineTo(...P(c + ZMAX * (xn - dx), ZMAX)); ctx.lineTo(...P(c + ZMAX * (xn + dx), ZMAX)); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = col; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(...P(c, 0)); ctx.lineTo(...P(c + ZMAX * xn, ZMAX)); ctx.stroke();
  }
  // depths a whole-pixel disparity can express, along the line of sight from the midpoint
  if (S1.ticks) {
    ctx.strokeStyle = INK; ctx.lineWidth = 1;
    let last = null;
    for (let n = 1; n < 2000; n++) {
      const zn = (S1.f * B) / n;
      if (zn > ZMAX) continue;
      const q = P((X * zn) / Z, zn);
      if (last && Math.abs(last[1] - q[1]) < 3) break;
      ctx.beginPath(); ctx.moveTo(q[0] - 5, q[1]); ctx.lineTo(q[0] + 5, q[1]); ctx.stroke();
      last = q;
    }
  }
  // the ±2σ depth range
  const d = (S1.f * B) / Z, zn = (S1.f * B) / (d + 2 * S1.sd), zf = d > 2 * S1.sd ? Math.min(ZMAX, (S1.f * B) / (d - 2 * S1.sd)) : ZMAX;
  ctx.strokeStyle = RED; ctx.lineWidth = 5; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(...P((X * zn) / Z, zn)); ctx.lineTo(...P((X * zf) / Z, zf)); ctx.stroke(); ctx.lineCap = "butt";
  // the same range on the depth axis
  const ya = P(0, zn)[1], yb = P(0, zf)[1];
  ctx.fillStyle = "rgba(209,36,47,.85)"; ctx.fillRect(42, Math.min(ya, yb) - 1, 7, Math.max(2, Math.abs(ya - yb) + 2));
  // cameras and the point
  for (const [c, col] of cams) {
    const [x, y] = P(c, 0);
    ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(x, y - 2); ctx.lineTo(x - 7, y + 12); ctx.lineTo(x + 7, y + 12); ctx.closePath(); ctx.fill();
  }
  ctx.strokeStyle = GREY; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(...P(-B / 2, 0)); ctx.lineTo(...P(B / 2, 0)); ctx.stroke();
  ctx.fillStyle = "#59636e"; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.font = "11px system-ui";
  ctx.fillText(`B = ${num(B * 100, 0)} cm`, P(B / 2, 0)[0] + 12, P(0, 0)[1] + 2);
  const [px, py] = P(X, Z);
  ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px, py, 9, 0, 7); ctx.stroke();
  ctx.fillStyle = INK; ctx.font = "600 12px system-ui"; ctx.textBaseline = "bottom";
  ctx.fillText(`d = ${num(d, 1)} px`, px + 13, py - 6);
}

// ==========================================================================
// Tab 2: Block matching

const W2 = 200, H2 = 150, F2 = 250, B2 = 0.12, MAXD = 32;
const S2 = { w: 7, noise: 0.01, tex: 1, lr: true, err: false, probe: [110, 80], seed: 1 };
let base2 = null;
function cost2(Lm, Rm, w, dir) {
  // dir = +1: left against right (right column u - d); -1: right against left (left column x + d)
  const N = W2 * H2, r = w >> 1, vol = new Float32Array(N * (MAXD + 1)), tmp = new Float64Array(N), row = new Float64Array(W2 + 1), col = new Float64Array(H2 + 1), ad = new Float64Array(N);
  for (let d = 0; d <= MAXD; d++) {
    for (let v = 0; v < H2; v++) for (let u = 0; u < W2; u++) {
      const x = Math.min(W2 - 1, Math.max(0, u - dir * d));
      ad[v * W2 + u] = Math.abs(Lm[v * W2 + u] - Rm[v * W2 + x]);
    }
    for (let v = 0; v < H2; v++) {                     // horizontal box sums, edges extended
      row[0] = 0;
      for (let u = 0; u < W2; u++) row[u + 1] = row[u] + ad[v * W2 + u];
      for (let u = 0; u < W2; u++) {
        let s = 0;
        const a = u - r, b = u + r;
        s = row[Math.min(W2, b + 1)] - row[Math.max(0, a)];
        if (a < 0) s += -a * ad[v * W2];
        if (b > W2 - 1) s += (b - W2 + 1) * ad[v * W2 + W2 - 1];
        tmp[v * W2 + u] = s;
      }
    }
    for (let u = 0; u < W2; u++) {                     // vertical
      col[0] = 0;
      for (let v = 0; v < H2; v++) col[v + 1] = col[v] + tmp[v * W2 + u];
      for (let v = 0; v < H2; v++) {
        const a = v - r, b = v + r;
        let s = col[Math.min(H2, b + 1)] - col[Math.max(0, a)];
        if (a < 0) s += -a * tmp[u];
        if (b > H2 - 1) s += (b - H2 + 1) * tmp[(H2 - 1) * W2 + u];
        vol[(v * W2 + u) * (MAXD + 1) + d] = s / (w * w);
      }
    }
  }
  return vol;
}
function compute2() {
  if (!base2) {
    const pl = camPose(0, 0, 1, 10), pr = { ...pl, C: pl.C.map((c, k) => c + B2 * pl.xc[k]) };
    base2 = { L: renderView(pl, F2, W2, H2), R: renderView(pr, F2, W2, H2) };
  }
  const r = rng(S2.seed * 977 + Math.round(S2.noise * 1e4));
  const img = (V) => {
    const out = new Float32Array(W2 * H2);
    for (let i = 0; i < out.length; i++) {
      const k = V.id[i];
      out[i] = (k === 0 ? 0.05 : k === 6 ? 0.62 : ALB[k][0] + ALB[k][1] * (0.5 + S2.tex * (V.T[i] - 0.5))) + S2.noise * r.n();
    }
    return out;
  };
  const Lm = img(base2.L), Rm = img(base2.R);
  const vol = cost2(Lm, Rm, S2.w, 1), volR = cost2(Rm, Lm, S2.w, -1), D = MAXD + 1;
  const disp = new Float32Array(W2 * H2), dI = new Int16Array(W2 * H2), dR = new Int16Array(W2 * H2);
  for (let i = 0; i < W2 * H2; i++) {
    let best = 0, bestR = 0;
    for (let d = 1; d < D; d++) { if (vol[i * D + d] < vol[i * D + best]) best = d; if (volR[i * D + d] < volR[i * D + bestR]) bestR = d; }
    dI[i] = best; dR[i] = bestR;
    let off = 0;
    if (best > 0 && best < MAXD) {
      const cm = vol[i * D + best - 1], c0 = vol[i * D + best], cp = vol[i * D + best + 1], den = cm - 2 * c0 + cp;
      if (den > 1e-12) off = Math.max(-0.5, Math.min(0.5, (cm - cp) / (2 * den)));
    }
    disp[i] = best + off;
  }
  const ok = new Uint8Array(W2 * H2);
  let nv = 0, nbad = 0, nkept = 0, nbadKept = 0, npo = 0, npoBad = 0, npoKept = 0;
  for (let v = 0; v < H2; v++) for (let u = 0; u < W2; u++) {
    const i = v * W2 + u, x = u - dI[i];
    ok[i] = x >= 0 && Math.abs(dI[i] - dR[v * W2 + x]) <= 1 ? 1 : 0;
    const Z = base2.L.Z[i];
    if (!(Z > 0) || u < MAXD) continue;
    const bad = Math.abs(disp[i] - (F2 * B2) / Z) > 1;
    nv++; nbad += bad; if (ok[i]) { nkept++; nbadKept += bad; }
    if (base2.L.id[i] === 6) { npo++; npoBad += bad; npoKept += ok[i]; }
  }
  Object.assign(S2, { Lm, Rm, vol, disp, ok, stats: { nv, nbad, nkept, nbadKept, npo, npoBad, npoKept } });
  refresh2();
  stage.draw();
}
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st || !S2.stats) return;
  const { nv, nbad, nkept, nbadKept, npo, npoBad, npoKept } = S2.stats, [u, v] = S2.probe, i = v * W2 + u, Z = base2.L.Z[i];
  const tru = Z > 0 ? (F2 * B2) / Z : NaN;
  st.innerHTML = `<div class="stats"><span class="hd">pixel</span><span>(${u}, ${v})</span><span>${NAMES[base2.L.id[i]] || "-"}</span>
    <span class="hd">disparity</span><span>${num(S2.disp[i], 2)} px</span><span>true ${isFinite(tru) ? num(tru, 2) : "-"}</span>
    <span class="hd">bad (&gt;1 px)</span><span>${num((100 * nbad) / nv, 1)} %</span><span>all pixels</span>
    ${S2.lr ? `<span class="hd">L-R check</span><span>${num((100 * nbadKept) / nkept, 1)} % bad</span><span>keeps ${num((100 * nkept) / nv, 0)} %</span>` : ""}
    <span class="hd">poster</span><span>${num((100 * npoBad) / npo, 0)} % bad</span><span>${S2.lr ? `${num((100 * npoKept) / npo, 0)} % kept` : ""}</span></div>`;
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Block matching</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">For each left pixel, slide its window along the same row of the right image and keep the disparity with the smallest mean absolute difference. <b>Click the left image</b> to see one pixel's cost curve.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="t2"></div>
    <div id="st2"></div>
    <p class="note">A 3×3 window is noisy; 15×15 is smooth but smears the boxes' edges onto the wall. On the blank poster the cost curve is flat and the minimum is luck. Turn <b>texture</b> down and the whole scene becomes a poster: why depth cameras project their own pattern.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "window", min: 3, max: 21, step: 2, value: S2.w, unit: " px", decimals: 0, onInput: (v) => { S2.w = v; compute2(); } });
  slider(sl, { label: "texture", min: 0, max: 1.5, step: 0.05, value: S2.tex, decimals: 2, onInput: (v) => { S2.tex = v; compute2(); } });
  slider(sl, { label: "noise", min: 0, max: 0.1, step: 0.005, value: S2.noise, decimals: 3, color: RED, onInput: (v) => { S2.noise = v; compute2(); } });
  const t2 = panel.querySelector("#t2");
  toggle(t2, "L-R check", S2.lr, (v) => { S2.lr = v; refresh2(); stage.draw(); });
  toggle(t2, "show errors", S2.err, (v) => { S2.err = v; stage.draw(); });
  caption.innerHTML = `<b>Matching</b>: the left and right images, the disparity map (bright = near; white = rejected) and the cost along the row for the <span style="color:${RED}">clicked pixel</span>.`;
  hint.textContent = "Click the left image";
  ptr = {
    down(p) { const q = toImg2(p); if (q) { drag = {}; S2.probe = q; refresh2(); stage.draw(); } },
    move(p) { if (!drag) return; const q = toImg2(p); if (q) { S2.probe = q; refresh2(); stage.draw(); } },
    up() {},
  };
  compute2();
}
const L2 = {};
const toImg2 = (p) => {
  for (const key of ["left", "disp"]) {
    const L = L2[key];
    if (!L) continue;
    const u = Math.floor((p[0] - L.x) / L2.k), v = Math.floor((p[1] - L.y) / L2.k);
    if (u >= 0 && v >= 0 && u < W2 && v < H2) return [u, v];
  }
  return null;
};
const off2 = document.createElement("canvas"); off2.width = W2; off2.height = H2;
function blit(ctx, fill, x, y, k) {
  const c = off2.getContext("2d"), im = c.createImageData(W2, H2);
  for (let i = 0; i < W2 * H2; i++) { const [r, g, b] = fill(i); im.data[4 * i] = r; im.data[4 * i + 1] = g; im.data[4 * i + 2] = b; im.data[4 * i + 3] = 255; }
  c.putImageData(im, 0, 0);
  ctx.imageSmoothingEnabled = false; ctx.drawImage(off2, x, y, W2 * k, H2 * k);
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(x, y, W2 * k, H2 * k);
}
function draw2(s) {
  if (!S2.disp) return;
  const { ctx } = s, top = 96, gap = 16, pad = 14, lab = 16;
  const k = Math.min((s.w - 2 * pad - gap) / (2 * W2), (s.h - top - pad - gap - 2 * lab) / (2 * H2));
  const w = W2 * k, h = H2 * k, x0 = (s.w - 2 * w - gap) / 2, y1 = top + lab, y2 = y1 + h + gap + lab;
  L2.k = k; L2.left = { x: x0, y: y1 }; L2.right = { x: x0 + w + gap, y: y1 }; L2.disp = { x: x0, y: y2 };
  ctx.font = "600 12px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText("left image", x0, y1 - 5); ctx.fillText("right image (12 cm to the right)", x0 + w + gap, y1 - 5);
  ctx.fillText(`disparity, ${S2.w}×${S2.w} windows${S2.lr ? ", after the L-R check" : ""}`, x0, y2 - 5);
  ctx.fillText("cost along the row", x0 + w + gap, y2 - 5);
  const g = (v) => { const c = Math.round(255 * Math.min(1, Math.max(0, v))); return [c, c, c]; };
  blit(ctx, (i) => g(S2.Lm[i]), x0, y1, k);
  blit(ctx, (i) => g(S2.Rm[i]), x0 + w + gap, y1, k);
  const dmin = 4, dmax = 20;
  blit(ctx, (i) => {
    const u = i % W2, Z = base2.L.Z[i];
    if (u < MAXD) return [235, 238, 241];
    if (S2.lr && !S2.ok[i]) return [255, 255, 255];
    if (S2.err && Z > 0 && Math.abs(S2.disp[i] - (F2 * B2) / Z) > 1) return [209, 36, 47];
    return viridis((S2.disp[i] - dmin) / (dmax - dmin));
  }, x0, y2, k);
  // the strip with no full search range
  ctx.fillStyle = "#59636e"; ctx.font = "10px system-ui"; ctx.save(); ctx.translate(x0 + (MAXD * k) / 2, y2 + h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("no room to search", 0, 3); ctx.restore();
  // probe: the window on the left, the search range and the best match on the right
  const [u, v] = S2.probe, r = S2.w >> 1, i = v * W2 + u, best = Math.round(S2.disp[i]);
  ctx.strokeStyle = RED; ctx.lineWidth = 2;
  ctx.strokeRect(x0 + (u - r) * k, y1 + (v - r) * k, S2.w * k, S2.w * k);
  ctx.strokeRect(x0 + (u - r) * k, y2 + (v - r) * k, S2.w * k, S2.w * k);
  const xr = x0 + w + gap;
  ctx.fillStyle = "rgba(209,36,47,.18)"; ctx.fillRect(xr + Math.max(0, u - MAXD - r) * k, y1 + (v - r) * k, (Math.min(u, MAXD) + S2.w) * k, S2.w * k);
  ctx.strokeRect(xr + (u - best - r) * k, y1 + (v - r) * k, S2.w * k, S2.w * k);
  // cost curve
  const cx = xr, cy = y2, cw = w, ch = h, D = MAXD + 1, cost = Array.from({ length: D }, (_, d) => S2.vol[i * D + d]);
  const cmax = Math.max(...cost) * 1.08 || 1, X = (d) => cx + 30 + ((cw - 40) * d) / MAXD, Y = (c) => cy + ch - 18 - ((ch - 28) * c) / cmax;
  ctx.fillStyle = "#f6f7f9"; ctx.fillRect(cx, cy, cw, ch); ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(cx, cy, cw, ch);
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let d = 0; d <= MAXD; d += 8) ctx.fillText(d, X(d), cy + ch - 14);
  ctx.textAlign = "right"; ctx.fillText("d (px)", cx + cw - 4, cy + ch - 28);
  const Z = base2.L.Z[i];
  if (Z > 0) { const dt = (F2 * B2) / Z; ctx.strokeStyle = GREEN; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X(dt), cy + 6); ctx.lineTo(X(dt), cy + ch - 18); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = GREEN; ctx.textAlign = "left"; ctx.fillText("true", X(dt) + 3, cy + 6); }
  ctx.strokeStyle = INK; ctx.lineWidth = 1.6; ctx.beginPath();
  cost.forEach((c, d) => (d ? ctx.lineTo(X(d), Y(c)) : ctx.moveTo(X(d), Y(c)))); ctx.stroke();
  ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(X(S2.disp[i]), Y(cost[best]), 4.5, 0, 7); ctx.fill();
}

// ==========================================================================
// Tab 3: Point cloud

const W3 = 160, H3 = 120, F3 = 140, POSE3 = camPose(0, 0.5, 1.2, 25);
const S3 = { voxel: 0.05, noise: 1, thr: 0.08, rad: 0.08, view: 2, normals: false, yaw: -28, el: 28, seed: 1 };
let base3 = null;
const CLC = [BLUE, GREEN, ORANGE, PURPLE, "#bf3989", "#0a7ea4"];
function compute3() {
  if (!base3) base3 = renderView(POSE3, F3, W3, H3);
  const r = rng(S3.seed * 131 + Math.round(S3.noise * 100)), cx = (W3 - 1) / 2, cy = (H3 - 1) / 2, raw = [];
  for (let v = 0; v < H3; v++) for (let u = 0; u < W3; u++) {
    const i = v * W3 + u, Z0 = base3.Z[i];
    if (!(Z0 > 0) || Z0 > 6) continue;
    const Z = Z0 + S3.noise * 0.0015 * Z0 * Z0 * r.n(), xn = (u - cx) / F3, yn = (v - cy) / F3;
    const P = [0, 1, 2].map((k) => POSE3.C[k] + Z * (POSE3.xc[k] * xn + POSE3.yc[k] * yn + POSE3.zc[k]));
    if (Math.abs(P[0]) <= 2) raw.push([P, base3.id[i] === 6 ? 2 : base3.id[i]]);
  }
  // voxel downsampling
  const vs = S3.voxel, cells = new Map();
  for (const [P, id] of raw) {
    const key = (Math.floor(P[0] / vs) + 512) * 1048576 + (Math.floor(P[1] / vs) + 512) * 1024 + (Math.floor(P[2] / vs) + 512);
    let c = cells.get(key);
    if (!c) { c = { s: [0, 0, 0], n: 0, id }; cells.set(key, c); }
    c.s[0] += P[0]; c.s[1] += P[1]; c.s[2] += P[2]; c.n++;
  }
  const pts = [], ids = [];
  for (const c of cells.values()) { pts.push(c.s.map((v) => v / c.n)); ids.push(c.id); }
  const N = pts.length, label = new Int16Array(N).fill(-1);       // -1 rest, 0 plane 1, 1 plane 2, 10+ clusters
  // two RANSAC planes
  const rr = rng(S3.seed * 7 + 3), planes = [];
  for (let pl = 0; pl < 2; pl++) {
    const rest = []; for (let i = 0; i < N; i++) if (label[i] === -1) rest.push(i);
    let bestN = 0, best = null;
    for (let it = 0; it < 200; it++) {
      const a = pts[rest[Math.floor(rr.u() * rest.length)]], b = pts[rest[Math.floor(rr.u() * rest.length)]], c = pts[rest[Math.floor(rr.u() * rest.length)]];
      const n = cross(sub(b, a), sub(c, a)), l = nrm(n);
      if (l < 1e-9) continue;
      const nu = n.map((x) => x / l), d0 = -dot(nu, a);
      let cnt = 0; for (const j of rest) if (Math.abs(dot(nu, pts[j]) + d0) < S3.thr) cnt++;
      if (cnt > bestN) { bestN = cnt; best = [nu, d0]; }
    }
    if (!best) break;
    // refit to the inliers, then recount
    const inl = rest.filter((j) => Math.abs(dot(best[0], pts[j]) + best[1]) < S3.thr), m = [0, 0, 0];
    for (const j of inl) for (let k = 0; k < 3; k++) m[k] += pts[j][k] / inl.length;
    const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const j of inl) { const q = sub(pts[j], m); for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) C[a][b] += q[a] * q[b]; }
    let n = eig3(C).V[0];
    if (dot(n, sub(POSE3.C, m)) < 0) n = n.map((x) => -x);
    const d0 = -dot(n, m);
    let cnt = 0; const tally = {};
    for (const j of rest) if (Math.abs(dot(n, pts[j]) + d0) < S3.thr) { label[j] = pl; cnt++; tally[ids[j]] = (tally[ids[j]] || 0) + 1; }
    const kind = Math.abs(n[2]) > 0.9 ? "floor" : Math.abs(n[1]) > 0.9 ? "wall" : "tilted";
    planes.push({ n, d: d0, cnt, kind });
  }
  // Euclidean clusters of the rest, with a grid of cells the size of the radius
  const R = S3.rad, grid = new Map(), gk = (a, b, c) => (a + 512) * 1048576 + (b + 512) * 1024 + (c + 512);
  for (let i = 0; i < N; i++) if (label[i] === -1) {
    const key = gk(Math.floor(pts[i][0] / R), Math.floor(pts[i][1] / R), Math.floor(pts[i][2] / R));
    (grid.get(key) || grid.set(key, []).get(key)).push(i);
  }
  const seen = new Uint8Array(N), clusters = [];
  for (let s = 0; s < N; s++) {
    if (label[s] !== -1 || seen[s]) continue;
    seen[s] = 1; const stack = [s], mem = [s];
    while (stack.length) {
      const i = stack.pop(), p = pts[i], a = Math.floor(p[0] / R), b = Math.floor(p[1] / R), c = Math.floor(p[2] / R);
      for (let da = -1; da <= 1; da++) for (let db = -1; db <= 1; db++) for (let dc = -1; dc <= 1; dc++) {
        const list = grid.get(gk(a + da, b + db, c + dc));
        if (!list) continue;
        for (const j of list) if (!seen[j] && (pts[j][0] - p[0]) ** 2 + (pts[j][1] - p[1]) ** 2 + (pts[j][2] - p[2]) ** 2 <= R * R) { seen[j] = 1; stack.push(j); mem.push(j); }
      }
    }
    clusters.push(mem);
  }
  clusters.sort((a, b) => b.length - a.length);
  const objs = clusters.filter((c) => c.length >= 15), scraps = clusters.length - objs.length;
  objs.forEach((c, k) => c.forEach((i) => (label[i] = 10 + k)));
  const info = objs.map((c) => {
    const zs = c.map((i) => pts[i][2]).sort((a, b) => a - b), tally = {};
    c.forEach((i) => (tally[ids[i]] = (tally[ids[i]] || 0) + 1));
    const main = +Object.keys(tally).sort((a, b) => tally[b] - tally[a])[0];
    return { n: c.length, top: zs[Math.floor(0.98 * (zs.length - 1))], name: NAMES[main], x: c.reduce((s, i) => s + pts[i][0], 0) / c.length, y: c.reduce((s, i) => s + pts[i][1], 0) / c.length };
  });
  Object.assign(S3, { raw: raw.length, pts, ids, label, planes, info, scraps, nrmv: null });
  if (S3.normals) normals3();
  refresh3();
  stage.draw();
}
function normals3(k = 10) {
  const pts = S3.pts, N = pts.length, R = 2.2 * S3.voxel, grid = new Map(), gk = (a, b, c) => (a + 512) * 1048576 + (b + 512) * 1024 + (c + 512);
  for (let i = 0; i < N; i++) { const key = gk(Math.floor(pts[i][0] / R), Math.floor(pts[i][1] / R), Math.floor(pts[i][2] / R)); (grid.get(key) || grid.set(key, []).get(key)).push(i); }
  const out = new Array(N);
  for (let i = 0; i < N; i++) {
    const p = pts[i], a = Math.floor(p[0] / R), b = Math.floor(p[1] / R), c = Math.floor(p[2] / R), cand = [];
    for (let da = -1; da <= 1; da++) for (let db = -1; db <= 1; db++) for (let dc = -1; dc <= 1; dc++) {
      const list = grid.get(gk(a + da, b + db, c + dc));
      if (list) for (const j of list) cand.push([(pts[j][0] - p[0]) ** 2 + (pts[j][1] - p[1]) ** 2 + (pts[j][2] - p[2]) ** 2, j]);
    }
    cand.sort((x, y) => x[0] - y[0]);
    const nb = cand.slice(0, k).map((x) => pts[x[1]]);
    if (nb.length < 3) { out[i] = null; continue; }
    const m = [0, 1, 2].map((q) => nb.reduce((s, v) => s + v[q], 0) / nb.length), C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const v of nb) { const q = sub(v, m); for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) C[x][y] += q[x] * q[y]; }
    let n = eig3(C).V[0];
    if (dot(n, sub(POSE3.C, p)) < 0) n = n.map((x) => -x);
    out[i] = n;
  }
  S3.nrmv = out;
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st || !S3.pts) return;
  const rows = [["points", `${S3.raw}`, `→ ${S3.pts.length} voxels`]];
  S3.planes.forEach((p, k) => rows.push([`plane ${k + 1}`, `${p.cnt} pts`, `${p.kind}, n<sub>z</sub> ${num(p.n[2], 2)}`]));
  S3.info.slice(0, 5).forEach((o, k) => rows.push([`<span style="color:${CLC[k % CLC.length]}">object ${k + 1}</span>`, o.name, `${o.n} pts, top ${num(o.top, 2)}`]));
  rows.push(["scraps", `${S3.scraps}`, "under 15 pts"]);
  st.innerHTML = `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function buildTab3() {
  panel.innerHTML = `
    <h2>From depth image to objects</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A depth camera 1.2 m up, tilted 25° down, 160×120 pixels. Back-project every pixel, average them into voxels, take out the two biggest planes with RANSAC, and group what is left by distance. <b>Drag</b> to turn the view.</p>
    <div class="btn-row" id="v3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="t3"></div>
    <div id="st3"></div>
    <p class="note">Shrink <b>thresh</b> towards the far wall's noise (about 4 cm at 5 m) and the wall breaks into scraps. Grow <b>radius</b> past the gap between the ball and the near box (about 15 cm) and they become one object. Make the <b>voxel</b> bigger than the radius and every object falls apart: the radius must bridge the spacing between points.</p>`;
  segmented(panel.querySelector("#v3"), ["Points", "Planes", "Objects"], S3.view, (i) => { S3.view = i; stage.draw(); });
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "voxel", min: 0.02, max: 0.15, step: 0.01, value: S3.voxel, unit: " m", decimals: 2, onInput: (v) => { S3.voxel = v; compute3(); } });
  slider(sl, { label: "noise", min: 0, max: 3, step: 0.1, value: S3.noise, unit: "×", decimals: 1, color: RED, onInput: (v) => { S3.noise = v; compute3(); } });
  slider(sl, { label: "thresh", min: 0.01, max: 0.12, step: 0.005, value: S3.thr, unit: " m", decimals: 3, onInput: (v) => { S3.thr = v; compute3(); } });
  slider(sl, { label: "radius", min: 0.03, max: 0.3, step: 0.01, value: S3.rad, unit: " m", decimals: 2, onInput: (v) => { S3.rad = v; compute3(); } });
  toggle(panel.querySelector("#t3"), "normals", S3.normals, (v) => { S3.normals = v; if (v && !S3.nrmv) normals3(); stage.draw(); });
  caption.innerHTML = `<b>Cloud</b>: <i>Points</i> coloured by height; <i>Planes</i> shows RANSAC's two planes (grey); <i>Objects</i> colours each cluster. Noise is 1.5 mm × Z² per unit.`;
  hint.textContent = "Drag to turn the view";
  ptr = {
    down(p) { drag = { p, yaw: S3.yaw, el: S3.el }; },
    move(p) { if (!drag) return; S3.yaw = drag.yaw + (p[0] - drag.p[0]) * 0.4; S3.el = Math.max(5, Math.min(85, drag.el + (p[1] - drag.p[1]) * 0.3)); stage.draw(); },
    up() {},
  };
  compute3();
}
function draw3(s) {
  if (!S3.pts) return;
  const { ctx } = s, top = 96, T = [0, 3.0, 0.6], r = 5.6, yw = S3.yaw * D2R, el = S3.el * D2R;
  const eye = [T[0] - r * Math.sin(yw) * Math.cos(el), T[1] - r * Math.cos(yw) * Math.cos(el), T[2] + r * Math.sin(el)];
  const fw = unit(sub(T, eye)), rt = unit(cross(fw, [0, 0, 1])), up = cross(rt, fw);
  const F = Math.min(s.w, s.h - top) * 1.3, cx = s.w / 2, cy = top + (s.h - top) / 2;
  const proj = (P) => { const q = sub(P, eye), z = dot(q, fw); return [cx + (F * dot(q, rt)) / z, cy - (F * dot(q, up)) / z, z]; };
  // floor outline and the camera
  ctx.strokeStyle = "#dde2e7"; ctx.lineWidth = 1;
  for (let x = -2; x <= 2.001; x += 0.5) { ctx.beginPath(); ctx.moveTo(...proj([x, 1, 0]).slice(0, 2)); ctx.lineTo(...proj([x, 5, 0]).slice(0, 2)); ctx.stroke(); }
  for (let y = 1; y <= 5.001; y += 0.5) { ctx.beginPath(); ctx.moveTo(...proj([-2, y, 0]).slice(0, 2)); ctx.lineTo(...proj([2, y, 0]).slice(0, 2)); ctx.stroke(); }
  const order = S3.pts.map((P, i) => [proj(P), i]).sort((a, b) => b[0][2] - a[0][2]);
  const sz = Math.max(2, Math.min(6, S3.voxel * 60));
  for (const [[x, y], i] of order) {
    const lab = S3.label[i];
    let col;
    if (S3.view === 0) { const [rr, gg, bb] = viridis(S3.pts[i][2] / 1.6); col = `rgb(${rr},${gg},${bb})`; }
    else if (S3.view === 1) col = lab === 0 ? "#b7bec7" : lab === 1 ? "#d5dae0" : "#3a4048";
    else col = lab >= 10 ? CLC[(lab - 10) % CLC.length] : lab === -1 ? "#3a4048" : "#e3e7eb";
    ctx.fillStyle = col; ctx.fillRect(x - sz / 2, y - sz / 2, sz, sz);
  }
  if (S3.normals && S3.nrmv) {
    ctx.strokeStyle = RED; ctx.lineWidth = 1;
    S3.pts.forEach((P, i) => {
      const n = S3.nrmv[i];
      if (!n || i % 5) return;
      const a = proj(P), b = proj(P.map((v, k) => v + 0.1 * n[k]));
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    });
  }
  // the depth camera and its view direction
  const c = proj(POSE3.C), c2 = proj(POSE3.C.map((v, k) => v + 0.5 * POSE3.zc[k]));
  ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(c2[0], c2[1]); ctx.stroke();
  ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(c[0], c[1], 5, 0, 7); ctx.fill();
  ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText("depth camera", c[0] - 9, c[1]);
}

// ==========================================================================
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { ptr.down(pos(e)); if (drag) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => ptr.move(pos(e)));
const up = () => { if (drag) { ptr.up(); drag = null; } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Stereo", "Matching", "Cloud"], (i) => {
  drag = null;
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#matching": 1, "#cloud": 2 }[location.hash] ?? 0);
reportHeight();
