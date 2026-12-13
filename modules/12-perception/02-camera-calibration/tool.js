// Calibration Lab: Lesson 12.2
//   Tab 1  "Views"   place a checkerboard in front of a camera, collect views, calibrate (Zhang + Levenberg-Marquardt);
//                    residuals and the map error over the whole image
//   Tab 2  "Refine"  Levenberg-Marquardt one iteration at a time, from Zhang's closed form
//   Tab 3  "DLT"     a 3D rig: P by the DLT, K by RQ; normalization, units and lens distortion

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", GREY = "#9aa2ad";
const IW = 640, IH = 480, D2R = Math.PI / 180;
const KT = { fx: 520, fy: 515, cx: 325, cy: 242 }, DT = [-0.25, 0.08];
let tab = 0;

// ------------------------------------------------------------------ small linear algebra
const zeros = (m, n) => Array.from({ length: m }, () => new Float64Array(n));
const mat3 = (a) => [[a[0], a[1], a[2]], [a[3], a[4], a[5]], [a[6], a[7], a[8]]];
const mm = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const mv = (A, x) => A.map((r) => r.reduce((s, v, k) => s + v * x[k], 0));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const nrm = (a) => Math.hypot(...a);
const det3 = (M) => M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
function solve(A, b) {                                  // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-300;
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / d; if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / (M[r][r] || 1e-300); }
  return x;
}
// one-sided Jacobi SVD (Hestenes): the right singular vector with the smallest singular value, and the singular values
function svdNull(A) {
  const m = A.length, n = A[0].length, U = A.map((r) => Float64Array.from(r)), V = zeros(n, n);
  for (let i = 0; i < n; i++) V[i][i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n - 1; i++) for (let j = i + 1; j < n; j++) {
      let a = 0, b = 0, g = 0;
      for (let k = 0; k < m; k++) { a += U[k][i] * U[k][i]; b += U[k][j] * U[k][j]; g += U[k][i] * U[k][j]; }
      if (Math.abs(g) <= 1e-15 * Math.sqrt(a * b) || g === 0) continue;
      off = Math.max(off, Math.abs(g) / Math.sqrt(a * b));
      const z = (b - a) / (2 * g), t = Math.sign(z || 1) / (Math.abs(z) + Math.sqrt(1 + z * z)), c = 1 / Math.sqrt(1 + t * t), s = c * t;
      for (let k = 0; k < m; k++) { const x = U[k][i], y = U[k][j]; U[k][i] = c * x - s * y; U[k][j] = s * x + c * y; }
      for (let k = 0; k < n; k++) { const x = V[k][i], y = V[k][j]; V[k][i] = c * x - s * y; V[k][j] = s * x + c * y; }
    }
    if (off < 1e-14) break;
  }
  const sv = Array.from({ length: n }, (_, j) => Math.sqrt(U.reduce((s, r) => s + r[j] * r[j], 0)));
  let jm = 0; sv.forEach((v, j) => { if (v < sv[jm]) jm = j; });
  const sorted = [...sv].sort((a, b) => b - a);
  return { v: Array.from({ length: n }, (_, k) => V[k][jm]), sv: sorted };
}
function rod(w) {
  const th = nrm(w);
  if (th < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const k = w.map((v) => v / th), K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], K2 = mm(K, K);
  return [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) + Math.sin(th) * K[i][j] + (1 - Math.cos(th)) * K2[i][j]));
}
function rodLog(R) {
  const th = Math.acos(Math.min(1, Math.max(-1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2)));
  if (th < 1e-12) return [0, 0, 0];
  const v = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]];
  return v.map((x) => (th * x) / (2 * Math.sin(th)));
}
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}
const R0 = rng(12345);

// ------------------------------------------------------------------ the camera model
// K as {fx, fy, cx, cy}; dist an array of radial coefficients; a pose {R, t}
function distortN(x, y, d) { const r2 = x * x + y * y; let f = 1, p = 1; for (const k of d) { p *= r2; f += k * p; } return [x * f, y * f]; }
function undistortN(x, y, d) { let a = x, b = y; for (let i = 0; i < 30; i++) { const r2 = a * a + b * b; let f = 1, p = 1; for (const k of d) { p *= r2; f += k * p; } a = x / f; b = y / f; } return [a, b]; }
function proj(K, d, pose, X) {
  const c = mv(pose.R, X).map((v, i) => v + pose.t[i]);
  if (c[2] <= 1e-6) return null;
  const [x, y] = distortN(c[0] / c[2], c[1] / c[2], d);
  return [K.fx * x + K.cx, K.fy * y + K.cy];
}
const BOARD = (() => { const P = []; for (let r = 0; r < 6; r++) for (let c = 0; c < 9; c++) P.push([(c - 4) * 0.03, (r - 2.5) * 0.03]); return P; })();
const projBoard = (K, d, pose) => BOARD.map(([x, y]) => proj(K, d, pose, [x, y, 0]));
const inside = (pts) => pts.every((p) => p && p[0] > 5 && p[1] > 5 && p[0] < IW - 6 && p[1] < IH - 6);

// ------------------------------------------------------------------ calibration (the lesson, in code)
function normalize(P) {
  const d = P[0].length, c = new Array(d).fill(0);
  P.forEach((p) => p.forEach((v, i) => (c[i] += v / P.length)));
  const md = P.reduce((s, p) => s + Math.hypot(...p.map((v, i) => v - c[i])), 0) / P.length, s = Math.sqrt(d) / md;
  return { Q: P.map((p) => p.map((v, i) => (v - c[i]) * s)), s, c };
}
function homography(xy, uv) {
  const A = normalize(xy), B = normalize(uv), rows = [];
  A.Q.forEach(([x, y], i) => { const [u, v] = B.Q[i]; rows.push([x, y, 1, 0, 0, 0, -u * x, -u * y, -u]); rows.push([0, 0, 0, x, y, 1, -v * x, -v * y, -v]); });
  const Hn = mat3(svdNull(rows).v);
  const T1 = [[A.s, 0, -A.s * A.c[0]], [0, A.s, -A.s * A.c[1]], [0, 0, 1]];
  const T2i = [[1 / B.s, 0, B.c[0]], [0, 1 / B.s, B.c[1]], [0, 0, 1]];
  const Hm = mm(mm(T2i, Hn), T1);
  return Hm.map((r) => r.map((v) => v / Hm[2][2]));
}
function zv(Hm, i, j) {
  const a = [Hm[0][i], Hm[1][i], Hm[2][i]], b = [Hm[0][j], Hm[1][j], Hm[2][j]];
  return [a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1], a[2] * b[0] + a[0] * b[2], a[2] * b[1] + a[1] * b[2], a[2] * b[2]];
}
function zhang(Hs) {
  const V = [];
  for (const Hm of Hs) { V.push(zv(Hm, 0, 1)); const a = zv(Hm, 0, 0), b = zv(Hm, 1, 1); V.push(a.map((v, i) => v - b[i])); }
  V.push([0, 10, 0, 0, 0, 0]);
  let b = svdNull(V).v;
  if (b[0] < 0) b = b.map((v) => -v);
  const [B11, B12, B22, B13, B23, B33] = b, den = B11 * B22 - B12 * B12;
  if (den <= 0) return null;
  const v0 = (B12 * B13 - B11 * B23) / den, lam = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11;
  if (lam / B11 <= 0) return null;
  const a = Math.sqrt(lam / B11), be = Math.sqrt((lam * B11) / den), g = (-B12 * a * a * be) / lam;
  return { fx: a, fy: be, cx: (g * v0) / be - (B13 * a * a) / lam, cy: v0 };
}
function poseFromH(K, Hm) {
  const Ki = [[1 / K.fx, 0, -K.cx / K.fx], [0, 1 / K.fy, -K.cy / K.fy], [0, 0, 1]], A = mm(Ki, Hm);
  let lam = 1 / nrm([A[0][0], A[1][0], A[2][0]]);
  if (A[2][2] * lam < 0) lam = -lam;
  const r1 = [0, 1, 2].map((i) => lam * A[i][0]), r2 = [0, 1, 2].map((i) => lam * A[i][1]), r3 = cross(r1, r2);
  // nearest rotation: Gram-Schmidt on r1, r2 (close enough for a starting point)
  const e1 = r1.map((v) => v / nrm(r1)); let e2 = r2.map((v, i) => v - e1[i] * (e1[0] * r2[0] + e1[1] * r2[1] + e1[2] * r2[2])); e2 = e2.map((v) => v / nrm(e2));
  const e3 = cross(e1, e2);
  void r3;
  return { R: [0, 1, 2].map((i) => [e1[i], e2[i], e3[i]]), t: [0, 1, 2].map((i) => lam * A[i][2]) };
}
function rmsOf(K, d, poses, obs) {
  let s = 0, n = 0;
  poses.forEach((p, i) => projBoard(K, d, p).forEach((q, k) => { s += (q[0] - obs[i][k][0]) ** 2 + (q[1] - obs[i][k][1]) ** 2; n++; }));
  return Math.sqrt(s / n);
}
// Levenberg-Marquardt state: parameters [fx fy cx cy d... | (w, t) per view]
function lmInit(obs, nd) {
  const Hs = obs.map((o) => homography(BOARD, o)), K0 = zhang(Hs);
  if (!K0 || !isFinite(K0.fx)) return null;
  const poses = Hs.map((Hm) => poseFromH(K0, Hm));
  const p = [K0.fx, K0.fy, K0.cx, K0.cy, ...new Array(nd).fill(0)];
  poses.forEach(({ R, t }) => p.push(...rodLog(R), ...t));
  const S = { p, nd, obs, lam: 1e-3, K0 };
  S.cost = lmCost(S, p); S.hist = [Math.sqrt(S.cost / (obs.length * BOARD.length))]; S.done = false;
  return S;
}
function lmUnpack(S, p) {
  const K = { fx: p[0], fy: p[1], cx: p[2], cy: p[3] }, d = p.slice(4, 4 + S.nd), o = 4 + S.nd;
  const poses = S.obs.map((_, i) => ({ R: rod(p.slice(o + 6 * i, o + 6 * i + 3)), t: p.slice(o + 6 * i + 3, o + 6 * i + 6) }));
  return { K, d, poses };
}
function viewRes(K, d, pose, ob) { const r = []; projBoard(K, d, pose).forEach((q, k) => { r.push(q[0] - ob[k][0], q[1] - ob[k][1]); }); return r; }
function lmRes(S, p) { const { K, d, poses } = lmUnpack(S, p); return poses.flatMap((ps, i) => viewRes(K, d, ps, S.obs[i])); }
function lmCost(S, p) { return lmRes(S, p).reduce((s, v) => s + v * v, 0); }
function lmStep(S) {
  if (S.done) return;
  const p = S.p, r = lmRes(S, p), n = p.length, m = 2 * BOARD.length, ni = 4 + S.nd, o = ni;
  const J = zeros(r.length, n);
  for (let j = 0; j < ni; j++) {
    const h = 1e-7 * Math.max(1, Math.abs(p[j])), q = p.slice(); q[j] += h;
    const rq = lmRes(S, q); for (let k = 0; k < r.length; k++) J[k][j] = (rq[k] - r[k]) / h;
  }
  const { K, d } = lmUnpack(S, p);
  S.obs.forEach((ob, i) => {
    for (let j = 0; j < 6; j++) {
      const c = o + 6 * i + j, h = 1e-7 * Math.max(1, Math.abs(p[c])), q = p.slice(o + 6 * i, o + 6 * i + 6); q[j] += h;
      const rq = viewRes(K, d, { R: rod(q.slice(0, 3)), t: q.slice(3) }, ob);
      for (let k = 0; k < m; k++) J[i * m + k][c] = (rq[k] - r[i * m + k]) / h;
    }
  });
  const A = zeros(n, n), g = new Array(n).fill(0);
  for (let k = 0; k < r.length; k++) {
    const row = J[k], nzI = [];
    for (let j = 0; j < n; j++) if (row[j] !== 0) nzI.push(j);
    for (const a of nzI) { g[a] += row[a] * r[k]; for (const b of nzI) A[a][b] += row[a] * row[b]; }
  }
  for (;;) {
    const M = A.map((row, i) => Array.from(row, (v, j) => v + (i === j ? S.lam * A[i][i] + 1e-12 : 0)));
    const step = solve(M, g.map((v) => -v)), q = p.map((v, i) => v + step[i]), c = lmCost(S, q);
    if (c < S.cost) { S.p = q; S.cost = c; S.lam = Math.max(S.lam / 10, 1e-12); break; }
    S.lam *= 10;
    if (S.lam > 1e12) { S.done = true; break; }
  }
  const h = Math.sqrt(S.cost / (S.obs.length * BOARD.length));
  if (S.hist.length && S.hist[S.hist.length - 1] - h < 1e-9) S.done = true;
  S.hist.push(h);
}
function calibrate(obs, nd, iters = 40) {
  const S = lmInit(obs, nd);
  if (!S) return null;
  for (let i = 0; i < iters && !S.done; i++) lmStep(S);
  return S;
}
// map error: where the model puts each true ray, against where the true camera does, after the best-fit rotation
const GRID = (() => { const G = []; for (let j = 0; j <= 12; j++) for (let i = 0; i <= 16; i++) G.push([(i * (IW - 1)) / 16, (j * (IH - 1)) / 12]); return G; })();
const RAYS = GRID.map(([u, v]) => { const [x, y] = undistortN((u - KT.cx) / KT.fx, (v - KT.cy) / KT.fy, DT); return [x, y, 1]; });
function mapError(K, d) {
  const px = (w) => { const R = rod(w); return RAYS.map((X) => { const c = mv(R, X), [x, y] = distortN(c[0] / c[2], c[1] / c[2], d); return [K.fx * x + K.cx, K.fy * y + K.cy]; }); };
  const res = (w) => px(w).flatMap((q, i) => [q[0] - GRID[i][0], q[1] - GRID[i][1]]);
  let w = [0, 0, 0];
  for (let it = 0; it < 5; it++) {
    const r = res(w), Jc = [0, 1, 2].map((j) => { const q = w.slice(); q[j] += 1e-6; return res(q).map((v, k) => (v - r[k]) / 1e-6); });
    const A = Jc.map((a) => Jc.map((b) => a.reduce((s, v, k) => s + v * b[k], 0))), g = Jc.map((a) => a.reduce((s, v, k) => s + v * r[k], 0));
    const st = solve(A, g.map((v) => -v)); w = w.map((v, i) => v + st[i]);
  }
  const e = px(w).map((q, i) => Math.hypot(q[0] - GRID[i][0], q[1] - GRID[i][1]));
  return { rms: Math.sqrt(e.reduce((s, v) => s + v * v, 0) / e.length), max: Math.max(...e), e };
}

// ------------------------------------------------------------------ image layout and drawing
const L = {};
function layoutImage(s, top, bottomSpace = 0) {
  const pad = 14, iw = Math.min(s.w - 2 * pad, ((s.h - top - pad - bottomSpace) * IW) / IH);
  L.k = iw / IW; L.iw = iw; L.ih = (iw * IH) / IW; L.ix = (s.w - iw) / 2; L.iy = top;
}
const P = (q) => [L.ix + (q[0] + 0.5) * L.k, L.iy + (q[1] + 0.5) * L.k];
const toImg = (p) => [(p[0] - L.ix) / L.k - 0.5, (p[1] - L.iy) / L.k - 0.5];
function frameImage(ctx) { ctx.fillStyle = "#fff"; ctx.fillRect(L.ix, L.iy, L.iw, L.ih); }
function borderImage(ctx) { ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(L.ix, L.iy, L.iw, L.ih); }
function drawCheckerboard(ctx, pose, alpha = 1) {
  ctx.globalAlpha = alpha;
  for (let r = -1; r < 6; r++) for (let c = -1; c < 9; c++) {
    if ((r + c) % 2) continue;
    const q = [[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]].map(([a, b]) => proj(KT, DT, pose, [(a - 4) * 0.03, (b - 2.5) * 0.03, 0]));
    if (q.some((v) => !v)) continue;
    ctx.fillStyle = INK; ctx.beginPath(); q.forEach((v, i) => (i ? ctx.lineTo(...P(v)) : ctx.moveTo(...P(v)))); ctx.closePath(); ctx.fill();
  }
  const o = [[-5, -3.5], [5, -3.5], [5, 3.5], [-5, 3.5]].map(([a, b]) => proj(KT, DT, pose, [a * 0.03, b * 0.03, 0]));
  if (o.every((v) => v)) { ctx.strokeStyle = GREY; ctx.lineWidth = 1; ctx.beginPath(); o.forEach((v, i) => (i ? ctx.lineTo(...P(v)) : ctx.moveTo(...P(v)))); ctx.closePath(); ctx.stroke(); }
  ctx.globalAlpha = 1;
}
function outline(ctx, obs, col, w = 1.2) {
  const c = [0, 8, 53, 45].map((i) => obs[i]);
  ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath(); c.forEach((v, i) => (i ? ctx.lineTo(...P(v)) : ctx.moveTo(...P(v)))); ctx.closePath(); ctx.stroke();
}
const VCOL = ["#2457d6", "#2a9d6f", "#d9822b", "#8250df", "#d1242f", "#1f8a9e", "#b35900", "#6e7781", "#bf3989", "#4d7c0f"];
function residualArrows(ctx, K, d, poses, obs, scale) {
  ctx.strokeStyle = RED; ctx.lineWidth = 1.1;
  poses.forEach((ps, i) => projBoard(K, d, ps).forEach((q, k) => {
    const o = obs[i][k], a = P(o);
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(a[0] + (q[0] - o[0]) * scale * L.k, a[1] + (q[1] - o[1]) * scale * L.k); ctx.stroke();
  }));
}
function heat(ctx, me) {
  const cw = (L.iw / 16), ch = (L.ih / 12);
  GRID.forEach((g, i) => {
    const v = Math.min(1, me.e[i] / 3);
    ctx.fillStyle = `rgba(${Math.round(255 * v)},${Math.round(170 - 120 * v)},${Math.round(60 + 40 * (1 - v))},${0.15 + 0.45 * v})`;
    const [x, y] = P(g); ctx.fillRect(x - cw / 2, y - ch / 2, cw, ch);
  });
}
function kTable(K, d) {
  const rows = [["", "true", "estimate"]];
  for (const [n, k] of [["f<sub>x</sub>", "fx"], ["f<sub>y</sub>", "fy"], ["c<sub>x</sub>", "cx"], ["c<sub>y</sub>", "cy"]]) rows.push([n, num(KT[k], 1), num(K[k], 1)]);
  ["k₁", "k₂", "k₃"].forEach((n, i) => { if (i < d.length) rows.push([n, i < 2 ? num(DT[i], 3) : "0", num(d[i], 3)]); });
  return rows;
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}

// ==========================================================================
// Tab 1: Views

const A = { tx: 0, ty: 25, roll: 0, z: 0.45, u: 320, v: 240, views: [], obs: [], sigma: 0.3, nd: 2, cal: null, me: null, heat: true };
function candPose() {
  const R = mm(mm(rod([A.tx * D2R, 0, 0]), rod([0, A.ty * D2R, 0])), rod([0, 0, A.roll * D2R]));
  const ray = [(A.u - KT.cx) / KT.fx, (A.v - KT.cy) / KT.fy, 1];
  return { R, t: ray.map((x) => x * A.z) };
}
function addView(pose) {
  const clean = projBoard(KT, DT, pose);
  if (!inside(clean)) return false;
  A.views.push(pose);
  A.obs.push(clean.map(([u, v]) => [u + A.sigma * R0.n(), v + A.sigma * R0.n()]));
  return true;
}
function randomViews(n, { tilt = 40, region = [0, 1], z = [0.3, 0.6] } = {}) {
  let added = 0;
  for (let tries = 0; tries < 3000 && added < n; tries++) {
    const ax = 2 * Math.PI * R0.u(), tl = tilt * D2R * Math.sqrt(0.2 + 0.8 * R0.u());
    const R = mm(rod([tl * Math.cos(ax), tl * Math.sin(ax), 0]), rod([0, 0, (R0.u() - 0.5)]));
    const u = IW * (region[0] + (region[1] - region[0]) * R0.u()), v = IH * (region[0] + (region[1] - region[0]) * R0.u());
    const zz = z[0] + (z[1] - z[0]) * R0.u();
    if (addView({ R, t: [((u - KT.cx) / KT.fx) * zz, ((v - KT.cy) / KT.fy) * zz, zz] })) added++;
  }
}
function recal() {
  A.cal = A.obs.length >= 2 ? calibrate(A.obs, A.nd) : null;
  A.me = A.cal ? mapError(...(() => { const u = lmUnpack(A.cal, A.cal.p); return [u.K, u.d]; })()) : null;
}
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st) return;
  const rows = [["views", `${A.views.length}`, A.views.length < 2 ? "need 2 or more" : ""]];
  if (A.cal) {
    const { K, d } = lmUnpack(A.cal, A.cal.p);
    rows.push(...kTable(K, d));
    rows.push(["reprojection", `${num(A.cal.hist[A.cal.hist.length - 1], 3)} px`, `√2σ: ${num(A.sigma * Math.SQRT2, 3)}`]);
    rows.push(["map error", `${num(A.me.rms, 2)} px RMS`, `${num(A.me.max, 1)} px max`]);
  } else if (A.views.length >= 2) rows.push(["closed form", `<b style="color:${RED}">failed</b>`, "degenerate views"]);
  st.innerHTML = statRows(rows);
  const ok = inside(projBoard(KT, DT, candPose()));
  panel.querySelector("#addb").disabled = !ok;
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Collect views, calibrate</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Hold a checkerboard in front of the camera: drag it in the image, tilt it, and <b>Add view</b>. Each view's 54 corners are detected with noise. With two or more, the camera is calibrated: Zhang's closed form, then Levenberg–Marquardt.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div class="btn-row" id="p1"></div>
    <div class="btn-row" id="m1"></div>
    <div id="st1"></div>
    <p class="note">The map error compares where the calibrated model and the true camera put the same ray, over the whole image (the heat map; red is 3 px or more). Try <b>8 face-on</b>: no tilt, no focal length. Then <b>10 in the centre</b>: a fine reprojection error, and corners that are wrong.</p>`;
  const sl = panel.querySelector("#sl1");
  const mk = (k, o) => slider(sl, { ...o, value: A[k], onInput: (v) => { A[k] = v; refresh1(); stage.draw(); } });
  mk("tx", { label: "tilt ↕", min: -60, max: 60, step: 1, unit: "°", decimals: 0 });
  mk("ty", { label: "tilt ↔", min: -60, max: 60, step: 1, unit: "°", decimals: 0 });
  mk("roll", { label: "roll", min: -90, max: 90, step: 1, unit: "°", decimals: 0 });
  mk("z", { label: "distance", min: 0.25, max: 0.9, step: 0.01, unit: " m", decimals: 2 });
  slider(sl, { label: "noise", min: 0, max: 2, step: 0.05, value: A.sigma, unit: " px", decimals: 2, color: RED, onInput: (v) => { A.sigma = v; } });
  const b = panel.querySelector("#b1");
  const after = () => { recal(); refresh1(); stage.draw(); };
  button(b, "Add view", () => { if (addView(candPose())) after(); }, { primary: true }).id = "addb";
  button(b, "+5 random", () => { randomViews(5); after(); });
  button(b, "Clear", () => { A.views = []; A.obs = []; after(); });
  const p = panel.querySelector("#p1");
  button(p, "8 face-on", () => { A.views = []; A.obs = []; randomViews(8, { tilt: 0 }); after(); });
  button(p, "10 in the centre", () => { A.views = []; A.obs = []; randomViews(10, { region: [0.38, 0.62], z: [0.55, 0.8] }); after(); });
  segmented(panel.querySelector("#m1"), ["pinhole", "k₁", "k₁, k₂", "k₁, k₂, k₃"], A.nd, (i) => { A.nd = i; after(); });
  toggle(panel.querySelector("#m1"), "map error", A.heat, (v) => { A.heat = v; stage.draw(); });
  caption.innerHTML = `<b>Views</b>: the board you're placing; earlier views as outlines; residuals ×20 in <span style="color:${RED}">red</span> after calibrating.`;
  hint.textContent = "Drag the board around the image";
  ptr = {
    down(p) { const q = toImg(p); if (q[0] >= 0 && q[1] >= 0 && q[0] < IW && q[1] < IH) drag = { last: q }; },
    move(p) { const q = toImg(p); A.u = Math.min(IW, Math.max(0, A.u + q[0] - drag.last[0])); A.v = Math.min(IH, Math.max(0, A.v + q[1] - drag.last[1])); drag.last = q; refresh1(); stage.draw(); },
    up() {},
  };
  refresh1();
}
function draw1(s) {
  const { ctx } = s;
  layoutImage(s, 92);
  frameImage(ctx);
  ctx.save(); ctx.beginPath(); ctx.rect(L.ix, L.iy, L.iw, L.ih); ctx.clip();
  if (A.cal && A.heat) heat(ctx, A.me);
  const pose = candPose(), ok = inside(projBoard(KT, DT, pose));
  drawCheckerboard(ctx, pose, ok ? 0.85 : 0.35);
  A.obs.forEach((o, i) => outline(ctx, o, VCOL[i % VCOL.length], 1.6));
  if (A.cal) { const { K, d, poses } = lmUnpack(A.cal, A.cal.p); residualArrows(ctx, K, d, poses, A.obs, 20); }
  ctx.restore();
  borderImage(ctx);
  if (!ok) { ctx.fillStyle = RED; ctx.font = "600 13px system-ui"; ctx.textAlign = "center"; ctx.fillText("part of the board is outside the image", L.ix + L.iw / 2, L.iy + L.ih + 18); }
}

// ==========================================================================
// Tab 2: Refine

const B = { S: null };
function resetRefine() {
  if (A.obs.length < 3) { A.views = []; A.obs = []; randomViews(10); recal(); }
  B.S = lmInit(A.obs, A.nd);
  refresh2(); stage.draw();
}
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st || !B.S) return;
  const { K, d } = lmUnpack(B.S, B.S.p), me = mapError(K, d);
  st.innerHTML = statRows([
    ["iteration", `${B.S.hist.length - 1}`, B.S.done ? "converged" : `λ = ${B.S.lam.toExponential(0)}`],
    ...kTable(K, d),
    ["reprojection", `${num(B.S.hist[B.S.hist.length - 1], 3)} px`, `map error ${num(me.rms, 2)} px`],
  ]);
}
let runId = null;
function buildTab2() {
  panel.innerHTML = `
    <h2>Levenberg–Marquardt</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Start from Zhang's closed form (a pinhole, no distortion), then adjust everything at once: f<sub>x</sub>, f<sub>y</sub>, c<sub>x</sub>, c<sub>y</sub>, the distortion and every view's pose, to shrink the reprojection error.</p>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Each step solves (JᵀJ + λ diag(JᵀJ)) δ = −Jᵀr. A step that lowers the error is kept and λ shrinks, towards Gauss–Newton; one that doesn't is retried with a larger λ, a shorter step towards steepest descent. The views and the model come from the <b>Views</b> tab (10 random views if it has fewer than 3).</p>`;
  const b = panel.querySelector("#b2");
  button(b, "Step", () => { if (B.S) { lmStep(B.S); refresh2(); stage.draw(); } }, { primary: true });
  button(b, "Run", () => {
    if (!B.S) return;
    const tick = () => { if (tab !== 1 || !B.S || B.S.done) { runId = null; return; } lmStep(B.S); refresh2(); stage.draw(); runId = setTimeout(tick, 350); };
    if (!runId) tick();
  });
  button(b, "Reset", resetRefine);
  caption.innerHTML = `<b>Refine</b>: every view's corners, and their residuals, magnified, in <span style="color:${RED}">red</span>; below, the reprojection error by iteration.`;
  hint.textContent = "";
  ptr = { down() {}, move() {}, up() {} };
  resetRefine();
}
function draw2(s) {
  const { ctx } = s;
  layoutImage(s, 92, 150);
  frameImage(ctx);
  if (!B.S) return;
  const { K, d, poses } = lmUnpack(B.S, B.S.p);
  ctx.save(); ctx.beginPath(); ctx.rect(L.ix, L.iy, L.iw, L.ih); ctx.clip();
  A.obs.forEach((o, i) => { ctx.fillStyle = VCOL[i % VCOL.length]; o.forEach((q) => { ctx.beginPath(); ctx.arc(...P(q), 1.6, 0, 7); ctx.fill(); }); });
  const hl = B.S.hist[B.S.hist.length - 1], mag = hl > 2.5 ? 2 : hl > 1 ? 5 : 10;
  residualArrows(ctx, K, d, poses, B.S.obs, mag);
  ctx.fillStyle = RED; ctx.font = "600 12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "top";
  ctx.fillText(`residuals ×${mag}`, L.ix + 6, L.iy + 6);
  ctx.restore();
  borderImage(ctx);
  // the chart
  const gx = L.ix + 40, gy = L.iy + L.ih + 26, gw = L.iw - 40, gh = s.h - gy - 26;
  if (gh < 50) return;
  const H = B.S.hist, lo = Math.log10(Math.min(0.1, ...H)), hi = Math.log10(Math.max(10, ...H)), n = Math.max(10, H.length);
  const X = (i) => gx + (i / (n - 1)) * gw, Y = (v) => gy + gh - ((Math.log10(v) - lo) / (hi - lo)) * gh;
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(gx, gy, gw, gh);
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let e = Math.ceil(lo); e <= hi; e++) ctx.fillText(`${10 ** e} px`, gx - 4, Y(10 ** e));
  const nz = A.sigma * Math.SQRT2;
  if (nz > 0) { ctx.strokeStyle = GREY; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(gx, Y(nz)); ctx.lineTo(gx + gw, Y(nz)); ctx.stroke(); ctx.setLineDash([]); ctx.textAlign = "left"; ctx.fillText("noise", gx + gw - 34, Y(nz) - 8); }
  ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.beginPath(); H.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.stroke();
  ctx.fillStyle = BLUE; H.forEach((v, i) => { ctx.beginPath(); ctx.arc(X(i), Y(v), 3, 0, 7); ctx.fill(); });
  ctx.fillStyle = "#4a525c"; ctx.font = "600 11px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText("reprojection RMS by iteration (log scale)", gx, gy - 6);
}

// ==========================================================================
// Tab 3: DLT

const RIG = (() => { const g = [0, 0.05, 0.1, 0.15, 0.2, 0.25], P = []; for (const a of g) for (const b of g) P.push([a, b, 0]); for (const a of g) for (const c of g.slice(1)) P.push([a, 0, c]); for (const b of g.slice(1)) for (const c of g.slice(1)) P.push([0, b, c]); return P; })();
const RIG_POSE = { R: rod([2.2, 0.35, -0.55]), t: [-0.08, 0.04, 0.9] };
const C = { sigma: 0.3, norm: true, mm: false, lens: false, est: null, trials: null };
function dlt(X, uv, norm) {
  let Xs = X, us = uv, T3 = null, T2 = null;
  if (norm) {
    const a = normalize(X), b = normalize(uv); Xs = a.Q; us = b.Q;
    T3 = [[a.s, 0, 0, -a.s * a.c[0]], [0, a.s, 0, -a.s * a.c[1]], [0, 0, a.s, -a.s * a.c[2]], [0, 0, 0, 1]];
    T2 = [[1 / b.s, 0, b.c[0]], [0, 1 / b.s, b.c[1]], [0, 0, 1]];
  }
  const rows = [];
  Xs.forEach((p, i) => { const h = [...p, 1], [u, v] = us[i]; rows.push([...h, 0, 0, 0, 0, ...h.map((x) => -u * x)]); rows.push([0, 0, 0, 0, ...h, ...h.map((x) => -v * x)]); });
  const { v, sv } = svdNull(rows);
  let Pm = [v.slice(0, 4), v.slice(4, 8), v.slice(8, 12)];
  if (norm) Pm = mm(mm(T2, Pm), T3);
  return { Pm, cond: sv[0] / sv[sv.length - 2] };
}
function decomp(Pm) {
  let M = Pm.map((r) => r.slice(0, 3)), p4 = Pm.map((r) => r[3]);
  if (det3(M) < 0) { M = M.map((r) => r.map((v) => -v)); p4 = p4.map((v) => -v); }
  // RQ by Gram-Schmidt on the rows from the bottom up: M = K R
  const r3 = M[2].map((v) => v / nrm(M[2]));
  const k23 = M[1].reduce((s, v, i) => s + v * r3[i], 0), m2 = M[1].map((v, i) => v - k23 * r3[i]), k22 = nrm(m2), r2 = m2.map((v) => v / k22);
  const k13 = M[0].reduce((s, v, i) => s + v * r3[i], 0), k12 = M[0].reduce((s, v, i) => s + v * r2[i], 0);
  const m1 = M[0].map((v, i) => v - k13 * r3[i] - k12 * r2[i]), k11 = nrm(m1), k33 = nrm(M[2]);
  return { fx: k11 / k33, fy: k22 / k33, cx: k13 / k33, cy: k23 / k33, skew: k12 / k33 };
}
function rigObs() {
  const d = C.lens ? DT : [];
  return RIG.map((X) => { const q = proj(KT, d, RIG_POSE, X); return [q[0] + C.sigma * R0.n(), q[1] + C.sigma * R0.n()]; });
}
function runDLT() {
  const unit = C.mm ? 1000 : 1, X = RIG.map((p) => p.map((v) => v * unit));
  const one = (uv) => { const { Pm, cond } = dlt(X, uv, C.norm); return { ...decomp(Pm), cond, Pm }; };
  const uv = rigObs();
  C.est = { ...one(uv), uv };
  const ef = [], ec = [];
  let cond = 0;
  for (let i = 0; i < 150; i++) { const e = one(rigObs()); ef.push(e.fx - KT.fx); ec.push(e.cx - KT.cx); cond = e.cond; }
  C.trials = { ef, ec, cond };
  refresh3(); stage.draw();
}
const median = (v) => { const s = [...v].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st || !C.est) return;
  const T = C.trials;
  st.innerHTML = statRows([
    ["this estimate", `f ${num(C.est.fx, 1)}, ${num(C.est.fy, 1)}`, `c ${num(C.est.cx, 1)}, ${num(C.est.cy, 1)}`],
    ["true", `f ${KT.fx}, ${KT.fy}`, `c ${KT.cx}, ${KT.cy}`],
    ["150 trials", `median |f<sub>x</sub> err| ${num(median(T.ef.map(Math.abs)), 2)}`, `|c<sub>x</sub> err| ${num(median(T.ec.map(Math.abs)), 2)}`],
    ["condition", `${T.cond.toExponential(1)}`, "of A (σ₁ / σ₁₁)"],
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>The DLT on a 3D rig</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">91 points on three faces of a cube corner, 0.9 m away, with known 3D positions. Each gives two linear equations in P's 12 entries: solve A p = 0 by the SVD, then split P into K and R by RQ.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="t3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">Switch off <b>normalize</b> and measure the rig in <b>mm</b>: A's condition number explodes. Switch on the <b>real lens</b>: a linear model can only fit the best pinhole to bent rays, and the principal point drifts by pixels. The histograms show f<sub>x</sub> (blue) and c<sub>x</sub> (orange) errors over 150 trials.</p>`;
  slider(panel.querySelector("#sl3"), { label: "noise", min: 0, max: 2, step: 0.05, value: C.sigma, unit: " px", decimals: 2, color: RED, onInput: (v) => { C.sigma = v; runDLT(); } });
  const t = panel.querySelector("#t3");
  toggle(t, "normalize", C.norm, (v) => { C.norm = v; runDLT(); });
  toggle(t, "mm", C.mm, (v) => { C.mm = v; runDLT(); });
  toggle(t, "real lens", C.lens, (v) => { C.lens = v; runDLT(); });
  button(panel.querySelector("#b3"), "New noise", runDLT, { primary: true });
  caption.innerHTML = `<b>DLT</b>: the rig's detected points (dots) and the points reprojected through the estimated P (<span style="color:${RED}">crosses</span>).`;
  hint.textContent = "";
  ptr = { down() {}, move() {}, up() {} };
  runDLT();
}
function draw3(s) {
  const { ctx } = s;
  layoutImage(s, 92, 170);
  frameImage(ctx);
  if (!C.est) return;
  const unit = C.mm ? 1000 : 1, Pm = C.est.Pm;
  ctx.fillStyle = BLUE;
  C.est.uv.forEach((q) => { ctx.beginPath(); ctx.arc(...P(q), 2.4, 0, 7); ctx.fill(); });
  ctx.strokeStyle = RED; ctx.lineWidth = 1.2;
  RIG.forEach((X) => {
    const h = mv(Pm, [...X.map((v) => v * unit), 1]), q = P([h[0] / h[2], h[1] / h[2]]);
    ctx.beginPath(); ctx.moveTo(q[0] - 3, q[1] - 3); ctx.lineTo(q[0] + 3, q[1] + 3); ctx.moveTo(q[0] + 3, q[1] - 3); ctx.lineTo(q[0] - 3, q[1] + 3); ctx.stroke();
  });
  borderImage(ctx);
  // histograms of the f_x and c_x errors
  const T = C.trials, gx = L.ix + 30, gy = L.iy + L.ih + 28, gw = L.iw - 30, gh = s.h - gy - 26;
  if (!T || gh < 50) return;
  const all = [...T.ef, ...T.ec].map(Math.abs), R = Math.max(2, Math.min(60, Math.ceil(Math.max(...all) * 1.05))), nb = 40;
  const X = (e) => gx + ((e + R) / (2 * R)) * gw;
  const hist = (v) => { const h = new Array(nb).fill(0); v.forEach((e) => { const b = Math.floor(((e + R) / (2 * R)) * nb); if (b >= 0 && b < nb) h[b]++; }); return h; };
  const hf = hist(T.ef), hc = hist(T.ec), top = Math.max(...hf, ...hc, 1);
  ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(gx, gy, gw, gh);
  [[hf, "rgba(36,87,214,.55)"], [hc, "rgba(217,130,43,.55)"]].forEach(([h, col]) => {
    ctx.fillStyle = col; h.forEach((c, i) => { const bh = (c / top) * gh; ctx.fillRect(gx + (i / nb) * gw, gy + gh - bh, gw / nb - 1, bh); });
  });
  ctx.strokeStyle = INK; ctx.beginPath(); ctx.moveTo(X(0), gy); ctx.lineTo(X(0), gy + gh); ctx.stroke();
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const e of [-R, -R / 2, 0, R / 2, R]) ctx.fillText(`${num(e, R < 10 ? 1 : 0)} px`, X(e), gy + gh + 3);
  ctx.fillStyle = "#4a525c"; ctx.font = "600 11px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText("estimate − truth over 150 trials: fx (blue), cx (orange)", gx, gy - 6);
}

// ==========================================================================
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { ptr.down(pos(e)); if (drag) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => { if (drag) ptr.move(pos(e)); });
const up = () => { if (drag) { ptr.up(); drag = null; } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);

randomViews(6);
recal();

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Views", "Refine", "DLT"], (i) => {
  if (runId) { clearTimeout(runId); runId = null; }
  drag = null;
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#refine": 1, "#dlt": 2 }[location.hash] ?? 0);
reportHeight();
