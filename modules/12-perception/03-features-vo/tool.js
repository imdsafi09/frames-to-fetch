// Feature & VO Lab: Lesson 12.3
//   Tab 1  "Corners"   Harris on a rendered image: the response, the corners, and the structure tensor under a probe
//   Tab 2  "Epipolar"  two views with wrong matches: epipolar lines, RANSAC sample by sample, the recovered pose
//   Tab 3  "Odometry"  chaining frame-to-frame estimates around a loop: how per-step errors and the scale source drift

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", GREY = "#9aa2ad";
const D2R = Math.PI / 180;
let tab = 0;

// ------------------------------------------------------------------ helpers
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}
const mm = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const mv = (A, x) => A.map((r) => r.reduce((s, v, k) => s + v * x[k], 0));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const nrm = (a) => Math.hypot(...a);
const skew = (v) => [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]];
const det3 = (M) => M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
function rod(w) {
  const th = nrm(w);
  if (th < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const k = w.map((v) => v / th), K = skew(k), K2 = mm(K, K);
  return [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) + Math.sin(th) * K[i][j] + (1 - Math.cos(th)) * K2[i][j]));
}
const angDeg = (R) => Math.acos(Math.min(1, Math.max(-1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2))) / D2R;
// one-sided Jacobi SVD: A (m x n, m >= n) -> {U (m x n), S (n), V (n x n)}, sorted by decreasing S
function svd(A) {
  const m = A.length, n = A[0].length, U = A.map((r) => Float64Array.from(r)), V = Array.from({ length: n }, (_, i) => Float64Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n - 1; i++) for (let j = i + 1; j < n; j++) {
      let a = 0, b = 0, g = 0;
      for (let k = 0; k < m; k++) { a += U[k][i] * U[k][i]; b += U[k][j] * U[k][j]; g += U[k][i] * U[k][j]; }
      if (g === 0 || Math.abs(g) <= 1e-15 * Math.sqrt(a * b)) continue;
      off = Math.max(off, Math.abs(g) / Math.sqrt(a * b));
      const z = (b - a) / (2 * g), t = Math.sign(z || 1) / (Math.abs(z) + Math.sqrt(1 + z * z)), c = 1 / Math.sqrt(1 + t * t), s = c * t;
      for (let k = 0; k < m; k++) { const x = U[k][i], y = U[k][j]; U[k][i] = c * x - s * y; U[k][j] = s * x + c * y; }
      for (let k = 0; k < n; k++) { const x = V[k][i], y = V[k][j]; V[k][i] = c * x - s * y; V[k][j] = s * x + c * y; }
    }
    if (off < 1e-14) break;
  }
  const S = Array.from({ length: n }, (_, j) => Math.sqrt(U.reduce((s, r) => s + r[j] * r[j], 0)));
  const ord = S.map((_, i) => i).sort((p, q) => S[q] - S[p]);
  return {
    S: ord.map((j) => S[j]),
    U: U.map((r) => ord.map((j) => (S[j] > 1e-300 ? r[j] / S[j] : 0))),
    V: Array.from({ length: n }, (_, k) => ord.map((j) => V[k][j])),
  };
}
const nullVec = (A) => { const { V } = svd(A.length >= A[0].length ? A : [...A, ...Array.from({ length: A[0].length - A.length }, () => new Array(A[0].length).fill(0))]); return V.map((r) => r[r.length - 1]); };
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / (M[c][c] || 1e-300); for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / (M[r][r] || 1e-300); }
  return x;
}

// ==========================================================================
// Tab 1: Corners

const IW = 320, IH = 240;
const off = document.createElement("canvas"); off.width = IW; off.height = IH;
const offc = off.getContext("2d", { willReadFrequently: true });
const view1 = document.createElement("canvas"); view1.width = IW; view1.height = IH;
const CL = (() => { const r = rng(7), out = []; for (let i = 0; i < 40; i++) out.push([10 + r.u() * (IW - 20), 10 + r.u() * (IH - 20), 7 + 11 * r.u(), 90 * r.u(), 0.05 + 0.9 * r.u()]); return out; })();
const A = { k: 0.05, sigma: 1.5, thr: 1, rot: 0, zoom: 1, blur: 0, noise: 0.01, heat: false, probe: [IW * 0.06, IH * 0.08], img: null, R: null, S: null, pts: [] };
function renderScene() {
  const c = offc;
  c.setTransform(1, 0, 0, 1, 0, 0);
  const grd = c.createLinearGradient(0, 0, IW, 0); grd.addColorStop(0, "rgb(64,64,64)"); grd.addColorStop(1, "rgb(89,89,89)");
  c.fillStyle = grd; c.fillRect(0, 0, IW, IH);
  c.translate(IW / 2, IH / 2); c.rotate(A.rot * D2R); c.scale(A.zoom, A.zoom); c.translate(-IW / 2, -IH / 2);
  const g = (v) => `rgb(${Math.round(255 * v)},${Math.round(255 * v)},${Math.round(255 * v)})`;
  for (const [x, y, s, a, v] of CL) { c.save(); c.translate(x, y); c.rotate(a * D2R); c.fillStyle = g(v); c.fillRect(-s / 2, -s / 2, s, s); c.restore(); }
  c.fillStyle = g(0.9); c.fillRect(20, 20, 70, 60);
  c.save(); c.translate(160, 58); c.rotate(20 * D2R); c.fillStyle = g(0.6); c.fillRect(-25, -25, 50, 50); c.restore();
  c.fillStyle = g(0.8); c.beginPath(); c.moveTo(230, 28); c.lineTo(300, 92); c.lineTo(222, 104); c.closePath(); c.fill();
  c.fillStyle = g(0.75); c.beginPath(); c.arc(60, 170, 35, 0, 7); c.fill();
  for (let i = 0; i < 5; i++) for (let j = 0; j < 4; j++) { c.fillStyle = g((i + j) % 2 ? 0.9 : 0.1); c.fillRect(120 + 16 * i, 128 + 16 * j, 16, 16); }
  c.fillStyle = g(0.4); c.fillRect(240, 136, 66, 82);
  c.fillStyle = g(0.95); c.fillRect(256, 158, 36, 40);
  c.setTransform(1, 0, 0, 1, 0, 0);
  const d = offc.getImageData(0, 0, IW, IH).data, img = new Float64Array(IW * IH), nz = rng(99);
  for (let i = 0; i < IW * IH; i++) img[i] = d[4 * i] / 255 + A.noise * nz.n();
  return A.blur > 0 ? sepConv(img, gauss(A.blur), gauss(A.blur)) : img;
}
function gauss(s) { const r = Math.max(1, Math.ceil(3 * s)), k = []; let t = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-0.5 * (i / s) ** 2); k.push(v); t += v; } return k.map((v) => v / t); }
function sepConv(img, kx, ky) {
  const rx = kx.length >> 1, ry = ky.length >> 1, tmp = new Float64Array(IW * IH), out = new Float64Array(IW * IH);
  for (let y = 0; y < IH; y++) for (let x = 0; x < IW; x++) { let s = 0; for (let i = 0; i < ky.length; i++) { const yy = Math.min(IH - 1, Math.max(0, y + i - ry)); s += ky[i] * img[yy * IW + x]; } tmp[y * IW + x] = s; }
  for (let y = 0; y < IH; y++) for (let x = 0; x < IW; x++) { let s = 0; for (let j = 0; j < kx.length; j++) { const xx = Math.min(IW - 1, Math.max(0, x + j - rx)); s += kx[j] * tmp[y * IW + xx]; } out[y * IW + x] = s; }
  return out;
}
function harris() {
  const img = A.img, d = [-0.5, 0, 0.5], s = [0.25, 0.5, 0.25];
  const Ix = sepConv(img, d, s), Iy = sepConv(img, s, d), xx = new Float64Array(IW * IH), xy = new Float64Array(IW * IH), yy = new Float64Array(IW * IH);
  for (let i = 0; i < IW * IH; i++) { xx[i] = Ix[i] * Ix[i]; xy[i] = Ix[i] * Iy[i]; yy[i] = Iy[i] * Iy[i]; }
  const g = gauss(A.sigma), Sxx = sepConv(xx, g, g), Sxy = sepConv(xy, g, g), Syy = sepConv(yy, g, g), R = new Float64Array(IW * IH);
  let mx = 0, mt = 0;
  for (let i = 0; i < IW * IH; i++) { const tr_ = Sxx[i] + Syy[i]; R[i] = Sxx[i] * Syy[i] - Sxy[i] * Sxy[i] - A.k * tr_ * tr_; if (R[i] > mx) mx = R[i]; if (tr_ > mt) mt = tr_; }
  A.tmax = mt;
  const thr = (A.thr / 100) * mx, rad = 3, pts = [];
  for (let y = rad; y < IH - rad; y++) for (let x = rad; x < IW - rad; x++) {
    const v = R[y * IW + x];
    if (v <= thr) continue;
    let ok = true;
    for (let dy = -rad; dy <= rad && ok; dy++) for (let dx = -rad; dx <= rad; dx++) if (R[(y + dy) * IW + x + dx] > v) { ok = false; break; }
    if (ok) pts.push([x, y, v]);
  }
  A.R = R; A.S = [Sxx, Sxy, Syy]; A.pts = pts; A.rmax = mx;
}
function recompute1() {
  A.img = renderScene(); harris();
  const id = new ImageData(IW, IH);
  for (let i = 0; i < IW * IH; i++) {
    let r, g, b;
    if (A.heat) {
      const v = A.R[i] / (A.rmax || 1), w = Math.min(1, Math.abs(v) * 20), base = 255 * Math.min(1, Math.max(0, A.img[i])) * 0.35 + 150;
      if (v > 0) { r = base + (255 - base) * w; g = base * (1 - w); b = base * (1 - w); } else { r = base * (1 - w); g = base * (1 - w * 0.6); b = base + (255 - base) * w; }
    } else r = g = b = 255 * Math.min(1, Math.max(0, A.img[i]));
    id.data[4 * i] = r; id.data[4 * i + 1] = g; id.data[4 * i + 2] = b; id.data[4 * i + 3] = 255;
  }
  view1.getContext("2d").putImageData(id, 0, 0);
  refresh1(); stage.draw();
}
const L1 = {};
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st || !A.S) return;
  const [x, y] = A.probe.map(Math.round), i = Math.min(IH - 1, Math.max(0, y)) * IW + Math.min(IW - 1, Math.max(0, x));
  const a = A.S[0][i], b = A.S[1][i], c = A.S[2][i], m = (a + c) / 2, d = Math.sqrt(((a - c) / 2) ** 2 + b * b), l1 = m + d, l2 = m - d, R = A.R[i];
  const kind = R > (A.thr / 100) * A.rmax ? "corner" : R < -1e-6 ? "edge" : l1 < 1e-4 ? "flat" : "weak";
  st.innerHTML = `<div class="stats"><span class="hd">corners</span><span>${A.pts.length}</span><span></span>
    <span class="hd">probe</span><span>(${x}, ${y})</span><span><b>${kind}</b></span>
    <span class="hd">λ₁, λ₂</span><span>${l1.toExponential(1)}</span><span>${Math.max(l2, 0).toExponential(1)}</span>
    <span class="hd">R</span><span>${R.toExponential(1)}</span><span>${num((100 * R) / (A.rmax || 1), 1)} % of max</span></div>`;
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Harris corners</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Move the probe over the image: the ellipse is the structure tensor S at that pixel, long where the image changes fast. Two long axes: a corner. One: an edge.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="t1"></div>
    <div id="st1"></div>
    <p class="note">Turn the image: the corners stay. Blur it or zoom out: close corners merge and some are lost. Raise <b>k</b>: fewer, sharper corners. With <b>response</b> on, red is R &gt; 0 (corners), blue R &lt; 0 (edges).</p>`;
  const sl = panel.querySelector("#sl1");
  const mk = (key, o) => slider(sl, { ...o, value: A[key], onInput: (v) => { A[key] = v; recompute1(); } });
  mk("k", { label: "k", min: 0.02, max: 0.2, step: 0.005, decimals: 3 });
  mk("sigma", { label: "σ", min: 0.6, max: 4, step: 0.1, unit: " px", decimals: 1 });
  mk("thr", { label: "thresh", min: 0.1, max: 20, step: 0.1, unit: " %", decimals: 1 });
  mk("rot", { label: "turn", min: 0, max: 90, step: 1, unit: "°", decimals: 0 });
  mk("zoom", { label: "zoom", min: 0.4, max: 2, step: 0.05, unit: "×", decimals: 2 });
  mk("blur", { label: "blur", min: 0, max: 3, step: 0.1, unit: " px", decimals: 1 });
  mk("noise", { label: "noise", min: 0, max: 0.1, step: 0.005, decimals: 3, color: RED });
  toggle(panel.querySelector("#t1"), "response", A.heat, (v) => { A.heat = v; recompute1(); });
  caption.innerHTML = `<b>Corners</b>: the image, its Harris corners (<span style="color:${RED}">red</span>) and the structure tensor's ellipse at the probe (<span style="color:${BLUE}">blue</span>).`;
  hint.textContent = "Move the probe over the image";
  ptr = {
    down(p) { const q = toImg1(p); if (q) { A.probe = q; drag = {}; refresh1(); stage.draw(); } },
    move(p) { const q = toImg1(p); if (q) { A.probe = q; refresh1(); stage.draw(); } },
    up() {},
  };
  recompute1();
}
const toImg1 = (p) => { const x = (p[0] - L1.x) / L1.k, y = (p[1] - L1.y) / L1.k; return x >= 0 && y >= 0 && x < IW && y < IH ? [x, y] : null; };
function draw1(s) {
  const { ctx } = s, top = 92, pad = 14;
  L1.k = Math.min((s.w - 2 * pad) / IW, (s.h - top - pad) / IH); L1.x = (s.w - IW * L1.k) / 2; L1.y = top;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(view1, L1.x, L1.y, IW * L1.k, IH * L1.k);
  ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(L1.x, L1.y, IW * L1.k, IH * L1.k);
  const P = (x, y) => [L1.x + (x + 0.5) * L1.k, L1.y + (y + 0.5) * L1.k];
  ctx.strokeStyle = RED; ctx.lineWidth = 1.6;
  for (const [x, y] of A.pts) { ctx.beginPath(); ctx.arc(...P(x, y), 4, 0, 7); ctx.stroke(); }
  if (!A.S) return;
  const [x, y] = A.probe.map(Math.round), i = y * IW + x, a = A.S[0][i], b = A.S[1][i], c = A.S[2][i];
  const m = (a + c) / 2, d = Math.sqrt(((a - c) / 2) ** 2 + b * b), l1 = m + d, l2 = Math.max(0, m - d), ang = 0.5 * Math.atan2(2 * b, a - c);
  const sc = 46 / Math.sqrt(A.tmax || 1);                // the largest gradient energy in the image maps to 46 px
  const r1 = Math.max(1.5, Math.sqrt(l1) * sc), r2 = Math.max(1.5, Math.sqrt(l2) * sc);
  const [px, py] = P(x, y);
  ctx.strokeStyle = BLUE; ctx.fillStyle = "rgba(36,87,214,.18)"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.ellipse(px, py, r1, r2, ang, 0, 7); ctx.fill(); ctx.stroke();
  ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.strokeRect(px - 3 * A.sigma * L1.k, py - 3 * A.sigma * L1.k, 6 * A.sigma * L1.k, 6 * A.sigma * L1.k);
}

// ==========================================================================
// Tab 2: Epipolar

const F2 = 260, C2W = 320, C2H = 240, CX2 = 159.5, CY2 = 119.5;
const B = { out: 0.3, noise: 0.3, base: 0.6, seed: 1, sel: -1, samples: 0, best: null, last: null, mode: "true" };
function makePair() {
  const r = rng(B.seed * 7919 + 13);
  B.Rt = rod([0, -6 * D2R, 0]);
  const C2 = [B.base, 0, 0.15 * B.base];                // camera 2's centre in camera 1's frame: right, slightly ahead
  B.tt = mv(B.Rt, C2).map((v) => -v);
  const X = [], x1 = [], x2 = [], good = [];
  while (X.length < 150) {
    const P = [-3 + 6 * r.u(), -1.6 + 3 * r.u(), 2 + 6 * r.u()];
    const Q = mv(B.Rt, P).map((v, i) => v + B.tt[i]);
    const a = [P[0] / P[2], P[1] / P[2]], b = [Q[0] / Q[2], Q[1] / Q[2]];
    const ina = Math.abs(a[0] * F2) < CX2 - 2 && Math.abs(a[1] * F2) < CY2 - 2, inb = Q[2] > 0.5 && Math.abs(b[0] * F2) < CX2 - 2 && Math.abs(b[1] * F2) < CY2 - 2;
    if (!ina || !inb) continue;
    X.push(P);
    x1.push([a[0] + (B.noise / F2) * r.n(), a[1] + (B.noise / F2) * r.n()]);
    x2.push([b[0] + (B.noise / F2) * r.n(), b[1] + (B.noise / F2) * r.n()]);
    good.push(true);
  }
  const nb = Math.round(B.out * X.length);
  for (let i = 0; i < nb; i++) { x2[i] = [(r.u() * C2W - CX2) / F2, (r.u() * C2H - CY2) / F2]; good[i] = false; }
  Object.assign(B, { X, x1, x2, good, rr: rng(B.seed * 31 + 5), samples: 0, best: null, last: null, sel: -1, ls: null });
  B.need = needN(1 - B.out, 8);
}
const needN = (w, s) => { const p = w ** s; return p >= 1 ? 1 : p <= 0 ? Infinity : Math.max(1, Math.ceil(Math.log(0.01) / Math.log(1 - p))); };
function eightPoint(idx) {
  const n = idx.length, c1 = [0, 0], c2 = [0, 0];
  idx.forEach((i) => { c1[0] += B.x1[i][0] / n; c1[1] += B.x1[i][1] / n; c2[0] += B.x2[i][0] / n; c2[1] += B.x2[i][1] / n; });
  let d1 = 0, d2 = 0; idx.forEach((i) => { d1 += Math.hypot(B.x1[i][0] - c1[0], B.x1[i][1] - c1[1]) / n; d2 += Math.hypot(B.x2[i][0] - c2[0], B.x2[i][1] - c2[1]) / n; });
  const s1 = Math.SQRT2 / d1, s2 = Math.SQRT2 / d2, T1 = [[s1, 0, -s1 * c1[0]], [0, s1, -s1 * c1[1]], [0, 0, 1]], T2 = [[s2, 0, -s2 * c2[0]], [0, s2, -s2 * c2[1]], [0, 0, 1]];
  const rows = idx.map((i) => { const a = mv(T1, [...B.x1[i], 1]), b = mv(T2, [...B.x2[i], 1]); return [b[0] * a[0], b[0] * a[1], b[0] * a[2], b[1] * a[0], b[1] * a[1], b[1] * a[2], b[2] * a[0], b[2] * a[1], b[2] * a[2]]; });
  const e = nullVec(rows), En = [e.slice(0, 3), e.slice(3, 6), e.slice(6, 9)];
  let E = mm(mm(tr(T2), En), T1);
  const { U, S, V } = svd(E);
  E = mm(mm(U, [[S[0], 0, 0], [0, S[1], 0], [0, 0, 0]]), tr(V));
  const f = Math.SQRT2 / Math.hypot(...E.flat());
  return E.map((r) => r.map((v) => v * f));
}
function sampson(E, a, b) {
  const h1 = [...a, 1], h2 = [...b, 1], Ex1 = mv(E, h1), Etx2 = mv(tr(E), h2);
  return Math.abs(dot(h2, Ex1)) / Math.sqrt(Ex1[0] ** 2 + Ex1[1] ** 2 + Etx2[0] ** 2 + Etx2[1] ** 2);
}
const THR = 1.5;
function inliersOf(E) { return B.x1.map((a, i) => sampson(E, a, B.x2[i]) * F2 < THR); }
function triang(R, t, a, b) {
  const P1 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], P2 = R.map((r, i) => [...r, t[i]]);
  const A_ = [P1[2].map((v, k) => a[0] * v - P1[0][k]), P1[2].map((v, k) => a[1] * v - P1[1][k]), P2[2].map((v, k) => b[0] * v - P2[0][k]), P2[2].map((v, k) => b[1] * v - P2[1][k])];
  const X = nullVec(A_);
  return [X[0] / X[3], X[1] / X[3], X[2] / X[3]];
}
function recoverPose(E, inl) {
  let { U, V } = svd(E);
  U = U.map((r) => r.slice()); V = V.map((r) => r.slice());
  // complete the third columns (the zero singular value) as cross products
  const u3 = cross([U[0][0], U[1][0], U[2][0]], [U[0][1], U[1][1], U[2][1]]), v3 = cross([V[0][0], V[1][0], V[2][0]], [V[0][1], V[1][1], V[2][1]]);
  for (let i = 0; i < 3; i++) { U[i][2] = u3[i]; V[i][2] = v3[i]; }
  const W = [[0, -1, 0], [1, 0, 0], [0, 0, 1]], t = [U[0][2], U[1][2], U[2][2]];
  const cands = [[mm(mm(U, W), tr(V)), t], [mm(mm(U, W), tr(V)), t.map((v) => -v)], [mm(mm(U, tr(W)), tr(V)), t], [mm(mm(U, tr(W)), tr(V)), t.map((v) => -v)]];
  let best = null;
  const ids = B.x1.map((_, i) => i).filter((i) => inl[i]);
  for (const [R, tt] of cands) {
    let n = 0;
    for (const i of ids) { const X = triang(R, tt, B.x1[i], B.x2[i]), Y = mv(R, X).map((v, k) => v + tt[k]); if (X[2] > 0 && Y[2] > 0) n++; }
    if (!best || n > best.n) best = { R, t: tt, n };
  }
  return best;
}
function poseErr(p) {
  const tu = B.tt.map((v) => v / nrm(B.tt));
  return { r: angDeg(mm(tr(p.R), B.Rt)), t: Math.acos(Math.min(1, Math.abs(dot(p.t, tu)))) / D2R };
}
function ransacStep() {
  const n = B.x1.length, idx = [];
  while (idx.length < 8) { const i = Math.floor(B.rr.u() * n); if (!idx.includes(i)) idx.push(i); }
  const E = eightPoint(idx), inl = inliersOf(E), cnt = inl.filter(Boolean).length;
  B.samples++;
  B.last = { idx, E, inl, cnt, clean: idx.every((i) => B.good[i]) };
  if (!B.best || cnt > B.best.cntRaw) {
    // the best sample so far (by its own count); then refit to its inliers and recount, as the lesson's RANSAC does
    let E2 = E, in2 = inl;
    for (let k = 0; k < 4; k++) { const ids = in2.map((v, i) => (v ? i : -1)).filter((i) => i >= 0); if (ids.length < 8) break; E2 = eightPoint(ids); in2 = inliersOf(E2); }
    B.best = { E: E2, inl: in2, cnt: in2.filter(Boolean).length, cntRaw: cnt, at: B.samples, pose: recoverPose(E2, in2) };
  }
}
function leastSquares() {
  const all = B.x1.map((_, i) => i), E = eightPoint(all);
  B.ls = { E, pose: recoverPose(E, B.x1.map(() => true)) };
}
let run2 = null;
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st) return;
  const nBad = B.good.filter((g) => !g).length, rows = [];
  rows.push(["matches", `${B.x1.length}`, `${nBad} wrong`]);
  rows.push(["samples", `${B.samples}`, `99 %: ${isFinite(B.need) ? B.need : "∞"}`]);
  if (B.last) rows.push(["last sample", `${B.last.cnt} agree`, B.last.clean ? `<b style="color:${GREEN}">all good</b>` : `<span style="color:${RED}">has wrong ones</span>`]);
  if (B.best) {
    const e = poseErr(B.best.pose), caught = B.good.filter((g, i) => !g && !B.best.inl[i]).length;
    rows.push(["best sample", `${B.best.cntRaw} agree`, `no. ${B.best.at}`]);
    rows.push(["refit to them", `${B.best.cnt} inliers`, `of ${B.good.filter(Boolean).length} good`]);
    rows.push(["its pose", `R off ${num(e.r, 2)}°`, `t off ${num(e.t, 1)}°`]);
    rows.push(["wrong caught", `${caught} of ${nBad}`, ""]);
  }
  if (B.ls) { const e = poseErr(B.ls.pose); rows.push(["least squares", `R off ${num(e.r, 1)}°`, `t off ${num(e.t, 1)}°`]); }
  st.innerHTML = `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Epipolar geometry and RANSAC</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Two views of 150 points 2–8 m away; the second camera moved right and turned 6°. Some matches are wrong. <b>Click a point</b> in the left image to see its epipolar line on the right.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div class="btn-row" id="b2b"></div>
    <div id="st2"></div>
    <p class="note">Each sample fits E to 8 random matches and counts the matches within 1.5 px of their epipolar lines. Watch how rarely a sample is all good at 50 % wrong matches. <b>Least squares</b> fits all the matches at once: a few wrong ones wreck it.</p>`;
  const sl = panel.querySelector("#sl2");
  const re = () => { stopRun(); makePair(); refresh2(); stage.draw(); };
  slider(sl, { label: "wrong", min: 0, max: 0.7, step: 0.05, value: B.out, unit: "", decimals: 2, color: RED, onInput: (v) => { B.out = v; re(); } });
  slider(sl, { label: "noise", min: 0, max: 3, step: 0.1, value: B.noise, unit: " px", decimals: 1, onInput: (v) => { B.noise = v; re(); } });
  slider(sl, { label: "baseline", min: 0, max: 1, step: 0.01, value: B.base, unit: " m", decimals: 2, onInput: (v) => { B.base = v; re(); } });
  const b = panel.querySelector("#b2");
  button(b, "Sample", () => { stopRun(); ransacStep(); refresh2(); stage.draw(); }, { primary: true });
  button(b, "Run 200", () => {
    stopRun();
    let k = 0;
    const tick = () => { if (tab !== 1) { run2 = null; return; } for (let j = 0; j < 5 && k < 200; j++, k++) ransacStep(); refresh2(); stage.draw(); run2 = k < 200 ? setTimeout(tick, 40) : null; };
    tick();
  });
  button(b, "Least squares", () => { leastSquares(); refresh2(); stage.draw(); });
  const b2 = panel.querySelector("#b2b");
  button(b2, "New scene", () => { B.seed++; re(); });
  segmented(b2, ["true E", "estimate"], B.mode === "true" ? 0 : 1, (i) => { B.mode = i ? "est" : "true"; stage.draw(); });
  caption.innerHTML = `<b>Epipolar</b>: left and right images. After RANSAC, matches it keeps are <span style="color:${GREEN}">green</span>, rejected <span style="color:${RED}">red</span>; the last sample is ringed.`;
  hint.textContent = "Click a point in the left image";
  ptr = {
    down(p) {
      const L = L2.left;
      let bi = -1, bd = 12;
      B.x1.forEach((a, i) => { const q = toPx(L, a), d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; bi = i; } });
      B.sel = bi; stage.draw();
    },
    move() {}, up() {},
  };
  makePair(); refresh2();
}
function stopRun() { if (run2) { clearTimeout(run2); run2 = null; } }
const L2 = {};
const toPx = (L, x) => [L.x + (x[0] * F2 + CX2 + 0.5) * L.k, L.y + (x[1] * F2 + CY2 + 0.5) * L.k];
function draw2(s) {
  const { ctx } = s, top = 100, gap = 18, pad = 14;
  const k = Math.min((s.w - 2 * pad - gap) / (2 * C2W), (s.h - top - pad - 30) / C2H);
  const w = C2W * k, h = C2H * k, x0 = (s.w - 2 * w - gap) / 2;
  L2.left = { x: x0, y: top + 18, k }; L2.right = { x: x0 + w + gap, y: top + 18, k };
  ctx.font = "600 12px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText("camera 1", L2.left.x, top + 12); ctx.fillText("camera 2", L2.right.x, top + 12);
  for (const L of [L2.left, L2.right]) { ctx.fillStyle = "#fff"; ctx.fillRect(L.x, L.y, w, h); ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(L.x, L.y, w, h); }
  const inl = B.best ? B.best.inl : null;
  const col = (i) => (inl ? (inl[i] ? GREEN : RED) : GREY);
  // the right image: each match's point, and its flow from where the point was in image 1
  ctx.save(); ctx.beginPath(); ctx.rect(L2.right.x, L2.right.y, w, h); ctx.clip();
  B.x2.forEach((b, i) => {
    const q = toPx(L2.right, b), a = toPx(L2.right, B.x1[i]);
    ctx.strokeStyle = col(i); ctx.globalAlpha = 0.45; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...q); ctx.stroke(); ctx.globalAlpha = 1;
    ctx.fillStyle = col(i); ctx.beginPath(); ctx.arc(...q, 2.4, 0, 7); ctx.fill();
  });
  const E = B.mode === "true" || !B.best ? mm(skew(B.tt.map((v) => v / (nrm(B.tt) || 1))), B.Rt) : B.best.E;
  if (B.sel >= 0 && nrm(B.tt) > 1e-9) {
    const l = mv(E, [...B.x1[B.sel], 1]);
    // the line l0 x + l1 y + l2 = 0 in normalized coordinates, across the image
    const xs = [-CX2 / F2, (C2W - CX2) / F2], pts = xs.map((x) => [x, -(l[0] * x + l[2]) / l[1]]);
    ctx.strokeStyle = ORANGE; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...toPx(L2.right, pts[0])); ctx.lineTo(...toPx(L2.right, pts[1])); ctx.stroke();
    ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(...toPx(L2.right, B.x2[B.sel]), 6, 0, 7); ctx.stroke();
  }
  if (B.last) { ctx.strokeStyle = INK; ctx.lineWidth = 1.5; B.last.idx.forEach((i) => { ctx.beginPath(); ctx.arc(...toPx(L2.right, B.x2[i]), 5, 0, 7); ctx.stroke(); }); }
  ctx.restore();
  // the left image
  ctx.save(); ctx.beginPath(); ctx.rect(L2.left.x, L2.left.y, w, h); ctx.clip();
  B.x1.forEach((a, i) => { ctx.fillStyle = col(i); ctx.beginPath(); ctx.arc(...toPx(L2.left, a), 2.4, 0, 7); ctx.fill(); });
  if (B.last) { ctx.strokeStyle = INK; ctx.lineWidth = 1.5; B.last.idx.forEach((i) => { ctx.beginPath(); ctx.arc(...toPx(L2.left, B.x1[i]), 5, 0, 7); ctx.stroke(); }); }
  if (B.sel >= 0) { ctx.strokeStyle = ORANGE; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(...toPx(L2.left, B.x1[B.sel]), 6, 0, 7); ctx.stroke(); }
  ctx.restore();
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "top";
  ctx.fillText(`on the right, each match is drawn from where its point was in image 1; the orange line is the epipolar line (${B.mode === "true" ? "true E" : "RANSAC's E"})`, L2.left.x, L2.left.y + h + 6);
}

// ==========================================================================
// Tab 3: Odometry

const C = { rot: 0.1, tdir: 2.0, scale: 0, sNoise: 3, sBias: 1, sDrift: 1.5, runs: 1, step: 0.25, seed: 3, res: null, k: 0 };
const PATH = (() => {
  const a = 5, b = 3, r = 1.5, P = [], segs = [["L", a - r, 0], ["A", 0], ["L", 2 * (b - r), Math.PI / 2], ["A", Math.PI / 2], ["L", 2 * (a - r), Math.PI], ["A", Math.PI], ["L", 2 * (b - r), 1.5 * Math.PI], ["A", 1.5 * Math.PI], ["L", a - r, 0]];
  let x = 0, y = -b;
  const pieces = [];
  for (const sg of segs) {
    if (sg[0] === "L") { pieces.push({ L: true, len: sg[1], h: sg[2], x, y }); x += sg[1] * Math.cos(sg[2]); y += sg[1] * Math.sin(sg[2]); }
    else { const h = sg[1], cx = x - r * Math.sin(h), cy = y + r * Math.cos(h); pieces.push({ L: false, len: (r * Math.PI) / 2, h, cx, cy }); x = cx + r * Math.sin(h + Math.PI / 2); y = cy - r * Math.cos(h + Math.PI / 2); }
  }
  const total = pieces.reduce((s, p) => s + p.len, 0), n = Math.round(total / 0.25);
  for (let i = 0; i <= n; i++) {
    let s = (i * total) / n;
    for (const p of pieces) {
      if (s <= p.len + 1e-9) {
        if (p.L) P.push([p.x + s * Math.cos(p.h), p.y + s * Math.sin(p.h), p.h]);
        else { const ph = p.h + s / r; P.push([p.cx + r * Math.sin(ph), p.cy - r * Math.cos(ph), ph]); }
        break;
      }
      s -= p.len;
    }
  }
  return { P, total };
})();
function runVO(seed) {
  // each step's estimate: the true motion (a 2D step and a turn), plus a heading error, a direction error and a scale
  const r = rng(seed), P = PATH.P, est = [[P[0][0], P[0][1], P[0][2]]];
  let scale = 1;
  for (let k = 0; k + 1 < P.length; k++) {
    const [x0, y0, h0] = P[k], [x1, y1, h1] = P[k + 1];
    const dl = Math.hypot(x1 - x0, y1 - y0), dirLocal = Math.atan2(y1 - y0, x1 - x0) - h0, dh = h1 - h0;
    let s;
    if (C.scale === 0) s = 1;
    else if (C.scale === 1) s = 1 + C.sBias / 100 + (C.sNoise / 100) * r.n();
    else { scale *= 1 + (C.sDrift / 100) * r.n(); s = scale; }
    const e = est[est.length - 1], dirE = dirLocal + C.tdir * D2R * r.n(), dhE = dh + C.rot * D2R * r.n();
    est.push([e[0] + s * dl * Math.cos(e[2] + dirE), e[1] + s * dl * Math.sin(e[2] + dirE), e[2] + dhE]);
  }
  return est;
}
function rerun3() {
  C.res = Array.from({ length: C.runs }, (_, i) => runVO(C.seed * 1000 + i));
  refresh3(); stage.draw();
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st || !C.res) return;
  const P = PATH.P, end = P[P.length - 1];
  const errs = C.res.map((e) => Math.hypot(e[e.length - 1][0] - end[0], e[e.length - 1][1] - end[1])).sort((a, b) => a - b);
  const med = errs[Math.floor(errs.length / 2)];
  st.innerHTML = `<div class="stats"><span class="hd">loop</span><span>${num(PATH.total, 1)} m</span><span>${P.length - 1} steps</span>
    <span class="hd">final error</span><span>${num(med, 2)} m${C.runs > 1 ? " median" : ""}</span><span>${num((100 * med) / PATH.total, 1)} % of distance</span>
    ${C.runs > 1 ? `<span class="hd">worst</span><span>${num(errs[errs.length - 1], 2)} m</span><span>of ${C.runs} runs</span>` : ""}</div>`;
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Drift</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Chain 118 frame-to-frame estimates around the loop. Each step's turn and direction of travel are off by random errors of the sizes you set (the simulation measures about 0.1° and 2°). <b>scale</b> is the random walk of the step length when it comes from the images alone.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="m3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">Set the turn error to zero and the direction error high: the path wobbles but stays close. Now the reverse: a tenth of a degree per step bends the whole loop. With <b>images alone</b> the scale is a random walk, and the loop grows or shrinks.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "turn", min: 0, max: 0.5, step: 0.01, value: C.rot, unit: "°", decimals: 2, onInput: (v) => { C.rot = v; rerun3(); } });
  slider(sl, { label: "direction", min: 0, max: 10, step: 0.1, value: C.tdir, unit: "°", decimals: 1, onInput: (v) => { C.tdir = v; rerun3(); } });
  slider(sl, { label: "scale", min: 0, max: 5, step: 0.1, value: C.sDrift, unit: " %", decimals: 1, color: ORANGE, onInput: (v) => { C.sDrift = v; rerun3(); } });
  segmented(panel.querySelector("#m3"), ["true length", "wheels", "images alone"], C.scale, (i) => { C.scale = i; rerun3(); });
  const b = panel.querySelector("#b3");
  segmented(b, ["1 run", "20 runs"], C.runs === 1 ? 0 : 1, (i) => { C.runs = i ? 20 : 1; rerun3(); });
  button(b, "New noise", () => { C.seed++; rerun3(); }, { primary: true });
  caption.innerHTML = `<b>Odometry</b>: the true loop (dashed) and visual odometry's estimate${""} (<span style="color:${BLUE}">blue</span>); the wheels' scale has 3 % noise and a 1 % bias.`;
  hint.textContent = "";
  ptr = { down() {}, move() {}, up() {} };
  rerun3();
}
function draw3(s) {
  const { ctx } = s, top = 96, pad = 20;
  const W = 18, H = 12, k = Math.min((s.w - 2 * pad) / W, (s.h - top - pad) / H), ox = s.w / 2, oy = top + (H * k) / 2;
  const P = (x, y) => [ox + x * k, oy - y * k];
  ctx.strokeStyle = "#4a525c"; ctx.lineWidth = 1.5; ctx.strokeRect(ox - 9 * k, oy - 6 * k, 18 * k, 12 * k);
  ctx.fillStyle = "#eef0f3"; ctx.fillRect(...P(-3, 1.2), 6 * k, 2.4 * k);
  ctx.setLineDash([5, 4]); ctx.strokeStyle = GREY; ctx.lineWidth = 1.5; ctx.beginPath();
  PATH.P.forEach(([x, y], i) => (i ? ctx.lineTo(...P(x, y)) : ctx.moveTo(...P(x, y)))); ctx.stroke(); ctx.setLineDash([]);
  if (!C.res) return;
  C.res.forEach((e, j) => {
    ctx.strokeStyle = C.runs > 1 ? "rgba(36,87,214,.35)" : BLUE; ctx.lineWidth = C.runs > 1 ? 1.2 : 2.2; ctx.beginPath();
    e.forEach(([x, y], i) => (i ? ctx.lineTo(...P(x, y)) : ctx.moveTo(...P(x, y)))); ctx.stroke();
    const z = e[e.length - 1]; ctx.fillStyle = BLUE; ctx.beginPath(); ctx.arc(...P(z[0], z[1]), 3, 0, 7); ctx.fill();
  });
  const st = PATH.P[0]; ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(...P(st[0], st[1]), 5, 0, 7); ctx.fill();
  ctx.font = "12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText("start and end", P(st[0], st[1])[0] + 9, P(st[0], st[1])[1] + 12);
}

// ==========================================================================
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { ptr.down(pos(e)); if (drag) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => { if (drag || tab === 0) ptr.move(pos(e)); });
const up = () => { if (drag) { ptr.up(); drag = null; } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Corners", "Epipolar", "Odometry"], (i) => {
  stopRun();
  drag = null;
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#epipolar": 1, "#odometry": 2 }[location.hash] ?? 0);
reportHeight();
