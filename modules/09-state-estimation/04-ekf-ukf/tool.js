// Nonlinear Lab: Lesson 9.4
//   Tab 1  "Banana"        a range-bearing reading turned into x-y: samples, the exact, linearised and unscented answers
//   Tab 2  "Localisation"  EKF and UKF side by side among draggable landmarks, with the classic bugs to switch on
//   Tab 3  "Alignment"     heading from GPS alone, starting unknown: EKF against UKF

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 30, center: [6, 0], minScale: 2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const D2R = Math.PI / 180;

// ------------------------------------------------------------------ loop, helpers
let loopId = null, loopGen = 0;
function startLoop(fn) {
  stopLoop();
  const gen = loopGen;
  let last = performance.now();
  const tick = (now) => {
    if (gen !== loopGen) return;
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
    last = now;
    fn(dt);
    loopId = requestAnimationFrame(tick);
  };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
  loopGen++;
  if (loopId !== null) cancelAnimationFrame(loopId);
  loopId = null;
}
function fitView(s, x0, x1, y0, y1, frac = 0.92) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function gauss(seed) {
  let a = seed >>> 0, spare = null;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const g = () => { if (spare !== null) { const s = spare; spare = null; return s; } let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0); const f = Math.sqrt((-2 * Math.log(r)) / r); spare = y * f; return x * f; };
  g.u = u;
  return g;
}
function sizeCanvas(cv) {
  const ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function chart(cv, { x0, x1, y0, y1, series, title, xlabel, ticks = [] }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 34, Bm = 16, T = 14;
  const X = (x) => Lm + ((x - x0) / (x1 - x0 || 1)) * (w - Lm - 8), Y = (y) => T + (1 - (clamp(y, y0, y1) - y0) / (y1 - y0)) * (h - Bm - T);
  ctx.font = "10px system-ui"; ctx.textAlign = "right"; ctx.lineWidth = 1;
  for (const v of ticks) { ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke(); ctx.fillStyle = "#6e7781"; ctx.fillText(num(v, v % 1 ? 1 : 0), Lm - 3, Y(v) + 3); }
  for (const { xs, ys, color, dash, width } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width ?? 1.5; ctx.setLineDash(dash ?? []); ctx.beginPath();
    ys.forEach((y, i) => (i ? ctx.lineTo(X(xs[i]), Y(y)) : ctx.moveTo(X(xs[i]), Y(y))));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 10);
  ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3);
}

// ------------------------------------------------------------------ linear algebra and models
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };
const mm = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const madd = (A, B) => A.map((r, i) => r.map((a, j) => a + B[i][j]));
const msub = (A, B) => A.map((r, i) => r.map((a, j) => a - B[i][j]));
const msc = (A, c) => A.map((r) => r.map((a) => a * c));
const eye = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => +(i === j)));
const sym = (P) => P.map((r, i) => r.map((a, j) => (a + P[j][i]) / 2));
const inv2 = (A) => { const d = A[0][0] * A[1][1] - A[0][1] * A[1][0]; return [[A[1][1] / d, -A[0][1] / d], [-A[1][0] / d, A[0][0] / d]]; };
function chol(A) {
  const n = A.length, L = A.map((r) => r.map(() => 0));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = A[i][j];
    for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
    L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
  }
  return L;
}
function mahal(e, P) {
  const L = chol(P), w = [];
  for (let i = 0; i < e.length; i++) { let s = e[i]; for (let k = 0; k < i; k++) s -= L[i][k] * w[k]; w.push(s / L[i][i]); }
  return w.reduce((s, v) => s + v * v, 0);
}
function ellipsePts(c, C, k = 2, n = 48) {
  const a = C[0][0], b = C[0][1], d = C[1][1], m = (a + d) / 2, r = Math.sqrt(((a - d) / 2) ** 2 + b * b);
  const l1 = Math.max(m + r, 0), l2 = Math.max(m - r, 0), phi = 0.5 * Math.atan2(2 * b, a - d), cp = Math.cos(phi), sp = Math.sin(phi);
  return Array.from({ length: n }, (_, i) => { const t = (i / n) * 2 * Math.PI, u = k * Math.sqrt(l1) * Math.cos(t), v = k * Math.sqrt(l2) * Math.sin(t); return [c[0] + cp * u - sp * v, c[1] + sp * u + cp * v]; });
}
function sigma(x, P, kappa = 0) {
  const n = x.length, c = n + kappa, L = chol(msc(P, c));
  const X = [x.slice()];
  for (let i = 0; i < n; i++) X.push(x.map((v, r) => v + L[r][i]));
  for (let i = 0; i < n; i++) X.push(x.map((v, r) => v - L[r][i]));
  const Wm = X.map((_, i) => (i ? 1 / (2 * c) : kappa / c)), Wc = Wm.slice();
  Wc[0] += 2;
  return { X, Wm, Wc };
}
function ut({ X, Wm, Wc }, fn, angles = []) {
  const Y = X.map(fn), m = Y[0].map((_, k) => Y.reduce((s, y, i) => s + Wm[i] * y[k], 0));
  for (const k of angles) m[k] = Math.atan2(Y.reduce((s, y, i) => s + Wm[i] * Math.sin(y[k]), 0), Y.reduce((s, y, i) => s + Wm[i] * Math.cos(y[k]), 0));
  const D = Y.map((y) => y.map((v, k) => (angles.includes(k) ? wrap(v - m[k]) : v - m[k])));
  const C = m.map((_, a) => m.map((__, b) => D.reduce((s, d, i) => s + Wc[i] * d[a] * d[b], 0)));
  return { m, C, Y, D };
}
const motion = (x, u, dt) => [x[0] + u[0] * dt * Math.cos(x[2]), x[1] + u[0] * dt * Math.sin(x[2]), wrap(x[2] + u[1] * dt)];
const measure = (x, lm) => [Math.hypot(lm[0] - x[0], lm[1] - x[1]), wrap(Math.atan2(lm[1] - x[1], lm[0] - x[0]) - x[2])];
function jacM(x, u, dt) {
  const c = Math.cos(x[2]), s = Math.sin(x[2]), v = u[0];
  return [[[1, 0, -v * dt * s], [0, 1, v * dt * c], [0, 0, 1]], [[dt * c, 0], [dt * s, 0], [0, dt]]];
}
function jacH(x, lm, sign = -1) {
  const dx = lm[0] - x[0], dy = lm[1] - x[1], q = dx * dx + dy * dy, r = Math.sqrt(q);
  return [[-dx / r, -dy / r, 0], [dy / q, -dx / q, sign]];
}
function makeFilter(kind, x, P, M) { return { kind, x: x.slice(), P: P.map((r) => r.slice()), M, bug: "none" }; }
function fPredict(f, u, dt) {
  const [Fx, Fu] = jacM(f.x, u, dt), N = mm(mm(Fu, f.M), tr(Fu));
  if (f.kind === "ekf") { f.x = motion(f.x, u, dt); f.P = madd(mm(mm(Fx, f.P), tr(Fx)), N); }
  else { const r = ut(sigma(f.x, f.P), (s) => motion(s, u, dt), [2]); f.x = r.m; f.P = madd(r.C, N); }
  f.P = sym(f.P);
}
function applyKF(f, H, y, R) {
  const S = madd(mm(mm(H, f.P), tr(H)), R), K = mm(mm(f.P, tr(H)), inv2(S));
  f.x = f.x.map((v, i) => v + K[i][0] * y[0] + K[i][1] * y[1]);
  f.x[2] = wrap(f.x[2]);
  const IKH = msub(eye(3), mm(K, H));
  f.P = sym(madd(mm(mm(IKH, f.P), tr(IKH)), mm(mm(K, R), tr(K))));
}
function fUpdateLM(f, z, lm, R) {
  if (f.kind === "ekf") {
    const H = jacH(f.x, lm, f.bug === "sign" ? 1 : -1), h = measure(f.x, lm), y = [z[0] - h[0], z[1] - h[1]];
    if (f.bug !== "wrap") y[1] = wrap(y[1]);
    applyKF(f, H, y, R);
    return;
  }
  const sp = sigma(f.x, f.P), r = ut(sp, (s) => measure(s, lm), [1]), S = madd(r.C, R), Si = inv2(S);
  const DX = sp.X.map((s) => [s[0] - f.x[0], s[1] - f.x[1], wrap(s[2] - f.x[2])]);
  const Pxz = [0, 1, 2].map((a) => [0, 1].map((b) => DX.reduce((s, d, i) => s + sp.Wc[i] * d[a] * r.D[i][b], 0)));
  const K = mm(Pxz, Si), y = [z[0] - r.m[0], wrap(z[1] - r.m[1])];
  f.x = f.x.map((v, i) => v + K[i][0] * y[0] + K[i][1] * y[1]);
  f.x[2] = wrap(f.x[2]);
  f.P = sym(msub(f.P, mm(mm(K, S), tr(K))));
}
function fUpdatePos(f, z, R) { applyKF(f, [[1, 0, 0], [0, 1, 0]], [z[0] - f.x[0], z[1] - f.x[1]], R); }
function nees(f, xt) { return mahal([xt[0] - f.x[0], xt[1] - f.x[1], wrap(xt[2] - f.x[2])], f.P); }
const finite = (f) => f.x.every(Number.isFinite) && f.P.every((r) => r.every(Number.isFinite));

// ==========================================================================
// Tab 1: banana

const t1 = { p: [10, 0], sr: 0.1, sb: 30, fit: true, Z: null, res: null };
{ const g = gauss(5); t1.Z = Array.from({ length: 2000 }, () => [g(), g()]); }
function compute1() {
  const r0 = Math.max(0.5, Math.hypot(t1.p[0], t1.p[1])), b0 = Math.atan2(t1.p[1], t1.p[0]), sr = t1.sr, sb = t1.sb * D2R;
  const pts = t1.Z.map(([a, b]) => { const r = r0 + sr * a, th = b0 + sb * b; return [r * Math.cos(th), r * Math.sin(th)]; });
  const e1 = Math.exp(-(sb ** 2) / 2), e2 = Math.exp(-2 * sb ** 2), r2 = r0 ** 2 + sr ** 2;
  const mt = [r0 * Math.cos(b0) * e1, r0 * Math.sin(b0) * e1];
  const Ct = [[r2 * 0.5 * (1 + Math.cos(2 * b0) * e2) - mt[0] ** 2, r2 * 0.5 * Math.sin(2 * b0) * e2 - mt[0] * mt[1]], [0, r2 * 0.5 * (1 - Math.cos(2 * b0) * e2) - mt[1] ** 2]];
  Ct[1][0] = Ct[0][1];
  const J = [[Math.cos(b0), -r0 * Math.sin(b0)], [Math.sin(b0), r0 * Math.cos(b0)]];
  const ml = [r0 * Math.cos(b0), r0 * Math.sin(b0)], Cl = mm(mm(J, [[sr * sr, 0], [0, sb * sb]]), tr(J));
  const sp = sigma([r0, b0], [[sr * sr, 0], [0, sb * sb]], 1);
  const u = ut(sp, ([r, b]) => [r * Math.cos(b), r * Math.sin(b)]);
  const inside = (m, C) => { const Ci = inv2(C); return pts.filter((p) => { const a = p[0] - m[0], b = p[1] - m[1]; return a * (Ci[0][0] * a + Ci[0][1] * b) + b * (Ci[1][0] * a + Ci[1][1] * b) < 4; }).length / pts.length; };
  t1.res = { r0, b0, pts, mt, Ct, ml, Cl, mu: u.m, Cu: u.C, sig: u.Y, il: inside(ml, Cl), iu: inside(u.m, u.C), it: inside(mt, Ct) };
}
function refresh1() {
  compute1();
  const R = t1.res, d = (m) => Math.hypot(m[0] - R.mt[0], m[1] - R.mt[1]);
  const flag = (f) => (Math.abs(f - 0.865) < 0.06 ? GREEN : f < 0.865 ? RED : ORANGE);
  panel.querySelector("#st1").innerHTML = statRows([
    ["", "mean error", "points in its 2σ ellipse"],
    [`<span style="color:${GREEN}">exact</span>`, "0", `${num(100 * R.it, 1)} % (ideal 86.5 %)`],
    [`<span style="color:${RED}">linearised (EKF)</span>`, `${num(d(R.ml), 3)} m`, `<span style="color:${flag(R.il)}">${num(100 * R.il, 1)} %</span>`],
    [`<span style="color:${BLUE}">unscented (UKF)</span>`, `${num(d(R.mu), 3)} m`, `<span style="color:${flag(R.iu)}">${num(100 * R.iu, 1)} %</span>`],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>The banana</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A sensor at the origin reads a range and a bearing, with Gaussian noise σ(r) and σ(b). Converted to x-y, the readings bend into a banana. Three answers for its mean and covariance: exact, linearised (the EKF's) and unscented (the UKF's, from 5 sigma points).</p>
    <div id="sl1"></div>
    <div id="st1"></div>
    <p class="note">With a small bearing σ all three agree. Widen it: the linearised mean stays on the arc, where no sample is, and its ellipse becomes a sliver. The unscented mean follows the samples inside the arc. Drag the reading.</p>`;
  const sl = panel.querySelector("#sl1"), up = () => { refresh1(); stage.draw(); };
  slider(sl, { label: "σ(r)", min: 0.05, max: 3, step: 0.05, value: t1.sr, unit: " m", decimals: 2, onInput: (v) => { t1.sr = v; up(); } });
  slider(sl, { label: "σ(b)", min: 1, max: 60, step: 1, value: t1.sb, unit: "°", decimals: 0, onInput: (v) => { t1.sb = v; up(); } });
  stage.handles = [];
  stage.addHandle({ get: () => t1.p, set: (p) => { const r = clamp(Math.hypot(p[0], p[1]), 2, 14); const b = Math.atan2(p[1], p[0]); t1.p = [r * Math.cos(b), r * Math.sin(b)]; refresh1(); }, color: INK2 });
  caption.innerHTML = `<b>Range-bearing to x-y</b>: <span style="color:${GREY}">samples</span>, <span style="color:${GREEN}">exact (×)</span>, <span style="color:${RED}">linearised</span> and <span style="color:${BLUE}">unscented</span> means with 2σ ellipses; blue dots are the sigma points.`;
  hint.textContent = "Drag the reading; widen the bearing σ";
  refresh1();
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -3, 16, -12.5, 12.5); }
  s.grid({ minor: 1, major: 5, labels: true });
  const R = t1.res, ctx = s.ctx;
  ctx.fillStyle = "rgba(110,119,129,.35)";
  for (const p of R.pts) { const [x, y] = s.toScreen(p); ctx.fillRect(x - 1, y - 1, 2, 2); }
  s.poly(ellipsePts(R.mt, R.Ct), { stroke: GREEN, width: 2, dash: [6, 4] });
  s.poly(ellipsePts(R.ml, R.Cl), { stroke: RED, width: 2, fill: RED, alpha: 0.12 });
  s.poly(ellipsePts(R.mu, R.Cu), { stroke: BLUE, width: 2 });
  const cx = 7 / s.scale;
  s.line([R.mt[0] - cx, R.mt[1] - cx], [R.mt[0] + cx, R.mt[1] + cx], { color: GREEN, width: 2.5 });
  s.line([R.mt[0] - cx, R.mt[1] + cx], [R.mt[0] + cx, R.mt[1] - cx], { color: GREEN, width: 2.5 });
  s.dot(R.ml, { r: 5, color: RED });
  s.dot(R.mu, { r: 4, color: BLUE });
  R.sig.forEach((p) => s.dot(p, { r: 4, color: "#fff", stroke: BLUE }));
  s.line([0, 0], t1.p, { color: INK2, width: 1, dash: [3, 4] });
  s.poly([[0.45, 0], [-0.3, 0.3], [-0.3, -0.3]], { fill: INK, stroke: INK });
  s.text([0, -0.8], "sensor", { color: INK2, font: "11px system-ui", align: "center" });
}

// ==========================================================================
// Tab 2: localisation

const LM0 = [[-8, -8], [8, -8], [8, 8], [-8, 8], [0, 0]];
const t2 = { lms: LM0.map((p) => p.slice()), bug: "none", seed: 1, fit: true, st: null, speed: 2 };
const M2 = [[0.01, 0], [0, 0.0025]], R2 = [[0.01, 0], [0, (2 * D2R) ** 2]];
function reset2() {
  const xt = [6, 0, Math.PI / 2], x0 = [6.1, -0.1, Math.PI / 2 + 0.05], P0 = [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.0025]];
  const ekf = makeFilter("ekf", x0, P0, M2), ukf = makeFilter("ukf", x0, P0, M2);
  ekf.bug = t2.bug;
  t2.st = { g: gauss(100 + t2.seed), xt, dr: x0.slice(), ekf, ukf, k: 0, acc: 0, rays: [], tr: [], te: [], tu: [], td: [], err: { ekf: [], ukf: [], dr: [] }, ne: { ekf: [], ukf: [] }, lost: 0 };
}
function step2() {
  const S = t2.st, g = S.g, dt = 0.1, u = [1, 1 / 6];
  S.xt = motion(S.xt, [u[0] + 0.1 * g(), u[1] + 0.05 * g()], dt);
  fPredict(S.ekf, u, dt); fPredict(S.ukf, u, dt);
  S.dr = motion(S.dr, u, dt);
  S.k++;
  if (S.k % 5 === 0) {
    S.rays = [];
    for (const lm of t2.lms) {
      if (Math.hypot(lm[0] - S.xt[0], lm[1] - S.xt[1]) > 12) continue;
      const h = measure(S.xt, lm), z = [h[0] + 0.1 * g(), wrap(h[1] + 2 * D2R * g())];
      fUpdateLM(S.ekf, z, lm, R2); fUpdateLM(S.ukf, z, lm, R2);
      S.rays.push(lm);
    }
  }
  if (!finite(S.ekf)) { S.ekf.x = S.dr.slice(); S.ekf.P = [[1, 0, 0], [0, 1, 0], [0, 0, 0.1]]; S.lost++; }
  const push = (a, v, n) => { a.push(v); if (a.length > n) a.shift(); };
  push(S.tr, S.xt.slice(0, 2), 400); push(S.te, S.ekf.x.slice(0, 2), 400); push(S.tu, S.ukf.x.slice(0, 2), 400); push(S.td, S.dr.slice(0, 2), 400);
  const e = (x) => (x[0] - S.xt[0]) ** 2 + (x[1] - S.xt[1]) ** 2;
  push(S.err.ekf, e(S.ekf.x), 300); push(S.err.ukf, e(S.ukf.x), 300); push(S.err.dr, e(S.dr), 300);
  push(S.ne.ekf, nees(S.ekf, S.xt), 300); push(S.ne.ukf, nees(S.ukf, S.xt), 300);
}
function refresh2() {
  const S = t2.st, rms = (a) => Math.sqrt(a.reduce((s, v) => s + v, 0) / Math.max(1, a.length)), avg = (a) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
  const nf = (v) => `<span style="color:${v > 6 ? RED : v < 1.5 ? ORANGE : GREEN}">${v > 999 ? num(v, 0) : num(v, 2)}</span>`;
  panel.querySelector("#st2").innerHTML = statRows([
    ["last 30 s", "RMS position", "mean NEES (3 ideal)"],
    [`<span style="color:${RED}">EKF${t2.bug === "none" ? "" : " (bugged)"}</span>`, `${num(rms(S.err.ekf), 3)} m`, nf(avg(S.ne.ekf))],
    [`<span style="color:${BLUE}">UKF</span>`, `${num(rms(S.err.ukf), 3)} m`, nf(avg(S.ne.ukf))],
    [`<span style="color:${ORANGE}">dead reckoning</span>`, `${num(rms(S.err.dr), 3)} m`, `t = ${num(S.k / 10, 0)} s`],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>EKF and UKF localisation</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot circles with noisy odometry (σ 0.1 m/s, 0.05 rad/s) and reads range and bearing (σ 0.1 m, 2°) to every landmark within 12 m, twice a second. The EKF and the UKF get the same data. Ellipses are 2σ, enlarged ×5.</p>
    <div class="btn-row" id="bug2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Correct, the two filters are indistinguishable: near-linear models, small uncertainty. Switch the EKF's bearing innovation to unwrapped: it is fine until a landmark sits behind the robot (bearing near ±180°). The wrong sign in the Jacobian loses it within seconds. Drag landmarks away to see how few it needs.</p>`;
  segmented(panel.querySelector("#bug2"), ["Correct EKF", "Unwrapped bearing", "Wrong sign in H"], ["none", "wrap", "sign"].indexOf(t2.bug), (i) => { t2.bug = ["none", "wrap", "sign"][i]; t2.st.ekf.bug = t2.bug; });
  const b = panel.querySelector("#b2");
  button(b, "Restart", () => { reset2(); }, { primary: true });
  button(b, "New noise", () => { t2.seed++; reset2(); });
  button(b, "Reset landmarks", () => { t2.lms.forEach((p, i) => { p[0] = LM0[i][0]; p[1] = LM0[i][1]; }); });
  stage.handles = [];
  t2.lms.forEach((p) => stage.addHandle({ get: () => p, set: (q) => { p[0] = clamp(q[0], -14, 14); p[1] = clamp(q[1], -11, 11); }, color: INK, radius: 10 }));
  caption.innerHTML = `<b>Localisation</b>: landmarks ★ (drag them), <span style="color:${INK}">truth</span>, <span style="color:${ORANGE}">dead reckoning</span>, <span style="color:${RED}">EKF</span>, <span style="color:${BLUE}">UKF</span>; grey rays are this instant's readings.`;
  hint.textContent = "Switch on a bug; drag the landmarks";
  reset2();
  let fr = 0;
  startLoop((dt) => { const S = t2.st; S.acc += dt * t2.speed; while (S.acc >= 0.1) { S.acc -= 0.1; step2(); } if (fr++ % 8 === 0) refresh2(); stage.draw(); });
}
function star(s, p, r, color) {
  const pts = Array.from({ length: 10 }, (_, i) => { const a = Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r; return [p[0] + rr * Math.cos(a), p[1] + rr * Math.sin(a)]; });
  s.poly(pts, { fill: color, stroke: color, width: 1 });
}
function robotPose(s, x, color, size = 0.6, fill = true) {
  const c = Math.cos(x[2]), sn = Math.sin(x[2]), P = (a, b) => [x[0] + a * c - b * sn, x[1] + a * sn + b * c];
  s.poly([P(size, 0), P(-size * 0.6, size * 0.5), P(-size * 0.6, -size * 0.5)], fill ? { fill: color, stroke: color } : { stroke: color, width: 1.5 });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -12, 12, -10.5, 10.5); }
  s.grid({ minor: 1, major: 5, labels: false });
  const S = t2.st;
  for (const lm of S.rays) s.line(S.xt, lm, { color: GREY, width: 1, alpha: 0.7 });
  t2.lms.forEach((p) => { s.poly(Array.from({ length: 40 }, (_, i) => [p[0] + 12 * Math.cos((i / 40) * 2 * Math.PI), p[1] + 12 * Math.sin((i / 40) * 2 * Math.PI)]), { stroke: GREY, width: 0.6, alpha: 0.25, dash: [2, 5] }); });
  if (S.tr.length > 1) {
    s.poly(S.tr, { stroke: INK, width: 1.2, closed: false, alpha: 0.45 });
    s.poly(S.td, { stroke: ORANGE, width: 1.2, closed: false });
    s.poly(S.te, { stroke: RED, width: 1.4, closed: false });
    s.poly(S.tu, { stroke: BLUE, width: 1.4, closed: false, dash: [5, 3] });
  }
  s.poly(ellipsePts(S.ekf.x, S.ekf.P, 10), { stroke: RED, fill: RED, alpha: 0.12, width: 1 });
  s.poly(ellipsePts(S.ukf.x, S.ukf.P, 10), { stroke: BLUE, width: 1.2, dash: [4, 3] });
  robotPose(s, S.xt, INK, 0.7);
  robotPose(s, S.ekf.x, RED, 0.6, false);
  robotPose(s, S.ukf.x, BLUE, 0.6, false);
  t2.lms.forEach((p) => star(s, p, 0.55, INK));
}

// ==========================================================================
// Tab 3: alignment

const t3 = { sd: 120, seed: 1, st: null, hold: 0 };
const M3 = [[0.0025, 0], [0, 0.0004]], R3 = [[0.25, 0], [0, 0.25]];
function reset3() {
  const g = gauss(300 + t3.seed), sd = t3.sd * D2R;
  const xt = [0, 0, (2 * g.u() - 1) * Math.PI];
  const x0 = [0.5 * g(), 0.5 * g(), wrap(xt[2] + sd * g())], P0 = [[0.25, 0, 0], [0, 0.25, 0], [0, 0, sd * sd]];
  t3.st = { g, xt, ekf: makeFilter("ekf", x0, P0, M3), ukf: makeFilter("ukf", x0, P0, M3), k: 0, acc: 0, fixes: [], tr: [xt.slice(0, 2)], te: [x0.slice(0, 2)], tu: [x0.slice(0, 2)], h: [] };
  t3.hold = 0;
}
function step3() {
  const S = t3.st, g = S.g, dt = 0.1, u = [2, 0.1 * Math.sin(0.2 * S.k * dt)];
  S.xt = motion(S.xt, [u[0] + 0.05 * g(), u[1] + 0.02 * g()], dt);
  fPredict(S.ekf, u, dt); fPredict(S.ukf, u, dt);
  S.k++;
  if (S.k % 10 === 0) {
    const z = [S.xt[0] + 0.5 * g(), S.xt[1] + 0.5 * g()];
    fUpdatePos(S.ekf, z, R3); fUpdatePos(S.ukf, z, R3);
    S.fixes.push(z);
  }
  S.tr.push(S.xt.slice(0, 2)); S.te.push(S.ekf.x.slice(0, 2)); S.tu.push(S.ukf.x.slice(0, 2));
  S.h.push({ t: S.k / 10, he: Math.abs(wrap(S.xt[2] - S.ekf.x[2])) / D2R, hu: Math.abs(wrap(S.xt[2] - S.ukf.x[2])) / D2R, se: 2 * Math.sqrt(S.ekf.P[2][2]) / D2R, su: 2 * Math.sqrt(S.ukf.P[2][2]) / D2R, ne: nees(S.ekf, S.xt), nu: nees(S.ukf, S.xt) });
}
function refresh3() {
  const S = t3.st, H = S.h, last = H[H.length - 1];
  if (!last) return;
  const cov = (e, s) => (e <= s ? `<span style="color:${GREEN}">inside its 2σ</span>` : `<span style="color:${RED}">outside its 2σ</span>`);
  panel.querySelector("#st3").innerHTML = statRows([
    ["t", `${num(last.t, 1)} s`, `run ${t3.seed}`],
    [`<span style="color:${RED}">EKF heading error</span>`, `${num(last.he, 1)}° (2σ ${num(last.se, 1)}°)`, cov(last.he, last.se)],
    [`<span style="color:${BLUE}">UKF heading error</span>`, `${num(last.hu, 1)}° (2σ ${num(last.su, 1)}°)`, cov(last.hu, last.su)],
  ]);
  if (H.length > 2) {
    const xs = H.map((r) => r.t);
    chart(panel.querySelector("#c3a"), { x0: 0, x1: 30, y0: 0, y1: 60, ticks: [0, 20, 40, 60], xlabel: "time (s)", title: "heading error (°), solid; its 2σ, dashed",
      series: [{ xs, ys: H.map((r) => r.se), color: RED, dash: [4, 3], width: 1 }, { xs, ys: H.map((r) => r.su), color: BLUE, dash: [4, 3], width: 1 }, { xs, ys: H.map((r) => r.he), color: RED }, { xs, ys: H.map((r) => r.hu), color: BLUE }] });
    chart(panel.querySelector("#c3b"), { x0: 0, x1: 30, y0: 0, y1: 20, ticks: [0, 3, 10, 20], xlabel: "time (s)", title: "NEES (3 if consistent)",
      series: [{ xs, ys: H.map((r) => r.ne), color: RED, width: 1.2 }, { xs, ys: H.map((r) => r.nu), color: BLUE, width: 1.2 }] });
  }
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Heading from GPS alone</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A car drives at 2 m/s; GPS gives position (σ 0.5 m) once a second, never heading. Its heading at start is uncertain by σ(θ₀). The filters must infer it from how the fixes move.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="c3a"></canvas>
    <canvas class="chart" id="c3b"></canvas>
    <p class="note">At 10° the two filters are identical. At 120° the EKF's first linearisations are taken far from the truth: its 2σ often fails to cover the error and its NEES shoots up. The UKF is better but not immune: no single Gaussian can say "somewhere around the circle". Try several runs.</p>`;
  slider(panel.querySelector("#sl3"), { label: "σ(θ₀)", min: 5, max: 170, step: 5, value: t3.sd, unit: "°", decimals: 0, onInput: (v) => { t3.sd = v; reset3(); } });
  const b = panel.querySelector("#b3");
  button(b, "New run", () => { t3.seed++; reset3(); }, { primary: true });
  button(b, "Replay", () => { reset3(); });
  stage.handles = [];
  caption.innerHTML = `<b>Alignment</b>: <span style="color:${INK}">truth</span>, <span style="color:${GREEN}">GPS fixes</span>, <span style="color:${RED}">EKF</span> and <span style="color:${BLUE}">UKF</span> with their 2σ heading fans.`;
  hint.textContent = "Raise the initial heading σ; try new runs";
  reset3();
  let fr = 0;
  startLoop((dt) => {
    const S = t3.st;
    if (S.k >= 300) { t3.hold += dt; if (t3.hold > 2.5) { t3.seed++; reset3(); } }
    else { S.acc += dt * 3; while (S.acc >= 0.1 && S.k < 300) { S.acc -= 0.1; step3(); } }
    if (fr++ % 6 === 0) refresh3();
    stage.draw();
  });
}
function fan(s, x, sd, color, R = 7) {
  const a0 = x[2] - Math.min(sd, Math.PI), a1 = x[2] + Math.min(sd, Math.PI), n = 30;
  const pts = [[x[0], x[1]], ...Array.from({ length: n + 1 }, (_, i) => { const a = a0 + ((a1 - a0) * i) / n; return [x[0] + R * Math.cos(a), x[1] + R * Math.sin(a)]; })];
  s.poly(pts, { fill: color, stroke: color, alpha: 0.13, width: 1 });
  s.arrow(x.slice(0, 2), [x[0] + R * Math.cos(x[2]), x[1] + R * Math.sin(x[2])], { color, width: 2, head: 9 });
}
function draw3(s) {
  const S = t3.st;
  if (s.w > 50) { s.scale = Math.min(s.w, s.h) / 36; s.center = [S.xt[0], S.xt[1]]; }
  s.grid({ minor: 2, major: 10, labels: false });
  s.poly(S.tr, { stroke: INK, width: 1.4, closed: false, alpha: 0.6 });
  if (S.te.length > 1) { s.poly(S.te, { stroke: RED, width: 1.3, closed: false }); s.poly(S.tu, { stroke: BLUE, width: 1.3, closed: false, dash: [5, 3] }); }
  S.fixes.slice(-15).forEach((z) => s.dot(z, { r: 3, color: GREEN }));
  fan(s, S.ekf.x, 2 * Math.sqrt(S.ekf.P[2][2]), RED);
  fan(s, S.ukf.x, 2 * Math.sqrt(S.ukf.P[2][2]), BLUE);
  robotPose(s, S.xt, INK, 1.0);
  s.dot([0, 0], { r: 4, color: INK2 });
  s.text([0, -1.4], "start", { color: INK2, font: "11px system-ui", align: "center" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Banana", "Localisation", "Alignment"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#localisation": 1, "#alignment": 2 }[location.hash] ?? 0);
reportHeight();
