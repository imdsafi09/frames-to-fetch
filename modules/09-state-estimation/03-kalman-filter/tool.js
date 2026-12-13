// Kalman Lab: Lesson 9.3
//   Tab 1  "1D filter"  predict and update with Gaussians, animated step by step; gain and variance traced
//   Tab 2  "Tracking"   a manoeuvring target in a plane, a constant-velocity filter, ellipse, NEES and NIS
//   Tab 3  "Fusion"     accelerometer + GPS, with and without the bias state, and a GPS outage

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 30, center: [0, 3], minScale: 2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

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
  return () => { if (spare !== null) { const s = spare; spare = null; return s; } let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0); const f = Math.sqrt((-2 * Math.log(r)) / r); spare = y * f; return x * f; };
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
  for (const v of ticks) { ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke(); ctx.fillStyle = "#6e7781"; ctx.fillText(num(v, v % 1 ? 2 : 0), Lm - 3, Y(v) + 3); }
  for (const { xs, ys, color, dash, width } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width ?? 1.5; ctx.setLineDash(dash ?? []); ctx.beginPath();
    ys.forEach((y, i) => (i ? ctx.lineTo(X(xs[i]), Y(y)) : ctx.moveTo(X(xs[i]), Y(y))));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 10);
  ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3);
}
const pdf = (x, m, v) => Math.exp((-0.5 * (x - m) ** 2) / v) / Math.sqrt(2 * Math.PI * v);
// tiny matrix helpers (arrays of rows)
const mm = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const madd = (A, B) => A.map((r, i) => r.map((a, j) => a + B[i][j]));

// ==========================================================================
// Tab 1: 1D filter

const t1 = { q: 0.5, r: 1.0, u: 1.5, play: 1, speed: 1, g: gauss(3), st: null, fit: true };
function reset1() {
  t1.st = { x: 0, m: 0, v: 4, phase: 0, tA: 0, pred: null, z: null, post: null, hist: [], k: 0 };
}
function stepPhase() {
  const S = t1.st;
  if (S.phase === 0) {
    S.x += t1.u + t1.q * t1.g();
    S.pred = { m: S.m + t1.u, v: S.v + t1.q ** 2 };
    S.phase = 1;
  } else if (S.phase === 1) {
    S.z = S.x + t1.r * t1.g();
    S.phase = 2;
  } else if (S.phase === 2) {
    const R = t1.r ** 2, K = S.pred.v / (S.pred.v + R);
    S.post = { m: S.pred.m + K * (S.z - S.pred.m), v: (1 - K) * S.pred.v, K };
    S.phase = 3;
  } else {
    S.k++;
    S.hist.push({ k: S.k, K: S.post.K, v: S.post.v, e: S.post.m - S.x });
    if (S.hist.length > 60) S.hist.shift();
    S.m = S.post.m; S.v = S.post.v; S.pred = S.z = S.post = null; S.phase = 0;
  }
  refresh1();
}
function refresh1() {
  const S = t1.st, h = S.hist, last = h[h.length - 1];
  const vinf = (() => { let P = 4; for (let i = 0; i < 500; i++) { const Pm = P + t1.q ** 2; P = (Pm * t1.r ** 2) / (Pm + t1.r ** 2); } return P; })();
  const Kinf = (vinf + t1.q ** 2) / (vinf + t1.q ** 2 + t1.r ** 2);
  panel.querySelector("#st1").innerHTML = statRows([
    ["step", `${S.k}`, ["ready to predict", "predicted", "measured", "updated"][S.phase]],
    ["gain K", last ? num(last.K, 3) : "—", `settles to ${num(Kinf, 3)}`],
    ["σ after update", last ? num(Math.sqrt(last.v), 3) : num(Math.sqrt(S.v), 3), `settles to ${num(Math.sqrt(vinf), 3)}`],
    ["error now", last ? num(last.e, 3) : "—", "estimate − truth"],
  ]);
  if (h.length > 1) chart(panel.querySelector("#c1"), {
    x0: h[0].k, x1: h[h.length - 1].k, y0: 0, y1: Math.max(1, ...h.map((r) => Math.sqrt(r.v))) * 1.1, ticks: [0, 0.5, 1],
    xlabel: "step", title: "gain K (purple) and σ (blue)",
    series: [{ xs: h.map((r) => r.k), ys: h.map((r) => r.K), color: PURPLE }, { xs: h.map((r) => r.k), ys: h.map((r) => Math.sqrt(r.v)), color: BLUE }],
  });
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Kalman filter in 1D</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Each step the robot is told to move u, but moves u plus noise (σ q). Then it measures its position (noise σ r). Predict: m⁻ = m + u, P⁻ = P + q². Update: K = P⁻/(P⁻ + r²), m = m⁻ + K(z − m⁻), P = (1 − K)P⁻.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="c1"></canvas>
    <p class="note">The gain settles to a constant within a few steps: a steady balance between how much the robot drifts (q) and how noisy the sensor is (r). Make r tiny: K → 1, trust the sensor. Make q tiny: K → 0, trust the prediction.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "q", min: 0.05, max: 3, step: 0.05, value: t1.q, decimals: 2, color: PURPLE, onInput: (v) => { t1.q = v; refresh1(); } });
  slider(sl, { label: "r", min: 0.1, max: 4, step: 0.05, value: t1.r, decimals: 2, color: GREEN, onInput: (v) => { t1.r = v; refresh1(); } });
  slider(sl, { label: "u", min: 0, max: 3, step: 0.1, value: t1.u, decimals: 1, onInput: (v) => { t1.u = v; } });
  const b = panel.querySelector("#b1");
  const pb = button(b, t1.play ? "Pause" : "Play", () => { t1.play = 1 - t1.play; pb.textContent = t1.play ? "Pause" : "Play"; }, { primary: true });
  button(b, "Next phase", () => { stepPhase(); stage.draw(); });
  button(b, "Restart", () => { reset1(); refresh1(); });
  stage.handles = [];
  caption.innerHTML = `<b>One step at a time</b>: <span style="color:${ORANGE}">belief</span> → <span style="color:${PURPLE}">predicted</span> → <span style="color:${GREEN}">measurement</span> → <span style="color:${BLUE}">updated</span>. The true robot ▲.`;
  hint.textContent = "Play, or step phase by phase";
  reset1(); refresh1();
  startLoop((dt) => { if (t1.play) { t1.st.tA += dt; if (t1.st.tA > 0.7) { t1.st.tA = 0; stepPhase(); } } stage.draw(); });
}
function draw1(s) {
  const S = t1.st;
  if (s.w > 50) { s.scale = Math.min(s.w / 22, s.h / 13); s.center = [S.m + (S.pred ? t1.u / 2 : 0), 4.5]; }
  const Y = 12, CAP = 10.5, x0 = s.center[0] - 12, x1 = s.center[0] + 12;
  s.line([x0, 0], [x1, 0], { color: INK2, width: 1 });
  for (let x = Math.ceil(x0); x <= x1; x++) { s.line([x, 0], [x, -0.15], { color: INK2, width: 1 }); if (x % 2 === 0) s.text([x, -0.55], String(x), { color: "#6e7781", font: "11px system-ui", align: "center" }); }
  const curve = (m, v, color, width, dash, fill) => {
    const pts = [];
    for (let i = 0; i <= 240; i++) { const x = x0 + ((x1 - x0) * i) / 240; pts.push([x, Math.min(CAP, Y * pdf(x, m, v))]); }
    if (fill) s.poly([[x0, 0], ...pts, [x1, 0]], { fill: color, stroke: color, alpha: 0.12, width: 0 });
    s.poly(pts, { stroke: color, width, closed: false, dash });
  };
  curve(S.m, S.v, ORANGE, S.phase === 0 ? 2.4 : 1.2, S.phase === 0 ? null : [3, 3], S.phase === 0);
  if (S.pred) curve(S.pred.m, S.pred.v, PURPLE, 2, [7, 4]);
  if (S.z !== null) { curve(S.z, t1.r ** 2, GREEN, 1.8); s.dot([S.z, 0], { r: 5, color: GREEN }); }
  if (S.post) curve(S.post.m, S.post.v, BLUE, 2.6, null, true);
  s.poly([[S.x, 0.05], [S.x - 0.25, -0.6], [S.x + 0.25, -0.6]], { fill: INK, stroke: INK });
  if (S.pred && S.phase === 1) s.arrow([S.m, 0.6], [S.pred.m, 0.6], { color: PURPLE, width: 1.5, head: 8 });
}

// ==========================================================================
// Tab 2: tracking

const t2 = { lq: 0.3, r: 2, rate: 5, g: gauss(11), st: null, fit: true };
function target(t) {
  const w = 0.1;
  return { p: [40 * Math.sin(w * t), 25 * Math.sin(2 * w * t)], v: [40 * w * Math.cos(w * t), 50 * w * Math.cos(2 * w * t)] };
}
function reset2() {
  const tg = target(0);
  t2.st = { t: 0, acc: 0, ax: [0, 1].map((i) => ({ x: [tg.p[i], 0], P: [[t2.r ** 2, 0], [0, 25]] })), trail: [], est: [], zs: [], nees: [], nis: [], se: [] };
}
function step2() {
  const S = t2.st, dt = 1 / t2.rate, q = Math.pow(10, t2.lq), R = t2.r ** 2;
  S.t += dt;
  const tg = target(S.t);
  const F = [[1, dt], [0, 1]], Q = [[(q * dt ** 3) / 3, (q * dt ** 2) / 2], [(q * dt ** 2) / 2, q * dt]];
  let ne = 0, ni = 0;
  const z = [tg.p[0] + t2.r * t2.g(), tg.p[1] + t2.r * t2.g()];
  S.ax.forEach((A, i) => {
    const x = [A.x[0] + dt * A.x[1], A.x[1]], P = madd(mm(mm(F, A.P), tr(F)), Q);
    const y = z[i] - x[0], Sv = P[0][0] + R, K = [P[0][0] / Sv, P[1][0] / Sv];
    A.x = [x[0] + K[0] * y, x[1] + K[1] * y];
    const IKH = [[1 - K[0], 0], [-K[1], 1]];
    A.P = madd(mm(mm(IKH, P), tr(IKH)), [[K[0] * K[0] * R, K[0] * K[1] * R], [K[1] * K[0] * R, K[1] * K[1] * R]]);
    ni += (y * y) / Sv;
    const e = [tg.p[i] - A.x[0], tg.v[i] - A.x[1]], d = A.P[0][0] * A.P[1][1] - A.P[0][1] ** 2;
    ne += (A.P[1][1] * e[0] ** 2 - 2 * A.P[0][1] * e[0] * e[1] + A.P[0][0] * e[1] ** 2) / d;
  });
  const push = (arr, v, n) => { arr.push(v); if (arr.length > n) arr.shift(); };
  push(S.trail, tg.p, 400); push(S.est, [S.ax[0].x[0], S.ax[1].x[0]], 400); push(S.zs, z, 25);
  push(S.nees, ne, 300); push(S.nis, ni, 300);
  push(S.se, (S.ax[0].x[0] - tg.p[0]) ** 2 + (S.ax[1].x[0] - tg.p[1]) ** 2, 300);
}
function refresh2() {
  const S = t2.st, n = S.nees.length;
  if (!n) return;
  const avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const ne = avg(S.nees), ni = avg(S.nis);
  const flag = (v, lo, hi) => (v > hi ? `<span style="color:${RED}">overconfident</span>` : v < lo ? `<span style="color:${ORANGE}">too cautious</span>` : `<span style="color:${GREEN}">consistent</span>`);
  panel.querySelector("#st2").innerHTML = statRows([
    ["RMS position", `${num(Math.sqrt(avg(S.se)), 2)} m`, `fixes: ${num(t2.r * Math.SQRT2, 2)} m`],
    ["NEES (n = 4)", num(ne, 2), flag(ne, 3.2, 5.0)],
    ["NIS (m = 2)", num(ni, 2), flag(ni, 1.5, 2.6)],
    ["q", `${num(Math.pow(10, t2.lq), 3)} m²/s³`, `last ${n} steps`],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Tracking a manoeuvring target</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A target flies a figure of eight (accelerations up to 1 m/s²). Noisy position fixes; a constant-velocity Kalman filter per axis. The ellipse is the filter's 2σ position (×3 for visibility).</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Lower q until the estimate lags on the curves: NEES climbs (overconfident). Raise it and the estimate gets jittery while NEES drops below 4. The NIS needs no truth: it is what you can watch on a real robot.</p>`;
  const sl = panel.querySelector("#sl2"), re = () => { reset2(); };
  slider(sl, { label: "log₁₀ q", min: -3, max: 2, step: 0.1, value: t2.lq, decimals: 1, color: PURPLE, onInput: (v) => { t2.lq = v; } });
  slider(sl, { label: "r", min: 0.2, max: 6, step: 0.1, value: t2.r, unit: " m", decimals: 1, color: GREEN, onInput: (v) => { t2.r = v; } });
  slider(sl, { label: "fix rate", min: 1, max: 20, step: 1, value: t2.rate, unit: " Hz", decimals: 0, onInput: (v) => { t2.rate = v; } });
  button(panel.querySelector("#b2"), "Restart", re);
  stage.handles = [];
  caption.innerHTML = `<b>Tracking</b>: <span style="color:${INK}">true path</span>, <span style="color:${GREEN}">fixes</span>, <span style="color:${BLUE}">estimate</span> with its 2σ ellipse (×3) and velocity.`;
  hint.textContent = "Tune q and r; watch NEES and NIS";
  reset2();
  let fr = 0;
  startLoop((dt) => { const S = t2.st; S.acc += dt * 4; while (S.acc > 1 / t2.rate) { S.acc -= 1 / t2.rate; step2(); } if (fr++ % 8 === 0) refresh2(); stage.draw(); });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -48, 48, -32, 38); }
  s.grid({ minor: 5, major: 10, labels: false });
  const S = t2.st;
  if (S.trail.length > 1) s.poly(S.trail, { stroke: INK, width: 1.2, closed: false, alpha: 0.5 });
  if (S.est.length > 1) s.poly(S.est, { stroke: BLUE, width: 1.6, closed: false });
  S.zs.forEach((z, i) => s.dot(z, { r: 2.5, color: GREEN, alpha: 0.3 + (0.7 * i) / S.zs.length }));
  const ax = S.ax, c = [ax[0].x[0], ax[1].x[0]];
  const a = ax[0].P[0][0], b = ax[1].P[0][0];
  const pts = Array.from({ length: 40 }, (_, i) => { const th = (i / 40) * 2 * Math.PI; return [c[0] + 6 * Math.sqrt(a) * Math.cos(th), c[1] + 6 * Math.sqrt(b) * Math.sin(th)]; });
  s.poly(pts, { stroke: BLUE, fill: BLUE, alpha: 0.15, width: 1 });
  s.arrow(c, [c[0] + 2 * ax[0].x[1], c[1] + 2 * ax[1].x[1]], { color: BLUE, width: 2, head: 8 });
  const tg = S.trail[S.trail.length - 1];
  if (tg) s.dot(tg, { r: 4, color: INK });
}

// ==========================================================================
// Tab 3: fusion

const D3 = 0.01;
const t3 = { bias: 0.05, sg: 1.5, sa: 0.1, out: false, g: gauss(21), st: null };
function reset3() {
  t3.st = {
    t: 0, p: 0, v: 2, acc: 0,
    A: { x: [[0], [2]], P: [[1, 0], [0, 0.1]] },
    B: { x: [[0], [2], [0]], P: [[1, 0, 0], [0, 0.1, 0], [0, 0, 0.01]] },
    hist: [],
  };
}
function kfStep(f, F, Bu, Q, z, R) {
  f.x = madd(mm(F, f.x), Bu);
  f.P = madd(mm(mm(F, f.P), tr(F)), Q);
  if (z === null) return;
  const n = f.x.length, S = f.P[0][0] + R, K = f.P.map((r) => r[0] / S), y = z - f.x[0][0];
  f.x = f.x.map((r, i) => [r[0] + K[i] * y]);
  const IKH = f.P.map((_, i) => f.P.map((__, j) => (i === j ? 1 : 0) - (j === 0 ? K[i] : 0)));
  f.P = madd(mm(mm(IKH, f.P), tr(IKH)), K.map((ki) => K.map((kj) => ki * kj * R)));
  void n;
}
function step3() {
  const S = t3.st, t = S.t, g = t3.g;
  const a = 0.6 * Math.sin((2 * Math.PI * t) / 23) + 0.4 * Math.sin((2 * Math.PI * t) / 7.3);
  S.v += a * D3; S.p += S.v * D3; S.t += D3;
  const am = a + t3.bias + t3.sa * g();
  const fix = Math.round(S.t / D3) % 100 === 0 && !t3.out ? S.p + t3.sg * g() : null;
  const b2 = [[D3 * D3 / 2], [D3]], R = t3.sg ** 2;
  kfStep(S.A, [[1, D3], [0, 1]], b2.map((r) => [r[0] * am]), madd(mm(b2, tr(b2)).map((r) => r.map((v) => v * t3.sa ** 2)), [[0, 0], [0, 1e-6]]), fix, R);
  const b3 = [[D3 * D3 / 2], [D3], [0]];
  kfStep(S.B, [[1, D3, -D3 * D3 / 2], [0, 1, -D3], [0, 0, 1]], b3.map((r) => [r[0] * am]),
    madd(mm(b3, tr(b3)).map((r) => r.map((v) => v * t3.sa ** 2)), [[0, 0, 0], [0, 1e-6, 0], [0, 0, 1e-10]]), fix, R);
  if (Math.round(S.t / D3) % 10 === 0) {
    S.hist.push({ t: S.t, eA: S.A.x[0][0] - S.p, eB: S.B.x[0][0] - S.p, sB: 2 * Math.sqrt(S.B.P[0][0]), fix: fix === null ? null : fix - S.p, out: t3.out });
    while (S.hist.length && S.hist[0].t < S.t - 60) S.hist.shift();
  } else if (fix !== null) S.hist.push({ t: S.t, eA: S.A.x[0][0] - S.p, eB: S.B.x[0][0] - S.p, sB: 2 * Math.sqrt(S.B.P[0][0]), fix: fix - S.p, out: t3.out });
}
function refresh3() {
  const S = t3.st;
  panel.querySelector("#st3").innerHTML = statRows([
    ["time", `${num(S.t, 0)} s`, t3.out ? `<span style="color:${RED}">GPS lost</span>` : "GPS at 1 Hz"],
    [`<span style="color:${ORANGE}">no bias state</span>`, `error ${num(S.A.x[0][0] - S.p, 2)} m`, ""],
    [`<span style="color:${BLUE}">bias in the state</span>`, `error ${num(S.B.x[0][0] - S.p, 2)} m`, `2σ ${num(2 * Math.sqrt(S.B.P[0][0]), 2)} m`],
    ["bias estimate", `${num(S.B.x[2][0], 4)} m/s²`, `true ${num(t3.bias, 3)} · σ ${num(Math.sqrt(S.B.P[2][2]), 4)}`],
  ]);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Accelerometer + GPS</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The accelerometer (100 Hz, biased) drives the prediction; GPS (1 Hz) corrects it. Two filters run side by side: state (p, v), and state (p, v, bias). Running at 4× real time.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">Watch the bias estimate converge within half a minute, then cut the GPS: the filter with the bias state coasts, while the one without drifts away. Raise the bias to 0.2 m/s² to make the difference brutal.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "bias", min: 0, max: 0.2, step: 0.005, value: t3.bias, unit: " m/s²", decimals: 3, onInput: (v) => { t3.bias = v; } });
  slider(sl, { label: "GPS σ", min: 0.3, max: 5, step: 0.1, value: t3.sg, unit: " m", decimals: 1, color: GREEN, onInput: (v) => { t3.sg = v; } });
  const b = panel.querySelector("#b3");
  const ob = button(b, "Cut GPS", () => { t3.out = !t3.out; ob.textContent = t3.out ? "Restore GPS" : "Cut GPS"; }, { primary: true });
  button(b, "Restart", () => { reset3(); });
  stage.handles = [];
  caption.innerHTML = `<b>Position error</b> over the last 60 s: <span style="color:${GREY}">GPS fixes</span>, the filter <span style="color:${ORANGE}">without</span> and <span style="color:${BLUE}">with</span> the bias state (±2σ band).`;
  hint.textContent = "Cut the GPS";
  reset3();
  let fr = 0;
  startLoop((dt) => { const S = t3.st; S.acc += dt * 4; while (S.acc >= D3) { S.acc -= D3; step3(); } if (fr++ % 8 === 0) refresh3(); stage.draw(); });
}
function draw3(s) {
  const { ctx, w, h } = s, H = t3.st.hist, tn = t3.st.t;
  const L = 50, R = w - 16, T = 70, B = h - 36;
  const ymax = Math.max(4, ...H.map((r) => Math.min(60, Math.max(Math.abs(r.eA), Math.abs(r.eB), r.sB)))) * 1.1;
  const X = (t) => L + ((t - (tn - 60)) / 60) * (R - L), Y = (v) => (T + B) / 2 - (clamp(v, -ymax, ymax) / ymax) * ((B - T) / 2);
  ctx.font = "10px system-ui"; ctx.fillStyle = "#6e7781"; ctx.textAlign = "right"; ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1;
  const stepv = ymax > 30 ? 20 : ymax > 12 ? 5 : ymax > 6 ? 2 : 1;
  for (let v = -Math.floor(ymax / stepv) * stepv; v <= ymax; v += stepv) { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(R, Y(v)); ctx.stroke(); ctx.fillText(`${v} m`, L - 4, Y(v) + 3); }
  // outage shading
  ctx.fillStyle = "rgba(209,36,47,.07)";
  H.forEach((r, i) => { if (r.out && i) ctx.fillRect(X(H[i - 1].t), T, X(r.t) - X(H[i - 1].t) + 1, B - T); });
  // 2σ band
  ctx.fillStyle = "rgba(36,87,214,.14)"; ctx.beginPath();
  H.forEach((r, i) => (i ? ctx.lineTo(X(r.t), Y(r.eB + r.sB)) : ctx.moveTo(X(r.t), Y(r.eB + r.sB))));
  for (let i = H.length - 1; i >= 0; i--) ctx.lineTo(X(H[i].t), Y(H[i].eB - H[i].sB));
  ctx.closePath(); ctx.fill();
  ctx.fillStyle = GREY; H.forEach((r) => { if (r.fix !== null) { ctx.beginPath(); ctx.arc(X(r.t), Y(r.fix), 2.2, 0, 7); ctx.fill(); } });
  const line = (key, color, wdt) => { ctx.strokeStyle = color; ctx.lineWidth = wdt; ctx.beginPath(); H.forEach((r, i) => (i ? ctx.lineTo(X(r.t), Y(r[key])) : ctx.moveTo(X(r.t), Y(r[key])))); ctx.stroke(); };
  line("eA", ORANGE, 1.4); line("eB", BLUE, 1.8);
  ctx.fillStyle = "#6e7781"; ctx.textAlign = "center"; ctx.fillText("last 60 s", (L + R) / 2, B + 22);
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["1D filter", "Tracking", "Fusion"], (i) => {
  stopLoop();
  tab = i;
  t2.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#tracking": 1, "#fusion": 2 }[location.hash] ?? 0);
reportHeight();
