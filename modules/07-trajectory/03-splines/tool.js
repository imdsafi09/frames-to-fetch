// Spline Lab: Lesson 7.3
//   Tab 1  "Waypoints"  drag waypoints on a timeline: 7.1's piecewise cubic against natural and clamped splines
//   Tab 2  "Local"      drag one point of a path: the interpolating spline changes everywhere, the B-spline locally
//   Tab 3  "Knots"      drag waypoints in the plane: uniform, centripetal and chord-length knot times

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, tabs, button, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 200, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2", PINK = "#c94f7c";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const R2D = 180 / Math.PI, D2R = Math.PI / 180;

// ------------------------------------------------------------------ loop, view, charts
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
function fitView(s, x0, x1, y0, y1, frac = 0.9) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}
function sizeCanvas(cv) {
  const ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr;
  cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
const niceTop = (v) => { if (!(v > 0)) return 1; const p = 10 ** Math.floor(Math.log10(v)), m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };
function chart(cv, { xmin, xmax, series, title = "", xlabel = "", cursor = null, sym = true, unit = "" }) {
  const { ctx, w, h } = sizeCanvas(cv);
  let top = 0;
  for (const s of series) for (const y of s.ys) if (Number.isFinite(y)) top = Math.max(top, Math.abs(y));
  top = niceTop(top * 1.05);
  const ymin = sym ? -top : 0, ymax = top;
  const Lm = 40, Bm = xlabel ? 16 : 6, T = 14;
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(y, ymin, ymax) - ymin) / (ymax - ymin)) * (h - Bm - T);
  ctx.font = "10px system-ui";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const v of sym ? [-top, 0, top] : [0, top]) {
    ctx.strokeStyle = v === 0 ? "#c4c9d0" : "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(`${num(v, Math.abs(top) < 10 ? 1 : 0)}${v ? unit : ""}`, Lm - 3, Y(v) + 3);
  }
  for (const { xs, ys, color, width = 1.5, dash = null } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
    let pen = false;
    xs.forEach((x, i) => {
      if (!Number.isFinite(ys[i])) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);
  if (cursor !== null) { ctx.strokeStyle = INK2; ctx.beginPath(); ctx.moveTo(X(cursor), T); ctx.lineTo(X(cursor), h - Bm); ctx.stroke(); }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 10);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}

// ------------------------------------------------------------------ splines (one column at a time)
function thomas(a, b, c, d) {
  const n = b.length, cp = new Array(n).fill(0), dp = new Array(n).fill(0);
  cp[0] = n > 1 ? c[0] / b[0] : 0; dp[0] = d[0] / b[0];
  for (let i = 1; i < n; i++) {
    const m = b[i] - a[i] * cp[i - 1];
    cp[i] = i < n - 1 ? c[i] / m : 0;
    dp[i] = (d[i] - a[i] * dp[i - 1]) / m;
  }
  const x = dp.slice();
  for (let i = n - 2; i >= 0; i--) x[i] = dp[i] - cp[i] * x[i + 1];
  return x;
}
/** Knot accelerations of the cubic spline through (ts, qs): natural if v0/v1 are null, else clamped. */
function moments(ts, qs, v0 = null, v1 = null) {
  const n = ts.length, h = [], s = [];
  for (let i = 0; i < n - 1; i++) { h.push(ts[i + 1] - ts[i]); s.push((qs[i + 1] - qs[i]) / h[i]); }
  const a = new Array(n).fill(0), b = new Array(n).fill(1), c = new Array(n).fill(0), d = new Array(n).fill(0);
  for (let i = 1; i < n - 1; i++) { a[i] = h[i - 1]; b[i] = 2 * (h[i - 1] + h[i]); c[i] = h[i]; d[i] = 6 * (s[i] - s[i - 1]); }
  if (v0 !== null) { b[0] = 2 * h[0]; c[0] = h[0]; d[0] = 6 * (s[0] - v0); }
  if (v1 !== null) { a[n - 1] = h[n - 2]; b[n - 1] = 2 * h[n - 2]; d[n - 1] = 6 * (v1 - s[n - 2]); }
  return thomas(a, b, c, d);
}
/** [q, q̇, q̈] of the spline at t. */
function seval(ts, qs, M, t) {
  t = clamp(t, ts[0], ts[ts.length - 1]);
  let i = 0;
  while (i < ts.length - 2 && t >= ts[i + 1]) i++;
  const h = ts[i + 1] - ts[i], s = t - ts[i], u = ts[i + 1] - t;
  const q = (M[i] * u ** 3 + M[i + 1] * s ** 3) / (6 * h) + (qs[i] / h - (M[i] * h) / 6) * u + (qs[i + 1] / h - (M[i + 1] * h) / 6) * s;
  const qd = (-M[i] * u * u + M[i + 1] * s * s) / (2 * h) + (qs[i + 1] - qs[i]) / h - ((M[i + 1] - M[i]) * h) / 6;
  return [q, qd, (M[i] * u + M[i + 1] * s) / h];
}
/** 7.1's piecewise cubic with heuristic knot velocities. */
function heuristic(ts, qs) {
  const n = qs.length, v = new Array(n).fill(0);
  for (let i = 1; i < n - 1; i++) {
    const a = (qs[i] - qs[i - 1]) / (ts[i] - ts[i - 1]), b = (qs[i + 1] - qs[i]) / (ts[i + 1] - ts[i]);
    v[i] = a * b > 0 ? (a + b) / 2 : 0;
  }
  return (t) => {
    let i = 0;
    while (i < n - 2 && t >= ts[i + 1]) i++;
    const h = ts[i + 1] - ts[i], s = clamp(t - ts[i], 0, h), d = qs[i + 1] - qs[i];
    const c2 = (3 * d - (2 * v[i] + v[i + 1]) * h) / h ** 2, c3 = (-2 * d + (v[i] + v[i + 1]) * h) / h ** 3;
    return [qs[i] + v[i] * s + c2 * s * s + c3 * s ** 3, v[i] + 2 * c2 * s + 3 * c3 * s * s, 2 * c2 + 6 * c3 * s];
  };
}
function knotTimes(P, alpha) {
  const t = [0];
  for (let i = 1; i < P.length; i++) t.push(t[i - 1] + Math.max(1e-9, Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1])) ** alpha);
  return t.map((x) => x / t[t.length - 1]);
}
/** A planar spline through P with knot times ts: sample positions, velocities, accelerations. */
function spline2(P, ts, N) {
  const xs = P.map((p) => p[0]), ys = P.map((p) => p[1]);
  const Mx = moments(ts, xs), My = moments(ts, ys);
  const out = [];
  for (let k = 0; k <= N; k++) {
    const t = (ts[ts.length - 1] * k) / N, a = seval(ts, xs, Mx, t), b = seval(ts, ys, My, t);
    out.push({ t, p: [a[0], b[0]], v: [a[1], b[1]], a: [a[2], b[2]] });
  }
  return out;
}
const BW = (s) => [(1 - s) ** 3 / 6, (3 * s ** 3 - 6 * s * s + 4) / 6, (-3 * s ** 3 + 3 * s * s + 3 * s + 1) / 6, s ** 3 / 6];
/** Uniform cubic B-spline through control points C (arrays of [x, y]); u in [0, C.length − 3]. */
function bspline2(C, u) {
  const m = C.length - 1, k = Math.min(Math.floor(u), m - 3), w = BW(u - k);
  return [0, 1].map((j) => w.reduce((acc, wi, i) => acc + wi * C[k + i][j], 0));
}
function polyDist(p, W) {
  let best = Infinity;
  for (let i = 0; i < W.length - 1; i++) {
    const a = W[i], b = W[i + 1], d = [b[0] - a[0], b[1] - a[1]], L2 = d[0] * d[0] + d[1] * d[1] || 1;
    const t = clamp(((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / L2, 0, 1);
    best = Math.min(best, Math.hypot(p[0] - a[0] - t * d[0], p[1] - a[1] - t * d[1]));
  }
  return best;
}
function crossings(C) {
  let n = 0;
  for (let i = 0; i < C.length - 1; i++) {
    const p = C[i], r = [C[i + 1][0] - p[0], C[i + 1][1] - p[1]];
    for (let j = i + 2; j < C.length - 1; j++) {
      const q = C[j], s = [C[j + 1][0] - q[0], C[j + 1][1] - q[1]], den = r[0] * s[1] - r[1] * s[0];
      if (Math.abs(den) < 1e-15) continue;
      const qp = [q[0] - p[0], q[1] - p[1]];
      const t = (qp[0] * s[1] - qp[1] * s[0]) / den, u = (qp[0] * r[1] - qp[1] * r[0]) / den;
      if (t > 0 && t < 1 && u > 0 && u < 1) n++;
    }
  }
  return n;
}

// ==========================================================================
// Tab 1: waypoints on a timeline (world: x = time in s, y = angle / 60°)

const Q0 = [0, 40, 100, 70, 120, 110, 60, 90];
const t1 = { qs: Q0.slice(), ts: [0, 1, 2, 3, 4, 5, 6, 7], fit: true, curves: null, play: 0 };
function build1() {
  const qs = t1.qs.map((q) => q * D2R), ts = t1.ts, T = ts[ts.length - 1], N = 700;
  const Mn = moments(ts, qs), Mc = moments(ts, qs, 0, 0), heu = heuristic(ts, qs);
  const fns = [
    { name: "7.1 piecewise cubic", col: ORANGE, f: heu },
    { name: "natural spline", col: BLUE, f: (t) => seval(ts, qs, Mn, t) },
    { name: "clamped spline", col: PURPLE, f: (t) => seval(ts, qs, Mc, t) },
  ];
  t1.curves = fns.map((c) => {
    const xs = [], P = [], V = [], A = [];
    for (let k = 0; k <= N; k++) { const t = (T * k) / N, r = c.f(t); xs.push(t); P.push(r[0] * R2D); V.push(r[1] * R2D); A.push(r[2] * R2D); }
    let jump = 0;
    for (const tk of ts.slice(1, -1)) jump = Math.max(jump, Math.abs(c.f(tk - 1e-6)[2] - c.f(tk + 1e-6)[2]) * R2D);
    let E = 0;
    for (let k = 0; k < N; k++) E += ((A[k] * D2R) ** 2 + (A[k + 1] * D2R) ** 2) / 2 * (T / N);
    return { ...c, xs, P, V, A, jump, E };
  });
}
function refresh1() {
  const rows = [["", "peak speed · accel", "q̈ jump · ∫q̈² dt"]];
  for (const c of t1.curves) rows.push([`<span style="color:${c.col}">${c.name}</span>`, `${num(Math.max(...c.V.map(Math.abs)), 0)} °/s · ${num(Math.max(...c.A.map(Math.abs)), 0)} °/s²`,
    `<span class="${c.jump > 1 ? "bad" : "ok"}">${num(c.jump, 0)} °/s²</span> · ${num(c.E, 2)}`]);
  panel.querySelector("#st1").innerHTML = statRows(rows);
  const T = t1.ts[t1.ts.length - 1];
  chart(panel.querySelector("#v1"), { xmin: 0, xmax: T, series: t1.curves.map((c) => ({ xs: c.xs, ys: c.V, color: c.col, width: 1.3 })), title: "velocity (°/s)", cursor: t1.play });
  chart(panel.querySelector("#a1"), { xmin: 0, xmax: T, series: t1.curves.map((c) => ({ xs: c.xs, ys: c.A, color: c.col, width: 1.3 })), title: "acceleration (°/s²): only the piecewise cubic jumps", cursor: t1.play, xlabel: "time (s)" });
  const [h, n, c] = t1.curves;
  panel.querySelector("#n1").innerHTML = `The clamped spline starts and ends at rest like 7.1's cubic, with ${num(100 * (1 - c.E / h.E), 0)} % less acceleration energy and no jumps. The natural spline has the least energy of all, but it starts at ${num(n.V[0], 0)} °/s and ends at ${num(n.V[n.V.length - 1], 0)} °/s: not from rest.`;
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Splines through waypoints</h2>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="v1" style="height:105px"></canvas>
    <canvas class="chart" id="a1" style="height:120px"></canvas>
    <p class="note" id="n1"></p>`;
  const upd = () => { build1(); refresh1(); };
  const b1 = panel.querySelector("#b1");
  button(b1, "Reset points", () => { t1.qs = Q0.slice(); t1.ts = [0, 1, 2, 3, 4, 5, 6, 7]; t1.fit = true; upd(); }, { primary: true });
  button(b1, "Fewer points", () => { if (t1.qs.length > 3) { t1.qs.pop(); t1.ts.pop(); t1.fit = true; upd(); } });
  button(b1, "More points", () => { if (t1.qs.length < 10) { t1.qs.push(t1.qs[t1.qs.length - 1] + 20); t1.ts.push(t1.ts[t1.ts.length - 1] + 1); t1.fit = true; upd(); } });
  stage.handles = [];
  for (let i = 0; i < 10; i++) {
    stage.addHandle({
      get: () => (i < t1.qs.length ? [t1.ts[i], t1.qs[i] / 60] : [-99, -99]),
      set: (p) => {
        if (i >= t1.qs.length) return;
        t1.qs[i] = clamp(Math.round(p[1] * 60), -60, 240);
        if (i > 0 && i < t1.qs.length - 1) t1.ts[i] = clamp(Math.round(p[0] * 20) / 20, t1.ts[i - 1] + 0.2, t1.ts[i + 1] - 0.2);
        upd();
      },
      color: INK2, radius: 9,
    });
  }
  caption.innerHTML = `<b>Waypoints</b>: drag the points (up and down; interior ones sideways too). <span style="color:${ORANGE}">7.1's piecewise cubic</span>, <span style="color:${BLUE}">natural spline</span>, <span style="color:${PURPLE}">clamped spline</span>.`;
  hint.textContent = "Drag the waypoints";
  upd();
  let fr = 0;
  startLoop((dt) => { t1.play = (t1.play + dt) % t1.ts[t1.ts.length - 1]; if (fr++ % 3 === 0) refresh1(); stage.draw(); });
}
function draw1(s) {
  const T = t1.ts[t1.ts.length - 1];
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -0.5, T + 0.4, -1.4, 4.8); }
  s.grid({ minor: 0.5, major: 1 });
  for (let d = -60; d <= 240; d += 60) s.text([-0.35, d / 60], `${d}°`, { color: GREY, font: "10px system-ui", align: "right", baseline: "middle" });
  s.line([0, 0], [T, 0], { color: GREY, width: 1 });
  for (const c of t1.curves) s.poly(c.xs.map((x, i) => [x, c.P[i] / 60]), { stroke: c.col, width: c.col === PURPLE ? 2.4 : 1.6, closed: false });
  t1.qs.forEach((q, i) => s.dot([t1.ts[i], q / 60], { r: 6, color: "#fff", stroke: "#1b1f24" }));
  const k = Math.round((t1.play / T) * 700);
  t1.curves.forEach((c) => s.dot([c.xs[k], c.P[k] / 60], { r: 4, color: c.col }));
  s.text([T / 2, -1.25], "time (s) →", { color: GREY, font: "11px system-ui", align: "center" });
}

// ==========================================================================
// Tab 2: global vs local (world: metres)

const W2 = [[-1.2, -0.3], [-0.8, 0.4], [-0.3, -0.2], [0.1, 0.5], [0.5, -0.1], [0.9, 0.45], [1.3, 0.0]];
const t2 = { W: W2.map((p) => p.slice()), ref: null, last: -1, fit: true, cur: null };
function curves2(W) {
  const n = W.length - 1, ts = W.map((_, i) => i), N = 60 * n;
  const sp = spline2(W, ts, N).map((r) => r.p);
  const C = [W[0], W[0], ...W, W[n], W[n]]; // end points repeated so the curve starts and ends on them
  const nb = C.length - 3, bs = [];
  for (let k = 0; k <= 60 * nb; k++) bs.push(bspline2(C, k / 60));
  return { sp, bs, nb, n };
}
function build2() { t2.cur = curves2(t2.W); if (!t2.ref) t2.ref = t2.cur; }
function refresh2() {
  const { sp, bs, nb, n } = t2.cur, R = t2.ref;
  const dS = sp.map((p, i) => 1000 * Math.hypot(p[0] - R.sp[i][0], p[1] - R.sp[i][1]));
  const dB = bs.map((p, i) => 1000 * Math.hypot(p[0] - R.bs[i][0], p[1] - R.bs[i][1]));
  const segs = (d, m) => Array.from({ length: m }, (_, k) => Math.max(...d.slice(60 * k, 60 * k + 61)));
  const sS = segs(dS, n), sB = segs(dB, nb);
  let miss = 0;
  t2.W.slice(1, -1).forEach((w, i) => { miss = Math.max(miss, polyDist(w, bs) * 1000); });
  panel.querySelector("#st2").innerHTML = statRows([
    ["", `<span style="color:${BLUE}">interpolating spline</span>`, `<span style="color:${PINK}">B-spline</span>`],
    ["segments changed (> 1 mm)", `${sS.filter((x) => x > 1).length} of ${n}`, `${sB.filter((x) => x > 1).length} of ${nb}`],
    ["largest change", `${num(Math.max(...dS), 0)} mm`, `${num(Math.max(...dB), 0)} mm`],
    ["passes through the points?", "<span class=\"ok\">yes</span>", `<span class="bad">misses by up to ${num(miss, 0)} mm</span>`],
  ]);
  chart(panel.querySelector("#c2"), { xmin: 0, xmax: 1, series: [{ xs: dS.map((_, i) => i / (dS.length - 1)), ys: dS, color: BLUE }, { xs: dB.map((_, i) => i / (dB.length - 1)), ys: dB, color: PINK }], title: "change since the reference (mm), along each curve", sym: false, xlabel: "fraction of the curve" });
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Global or local</h2>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="c2" style="height:120px"></canvas>
    <p class="note">The faint curves are the reference: the shape before you started dragging the current point. Moving a point changes the interpolating spline everywhere, shrinking by about 0.27 per knot; the B-spline changes only the four segments that use that point, but it only passes near the points.</p>`;
  const upd = () => { build2(); refresh2(); };
  const b2 = panel.querySelector("#b2");
  button(b2, "Reset path", () => { t2.W = W2.map((p) => p.slice()); t2.ref = null; t2.last = -1; upd(); }, { primary: true });
  button(b2, "Set reference", () => { t2.ref = t2.cur; t2.last = -1; refresh2(); });
  stage.handles = [];
  t2.W.forEach((_, i) => stage.addHandle({
    get: () => t2.W[i],
    set: (p) => {
      if (t2.last !== i) { t2.ref = t2.cur; t2.last = i; }
      t2.W[i] = [clamp(p[0], -1.6, 1.6), clamp(p[1], -0.9, 0.9)];
      upd();
    },
    color: INK2, radius: 9,
  }));
  caption.innerHTML = `<b>Local</b>: drag a point. <span style="color:${BLUE}">Interpolating spline</span> through the points; <span style="color:${PINK}">B-spline</span> with the points as control points. Faint: before the drag.`;
  hint.textContent = "Drag a point";
  t2.ref = null;
  upd();
  startLoop(() => stage.draw());
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -1.7, 1.7, -1.0, 1.25); }
  s.grid({ minor: 0.1, major: 0.5 });
  const { sp, bs } = t2.cur, R = t2.ref;
  if (R && R !== t2.cur) { s.poly(R.sp, { stroke: BLUE, width: 1.2, closed: false, alpha: 0.25 }); s.poly(R.bs, { stroke: PINK, width: 1.2, closed: false, alpha: 0.25 }); }
  s.poly(t2.W, { stroke: GREY, width: 1, closed: false, dash: [4, 4] });
  s.poly(sp, { stroke: BLUE, width: 2, closed: false });
  s.poly(bs, { stroke: PINK, width: 2, closed: false });
  t2.W.forEach((w) => s.dot(w, { r: 5, color: "#fff", stroke: "#1b1f24" }));
}

// ==========================================================================
// Tab 3: knot times (world: metres)

const W3 = [[0, 0], [1.0, 0], [1.1, 0.15], [2.2, 1.2], [2.0, 2.5], [0.4, 2.4]];
const KINDS = [{ name: "uniform", alpha: 0, col: ORANGE }, { name: "centripetal", alpha: 0.5, col: GREEN }, { name: "chord length", alpha: 1, col: BLUE }];
const VMAX = 0.5, AMAX = 1.0;
const t3 = { W: W3.map((p) => p.slice()), fit: true, res: null, play: 0 };
function build3() {
  t3.res = KINDS.map((K) => {
    const ts = knotTimes(t3.W, K.alpha), S = spline2(t3.W, ts, 1500);
    let L = 0, dev = 0, curv = 0, pv = 0, pa = 0;
    S.forEach((r, i) => {
      if (i) L += Math.hypot(r.p[0] - S[i - 1].p[0], r.p[1] - S[i - 1].p[1]);
      dev = Math.max(dev, polyDist(r.p, t3.W));
      const sp = Math.hypot(...r.v);
      curv = Math.max(curv, Math.abs(r.v[0] * r.a[1] - r.v[1] * r.a[0]) / Math.max(sp, 1e-9) ** 3);
      pv = Math.max(pv, sp); pa = Math.max(pa, Math.hypot(...r.a));
    });
    const k = Math.max(pv / VMAX, Math.sqrt(pa / AMAX)); // time stretch to respect the limits
    return { ...K, S, L, dev, curv, cross: crossings(S.filter((_, i) => i % 3 === 0).map((r) => r.p)), T: k };
  });
}
function refresh3() {
  const rows = [["", "length · off the polyline", "loops · peak curvature · time"]];
  for (const r of t3.res) rows.push([`<span style="color:${r.col}">${r.name}</span>`, `${num(r.L, 2)} m · ${num(1000 * r.dev, 0)} mm`,
    `<span class="${r.cross ? "bad" : "ok"}">${r.cross}</span> · ${r.curv > 1000 ? `<span class="bad">${num(r.curv, 0)}</span>` : num(r.curv, 1)} 1/m · ${num(r.T, 1)} s`]);
  panel.querySelector("#st3").innerHTML = statRows(rows);
  const n = panel.querySelector("#n3"), u = t3.res[0];
  n.className = u.cross ? "note warn" : "note";
  n.innerHTML = (u.cross ? `Uniform knot times give every segment the same time, so the short segment is crossed slowly and the curve loops around it. ` : "")
    + `Each path is timed to ${VMAX} m/s and ${AMAX} m/s² (the time column); the dots move in real time ×2. Centripetal spacing is the safe default against loops and cusps; chord length is often the smoothest when the points are well spread. Try “Sharp turn”.`;
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Knot times</h2>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note" id="n3"></p>`;
  const upd = () => { build3(); refresh3(); t3.play = 0; };
  const b3 = panel.querySelector("#b3");
  button(b3, "Lesson's path", () => { t3.W = W3.map((p) => p.slice()); upd(); }, { primary: true });
  button(b3, "Even spacing", () => { t3.W = [[0, 0], [0.8, 0.3], [1.5, 0.9], [2.0, 1.7], [1.5, 2.4], [0.6, 2.5]]; upd(); });
  button(b3, "Sharp turn", () => { t3.W = [[0, 0], [2.0, 0], [2.1, 0.1], [2.2, 0], [2.4, 1.5], [2.4, 2.5]]; upd(); });
  stage.handles = [];
  t3.W.forEach((_, i) => stage.addHandle({ get: () => t3.W[i], set: (p) => { t3.W[i] = [clamp(p[0], -0.3, 2.8), clamp(p[1], -0.3, 2.8)]; upd(); }, color: INK2, radius: 9 }));
  caption.innerHTML = `<b>Knots</b>: the same waypoints with <span style="color:${ORANGE}">uniform</span>, <span style="color:${GREEN}">centripetal</span> and <span style="color:${BLUE}">chord-length</span> knot times. Drag the waypoints.`;
  hint.textContent = "Drag the waypoints";
  upd();
  let fr = 0;
  startLoop((dt) => { t3.play += dt * 2; if (t3.play > Math.max(...t3.res.map((r) => r.T)) + 1) t3.play = 0; if (fr++ % 10 === 0) refresh3(); stage.draw(); });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -0.5, 3.0, -0.5, 3.1); }
  s.grid({ minor: 0.1, major: 0.5 });
  s.poly(t3.W, { stroke: GREY, width: 1, closed: false, dash: [4, 4] });
  for (const r of t3.res) s.poly(r.S.map((x) => x.p), { stroke: r.col, width: 2, closed: false });
  for (const r of t3.res) {
    const f = clamp(t3.play / r.T, 0, 1), k = Math.round(f * (r.S.length - 1));
    s.dot(r.S[k].p, { r: 6, color: r.col, stroke: "#1b1f24" });
  }
  t3.W.forEach((w) => s.dot(w, { r: 5, color: "#fff", stroke: "#1b1f24" }));
  s.text([-0.45, 3.0], `t = ${num(t3.play, 1)} s`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Waypoints", "Local", "Knots"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#local": 1, "#knots": 2 }[location.hash] ?? 0);
reportHeight();
