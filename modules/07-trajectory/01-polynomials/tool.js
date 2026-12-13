// Trajectory Lab: Lesson 7.1
//   Tab 1  "Profiles"    a cubic or quintic between any boundary conditions, with q, q̇, q̈ and jerk, driving a link
//                        that carries a springy payload
//   Tab 2  "Via points"  drag knots on the timeline: piecewise cubics, stopping at every point, one big polynomial
//   Tab 3  "Space"       the two-link arm from A to B: a joint-space quintic against a straight line in task space

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 200, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2e9d4a", ORANGE = "#d9822b", PURPLE = "#8b3fd1";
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

// ------------------------------------------------------------------ polynomials
function cubic(q0, q1, v0, v1, T) {
  const d = q1 - q0;
  return [q0, v0, (3 * d - (2 * v0 + v1) * T) / T ** 2, (-2 * d + (v0 + v1) * T) / T ** 3];
}
function quintic(q0, q1, v0, v1, a0, a1, T) {
  const d = q1 - q0;
  return [q0, v0, a0 / 2, (20 * d - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T ** 2) / (2 * T ** 3),
    (-30 * d + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T ** 2) / (2 * T ** 4), (12 * d - 6 * (v1 + v0) * T + (a1 - a0) * T ** 2) / (2 * T ** 5)];
}
const dpoly = (c) => c.slice(1).map((v, i) => v * (i + 1));
const peval = (c, t) => { let r = 0; for (let i = c.length - 1; i >= 0; i--) r = r * t + c[i]; return r; };
function derivs(c) { const d1 = dpoly(c), d2 = dpoly(d1), d3 = dpoly(d2); return [c, d1, d2, d3]; }
/** Solve A x = b (small dense) with partial pivoting. */
function solve(A, b) {
  const n = b.length, a = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = a[r][c] / a[c][c]; for (let k = c; k <= n; k++) a[r][k] -= f * a[c][k]; }
  }
  return a.map((r, i) => r[n] / r[i]);
}
const fact = (n) => (n <= 1 ? 1 : n * fact(n - 1));
function polyThrough(conds) {
  const n = conds.length;
  const A = conds.map(([t, k]) => Array.from({ length: n }, (_, j) => (j < k ? 0 : (fact(j) / fact(j - k)) * t ** (j - k))));
  return solve(A, conds.map((c) => c[2]));
}
function viaVel(qs, ts) {
  const v = qs.map(() => 0);
  for (let i = 1; i < qs.length - 1; i++) {
    const a = (qs[i] - qs[i - 1]) / (ts[i] - ts[i - 1]), b = (qs[i + 1] - qs[i]) / (ts[i + 1] - ts[i]);
    v[i] = a * b > 0 ? (a + b) / 2 : 0;
  }
  return v;
}

// ==========================================================================
// Tab 1: profiles

const LINK = 0.5; // m, the link carrying the payload
const t1 = { kind: 1, D: 90, T: 1, v0: 0, v1: 0, a0: 0, a1: 0, fn: 5, fit: true, play: 0, sim: null };
function build1() {
  const D = t1.D * D2R, T = t1.T;
  const c = t1.kind === 0 ? cubic(0, D, t1.v0 * D2R, t1.v1 * D2R, T) : quintic(0, D, t1.v0 * D2R, t1.v1 * D2R, t1.a0 * D2R, t1.a1 * D2R, T);
  const [p, v, a, j] = derivs(c);
  const N = 400, ts = [], Q = [], V = [], A = [], J = [];
  for (let i = 0; i <= N; i++) { const t = (T * i) / N; ts.push(t); Q.push(peval(p, t) * R2D); V.push(peval(v, t) * R2D); A.push(peval(a, t) * R2D); J.push(peval(j, t) * R2D); }
  // the springy payload: tangential deflection y, driven by the tip's tangential acceleration L·q̈
  const wn = 2 * Math.PI * t1.fn, z = 0.02, h = 0.0005, tend = T + 1.5;
  let s = [0, 0], resid = 0;
  const ys = [], yt = [];
  const acc = (t) => (t < T ? LINK * peval(a, t) : 0);
  const f = (t, s_) => [s_[1], -acc(t) - 2 * z * wn * s_[1] - wn * wn * s_[0]];
  for (let k = 0; k * h <= tend; k++) {
    const t = k * h;
    if (k % 4 === 0) { ys.push(s[0]); yt.push(t); }
    if (t >= T) resid = Math.max(resid, Math.abs(s[0]));
    const k1 = f(t, s), k2 = f(t + h / 2, [s[0] + (h / 2) * k1[0], s[1] + (h / 2) * k1[1]]), k3 = f(t + h / 2, [s[0] + (h / 2) * k2[0], s[1] + (h / 2) * k2[1]]), k4 = f(t + h, [s[0] + h * k3[0], s[1] + h * k3[1]]);
    s = [s[0] + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), s[1] + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])];
  }
  t1.sim = { c, p, v, a, ts, Q, V, A, J, ys, yt, resid, tend };
}
function refresh1() {
  const S = t1.sim, T = t1.T, D = Math.abs(t1.D);
  const peak = (arr) => Math.max(...arr.map(Math.abs));
  const rest = t1.v0 === 0 && t1.v1 === 0 && (t1.kind === 0 || (t1.a0 === 0 && t1.a1 === 0));
  const k = t1.kind === 0 ? [1.5, 6, 12] : [1.875, 10 / Math.sqrt(3), 60];
  const fm = (i, n) => (rest ? `formula ${num((k[i] * D) / T ** n, 1)}` : "not rest to rest");
  panel.querySelector("#st1").innerHTML = statRows([
    ["peak velocity", `${num(peak(S.V), 1)} °/s`, fm(0, 1)],
    ["peak acceleration", `${num(peak(S.A), 1)} °/s²`, fm(1, 2)],
    ["peak jerk", `${num(peak(S.J), 0)} °/s³`, rest ? `formula ${num((k[2] * D) / T ** 3, 0)}` : ""],
    ["acceleration at the ends", `${num(S.A[0], 0)} → ${num(S.A[S.A.length - 1], 0)} °/s²`, Math.abs(S.A[0]) > 1e-6 || Math.abs(S.A[S.A.length - 1]) > 1e-6 ? "<span class=\"bad\">jumps from/to 0</span>" : "<span class=\"ok\">smooth</span>"],
    ["payload ringing after", `${num(1000 * S.resid, 2)} mm`, `${num(t1.fn, 1)} Hz, ${num(T * t1.fn, 1)} periods`],
  ]);
  const cur = t1.play <= T ? t1.play : null;
  const C = t1.kind === 0 ? ORANGE : BLUE;
  chart(panel.querySelector("#c1"), { xmin: 0, xmax: T, series: [{ xs: S.ts, ys: S.Q, color: C }], title: "position (°)", cursor: cur });
  chart(panel.querySelector("#c2"), { xmin: 0, xmax: T, series: [{ xs: S.ts, ys: S.V, color: C }], title: "velocity (°/s)", cursor: cur });
  chart(panel.querySelector("#c3"), { xmin: 0, xmax: T, series: [{ xs: S.ts, ys: S.A, color: C }], title: "acceleration (°/s²)", cursor: cur });
  chart(panel.querySelector("#c4"), { xmin: 0, xmax: T, series: [{ xs: S.ts, ys: S.J, color: C }], title: "jerk (°/s³)", cursor: cur, xlabel: "time (s)" });
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Polynomial profiles</h2>
    <div class="btn-row" id="seg1"></div>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Δ: move · T: duration · v, a: velocity and acceleration at the start (₀) and end (₁) · f<sub>n</sub>: the payload's natural frequency</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="c1" style="height:62px"></canvas>
    <canvas class="chart" id="c2" style="height:62px"></canvas>
    <canvas class="chart" id="c3" style="height:62px"></canvas>
    <canvas class="chart" id="c4" style="height:74px"></canvas>`;
  const upd = () => { build1(); refresh1(); t1.play = 0; };
  segmented(panel.querySelector("#seg1"), ["Cubic", "Quintic"], t1.kind, (i) => { t1.kind = i; buildTab1(); });
  const sl = panel.querySelector("#sl1");
  const mk = (label, key, min, max, step, unit, dec = 0) => slider(sl, { label, min, max, step, value: t1[key], unit, decimals: dec, onInput: (v) => { t1[key] = v; upd(); } });
  mk("Δ", "D", -180, 180, 5, "°");
  mk("T", "T", 0.2, 3, 0.05, " s", 2);
  mk("v<sub>0</sub>", "v0", -200, 200, 5, "°/s");
  mk("v<sub>1</sub>", "v1", -200, 200, 5, "°/s");
  if (t1.kind === 1) { mk("a<sub>0</sub>", "a0", -1000, 1000, 25, "°/s²"); mk("a<sub>1</sub>", "a1", -1000, 1000, 25, "°/s²"); }
  mk("f<sub>n</sub>", "fn", 1, 10, 0.5, " Hz", 1);
  button(panel.querySelector("#b1"), "Rest to rest", () => { t1.v0 = t1.v1 = t1.a0 = t1.a1 = 0; buildTab1(); }, { primary: true });
  stage.handles = [];
  caption.innerHTML = "<b>Profiles</b>: a 0.5 m link follows the trajectory, carrying a payload on a spring (deflection drawn ×10). Watch it ring after the stop.";
  hint.textContent = "Change the boundary conditions";
  upd();
  let fr = 0;
  startLoop((dt) => {
    t1.play += dt * 0.5;
    if (t1.play > t1.sim.tend + 0.3) t1.play = 0;
    if (fr++ % 3 === 0) refresh1();
    stage.draw();
  });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -0.75, 0.75, -0.75, 0.75); }
  s.grid({ minor: 0.1, major: 0.5 });
  const S = t1.sim, T = t1.T;
  const tp = clamp(t1.play, 0, S.tend);
  const q = peval(S.p, Math.min(tp, T));
  const ang = (deg) => [LINK * Math.cos(deg), LINK * Math.sin(deg)];
  s.line([0, 0], ang(0), { color: GREY, width: 1.5, dash: [4, 4] });
  s.line([0, 0], ang(t1.D * D2R), { color: GREEN, width: 1.5, dash: [4, 4] });
  s.text(ang(t1.D * D2R), "goal", { color: GREEN, font: "11px system-ui", offset: [6, -6] });
  const tip = ang(q);
  s.line([0, 0], tip, { color: "#1b1f24", width: 8 });
  s.dot([0, 0], { r: 7, color: "#fff", stroke: INK2 });
  const y = S.ys[Math.min(S.ys.length - 1, Math.round(tp / 0.002))] || 0;
  const tan = [-Math.sin(q), Math.cos(q)], out = [Math.cos(q), Math.sin(q)];
  const pm = [tip[0] + 0.12 * out[0] + 10 * y * tan[0], tip[1] + 0.12 * out[1] + 10 * y * tan[1]];
  s.line(tip, pm, { color: INK2, width: 2 });
  s.dot(pm, { r: 10, color: t1.kind === 0 ? ORANGE : BLUE, stroke: "#1b1f24" });
  s.text([-0.7, 0.68], `t = ${num(tp, 2)} s${tp > T ? "  (stopped)" : ""}`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================
// Tab 2: via points (world: x = time in s, y = angle / 60°)

const t2 = { qs: [0, 40, 100, 70, 120, 110, 60, 90], ts: [0, 1, 2, 3, 4, 5, 6, 7], fit: true, curves: null, play: 0 };
function build2() {
  const qs = t2.qs.map((q) => q * D2R), ts = t2.ts, n = qs.length - 1;
  const vs = viaVel(qs, ts);
  const segC = [], segS = [];
  for (let i = 0; i < n; i++) { const h = ts[i + 1] - ts[i]; segC.push(cubic(qs[i], qs[i + 1], vs[i], vs[i + 1], h)); segS.push(quintic(qs[i], qs[i + 1], 0, 0, 0, 0, h)); }
  const big = polyThrough([...ts.map((t, i) => [t, 0, qs[i]]), [ts[0], 1, 0], [ts[n], 1, 0]]);
  const samp = (fn) => { const xs = [], P = [], V = [], A = []; for (let k = 0; k <= 700; k++) { const t = (ts[n] * k) / 700; xs.push(t); const r = fn(t); P.push(r[0] * R2D); V.push(r[1] * R2D); A.push(r[2] * R2D); } return { xs, P, V, A }; };
  const piece = (segs) => (t) => { let j = 0; while (j < n - 1 && t >= ts[j + 1]) j++; const d = derivs(segs[j]), u = t - ts[j]; return [peval(d[0], u), peval(d[1], u), peval(d[2], u)]; };
  const bd = derivs(big);
  t2.curves = [
    { name: "piecewise cubic", col: BLUE, ...samp(piece(segC)) },
    { name: "stop at every point", col: GREEN, ...samp(piece(segS)) },
    { name: `one degree-${n + 2} polynomial`, col: RED, ...samp((t) => [peval(bd[0], t), peval(bd[1], t), peval(bd[2], t)]) },
  ];
  t2.vs = vs;
}
function refresh2() {
  const rows = [["", "peak speed · accel", "range of q"]];
  for (const c of t2.curves) rows.push([`<span style="color:${c.col}">${c.name}</span>`, `${num(Math.max(...c.V.map(Math.abs)), 0)} °/s · ${num(Math.max(...c.A.map(Math.abs)), 0)} °/s²`, `${num(Math.min(...c.P), 1)}° to ${num(Math.max(...c.P), 1)}°`]);
  panel.querySelector("#st2").innerHTML = statRows(rows);
  const xmax = t2.ts[t2.ts.length - 1];
  chart(panel.querySelector("#v2"), { xmin: 0, xmax, series: t2.curves.map((c) => ({ xs: c.xs, ys: c.V, color: c.col, width: 1.3 })), title: "velocity (°/s)", cursor: t2.play });
  chart(panel.querySelector("#a2"), { xmin: 0, xmax, series: t2.curves.map((c) => ({ xs: c.xs, ys: c.A, color: c.col, width: 1.3 })), title: "acceleration (°/s²): the cubic's jumps at the knots", cursor: t2.play, xlabel: "time (s)" });
  panel.querySelector("#n2").innerHTML = `Knot velocities from the heuristic: ${t2.vs.map((v) => num(v * R2D, 0)).join(", ")} °/s (zero where the path turns back). One polynomial through every knot wiggles between them; piecewise cubics stay local.`;
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Through via points</h2>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="v2" style="height:110px"></canvas>
    <canvas class="chart" id="a2" style="height:120px"></canvas>
    <p class="note" id="n2"></p>`;
  const b2 = panel.querySelector("#b2");
  button(b2, "Reset points", () => { t2.qs = [0, 40, 100, 70, 120, 110, 60, 90]; t2.ts = [0, 1, 2, 3, 4, 5, 6, 7]; build2(); refresh2(); }, { primary: true });
  button(b2, "Fewer points", () => { if (t2.qs.length > 3) { t2.qs.pop(); t2.ts.pop(); build2(); refresh2(); t2.fit = true; } });
  button(b2, "More points", () => { if (t2.qs.length < 10) { t2.qs.push(t2.qs[t2.qs.length - 1] + 20); t2.ts.push(t2.ts[t2.ts.length - 1] + 1); build2(); refresh2(); t2.fit = true; } });
  stage.handles = [];
  for (let i = 0; i < 10; i++) {
    stage.addHandle({
      get: () => (i < t2.qs.length ? [t2.ts[i], t2.qs[i] / 60] : [-99, -99]),
      set: (p) => {
        if (i >= t2.qs.length) return;
        t2.qs[i] = clamp(Math.round(p[1] * 60), -60, 240);
        if (i > 0 && i < t2.qs.length - 1) t2.ts[i] = clamp(Math.round(p[0] * 20) / 20, t2.ts[i - 1] + 0.2, t2.ts[i + 1] - 0.2);
        build2(); refresh2();
      },
      color: INK2, radius: 9,
    });
  }
  caption.innerHTML = `Via points: drag the knots (up and down, and sideways for interior ones). <span style="color:${BLUE}">Piecewise cubic</span>, <span style="color:${GREEN}">stop at every point</span>, <span style="color:${RED}">one polynomial through all</span>.`;
  hint.textContent = "Drag the knots";
  build2();
  refresh2();
  let fr = 0;
  startLoop((dt) => { t2.play = (t2.play + dt) % t2.ts[t2.ts.length - 1]; if (fr++ % 3 === 0) refresh2(); stage.draw(); });
}
function draw2(s) {
  const xmax = t2.ts[t2.ts.length - 1];
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -0.4, xmax + 0.4, -1.4, 4.4); }
  s.grid({ minor: 0.5, major: 1 });
  for (let d = -60; d <= 240; d += 60) s.text([-0.35, d / 60], `${d}°`, { color: GREY, font: "10px system-ui", align: "right", baseline: "middle" });
  s.line([0, 0], [xmax, 0], { color: GREY, width: 1 });
  for (const c of t2.curves) s.poly(c.xs.map((x, i) => [x, c.P[i] / 60]), { stroke: c.col, width: c.col === BLUE ? 2.5 : 1.6, closed: false, alpha: c.col === BLUE ? 1 : 0.8 });
  t2.qs.forEach((q, i) => s.dot([t2.ts[i], q / 60], { r: 6, color: "#fff", stroke: "#1b1f24" }));
  const k = Math.round((t2.play / xmax) * 700);
  t2.curves.forEach((c) => s.dot([c.xs[k], c.P[k] / 60], { r: 4, color: c.col }));
  s.text([xmax / 2, -1.25], "time (s) →", { color: GREY, font: "11px system-ui", align: "center" });
}

// ==========================================================================
// Tab 3: joint space vs task space

const L1 = 0.4, L2 = 0.3, TM = 1.5;
const t3 = { A: [0.2, 0.3], B: [0.55, -0.1], fit: true, res: null, play: 0 };
const fk = (q) => [L1 * Math.cos(q[0]) + L2 * Math.cos(q[0] + q[1]), L1 * Math.sin(q[0]) + L2 * Math.sin(q[0] + q[1])];
const elbow = (q) => [L1 * Math.cos(q[0]), L1 * Math.sin(q[0])];
function ik(p) {
  const c2 = clamp((p[0] ** 2 + p[1] ** 2 - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1), q2 = Math.acos(c2);
  return [Math.atan2(p[1], p[0]) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2)), q2];
}
const clampReach = (p) => { const r = Math.hypot(p[0], p[1]), k = clamp(r, 0.105, 0.695) / (r || 1); return [p[0] * k, p[1] * k]; };
function unwrap(Q) { for (let i = 1; i < Q.length; i++) for (let j = 0; j < 2; j++) { while (Q[i][j] - Q[i - 1][j] > Math.PI) Q[i][j] -= 2 * Math.PI; while (Q[i][j] - Q[i - 1][j] < -Math.PI) Q[i][j] += 2 * Math.PI; } return Q; }
function build3() {
  const qa = ik(t3.A), qb = ik(t3.B), sc = derivs(quintic(0, 1, 0, 0, 0, 0, TM))[0];
  const N = 600, ts = [], Qj = [], Qc = [], Pj = [], Pc = [];
  for (let i = 0; i <= N; i++) {
    const t = (TM * i) / N, s_ = peval(sc, t);
    ts.push(t);
    const qj = [qa[0] + s_ * (qb[0] - qa[0]), qa[1] + s_ * (qb[1] - qa[1])];
    Qj.push(qj); Pj.push(fk(qj));
    const x = [t3.A[0] + s_ * (t3.B[0] - t3.A[0]), t3.A[1] + s_ * (t3.B[1] - t3.A[1])];
    Qc.push(ik(x)); Pc.push(x);
  }
  unwrap(Qc);
  const speed = (Q) => Q.map((q, i) => { const a = Q[Math.max(0, i - 1)], b = Q[Math.min(N, i + 1)], dt = ts[Math.min(N, i + 1)] - ts[Math.max(0, i - 1)]; return [((b[0] - a[0]) / dt) * R2D, ((b[1] - a[1]) / dt) * R2D]; });
  const d = [t3.B[0] - t3.A[0], t3.B[1] - t3.A[1]], L = Math.hypot(d[0], d[1]) || 1, nrm = [-d[1] / L, d[0] / L];
  const dev = Math.max(...Pj.map((p) => Math.abs((p[0] - t3.A[0]) * nrm[0] + (p[1] - t3.A[1]) * nrm[1])));
  t3.res = { ts, Qj, Qc, Pj, Pc, Vj: speed(Qj), Vc: speed(Qc), dev };
}
function refresh3() {
  const R = t3.res, pk = (V, j) => Math.max(...V.map((v) => Math.abs(v[j])));
  panel.querySelector("#st3").innerHTML = statRows([
    ["", `<span style="color:${ORANGE}">joint-space quintic</span>`, `<span style="color:${BLUE}">straight line</span>`],
    ["hand off the line", `${num(1000 * R.dev, 1)} mm`, "0 mm"],
    ["peak shoulder speed", `${num(pk(R.Vj, 0), 0)} °/s`, `${num(pk(R.Vc, 0), 0)} °/s`],
    ["peak elbow speed", `${num(pk(R.Vj, 1), 0)} °/s`, `${num(pk(R.Vc, 1), 0)} °/s`],
  ]);
  const cur = Math.min(t3.play, TM);
  chart(panel.querySelector("#j3"), { xmin: 0, xmax: TM, series: [{ xs: R.ts, ys: R.Vj.map((v) => v[0]), color: ORANGE }, { xs: R.ts, ys: R.Vc.map((v) => v[0]), color: BLUE }], title: "shoulder speed (°/s)", cursor: cur });
  chart(panel.querySelector("#k3"), { xmin: 0, xmax: TM, series: [{ xs: R.ts, ys: R.Vj.map((v) => v[1]), color: ORANGE }, { xs: R.ts, ys: R.Vc.map((v) => v[1]), color: BLUE }], title: "elbow speed (°/s)", cursor: cur, xlabel: "time (s)" });
  const n = panel.querySelector("#n3");
  const ratio = pk(R.Vc, 0) / Math.max(1, pk(R.Vj, 0));
  n.className = ratio > 2 ? "note warn" : "note";
  n.innerHTML = ratio > 2
    ? "The straight line passes close to the edge of the workspace, where the joints must turn fast to keep the hand on the line: the line needs far higher joint speeds than the joint-space move."
    : "The joint-space quintic moves each joint smoothly, but the hand's path curves. The straight line keeps the hand on the line, at the cost of less even joint motion. Try “Skim the base”.";
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Joint space or task space</h2>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="j3" style="height:100px"></canvas>
    <canvas class="chart" id="k3" style="height:110px"></canvas>
    <p class="note" id="n3"></p>`;
  const upd = () => { build3(); refresh3(); };
  const b3 = panel.querySelector("#b3");
  button(b3, "Ordinary move", () => { t3.A = [0.2, 0.3]; t3.B = [0.55, -0.1]; upd(); }, { primary: true });
  button(b3, "Skim the base", () => { t3.A = [-0.3, 0.12]; t3.B = [0.3, 0.12]; upd(); });
  button(b3, "Along the edge", () => { t3.A = [0.62, 0.3]; t3.B = [0.62, -0.3]; upd(); });
  stage.handles = [];
  stage.addHandle({ get: () => t3.A, set: (p) => { t3.A = clampReach(p); upd(); }, color: INK2, radius: 10 });
  stage.addHandle({ get: () => t3.B, set: (p) => { t3.B = clampReach(p); upd(); }, color: INK2, radius: 10 });
  caption.innerHTML = `<b>Space</b>: the hand from A to B in ${TM} s, as a <span style="color:${ORANGE}">joint-space quintic</span> and as a <span style="color:${BLUE}">straight line with quintic timing</span>. Drag A and B; the grey rings bound the workspace.`;
  hint.textContent = "Drag A and B";
  upd();
  let fr = 0;
  startLoop((dt) => { t3.play = (t3.play + dt * 0.6) % (TM + 0.6); if (fr++ % 3 === 0) refresh3(); stage.draw(); });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -0.75, 0.75, -0.75, 0.75); }
  s.grid({ minor: 0.05, major: 0.25 });
  for (const r of [0.7, 0.1]) s.poly(Array.from({ length: 73 }, (_, i) => [r * Math.cos((i * Math.PI) / 36), r * Math.sin((i * Math.PI) / 36)]), { stroke: GREY, width: 1, dash: [4, 4] });
  const R = t3.res;
  s.poly(R.Pj, { stroke: ORANGE, width: 1.5, closed: false });
  s.line(t3.A, t3.B, { color: BLUE, width: 1.5 });
  const k = Math.min(R.ts.length - 1, Math.round((Math.min(t3.play, TM) / TM) * (R.ts.length - 1)));
  for (const [Q, col] of [[R.Qj, ORANGE], [R.Qc, BLUE]]) {
    const q = Q[k], e = elbow(q), h = fk(q);
    s.line([0, 0], e, { color: col, width: 6, alpha: 0.8 });
    s.line(e, h, { color: col, width: 5, alpha: 0.8 });
    s.dot(e, { r: 4, color: "#fff", stroke: col });
  }
  s.dot([0, 0], { r: 7, color: "#fff", stroke: INK2 });
  s.text(t3.A, "A", { color: INK2, font: "600 13px system-ui", offset: [10, 10] });
  s.text(t3.B, "B", { color: INK2, font: "600 13px system-ui", offset: [10, -10] });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Profiles", "Via points", "Space"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#via": 1, "#space": 2 }[location.hash] ?? 0);
reportHeight();
