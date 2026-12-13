// Lagrange Lab: Lesson 5.2
//   Tab 1  "Pendulum"         drag the bob, release: kinetic and potential energy trade places, the phase portrait,
//                              and the period growing with amplitude
//   Tab 2  "Double pendulum"  two releases a tiny angle apart: energy sloshing between the rods, total flat,
//                              and the separation growing exponentially until they part company
//   Tab 3  "Arm"              a two-link arm's M(q), C q̇ and g(q); motors off and it falls as a double pendulum

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { num, slider, tabs, button, segmented, reportHeight, matrix } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 200, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const G = 9.81;
let tab = 0;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const dir = (t) => [Math.cos(t), Math.sin(t)];
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// ------------------------------------------------------------------ animation loop
let loopId = null;
function startLoop(fn) {
  stopLoop();
  let last = performance.now();
  const tick = (now) => { const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now; fn(dt); loopId = requestAnimationFrame(tick); };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
  if (loopId !== null) cancelAnimationFrame(loopId);
  loopId = null;
}

// ------------------------------------------------------------------ drawing helpers
function fitView(s, x0, x1, y0, y1, frac = 0.88) {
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

/** A small line chart. series: [{xs, ys, color, width, dash, breakJumps}]. With log: true, y values are plotted as log10. */
function chart(cv, { xmin, xmax, ymin, ymax, series, marker = null, title = "", yticks = [], xticks = null, xlabel = "", dots = [], log = false }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 38, B = xlabel || xticks ? 16 : 8, T = 16;
  const tr = (y) => (log ? Math.log10(Math.max(y, 1e-30)) : y);
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(tr(y), ymin, ymax) - ymin) / (ymax - ymin)) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  for (const [v, lab] of yticks) {
    ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(lab, Lm - 3, Y(v) + 3);
  }
  if (xticks) {
    ctx.textAlign = "center";
    for (const [v, lab] of xticks) { ctx.fillStyle = "#6e7781"; ctx.fillText(lab, X(v), h - B + 11); }
  }
  for (const { xs, ys, color, width = 1.6, dash = null, breakJumps = 0 } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
    xs.forEach((x, i) => {
      const jump = breakJumps && i && Math.abs(x - xs[i - 1]) > breakJumps;
      i && !jump ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const { x, y, color, label, r = 3.5 } of dots) {
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(X(x), Y(y), r, 0, 2 * Math.PI); ctx.fill();
    if (label) { ctx.textAlign = "left"; ctx.fillText(label, X(x) + 5, Y(y) - 5); }
  }
  if (marker !== null) {
    ctx.strokeStyle = INK2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(marker), T); ctx.lineTo(X(marker), h - B); ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel && !xticks) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

/** Horizontal energy bars. items: [{label, value, color}], scale: the value of a full bar. */
function bars(el, items, scale) {
  el.innerHTML = items.map(({ label, value, color }) => `
    <div style="display:grid;grid-template-columns:7.5rem 1fr 3.6rem;align-items:center;gap:.4rem;font-size:.8rem;margin:.15rem 0">
      <span>${label}</span>
      <span style="background:var(--paper-2);border-radius:4px;height:.7rem;overflow:hidden"><span style="display:block;height:100%;width:${clamp((100 * value) / scale, 0, 100)}%;background:${color}"></span></span>
      <span style="text-align:right;font-family:var(--mono, monospace)">${num(value, 2)} J</span>
    </div>`).join("");
}

function rod(s, a, b, color = INK2, width = 3) {
  s.line(a, b, { color, width });
}

function bob(s, p, r, color, alpha = 1) {
  const ctx = s.ctx, [x, y] = s.toScreen(p);
  ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.restore();
}

function pivot(s, p) {
  s.poly([add(p, [-0.09, 0.05]), add(p, [0.09, 0.05]), add(p, [0.09, 0.0]), add(p, [-0.09, 0.0])], { stroke: null, fill: "#c4c9d0" });
  s.dot(p, { r: 4, color: "white", stroke: INK2 });
}

function agm(a, b) {
  for (let i = 0; i < 30; i++) [a, b] = [(a + b) / 2, Math.sqrt(a * b)];
  return a;
}

// ==========================================================================
// Tab 1: the pendulum

const P1 = { ell: 1.0, m: 1.0 };
const t1 = { th: deg(60), thd: 0, b: 0, play: false, trail: [], amp: deg(60), fit: true };
const T0 = 2 * Math.PI * Math.sqrt(P1.ell / G);
const exactT = (a) => (a >= Math.PI - 1e-6 ? Infinity : T0 / agm(1, Math.cos(a / 2)));

function energy1(th = t1.th, thd = t1.thd) {
  const T = 0.5 * P1.m * P1.ell ** 2 * thd ** 2, V = P1.m * G * P1.ell * (1 - Math.cos(th));
  return { T, V, E: T + V };
}

function step1(h) {
  const f = (th, w) => [w, -(G / P1.ell) * Math.sin(th) - (t1.b * w) / (P1.m * P1.ell ** 2)];
  const { th, thd } = t1;
  const k1 = f(th, thd), k2 = f(th + (h / 2) * k1[0], thd + (h / 2) * k1[1]);
  const k3 = f(th + (h / 2) * k2[0], thd + (h / 2) * k2[1]), k4 = f(th + h * k3[0], thd + h * k3[1]);
  t1.th += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
  t1.thd += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
}

function phasePortrait(cv) {
  const xs = [], ys = [];
  const series = [];
  // energy contours: θ̇ = ±√(2g/ℓ (cos θ − cos θ0))
  for (const a of [30, 60, 90, 120, 150]) {
    const c0 = Math.cos(deg(a)), top = [], bot = [];
    for (let k = 0; k <= 120; k++) {
      const th = -deg(a) + (2 * deg(a) * k) / 120;
      const v = Math.sqrt(Math.max(0, (2 * G / P1.ell) * (Math.cos(th) - c0)));
      top.push([toDeg(th), v]); bot.push([toDeg(th), -v]);
    }
    const loop = [...top, ...bot.reverse()];
    series.push({ xs: loop.map((p) => p[0]), ys: loop.map((p) => p[1]), color: "#d5dae1", width: 1 });
  }
  // the separatrix: just enough energy to reach the top
  const sx = [], sy = [], sy2 = [];
  for (let k = 0; k <= 160; k++) { const th = -Math.PI + (2 * Math.PI * k) / 160; sx.push(toDeg(th)); sy.push(2 * Math.sqrt(G / P1.ell) * Math.cos(th / 2)); sy2.push(-2 * Math.sqrt(G / P1.ell) * Math.cos(th / 2)); }
  series.push({ xs: sx, ys: sy, color: PURPLE, width: 1, dash: [4, 3] }, { xs: sx, ys: sy2, color: PURPLE, width: 1, dash: [4, 3] });
  series.push({ xs: t1.trail.map((p) => p[0]), ys: t1.trail.map((p) => p[1]), color: BLUE, width: 1.8, breakJumps: 180 });
  chart(cv, {
    xmin: -180, xmax: 180, ymin: -8, ymax: 8, series,
    dots: [{ x: toDeg(wrap(t1.th)), y: t1.thd, color: BLUE, r: 4 }],
    yticks: [[-6, "−6"], [0, "0"], [6, "6"]], xticks: [[-180, "−180°"], [-90, "−90°"], [0, "θ = 0"], [90, "90°"], [180, "180°"]],
    title: "phase portrait: θ̇ (rad/s) against θ",
  });
}

function refresh1() {
  const e = energy1();
  const Emax = P1.m * G * P1.ell * 2;
  bars(panel.querySelector("#bar1"), [
    { label: "kinetic T", value: e.T, color: RED },
    { label: "potential V", value: e.V, color: BLUE },
    { label: "total T + V", value: e.E, color: INK2 },
  ], Emax);
  const T = exactT(t1.amp);
  panel.querySelector("#st1").innerHTML = `
    <div class="stats">
      <span class="hd">swing amplitude</span><span>${num(toDeg(t1.amp), 0)}°</span><span>${t1.amp > Math.PI - 1e-3 ? "goes over the top" : ""}</span>
      <span class="hd">period</span><span>${Number.isFinite(T) ? `${num(T, 3)} s` : "∞"}</span><span>${Number.isFinite(T) ? `×${num(T / T0, 3)}` : ""}</span>
    </div>`;
  phasePortrait(panel.querySelector("#ph1"));
  const as = [], Ts = [];
  for (let k = 1; k <= 170; k++) { as.push(k); Ts.push(exactT(deg(k)) / T0); }
  chart(panel.querySelector("#ch1"), {
    xmin: 0, xmax: 180, ymin: 0.9, ymax: 3, series: [{ xs: as, ys: Ts, color: BLUE }, { xs: [0, 180], ys: [1, 1], color: GREY, dash: [4, 3], width: 1 }],
    yticks: [[1, "1×"], [2, "2×"], [3, "3×"]], marker: Math.min(180, toDeg(t1.amp)),
    title: "period ÷ small-angle period, against amplitude", xticks: [[0, "0°"], [45, "45°"], [90, "90°"], [135, "135°"], [180, "180°"]],
  });
  const n = panel.querySelector("#n1");
  n.className = "note";
  n.innerHTML = t1.b > 0
    ? "With friction b (N·m·s), the total energy (black) drains away and the phase-portrait trail spirals into the bottom. Lagrange's equation with a friction torque: (m ℓ²) θ̈ + b θ̇ + m g ℓ sin θ = 0."
    : "No friction: kinetic and potential energy trade places and the total stays put. The trail stays on one energy contour. Released beyond the purple separatrix, the pendulum would go over the top.";
}

function buildTab1() {
  stopLoop();
  t1.play = false;
  panel.innerHTML = `
    <h2>Energy</h2>
    <div class="btn-row" id="b1"></div>
    <div id="sl1"></div>
    <div id="bar1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ph1" style="height:150px"></canvas>
    <canvas class="chart" id="ch1" style="height:110px"></canvas>
    <p class="note" id="n1"></p>`;
  const b1 = panel.querySelector("#b1");
  const pb = button(b1, "Release", () => {
    t1.play = !t1.play;
    pb.textContent = t1.play ? "Pause" : "Release";
  }, { primary: true });
  for (const a of [10, 90, 170]) button(b1, `${a}°`, () => { t1.th = deg(a); t1.thd = 0; t1.amp = deg(a); t1.trail = []; refresh1(); stage.draw(); });
  slider(panel.querySelector("#sl1"), { label: "friction", min: 0, max: 0.5, step: 0.01, value: t1.b, unit: "", decimals: 2, onInput: (v) => { t1.b = v; refresh1(); } });
  stage.handles = [];
  stage.addHandle({
    get: () => add([0, 0], [Math.sin(t1.th), -Math.cos(t1.th)], P1.ell),
    set: (p) => {
      t1.play = false; pb.textContent = "Release";
      t1.th = Math.atan2(p[0], -p[1]); t1.thd = 0; t1.amp = Math.abs(t1.th); t1.trail = [];
      refresh1();
    },
    color: BLUE, radius: 14,
  });
  caption.innerHTML = "<b>Pendulum</b>: a 1 kg mass on a light 1 m rod. L = T − V gives m ℓ² θ̈ + m g ℓ sin θ = 0.";
  hint.textContent = "Drag the bob · Release";
  refresh1();
  let f = 0;
  startLoop((dt) => {
    if (t1.play) {
      const n = Math.max(1, Math.ceil(dt / 0.001));
      for (let k = 0; k < n; k++) {
        const before = t1.thd;
        step1(dt / n);
        if (Math.sign(before) !== Math.sign(t1.thd) && before !== 0) t1.amp = Math.abs(wrap(t1.th));
      }
      const e = energy1();
      if (e.E > 2 * P1.m * G * P1.ell) t1.amp = Math.PI; // enough energy to go over the top
      else if (t1.b > 0) t1.amp = Math.acos(clamp(1 - e.E / (P1.m * G * P1.ell), -1, 1));
      t1.trail.push([toDeg(wrap(t1.th)), t1.thd]);
      if (t1.trail.length > 400) t1.trail.shift();
    }
    if (f++ % 3 === 0) refresh1();
    stage.draw();
  });
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -1.4, 1.4, -1.35, 1.35);
  }
  s.grid({ minor: 0.1, major: 0.5 });
  // the arc of the swing
  const a = Math.min(t1.amp, Math.PI);
  const arc = [];
  for (let k = 0; k <= 60; k++) { const th = -a + (2 * a * k) / 60; arc.push([P1.ell * Math.sin(th), -P1.ell * Math.cos(th)]); }
  s.poly(arc, { stroke: GREY, width: 1, dash: [4, 4], closed: false });
  s.line([0, 0], [0, -1.25], { color: "#d5dae1", width: 1, dash: [3, 3] });
  const p = [P1.ell * Math.sin(t1.th), -P1.ell * Math.cos(t1.th)];
  rod(s, [0, 0], p);
  pivot(s, [0, 0]);
  bob(s, p, 12, BLUE);
  // height above the bottom
  s.line([p[0] + 0.18, -P1.ell], [p[0] + 0.18, p[1]], { color: BLUE, width: 1.5, alpha: 0.6 });
  s.text([p[0] + 0.22, (p[1] - P1.ell) / 2], `h = ${num(p[1] + P1.ell, 2)} m`, { color: BLUE, font: "11px system-ui, sans-serif" });
  s.text([0.05, -1.3], "θ", { color: INK2, font: "italic 12px system-ui, sans-serif" });
}

// ==========================================================================
// Tab 2: the double pendulum

const DP = { L: [1, 1], m: [1, 1], lc: [1, 1], Ic: [0, 0] };
const ARM = { L: [0.4, 0.3], m: [3.0, 2.0], lc: [0.18, 0.14], Ic: [0.05, 0.02] };

function Mof(q, p) {
  const c2 = Math.cos(q[1]);
  const m22 = p.Ic[1] + p.m[1] * p.lc[1] ** 2;
  const m12 = m22 + p.m[1] * p.L[0] * p.lc[1] * c2;
  const m11 = p.Ic[0] + p.m[0] * p.lc[0] ** 2 + p.Ic[1] + p.m[1] * (p.L[0] ** 2 + p.lc[1] ** 2 + 2 * p.L[0] * p.lc[1] * c2);
  return [[m11, m12], [m12, m22]];
}
function Cqd(q, qd, p) {
  const h = -p.m[1] * p.L[0] * p.lc[1] * Math.sin(q[1]);
  return [h * qd[1] * (2 * qd[0] + qd[1]), -h * qd[0] ** 2];
}
function gof(q, p) {
  const c1 = Math.cos(q[0]), c12 = Math.cos(q[0] + q[1]);
  const g2 = p.m[1] * p.lc[1] * G * c12;
  return [(p.m[0] * p.lc[0] + p.m[1] * p.L[0]) * G * c1 + g2, g2];
}
function accel(q, qd, tau, p) {
  const M = Mof(q, p), c = Cqd(q, qd, p), g = gof(q, p);
  const r = [tau[0] - c[0] - g[0], tau[1] - c[1] - g[1]];
  const det = M[0][0] * M[1][1] - M[0][1] ** 2;
  return [(M[1][1] * r[0] - M[0][1] * r[1]) / det, (M[0][0] * r[1] - M[0][1] * r[0]) / det];
}
function rk4(x, h, p, tau = [0, 0]) {
  const f = (x) => { const a = accel([x[0], x[1]], [x[2], x[3]], tau, p); return [x[2], x[3], a[0], a[1]]; };
  const k1 = f(x), k2 = f(x.map((v, i) => v + (h / 2) * k1[i])), k3 = f(x.map((v, i) => v + (h / 2) * k2[i])), k4 = f(x.map((v, i) => v + h * k3[i]));
  return x.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}
/** Energy of each link from its own motion, potential measured from hanging straight down. */
function linkEnergy(x, p) {
  const [q1, q2, w1, wr] = x, t12 = q1 + q2, w2 = w1 + wr;
  const vx2 = -w1 * p.L[0] * Math.sin(q1) - w2 * p.lc[1] * Math.sin(t12), vy2 = w1 * p.L[0] * Math.cos(q1) + w2 * p.lc[1] * Math.cos(t12);
  const E1 = 0.5 * p.m[0] * (w1 * p.lc[0]) ** 2 + 0.5 * p.Ic[0] * w1 ** 2 + p.m[0] * G * p.lc[0] * (Math.sin(q1) + 1);
  const E2 = 0.5 * p.m[1] * (vx2 ** 2 + vy2 ** 2) + 0.5 * p.Ic[1] * w2 ** 2 + p.m[1] * G * (p.L[0] * (Math.sin(q1) + 1) + p.lc[1] * (Math.sin(t12) + 1));
  return [E1, E2];
}
function joints(x, p) {
  const e = dir(x[0]).map((v) => v * p.L[0]);
  return [e, add(e, dir(x[0] + x[1]), p.L[1])];
}

const DELTAS = [1e-9, 1e-6, 1e-3];
const t2 = { a1: deg(120), a2: deg(120), di: 1, play: false, A: null, B: null, t: 0, hist: [], trA: [], trB: [], E0: 0, apart: null, fit: true };

function reset2() {
  // a1, a2: absolute angles of the rods from straight down
  const q = [t2.a1 - Math.PI / 2, t2.a2 - t2.a1];
  t2.A = [q[0], q[1], 0, 0];
  t2.B = [q[0], q[1] + DELTAS[t2.di], 0, 0];
  t2.t = 0; t2.hist = []; t2.trA = []; t2.trB = []; t2.apart = null;
  const [e1, e2] = linkEnergy(t2.A, DP);
  t2.E0 = e1 + e2;
}

const sep2 = () => Math.hypot(wrap(t2.A[0] - t2.B[0]), wrap(t2.A[1] - t2.B[1]));

function refresh2() {
  const [e1, e2] = linkEnergy(t2.A, DP), E = e1 + e2, sp = sep2();
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">time</span><span>${num(t2.t, 2)} s</span><span>${t2.apart !== null ? `apart at ${num(t2.apart, 1)} s` : ""}</span>
      <span class="hd">total energy</span><span>${num(E, 4)} J</span><span>drift ${t2.E0 > 1e-9 ? (Math.abs(E - t2.E0) / t2.E0).toExponential(0) : "–"}</span>
      <span class="hd">separation</span><span class="${sp > 0.1 ? "bad" : ""}">${sp.toExponential(1)} rad</span><span>started ${DELTAS[t2.di].toExponential(0)}</span>
    </div>`;
  const H = t2.hist, span = 20, t0 = Math.max(0, t2.t - span);
  const Emax = Math.max(1, t2.E0) * 1.1;
  chart(panel.querySelector("#ch2a"), {
    xmin: t0, xmax: t0 + span, ymin: 0, ymax: Emax,
    series: [
      { xs: H.map((h) => h[0]), ys: H.map((h) => h[1]), color: GREEN, width: 1.2 },
      { xs: H.map((h) => h[0]), ys: H.map((h) => h[2]), color: ORANGE, width: 1.2 },
      { xs: H.map((h) => h[0]), ys: H.map((h) => h[1] + h[2]), color: INK2, width: 2.2 },
    ],
    yticks: [[0, "0"], [Math.round(t2.E0), `${Math.round(t2.E0)} J`]], title: "energy: upper rod, lower rod, total", xlabel: "time (s)",
  });
  chart(panel.querySelector("#ch2b"), {
    xmin: t0, xmax: t0 + span, ymin: -10, ymax: 1, log: true,
    series: [{ xs: H.map((h) => h[0]), ys: H.map((h) => h[3]), color: RED, width: 1.4 }, { xs: [t0, t0 + span], ys: [0.1, 0.1], color: GREY, dash: [4, 3], width: 1 }],
    yticks: [[-9, "10⁻⁹"], [-6, "10⁻⁶"], [-3, "10⁻³"], [0, "1"]], title: "separation of the two releases (rad, log scale)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n2");
  const big = t2.E0 > 25;
  if (t2.apart !== null) {
    n.className = "note warn";
    n.innerHTML = `<b>Chaos.</b> Two releases ${DELTAS[t2.di].toExponential(0)} rad apart were 0.1 rad apart after ${num(t2.apart, 1)} s. On the log plot the separation climbs in a straight line: exponential growth. The total energy is still constant.`;
  } else if (!big) {
    n.className = "note good";
    n.innerHTML = "A small swing is nearly linear: the two releases stay together. Try a large release (over 90°).";
  } else {
    n.className = "note";
    n.innerHTML = "Energy sloshes between the rods (green and orange) while the total (black) stays flat. Watch the separation's straight-line climb on the log plot.";
  }
}

function buildTab2() {
  stopLoop();
  t2.play = false;
  reset2();
  panel.innerHTML = `
    <h2>Two releases</h2>
    <div class="btn-row" id="b2"></div>
    <div id="pr2"></div>
    <div id="dl2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="ch2a" style="height:120px"></canvas>
    <canvas class="chart" id="ch2b" style="height:120px"></canvas>
    <div class="key"><span><i style="background:${BLUE}"></i>release A</span><span><i style="background:${RED}"></i>release B</span><span><i style="background:${GREEN}"></i>upper rod</span><span><i style="background:${ORANGE}"></i>lower rod</span></div>
    <p class="note" id="n2"></p>`;
  const b2 = panel.querySelector("#b2");
  const pb = button(b2, "Release", () => { t2.play = !t2.play; pb.textContent = t2.play ? "Pause" : "Release"; }, { primary: true });
  button(b2, "Reset", () => { t2.play = false; pb.textContent = "Release"; reset2(); refresh2(); stage.draw(); });
  const preset = (a1, a2) => { t2.a1 = deg(a1); t2.a2 = deg(a2); t2.play = false; pb.textContent = "Release"; reset2(); refresh2(); stage.draw(); };
  segmented(panel.querySelector("#pr2"), ["small 30°", "90°", "large 120°", "150°"], 2, (i) => preset(...[[30, 30], [90, 90], [120, 120], [150, 150]][i]));
  const dl = panel.querySelector("#dl2");
  dl.insertAdjacentHTML("beforeend", `<span style="font-size:.8rem;color:var(--ink-2);margin-right:.4rem">B starts further by</span>`);
  segmented(dl, ["10⁻⁹ rad", "10⁻⁶ rad", "10⁻³ rad"], t2.di, (i) => { t2.di = i; t2.play = false; pb.textContent = "Release"; reset2(); refresh2(); });
  stage.handles = [];
  const stopAnd = (fn) => (p) => { t2.play = false; pb.textContent = "Release"; fn(p); reset2(); refresh2(); };
  stage.addHandle({ get: () => joints(t2.A, DP)[0], set: stopAnd((p) => { t2.a1 = Math.atan2(p[0], -p[1]); }), color: BLUE, radius: 12 });
  stage.addHandle({ get: () => joints(t2.A, DP)[1], set: stopAnd((p) => { const e = joints(t2.A, DP)[0]; t2.a2 = Math.atan2(p[0] - e[0], -(p[1] - e[1])); }), color: BLUE, radius: 12 });
  caption.innerHTML = "<b>Double pendulum</b>: the two-link arm with its motors off: 1 kg masses on 1 m rods. Release B starts a tiny angle further round at the elbow.";
  hint.textContent = "Drag the bobs · Release";
  refresh2();
  let f = 0;
  startLoop((dt) => {
    if (t2.play) {
      const n = Math.max(1, Math.round(dt / 0.001)), h = dt / n;
      for (let k = 0; k < n; k++) { t2.A = rk4(t2.A, h, DP); t2.B = rk4(t2.B, h, DP); t2.t += h; }
      const [e1, e2] = linkEnergy(t2.A, DP), sp = sep2();
      if (t2.apart === null && sp > 0.1) t2.apart = t2.t;
      t2.hist.push([t2.t, e1, e2, sp]);
      while (t2.hist.length && t2.hist[0][0] < t2.t - 20) t2.hist.shift();
      t2.trA.push(joints(t2.A, DP)[1]); t2.trB.push(joints(t2.B, DP)[1]);
      if (t2.trA.length > 240) { t2.trA.shift(); t2.trB.shift(); }
    }
    if (f++ % 3 === 0) refresh2();
    stage.draw();
  });
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -2.3, 2.3, -2.3, 2.3);
  }
  s.grid({ minor: 0.25, major: 1 });
  if (t2.trB.length > 1) s.poly(t2.trB, { stroke: RED, width: 1, closed: false, alpha: 0.45 });
  if (t2.trA.length > 1) s.poly(t2.trA, { stroke: BLUE, width: 1, closed: false, alpha: 0.45 });
  for (const [x, col, al] of [[t2.B, RED, 0.75], [t2.A, BLUE, 1]]) {
    const [e, tip] = joints(x, DP);
    const ctx = s.ctx;
    ctx.save(); ctx.globalAlpha = al;
    rod(s, [0, 0], e, col, 3); rod(s, e, tip, col, 3);
    ctx.restore();
    bob(s, e, 9, col, al); bob(s, tip, 9, col, al);
  }
  pivot(s, [0, 0]);
}

// ==========================================================================
// Tab 3: the arm's equations of motion

const t3 = { x: [deg(-30), deg(70), 0, 0], qd: [1.5, -1.0], free: false, t: 0, E0: 0, fit: true };

function refresh3() {
  const q = [t3.x[0], t3.x[1]], qd = t3.free ? [t3.x[2], t3.x[3]] : t3.qd;
  const M = Mof(q, ARM), c = Cqd(q, qd, ARM), g = gof(q, ARM);
  const tau = [c[0] + g[0], c[1] + g[1]];
  const [e1, e2] = linkEnergy([...q, ...qd], ARM), E = e1 + e2;
  panel.querySelector("#mx3").innerHTML = `
    <div style="display:grid;grid-template-columns:auto auto auto;gap:.2rem .8rem;align-items:center;font-size:.8rem">
      <span class="hd">M(q) (kg·m²)</span><span class="hd">C(q, q̇) q̇</span><span class="hd">g(q) (N·m)</span>
      ${matrix(M, { decimals: 3 })}${matrix([[c[0]], [c[1]]], { decimals: 2 })}${matrix([[g[0]], [g[1]]], { decimals: 2 })}
    </div>`;
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd">angles q</span><span>${num(toDeg(q[0]), 0)}°, ${num(toDeg(q[1]), 0)}°</span><span></span>
      <span class="hd">rates q̇</span><span>${num(qd[0], 2)}, ${num(qd[1], 2)}</span><span>rad/s</span>
      <span class="hd">${t3.free ? "energy T + V" : "τ for q̈ = 0"}</span><span>${t3.free ? `${num(E, 4)} J` : `${num(tau[0], 2)}, ${num(tau[1], 2)}`}</span><span>${t3.free ? `drift ${(Math.abs(E - t3.E0) / Math.max(1e-9, Math.abs(t3.E0))).toExponential(0)}` : "N·m"}</span>
    </div>`;
  const xs = [], m11 = [], m12 = [], m22 = [];
  for (let k = 0; k <= 180; k++) { const a = -180 + 2 * k; xs.push(a); const Mk = Mof([0, deg(a)], ARM); m11.push(Mk[0][0]); m12.push(Mk[0][1]); m22.push(Mk[1][1]); }
  chart(panel.querySelector("#ch3"), {
    xmin: -180, xmax: 180, ymin: -0.1, ymax: 0.85,
    series: [{ xs, ys: m11, color: BLUE }, { xs, ys: m12, color: PURPLE }, { xs, ys: m22, color: ORANGE }],
    yticks: [[0, "0"], [0.4, "0.4"], [0.8, "0.8"]], marker: toDeg(wrap(q[1])),
    title: "M₁₁, M₁₂, M₂₂ against the elbow angle q₂", xticks: [[-180, "−180°"], [-90, "−90°"], [0, "q₂ = 0"], [90, "90°"], [180, "180°"]],
  });
  const n = panel.querySelector("#n3");
  n.className = t3.free ? "note warn" : "note";
  n.innerHTML = t3.free
    ? "<b>Motors off:</b> τ = 0, so q̈ = −M⁻¹(C q̇ + g). The arm falls and swings as a double pendulum, and its total energy T + V stays constant."
    : `The shoulder's inertia M₁₁ is ${num(M[0][0], 3)} kg·m² here: largest straight out, ${num(Mof([0, 0], ARM)[0][0] / Mof([0, deg(162)], ARM)[0][0], 1)}× smaller folded up. M doesn't depend on q₁. Set rates to see the Coriolis and centripetal terms C q̇; with the arm straight they vanish.`;
}

function buildTab3() {
  stopLoop();
  t3.free = false;
  t3.x[2] = t3.qd[0]; t3.x[3] = t3.qd[1];
  panel.innerHTML = `
    <h2>Equations of motion</h2>
    <div class="btn-row" id="b3"></div>
    <div id="sl3"></div>
    <div id="mx3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3" style="height:120px"></canvas>
    <div class="key"><span><i style="background:${BLUE}"></i>M₁₁</span><span><i style="background:${PURPLE}"></i>M₁₂</span><span><i style="background:${ORANGE}"></i>M₂₂</span></div>
    <p class="note" id="n3"></p>`;
  const b3 = panel.querySelector("#b3");
  const fb = button(b3, "Motors off", () => {
    t3.free = !t3.free;
    fb.textContent = t3.free ? "Motors on (hold)" : "Motors off";
    if (t3.free) {
      t3.x[2] = t3.qd[0]; t3.x[3] = t3.qd[1];
      const [e1, e2] = linkEnergy(t3.x, ARM); t3.E0 = e1 + e2;
    }
    refresh3();
  }, { primary: true });
  const sl = panel.querySelector("#sl3");
  const s1 = slider(sl, { label: "q̇₁ (rad/s)", min: -4, max: 4, step: 0.1, value: t3.qd[0], unit: "", decimals: 1, onInput: (v) => { t3.qd[0] = v; refresh3(); } });
  const s2 = slider(sl, { label: "q̇₂ (rad/s)", min: -4, max: 4, step: 0.1, value: t3.qd[1], unit: "", decimals: 1, onInput: (v) => { t3.qd[1] = v; refresh3(); } });
  stage.handles = [];
  const hold = () => { if (t3.free) { t3.free = false; fb.textContent = "Motors off"; } };
  stage.addHandle({ get: () => joints(t3.x, ARM)[0], set: (p) => { hold(); t3.x[0] = Math.atan2(p[1], p[0]); refresh3(); }, color: BLUE, radius: 9 });
  stage.addHandle({
    get: () => joints(t3.x, ARM)[1],
    set: (p) => { hold(); const e = joints(t3.x, ARM)[0]; t3.x[1] = wrap(Math.atan2(p[1] - e[1], p[0] - e[0]) - t3.x[0]); refresh3(); },
    color: BLUE, radius: 9,
  });
  caption.innerHTML = "<b>Arm</b>: the two-link arm of Lesson 5.1 (0.4 m, 3 kg and 0.3 m, 2 kg) in a vertical plane. Its equations of motion M(q) q̈ + C(q, q̇) q̇ + g(q) = τ at this pose and these joint rates.";
  hint.textContent = "Drag the arm · set rates · motors off";
  refresh3();
  let f = 0;
  startLoop((dt) => {
    if (t3.free) {
      const n = Math.max(1, Math.round(dt / 0.0005)), h = dt / n;
      for (let k = 0; k < n; k++) t3.x = rk4(t3.x, h, ARM);
      t3.x[0] = wrap(t3.x[0]); t3.x[1] = wrap(t3.x[1]);
    }
    if (f++ % 3 === 0) refresh3();
    stage.draw();
  });
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.8, 0.8, -0.8, 0.8);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  const [e, tip] = joints(t3.x, ARM);
  const ctx = s.ctx;
  for (const [a, b] of [[[0, 0], e], [e, tip]]) {
    const [ax, ay] = s.toScreen(a), [bx, by] = s.toScreen(b);
    ctx.save(); ctx.strokeStyle = t3.free ? ORANGE : INK2; ctx.lineWidth = 9; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); ctx.restore();
  }
  [[0, 0], e].forEach((p) => s.dot(p, { r: 5, color: "white", stroke: INK2 }));
  // centres of mass
  s.dot(dir(t3.x[0]).map((v) => v * ARM.lc[0]), { r: 3, color: PURPLE });
  s.dot(add(e, dir(t3.x[0] + t3.x[1]), ARM.lc[1]), { r: 3, color: PURPLE });
  if (!t3.free) {
    const qd = t3.qd;
    // joint-rate arrows, drawn as arcs
    for (const [c, r, a0, w] of [[[0, 0], 0.12, t3.x[0], qd[0]], [e, 0.09, t3.x[0] + t3.x[1], qd[1]]]) {
      if (Math.abs(w) < 0.05) continue;
      const span = clamp(w / 4, -1, 1) * 1.6, pts = [];
      for (let k = 0; k <= 20; k++) pts.push(add(c, dir(a0 + (span * k) / 20), r));
      s.poly(pts, { stroke: RED, width: 2, closed: false });
      s.dot(pts[pts.length - 1], { r: 3, color: RED });
    }
  }
  s.arrow([0.62, 0.6], [0.62, 0.45], { color: GREY, width: 2, head: 8 });
  s.text([0.62, 0.41], "g", { color: GREY, align: "center", font: "12px system-ui, sans-serif" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Pendulum", "Double pendulum", "Arm"], (i) => {
  stopLoop();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#double": 1, "#arm": 2 }[location.hash] ?? 0);
reportHeight();
