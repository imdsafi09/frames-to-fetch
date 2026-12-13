// Redundancy Lab: Lesson 3.3
//   Tab 1  "Damping"       a 2R arm follows the target live: pseudo-inverse, fixed DLS or adaptive DLS
//   Tab 2  "Null space"    a 4R arm with its tip held still: self-motion, joint-limit avoidance, an obstacle
//   Tab 3  "Joint limits"  four ways to solve IK under joint limits, on the same target

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { matrix, num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 400, center: [0.2, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const eq = (...parts) => `<div class="eq"><span>${parts.join("")}</span></div>`;
let tab = 0;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => Math.hypot(...v);
const dir = (t) => [Math.cos(t), Math.sin(t)];
const sum = (v) => v.reduce((a, b) => a + b, 0);

// ------------------------------------------------------------------ animation loop
let loopId = null;
function startLoop(fn) {
  stopLoop();
  const tick = () => { fn(); loopId = requestAnimationFrame(tick); };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
  if (loopId !== null) cancelAnimationFrame(loopId);
  loopId = null;
}

// ------------------------------------------------------------------ kinematics and linear algebra
function chain(q, L) {
  let a = 0, p = [0, 0];
  const pts = [p];
  q.forEach((qi, i) => { a += qi; p = add(p, dir(a), L[i]); pts.push(p); });
  return pts;
}
const fk = (q, L) => chain(q, L)[q.length];

/** 2 × n Jacobian: column i is the vector from joint i to the tip, turned by 90°. */
function jac(q, L) {
  const P = chain(q, L), tip = P[q.length];
  const cols = q.map((_, i) => { const r = sub(tip, P[i]); return [-r[1], r[0]]; });
  return [cols.map((c) => c[0]), cols.map((c) => c[1])];
}

/** Pseudo-inverse of a 2 × n matrix via the eigen-decomposition of J Jᵀ. Returns {P (n × 2), s, U}. */
function pinv2(J, rcond = 1e-10) {
  const n = J[0].length;
  const a = J[0].reduce((s, x) => s + x * x, 0), b = J[0].reduce((s, x, i) => s + x * J[1][i], 0), d = J[1].reduce((s, x) => s + x * x, 0);
  const tr = a + d, det = a * d - b * b, disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
  const l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
  let u1 = Math.abs(b) > 1e-15 ? [b, l1 - a] : a >= d ? [1, 0] : [0, 1];
  const nu = norm(u1); u1 = [u1[0] / nu, u1[1] / nu];
  const u2 = [-u1[1], u1[0]];
  const s = [Math.sqrt(l1), Math.sqrt(l2)];
  const P = Array.from({ length: n }, () => [0, 0]);
  [[u1, s[0]], [u2, s[1]]].forEach(([u, sg]) => {
    if (sg <= rcond * s[0] || sg === 0) return;
    for (let j = 0; j < n; j++) {
      const v = (J[0][j] * u[0] + J[1][j] * u[1]) / sg;
      P[j][0] += (v * u[0]) / sg;
      P[j][1] += (v * u[1]) / sg;
    }
  });
  return { P, s, U: [u1, u2] };
}

const mulMV = (P, e) => P.map((r) => r[0] * e[0] + r[1] * e[1]);

/** Damped least squares: Jᵀ (J Jᵀ + λ² I)⁻¹ e for a 2 × n J. */
function dls(J, e, lam) {
  const a = J[0].reduce((s, x) => s + x * x, 0) + lam * lam, d = J[1].reduce((s, x) => s + x * x, 0) + lam * lam;
  const b = J[0].reduce((s, x, i) => s + x * J[1][i], 0);
  const det = a * d - b * b;
  if (det < 1e-300) return mulMV(pinv2(J).P, e);
  const y = [(d * e[0] - b * e[1]) / det, (a * e[1] - b * e[0]) / det];
  return J[0].map((x, i) => x * y[0] + J[1][i] * y[1]);
}

/** N = I − J⁺J (n × n). */
function nullProj(J) {
  const { P } = pinv2(J), n = J[0].length;
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0) - P[i][0] * J[0][j] - P[i][1] * J[1][j]));
}
const mulNV = (N, z) => N.map((r) => r.reduce((s, x, j) => s + x * z[j], 0));

const adaptiveLam = (smin, eps, lmax) => (smin >= eps ? 0 : lmax * Math.sqrt(1 - (smin / eps) ** 2));

// ------------------------------------------------------------------ drawing helpers
function bar(s, a, b, color, w, alpha = 1, dash = null) {
  const ctx = s.ctx;
  const [ax, ay] = s.toScreen(a), [bx, by] = s.toScreen(b);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = w;
  ctx.lineCap = "round";
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.stroke();
  ctx.restore();
}

function drawArm(s, pts, color = INK2, { alpha = 1, w = 7, dash = null } = {}) {
  for (let i = 0; i + 1 < pts.length; i++) bar(s, pts[i], pts[i + 1], color, w, alpha, dash);
  if (w >= 4) pts.slice(0, -1).forEach((p) => s.dot(p, { r: 4.5, color: "white", stroke: color, alpha }));
  s.dot(pts[pts.length - 1], { r: w >= 4 ? 4 : 2.5, color, alpha });
}

function baseGlyph(s, p) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(p);
  ctx.save();
  ctx.fillStyle = "#d6dae0";
  ctx.strokeStyle = GREY;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x - 12, y + 17);
  ctx.lineTo(x + 12, y + 17);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function circle(s, c, r, { fill = null, stroke = null, width = 1, dash = null } = {}) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(c);
  ctx.save();
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0, r * s.scale), 0, 2 * Math.PI);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  ctx.restore();
}

function reach(s, L) {
  const R = sum(L);
  const longest = Math.max(...L), r = Math.max(0, 2 * longest - R);
  circle(s, [0, 0], R, { stroke: GREY, dash: [5, 5] });
  if (r > 0.003) circle(s, [0, 0], r, { stroke: GREY, dash: [5, 5] });
}

/** Each joint's allowed range, as a pale wedge measured from the previous link. */
function limitWedges(s, q, L, LIM, r = 0.05) {
  const P = chain(q, L);
  let a = 0;
  q.forEach((qi, i) => {
    const lo = a + LIM[i][0], hi = a + LIM[i][1];
    const pts = [P[i]];
    for (let k = 0; k <= 30; k++) pts.push(add(P[i], dir(lo + ((hi - lo) * k) / 30), r));
    const out = qi < LIM[i][0] - 1e-9 || qi > LIM[i][1] + 1e-9;
    s.poly(pts, { stroke: null, fill: out ? "rgba(209,36,47,.22)" : "rgba(36,87,214,.10)", width: 0 });
    s.line(P[i], add(P[i], dir(lo), r), { color: out ? RED : GREY, width: 1 });
    s.line(P[i], add(P[i], dir(hi), r), { color: out ? RED : GREY, width: 1 });
    a += qi;
  });
}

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

/** One row per joint: its range, where it is, and red when outside. */
function limitBars(q, LIM) {
  return `<div class="lims">${q.map((qi, i) => {
    const [lo, hi] = LIM[i];
    const f = Math.min(1.04, Math.max(-0.04, (qi - lo) / (hi - lo)));
    const out = qi < lo - 1e-9 || qi > hi + 1e-9;
    return `<span>θ<sub>${i + 1}</sub></span><span class="rail"><i></i><b class="${out ? "out" : ""}" style="left:${100 * f}%"></b></span><span class="v ${out ? "no" : ""}">${num(toDeg(qi), 1)}°</span>`;
  }).join("")}</div>`;
}

const degs = (v, d = 1) => v.map((x) => `${num(toDeg(x), d)}°`).join(", ");

// ==========================================================================
// Tab 1: damping

const L2 = [0.35, 0.3];
const DT = 1 / 60, KP = 0.25, MOTOR = 180; // per-frame gain on the error; a typical joint speed limit in °/s
const t1 = { q: [deg(-30), deg(70)], target: [0.42, -0.18], method: 1, lam: 0.05, eps: 0.05, lmax: 0.1, speeds: [], errs: [], sweep: null, frame: 0, last: null, fit: true };
const METHODS1 = ["pseudo-inverse", "DLS", "adaptive DLS"];

function step1() {
  if (t1.sweep) {
    const T = 7, s = (performance.now() - t1.sweep.t0) / 1000 / T;
    if (s >= 1) { t1.sweep = null; } else {
      const r = 0.45 + 0.33 * Math.sin(Math.PI * s) ** 2;
      t1.target = add([0, 0], dir(deg(-20)), r);
    }
  }
  const J = jac(t1.q, L2);
  const tip = fk(t1.q, L2);
  const e = sub(t1.target, tip);
  const u = [KP * e[0], KP * e[1]];
  const { s } = pinv2(J);
  const lam = t1.method === 0 ? 0 : t1.method === 1 ? t1.lam : adaptiveLam(s[1], t1.eps, t1.lmax);
  const dq = lam === 0 ? mulMV(pinv2(J).P, u) : dls(J, u, lam);
  t1.q = t1.q.map((v, i) => wrap(v + dq[i]));
  const speed = toDeg(Math.max(...dq.map(Math.abs))) / DT;
  t1.speeds.push(speed);
  t1.errs.push(norm(e));
  if (t1.speeds.length > 300) { t1.speeds.shift(); t1.errs.shift(); }
  t1.last = { J, e, s, lam, dq, speed };
}

function speedChart(cv) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 34, B = 14, T = 6;
  const n = 300;
  const X = (i) => Lm + (i / (n - 1)) * (w - Lm - 6);
  const Y = (v) => T + (1 - Math.log10(Math.max(v, 1)) / 6) * (h - B - T); // 1 … 1e6 °/s
  ctx.font = "10px system-ui";
  ctx.textAlign = "right";
  ctx.strokeStyle = "#e2e5ea";
  ctx.fillStyle = "#6e7781";
  for (const k of [0, 2, 4, 6]) {
    ctx.beginPath(); ctx.moveTo(Lm, Y(10 ** k)); ctx.lineTo(w - 6, Y(10 ** k)); ctx.stroke();
    ctx.fillText(k === 0 ? "1" : `1e${k}`, Lm - 3, Y(10 ** k) + 3);
  }
  ctx.strokeStyle = RED; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(Lm, Y(MOTOR)); ctx.lineTo(w - 6, Y(MOTOR)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = RED; ctx.textAlign = "left"; ctx.fillText("motor limit", Lm + 3, Y(MOTOR) - 3);
  const off = n - t1.speeds.length;
  ctx.strokeStyle = [PURPLE, BLUE, GREEN][t1.method]; ctx.lineWidth = 1.6;
  ctx.beginPath();
  t1.speeds.forEach((v, i) => (i ? ctx.lineTo(X(i + off), Y(v)) : ctx.moveTo(X(i + off), Y(v))));
  ctx.stroke();
  ctx.fillStyle = "#6e7781"; ctx.textAlign = "left";
  ctx.fillText("fastest joint (°/s), last 5 s", Lm + 3, T + 9);
}

function gainChart(cv) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 28, B = 15, T = 6, SMAX = 0.6, GMAX = 25;
  const X = (sg) => Lm + (sg / SMAX) * (w - Lm - 6);
  const Y = (g) => T + (1 - Math.min(g, GMAX * 1.05) / GMAX) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.strokeStyle = "#e2e5ea"; ctx.fillStyle = "#6e7781"; ctx.textAlign = "right";
  for (const g of [0, 10, 20]) { ctx.beginPath(); ctx.moveTo(Lm, Y(g)); ctx.lineTo(w - 6, Y(g)); ctx.stroke(); ctx.fillText(String(g), Lm - 3, Y(g) + 3); }
  ctx.textAlign = "center";
  for (const sg of [0, 0.2, 0.4, 0.6]) ctx.fillText(String(sg), X(sg), h - 3);
  const lam = t1.last ? t1.last.lam : t1.lam;
  const curve = (f, color, dash) => {
    ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.setLineDash(dash || []);
    ctx.beginPath();
    for (let k = 1; k <= 200; k++) { const sg = (k / 200) * SMAX; k === 1 ? ctx.moveTo(X(sg), Y(f(sg))) : ctx.lineTo(X(sg), Y(f(sg))); }
    ctx.stroke(); ctx.setLineDash([]);
  };
  curve((sg) => 1 / sg, PURPLE, [4, 3]);
  if (lam > 0) curve((sg) => sg / (sg * sg + lam * lam), BLUE);
  if (t1.last) {
    t1.last.s.forEach((sg, i) => {
      const g = lam > 0 ? sg / (sg * sg + lam * lam) : 1 / Math.max(sg, 1e-9);
      ctx.fillStyle = i ? ORANGE : INK2;
      ctx.beginPath(); ctx.arc(X(Math.min(sg, SMAX)), Y(g), 4, 0, 2 * Math.PI); ctx.fill();
    });
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781";
  ctx.fillText("gain on each singular direction", Lm + 4, T + 9);
  ctx.textAlign = "right"; ctx.fillText("σ", w - 8, h - 16);
}

function refresh1() {
  const r = t1.last;
  if (!r) return;
  const R = sum(L2);
  const err = norm(sub(t1.target, fk(t1.q, L2)));
  const fast = r.speed > MOTOR;
  panel.querySelector("#st1").innerHTML = `
    <div class="stats">
      <span class="hd">σ<sub>max</sub>, σ<sub>min</sub></span><span>${num(r.s[0], 3)}</span><span>${r.s[1] < 1e-3 ? r.s[1].toExponential(1) : num(r.s[1], 3)}</span>
      <span class="hd">λ in use</span><span>${num(r.lam, 3)}</span><span></span>
      <span class="hd">tip error</span><span>${num(1000 * err, 1)} mm</span><span></span>
      <span class="hd">fastest joint</span><span class="${fast ? "bad" : "ok"}">${r.speed > 1e5 ? r.speed.toExponential(1) : num(r.speed, 0)} °/s</span><span></span>
    </div>`;
  gainChart(panel.querySelector("#gc1"));
  speedChart(panel.querySelector("#sc1"));
  const n = panel.querySelector("#n1");
  const out = norm(t1.target) > R;
  if (out && t1.method === 0) {
    n.className = "note warn";
    n.innerHTML = `<b>Out of reach, no damping.</b> The arm is stretched, σ<sub>min</sub> ≈ 0, and the pseudo-inverse divides by it: the arm thrashes. Switch to DLS.`;
  } else if (out) {
    n.className = "note good";
    n.innerHTML = `<b>Out of reach, damped.</b> The arm points straight at the target and waits, ${num(1000 * (norm(t1.target) - R), 0)} mm short, the best it can do. ${t1.method === 1 && t1.lam < 0.08 ? "With small λ it may still twitch; try λ ≥ 0.1." : ""}`;
  } else if (fast) {
    n.className = "note warn";
    n.innerHTML = `<b>Faster than the motors.</b> σ<sub>min</sub> = ${num(r.s[1], 4)}: the step along the "stretch" direction is divided by it.`;
  } else if (r.lam > 0 && err > 1e-4) {
    n.className = "note";
    n.innerHTML = `Damping (λ = ${num(r.lam, 3)}) shortens every step, most of all along directions with σ ≪ λ. Bounded speeds, but slower convergence.`;
  } else {
    n.className = "note";
    n.innerHTML = "The arm takes one IK step per frame towards the green target. Drag it past the dashed circle, or run the sweep.";
  }
}

function buildTab1() {
  panel.innerHTML = `
    <h2>Controller</h2>
    <div id="m1"></div>
    <div id="lam1"></div>
    <div class="btn-row" id="p1"></div>
    <canvas class="chart" id="gc1"></canvas>
    <div class="key"><span><i style="background:${PURPLE}"></i>1/σ (pseudo-inverse)</span><span><i style="background:${BLUE}"></i>σ/(σ²+λ²)</span><span><i style="background:${INK2}"></i>σ<sub>max</sub></span><span><i style="background:${ORANGE}"></i>σ<sub>min</sub></span></div>
    <h2>Now</h2>
    <div id="st1"></div>
    <canvas class="chart" id="sc1"></canvas>
    <p class="note" id="n1"></p>`;
  segmented(panel.querySelector("#m1"), METHODS1.map((m, i) => `<b style="color:${[PURPLE, BLUE, GREEN][i]}">${m}</b>`), t1.method, (i) => { t1.method = i; buildTab1(); });
  const l1 = panel.querySelector("#lam1");
  if (t1.method === 1) slider(l1, { label: "λ", min: 0.005, max: 0.25, step: 0.005, value: t1.lam, decimals: 3, onInput: (v) => { t1.lam = v; } });
  if (t1.method === 2) {
    slider(l1, { label: "ε", min: 0.01, max: 0.2, step: 0.005, value: t1.eps, decimals: 3, onInput: (v) => { t1.eps = v; } });
    slider(l1, { label: "λ<sub>max</sub>", min: 0.02, max: 0.25, step: 0.005, value: t1.lmax, decimals: 3, onInput: (v) => { t1.lmax = v; } });
  }
  const p1 = panel.querySelector("#p1");
  button(p1, "Sweep past the edge", () => { t1.sweep = { t0: performance.now() }; }, { primary: true });
  button(p1, "Out of reach", () => { t1.sweep = null; t1.target = [0.8, 0]; });
  button(p1, "Start straight", () => { t1.sweep = null; t1.q = [-0.4, 1e-4]; t1.target = [0.42, -0.18]; });
  stage.handles = [];
  stage.addHandle({ get: () => t1.target, set: (p) => { t1.sweep = null; t1.target = p; }, color: GREEN });
  caption.innerHTML = "<b>Damping</b>: Δq = Jᵀ(JJᵀ + λ²I)⁻¹e. Drag the green target past the arm's reach and compare the controllers.";
  hint.textContent = "Drag the target · scroll to zoom";
  startLoop(() => {
    step1();
    stage.draw();
    if (t1.frame++ % 4 === 0) refresh1();
  });
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.75, 0.95, -0.75, 0.75);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L2);
  baseGlyph(s, [0, 0]);
  if (t1.last) {
    // the two singular directions at the tip, scaled by their gain
    const tip = fk(t1.q, L2);
    const { U } = pinv2(t1.last.J);
    U.forEach((u, i) => s.line(add(tip, u, -0.06), add(tip, u, 0.06), { color: i ? ORANGE : INK2, width: 1.2, dash: [3, 3], alpha: 0.7 }));
  }
  drawArm(s, chain(t1.q, L2), INK2);
  s.text(t1.target, "target", { color: GREEN, offset: [12, -14], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 2: null space (4R)

const L4 = [0.3, 0.25, 0.2, 0.15];
const LIM4 = [150, 100, 100, 100].map((v) => [deg(-v), deg(v)]);
const t2 = { q: [10, 30, 30, 30].map(deg), target: null, mode: 0, k: 2.0, path: null, idx: 0, obstacle: [0.54, 0.17], fit: true };
const OBST_R = 0.06;

const within = (q, LIM) => q.every((v, i) => v >= LIM[i][0] - 1e-9 && v <= LIM[i][1] + 1e-9);
const limitGrad = (q, LIM) => q.map((v, i) => (v - (LIM[i][0] + LIM[i][1]) / 2) / (LIM[i][1] - LIM[i][0]) ** 2);
const limitCost = (q, LIM) => 0.5 * sum(q.map((v, i) => ((v - (LIM[i][0] + LIM[i][1]) / 2) / (LIM[i][1] - LIM[i][0])) ** 2));

/** Pull the tip back onto p with a few Newton steps. */
function correct(q, p, L, iters = 2) {
  for (let k = 0; k < iters; k++) {
    const dq = mulMV(pinv2(jac(q, L)).P, sub(p, fk(q, L)));
    q = q.map((v, i) => v + dq[i]);
  }
  return q;
}

/** Self-motion driven by joint 1 (z = e₁), both ways from q, until a joint reaches a limit. */
function selfMotionPath(q0) {
  const p0 = fk(q0, L4);
  const leg = (sgn) => {
    const out = [];
    let q = [...q0], why = "far";
    for (let k = 0; k < 400; k++) {
      const d = mulNV(nullProj(jac(q, L4)), [sgn, 0, 0, 0]);
      const nd = norm(d);
      if (nd < 1e-9) { why = "stall"; break; }
      const qn = correct(q.map((v, i) => v + (0.02 * d[i]) / nd), p0, L4);
      if (!within(qn, LIM4)) { why = "limit"; break; }
      if (Math.abs(qn[0] - q[0]) < 2e-4) { why = "stall"; break; }
      q = qn;
      out.push(q);
    }
    return { out, why };
  };
  const m = leg(-1), p = leg(1);
  return { qs: [...m.out.reverse(), [...q0], ...p.out], zero: m.out.length, why: [m.why, p.why] };
}

/** Clearance between the arm's links and the obstacle circle (negative: overlapping). */
function clearance(q) {
  const P = chain(q, L4), c = t2.obstacle;
  let best = Infinity;
  for (let i = 0; i < P.length - 1; i++) {
    const a = P[i], b = P[i + 1], ab = sub(b, a);
    const t = Math.max(0, Math.min(1, ((c[0] - a[0]) * ab[0] + (c[1] - a[1]) * ab[1]) / (ab[0] ** 2 + ab[1] ** 2)));
    best = Math.min(best, norm(sub(c, add(a, ab, t))));
  }
  return best - OBST_R;
}

function secondaryZ(q) {
  if (t2.mode === 1) return limitGrad(q, LIM4).map((g) => -t2.k * g);
  // obstacle: climb the clearance, steeply when close
  // climb the clearance: full strength within 3 cm, fading out by 10 cm
  const h = 1e-5, c0 = clearance(q);
  const g = q.map((_, i) => {
    const qp = [...q], qm = [...q];
    qp[i] += h; qm[i] -= h;
    return (clearance(qp) - clearance(qm)) / (2 * h);
  });
  return g; // step2 projects it and sets the step length
}

function step2() {
  const J = jac(t2.q, L4);
  const e = sub(t2.target, fk(t2.q, L4));
  const z = secondaryZ(t2.q);
  let Nz = mulNV(nullProj(J), z);
  if (t2.mode === 2) {
    // obstacle: a fixed-length step along the projected gradient, full strength within 3 cm, none beyond 10 cm
    const f = Math.min(1, Math.max(0, (0.1 - clearance(t2.q)) / 0.07)), n = norm(Nz);
    Nz = n < 1e-9 ? Nz.map(() => 0) : Nz.map((v) => (t2.k * 0.004 * f * v) / n);
  }
  const dq = mulMV(pinv2(J).P, e);
  t2.q = correct(t2.q.map((v, i) => v + dq[i] + Nz[i]), t2.target, L4, 1);
  t2.last = { z, Nz };
}

function refresh2() {
  const J = jac(t2.q, L4);
  const N = nullProj(J);
  const tipErr = norm(sub(t2.target, fk(t2.q, L4)));
  panel.querySelector("#N2").innerHTML = `<div class="eq"><span>N = I − J<sup>+</sup>J =</span>${matrix(N, { decimals: 2 })}</div>` +
    eq(`trace N = ${num(sum(N.map((r, i) => r[i])), 2)} (null space of dimension 4 − 2)`);
  panel.querySelector("#lb2").innerHTML = limitBars(t2.q, LIM4);
  const extra = t2.mode === 0
    ? `<span class="hd">joint 1 swept</span><span>${t2.path ? num(toDeg(t2.path.qs[t2.path.qs.length - 1][0] - t2.path.qs[0][0]), 0) : 0}°</span><span></span>`
    : t2.mode === 1
      ? `<span class="hd">limit cost H</span><span>${num(limitCost(t2.q, LIM4), 4)}</span><span></span>`
      : `<span class="hd">clearance</span><span class="${clearance(t2.q) < 0 ? "bad" : "ok"}">${num(1000 * clearance(t2.q), 0)} mm</span><span></span>`;
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">tip moved</span><span>${tipErr < 1e-6 ? tipErr.toExponential(1) : num(1000 * tipErr, 2) + " mm"}</span><span>${tipErr < 1e-6 ? "m" : ""}</span>
      ${extra}
    </div>`;
  const n = panel.querySelector("#n2");
  if (t2.mode === 0) {
    const ends = t2.path ? [t2.path.qs[0], t2.path.qs[t2.path.qs.length - 1]] : [];
    const end = !t2.path ? -1 : t2.idx === 0 ? 0 : t2.idx === t2.path.qs.length - 1 ? 1 : -1;
    const why = end >= 0 ? t2.path.why[end] : null;
    n.className = why === "limit" ? "note warn" : "note";
    n.innerHTML = why === "limit"
      ? `<b>End of the self-motion:</b> one more step would push a joint past its limit. Joint 1 can sweep ${num(toDeg(ends[1][0] - ends[0][0]), 0)}° in all with the tip fixed.`
      : why === "stall"
        ? "<b>Joint 1 can't turn any further</b> with the tip fixed: the outer links have lined up, and the self-motion driven by joint 1 dies away."
        : "Slide to move along the null space: joint 1 turns and the other three compensate, so the tip doesn't move. Each step is N z, then a Newton correction.";
  } else if (t2.mode === 1) {
    n.className = "note";
    n.innerHTML = "Each frame: Δq = J<sup>+</sup>e + N z, z = −k ∇H. The tip holds while the joints drift towards the middle of their ranges. Drag the target, or press <b>Bring to a limit</b>.";
  } else {
    n.className = clearance(t2.q) < 0 ? "note warn" : "note";
    n.innerHTML = clearance(t2.q) < 0
      ? "<b>Touching.</b> The null space can't always clear the obstacle: with the tip pinned, only two of four joint directions are free."
      : "Drag the grey obstacle into the arm. The null-space term swings the elbows away; the tip never moves.";
  }
}

function buildTab2() {
  if (!t2.target) t2.target = fk(t2.q, L4);
  stopLoop();
  panel.innerHTML = `
    <h2>Secondary task</h2>
    <div id="m2"></div>
    <div id="c2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <div id="lb2"></div>
    <div id="N2"></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#m2"), ["self-motion", "avoid limits", "avoid obstacle"], t2.mode, (i) => { t2.mode = i; buildTab2(); });
  const c2 = panel.querySelector("#c2"), b2 = panel.querySelector("#b2");
  stage.handles = [];
  stage.addHandle({
    get: () => t2.target,
    set: (p) => {
      // keep the target inside the reach, then follow it with damped steps
      const R = sum(L4) - 0.005, r = norm(p);
      t2.target = r > R ? [(p[0] * R) / r, (p[1] * R) / r] : p;
      for (let k = 0; k < 30; k++) {
        const dq = dls(jac(t2.q, L4), sub(t2.target, fk(t2.q, L4)), 0.02);
        t2.q = t2.q.map((v, i) => v + dq[i]);
      }
      t2.q = correct(t2.q, t2.target, L4, 3);
      if (t2.mode === 0) t2.path = null;
      refresh2();
      stage.draw();
    },
    onEnd: () => { if (t2.mode === 0) buildTab2(); },
    color: GREEN,
  });
  if (t2.mode === 0) {
    setPath();
    t2.slide = slider(c2, { label: "self-motion", min: 0, max: t2.path.qs.length - 1, step: 1, value: t2.path.zero, decimals: 0, onInput: (v) => { t2.idx = v; t2.q = [...t2.path.qs[v]]; refresh2(); stage.draw(); } });
    button(b2, "Sweep", () => {
      const n = t2.path.qs.length;
      let k = 0;
      startLoop(() => {
        const i = Math.round((n - 1) * (0.5 - 0.5 * Math.cos((k++ / 240) * 2 * Math.PI)));
        t2.idx = i; t2.q = [...t2.path.qs[i]]; t2.slide.set(i);
        if (k % 3 === 0) refresh2();
        stage.draw();
        if (k > 240) stopLoop();
      });
    }, { primary: true });
  } else {
    slider(c2, { label: "k", min: 0, max: 6, step: 0.1, value: t2.k, decimals: 1, onInput: (v) => { t2.k = v; } });
    if (t2.mode === 1) {
      button(b2, "Bring to a limit", () => {
        // climb the limit cost in the null space until some joint is within 5 % of its limit
        let q = [...t2.q];
        for (let k = 0; k < 2000; k++) {
          if (q.some((v, i) => Math.abs(v) > 0.95 * LIM4[i][1])) break;
          const J = jac(q, L4);
          const Nz = mulNV(nullProj(J), limitGrad(q, LIM4).map((g) => 3 * g));
          q = correct(q.map((v, i) => v + Nz[i]), t2.target, L4, 1);
        }
        t2.q = q;
      }, { primary: true });
    } else {
      stage.addHandle({ get: () => t2.obstacle, set: (p) => { t2.obstacle = p; }, color: GREY, radius: 10 });
      button(b2, "Reset arm", () => { t2.q = [10, 30, 30, 30].map(deg); t2.target = fk(t2.q, L4); }, { primary: true });
    }
    let f = 0;
    startLoop(() => { step2(); stage.draw(); if (f++ % 4 === 0) refresh2(); });
  }
  caption.innerHTML = "<b>Null space</b>: four joints, two tip coordinates, two spare directions. N = I − J⁺J moves the joints without moving the tip.";
  hint.textContent = t2.mode === 2 ? "Drag the target or the obstacle" : "Drag the target · slide along the null space";
  refresh2();
}

function setPath() {
  t2.path = selfMotionPath(t2.q);
  t2.idx = t2.path.zero;
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.75, 0.95, -0.55, 0.95);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L4);
  baseGlyph(s, [0, 0]);
  if (t2.mode === 0 && t2.path) {
    const Q = t2.path.qs;
    for (let i = 0; i < Q.length; i += Math.max(1, Math.round(Q.length / 14))) drawArm(s, chain(Q[i], L4), BLUE, { alpha: 0.12, w: 3 });
    [1, 2, 3].forEach((j) => s.poly(Q.map((q) => chain(q, L4)[j]), { stroke: ORANGE, width: 1, closed: false, alpha: 0.6 }));
  }
  if (t2.mode === 2) {
    circle(s, t2.obstacle, OBST_R, { fill: clearance(t2.q) < 0 ? "rgba(209,36,47,.3)" : "rgba(154,162,173,.35)", stroke: GREY, width: 1.5 });
  }
  limitWedges(s, t2.q, L4, LIM4);
  drawArm(s, chain(t2.q, L4), INK2);
  if (t2.mode !== 0 && t2.last) {
    // the null-space motion of each joint position, exaggerated
    const P = chain(t2.q, L4), P2 = chain(t2.q.map((v, i) => v + 40 * t2.last.Nz[i]), L4);
    P.forEach((p, i) => { if (i > 0 && i < 4 && norm(sub(P2[i], p)) > 0.004) s.arrow(p, P2[i], { color: PURPLE, width: 1.5, head: 6 }); });
  }
  s.text(t2.target, "tip held here", { color: GREEN, offset: [12, -14], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 3: joint limits, four ways

const Q0_3 = [10, 30, 30, 30].map(deg);
const t3 = { target: [-0.35, 0.15], sel: 3, res: null, k: 0, fit: true };
const METHODS3 = [
  { key: "ignore", name: "Ignore (Newton)", color: PURPLE },
  { key: "clamp", name: "Clamp", color: ORANGE },
  { key: "push", name: "Null-space push", color: GREEN },
  { key: "lock", name: "Lock + push", color: BLUE },
];

/** IK on the 4R arm under LIM4. Mirrors exercises 7 and 8. */
function solve3(target, method, maxIter = 500) {
  let q = method === "ignore" ? [...Q0_3] : Q0_3.map((v, i) => Math.min(LIM4[i][1], Math.max(LIM4[i][0], v)));
  const path = [[...q]];
  const lo = LIM4.map((l) => l[0]), hi = LIM4.map((l) => l[1]);
  for (let it = 0; it < maxIter; it++) {
    let e = sub(target, fk(q, L4));
    const ne = norm(e);
    if (ne < 1e-8) return { q, ok: true, steps: it, path };
    const J = jac(q, L4);
    if (method === "ignore") {
      const dq = mulMV(pinv2(J).P, e);
      q = q.map((v, i) => v + dq[i]);
    } else {
      if (ne > 0.05) e = [(e[0] * 0.05) / ne, (e[1] * 0.05) / ne];
      if (method === "clamp") {
        const dq = dls(J, e, 0.01);
        q = q.map((v, i) => Math.min(hi[i], Math.max(lo[i], v + dq[i])));
      } else {
        const z = limitGrad(q, LIM4).map((g) => -0.5 * g);
        if (method === "push") {
          const dq = dls(J, e, 0.01), Nz = mulNV(nullProj(J), z);
          q = q.map((v, i) => v + dq[i] + Nz[i]);
        } else {
          const fixed = [false, false, false, false];
          const dq = [0, 0, 0, 0];
          for (let rep = 0; rep < 4; rep++) {
            const free = [0, 1, 2, 3].filter((i) => !fixed[i]);
            if (!free.length) break;
            const Jf = [free.map((i) => J[0][i]), free.map((i) => J[1][i])];
            const done = [0, 1].map((r) => sum([0, 1, 2, 3].filter((i) => fixed[i]).map((i) => J[r][i] * dq[i])));
            const ef = [e[0] - done[0], e[1] - done[1]];
            const d = dls(Jf, ef, 0.01), Nz = mulNV(nullProj(Jf), free.map((i) => z[i]));
            free.forEach((i, j) => { dq[i] = d[j] + Nz[j]; });
            const over = free.filter((i) => q[i] + dq[i] > hi[i] + 1e-12 || q[i] + dq[i] < lo[i] - 1e-12);
            if (!over.length) break;
            over.forEach((i) => { dq[i] = Math.min(hi[i], Math.max(lo[i], q[i] + dq[i])) - q[i]; fixed[i] = true; });
          }
          q = q.map((v, i) => Math.min(hi[i], Math.max(lo[i], v + dq[i])));
        }
      }
    }
    if (it < 300) path.push([...q]);
  }
  return { q, ok: norm(sub(target, fk(q, L4))) < 1e-8, steps: maxIter, path };
}

function solveAll3() {
  t3.res = METHODS3.map((m) => {
    const r = solve3(t3.target, m.key);
    if (m.key === "ignore") r.q = r.q.map(wrap);
    r.inside = within(r.q, LIM4);
    r.margin = Math.min(...r.q.map((v, i) => Math.min(v - LIM4[i][0], LIM4[i][1] - v)));
    return r;
  });
  t3.k = t3.res[t3.sel].path.length - 1;
}

function refresh3() {
  const rows = METHODS3.map((m, i) => {
    const r = t3.res[i];
    return `<tr data-i="${i}" class="${i === t3.sel ? "sel" : ""}"><td style="color:${m.color}">${m.name}</td>
      <td class="${r.ok ? "yes" : "no"}">${r.ok ? "yes" : "no"}</td>
      <td class="${r.inside ? "yes" : "no"}">${r.inside ? "yes" : "no"}</td>
      <td>${r.ok ? r.steps : "—"}</td>
      <td class="${r.margin < 0 ? "no" : ""}">${num(toDeg(r.margin), 1)}°</td></tr>`;
  }).join("");
  panel.querySelector("#tb3").innerHTML = `<table class="cmp"><tr><th>method</th><th>reached</th><th>in limits</th><th>steps</th><th>margin</th></tr>${rows}</table>`;
  panel.querySelectorAll("#tb3 tr[data-i]").forEach((tr) => tr.addEventListener("click", () => { t3.sel = +tr.dataset.i; t3.k = t3.res[t3.sel].path.length - 1; refresh3(); stage.draw(); }));
  const r = t3.res[t3.sel];
  const qk = r.path[Math.min(t3.k, r.path.length - 1)];
  panel.querySelector("#lb3").innerHTML = limitBars(t3.k >= r.path.length - 1 ? r.q : qk, LIM4);
  const n = panel.querySelector("#n3");
  const m = METHODS3[t3.sel].key;
  const txt = {
    ignore: r.inside ? "Newton happened to stay within the limits here. Try a target behind the shoulder." : "Newton reaches the target, but only by bending past a limit: an answer the arm can't use.",
    clamp: r.ok ? "Clamping worked here." : "Clamped joints spoil the step for the others: the arm is pressed against a limit, short of the target.",
    push: r.inside ? "The push kept every joint inside here, but it is only a preference." : "A soft constraint: the push lowers the violation but can't forbid it.",
    lock: r.ok ? "Joints that would overshoot are locked at their limit and the rest re-solve; the push keeps the free joints centred." : "Even locking is local: from this start the arm jams. Try another start or target.",
  }[m];
  n.className = r.ok && r.inside ? "note good" : "note warn";
  n.innerHTML = txt;
}

function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Same target, four methods</h2>
    <div id="tb3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="lb3"></div>
    <p class="note" id="n3"></p>
    <p class="small">Start (10°, 30°, 30°, 30°); limits ±150° for joint 1 and ±100° for the others. Margin: the closest any joint ends to its limit (negative: past it). Click a row to show that method.</p>`;
  const b3 = panel.querySelector("#b3");
  button(b3, "Replay", () => {
    const P = t3.res[t3.sel].path;
    let f = 0;
    startLoop(() => {
      t3.k = Math.min(P.length - 1, Math.floor(f++ / Math.max(1, Math.round(120 / P.length))));
      stage.draw();
      if (f % 4 === 0) refresh3();
      if (t3.k >= P.length - 1) { stopLoop(); refresh3(); }
    });
  }, { primary: true });
  button(b3, "Behind the shoulder", () => { t3.target = [-0.35, 0.15]; solveAll3(); refresh3(); stage.draw(); });
  button(b3, "Clamp stalls", () => { t3.target = [-0.45, -0.45]; solveAll3(); refresh3(); stage.draw(); });
  stage.handles = [];
  stage.addHandle({
    get: () => t3.target,
    set: (p) => { stopLoop(); const R = sum(L4) - 0.002, r = norm(p); t3.target = r > R ? [(p[0] * R) / r, (p[1] * R) / r] : p; solveAll3(); refresh3(); },
    color: GREEN,
  });
  caption.innerHTML = "<b>Joint limits</b>: ignore them, clamp, push away in the null space, or lock joints at their limits and re-solve. Drag the target.";
  hint.textContent = "Drag the target · click a row";
  if (!t3.res) solveAll3();
  refresh3();
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.95, 0.95, -0.6, 0.95);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L4);
  baseGlyph(s, [0, 0]);
  drawArm(s, chain(Q0_3, L4), GREY, { alpha: 0.35, w: 3, dash: [4, 4] });
  METHODS3.forEach((m, i) => { if (i !== t3.sel) drawArm(s, chain(t3.res[i].q, L4), m.color, { alpha: 0.22, w: 3 }); });
  const r = t3.res[t3.sel];
  const q = t3.k >= r.path.length - 1 ? r.q : r.path[t3.k];
  limitWedges(s, q, L4, LIM4);
  drawArm(s, chain(q, L4), METHODS3[t3.sel].color);
  s.text(t3.target, "target", { color: GREEN, offset: [12, -14], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
  s.text(chain(Q0_3, L4)[4], "start", { color: GREY, offset: [8, 10], font: "11px system-ui, sans-serif" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Damping", "Null space", "Joint limits"], (i) => {
  stopLoop();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#null": 1, "#limits": 2 }[location.hash] ?? 0);
reportHeight();
