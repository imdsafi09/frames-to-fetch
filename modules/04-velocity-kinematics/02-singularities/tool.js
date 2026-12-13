// Singularity Lab: Lesson 4.2
//   Tab 1  "Ellipse"               drag a 2- or 3-link arm: the velocity ellipse squashes flat near a singularity,
//                                  the force ellipse stretches; w, σ and κ; a sweep of the elbow angle
//   Tab 2  "Workspace map"         the whole workspace coloured by manipulability or 1/κ, for any link ratio
//   Tab 3  "Through a singularity" a straight line past the base: joint speeds ∝ 1/offset, exact IK vs damping

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 400, center: [0.2, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
let tab = 0;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => Math.hypot(...v);
const dir = (t) => [Math.cos(t), Math.sin(t)];
const perp = (r) => [-r[1], r[0]]; // ẑ × r
const sum = (v) => v.reduce((a, b) => a + b, 0);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const fmtK = (k) => (Number.isFinite(k) && k < 1e6 ? num(k, k < 10 ? 2 : 0) : "∞");

// ------------------------------------------------------------------ animation loop
let loopId = null;
function startLoop(fn) {
  stopLoop();
  let last = performance.now();
  const tick = (now) => { const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now; fn(dt); loopId = requestAnimationFrame(tick); };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
  if (loopId !== null) cancelAnimationFrame(loopId);
  loopId = null;
}

// ------------------------------------------------------------------ planar kinematics
function chain(q, L) {
  let a = 0, p = [0, 0];
  const pts = [p];
  q.forEach((qi, i) => { a += qi; p = add(p, dir(a), L[i]); pts.push(p); });
  return pts;
}

/** 2 × n position Jacobian at the tip: column i = ẑ × (tip − joint i). Returned as columns. */
function jacCols(q, L) {
  const P = chain(q, L), tip = P[q.length];
  return q.map((_, i) => perp(sub(tip, P[i])));
}

/** SVD of a 2 × n matrix given by columns, via the eigen-decomposition of J Jᵀ. */
function svd2(cols) {
  let a = 0, b = 0, c = 0;
  cols.forEach(([x, y]) => { a += x * x; b += x * y; c += y * y; });
  const m = (a + c) / 2, r = Math.hypot((a - c) / 2, b);
  const l1 = m + r, l2 = Math.max(0, m - r);
  const phi = 0.5 * Math.atan2(2 * b, a - c);
  const s1 = Math.sqrt(l1), s2 = Math.sqrt(l2);
  return { s: [s1, s2], u1: dir(phi), u2: dir(phi + Math.PI / 2), w: s1 * s2, kappa: s2 > 1e-9 ? s1 / s2 : Infinity, A: [[a, b], [b, c]] };
}

/** Damped least squares, 2 × n: Jᵀ (J Jᵀ + λ² I)⁻¹ V. */
function dls(cols, V, lam) {
  const { A } = svd2(cols);
  const a = A[0][0] + lam * lam, b = A[0][1], c = A[1][1] + lam * lam;
  const det = a * c - b * b;
  const y = [(c * V[0] - b * V[1]) / det, (a * V[1] - b * V[0]) / det];
  return cols.map(([x, z]) => x * y[0] + z * y[1]);
}

// ------------------------------------------------------------------ drawing helpers
function bar(s, a, b, color, w, alpha = 1) {
  const ctx = s.ctx;
  const [ax, ay] = s.toScreen(a), [bx, by] = s.toScreen(b);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = w;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.stroke();
  ctx.restore();
}

function drawArm(s, pts, color = INK2, { alpha = 1, w = 7 } = {}) {
  for (let i = 0; i + 1 < pts.length; i++) bar(s, pts[i], pts[i + 1], color, w, alpha);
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

function circle(s, c, r, { stroke = GREY, dash = null, width = 1, alpha = 1 } = {}) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(c);
  ctx.save();
  ctx.globalAlpha = alpha;
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0, r * s.scale), 0, 2 * Math.PI);
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.stroke();
  ctx.restore();
}

function reach(s, L) {
  const R = sum(L);
  circle(s, [0, 0], R, { dash: [5, 5] });
  const r = Math.max(0, 2 * Math.max(...L) - R);
  if (r > 0.003) circle(s, [0, 0], r, { dash: [5, 5] });
}

/** Ellipse centred at c with semi-axes a along u and b along ẑ × u. */
function ellipsePts(c, u, a, b, n = 72) {
  const v = perp(u);
  return Array.from({ length: n }, (_, k) => {
    const t = (2 * Math.PI * k) / n;
    return add(add(c, u, a * Math.cos(t)), v, b * Math.sin(t));
  });
}

function drawEllipse(s, c, u, a, b, color, label) {
  const pts = ellipsePts(c, u, a, b);
  s.poly(pts, { stroke: null, fill: color, alpha: 0.13 });
  s.poly(pts, { stroke: color, width: 2 });
  s.line(add(c, u, -a), add(c, u, a), { color, width: 1, alpha: 0.6 });
  s.line(add(c, perp(u), -b), add(c, perp(u), b), { color, width: 1, alpha: 0.6 });
  if (label) s.text(add(c, u, a), label, { color, offset: [6, -10], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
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

/** A small line chart. series: [{xs, ys, color}]; y can be logarithmic. */
function chart(cv, { xmin, xmax, ymin, ymax, log = false, series, hlines = [], marker = null, title = "", yticks = [], xlabel = "" }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 38, B = xlabel ? 16 : 8, T = 16;
  const f = (y) => (log ? Math.log10(Math.max(y, ymin)) : y);
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(f(y), f(ymin), f(ymax)) - f(ymin)) / (f(ymax) - f(ymin))) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  for (const [v, lab] of yticks) {
    ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(lab, Lm - 3, Y(v) + 3);
  }
  for (const { y, color, label } of hlines) {
    ctx.strokeStyle = color; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(Lm, Y(y)); ctx.lineTo(w - 8, Y(y)); ctx.stroke(); ctx.setLineDash([]);
    if (label) { ctx.fillStyle = color; ctx.textAlign = "right"; ctx.fillText(label, w - 10, Y(y) - 3); }
  }
  for (const { xs, ys, color } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = 1.7; ctx.beginPath();
    let pen = false;
    xs.forEach((x, i) => {
      if (!Number.isFinite(ys[i])) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
  }
  if (marker !== null) {
    ctx.strokeStyle = INK2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(marker), T); ctx.lineTo(X(marker), h - B); ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

/** A perceptually ordered colour ramp (dark blue → teal → yellow) for 0 … 1. */
const RAMP = [[0.0, [38, 30, 92]], [0.25, [43, 87, 151]], [0.5, [33, 145, 140]], [0.75, [94, 201, 98]], [1.0, [240, 225, 60]]];
function ramp(t) {
  t = clamp(t, 0, 1);
  for (let i = 1; i < RAMP.length; i++) {
    if (t <= RAMP[i][0]) {
      const [t0, c0] = RAMP[i - 1], [t1, c1] = RAMP[i];
      const f = (t - t0) / (t1 - t0);
      return `rgb(${c0.map((c, k) => Math.round(c + f * (c1[k] - c))).join(",")})`;
    }
  }
  return `rgb(${RAMP[RAMP.length - 1][1].join(",")})`;
}
const rampCss = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map(ramp).join(", ")})`;

function armHandles(st, L, color = BLUE, after = () => {}) {
  for (let i = 0; i < st.q.length; i++) {
    stage.addHandle({
      get: () => chain(st.q, L())[i + 1],
      set: (p) => {
        const P = chain(st.q, L());
        const before = sum(st.q.slice(0, i));
        st.q[i] = wrap(Math.atan2(p[1] - P[i][1], p[0] - P[i][0]) - before);
        after();
      },
      color, radius: 7, ring: true,
    });
  }
}

// ==========================================================================
// Tab 1: the velocity and force ellipses

const ARMS1 = { 2: [0.35, 0.3], 3: [0.4, 0.3, 0.2] };
const VS = 0.35; // velocity ellipse: where the tip goes in 0.35 s for |q̇| = 1 rad/s
const FS = 0.035; // force ellipse: metres drawn per N of tip force for |τ| = 1 N·m
const t1 = { n: 2, q: [-40, 60].map(deg), mode: 0, fit: true };
const L1 = () => ARMS1[t1.n];

/** Sweep the elbow (joint 2) with the other joints fixed: w and 1/κ. */
function sweep1() {
  const xs = [], w = [], ik = [];
  for (let a = -180; a <= 180; a += 1) {
    const q = [...t1.q];
    q[1] = deg(a);
    const e = svd2(jacCols(q, L1()));
    xs.push(a); w.push(e.w); ik.push(1 / e.kappa);
  }
  const wmax = Math.max(...w);
  return { xs, w: w.map((x) => x / wmax), ik, wmax };
}

function setElbow(target) {
  // the 2-link sweep is symmetric in ±θ₂: keep the current elbow side; with 3 links take the angle as found
  const sg = t1.q[1] < 0 ? -1 : 1;
  t1.q[1] = deg(t1.n === 2 ? sg * Math.abs(target) : target);
  refresh1();
}

function refresh1() {
  const L = L1();
  const e = svd2(jacCols(t1.q, L));
  const sw = sweep1();
  const near = e.kappa > 8;
  panel.querySelector("#st1").innerHTML = `
    <div class="stats">
      <span class="hd">σ₁, σ₂</span><span>${num(e.s[0], 3)}, ${num(e.s[1], 3)}</span><span>m/s per rad/s</span>
      <span class="hd">manipulability w</span><span>${num(e.w, 4)}</span><span>${num((100 * e.w) / sw.wmax, 0)}% of best</span>
      <span class="hd">condition κ</span><span class="${near ? "bad" : "ok"}">${fmtK(e.kappa)}</span><span>1 = round</span>
      <span class="hd">elbow θ₂</span><span>${num(toDeg(t1.q[1]), 1)}°</span><span>${t1.n === 2 ? `det J = ${num(L[0] * L[1] * Math.sin(t1.q[1]), 4)}` : ""}</span>
    </div>`;
  chart(panel.querySelector("#ch1"), {
    xmin: -180, xmax: 180, ymin: 0, ymax: 1.05,
    series: [{ xs: sw.xs, ys: sw.w, color: BLUE }, { xs: sw.xs, ys: sw.ik, color: ORANGE }],
    yticks: [[0, "0"], [0.5, "0.5"], [1, "1"]],
    marker: toDeg(t1.q[1]), title: "sweeping the elbow θ₂, other joints fixed", xlabel: "θ₂ (°)",
  });
  const n = panel.querySelector("#n1");
  if (e.s[1] < 1e-3) {
    n.className = "note warn";
    n.innerHTML = `<b>Singular.</b> The velocity ellipse is a line: no joint rates move the tip along the red dashed direction. The force ellipse is infinitely long the same way: the links carry a push along it with no torque at all.`;
  } else if (near) {
    n.className = "note warn";
    n.innerHTML = `<b>Near a singularity</b> (κ = ${fmtK(e.kappa)}). The tip moves ${fmtK(e.kappa)}× more easily along the long axis than along the short one, and pushes ${fmtK(e.kappa)}× harder along the short one. A tip speed of 0.1 m/s along the red dashed direction needs ${num(toDeg(0.1 / e.s[1]), 0)}°/s at the joints.`;
  } else {
    n.className = "note";
    n.innerHTML = t1.mode === 1
      ? "The <b>force ellipse</b>: every tip force that needs joint torques of size 1 N·m. Same axes as the velocity ellipse, reciprocal lengths: the arm pushes hardest where it moves slowest."
      : "The <b>velocity ellipse</b>: every tip velocity J q̇ for joint rates of size |q̇| = 1 rad/s. Its half-axes are the singular values σ₁, σ₂. Drag the arm towards straight or folded and watch it squash.";
  }
  stage.draw();
}

function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Arm and ellipse</h2>
    <div id="arm1"></div>
    <div id="md1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1"></canvas>
    <div class="key"><span><i style="background:${BLUE}"></i>w / w<sub>max</sub> (volume)</span><span><i style="background:${ORANGE}"></i>1/κ (roundness)</span></div>
    <p class="note" id="n1"></p>`;
  segmented(panel.querySelector("#arm1"), ["2 links", "3 links"], t1.n - 2, (i) => {
    t1.n = i + 2;
    t1.q = t1.n === 2 ? [-40, 60].map(deg) : [-20, 70, 50].map(deg);
    buildTab1();
  });
  segmented(panel.querySelector("#md1"), ["velocity", "force", "both"], t1.mode, (i) => { t1.mode = i; refresh1(); });
  const b1 = panel.querySelector("#b1");
  button(b1, "Stretch out", () => setElbow(t1.n === 2 ? 2 : (t1.q[1] < 0 ? -2 : 2)));
  button(b1, "Largest w", () => { const s = sweep1(); setElbow(s.xs[s.w.indexOf(Math.max(...s.w))]); });
  button(b1, "Roundest", () => { const s = sweep1(); setElbow(s.xs[s.ik.indexOf(Math.max(...s.ik))]); });
  stage.handles = [];
  armHandles(t1, L1, BLUE, refresh1);
  caption.innerHTML = "<b>Ellipse</b>: the SVD of J. Blue: tip velocities for unit joint speed. Orange: tip forces for unit joint torque. Drag the blue rings.";
  hint.textContent = "Drag the arm · scroll to zoom";
  refresh1();
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.75, 1.05, -0.75, 0.85);
  }
  const L = L1();
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L);
  baseGlyph(s, [0, 0]);
  const P = chain(t1.q, L), tip = P[t1.n];
  drawArm(s, P);
  const e = svd2(jacCols(t1.q, L));
  if (t1.mode !== 0) {
    const big = 3;
    const a = e.s[1] > 1e-9 ? Math.min(big, FS / e.s[1]) : big, b = Math.min(big, FS / e.s[0]);
    drawEllipse(s, tip, e.u2, a, b, ORANGE, t1.mode === 1 ? "force" : null);
  }
  if (t1.mode !== 1) drawEllipse(s, tip, e.u1, VS * e.s[0], Math.max(VS * e.s[1], 0.0005), BLUE, "velocity");
  if (e.kappa > 8) {
    s.line(add(tip, e.u2, -0.22), add(tip, e.u2, 0.22), { color: RED, width: 1.6, dash: [6, 4] });
    s.text(add(tip, e.u2, 0.22), "weak / lost", { color: RED, offset: [6, 0], font: "11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
  }
}

// ==========================================================================
// Tab 2: a map of the workspace

const REACH = 0.65;
const t2 = { ratio: 0.3 / 0.35, measure: 0, target: [0.42, 0.25], elbow: 1, fit: true };
const lengths2 = () => { const l1 = REACH / (1 + t2.ratio); return [l1, REACH - l1]; };

/** Everything about the 2R arm depends only on the distance r of the tip from the base. */
function profile2(r) {
  const [l1, l2] = lengths2();
  const c2 = clamp((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1);
  const th2 = Math.acos(c2);
  const e = svd2(jacCols([0, th2], [l1, l2]));
  return { th2, w: e.w, ik: 1 / e.kappa, kappa: e.kappa, wmax: l1 * l2 };
}

function bestRound2() {
  const [l1, l2] = lengths2();
  let best = { ik: -1 };
  for (let k = 1; k < 1800; k++) {
    const th2 = (Math.PI * k) / 1800;
    const e = svd2(jacCols([0, th2], [l1, l2]));
    if (1 / e.kappa > best.ik) best = { ik: 1 / e.kappa, kappa: e.kappa, th2, r: Math.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * Math.cos(th2)) };
  }
  return best;
}

function ik2(p) {
  const [l1, l2] = lengths2();
  const r = norm(p);
  const c2 = clamp((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1);
  const th2 = t2.elbow * Math.acos(c2);
  return [Math.atan2(p[1], p[0]) - Math.atan2(l2 * Math.sin(th2), l1 + l2 * Math.cos(th2)), th2];
}

function clampTarget() {
  const [l1, l2] = lengths2();
  const r = norm(t2.target), lo = Math.abs(l1 - l2) + 1e-4, hi = l1 + l2 - 1e-4;
  const rr = clamp(r, lo, hi);
  t2.target = r > 1e-9 ? t2.target.map((x) => (x * rr) / r) : [rr, 0];
}

function refresh2() {
  clampTarget();
  const [l1, l2] = lengths2();
  const r = norm(t2.target), pr = profile2(r), best = bestRound2();
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">links l₁, l₂</span><span>${num(l1, 3)}, ${num(l2, 3)} m</span><span></span>
      <span class="hd">tip distance r</span><span>${num(r, 3)} m</span><span>θ₂ = ${num(toDeg(pr.th2), 1)}°</span>
      <span class="hd">w here</span><span>${num(pr.w, 4)}</span><span>${num((100 * pr.w) / pr.wmax, 0)}% of best</span>
      <span class="hd">κ here</span><span class="${pr.kappa > 8 ? "bad" : "ok"}">${fmtK(pr.kappa)}</span><span></span>
      <span class="hd">largest w</span><span>r = ${num(Math.hypot(l1, l2), 3)} m</span><span>θ₂ = 90°</span>
      <span class="hd">roundest</span><span>r = ${num(best.r, 3)} m, κ = ${num(best.kappa, 3)}</span><span>θ₂ = ${num(toDeg(best.th2), 1)}°</span>
    </div>`;
  const n = panel.querySelector("#n2");
  if (best.kappa < 1.01) {
    n.className = "note good";
    n.innerHTML = `<b>Isotropic.</b> With l₁ = √2 l₂ the arm has a ring where κ = 1: there the tip moves and pushes equally well in every direction, a perfectly round ellipse.`;
  } else {
    n.className = "note";
    n.innerHTML = `Every measure depends only on the distance from the base, so the map is rings. Both edges of the workspace are singular (dark). The blue dashed ring has the largest ellipse <b>area</b>, the orange one the <b>roundest</b> ellipse; they don't coincide. Try the ratio l₂/l₁ = 0.71.`;
  }
  stage.draw();
}

function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Workspace</h2>
    <div id="ms2"></div>
    <div class="ramp" style="background:${rampCss}"></div>
    <div class="ramp-lab"><span>0 (singular)</span><span id="rl2"></span></div>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note" id="n2"></p>`;
  const rl = () => { panel.querySelector("#rl2").textContent = t2.measure === 0 ? "1 = largest w" : "1 = round"; };
  segmented(panel.querySelector("#ms2"), ["manipulability w / w_max", "roundness 1/κ"], t2.measure, (i) => { t2.measure = i; rl(); refresh2(); });
  rl();
  const ratioSl = slider(panel.querySelector("#sl2"), { label: "l₂ / l₁", min: 0.3, max: 1.6, step: 0.01, value: t2.ratio, decimals: 2, onInput: (v) => { t2.ratio = v; refresh2(); } });
  const b2 = panel.querySelector("#b2");
  button(b2, "Equal links", () => { t2.ratio = 1; ratioSl.set(1); refresh2(); });
  button(b2, "Isotropic", () => { t2.ratio = Math.SQRT1_2; ratioSl.set(Math.SQRT1_2); const b = bestRound2(); t2.target = [b.r * Math.cos(0.6), b.r * Math.sin(0.6)]; refresh2(); });
  button(b2, "Flip elbow", () => { t2.elbow *= -1; refresh2(); });
  stage.handles = [];
  stage.addHandle({ get: () => t2.target, set: (p) => { t2.target = p; refresh2(); }, color: BLUE, radius: 8, ring: true });
  caption.innerHTML = "<b>Workspace map</b>: the two-link arm's workspace coloured by how well it can move there. Drag the tip; change the link ratio (total reach fixed at 0.65 m).";
  hint.textContent = "Drag the tip · change l₂/l₁";
  refresh2();
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.72, 0.72, -0.72, 0.72);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  const [l1, l2] = lengths2();
  const lo = Math.abs(l1 - l2), hi = l1 + l2, N = 140, ctx = s.ctx, [cx, cy] = s.toScreen([0, 0]);
  const dr = (hi - lo) / N;
  ctx.save();
  for (let k = 0; k < N; k++) {
    const r = lo + (k + 0.5) * dr, pr = profile2(r);
    ctx.strokeStyle = ramp(t2.measure === 0 ? pr.w / pr.wmax : pr.ik);
    ctx.lineWidth = dr * s.scale + 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, r * s.scale, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.restore();
  circle(s, [0, 0], hi, { stroke: INK2 });
  if (lo > 0.003) circle(s, [0, 0], lo, { stroke: INK2 });
  const best = bestRound2();
  for (const [r, c, dash] of [[Math.hypot(l1, l2), BLUE, [8, 5]], [best.r, "#c2410c", [3, 4]]]) {
    circle(s, [0, 0], r, { stroke: "white", width: 4.5, alpha: 0.85 });
    circle(s, [0, 0], r, { stroke: c, dash, width: 2.2 });
  }
  baseGlyph(s, [0, 0]);
  const q = ik2(t2.target), P = chain(q, [l1, l2]);
  drawArm(s, P, "white", { w: 6 });
  drawArm(s, P, INK2, { w: 3 });
  const e = svd2(jacCols(q, [l1, l2]));
  drawEllipse(s, P[2], e.u1, VS * e.s[0], Math.max(VS * e.s[1], 0.0005), "#ffffff");
  s.text([0, -hi - 0.04], "dashed: largest w (blue), roundest (orange)", { color: INK2, align: "center", font: "11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 3: a straight line past the base

const L3 = [0.3, 0.3];
const HALF = 0.3, DT = 0.002, MOTOR = 180, EPS = 0.15, LAM = 0.15, KP = 10;
const t3 = { d: 0.04, v: 0.2, method: 0, t: 0, play: true, fit: true, run: null };

function desired3(t, T) {
  const s = clamp(t / T, 0, 1), a = (3 * s * s - 2 * s * s * s) * 2 - 1; // −1 … 1, smooth
  const ad = ((6 * s - 6 * s * s) * 2) / T;
  return { p: [a * HALF, t3.d], v: [ad * HALF, 0] };
}

function exactIK3(p, prev) {
  const [l1, l2] = L3;
  const r2 = p[0] * p[0] + p[1] * p[1];
  const th2 = Math.acos(clamp((r2 - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1));
  let th1 = Math.atan2(p[1], p[0]) - Math.atan2(l2 * Math.sin(th2), l1 + l2 * Math.cos(th2));
  if (prev) th1 = prev[0] + wrap(th1 - prev[0]);
  return [th1, th2];
}

/** Simulate the whole pass once for the current settings. */
function simulate3() {
  const T = (1.5 * 2 * HALF) / t3.v; // smooth profile: peak speed = v
  const steps = Math.round(T / DT);
  const ts = [], q1d = [], q2d = [], err = [], tips = [], Q = [];
  let q = exactIK3(desired3(0, T).p, null);
  for (let k = 0; k <= steps; k++) {
    const t = k * DT, des = desired3(t, T);
    let qn;
    if (t3.method === 0) {
      qn = exactIK3(desired3(t + DT, T).p, q);
    } else {
      const cols = jacCols(q, L3), tip = chain(q, L3)[2];
      const e = svd2(cols);
      const lam = e.s[1] >= EPS ? 0 : LAM * Math.sqrt(1 - (e.s[1] / EPS) ** 2);
      const V = add(des.v, sub(des.p, tip), KP);
      const qd = dls(cols, V, lam);
      qn = q.map((x, i) => x + qd[i] * DT);
    }
    const tip = chain(q, L3)[2];
    ts.push(t); Q.push(q); tips.push(tip);
    q1d.push(Math.abs(toDeg((qn[0] - q[0]) / DT))); q2d.push(Math.abs(toDeg((qn[1] - q[1]) / DT)));
    err.push(norm(sub(tip, des.p)));
    q = qn;
  }
  const peak1 = Math.max(...q1d), peak2 = Math.max(...q2d);
  const flipped = Math.sign(Math.sin(Q[0][1])) !== Math.sign(Math.sin(Q[Q.length - 1][1]));
  t3.run = { T, ts, q1d, q2d, err, tips, Q, peak1, peak2, maxErr: Math.max(...err), flipped };
  t3.t = Math.min(t3.t, T);
}

function refresh3() {
  const r = t3.run;
  const pred = t3.d > 1e-9 ? toDeg(t3.v / t3.d) : Infinity;
  const big = (x) => (x > 2e4 ? "a jump" : `${num(x, 0)}°/s`);
  const peak = Math.max(r.peak1, r.peak2);
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd">offset d</span><span>${num(1000 * t3.d, 0)} mm</span><span>v/d = ${Number.isFinite(pred) ? `${num(pred, 0)}°/s` : "∞"}</span>
      <span class="hd">peak q̇₁, q̇₂</span><span class="${r.peak1 > MOTOR ? "bad" : "ok"}">${big(r.peak1)}</span><span class="${r.peak2 > MOTOR ? "bad" : "ok"}">${big(r.peak2)}</span>
      <span class="hd">under ${MOTOR}°/s?</span><span>${peak > 2e4 ? "impossible" : peak > MOTOR ? `slow ${num(peak / MOTOR, 1)}×` : "fine as is"}</span><span>${peak > MOTOR && peak <= 2e4 ? `${num((r.T * peak) / MOTOR, 1)} s vs ${num(r.T, 1)} s` : ""}</span>
      <span class="hd">off the line</span><span class="${r.maxErr > 0.002 ? "bad" : "ok"}">${num(1000 * r.maxErr, 1)} mm</span><span>max</span>
    </div>`;
  chart(panel.querySelector("#ch3"), {
    xmin: 0, xmax: r.T, ymin: 1, ymax: 1e4, log: true,
    series: [{ xs: r.ts, ys: r.q1d, color: BLUE }, { xs: r.ts, ys: r.q2d, color: ORANGE }],
    yticks: [[1, "1"], [10, "10"], [100, "100"], [1000, "1000"], [10000, "10⁴"]],
    hlines: [{ y: MOTOR, color: RED, label: `motor limit ${MOTOR}°/s` }],
    marker: t3.t, title: "joint speeds (°/s, log scale)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n3");
  if (t3.method === 0 && t3.d < 0.001) {
    n.className = "note warn";
    n.innerHTML = "<b>Straight through the singularity.</b> At the base the folded arm can point any way, and the exact solution swings joint 1 by 180° in a single instant. No motor can do that.";
  } else if (t3.method === 0) {
    n.className = r.peak1 > MOTOR ? "note warn" : "note";
    n.innerHTML = `Passing the base at ${num(1000 * t3.d, 0)} mm, the folded arm must swing round the base at <b>q̇₁ ≈ v/d = ${num(pred, 0)}°/s</b> (blue peak). Halve the offset and the speed doubles. Try the damped solution.`;
  } else {
    n.className = "note";
    n.innerHTML = `<b>Adaptive damping</b> switches on when σ<sub>min</sub> &lt; ${EPS}: the fastest joint now peaks at ${num(Math.max(r.peak1, r.peak2), 0)}°/s, and the tip leaves the line by up to <b>${num(1000 * r.maxErr, 1)} mm</b> (the grey trail), then returns to it.` +
      (r.flipped ? " Here the arm didn't swing round the base at all: it straightened through the folded pose onto the other elbow branch." : "");
  }
}

function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>The move</h2>
    <div id="md3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3"></canvas>
    <div class="key"><span><i style="background:${BLUE}"></i>|q̇₁| shoulder</span><span><i style="background:${ORANGE}"></i>|q̇₂| elbow</span><span><i style="background:${RED}"></i>motor limit</span></div>
    <p class="note" id="n3"></p>`;
  const redo = () => { simulate3(); refresh3(); stage.draw(); };
  segmented(panel.querySelector("#md3"), ["exact IK", "adaptive DLS"], t3.method, (i) => { t3.method = i; redo(); });
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "d", min: 0, max: 150, step: 1, value: 1000 * t3.d, unit: " mm", decimals: 0, onInput: (v) => { t3.d = v / 1000; redo(); } });
  slider(sl, { label: "v", min: 50, max: 400, step: 10, value: 1000 * t3.v, unit: " mm/s", decimals: 0, onInput: (v) => { t3.v = v / 1000; t3.t = 0; redo(); } });
  const b3 = panel.querySelector("#b3");
  const playBtn = button(b3, t3.play ? "Pause" : "Play", () => {
    t3.play = !t3.play;
    playBtn.textContent = t3.play ? "Pause" : "Play";
    if (t3.play) play3(); else stopLoop();
  }, { primary: true });
  button(b3, "Restart", () => { t3.t = 0; refresh3(); stage.draw(); });
  stage.handles = [];
  caption.innerHTML = "<b>Through a singularity</b>: the tip follows a straight line past the base, where the folded arm is singular. The shoulder's speed grows like 1/offset.";
  hint.textContent = "Set the offset · Play";
  simulate3();
  refresh3();
  if (t3.play) play3();
}

function play3() {
  let f = 0, hold = 0;
  startLoop((dt) => {
    const r = t3.run;
    if (t3.t >= r.T) {
      hold += dt;
      if (hold > 1) { hold = 0; t3.t = 0; }
    } else t3.t = Math.min(r.T, t3.t + dt);
    if (f++ % 4 === 0) refresh3();
    stage.draw();
  });
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.62, 0.62, -0.42, 0.62);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L3);
  const r = t3.run;
  s.line([-HALF, t3.d], [HALF, t3.d], { color: GREEN, width: 2, dash: [8, 5] });
  if (t3.d > 0.002) {
    circle(s, [0, 0], t3.d, { stroke: PURPLE, dash: [3, 3] });
    s.line([0, 0], [0, t3.d], { color: PURPLE, width: 1 });
    s.text([0, t3.d / 2], "d", { color: PURPLE, offset: [6, 0], font: "600 12px system-ui, sans-serif" });
  }
  baseGlyph(s, [0, 0]);
  const k = Math.min(r.ts.length - 1, Math.round(t3.t / DT));
  s.poly(r.tips.slice(0, k + 1), { stroke: GREY, width: 2, closed: false });
  const P = chain(r.Q[k], L3);
  drawArm(s, P);
  s.dot(desired3(t3.t, r.T).p, { r: 4, color: GREEN });
  const e = svd2(jacCols(r.Q[k], L3));
  drawEllipse(s, P[2], e.u1, VS * e.s[0], Math.max(VS * e.s[1], 0.0005), BLUE);
  s.text([0, -0.33], `shoulder now ${num(r.q1d[k], 0)}°/s · elbow ${num(r.q2d[k], 0)}°/s`, { color: INK2, align: "center", font: "12px system-ui, sans-serif", bg: "rgba(255,255,255,.85)" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Ellipse", "Workspace map", "Through a singularity"], (i) => {
  stopLoop();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#map": 1, "#line": 2 }[location.hash] ?? 0);
reportHeight();
