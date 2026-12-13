// Statics Lab: Lesson 4.3
//   Tab 1  "Force → torque"  drag the force at the tip of a 2- or 3-link arm: τ = Jᵀ F, each joint's moment arm,
//                             and the polygon of every force the torque limits allow
//   Tab 2  "Gravity"          a vertical arm with heavy links and a payload: holding torques against the limits
//   Tab 3  "Stiffness"        springy joints: the tip deflects, not always along the push; the compliance ellipse

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 400, center: [0.2, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const JOINT_COLORS = [BLUE, ORANGE, GREEN];
const G = 9.81;
let tab = 0;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const norm = (v) => Math.hypot(...v);
const dir = (t) => [Math.cos(t), Math.sin(t)];
const perp = (r) => [-r[1], r[0]]; // ẑ × r
const sum = (v) => v.reduce((a, b) => a + b, 0);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// ------------------------------------------------------------------ planar kinematics
function chain(q, L) {
  let a = 0, p = [0, 0];
  const pts = [p];
  q.forEach((qi, i) => { a += qi; p = add(p, dir(a), L[i]); pts.push(p); });
  return pts;
}

/** Columns of the 2 × n position Jacobian at the tip: ẑ × (tip − joint i). τ_i = column_i · F. */
function jacCols(q, L) {
  const P = chain(q, L), tip = P[q.length];
  return q.map((_, i) => perp(sub(tip, P[i])));
}

/** Eigen-decomposition of a symmetric 2 × 2 [[a, b], [b, c]]: values (largest first) and the first axis. */
function eig2(a, b, c) {
  const m = (a + c) / 2, r = Math.hypot((a - c) / 2, b);
  return { l: [m + r, m - r], u: dir(0.5 * Math.atan2(2 * b, a - c)) };
}

/** The polygon of tip forces with |column_i · F| ≤ limit_i for every joint (clipped to ±box). */
function forcePolygon(cols, lim, box = 400) {
  let poly = [[-box, -box], [box, -box], [box, box], [-box, box]];
  const clip = (pts, n, c) => {
    // keep n · F ≤ c
    const out = [];
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      const fa = dot(n, a) - c, fb = dot(n, b) - c;
      if (fa <= 0) out.push(a);
      if (fa * fb < 0) out.push(add(a, sub(b, a), fa / (fa - fb)));
    }
    return out;
  };
  cols.forEach((col, i) => {
    poly = clip(poly, col, lim[i]);
    poly = clip(poly, [-col[0], -col[1]], lim[i]);
  });
  return poly;
}

/** Largest force along the unit vector d within the limits: min_i limit_i / |column_i · d|. */
function maxForce(cols, lim, d) {
  let best = Infinity;
  cols.forEach((col, i) => { const t = Math.abs(dot(col, d)); if (t > 1e-9) best = Math.min(best, lim[i] / t); });
  return best;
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

function circle(s, c, r, { stroke = GREY, dash = null, width = 1 } = {}) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(c);
  ctx.save();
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

function ellipsePts(c, u, a, b, n = 72) {
  const v = perp(u);
  return Array.from({ length: n }, (_, k) => {
    const t = (2 * Math.PI * k) / n;
    return add(add(c, u, a * Math.cos(t)), v, b * Math.sin(t));
  });
}

function fitView(s, x0, x1, y0, y1, frac = 0.88) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}

/** Torque bars: each joint at ±1.6 × its own limit full scale, red ticks at the limit, red bar when over it. */
function torqueBars(tau, lim) {
  return `<div class="bars">${tau.map((t, i) => {
    const full = 1.6 * lim[i];
    const f = clamp(t / full, -1, 1), left = f >= 0 ? 50 : 50 + 50 * f, width = 50 * Math.abs(f);
    const over = Math.abs(t) > lim[i] + 1e-9, lp = (50 * lim[i]) / full;
    return `<span>τ<sub>${i + 1}</sub></span><span class="rail"><i></i><u style="left:${50 + lp}%"></u><u style="left:${50 - lp}%"></u><b class="${over ? "over" : ""}" style="left:${left}%;width:${width}%"></b></span><span class="v ${over ? "no" : ""}">${num(t, 2)} / ${num(lim[i], 0)} N·m</span>`;
  }).join("")}</div>`;
}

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

/** A handle at the head of the force arrow drawn from the tip, FSC metres per newton. */
function forceHandle(st, L, FSC, fmax, after) {
  stage.addHandle({
    get: () => add(chain(st.q, L())[st.q.length], st.F, FSC),
    set: (p) => {
      let F = sub(p, chain(st.q, L())[st.q.length]).map((x) => x / FSC);
      const m = norm(F);
      if (m > fmax) F = F.map((x) => (x * fmax) / m);
      st.F = F;
      after();
    },
    color: RED, radius: 8,
  });
}

function forceArrow(s, tip, F, FSC, label) {
  if (norm(F) < 1e-6) return;
  s.arrow(tip, add(tip, F, FSC), { color: RED, width: 3, head: 12 });
  s.text(add(tip, F, FSC), label, { color: RED, offset: [8, -10], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.85)" });
}

// ==========================================================================
// Tab 1: from a tip force to joint torques

const ARMS1 = { 2: [0.35, 0.3], 3: [0.4, 0.3, 0.2] };
const LIMS1 = { 2: [8, 4], 3: [10, 6, 3] };
const FSC = 0.01; // metres of arrow per newton
const t1 = { n: 2, q: [15, 55].map(deg), F: [0, -15], poly: true, fit: true };
const L1 = () => ARMS1[t1.n];

function refresh1() {
  const L = L1(), lim = LIMS1[t1.n];
  const cols = jacCols(t1.q, L);
  const tau = cols.map((c) => dot(c, t1.F));
  const Fm = norm(t1.F);
  const fmax = Fm > 1e-6 ? maxForce(cols, lim, t1.F.map((x) => x / Fm)) : NaN;
  panel.querySelector("#tb1").innerHTML = torqueBars(tau, lim);
  panel.querySelector("#st1").innerHTML = `
    <div class="stats">
      <span class="hd">tip force F</span><span>${num(Fm, 1)} N</span><span>(${num(t1.F[0], 1)}, ${num(t1.F[1], 1)})</span>
      <span class="hd">most along this line</span><span class="${Fm > fmax ? "bad" : "ok"}">${Number.isFinite(fmax) ? `${num(fmax, 1)} N` : "unlimited"}</span><span>torque limits</span>
    </div>`;
  const n = panel.querySelector("#n1");
  const idle = tau.map((t, i) => (Math.abs(t) < 0.02 * Fm * L[i] ? i + 1 : 0)).filter(Boolean);
  if (Fm > fmax + 1e-9) {
    n.className = "note warn";
    n.innerHTML = `<b>Too much.</b> A joint is over its limit (red bar): the arm can push at most ${num(fmax, 1)} N in this direction. The red polygon is every force it can make here.`;
  } else if (idle.length) {
    n.className = "note good";
    n.innerHTML = `The force's line of action passes (almost) through joint ${idle.join(" and ")}: zero moment arm, zero torque. The links carry the load as tension or compression.`;
  } else {
    n.className = "note";
    n.innerHTML = "Each joint's torque is the force times its <b>moment arm</b>, the perpendicular distance (dashed) from the joint to the force's line: τ<sub>i</sub> = (ẑ × r<sub>i</sub>) · F, column i of J dotted with F. That's τ = Jᵀ F.";
  }
  stage.draw();
}

function buildTab1() {
  panel.innerHTML = `
    <h2>Push with the tip</h2>
    <div id="arm1"></div>
    <div id="pg1"></div>
    <div class="btn-row" id="b1"></div>
    <h2>Joint torques</h2>
    <div id="tb1"></div>
    <div id="st1"></div>
    <p class="note" id="n1"></p>
    <div class="key"><span><i style="background:${RED}"></i>tip force</span><span><i style="background:${BLUE}"></i>moment arm of joint 1</span><span><i style="background:${ORANGE}"></i>joint 2</span>${t1.n === 3 ? `<span><i style="background:${GREEN}"></i>joint 3</span>` : ""}</div>`;
  segmented(panel.querySelector("#arm1"), ["2 links", "3 links"], t1.n - 2, (i) => {
    t1.n = i + 2;
    t1.q = t1.n === 2 ? [15, 55].map(deg) : [10, 60, -40].map(deg);
    buildTab1();
  });
  segmented(panel.querySelector("#pg1"), ["force polygon", "no polygon"], t1.poly ? 0 : 1, (i) => { t1.poly = i === 0; refresh1(); });
  const b1 = panel.querySelector("#b1");
  button(b1, "Push down", () => { t1.F = [0, -15]; refresh1(); });
  button(b1, "Along the arm", () => {
    const tip = chain(t1.q, L1())[t1.n];
    t1.F = tip.map((x) => (-15 * x) / norm(tip));
    refresh1();
  });
  button(b1, "Stretch out", () => { t1.q = t1.q.map((x, i) => (i === 0 ? x : 0.004)); refresh1(); });
  stage.handles = [];
  armHandles(t1, L1, BLUE, refresh1);
  forceHandle(t1, L1, FSC, 60, refresh1);
  caption.innerHTML = "<b>Force → torque</b>: the motors' torques make the tip push. Drag the red arrowhead to set the force, and the blue rings to pose the arm.";
  hint.textContent = "Drag the force or the arm · scroll to zoom";
  refresh1();
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.7, 1.1, -0.6, 0.95);
  }
  const L = L1(), lim = LIMS1[t1.n];
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L);
  baseGlyph(s, [0, 0]);
  const P = chain(t1.q, L), tip = P[t1.n], cols = jacCols(t1.q, L);
  if (t1.poly) {
    const poly = forcePolygon(cols, lim).map((f) => add(tip, f, FSC));
    s.poly(poly, { stroke: null, fill: RED, alpha: 0.08 });
    s.poly(poly, { stroke: RED, width: 1.2, alpha: 0.6, dash: [5, 4] });
  }
  drawArm(s, P);
  const Fm = norm(t1.F);
  if (Fm > 1e-6) {
    const u = t1.F.map((x) => x / Fm);
    s.line(add(tip, u, -2), add(tip, u, 2), { color: RED, width: 1, alpha: 0.35 });
    P.slice(0, t1.n).forEach((Pi, i) => {
      const foot = add(tip, u, dot(sub(Pi, tip), u));
      s.line(Pi, foot, { color: JOINT_COLORS[i], width: 2, dash: [4, 3] });
      s.dot(foot, { r: 2.5, color: JOINT_COLORS[i] });
    });
  }
  forceArrow(s, tip, t1.F, FSC, `F = ${num(Fm, 1)} N`);
}

// ==========================================================================
// Tab 2: holding the arm up against gravity

const L2 = [0.4, 0.3, 0.2], M2 = [2.5, 1.5, 0.6], LIM2 = [40, 18, 6];
const t2 = { q: [30, -50, -70].map(deg), payload: 1.0, fit: true };

/** Holding torques (motors push up): τ_i = Σ_{k ≥ i} (c_k − P_i)_x · m_k g, plus the payload at the tip. */
function holding2(q, payload) {
  const P = chain(q, L2);
  const coms = [0, 1, 2].map((k) => add(P[k], sub(P[k + 1], P[k]), 0.5));
  const arm = [0, 1, 2].map((i) => sum([0, 1, 2].filter((k) => k >= i).map((k) => (coms[k][0] - P[i][0]) * M2[k] * G)));
  const unit = [0, 1, 2].map((i) => (P[3][0] - P[i][0]) * G); // per kg of payload
  return { tau: arm.map((t, i) => t + payload * unit[i]), arm, unit, coms, P };
}

function capacity2(q) {
  const { arm, unit } = holding2(q, 0);
  let best = Infinity;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(arm[i]) > LIM2[i]) return 0;
    if (Math.abs(unit[i]) > 1e-9) best = Math.min(best, Math.max((LIM2[i] - arm[i]) / unit[i], (-LIM2[i] - arm[i]) / unit[i]));
  }
  return best;
}

function refresh2() {
  const h = holding2(t2.q, t2.payload), cap = capacity2(t2.q);
  panel.querySelector("#tb2").innerHTML = torqueBars(h.tau, LIM2);
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">from the arm itself</span><span style="grid-column: span 2">${h.arm.map((t) => num(t, 1)).join(", ")} N·m</span>
      <span class="hd">per kg of payload</span><span style="grid-column: span 2">${h.unit.map((t) => num(t, 2)).join(", ")} N·m</span>
      <span class="hd">most it can hold here</span><span class="${t2.payload > cap ? "bad" : "ok"}">${Number.isFinite(cap) ? `${num(cap, 2)} kg` : "unlimited"}</span><span>reach ${num(Math.abs(h.P[3][0]), 2)} m</span>
    </div>`;
  const n = panel.querySelector("#n2");
  if (t2.payload > cap) {
    n.className = "note warn";
    n.innerHTML = `<b>Over a limit.</b> Here the arm can hold at most ${num(cap, 2)} kg. Bring the load closer to the shoulder: every torque is weight × <i>horizontal</i> distance.`;
  } else {
    n.className = "note";
    n.innerHTML = "Each weight pulls straight down, so joint i only feels the <b>horizontal</b> distance of every weight beyond it: τ<sub>i</sub> = Σ m g (x<sub>c</sub> − x<sub>i</sub>). Stretch the arm out flat and the shoulder works hardest; hold it straight up and it rests.";
  }
  stage.draw();
}

function buildTab2() {
  panel.innerHTML = `
    <h2>Hold it up</h2>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <h2>Holding torques</h2>
    <div id="tb2"></div>
    <div id="st2"></div>
    <p class="note" id="n2"></p>
    <div class="key"><span>links 0.4, 0.3, 0.2 m · 2.5, 1.5, 0.6 kg</span></div>`;
  slider(panel.querySelector("#sl2"), { label: "payload", min: 0, max: 6, step: 0.1, value: t2.payload, unit: " kg", decimals: 1, color: ORANGE, onInput: (v) => { t2.payload = v; refresh2(); } });
  const b2 = panel.querySelector("#b2");
  button(b2, "Flat out", () => { t2.q = [0, 0, 0]; refresh2(); });
  button(b2, "Straight up", () => { t2.q = [deg(90), 0, 0]; refresh2(); });
  button(b2, "Tucked in", () => { t2.q = [60, -110, -40].map(deg); refresh2(); });
  stage.handles = [];
  armHandles(t2, () => L2, BLUE, refresh2);
  caption.innerHTML = "<b>Gravity</b>: an arm in a vertical plane holds its own links and a payload still. Drag the blue rings and watch the torque each motor needs.";
  hint.textContent = "Drag the arm · set the payload";
  refresh2();
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.95, 0.95, -0.55, 0.95);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  baseGlyph(s, [0, 0]);
  const h = holding2(t2.q, t2.payload), P = h.P;
  drawArm(s, P);
  const WS = 0.012; // metres of arrow per newton of weight
  h.coms.forEach((c, k) => {
    s.dot(c, { r: 3.5, color: PURPLE });
    s.arrow(c, add(c, [0, -M2[k] * G * WS]), { color: PURPLE, width: 2, head: 8 });
  });
  if (t2.payload > 0) {
    const tip = P[3], [x, y] = s.toScreen(tip), ctx = s.ctx, sz = 8 + 3 * Math.sqrt(t2.payload);
    ctx.save(); ctx.fillStyle = ORANGE; ctx.fillRect(x - sz, y, 2 * sz, 1.5 * sz); ctx.restore();
    s.arrow(add(tip, [0, -0.04]), add(tip, [0, -0.04 - t2.payload * G * WS]), { color: ORANGE, width: 2.5, head: 9 });
  }
  // horizontal distances from the shoulder
  s.line([P[3][0], 0], [0, 0], { color: GREY, width: 1, dash: [3, 3] });
  s.text([P[3][0] / 2, 0], `${num(Math.abs(P[3][0]), 2)} m`, { color: GREY, offset: [0, 10], align: "center", font: "11px system-ui, sans-serif" });
}

// ==========================================================================
// Tab 3: springy joints

const L3 = [0.4, 0.3, 0.2];
const t3 = { q: [20, 60, -50].map(deg), F: [0, -20], k: [8000, 5000, 2500], X: 30, fit: true };

function deflect3() {
  const cols = jacCols(t3.q, L3);
  const tau = cols.map((c) => dot(c, t3.F));
  const dq = tau.map((t, i) => t / t3.k[i]);
  const dx = cols.reduce((a, c, i) => add(a, c, dq[i]), [0, 0]);
  // compliance C = J K⁻¹ Jᵀ (2 × 2)
  let a = 0, b = 0, c = 0;
  cols.forEach(([x, y], i) => { a += (x * x) / t3.k[i]; b += (x * y) / t3.k[i]; c += (y * y) / t3.k[i]; });
  return { cols, tau, dq, dx, C: [a, b, c], e: eig2(a, b, c) };
}

function refresh3() {
  const d = deflect3();
  const Fm = norm(t3.F), u = Fm > 1e-9 ? t3.F.map((x) => x / Fm) : [1, 0];
  const along = dot(d.dx, u), across = dot(d.dx, perp(u));
  const kd = Fm > 1e-9 ? Fm / along : NaN;
  const ang = Fm > 1e-9 && norm(d.dx) > 1e-12 ? toDeg(Math.acos(clamp(dot(d.dx, u) / norm(d.dx), -1, 1))) : 0;
  const kStr = (l) => (l > 1e-4 * d.e.l[0] ? `${num(1e-3 / l, 1)}` : "∞");
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd">push F</span><span>${num(Fm, 1)} N</span><span></span>
      <span class="hd">tip moves</span><span>${num(1000 * norm(d.dx), 2)} mm</span><span>${num(ang, 0)}° off F</span>
      <span class="hd">along / across F</span><span>${num(1000 * along, 2)} mm</span><span>${num(1000 * across, 2)} mm</span>
      <span class="hd">stiffness along F</span><span>${Number.isFinite(kd) ? num(kd / 1000, 2) : "–"} N/mm</span><span></span>
      <span class="hd">softest, stiffest</span><span>${kStr(d.e.l[0])} N/mm</span><span>${kStr(d.e.l[1])} N/mm</span>
    </div>`;
  const n = panel.querySelector("#n3");
  if (ang > 25) {
    n.className = "note warn";
    n.innerHTML = `<b>The tip doesn't move the way you push.</b> It slides ${num(ang, 0)}° off to the side, towards the long axis of the compliance ellipse, where the arm is softest. A machining robot pushed sideways by its cutter drifts off its path exactly like this.`;
  } else {
    n.className = "note";
    n.innerHTML = "Each joint twists by τ<sub>i</sub>/k<sub>i</sub>, and the tip moves by Δx = J Δq = <b>J K⁻¹ Jᵀ F = C F</b>. The ellipse shows where a 20 N push in every direction would send the tip (×" + t3.X + "). Stretch the arm out and the stiffness along it becomes infinite.";
  }
  stage.draw();
}

function buildTab3() {
  panel.innerHTML = `
    <h2>Joint stiffness (N·m/rad)</h2>
    <div id="sl3"></div>
    <div id="x3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note" id="n3"></p>
    <div class="key"><span><i style="background:${INK2}"></i>arm unloaded</span><span><i style="background:${RED}"></i>deflected (exaggerated)</span><span><i style="background:${PURPLE}"></i>compliance ellipse</span></div>`;
  const sl = panel.querySelector("#sl3");
  t3.k.forEach((k, i) => slider(sl, { label: `k<sub>${i + 1}</sub>`, min: 500, max: 30000, step: 100, value: k, unit: "", decimals: 0, color: JOINT_COLORS[i], onInput: (v) => { t3.k[i] = v; refresh3(); } }));
  segmented(panel.querySelector("#x3"), ["true size", "×30", "×100"], [1, 30, 100].indexOf(t3.X), (i) => { t3.X = [1, 30, 100][i]; refresh3(); });
  const b3 = panel.querySelector("#b3");
  button(b3, "Push down", () => { t3.F = [0, -20]; refresh3(); });
  button(b3, "Push sideways", () => { t3.F = [20, 0]; refresh3(); });
  button(b3, "Stretch out", () => { t3.q = [deg(-10), 0.004, 0.004]; refresh3(); });
  stage.handles = [];
  armHandles(t3, () => L3, BLUE, refresh3);
  forceHandle(t3, () => L3, FSC, 60, refresh3);
  caption.innerHTML = "<b>Stiffness</b>: every joint is a torsion spring (gearboxes and shafts twist). Drag the red push and watch the tip give way, magnified.";
  hint.textContent = "Drag the push or the arm · set the springs";
  refresh3();
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.7, 1.1, -0.6, 0.95);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L3);
  baseGlyph(s, [0, 0]);
  const P = chain(t3.q, L3), tip = P[3];
  const d = deflect3();
  // the compliance ellipse: tip deflection for a 20 N push in any direction, exaggerated
  const sc = 20 * t3.X;
  const pts = ellipsePts(tip, d.e.u, sc * Math.max(d.e.l[0], 0), sc * Math.max(d.e.l[1], 0));
  s.poly(pts, { stroke: null, fill: PURPLE, alpha: 0.1 });
  s.poly(pts, { stroke: PURPLE, width: 1.6 });
  drawArm(s, P, INK2, { alpha: 0.35 });
  const Pd = chain(t3.q.map((x, i) => x + t3.X * d.dq[i]), L3);
  drawArm(s, Pd, RED, { w: 4 });
  if (norm(d.dx) > 1e-9) s.arrow(tip, add(tip, d.dx, t3.X), { color: PURPLE, width: 2, head: 8 });
  forceArrow(s, tip, t3.F, FSC, `F = ${num(norm(t3.F), 1)} N`);
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Force → torque", "Gravity", "Stiffness"], (i) => {
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#gravity": 1, "#stiffness": 2 }[location.hash] ?? 0);
reportHeight();
