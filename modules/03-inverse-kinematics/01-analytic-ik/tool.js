// IK Lab: Lesson 3.1
//   Tab 1  "Two solutions"         drag the target; both elbows, the law-of-cosines triangle, the unreachable region
//   Tab 2  "Tracking a line"       a straight-line move by IK at every step; joint speeds blow up near the edge
//   Tab 3  "Wrist & orientation"   a 3R arm with a required heading: the wrist point, the dexterous workspace

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 400, center: [0.2, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const BRANCH = [BLUE, ORANGE]; // elbow down (θ2 > 0), elbow up (θ2 < 0)
const BRANCH_NAME = ["elbow down", "elbow up"];
const LIM = [deg(130), deg(145)]; // the SCARA's joint limits (θ1, θ2)
const VLIM = [300, 400]; // its joint speed limits, °/s
const eq = (...parts) => `<div class="eq"><span>${parts.join("")}</span></div>`;
let cancelAnim = () => {};
let tab = 0;

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const dir = (t) => [Math.cos(t), Math.sin(t)];
const lerp = (a, b, s) => [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])];
const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];

// ------------------------------------------------------------------ kinematics
/** Closed-form IK of the 2R arm; sign = +1 gives θ2 ≥ 0. null if out of reach. */
function ik2(p, l1, l2, sign) {
  const c2 = (p[0] * p[0] + p[1] * p[1] - l1 * l1 - l2 * l2) / (2 * l1 * l2);
  if (c2 > 1 + 1e-9 || c2 < -1 - 1e-9) return null;
  const c = Math.max(-1, Math.min(1, c2));
  const s = sign * Math.sqrt(1 - c * c);
  return [wrap(Math.atan2(p[1], p[0]) - Math.atan2(l2 * s, l1 + l2 * c)), Math.atan2(s, c)];
}

/** Joint positions of a planar chain with relative angles: base, then the end of each link. */
function chain(q, L) {
  let a = 0, p = [0, 0];
  const pts = [p];
  q.forEach((qi, i) => {
    a += qi;
    p = add(p, dir(a), L[i]);
    pts.push(p);
  });
  return pts;
}

const legal = (q) => Math.abs(q[0]) <= LIM[0] + 1e-9 && Math.abs(q[1]) <= LIM[1] + 1e-9;
const foldRadius = (l1, l2) => Math.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * Math.cos(LIM[1]));
const unwrapTo = (a, ref) => a + 2 * Math.PI * Math.round((ref - a) / (2 * Math.PI));

// ------------------------------------------------------------------ drawing helpers
function bar(s, a, b, color = INK2, w = 7, alpha = 1, dash = null) {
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
  pts.slice(0, -1).forEach((p) => s.dot(p, { r: 4.5, color: "white", stroke: color, alpha }));
  s.dot(pts[pts.length - 1], { r: 4, color, alpha });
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

function circle(s, c, r, { fill = null, stroke = null, width = 1, dash = null, alpha = 1 } = {}) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(c);
  ctx.save();
  ctx.globalAlpha = alpha;
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0, r * s.scale), 0, 2 * Math.PI);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  ctx.restore();
}

/** Fill a ring rIn ≤ r ≤ rOut around the origin (rOut = Infinity: everything outside rIn). */
function ring(s, rIn, rOut, fill) {
  const ctx = s.ctx;
  const [cx, cy] = s.toScreen([0, 0]);
  ctx.save();
  ctx.fillStyle = fill;
  ctx.beginPath();
  if (rOut === Infinity) ctx.rect(0, 0, s.w, s.h);
  else ctx.arc(cx, cy, rOut * s.scale, 0, 2 * Math.PI);
  if (rIn > 0) {
    ctx.moveTo(cx + rIn * s.scale, cy);
    ctx.arc(cx, cy, rIn * s.scale, 0, 2 * Math.PI);
  }
  ctx.fill("evenodd");
  ctx.restore();
}

/** The reachable annulus of a 2R arm: everything outside it shaded red. */
function workspace(s, l1, l2, { shade = true } = {}) {
  const R = l1 + l2, r = Math.abs(l1 - l2);
  if (shade) {
    ring(s, R, Infinity, "rgba(209,36,47,.07)");
    if (r > 0) circle(s, [0, 0], r, { fill: "rgba(209,36,47,.07)" });
  }
  circle(s, [0, 0], R, { stroke: GREY, dash: [5, 5] });
  if (r > 0.003) circle(s, [0, 0], r, { stroke: GREY, dash: [5, 5] });
}

/** Joint limits: the elbow-fold disc (wrist can't enter) and joint 1's forbidden sector. */
function limitsOverlay(s, l1, l2) {
  const rf = foldRadius(l1, l2);
  circle(s, [0, 0], rf, { fill: "rgba(217,130,43,.13)", stroke: ORANGE, dash: [3, 4] });
  const ctx = s.ctx;
  const [cx, cy] = s.toScreen([0, 0]);
  ctx.save();
  ctx.fillStyle = "rgba(217,130,43,.08)";
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, l1 * s.scale, -LIM[0], LIM[0], true);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  for (const a of [LIM[0], -LIM[0]]) s.line([0, 0], add([0, 0], dir(a), l1), { color: ORANGE, width: 1, dash: [3, 4] });
}

function fitView(s, x0, x1, y0, y1, frac = 0.88) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}

/** A small chart: series may contain NaN (gaps); limits are dashed horizontal lines. */
function chart(cv, { xmax, ymax, series, limits = [], bands = [], cursor = null, ylabel = "", xlabel = "" }) {
  const ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr;
  cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const Lm = 8, B = 16, T = 16;
  const X = (x) => Lm + (x / xmax) * (w - Lm - 8), Y = (y) => h - B - (Math.min(y, ymax * 1.04) / ymax) * (h - B - T);
  for (const b of bands) {
    ctx.fillStyle = b.color;
    ctx.fillRect(X(b.x0), T - 4, Math.max(1, X(b.x1) - X(b.x0)), h - B - T + 4);
  }
  ctx.strokeStyle = "#c9ced6";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(Lm, Y(0));
  ctx.lineTo(w - 8, Y(0));
  ctx.stroke();
  for (const l of limits) {
    ctx.strokeStyle = l.color;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(Lm, Y(l.y));
    ctx.lineTo(w - 8, Y(l.y));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const sr of series) {
    ctx.strokeStyle = sr.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let pen = false;
    sr.xs.forEach((x, i) => {
      const y = sr.ys[i];
      if (!Number.isFinite(y)) { pen = false; return; }
      if (pen) ctx.lineTo(X(x), Y(y));
      else ctx.moveTo(X(x), Y(y));
      pen = true;
    });
    ctx.stroke();
  }
  if (cursor !== null) {
    ctx.strokeStyle = INK2;
    ctx.beginPath();
    ctx.moveTo(X(cursor), T - 4);
    ctx.lineTo(X(cursor), h - B);
    ctx.stroke();
  }
  ctx.fillStyle = "#6e7781";
  ctx.font = "10px system-ui";
  ctx.textAlign = "left";
  ctx.fillText(ylabel, Lm + 2, 10);
  ctx.textAlign = "right";
  ctx.fillText(xlabel, w - 8, h - 3);
  for (const l of limits) if (l.label) ctx.fillText(l.label, w - 10, Y(l.y) - 3);
}

// ==========================================================================
// Tab 1: two solutions

const t1 = { l1: 0.35, l2: 0.3, p: [0.42, -0.18], focus: 0, limits: false, mistake: false, fit: true };

function solve1() {
  const { l1, l2, p } = t1;
  const c2 = (p[0] ** 2 + p[1] ** 2 - l1 * l1 - l2 * l2) / (2 * l1 * l2);
  const sols = [1, -1].map((sg) => ik2(p, l1, l2, sg));
  const one = sols[0] && Math.abs(sols[0][1] - sols[1][1]) < 1e-7;
  return { c2, sols, count: !sols[0] ? 0 : one ? 1 : 2 };
}

function refresh1() {
  const { l1, l2, p } = t1;
  const { c2, sols, count } = solve1();
  const r = Math.hypot(p[0], p[1]);
  const bad = Math.abs(c2) > 1 + 1e-9;
  panel.querySelector("#lc").innerHTML =
    eq(`r = √(x² + y²) = <b>${num(r, 3)}</b> m`) +
    eq(`cos θ<sub>2</sub> = (r² − l<sub>1</sub>² − l<sub>2</sub>²) / (2 l<sub>1</sub> l<sub>2</sub>) = <b class="${bad ? "bad" : ""}" style="color:${bad ? RED : "inherit"}">${num(c2, 4)}</b>`) +
    `<p class="small">Reachable when ${num(Math.abs(l1 - l2), 2)} ≤ r ≤ ${num(l1 + l2, 2)} m, i.e. when |cos θ<sub>2</sub>| ≤ 1.</p>`;
  const cell = (q, i) => {
    if (!q) return "<span>—</span>";
    const lg = legal(q);
    return `<span style="color:${BRANCH[i]}">${num(toDeg(q[0]), 1)}°, ${num(toDeg(q[1]), 1)}°${t1.limits && !lg ? ' <b style="color:' + RED + '">✗</b>' : ""}</span>`;
  };
  panel.querySelector("#sols").innerHTML = `
    <div class="stats">
      <span class="hd"></span><span class="hd" style="color:${BLUE}">elbow down</span><span class="hd" style="color:${ORANGE}">elbow up</span>
      <span class="hd">θ<sub>1</sub>, θ<sub>2</sub></span>${cell(sols[0], 0)}${cell(sols[1], 1)}
      <span class="hd">β = γ − θ<sub>1</sub></span>${[0, 1].map((i) => `<span>${sols[i] ? num(toDeg(wrap(Math.atan2(p[1], p[0]) - sols[i][0])), 1) + "°" : "—"}</span>`).join("")}
    </div>`;
  const n = panel.querySelector("#n1");
  const nLegal = sols.filter((q) => q && legal(q)).length - (count === 1 && legal(sols[0]) ? 1 : 0);
  if (count === 0) {
    n.className = "note warn";
    n.innerHTML = r > l1 + l2
      ? `<b>No solution.</b> The target is ${num(1000 * (r - l1 - l2), 0)} mm beyond full reach: cos θ<sub>2</sub> > 1.`
      : `<b>No solution.</b> The target is inside the hole: even folded back, the tip can't come closer than ${num(Math.abs(l1 - l2), 3)} m.`;
  } else if (count === 1) {
    n.className = "note";
    n.innerHTML = "<b>One solution.</b> On the edge of the workspace the two elbows merge: the arm is straight (or folded flat). This is a singularity.";
  } else if (t1.limits && nLegal < 2) {
    n.className = "note warn";
    n.innerHTML = nLegal === 1
      ? "<b>Two solutions, one legal.</b> The other breaks a joint limit (θ<sub>1</sub> within ±130°, θ<sub>2</sub> within ±145°)."
      : "<b>Two solutions, neither legal</b> with these joint limits.";
  } else {
    n.className = "note good";
    n.innerHTML = `<b>Two solutions</b>, mirror images in the line from the shoulder to the target. θ<sub>2</sub> = ±${num(toDeg(Math.abs(sols[0][1])), 1)}°.`;
  }
  const m = panel.querySelector("#mist");
  m.hidden = !t1.mistake;
  if (t1.mistake) {
    m.innerHTML = p[0] >= 0
      ? "With x > 0, arctan(y/x) and atan2(y, x) agree. Drag the target to the left of the base."
      : `x < 0: arctan(y/x) is off by 180°. The red ghost reaches the mirror point through the base, ${num(2 * r, 2)} m from the target.`;
  }
  stage.draw();
}

function buildTab1() {
  panel.innerHTML = `
    <h2>Arm</h2>
    <div id="ls"></div>
    <h2>The elbow: law of cosines</h2>
    <div id="lc"></div>
    <h2>The two solutions</h2>
    <div id="seg1"></div>
    <div id="sols"></div>
    <p class="note" id="n1"></p>
    <div id="o1"></div>
    <p class="note warn" id="mist" hidden></p>
    <div class="key"><span><i style="background:${BLUE}"></i>elbow down (θ<sub>2</sub> > 0)</span><span><i style="background:${ORANGE}"></i>elbow up (θ<sub>2</sub> < 0)</span><span><i style="background:rgba(209,36,47,.35)"></i>out of reach</span></div>`;
  const ls = panel.querySelector("#ls");
  slider(ls, { label: "l<sub>1</sub>", min: 0.1, max: 0.6, step: 0.01, value: t1.l1, unit: " m", decimals: 2, onInput: (v) => { t1.l1 = v; refresh1(); } });
  slider(ls, { label: "l<sub>2</sub>", min: 0.1, max: 0.6, step: 0.01, value: t1.l2, unit: " m", decimals: 2, onInput: (v) => { t1.l2 = v; refresh1(); } });
  segmented(panel.querySelector("#seg1"), [`<b style="color:${BLUE}">elbow down</b>`, `<b style="color:${ORANGE}">elbow up</b>`], t1.focus, (i) => { t1.focus = i; refresh1(); });
  const o1 = panel.querySelector("#o1");
  toggle(o1, "SCARA joint limits (±130°, ±145°)", t1.limits, (v) => { t1.limits = v; refresh1(); });
  toggle(o1, "show the arctan(y/x) mistake", t1.mistake, (v) => { t1.mistake = v; refresh1(); });
  stage.handles = [];
  stage.addHandle({ get: () => t1.p, set: (p) => { t1.p = p; refresh1(); }, color: GREEN, radius: 9 });
  caption.innerHTML = "<b>Two solutions</b>: the law of cosines fixes how far the elbow bends; atan2 fixes where the shoulder points. Drag the green target.";
  hint.textContent = "Drag the target · scroll to zoom";
  refresh1();
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.7, 0.7, -0.7, 0.8);
  }
  const { l1, l2, p } = t1;
  s.grid({ minor: 0.05, major: 0.25 });
  workspace(s, l1, l2);
  if (t1.limits) limitsOverlay(s, l1, l2);
  const { sols, count } = solve1();
  const gamma = Math.atan2(p[1], p[0]);
  s.line([0, 0], p, { color: GREY, width: 1.2, dash: [4, 4] });
  baseGlyph(s, [0, 0]);
  if (count === 0) {
    // the closest the arm can get: straight (or folded) towards the target
    const r = Math.hypot(p[0], p[1]);
    const pts = r > l1 + l2 ? chain([gamma, 0], [l1, l2]) : chain([gamma + (l1 < l2 ? Math.PI : 0), Math.PI], [l1, l2]);
    drawArm(s, pts, GREY, { alpha: 0.6 });
  } else {
    const order = t1.focus === 0 ? [1, 0] : [0, 1];
    for (const i of order) {
      const q = sols[i];
      if (!q || (count === 1 && i === 1)) continue;
      const focus = i === t1.focus || count === 1;
      const ill = t1.limits && !legal(q);
      drawArm(s, chain(q, [l1, l2]), ill ? RED : BRANCH[i], { alpha: focus ? 1 : 0.45, dash: ill ? [2, 9] : null, w: focus ? 7 : 5 });
    }
    const f = count === 1 ? 0 : t1.focus;
    const q = sols[f];
    const [, e, tip] = chain(q, [l1, l2]);
    const ri = Math.min(0.09, 0.3 * Math.hypot(p[0], p[1]));
    s.angleArc([0, 0], 0, gamma, { r: ri * 0.75, color: GREY, label: "γ" });
    if (Math.abs(wrap(gamma - q[0])) > 0.02) s.angleArc([0, 0], q[0], q[0] + wrap(gamma - q[0]), { r: ri * 1.35, color: BRANCH[f], label: "β" });
    if (Math.abs(q[1]) > 0.02) {
      s.line(e, add(e, dir(q[0]), 0.08), { color: BRANCH[f], width: 1, dash: [3, 3] });
      s.angleArc(e, q[0], q[0] + q[1], { r: 0.055, color: BRANCH[f], label: "θ₂" });
    }
    const lab = (a, b, str, side) => {
      const m = lerp(a, b, 0.5), d = [b[0] - a[0], b[1] - a[1]], n = Math.hypot(...d) || 1;
      s.text(add(m, [-d[1] / n, d[0] / n], side * 0.035), str, { color: INK2, align: "center", font: "italic 12px system-ui, sans-serif" });
    };
    const side = q[1] >= 0 ? 1 : -1;
    lab([0, 0], e, "l₁", -side);
    lab(e, tip, "l₂", -side);
    lab([0, 0], p, "r", side);
  }
  if (t1.mistake && count > 0 && p[0] < 0) {
    const q = sols[count === 1 ? 0 : t1.focus];
    const beta = wrap(gamma - q[0]);
    const wrongQ = [Math.atan(p[1] / p[0]) - beta, q[1]];
    drawArm(s, chain(wrongQ, [l1, l2]), RED, { alpha: 0.6, w: 4, dash: [6, 5] });
  }
  s.text(p, count ? "target" : "target: out of reach", { color: count ? GREEN : RED, offset: [12, -14], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 2: tracking a line

const L2 = [0.35, 0.3];
const PRESETS2 = {
  "To the edge": { A: [0.5, -0.3], B: [0.5, 0.41] },
  "Past the base": { A: [0.3, -0.35], B: [-0.1, 0.3] },
  "Behind the base": { A: [-0.35, 0.4], B: [-0.35, -0.4] },
};
const N2 = 600;
const t2 = { ...PRESETS2["To the edge"], sign: 1, speed: 0.5, limits: true, movej: true, s: 0, fit: true };

function analyse2() {
  const { A, B, sign, speed } = t2;
  const len = dist(A, B);
  const Q = [];
  let prev = null;
  for (let k = 0; k <= N2; k++) {
    const q = ik2(lerp(A, B, k / N2), ...L2, sign);
    if (!q) { Q.push(null); prev = null; continue; }
    if (prev) q[0] = unwrapTo(q[0], prev[0]);
    Q.push(q);
    prev = q;
  }
  const dt = len / Math.max(speed, 1e-6) / N2;
  const rate = Q.map((q, k) => {
    const a = Q[k - 1], b = Q[k + 1];
    if (!q) return [NaN, NaN];
    if (a && b) return [0, 1].map((j) => Math.abs(toDeg(b[j] - a[j]) / (2 * dt)));
    if (b) return [0, 1].map((j) => Math.abs(toDeg(b[j] - q[j]) / dt));
    if (a) return [0, 1].map((j) => Math.abs(toDeg(q[j] - a[j]) / dt));
    return [NaN, NaN];
  });
  // status: 0 fine, 1 out of reach, 2 breaks a joint limit, 3 too fast
  const status = Q.map((q, k) => (!q ? 1 : t2.limits && !legal(q) ? 2 : rate[k][0] > VLIM[0] || rate[k][1] > VLIM[1] ? 3 : 0));
  const count = [0, 0, 0, 0];
  status.forEach((st) => count[st]++);
  const fin = (j) => Math.max(0, ...rate.map((r) => r[j]).filter(Number.isFinite));
  // the joint-space move between the same two ends, for comparison
  let jpath = null;
  if (Q[0] && Q[N2]) jpath = Array.from({ length: 121 }, (_, k) => chain(Q[0].map((v, j) => v + (k / 120) * (Q[N2][j] - v)), L2)[2]);
  return { len, Q, rate, status, count, peak: [fin(0), fin(1)], jpath, T: len / speed };
}

let r2 = null;

function refresh2() {
  r2 = analyse2();
  const { len, rate, status, count, peak, T } = r2;
  const xs = rate.map((_, k) => (k / N2) * len);
  const ymax = Math.max(500, Math.min(2000, 1.15 * Math.max(...peak)));
  const bands = [];
  status.forEach((st, k) => {
    if (st === 1 || st === 2) bands.push({ x0: xs[k], x1: xs[Math.min(N2, k + 1)], color: st === 1 ? "rgba(209,36,47,.15)" : "rgba(217,130,43,.18)" });
  });
  const k = Math.round(t2.s * N2);
  chart(panel.querySelector("#ch2"), {
    xmax: len || 1, ymax, bands,
    series: [{ xs, ys: rate.map((r) => r[0]), color: GREEN }, { xs, ys: rate.map((r) => r[1]), color: PURPLE }],
    limits: [{ y: VLIM[0], color: GREEN, label: "joint 1 limit" }, { y: VLIM[1], color: PURPLE, label: "joint 2 limit" }],
    cursor: t2.s * len, ylabel: "|joint speed|, °/s (clipped)", xlabel: "distance along the line (m)",
  });
  const pct = (c) => `${num((100 * c) / (N2 + 1), 0)} %`;
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">length · time</span><span>${num(len, 3)} m</span><span>${num(T, 2)} s</span>
      <span class="hd">peak speed</span><span style="color:${GREEN}" class="${peak[0] > VLIM[0] ? "bad" : ""}">θ<sub>1</sub> ${num(peak[0], 0)}°/s</span><span style="color:${PURPLE}" class="${peak[1] > VLIM[1] ? "bad" : ""}">θ<sub>2</sub> ${num(peak[1], 0)}°/s</span>
      <span class="hd">now</span><span>${r2.Q[k] ? num(toDeg(r2.Q[k][0]), 1) + "°" : "—"}</span><span>${r2.Q[k] ? num(toDeg(r2.Q[k][1]), 1) + "°" : "—"}</span>
      <span class="hd">out of reach</span><span class="${count[1] ? "bad" : "ok"}">${pct(count[1])}</span><span></span>
      <span class="hd">breaks a limit</span><span class="${count[2] ? "bad" : "ok"}">${t2.limits ? pct(count[2]) : "off"}</span><span></span>
    </div>`;
  const n = panel.querySelector("#n2");
  const th1 = r2.Q.filter(Boolean).map((q) => q[0]);
  const spin = th1.length && (Math.max(...th1) > Math.PI || Math.min(...th1) < -Math.PI);
  if (count[1]) {
    n.className = "note warn";
    n.innerHTML = "<b>Part of the line is out of reach</b> (red). No choice of angles puts the tip there: the move must be refused.";
  } else if (count[2]) {
    n.className = "note warn";
    n.innerHTML = "<b>Part of the line breaks a joint limit</b> (orange). Try the other elbow; if both fail, the controller must refuse the move before it starts.";
  } else if (peak[1] > VLIM[1] || peak[0] > VLIM[0]) {
    n.className = "note warn";
    n.innerHTML = `<b>Too fast near the edge.</b> Every point is reachable, but at ${num(t2.speed, 2)} m/s the joints would need ${num(Math.max(peak[0] / VLIM[0], peak[1] / VLIM[1]), 1)}× their speed limit where the arm straightens. Slow down, or stop short of full reach.`;
  } else {
    n.className = "note good";
    n.innerHTML = "<b>The whole line is feasible</b> on this branch, within the limits and speeds." + (spin ? " θ<sub>1</sub> passes ±180°: it was unwrapped, so the base keeps turning the same way instead of jumping a full turn." : "");
  }
  stage.draw();
}

function buildTab2() {
  panel.innerHTML = `
    <h2>Straight-line move</h2>
    <div id="seg2"></div>
    <div id="sp2"></div>
    <div id="o2"></div>
    <div class="btn-row" id="b2"></div>
    <div class="grp">examples</div>
    <div class="btn-row" id="p2"></div>
    <h2>Joint speeds along the line</h2>
    <canvas class="chart" id="ch2"></canvas>
    <div class="key"><span><i style="background:${GREEN}"></i>joint 1</span><span><i style="background:${PURPLE}"></i>joint 2</span><span><i style="background:rgba(209,36,47,.4)"></i>out of reach</span><span><i style="background:rgba(217,130,43,.5)"></i>breaks a limit</span></div>
    <div id="st2"></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#seg2"), [`<b style="color:${BLUE}">elbow down</b>`, `<b style="color:${ORANGE}">elbow up</b>`], t2.sign === 1 ? 0 : 1, (i) => { t2.sign = i === 0 ? 1 : -1; refresh2(); });
  slider(panel.querySelector("#sp2"), { label: "speed", min: 0.05, max: 1, step: 0.05, value: t2.speed, unit: " m/s", decimals: 2, onInput: (v) => { t2.speed = v; refresh2(); } });
  const o2 = panel.querySelector("#o2");
  toggle(o2, "SCARA joint limits", t2.limits, (v) => { t2.limits = v; refresh2(); });
  toggle(o2, "compare with the joint-space move", t2.movej, (v) => { t2.movej = v; refresh2(); });
  button(panel.querySelector("#b2"), "Play the line", () => {
    cancelAnim();
    const ms = Math.min(9000, Math.max(1200, 1000 * r2.T));
    cancelAnim = animate(ms, (k) => { t2.s = k; refresh2(); });
  }, { primary: true });
  const p2 = panel.querySelector("#p2");
  for (const name of Object.keys(PRESETS2)) button(p2, name, () => { cancelAnim(); Object.assign(t2, PRESETS2[name], { s: 0 }); refresh2(); });
  stage.handles = [];
  stage.addHandle({ get: () => t2.A, set: (p) => { t2.A = p; t2.s = 0; refresh2(); }, color: GREEN });
  stage.addHandle({ get: () => t2.B, set: (p) => { t2.B = p; t2.s = 0; refresh2(); }, color: PURPLE });
  stage.addHandle({ get: () => lerp(t2.A, t2.B, t2.s), set: (p) => {
    const d = [t2.B[0] - t2.A[0], t2.B[1] - t2.A[1]];
    t2.s = Math.max(0, Math.min(1, ((p[0] - t2.A[0]) * d[0] + (p[1] - t2.A[1]) * d[1]) / (d[0] ** 2 + d[1] ** 2 || 1)));
    refresh2();
  }, color: INK2, radius: 7, ring: true });
  caption.innerHTML = "<b>Tracking a line</b>: solve IK at every step to keep the tip on a straight line. Drag the ends, or slide the ring along the line.";
  hint.textContent = "Drag the ends or the ring · scroll to zoom";
  refresh2();
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.7, 0.7, -0.7, 0.8);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  workspace(s, ...L2);
  if (t2.limits) limitsOverlay(s, ...L2);
  baseGlyph(s, [0, 0]);
  const { status, Q, jpath } = r2;
  if (t2.movej && jpath) s.poly(jpath, { stroke: BLUE, width: 1.5, closed: false, dash: [6, 5], alpha: 0.8 });
  const col = [GREEN, RED, ORANGE, "#bf8700"];
  for (let k = 0; k < N2; k++) {
    const st = Math.max(status[k], status[k + 1]);
    s.line(lerp(t2.A, t2.B, k / N2), lerp(t2.A, t2.B, (k + 1) / N2), { color: col[st], width: st ? 4 : 2.5 });
  }
  const k = Math.round(t2.s * N2);
  if (Q[k]) {
    const ill = t2.limits && !legal(Q[k]);
    drawArm(s, chain(Q[k], L2), ill ? RED : BRANCH[t2.sign === 1 ? 0 : 1], { dash: ill ? [2, 9] : null });
  }
  s.text(t2.A, "start", { color: GREEN, offset: [10, 14], font: "600 11px system-ui, sans-serif" });
  s.text(t2.B, "end", { color: PURPLE, offset: [10, -14], font: "600 11px system-ui, sans-serif" });
  if (t2.movej && jpath) s.text(jpath[60], "joint-space move", { color: BLUE, offset: [8, 0], font: "11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 3: wrist & orientation

const t3 = { L: [0.35, 0.3, 0.12], p: [0.5, 0.25], phi: deg(-90), focus: 0, fit: true };

function solve3(p = t3.p, phi = t3.phi) {
  const [l1, l2, l3] = t3.L;
  const w = add(p, dir(phi), -l3);
  const sols = [1, -1].map((sg) => {
    const q = ik2(w, l1, l2, sg);
    return q ? [q[0], q[1], wrap(phi - q[0] - q[1])] : null;
  });
  return { w, sols };
}

/** Which headings can the tip have at p? Fraction of 360 samples. */
function headingCoverage(p) {
  const [l1, l2, l3] = t3.L;
  let ok = 0;
  const flags = [];
  for (let i = 0; i < 360; i++) {
    const w = add(p, dir(deg(i)), -l3);
    const r = Math.hypot(...w);
    const f = r <= l1 + l2 + 1e-9 && r >= Math.abs(l1 - l2) - 1e-9;
    flags.push(f);
    if (f) ok++;
  }
  return { frac: ok / 360, flags };
}

function refresh3(sync = false) {
  const [l1, l2, l3] = t3.L;
  if (sync) t3.phiS.set(toDeg(wrap(t3.phi)));
  const { w, sols } = solve3();
  const rw = Math.hypot(...w);
  const reach = !!sols[0];
  panel.querySelector("#wr").innerHTML =
    eq(`w = p − l<sub>3</sub>(cos φ, sin φ) = (${num(w[0], 3)}, ${num(w[1], 3)})`) +
    eq(`|w| = <b style="color:${reach ? "inherit" : RED}">${num(rw, 3)}</b> m, needs ${num(Math.abs(l1 - l2), 2)} … ${num(l1 + l2, 2)}`);
  const cell = (q, i) => `<span style="color:${BRANCH[i]}">${q ? q.map((v) => num(toDeg(v), 0) + "°").join(", ") : "—"}</span>`;
  panel.querySelector("#sols3").innerHTML = `
    <div class="stats">
      <span class="hd"></span><span class="hd" style="color:${BLUE}">elbow down</span><span class="hd" style="color:${ORANGE}">elbow up</span>
      <span class="hd">θ<sub>1</sub>, θ<sub>2</sub>, θ<sub>3</sub></span>${cell(sols[0], 0)}${cell(sols[1], 1)}
    </div>`;
  const { frac } = headingCoverage(t3.p);
  const d = Math.abs(l1 - l2);
  const n = panel.querySelector("#n3");
  const dex = `Dexterous workspace (every heading): ${l3 > d ? `r ≤ ${num(l3 - d, 2)} or ` : ""}${num(l3 + d, 2)} ≤ r ≤ ${num(l1 + l2 - l3, 2)} m.`;
  if (!reach) {
    n.className = "note warn";
    n.innerHTML = `<b>This heading is impossible here:</b> the wrist would be out of the 2R arm's reach. At this point ${num(100 * frac, 0)} % of headings work (green arc: where the wrist would be). ${dex}`;
  } else {
    n.className = frac > 0.999 ? "note good" : "note";
    n.innerHTML = `${frac > 0.999 ? "<b>Every heading works here</b>: the point is in the dexterous workspace (green)." : `<b>${num(100 * frac, 0)} % of headings</b> work at this point (green arc: where the wrist would be).`} ${dex}`;
  }
  stage.draw();
}

function buildTab3() {
  panel.innerHTML = `
    <h2>Arm and target</h2>
    <div id="ls3"></div>
    <div id="ph3"></div>
    <h2>Step 1: the wrist point</h2>
    <div id="wr"></div>
    <h2>Step 2: a 2R problem, then θ<sub>3</sub></h2>
    <div id="seg3"></div>
    <div id="sols3"></div>
    <p class="small">θ<sub>3</sub> = φ − θ<sub>1</sub> − θ<sub>2</sub>: whatever the last joint must add to give the heading.</p>
    <p class="note" id="n3"></p>
    <div class="key"><span><i style="background:rgba(46,157,74,.4)"></i>dexterous: any heading</span><span><i style="background:${PURPLE}"></i>wrist point</span><span><i style="background:${GREEN}"></i>wrist positions in reach</span></div>`;
  slider(panel.querySelector("#ls3"), { label: "l<sub>3</sub>", min: 0.02, max: 0.3, step: 0.01, value: t3.L[2], unit: " m", decimals: 2, onInput: (v) => { t3.L[2] = v; refresh3(); } });
  t3.phiS = slider(panel.querySelector("#ph3"), { label: "φ", min: -180, max: 180, step: 1, value: toDeg(t3.phi), unit: "°", decimals: 0, onInput: (v) => { t3.phi = deg(v); refresh3(); } });
  segmented(panel.querySelector("#seg3"), [`<b style="color:${BLUE}">elbow down</b>`, `<b style="color:${ORANGE}">elbow up</b>`], t3.focus, (i) => { t3.focus = i; refresh3(); });
  stage.handles = [];
  stage.addHandle({ get: () => t3.p, set: (p) => { t3.p = p; refresh3(); }, color: GREEN });
  stage.addHandle({ get: () => add(t3.p, dir(t3.phi), 0.1), set: (p) => { t3.phi = Math.atan2(p[1] - t3.p[1], p[0] - t3.p[0]); refresh3(true); }, color: GREEN, radius: 7, ring: true });
  caption.innerHTML = "<b>Wrist & orientation</b>: the heading fixes the last link, so the wrist must be at w = p − l₃(cos φ, sin φ). Drag the target, and the ring to turn it.";
  hint.textContent = "Drag the target or the heading ring · scroll to zoom";
  refresh3();
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.82, 0.82, -0.86, 0.8);
  }
  const [l1, l2, l3] = t3.L;
  const d = Math.abs(l1 - l2);
  s.grid({ minor: 0.05, major: 0.25 });
  // dexterous workspace and the reach for some heading
  if (l1 + l2 - l3 > l3 + d) ring(s, l3 + d, l1 + l2 - l3, "rgba(46,157,74,.13)");
  if (l3 > d) circle(s, [0, 0], l3 - d, { fill: "rgba(46,157,74,.13)" });
  ring(s, l1 + l2 + l3, Infinity, "rgba(209,36,47,.07)");
  circle(s, [0, 0], l1 + l2 + l3, { stroke: GREY, dash: [5, 5] });
  circle(s, [0, 0], l1 + l2, { stroke: GREY, width: 0.8, dash: [2, 5] });
  s.text([0, -(l1 + l2 + l3)], "reach with some heading", { color: GREY, align: "center", offset: [0, 11], font: "11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
  baseGlyph(s, [0, 0]);
  // the headings that work at p, as an arc around the target
  const { flags } = headingCoverage(t3.p);
  const ctx = s.ctx;
  const [px, py] = s.toScreen(t3.p);
  ctx.save();
  ctx.lineWidth = 4;
  for (let i = 0; i < 360; i++) {
    ctx.strokeStyle = flags[i] ? "rgba(46,157,74,.75)" : "rgba(209,36,47,.35)";
    ctx.beginPath();
    ctx.arc(px, py, l3 * s.scale, -deg(i + 180 - 0.5), -deg(i + 180 + 0.5), true);
    ctx.stroke();
  }
  ctx.restore();
  const { w, sols } = solve3();
  for (const i of t3.focus === 0 ? [1, 0] : [0, 1]) {
    if (!sols[i]) continue;
    drawArm(s, chain(sols[i], t3.L), BRANCH[i], { alpha: i === t3.focus ? 1 : 0.4, w: i === t3.focus ? 7 : 5 });
  }
  if (!sols[0]) {
    s.line(t3.p, w, { color: RED, width: 4, alpha: 0.6 });
  }
  s.dot(w, { r: 6, color: sols[0] ? PURPLE : RED });
  s.text(w, "w", { color: sols[0] ? PURPLE : RED, offset: [-12, 10], font: "italic 600 13px system-ui, sans-serif" });
  s.arrow(t3.p, add(t3.p, dir(t3.phi), 0.1), { color: GREEN, width: 2 });
  s.text(t3.p, "p", { color: GREEN, offset: [12, 12], font: "italic 600 13px system-ui, sans-serif" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Two solutions", "Tracking a line", "Wrist & orientation"], (i) => {
  cancelAnim();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
});

selectTab({ "#line": 1, "#wrist": 2 }[location.hash] ?? 0);
reportHeight();
