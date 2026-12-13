// Jacobian Lab: Lesson 4.1
//   Tab 1  "Velocities"   drive a planar arm's joints: each column's contribution adds up at the tip, or at any point
//   Tab 2  "Jogging"      hold jog buttons in the base or tool frame: joint rates, open- and closed-loop drift
//   Tab 3  "Euler rates"  a frame turning at a steady ω: the Euler-angle rates explode near pitch ±90°

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { matrix, num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 400, center: [0.2, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const JOINT_COLORS = [BLUE, ORANGE, GREEN, PURPLE];
const eq = (...parts) => `<div class="eq"><span>${parts.join("")}</span></div>`;
let tab = 0;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => Math.hypot(...v);
const dir = (t) => [Math.cos(t), Math.sin(t)];
const perp = (r) => [-r[1], r[0]]; // ẑ × r
const sum = (v) => v.reduce((a, b) => a + b, 0);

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

/** 3 × n geometric Jacobian of a planar arm, rows (ω; vx; vy) at the tip. */
function jac3(q, L) {
  const P = chain(q, L), tip = P[q.length];
  const cols = q.map((_, i) => { const r = sub(tip, P[i]); return [1, -r[1], r[0]]; });
  return [0, 1, 2].map((k) => cols.map((c) => c[k]));
}

function solve3(A, b) {
  // Gaussian elimination with partial pivoting, 3 × 3
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < 3; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) x[r] = (M[r][3] - M[r][2] * x[2] * (r < 2) - M[r][1] * x[1] * (r < 1)) / M[r][r];
  return x;
}
const det3 = (A) => A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
const mul3 = (A, B) => A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
const tr3 = (A) => [0, 1, 2].map((i) => [0, 1, 2].map((j) => A[j][i]));

/** Damped least squares for a 3 × 3 J: Jᵀ (J Jᵀ + λ² I)⁻¹ V. */
function dls3(J, V, lam) {
  const A = mul3(J, tr3(J)).map((r, i) => r.map((x, j) => x + (i === j ? lam * lam : 0)));
  const y = solve3(A, V);
  return [0, 1, 2].map((i) => J[0][i] * y[0] + J[1][i] * y[1] + J[2][i] * y[2]);
}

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

function circle(s, c, r, { stroke = null, dash = null } = {}) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(c);
  ctx.save();
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0, r * s.scale), 0, 2 * Math.PI);
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
  ctx.restore();
}

function reach(s, L) {
  const R = sum(L);
  circle(s, [0, 0], R, { stroke: GREY, dash: [5, 5] });
  const r = Math.max(0, 2 * Math.max(...L) - R);
  if (r > 0.003) circle(s, [0, 0], r, { stroke: GREY, dash: [5, 5] });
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

/** Joint-rate bars, ±vmax full scale, red above the motor limit. */
function rateBars(qd, vmax, limit) {
  return `<div class="bars">${qd.map((v, i) => {
    const d = toDeg(v), f = Math.max(-1, Math.min(1, d / vmax));
    const left = f >= 0 ? 50 : 50 + 50 * f, width = 50 * Math.abs(f);
    return `<span>q̇<sub>${i + 1}</sub></span><span class="rail"><i></i><b class="${Math.abs(d) > limit ? "fast" : ""}" style="left:${left}%;width:${width}%"></b></span><span class="v ${Math.abs(d) > limit ? "no" : ""}">${num(d, 1)}°/s</span>`;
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

// ==========================================================================
// Tab 1: velocities

const ARMS1 = { 2: [0.35, 0.3], 3: [0.4, 0.3, 0.2] };
const VS = 0.5; // arrows show where the point goes in 0.5 s at this velocity
const t1 = { n: 3, q: [20, 40, -30].map(deg), qd: [30, -20, 25].map(deg), probe: { k: 1, t: 0.6 }, play: false, trail: [], fit: true };
const L1 = () => ARMS1[t1.n];

function probePoint() {
  const P = chain(t1.q, L1());
  const k = Math.min(t1.probe.k, t1.n - 1);
  return add(P[k], sub(P[k + 1], P[k]), t1.probe.t);
}

/** Contributions of each joint to the velocity of point p on link k (joints after k don't move it). */
function contributions(p, k) {
  const P = chain(t1.q, L1());
  return t1.qd.map((qd, i) => (i <= k ? perp(sub(p, P[i])).map((x) => x * qd) : [0, 0]));
}

function refresh1() {
  const L = L1();
  const J = jac3(t1.q, L);
  const tip = chain(t1.q, L)[t1.n];
  const cTip = contributions(tip, t1.n - 1);
  const v = cTip.reduce((a, c) => add(a, c), [0, 0]);
  const pp = probePoint(), cP = contributions(pp, t1.probe.k), vp = cP.reduce((a, c) => add(a, c), [0, 0]);
  panel.querySelector("#j1").innerHTML =
    `<div class="eq"><span>J =</span>${matrix(J, { decimals: 3 })}</div>` +
    eq(`rows: ω, v<sub>x</sub>, v<sub>y</sub>; column i = (1, ẑ × r<sub>i</sub>)`);
  panel.querySelector("#st1").innerHTML = `
    <div class="stats">
      <span class="hd">tool ω</span><span>${num(toDeg(sum(t1.qd)), 1)} °/s</span><span></span>
      <span class="hd">tip velocity</span><span>(${num(v[0], 3)}, ${num(v[1], 3)})</span><span>${num(1000 * norm(v), 0)} mm/s</span>
      <span class="hd" style="color:${RED}">probe velocity</span><span>(${num(vp[0], 3)}, ${num(vp[1], 3)})</span><span>${num(1000 * norm(vp), 0)} mm/s</span>
    </div>`;
  const n = panel.querySelector("#n1");
  n.className = "note";
  n.innerHTML = `Each coloured arrow is one joint's term, <b>q̇<sub>i</sub> ẑ × r<sub>i</sub></b>: perpendicular to the dotted lever arm from joint i to the tip and proportional to its length. Head to tail they add up to the tip velocity (black). The red probe on link ${t1.probe.k + 1} only feels joints 1–${t1.probe.k + 1}.`;
  stage.draw();
}

function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Joint rates</h2>
    <div id="arm1"></div>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <h2>Jacobian</h2>
    <div id="j1"></div>
    <div id="st1"></div>
    <p class="note" id="n1"></p>
    <div class="key">${t1.qd.map((_, i) => `<span><i style="background:${JOINT_COLORS[i]}"></i>joint ${i + 1}</span>`).join("")}<span><i style="background:${INK2}"></i>total</span></div>`;
  segmented(panel.querySelector("#arm1"), ["2 links", "3 links"], t1.n - 2, (i) => {
    t1.n = i + 2;
    t1.q = t1.n === 2 ? [-40, 60].map(deg) : [20, 40, -30].map(deg);
    t1.qd = t1.n === 2 ? [30, -20].map(deg) : [30, -20, 25].map(deg);
    t1.probe = { k: Math.min(1, t1.n - 1), t: 0.6 };
    t1.trail = [];
    buildTab1();
  });
  const sl = panel.querySelector("#sl1");
  t1.qd.forEach((v, i) => slider(sl, { label: `q̇<sub>${i + 1}</sub>`, min: -60, max: 60, step: 1, value: toDeg(v), unit: "°/s", decimals: 0, color: JOINT_COLORS[i], onInput: (x) => { t1.qd[i] = deg(x); refresh1(); } }));
  const b1 = panel.querySelector("#b1");
  const playBtn = button(b1, t1.play ? "Pause" : "Play", () => {
    t1.play = !t1.play;
    playBtn.textContent = t1.play ? "Pause" : "Play";
    if (t1.play) startPlay(); else stopLoop();
  }, { primary: true });
  button(b1, "Clear trail", () => { t1.trail = []; stage.draw(); });
  stage.handles = [];
  armHandles(t1, L1, BLUE, () => { t1.trail = []; refresh1(); });
  stage.addHandle({
    get: probePoint,
    set: (p) => {
      // snap to the nearest point on the arm
      const P = chain(t1.q, L1());
      let best = { d: Infinity };
      for (let k = 0; k < t1.n; k++) {
        const a = P[k], ab = sub(P[k + 1], a);
        const t = Math.max(0.02, Math.min(1, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / (ab[0] ** 2 + ab[1] ** 2)));
        const d = norm(sub(p, add(a, ab, t)));
        if (d < best.d) best = { d, k, t };
      }
      t1.probe = { k: best.k, t: best.t };
      refresh1();
    },
    color: RED, radius: 7,
  });
  caption.innerHTML = "<b>Velocities</b>: v = J q̇, one column per joint. Set the joint rates; drag the blue rings to pose the arm and the red probe along it.";
  hint.textContent = "Drag the arm or the probe · scroll to zoom";
  refresh1();
  if (t1.play) startPlay();
}

function startPlay() {
  let f = 0;
  startLoop((dt) => {
    t1.q = t1.q.map((v, i) => wrap(v + t1.qd[i] * dt));
    t1.trail.push(chain(t1.q, L1())[t1.n]);
    if (t1.trail.length > 600) t1.trail.shift();
    if (f++ % 3 === 0) refresh1(); else stage.draw();
  });
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.75, 1.05, -0.55, 1.0);
  }
  const L = L1();
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L);
  baseGlyph(s, [0, 0]);
  if (t1.trail.length > 1) s.poly(t1.trail, { stroke: GREY, width: 1.2, closed: false, alpha: 0.7 });
  const P = chain(t1.q, L), tip = P[t1.n];
  drawArm(s, P);
  // lever arms and the contributions at the tip, head to tail
  const cs = contributions(tip, t1.n - 1);
  let at = tip;
  cs.forEach((c, i) => {
    s.line(P[i], tip, { color: JOINT_COLORS[i], width: 1, dash: [2, 4], alpha: 0.7 });
    const to = add(at, c, VS);
    if (norm(c) > 1e-6) s.arrow(at, to, { color: JOINT_COLORS[i], width: 2.2, head: 8 });
    at = to;
  });
  const v = cs.reduce((a, c) => add(a, c), [0, 0]);
  if (norm(v) > 1e-6) s.arrow(tip, add(tip, v, VS), { color: INK2, width: 3, head: 11 });
  // probe
  const pp = probePoint();
  const vp = contributions(pp, t1.probe.k).reduce((a, c) => add(a, c), [0, 0]);
  if (norm(vp) > 1e-6) s.arrow(pp, add(pp, vp, VS), { color: RED, width: 2.2, head: 8 });
  s.text(add(tip, v, VS), `v = J q̇`, { color: INK2, offset: [8, -10], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 2: jogging a planar 3R arm (tool position and heading)

const L2 = [0.4, 0.3, 0.2];
const JOG_V = 0.1, JOG_W = deg(30), MOTOR = 180;
const t2 = { q: [30, 50, -60].map(deg), frame: 0, closed: false, cycle: 0.1, cmd: [0, 0, 0], des: null, acc: 0, trail: [], dtrail: [], qd: [0, 0, 0], lam: 0, fit: true };

function pose2(q) {
  const P = chain(q, L2);
  return { p: P[3], phi: sum(q) };
}

function resetDesired() {
  const { p, phi } = pose2(t2.q);
  t2.des = { p: [...p], phi };
  t2.trail = [[...p]];
  t2.dtrail = [[...p]];
}

/** One control cycle of length dt. */
function controlStep(dt) {
  const { p, phi } = pose2(t2.q);
  // the command (ω; v) in base coordinates
  const [cx, cy, cw] = t2.cmd;
  let v = [cx * JOG_V, cy * JOG_V];
  const w = cw * JOG_W;
  if (t2.frame === 1) v = [Math.cos(phi) * v[0] - Math.sin(phi) * v[1], Math.sin(phi) * v[0] + Math.cos(phi) * v[1]];
  // advance the ideal pose exactly (small sub-steps; in the tool frame v turns with the tool)
  const subs = 20;
  for (let k = 0; k < subs; k++) {
    const h = dt / subs;
    let vd = [cx * JOG_V, cy * JOG_V];
    if (t2.frame === 1) vd = [Math.cos(t2.des.phi) * vd[0] - Math.sin(t2.des.phi) * vd[1], Math.sin(t2.des.phi) * vd[0] + Math.cos(t2.des.phi) * vd[1]];
    t2.des.p = add(t2.des.p, vd, h);
    t2.des.phi += w * h;
  }
  let V = [w, v[0], v[1]];
  if (t2.closed) {
    // compare with where the tool should be at the START of this cycle, minus this cycle's motion
    const K = 0.8 / dt;
    const back = sub(t2.des.p, v.map((x) => x * dt));
    V = [V[0] + K * wrap(t2.des.phi - w * dt - phi), V[1] + K * (back[0] - p[0]), V[2] + K * (back[1] - p[1])];
  }
  const J = jac3(t2.q, L2);
  const d = det3(J);
  t2.lam = Math.abs(d) < 0.004 ? 0.03 : 0;
  const qd = t2.lam ? dls3(J, V, t2.lam) : solve3(J, V);
  t2.qd = qd;
  t2.q = t2.q.map((x, i) => x + qd[i] * dt);
}

function refresh2() {
  const J = jac3(t2.q, L2);
  const { p, phi } = pose2(t2.q);
  const drift = norm(sub(t2.des.p, p));
  panel.querySelector("#j2").innerHTML = `<div class="eq"><span>J =</span>${matrix(J, { decimals: 3 })}<span>det J = ${num(det3(J), 4)}</span></div>`;
  panel.querySelector("#r2").innerHTML = rateBars(t2.qd, 120, MOTOR);
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">tool</span><span>(${num(p[0], 3)}, ${num(p[1], 3)}) m</span><span>${num(toDeg(wrap(phi)), 1)}°</span>
      <span class="hd">off the ideal</span><span class="${drift > 0.002 ? "bad" : "ok"}">${num(1000 * drift, 2)} mm</span><span>${num(toDeg(Math.abs(wrap(t2.des.phi - phi))), 2)}°</span>
    </div>`;
  const n = panel.querySelector("#n2");
  if (t2.lam) {
    n.className = "note warn";
    n.innerHTML = `<b>Near a singularity</b> (det J = ${num(det3(J), 4)}): the exact solution would need huge joint rates, so the controller damps it (λ = ${t2.lam}) and the tool falls behind. Lesson 4.2 is about exactly this.`;
  } else if (!t2.closed && drift > 0.002) {
    n.className = "note warn";
    n.innerHTML = `<b>Open loop drifts.</b> Each ${num(1000 * t2.cycle, 0)} ms step follows the tangent J⁻¹V Δt, and the arm curves away from it. Switch on the closed loop, or shorten the cycle.`;
  } else {
    n.className = "note";
    n.innerHTML = t2.frame === 0
      ? "Base frame: <b>±X, ±Y</b> move the tool parallel to the grid, <b>⟲ ⟳</b> turn it about its tip. Hold a button."
      : "Tool frame: <b>±X</b> moves along the tool's own axis (the black stub), <b>±Y</b> sideways to it. Hold +Y and ⟲ together to drive a circle.";
  }
}

function jogButton(parent, label, idx, sign) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "btn";
  b.innerHTML = label;
  const on = (e) => { e.preventDefault(); t2.cmd[idx] = sign; b.classList.add("on"); };
  const off = () => { if (t2.cmd[idx] === sign) t2.cmd[idx] = 0; b.classList.remove("on"); };
  b.addEventListener("pointerdown", on);
  b.addEventListener("pointerup", off);
  b.addEventListener("pointerleave", off);
  b.addEventListener("pointercancel", off);
  parent.appendChild(b);
}

function buildTab2() {
  if (!t2.des) resetDesired();
  panel.innerHTML = `
    <h2>Jog</h2>
    <div id="fr2"></div>
    <div class="jog" id="jg2"></div>
    <div id="cl2"></div>
    <div id="cy2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <h2>Joint rates q̇ = J⁻¹ (ω; v)</h2>
    <div id="r2"></div>
    <div id="j2"></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#fr2"), ["base frame", "tool frame"], t2.frame, (i) => { t2.frame = i; resetDesired(); });
  const jg = panel.querySelector("#jg2");
  jogButton(jg, "⟲", 2, 1); jogButton(jg, "+Y", 1, 1); jogButton(jg, "⟳", 2, -1);
  jogButton(jg, "−X", 0, -1); jogButton(jg, "−Y", 1, -1); jogButton(jg, "+X", 0, 1);
  toggle(panel.querySelector("#cl2"), "closed loop (feed back the pose error)", t2.closed, (v) => { t2.closed = v; resetDesired(); });
  slider(panel.querySelector("#cy2"), { label: "cycle", min: 8, max: 200, step: 1, value: 1000 * t2.cycle, unit: " ms", decimals: 0, onInput: (v) => { t2.cycle = v / 1000; } });
  const b2 = panel.querySelector("#b2");
  button(b2, "Reset arm", () => { t2.q = [30, 50, -60].map(deg); resetDesired(); });
  button(b2, "Clear trail", () => resetDesired());
  stage.handles = [];
  armHandles(t2, () => L2, BLUE, () => resetDesired());
  caption.innerHTML = "<b>Jogging</b>: the pendant asks for a tool velocity; the controller solves J q̇ = (ω; v) every cycle. Hold the buttons.";
  hint.textContent = "Hold a jog button · drag the arm";
  let f = 0;
  startLoop((dt) => {
    t2.acc += dt;
    let moved = false;
    while (t2.acc >= t2.cycle) {
      t2.acc -= t2.cycle;
      if (t2.cmd.some((c) => c !== 0)) { controlStep(t2.cycle); moved = true; } else t2.qd = [0, 0, 0];
    }
    if (moved) {
      t2.trail.push(pose2(t2.q).p);
      t2.dtrail.push([...t2.des.p]);
      if (t2.trail.length > 2000) { t2.trail.shift(); t2.dtrail.shift(); }
    }
    if (f++ % 3 === 0) refresh2();
    stage.draw();
  });
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.6, 1.0, -0.5, 0.95);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L2);
  baseGlyph(s, [0, 0]);
  if (t2.dtrail.length > 1) s.poly(t2.dtrail, { stroke: GREEN, width: 1.5, closed: false, dash: [5, 4] });
  if (t2.trail.length > 1) s.poly(t2.trail, { stroke: BLUE, width: 1.8, closed: false });
  const P = chain(t2.q, L2);
  drawArm(s, P);
  const { p, phi } = pose2(t2.q);
  bar(s, p, add(p, dir(phi), 0.06), INK2, 3);
  s.arrow(p, add(p, dir(phi), 0.12), { color: RED, width: 1.5, head: 7 });
  s.arrow(p, add(p, dir(phi + Math.PI / 2), 0.12), { color: GREEN, width: 1.5, head: 7 });
  s.text(add(p, dir(phi), 0.12), "tool x", { color: RED, offset: [6, -6], font: "10px system-ui, sans-serif" });
  if (t2.des) s.dot(t2.des.p, { r: 4, color: "white", stroke: GREEN });
}

// ==========================================================================
// Tab 3: Euler-angle rates

const t3 = { eta0: [10, 40, 5].map(deg), R: null, axis: 1, rate: deg(30), play: false, hist: [], t: 0, fit: true };
const CAM = { az: deg(-50), el: deg(22) };

function rotZ(a) { const c = Math.cos(a), s = Math.sin(a); return [[c, -s, 0], [s, c, 0], [0, 0, 1]]; }
function rotY(a) { const c = Math.cos(a), s = Math.sin(a); return [[c, 0, s], [0, 1, 0], [-s, 0, c]]; }
function rotX(a) { const c = Math.cos(a), s = Math.sin(a); return [[1, 0, 0], [0, c, -s], [0, s, c]]; }
const fromEuler = ([psi, th, phi]) => mul3(mul3(rotZ(psi), rotY(th)), rotX(phi));
const toEuler = (R) => [Math.atan2(R[1][0], R[0][0]), -Math.asin(Math.max(-1, Math.min(1, R[2][0]))), Math.atan2(R[2][1], R[2][2])];
const col = (R, j) => [R[0][j], R[1][j], R[2][j]];
const mv3 = (A, v) => A.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);

function rodrigues3(k, t) {
  const n = Math.hypot(...k), [x, y, z] = k.map((v) => v / n), c = Math.cos(t), s = Math.sin(t), C = 1 - c;
  return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]];
}

function eulerE([psi, th]) {
  return [[0, -Math.sin(psi), Math.cos(psi) * Math.cos(th)], [0, Math.cos(psi), Math.sin(psi) * Math.cos(th)], [1, 0, -Math.sin(th)]];
}

/** ω in base coordinates for the chosen axis. */
function omega3() {
  const a = [[1, 0, 0], [0, 1, 0], [0, 0, 1]][t3.axis] || col(t3.R, 0);
  return a.map((x) => x * t3.rate);
}

function eulerRates() {
  const eta = toEuler(t3.R);
  const E = eulerE(eta);
  const c = Math.cos(eta[1]);
  return { eta, rates: Math.abs(c) < 1e-9 ? [NaN, NaN, NaN] : solve3(E, omega3()), det: c };
}

function project([x, y, z]) {
  const r = [-Math.sin(CAM.az), Math.cos(CAM.az), 0];
  const d = [Math.cos(CAM.el) * Math.cos(CAM.az), Math.cos(CAM.el) * Math.sin(CAM.az), Math.sin(CAM.el)];
  const u = [d[1] * r[2] - d[2] * r[1], d[2] * r[0] - d[0] * r[2], d[0] * r[1] - d[1] * r[0]];
  return [x * r[0] + y * r[1] + z * r[2], x * u[0] + y * u[1] + z * u[2]];
}

function rateChart(cv) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 34, B = 14, T = 6, YMAX = 600, SPAN = 12;
  const X = (t) => Lm + ((t - (t3.t - SPAN)) / SPAN) * (w - Lm - 6);
  const Y = (v) => T + (0.5 - Math.max(-YMAX, Math.min(YMAX, v)) / (2 * YMAX)) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.textAlign = "right"; ctx.strokeStyle = "#e2e5ea"; ctx.fillStyle = "#6e7781";
  for (const v of [-600, -300, 0, 300, 600]) { ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 6, Y(v)); ctx.stroke(); ctx.fillText(String(v), Lm - 3, Y(v) + 3); }
  [[0, BLUE], [1, GREEN], [2, ORANGE]].forEach(([k, c]) => {
    ctx.strokeStyle = c; ctx.lineWidth = 1.6; ctx.beginPath();
    let pen = false;
    t3.hist.forEach((hh) => {
      const v = toDeg(hh.rates[k]);
      if (!Number.isFinite(v)) { pen = false; return; }
      pen ? ctx.lineTo(X(hh.t), Y(v)) : ctx.moveTo(X(hh.t), Y(v));
      pen = true;
    });
    ctx.stroke();
  });
  ctx.strokeStyle = PURPLE; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(Lm, Y(toDeg(t3.rate))); ctx.lineTo(w - 6, Y(toDeg(t3.rate))); ctx.stroke(); ctx.setLineDash([]);
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText("Euler-angle rates (°/s), last 12 s; dashed: |ω|", Lm + 3, T + 9);
}

function refresh3() {
  const { eta, rates, det } = eulerRates();
  const big = Math.max(...rates.map((r) => Math.abs(toDeg(r))).filter(Number.isFinite), 0);
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd">yaw, pitch, roll</span><span style="grid-column: span 2">${eta.map((x) => `${num(toDeg(x), 1)}°`).join(", ")}</span>
      <span class="hd">their rates</span><span style="grid-column: span 2" class="${big > 3 * toDeg(t3.rate) ? "bad" : ""}">${rates.map((x) => (Number.isFinite(x) ? `${num(toDeg(x), 0)}` : "∞")).join(", ")} °/s</span>
      <span class="hd">|ω|</span><span>${num(toDeg(t3.rate), 0)} °/s</span><span></span>
      <span class="hd">|det E| = |cos θ|</span><span class="${Math.abs(det) < 0.1 ? "bad" : ""}">${num(Math.abs(det), 3)}</span><span></span>
    </div>`;
  panel.querySelector("#E3").innerHTML = `<div class="eq"><span>E(ψ, θ) =</span>${matrix(eulerE(eta), { decimals: 2 })}<span>ω = E (ψ̇, θ̇, φ̇)</span></div>`;
  rateChart(panel.querySelector("#ch3"));
  const n = panel.querySelector("#n3");
  if (Math.abs(det) < 0.15) {
    n.className = "note warn";
    n.innerHTML = `<b>Near gimbal lock</b> (θ = ${num(toDeg(eta[1]), 1)}°): the yaw axis (blue dashed) and the roll axis (orange dashed) almost coincide, so a steady ${num(toDeg(t3.rate), 0)}°/s turn needs yaw and roll rates of ${num(big, 0)}°/s that nearly cancel. The frame itself turns as smoothly as ever.`;
  } else {
    n.className = "note";
    n.innerHTML = "The frame turns at a constant ω (purple). The dashed lines are the three axes the Euler angles turn about: z (yaw), the turned y (pitch), the body x (roll). Watch them as the pitch nears ±90°.";
  }
}

function reset3() {
  t3.R = fromEuler(t3.eta0);
  t3.hist = [];
  t3.t = 0;
}

function buildTab3() {
  stopLoop();
  if (!t3.R) reset3();
  panel.innerHTML = `
    <h2>Steady turn</h2>
    <div id="ax3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3"></canvas>
    <div class="key"><span><i style="background:${BLUE}"></i>ψ̇ yaw</span><span><i style="background:${GREEN}"></i>θ̇ pitch</span><span><i style="background:${ORANGE}"></i>φ̇ roll</span></div>
    <div id="E3"></div>
    <p class="note" id="n3"></p>`;
  segmented(panel.querySelector("#ax3"), ["about base x", "base y", "base z", "tool x"], t3.axis, (i) => { t3.axis = i; refresh3(); stage.draw(); });
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "|ω|", min: 5, max: 90, step: 1, value: toDeg(t3.rate), unit: "°/s", decimals: 0, onInput: (v) => { t3.rate = deg(v); refresh3(); } });
  ["ψ₀", "θ₀", "φ₀"].forEach((lab, i) => slider(sl, { label: lab, min: i === 1 ? -89 : -180, max: i === 1 ? 89 : 180, step: 1, value: toDeg(t3.eta0[i]), unit: "°", decimals: 0, onInput: (v) => { t3.eta0[i] = deg(v); reset3(); refresh3(); stage.draw(); } }));
  const b3 = panel.querySelector("#b3");
  const playBtn = button(b3, t3.play ? "Pause" : "Play", () => {
    t3.play = !t3.play;
    playBtn.textContent = t3.play ? "Pause" : "Play";
    if (t3.play) play3(); else stopLoop();
  }, { primary: true });
  button(b3, "Reset", () => { reset3(); refresh3(); stage.draw(); });
  stage.handles = [];
  caption.innerHTML = "<b>Euler rates</b>: ω = E(η) η̇. A frame turning steadily can need unbounded Euler-angle rates: a singularity of the description, not of the motion.";
  hint.textContent = "Play · pick the axis · set the start";
  refresh3();
  if (t3.play) play3();
}

function play3() {
  let f = 0;
  startLoop((dt) => {
    const w = omega3();
    t3.R = mul3(rodrigues3(w, Math.hypot(...w) * dt), t3.R);
    t3.t += dt;
    t3.hist.push({ t: t3.t, rates: eulerRates().rates });
    while (t3.hist.length && t3.hist[0].t < t3.t - 12) t3.hist.shift();
    if (f++ % 3 === 0) refresh3();
    stage.draw();
  });
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -1.3, 1.3, -1.2, 1.3);
  }
  const P = (v, k = 1) => project(v.map((x) => x * k));
  const O = [0, 0];
  // base frame
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((a, i) => {
    s.line(O, P(a, 1.1), { color: GREY, width: 1 });
    s.text(P(a, 1.17), ["x₀", "y₀", "z₀"][i], { color: GREY, font: "11px system-ui, sans-serif", align: "center" });
  });
  const R = t3.R, eta = toEuler(R);
  // Euler axes: z (yaw), Rz(ψ) y (pitch), body x (roll)
  const yawAx = [0, 0, 1], pitchAx = mv3(rotZ(eta[0]), [0, 1, 0]), rollAx = col(R, 0);
  [[yawAx, BLUE, "yaw axis"], [pitchAx, GREEN, "pitch axis"], [rollAx, ORANGE, "roll axis"]].forEach(([a, c, nm]) => {
    s.line(P(a, -1.25), P(a, 1.25), { color: c, width: 1.5, dash: [6, 4], alpha: 0.8 });
    s.text(P(a, 1.3), nm, { color: c, font: "10px system-ui, sans-serif", align: "center", bg: "rgba(255,255,255,.75)" });
  });
  // the body frame
  [[col(R, 0), RED, "x"], [col(R, 1), GREEN, "y"], [col(R, 2), BLUE, "z"]].forEach(([a, c, nm]) => {
    s.arrow(O, P(a, 0.85), { color: c, width: 3.5, head: 12 });
    s.text(P(a, 0.95), nm, { color: c, font: "600 12px system-ui, sans-serif", align: "center" });
  });
  // a little box to make the body readable
  const bx = [[1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1], [1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1]].map((c) => mv3(R, [0.32 * c[0], 0.2 * c[1], 0.1 * c[2]]));
  [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(([a, b]) => s.line(P(bx[a]), P(bx[b]), { color: INK2, width: 1.2, alpha: 0.7 }));
  const w = omega3();
  s.arrow(O, P(w.map((x) => x / Math.hypot(...w)), 1.05), { color: PURPLE, width: 2.5, head: 10 });
  s.text(P(w.map((x) => x / Math.hypot(...w)), 1.12), "ω", { color: PURPLE, font: "600 13px system-ui, sans-serif", align: "center" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Velocities", "Jogging", "Euler rates"], (i) => {
  stopLoop();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#jog": 1, "#euler": 2 }[location.hash] ?? 0);
reportHeight();
