// Gimbal Lab: Lesson 1.3
//   Tab 1  "Gimbal rig"          three nested rings driven by yaw–pitch–roll (intrinsic ZYX)
//   Tab 2  "Angles from a pose"  drag the aircraft; watch the extracted angles jump near the poles
//   Tab 3  "Interpolation"       Euler-angle lerp vs geodesic (axis–angle) interpolation

import {
  deg, toDeg, add, scale, dot, cross, norm, normalize, I3, rotx, roty, rotz, mul, col, apply,
  axisAngle, orthonormalize, yprToR, RtoYPR, slerpR, angleBetween,
} from "../../../assets/js/lib/so3.js";
import { Stage3D, C3 } from "../../../assets/js/lib/stage3d.js";
import { matrix, num, slider, tabs, toggle, button, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const stage = new Stage3D(document.getElementById("stage"), { yaw: deg(32), pitch: deg(18), dist: 7.2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");

const RED = "#b3261e", ORANGE = "#d9822b", BLUE = "#2457d6";
const colCls = (i, j) => ["cx", "cy", "cz"][j];
const eq = (...parts) => `<div class="eq">${parts.join("")}</div>`;
const op = (s) => `<span class="op">${s}</span>`;
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const fmtA = (r) => `${num(toDeg(r), 1)}°`;
let cancelAnim = () => {};

// ==========================================================================
// Shared drawing: a small aircraft (x forward, y left, z up)

function aircraft(s, R, o = [0, 0, 0], { ghost = false, k = 1 } = {}) {
  const part = (offset, dims, tint) => s.box(R, add(o, apply(R, scale(offset, k))), scale(dims, k), { ghost, tint });
  part([0, 0, 0], [1.3, 0.22, 0.2]); // fuselage (faces tinted by axis)
  part([0.08, 0, 0.02], [0.38, 1.55, 0.04], ghost ? null : "#dde3ec"); // wing
  part([-0.55, 0, 0.17], [0.22, 0.04, 0.32], ghost ? null : "#cfdcf5"); // fin
  part([-0.56, 0, 0.04], [0.18, 0.62, 0.03], ghost ? null : "#dde3ec"); // tailplane
  if (!ghost) s.dot(add(o, apply(R, [0.66 * k, 0, 0])), { r: 3.5, color: C3.x }); // nose
}

function ring(s, center, u, v, r, color, { width = 7, alpha = 1 } = {}) {
  const pts = [];
  for (let i = 0; i <= 72; i++) {
    const t = (i / 72) * Math.PI * 2;
    pts.push(add(center, add(scale(u, r * Math.cos(t)), scale(v, r * Math.sin(t)))));
  }
  s.path(pts, { color, width, alpha });
}

/** Small time-trace chart of ψ, θ, φ (degrees, −180…180) on a 2D canvas. */
function makeTrace(canvas) {
  const hist = [];
  const ctx = canvas.getContext("2d");
  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const y = (d) => h / 2 - (d / 180) * (h / 2 - 8);
    ctx.strokeStyle = "#dfe3e8";
    ctx.lineWidth = 1;
    for (const d of [-180, -90, 0, 90, 180]) {
      ctx.beginPath();
      ctx.moveTo(0, y(d));
      ctx.lineTo(w, y(d));
      ctx.stroke();
    }
    ctx.fillStyle = "#9aa2ad";
    ctx.font = "10px system-ui";
    ctx.fillText("180°", 3, y(180) + 9);
    ctx.fillText("−180°", 3, y(-180) - 2);
    const N = 240;
    const seen = hist.slice(-N);
    [["yaw", C3.z], ["pitch", C3.y], ["roll", C3.x]].forEach(([key, color]) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      seen.forEach((p, i) => {
        const X = (i / (N - 1)) * w, Y = y(toDeg(p[key]));
        // break the line where an angle wraps or jumps by more than 90°
        const jump = i > 0 && Math.abs(toDeg(p[key] - seen[i - 1][key])) > 90;
        i === 0 || jump ? ctx.moveTo(X, Y) : ctx.lineTo(X, Y);
      });
      ctx.stroke();
    });
  }
  return {
    push(p) { hist.push(p); if (hist.length > 2000) hist.splice(0, 1000); draw(); },
    clear() { hist.length = 0; draw(); },
    draw,
  };
}
const TRACE_LEGEND = `<div class="legend"><span><i style="background:var(--z)"></i>yaw ψ</span><span><i style="background:var(--y)"></i>pitch θ</span><span><i style="background:var(--x)"></i>roll φ</span></div>`;

// ==========================================================================
// Tab 1: the gimbal rig

const t1 = { yaw: deg(35), pitch: deg(25), roll: deg(-20) };
const R1 = 1.75, R2 = 1.45, R3 = 1.15, FLOOR = -2.4;

function buildTab1() {
  panel.innerHTML = `
    <h2>Yaw–pitch–roll (intrinsic ZYX)</h2><div id="s1"></div>
    <div class="btn-row" id="b1"></div>
    <h2>Gimbal health</h2>
    <div class="meter"><i id="meter"></i></div>
    <p class="note" id="n1"></p>
    <div id="trace1wrap" hidden>${TRACE_LEGEND}<canvas class="trace" id="trace1"></canvas></div>
    <h2>R = R<sub>z</sub>(ψ) R<sub>y</sub>(θ) R<sub>x</sub>(φ)</h2><div id="m1"></div>`;
  const box = panel.querySelector("#s1");
  const mk = (key, label, color, min = -180, max = 180) =>
    slider(box, { label, min, max, step: 1, value: Math.round(toDeg(t1[key])), unit: "°", decimals: 0, color,
      onInput: (v) => { cancelAnim(); t1[key] = deg(v); update1(); } });
  t1.sl = { yaw: mk("yaw", "ψ", C3.z), pitch: mk("pitch", "θ", C3.y, -90, 90), roll: mk("roll", "φ", C3.x) };

  const b = panel.querySelector("#b1");
  button(b, "▶ Play the sequence", playSequence, { primary: true });
  button(b, "Go to gimbal lock", () => tweenTo({ ...t1, pitch: deg(88) }));
  t1.nudgeBtn = button(b, "Nudge about the locked-out axis", nudge);
  button(b, "Reset", () => tweenTo({ yaw: deg(35), pitch: deg(25), roll: deg(-20) }));
  t1.trace = makeTrace(panel.querySelector("#trace1"));

  stage.onDrag = null;
  caption.innerHTML = `The <b style="color:${C3.z}">outer ring</b> yaws about world z, the <b style="color:${C3.y}">middle ring</b> pitches about the outer ring's y, and the <b style="color:${C3.x}">inner ring</b> rolls about the middle ring's x. Each ring carries the next one: that's what "intrinsic" means.`;
  stage.onDraw = draw1;
  update1();
}

function setSliders1() {
  t1.sl.yaw.set(Math.round(toDeg(wrap(t1.yaw))));
  t1.sl.pitch.set(Math.round(toDeg(t1.pitch)));
  t1.sl.roll.set(Math.round(toDeg(wrap(t1.roll))));
}

function tweenTo(target, ms = 900) {
  cancelAnim();
  const from = { ...t1 };
  cancelAnim = animate(ms, (k) => {
    const e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;
    for (const key of ["yaw", "pitch", "roll"]) t1[key] = from[key] + wrap(target[key] - from[key]) * e;
    setSliders1();
    update1();
  });
}

function playSequence() {
  cancelAnim();
  const target = { yaw: t1.yaw, pitch: t1.pitch, roll: t1.roll };
  Object.assign(t1, { yaw: 0, pitch: 0, roll: 0 });
  const steps = ["yaw", "pitch", "roll"];
  cancelAnim = animate(3300, (k) => {
    steps.forEach((key, i) => (t1[key] = target[key] * Math.min(1, Math.max(0, k * 3 - i))));
    setSliders1();
    update1();
  });
}

/** At (near) lock, rotate the body 20° about the one direction the rig can't follow, and make the rig keep up. */
function nudge() {
  cancelAnim();
  panel.querySelector("#trace1wrap").hidden = false;
  t1.trace.clear();
  const R0 = yprToR(t1.yaw, t1.pitch, t1.roll);
  const missing = [Math.cos(t1.yaw), Math.sin(t1.yaw), 0]; // outer ring's x: ⟂ to yaw and pitch axes
  let prev = { ...t1 };
  let travel = { yaw: 0, roll: 0 };
  cancelAnim = animate(2600, (k) => {
    const R = mul(axisAngle(missing, deg(20) * k), R0);
    const a = RtoYPR(R);
    const alt = { yaw: a.yaw + Math.PI, pitch: Math.PI - a.pitch, roll: a.roll + Math.PI };
    // choose the solution closest to the rig's current angles (pitch is clamped to ±90° on a real rig)
    const d = (q) => Math.abs(wrap(q.yaw - prev.yaw)) + Math.abs(wrap(q.roll - prev.roll));
    const pick = Math.abs(alt.pitch) <= Math.PI / 2 && d(alt) < d(a) ? alt : a;
    const next = { yaw: prev.yaw + wrap(pick.yaw - prev.yaw), pitch: pick.pitch, roll: prev.roll + wrap(pick.roll - prev.roll) };
    travel.yaw += Math.abs(next.yaw - prev.yaw);
    travel.roll += Math.abs(next.roll - prev.roll);
    prev = next;
    Object.assign(t1, next);
    t1.trace.push({ ...next, yaw: wrap(next.yaw), roll: wrap(next.roll) });
    setSliders1();
    update1(`The body turned only <b>20°</b>, but to follow it the rig swung yaw by <b>${num(toDeg(travel.yaw), 0)}°</b> and roll by <b>${num(toDeg(travel.roll), 0)}°</b>. Near lock, a small motion needs huge gimbal motions.`);
  });
}

function update1(message = null) {
  const R = yprToR(t1.yaw, t1.pitch, t1.roll);
  const c = Math.abs(Math.cos(t1.pitch));
  const locked = c < 0.06;
  const m = panel.querySelector("#meter");
  m.style.width = `${Math.max(2, c * 100)}%`;
  m.style.background = c < 0.06 ? RED : c < 0.35 ? ORANGE : "#2e9d4a";
  const alignDeg = toDeg(Math.acos(Math.min(1, Math.abs(Math.sin(t1.pitch))))); // angle between yaw and roll axes
  const n = panel.querySelector("#n1");
  n.className = locked ? "note warn" : "note";
  n.innerHTML = message ?? (
    `|det J| = |cos θ| = <b>${num(c, 3)}</b>. The yaw axis and the roll axis are <b>${num(alignDeg, 1)}°</b> apart. ` +
    (locked
      ? `<span class="lock-banner">Gimbal lock:</span> yaw and roll now turn the body about the same line. Only ψ − φ matters, and one direction of rotation is out of reach. Try <i>Nudge</i>.`
      : c < 0.35 ? "Getting close: as the two axes line up, the rig loses its grip on one direction."
        : "Three independent rotation directions are available.")
  );
  t1.nudgeBtn.disabled = c > 0.2;
  panel.querySelector("#m1").innerHTML = eq(matrix(R, { decimals: 3, cls: colCls }));
  stage.draw();
}

function draw1(s) {
  s.grid({ size: 2.6, z: FLOOR });
  const Fo = rotz(t1.yaw);
  const Fm = mul(Fo, roty(t1.pitch));
  const Fi = mul(Fm, rotx(t1.roll));
  const c = Math.abs(Math.cos(t1.pitch));
  const locked = c < 0.06;

  // stand and base pivot
  s.line([0, 0, FLOOR], [0, 0, -R1 - 0.12], { color: "#7b8490", width: 6 });
  s.poly([[-0.5, -0.5, FLOOR], [0.5, -0.5, FLOOR], [0.5, 0.5, FLOOR], [-0.5, 0.5, FLOOR]], { fill: "#c9ced6", normal: [0, 0, 1] });
  s.line([0, 0, R1], [0, 0, R1 + 0.15], { color: "#7b8490", width: 6 });

  // rings: outer in its y–z plane, middle in its x–y plane, inner in its x–z plane
  ring(s, [0, 0, 0], col(Fo, 1), col(Fo, 2), R1, C3.z);
  ring(s, [0, 0, 0], col(Fm, 0), col(Fm, 1), R2, C3.y);
  ring(s, [0, 0, 0], col(Fi, 0), col(Fi, 2), R3, C3.x);
  // pivots: middle ring on outer (along Fo·y), inner ring on middle (along Fm·x)
  for (const sgn of [1, -1]) {
    s.line(scale(col(Fo, 1), sgn * R2), scale(col(Fo, 1), sgn * R1), { color: "#4a525c", width: 4 });
    s.line(scale(col(Fm, 0), sgn * R3), scale(col(Fm, 0), sgn * R2), { color: "#4a525c", width: 4 });
  }

  // rotation axes of the three gimbals
  const axisLine = (dir, color, len) => s.line(scale(dir, -len), scale(dir, len), { color, width: locked ? 2.5 : 1.5, dash: [6, 5], alpha: 0.9 });
  axisLine([0, 0, 1], locked ? RED : C3.z, 2.2);
  axisLine(col(Fo, 1), C3.y, 2.0);
  axisLine(col(Fm, 0), locked ? RED : C3.x, 2.0);

  aircraft(s, Fi, [0, 0, 0], { k: 0.85 });
  if (locked) s.text([0, 0, R1 + 0.5], "GIMBAL LOCK: yaw axis ∥ roll axis", { color: RED, font: "700 14px system-ui", bg: "rgba(255,255,255,.9)" });
}

// ==========================================================================
// Tab 2: angles from a pose

const t2 = { R: yprToR(deg(30), deg(20), deg(10)) };

function buildTab2() {
  panel.innerHTML = `
    <div class="btn-row" id="b2"></div>
    <h2>Extracted yaw–pitch–roll</h2>
    <div id="a2"></div>
    ${TRACE_LEGEND}<canvas class="trace" id="trace2"></canvas>
    <p class="note" id="n2"></p>
    <h2>The matrix you dragged</h2><div id="m2"></div>`;
  const b = panel.querySelector("#b2");
  button(b, "Nose straight down", () => tweenR(mul(rotz(deg(30)), roty(deg(90)))));
  button(b, "Nose straight up", () => tweenR(mul(rotz(deg(-40)), roty(deg(-90)))));
  button(b, "Level", () => tweenR(rotz(deg(30))));
  button(b, "Clear trace", () => t2.trace.clear());
  t2.trace = makeTrace(panel.querySelector("#trace2"));

  stage.onDrag = (dx, dy) => {
    const { right, up } = stage.camera();
    const ang = Math.hypot(dx, dy) * 0.01;
    if (ang > 0) t2.R = orthonormalize(mul(axisAngle(add(scale(up, dx), scale(right, dy)), ang), t2.R));
    update2();
    return true;
  };
  caption.innerHTML = "Drag the aircraft around. It moves smoothly, but its Euler angles don't: tip the nose through straight up or straight down and watch yaw and roll jump.";
  stage.onDraw = draw2;
  update2();
}

function tweenR(target) {
  cancelAnim();
  const R0 = t2.R;
  cancelAnim = animate(900, (k) => { t2.R = slerpR(R0, target, k); update2(); });
}

function update2() {
  const a = RtoYPR(t2.R);
  const c = Math.abs(Math.cos(a.pitch));
  const alt = { yaw: wrap(a.yaw + Math.PI), pitch: wrap(Math.PI - a.pitch), roll: wrap(a.roll + Math.PI) };
  t2.trace.push(a);
  panel.querySelector("#a2").innerHTML = `
    <div class="stats">
      <span class="hd"></span><span class="hd">solution 1</span><span class="hd">solution 2</span>
      <span class="hd" style="color:var(--z)">yaw ψ</span><span>${fmtA(a.yaw)}</span><span>${fmtA(alt.yaw)}</span>
      <span class="hd" style="color:var(--y)">pitch θ</span><span>${fmtA(a.pitch)}</span><span>${fmtA(alt.pitch)}</span>
      <span class="hd" style="color:var(--x)">roll φ</span><span>${fmtA(a.roll)}</span><span>${fmtA(alt.roll)}</span>
    </div>`;
  const n = panel.querySelector("#n2");
  n.className = c < 0.1 ? "note warn" : "note";
  n.innerHTML = c < 0.1
    ? `Pitch is ${fmtA(a.pitch)}: <b>near gimbal lock</b>. ψ and φ are barely defined here, so a tiny drag can flip them by up to 180°.` +
      (a.locked ? " At exact lock the converter sets roll = 0 and puts everything into yaw." : "")
    : `Both columns describe the <b>same orientation</b> (solution 2 has |θ| > 90°). Converters return solution 1 by convention.`;
  panel.querySelector("#m2").innerHTML = eq(matrix(t2.R, { decimals: 3, cls: colCls }));
  stage.draw();
}

function draw2(s) {
  s.grid({ size: 2.6, z: -1.4 });
  s.frame(I3(), [0, 0, 0], { size: 1.9, width: 1.6, alpha: 0.45, label: "W" });
  aircraft(s, t2.R, [0, 0, 0], { k: 1.5 });
  s.frame(t2.R, [0, 0, 0], { size: 1.35, label: "B", width: 2.5 });
}

// ==========================================================================
// Tab 3: interpolation

const PRESETS = {
  wrap: { name: "Wrap-around", a: [170, 10, 0], b: [-170, 10, 0] },
  pole: { name: "Near the pole", a: [0, 80, 0], b: [180, 80, 180] },
  general: { name: "General", a: [0, 0, 0], b: [100, 40, 70] },
};
const t3 = { preset: "pole", wrapDiffs: true, s: 1 };
const LEFT = [0, -1.7, 0], RIGHT = [0, 1.7, 0];

const ypr = (arr) => arr.map(deg);
function eulerLerp(s) {
  const [a, b] = [ypr(PRESETS[t3.preset].a), ypr(PRESETS[t3.preset].b)];
  const q = a.map((v, i) => v + (t3.wrapDiffs ? wrap(b[i] - v) : b[i] - v) * s);
  return yprToR(...q);
}
function geodesic(s) {
  const P = PRESETS[t3.preset];
  return slerpR(yprToR(...ypr(P.a)), yprToR(...ypr(P.b)), s);
}

function buildTab3() {
  panel.innerHTML = `
    <h2>Start and end orientation</h2><div class="btn-row" id="p3"></div>
    <p id="pv" style="font-family:var(--mono);font-size:.82rem"></p>
    <div id="o3"></div>
    <div class="btn-row" id="b3"></div>
    <h2>How far did each one turn?</h2><div id="st3"></div>
    <p class="note" id="n3"></p>`;
  for (const [key, P] of Object.entries(PRESETS)) button(panel.querySelector("#p3"), P.name, () => { t3.preset = key; play3(); });
  toggle(panel.querySelector("#o3"), "Wrap Euler-angle differences to (−180°, 180°]", t3.wrapDiffs, (v) => { t3.wrapDiffs = v; play3(); });
  button(panel.querySelector("#b3"), "▶ Play both", play3, { primary: true });
  stage.onDrag = null;
  caption.innerHTML = `Same start, same end. <b>Left</b>: interpolate yaw, pitch and roll linearly. <b>Right</b>: rotate about one fixed axis (the geodesic, R₀ exp(s log(R₀ᵀR₁))). Each line traces the left wingtip.`;
  stage.onDraw = draw3;
  play3();
}

function pathLength(f) {
  let total = 0, prev = f(0);
  for (let i = 1; i <= 120; i++) {
    const R = f(i / 120);
    total += angleBetween(prev, R);
    prev = R;
  }
  return total;
}

function play3() {
  cancelAnim();
  const P = PRESETS[t3.preset];
  panel.querySelector("#pv").innerHTML = `start (ψ, θ, φ) = (${P.a.join("°, ")}°)<br>end&nbsp;&nbsp; (ψ, θ, φ) = (${P.b.join("°, ")}°)`;
  const direct = angleBetween(geodesic(0), geodesic(1));
  const le = pathLength(eulerLerp), lg = pathLength(geodesic);
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd">actual separation</span><span>${fmtA(direct)}</span><span></span>
      <span class="hd" style="color:${ORANGE}">Euler lerp turned</span><span class="${le > direct * 1.05 ? "bad" : "ok"}">${fmtA(le)}</span><span></span>
      <span class="hd" style="color:${BLUE}">geodesic turned</span><span class="ok">${fmtA(lg)}</span><span></span>
    </div>`;
  panel.querySelector("#n3").innerHTML = {
    wrap: t3.wrapDiffs
      ? "With wrapping, the Euler lerp takes the short way here, because only yaw changes. Untick the box to see the classic 340° detour."
      : "Without wrapping, yaw runs from 170° all the way down to −170°: a 340° detour for a 20° turn.",
    pole: "The orientations are only 20° apart (the nose tips across the pole), yet yaw and roll must each sweep 180°. Near the pole those two sweeps nearly cancel, because they turn about almost the same axis. So the aircraft only wobbles, while its angles change 9× faster than the body turns: the same rate blow-up the simulation shows.",
    general: "Away from the singularity the damage is milder: the Euler lerp takes a curved path that is about 8% longer and turns at an uneven rate. The geodesic turns at a constant rate about one axis.",
  }[t3.preset];
  cancelAnim = animate(3200, (k) => { t3.s = k; stage.draw(); });
}

function draw3(s) {
  s.grid({ size: 3, z: -1.3 });
  for (const [f, o, label, color] of [[eulerLerp, LEFT, "Euler-angle lerp", ORANGE], [geodesic, RIGHT, "geodesic (axis–angle)", BLUE]]) {
    aircraft(s, f(0), o, { ghost: true, k: 1.1 });
    aircraft(s, f(1), o, { ghost: true, k: 1.1 });
    const pts = [];
    // trace the left wingtip: it shows twisting that a nose trace would miss
    for (let i = 0; i <= 60; i++) pts.push(add(o, apply(f((i / 60) * t3.s), [0.09, 0.86, 0])));
    s.path(pts, { color, width: 3 });
    aircraft(s, f(t3.s), o, { k: 1.1 });
    s.text(add(o, [0, 0, 1.45]), label, { color, font: "700 14px system-ui", bg: "rgba(255,255,255,.88)" });
  }
}

// ==========================================================================

const builders = [buildTab1, buildTab2, buildTab3];
const views = [
  { yaw: deg(32), pitch: deg(18), dist: 7.2, target: [0, 0, -0.2] },
  { yaw: deg(35), pitch: deg(22), dist: 6.4, target: [0, 0, 0] },
  { yaw: deg(14), pitch: deg(20), dist: 7.6, target: [0, 0, 0] },
];
const selectTab = tabs(document.getElementById("tabs"), ["Gimbal rig", "Angles from a pose", "Interpolation"], (i) => {
  cancelAnim();
  Object.assign(stage, views[i]);
  builders[i]();
});

selectTab({ "#pose": 1, "#interp": 2 }[location.hash] ?? 0);
reportHeight();
