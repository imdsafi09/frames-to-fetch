// Frame Explorer: Lesson 1.1
//   Tab 1  "One point, two frames"  ᵂp = ᵂT_B · ᴮp
//   Tab 2  "Chaining frames"        ᵂT_S = ᵂT_R · ᴿT_S  (the lidar problem)
//   Tab 3  "Order matters"          T·M (moving frame) vs M·T (fixed frame)

import { se2, mul, inv, apply, applyDir, angle, deg, toDeg, wrap, identity } from "../../../assets/js/lib/se2.js";
import { Stage, COLORS, hexAlpha } from "../../../assets/js/lib/stage2d.js";
import { sym, matrix, vector, seCls, num, slider, tabs, toggle, button, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const stage = new Stage(document.getElementById("stage"), { scale: 85, center: [1.6, 1.2] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");

const LEGEND = `<div class="legend"><span><i style="background:#6a3fb5"></i>rotation R</span><span><i style="background:#b4621b"></i>translation t</span></div>`;

// --------------------------------------------------------------------------
// Shared drawing helpers

/** Ring handle at the tip of a frame's x axis: dragging it sets the frame's angle. */
function rotationHandle(getT, setTheta, size = 0.8, color = COLORS.x) {
  return {
    ring: true,
    radius: 8,
    color,
    get: () => apply(getT(), [size, 0]),
    set: (q) => {
      const o = apply(getT(), [0, 0]);
      setTheta(Math.atan2(q[1] - o[1], q[0] - o[0]));
    },
  };
}

function drawRobot(s, T, { color = COLORS.ink2, alpha = 1, r = 0.32 } = {}) {
  const ring = [];
  for (let i = 0; i <= 36; i++) {
    const a = (i / 36) * Math.PI * 2;
    ring.push(apply(T, [r * Math.cos(a), r * Math.sin(a)]));
  }
  s.poly(ring, { stroke: color, fill: hexAlpha(color, 0.08), width: 1.5, alpha });
  // wheels
  for (const side of [1, -1]) {
    s.poly(
      [[-0.12, side * r * 0.82], [0.12, side * r * 0.82], [0.12, side * r * 1.02], [-0.12, side * r * 1.02]].map((p) => apply(T, p)),
      { stroke: null, fill: color, alpha: alpha * 0.8 },
    );
  }
  // heading wedge
  s.poly([[r * 0.95, 0], [r * 0.55, 0.1], [r * 0.55, -0.1]].map((p) => apply(T, p)), { stroke: null, fill: color, alpha });
}

function eq(...parts) {
  return `<div class="eq">${parts.join("")}</div>`;
}
const op = (s) => `<span class="op">${s}</span>`;
const hom = (p) => [p[0], p[1], 1];

// --------------------------------------------------------------------------
// Tab 1: one point, two frames

const t1 = {
  B: { theta: deg(30), x: 1.6, y: 0.9 },
  p: [2.9, 2.3],
  showProj: true,
  showInv: false,
};
const T_WB = () => se2(t1.B.theta, t1.B.x, t1.B.y);

function buildTab1() {
  panel.innerHTML = `<h2>Pose of {B} in {W}</h2><div id="s1"></div>`;
  const box = panel.querySelector("#s1");
  t1.sl = {
    theta: slider(box, { label: "θ", min: -180, max: 180, step: 1, value: toDeg(t1.B.theta), unit: "°", decimals: 0, onInput: (v) => { t1.B.theta = deg(v); update1(); } }),
    x: slider(box, { label: "t<sub>x</sub>", min: -2, max: 5, step: 0.05, value: t1.B.x, unit: " m", onInput: (v) => { t1.B.x = v; update1(); } }),
    y: slider(box, { label: "t<sub>y</sub>", min: -2, max: 4, step: 0.05, value: t1.B.y, unit: " m", onInput: (v) => { t1.B.y = v; update1(); } }),
  };
  panel.insertAdjacentHTML("beforeend", `
    <h2>The transform</h2>${LEGEND}<div id="m1"></div>
    <p class="note" id="n1"></p>
    <h2>Mapping the point</h2><div id="e1"></div>
    <div id="o1"></div><div id="inv1"></div>`);
  const opts = panel.querySelector("#o1");
  toggle(opts, "Show ᴮp's components along B's axes", t1.showProj, (v) => { t1.showProj = v; update1(); });
  toggle(opts, "Show the inverse ᴮT<sub>W</sub>", t1.showInv, (v) => { t1.showInv = v; update1(); });

  stage.handles = [];
  stage.addHandle({ get: () => [t1.B.x, t1.B.y], set: ([x, y]) => { t1.B.x = x; t1.B.y = y; update1(true); } });
  stage.addHandle(rotationHandle(T_WB, (th) => { t1.B.theta = th; update1(true); }));
  stage.addHandle({ color: COLORS.point, get: () => t1.p, set: (q) => { t1.p = q; update1(); } });

  caption.innerHTML = "Drag the <b>blue dot</b> to move {B}, the <b>red ring</b> to rotate it, and the <b>purple point</b> anywhere.";
  stage.onDraw = draw1;
  update1();
}

function update1(fromDrag = false) {
  const T = T_WB();
  const Bp = apply(inv(T), t1.p);
  if (fromDrag) {
    t1.sl.theta.set(Math.round(toDeg(t1.B.theta)));
    t1.sl.x.set(t1.B.x);
    t1.sl.y.set(t1.B.y);
  }
  panel.querySelector("#m1").innerHTML = eq(sym("W", "T", "B"), op("="), matrix(T, { cls: seCls }));
  const c = Math.cos(t1.B.theta), s = Math.sin(t1.B.theta);
  panel.querySelector("#n1").innerHTML =
    `Column 1 is x<sub>B</sub> in {W}: (${num(c)}, ${num(s)}). Column 2 is y<sub>B</sub>: (${num(-s)}, ${num(c)}). ` +
    `Column 3 is B's origin: (${num(t1.B.x)}, ${num(t1.B.y)}).`;
  panel.querySelector("#e1").innerHTML =
    eq(sym("W", "p", "", { bold: true }), op("="), sym("W", "T", "B"), sym("B", "p", "", { bold: true })) +
    eq(vector(hom(t1.p)), op("="), matrix(T, { cls: seCls }), vector(hom(Bp)));
  panel.querySelector("#inv1").innerHTML = t1.showInv
    ? `<h2>Inverse: going back</h2>` +
      eq(sym("B", "T", "W"), op("="), matrix(inv(T), { cls: seCls })) +
      `<p class="note">Rotation block is R<sup>T</sup>. Translation is −R<sup>T</sup>t = (${num(inv(T)[0][2])}, ${num(inv(T)[1][2])}), <b>not</b> −t = (${num(-t1.B.x)}, ${num(-t1.B.y)}).</p>` +
      eq(sym("B", "p", "", { bold: true }), op("="), sym("B", "T", "W"), sym("W", "p", "", { bold: true }), op("="), vector(hom(Bp)))
    : "";
  stage.draw();
}

function draw1(s) {
  const T = T_WB();
  const Bp = apply(inv(T), t1.p);
  const o = [t1.B.x, t1.B.y];
  s.grid();
  s.frame(identity(), { label: "W", size: 1, labelColor: COLORS.ink });

  // vectors from each origin to the point
  s.arrow([0, 0], t1.p, { color: hexAlpha(COLORS.ink, 0.35), width: 1.5, dash: [5, 4] });
  s.arrow(o, t1.p, { color: hexAlpha(COLORS.point, 0.55), width: 1.5, dash: [5, 4] });

  if (t1.showProj) {
    const corner = apply(T, [Bp[0], 0]);
    s.line(o, corner, { color: COLORS.x, width: 3, alpha: 0.35 });
    s.line(corner, t1.p, { color: COLORS.y, width: 3, alpha: 0.35 });
    const along = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
    // Label the components below/right of their segments, away from the axis handles and point labels.
    const nrm = applyDir(T, [0, -1]);
    s.text(along(o, corner, 0.5), `u = ${num(Bp[0])}`, { color: COLORS.x, align: "center", offset: [nrm[0] * 28, -nrm[1] * 28], font: "600 12px system-ui", bg: "rgba(255,255,255,.85)" });
    s.text(along(corner, t1.p, 0.45), `v = ${num(Bp[1])}`, { color: COLORS.y, align: "center", offset: [-nrm[1] * 30, -nrm[0] * 30], font: "600 12px system-ui", bg: "rgba(255,255,255,.85)" });
  }

  s.frame(T, { label: "B", size: 0.8, labelColor: COLORS.accent });
  s.angleArc(o, 0, t1.B.theta, { r: 0.45, label: "θ" });
  s.line(o, [o[0] + 0.6, o[1]], { color: COLORS.ink3, width: 1, dash: [3, 3] });

  s.text(t1.p, `ᵂp = (${num(t1.p[0])}, ${num(t1.p[1])})`, { offset: [14, -12], font: "600 12.5px system-ui", bg: "rgba(255,255,255,.85)" });
  s.text(t1.p, `ᴮp = (${num(Bp[0])}, ${num(Bp[1])})`, { offset: [14, 9], font: "600 12.5px system-ui", color: COLORS.point, bg: "rgba(255,255,255,.85)" });
}

// --------------------------------------------------------------------------
// Tab 2: chaining frames (world → robot → sensor → point)

const t2 = {
  R: { theta: deg(90), x: 2, y: 1 }, // robot in world
  S: { theta: 0, x: 0.3, y: 0 }, // sensor on robot
  hit: { r: 2, b: 0 }, // lidar return in sensor frame (range, bearing)
};
const T_WR = () => se2(t2.R.theta, t2.R.x, t2.R.y);
const T_RS = () => se2(t2.S.theta, t2.S.x, t2.S.y);
const T_WS = () => mul(T_WR(), T_RS());
const Sp = () => [t2.hit.r * Math.cos(t2.hit.b), t2.hit.r * Math.sin(t2.hit.b)];

function buildTab2() {
  panel.innerHTML = `
    <h2>Robot in world: ${sym("W", "T", "R")}</h2><div id="sR"></div>
    <h2>Sensor on robot: ${sym("R", "T", "S")}</h2><div id="sS"></div>
    <h2>Lidar return in {S}</h2><div id="sP"></div>
    <div class="btn-row" id="b2"></div>
    <h2>The chain</h2>${LEGEND}<div id="e2"></div>
    <p class="note" id="n2"></p>`;
  const mk = (box, obj, key, label, min, max, step, isAngle, unit = " m") =>
    slider(panel.querySelector(box), {
      label, min, max, step,
      value: isAngle ? toDeg(obj[key]) : obj[key],
      unit: isAngle ? "°" : unit, decimals: isAngle ? 0 : 2,
      onInput: (v) => { obj[key] = isAngle ? deg(v) : v; update2(); },
    });
  t2.sl = {
    Rt: mk("#sR", t2.R, "theta", "θ", -180, 180, 1, true),
    Rx: mk("#sR", t2.R, "x", "x", -1, 5, 0.05),
    Ry: mk("#sR", t2.R, "y", "y", -1, 4, 0.05),
    St: mk("#sS", t2.S, "theta", "θ", -180, 180, 1, true),
    Sx: mk("#sS", t2.S, "x", "x", -0.6, 0.6, 0.01),
    Sy: mk("#sS", t2.S, "y", "y", -0.6, 0.6, 0.01),
    r: mk("#sP", t2.hit, "r", "r", 0.1, 4, 0.05),
    b: mk("#sP", t2.hit, "b", "β", -180, 180, 1, true),
  };
  button(panel.querySelector("#b2"), "Load the lesson's worked example", () => {
    Object.assign(t2.R, { theta: deg(90), x: 2, y: 1 });
    Object.assign(t2.S, { theta: 0, x: 0.3, y: 0 });
    Object.assign(t2.hit, { r: 2, b: 0 });
    update2(true);
  });
  button(panel.querySelector("#b2"), "Mount the sensor sideways", () => {
    Object.assign(t2.S, { theta: deg(-90), x: 0, y: -0.25 });
    update2(true);
  });

  stage.handles = [];
  stage.addHandle({ get: () => [t2.R.x, t2.R.y], set: ([x, y]) => { t2.R.x = x; t2.R.y = y; update2(true); } });
  // Robot rotation "tail" handle behind the robot, so it never sits on the sensor's handles.
  stage.addHandle({
    ring: true, radius: 8, color: COLORS.ink2,
    get: () => apply(T_WR(), [-0.5, 0]),
    set: (q) => { t2.R.theta = Math.atan2(t2.R.y - q[1], t2.R.x - q[0]); update2(true); },
  });
  stage.addHandle({
    radius: 7, color: "#0e8a8a",
    get: () => apply(T_WS(), [0, 0]),
    set: (q) => { const [x, y] = apply(inv(T_WR()), q); t2.S.x = clamp(x, -0.6, 0.6); t2.S.y = clamp(y, -0.6, 0.6); update2(true); },
  });
  stage.addHandle(rotationHandle(T_WS, (th) => { t2.S.theta = wrap(th - t2.R.theta); update2(true); }, 0.45, "#0e8a8a"));
  stage.addHandle({
    color: COLORS.point,
    get: () => apply(T_WS(), Sp()),
    set: (q) => { const [x, y] = apply(inv(T_WS()), q); t2.hit.r = clamp(Math.hypot(x, y), 0.1, 4); t2.hit.b = Math.atan2(y, x); update2(true); },
  });

  caption.innerHTML = "The lidar measures the purple point in <b>its own frame {S}</b>. Chain the transforms to find it on the map. Drag the robot (grey ring behind it rotates it), the teal sensor, or the point.";
  stage.onDraw = draw2;
  update2();
}

function update2(fromDrag = false) {
  if (fromDrag) {
    const sl = t2.sl;
    sl.Rt.set(Math.round(toDeg(wrap(t2.R.theta)))); sl.Rx.set(t2.R.x); sl.Ry.set(t2.R.y);
    sl.St.set(Math.round(toDeg(wrap(t2.S.theta)))); sl.Sx.set(t2.S.x); sl.Sy.set(t2.S.y);
    sl.r.set(t2.hit.r); sl.b.set(Math.round(toDeg(t2.hit.b)));
  }
  const WR = T_WR(), RS = T_RS(), WS = mul(WR, RS);
  const sp = Sp(), wp = apply(WS, sp);
  panel.querySelector("#e2").innerHTML =
    eq(sym("W", "T", "R"), op("="), matrix(WR, { cls: seCls })) +
    eq(sym("R", "T", "S"), op("="), matrix(RS, { cls: seCls })) +
    eq(sym("W", "T", "S"), op("="), sym("W", "T", "R"), sym("R", "T", "S"), op("="), matrix(WS, { cls: seCls })) +
    eq(sym("W", "p", "", { bold: true }), op("="), sym("W", "T", "S"), sym("S", "p", "", { bold: true }), op("="), matrix(WS, { cls: seCls }), vector(hom(sp))) +
    eq(op("="), vector(hom(wp)));
  panel.querySelector("#n2").innerHTML =
    `The obstacle is at <b>(${num(wp[0])}, ${num(wp[1])})</b> on the map. ` +
    `Notice that ${sym("W", "T", "S")} has angle θ<sub>R</sub> + θ<sub>S</sub> = ${num(toDeg(wrap(angle(WS))), 0)}°: in 2D, the angles of a chain simply add up. The translations don't.`;
  stage.draw();
}

function draw2(s) {
  const WR = T_WR(), WS = T_WS();
  const sOrigin = apply(WS, [0, 0]);
  const wp = apply(WS, Sp());
  s.grid();
  s.frame(identity(), { label: "W", size: 1 });
  drawRobot(s, WR, { color: COLORS.ink2 });
  // lever arm robot → sensor, in robot frame
  s.line(apply(WR, [0, 0]), sOrigin, { color: "#0e8a8a", width: 2, alpha: 0.6 });
  // sensor body
  s.poly([[-0.07, -0.06], [0.07, -0.06], [0.07, 0.06], [-0.07, 0.06]].map((p) => apply(WS, p)), { stroke: "#0e8a8a", fill: "rgba(14,138,138,.25)" });
  // beam
  s.line(sOrigin, wp, { color: COLORS.point, width: 2, dash: [6, 4], alpha: 0.8 });
  s.frame(WR, { label: "R", size: 0.8, labelColor: COLORS.ink2 });
  s.frame(WS, { label: "S", size: 0.45, width: 2, labelColor: "#0e8a8a", axisLabels: false });
  s.text(wp, `ˢp = (${num(Sp()[0])}, ${num(Sp()[1])})`, { offset: [14, -12], color: COLORS.point, font: "600 12.5px system-ui", bg: "rgba(255,255,255,.85)" });
  s.text(wp, `ᵂp = (${num(wp[0])}, ${num(wp[1])})`, { offset: [14, 9], font: "600 12.5px system-ui", bg: "rgba(255,255,255,.85)" });
}

// --------------------------------------------------------------------------
// Tab 3: order matters (post- vs pre-multiplication)

const t3 = {
  T0: { theta: deg(60), x: 2, y: 1 },
  M: { theta: deg(90), x: 1.2, y: 0 },
  k: 1, // animation progress 0..1
  cancel: null,
};
const T0 = () => se2(t3.T0.theta, t3.T0.x, t3.T0.y);
const Mk = (k) => se2(t3.M.theta * k, t3.M.x * k, t3.M.y * k);
const POST = "#2457d6", PRE = "#d9822b";

function buildTab3() {
  panel.innerHTML = `
    <h2>Starting pose T</h2><div id="s3a"></div>
    <h2>Motion M = Trans(dx, dy) · Rot(φ)</h2><div id="s3b"></div>
    <div class="btn-row" id="presets"></div>
    <div class="btn-row" id="play"></div>
    <h2>Results</h2><div id="e3"></div>
    <p class="note" id="n3"></p>`;
  const mk = (box, obj, key, label, min, max, step, isAngle) =>
    slider(panel.querySelector(box), {
      label, min, max, step, value: isAngle ? toDeg(obj[key]) : obj[key],
      unit: isAngle ? "°" : " m", decimals: isAngle ? 0 : 2,
      onInput: (v) => { obj[key] = isAngle ? deg(v) : v; stop3(); t3.k = 1; update3(); },
    });
  t3.sl = {
    a: mk("#s3a", t3.T0, "theta", "θ", -180, 180, 1, true),
    b: mk("#s3a", t3.T0, "x", "x", -1, 4, 0.05),
    c: mk("#s3a", t3.T0, "y", "y", -1, 4, 0.05),
    d: mk("#s3b", t3.M, "x", "dx", -2, 2, 0.05),
    e: mk("#s3b", t3.M, "y", "dy", -2, 2, 0.05),
    f: mk("#s3b", t3.M, "theta", "φ", -180, 180, 1, true),
  };
  const preset = (name, m) => button(panel.querySelector("#presets"), name, () => {
    Object.assign(t3.M, m);
    t3.sl.d.set(m.x); t3.sl.e.set(m.y); t3.sl.f.set(Math.round(toDeg(m.theta)));
    play3();
  });
  preset("Drive forward 1.5 m", { x: 1.5, y: 0, theta: 0 });
  preset("Turn 90° on the spot", { x: 0, y: 0, theta: deg(90) });
  preset("Forward + turn", { x: 1.2, y: 0, theta: deg(90) });
  t3.playBtn = button(panel.querySelector("#play"), "▶ Play motion", play3, { primary: true });

  stage.handles = [];
  stage.addHandle({ get: () => [t3.T0.x, t3.T0.y], set: ([x, y]) => { t3.T0.x = x; t3.T0.y = y; t3.sl.b.set(x); t3.sl.c.set(y); update3(); } });
  stage.addHandle(rotationHandle(T0, (th) => { t3.T0.theta = th; t3.sl.a.set(Math.round(toDeg(th))); update3(); }, 0.6));

  caption.innerHTML = `Same motion M, two orders. <b style="color:${POST}">T·M</b> moves in the robot's own frame. <b style="color:${PRE}">M·T</b> moves in the world frame, so its rotation swings around the world origin.`;
  stage.onDraw = draw3;
  update3();
}

function stop3() {
  t3.cancel?.();
  t3.cancel = null;
}

function play3() {
  stop3();
  t3.k = 0;
  t3.cancel = animate(1800, (k) => { t3.k = k; update3(); }, () => { t3.cancel = null; });
}

function update3() {
  const T = T0(), M = Mk(1);
  panel.querySelector("#e3").innerHTML =
    `<p><b style="color:${POST}">Post-multiply: T·M</b> (moving frame)</p>` + eq(matrix(mul(T, M), { cls: seCls })) +
    `<p><b style="color:${PRE}">Pre-multiply: M·T</b> (fixed frame)</p>` + eq(matrix(mul(M, T), { cls: seCls }));
  const a = mul(T, M), b = mul(M, T);
  const same = Math.hypot(a[0][2] - b[0][2], a[1][2] - b[1][2]) < 1e-6 && Math.abs(wrap(angle(a) - angle(b))) < 1e-6;
  const n = panel.querySelector("#n3");
  n.className = same ? "note good" : "note warn";
  n.innerHTML = same
    ? "Here both orders agree. That only happens in special cases: T = I (robot at the origin facing +x), both T and M pure rotations about the origin, or both pure translations."
    : "The two results differ. Rotation and translation don't commute: <b>T·M</b> reads M in the robot's frame (odometry, \"drive forward\"), while <b>M·T</b> reads M in the world frame.";
  stage.draw();
}

function draw3(s) {
  const T = T0();
  s.grid();
  s.frame(identity(), { label: "W", size: 1 });

  // traced paths
  const N = 40, post = [], pre = [];
  for (let i = 0; i <= N; i++) {
    const k = (i / N) * t3.k;
    post.push(apply(mul(T, Mk(k)), [0, 0]));
    pre.push(apply(mul(Mk(k), T), [0, 0]));
  }
  s.poly(post, { stroke: POST, closed: false, width: 2, dash: [5, 4], alpha: 0.7 });
  s.poly(pre, { stroke: PRE, closed: false, width: 2, dash: [5, 4], alpha: 0.7 });
  if (Math.abs(t3.M.theta) > 1e-6) s.dot([0, 0], { r: 4, color: PRE, alpha: 0.6 });

  drawRobot(s, T, { color: COLORS.ink3, alpha: 0.6 });
  s.frame(T, { label: "T", size: 0.6, alpha: 0.6, axisLabels: false });

  const Tpost = mul(T, Mk(t3.k)), Tpre = mul(Mk(t3.k), T);
  drawRobot(s, Tpre, { color: PRE });
  s.frame(Tpre, { size: 0.6, axisLabels: false });
  s.text(apply(Tpre, [0, 0]), "M·T", { color: PRE, font: "700 13px system-ui", offset: [0, 34], align: "center", bg: "rgba(255,255,255,.85)" });
  drawRobot(s, Tpost, { color: POST });
  s.frame(Tpost, { size: 0.6, axisLabels: false });
  s.text(apply(Tpost, [0, 0]), "T·M", { color: POST, font: "700 13px system-ui", offset: [0, -34], align: "center", bg: "rgba(255,255,255,.85)" });
}

// --------------------------------------------------------------------------

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const builders = [buildTab1, buildTab2, buildTab3];
const views = [
  { scale: 85, center: [1.6, 1.2] },
  { scale: 85, center: [2.0, 2.0] },
  { scale: 70, center: [1.5, 1.6] },
];
const selectTab = tabs(document.getElementById("tabs"), ["One point, two frames", "Chaining frames", "Order matters"], (i) => {
  stop3();
  stage.scale = views[i].scale;
  stage.center = [...views[i].center];
  builders[i]();
});

const start = { "#chain": 1, "#order": 2 }[location.hash] ?? 0;
selectTab(start);
reportHeight();
