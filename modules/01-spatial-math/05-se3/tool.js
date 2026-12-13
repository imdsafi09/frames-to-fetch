// Transform Tree: Lesson 1.5
//   Tab 1  "Tree"           a mobile manipulator's frames; look up the transform between any two
//   Tab 2  "Lever arm"      how a small angle error (calibration or timing) grows with distance
//   Tab 3  "Interpolation"  decoupled (straight line + geodesic) vs screw interpolation of a pose

import { deg, toDeg, add, sub, scale, cross, dot, norm, normalize, I3, rotx, roty, rotz, mul as mulR, col, apply, axisAngle, yprToR } from "../../../assets/js/lib/so3.js";
import { make, mul, inv, trans, rotOf, transOf, point, logSE3, screwInterp, decoupledInterp } from "../../../assets/js/lib/se3.js";
import { Stage3D, C3 } from "../../../assets/js/lib/stage3d.js";
import { matrix, num, slider, tabs, button, segmented, reportHeight, animate, sym } from "../../../assets/js/lib/ui.js";

const stage = new Stage3D(document.getElementById("stage"), { yaw: deg(-60), pitch: deg(24), dist: 5 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");

const RED = "#b3261e", ORANGE = "#d9822b", BLUE = "#2457d6", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", PATH = "#e08a1e";
const seCls4 = (i, j) => (i === 3 ? "h" : j === 3 ? "t" : "r");
const eq = (...parts) => `<div class="eq">${parts.join("")}</div>`;
let cancelAnim = () => {};

function drawChart(canvas, { series, xmax, ymax, cursor = null, xlabel = "", ylabel = "" }) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const L = 8, B = 16, T = 14;
  const X = (x) => L + (x / xmax) * (w - L - 8), Y = (y) => h - B - (y / ymax) * (h - B - T);
  ctx.strokeStyle = "#c9ced6";
  ctx.beginPath();
  ctx.moveTo(L, Y(0));
  ctx.lineTo(w - 8, Y(0));
  ctx.stroke();
  ctx.fillStyle = "#9aa2ad";
  ctx.font = "10px system-ui";
  ctx.fillText(ylabel, L + 2, 10);
  ctx.textAlign = "right";
  ctx.fillText(xlabel, w - 8, h - 3);
  ctx.textAlign = "left";
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width ?? 2;
    ctx.setLineDash(s.dash ?? []);
    ctx.beginPath();
    s.xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(Math.min(s.ys[i], ymax * 1.05))) : ctx.moveTo(X(x), Y(s.ys[i]))));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  if (cursor) {
    ctx.fillStyle = cursor.color;
    ctx.beginPath();
    ctx.arc(X(cursor.x), Y(Math.min(cursor.y, ymax * 1.05)), 4.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

// ==========================================================================
// Tab 1: the transform tree

const NAMES = {
  map: "map", base: "base", shoulder: "shoulder", elbow: "elbow", wrist: "wrist",
  camera: "camera", optical: "camera_optical", table: "table", tag: "tag",
};
const PARENT = { base: "map", shoulder: "base", elbow: "shoulder", wrist: "elbow", camera: "wrist", optical: "camera", table: "map", tag: "table" };
const STATIC = new Set(["camera", "optical", "table", "tag"]);
const R_BODY_OPT = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]];
const t1 = { bx: 0.1, byaw: 15, q0: 0, q1: -45, q2: 50, q3: 0, target: "optical", source: "tag" };

/** Each frame's pose in its parent. */
function links() {
  return {
    base: make(rotz(deg(t1.byaw)), [t1.bx, 0, 0]),
    shoulder: mul(trans(0.1, 0, 0.45), make(mulR(rotz(deg(t1.q0)), roty(deg(t1.q1))))),
    elbow: mul(trans(0.45, 0, 0), make(roty(deg(t1.q2)))),
    wrist: mul(trans(0.4, 0, 0), make(roty(deg(t1.q3)))),
    camera: mul(trans(0.03, 0, 0.07), make(roty(deg(8)))),
    optical: make(R_BODY_OPT),
    table: trans(1.45, 0.35, 0.7),
    tag: make(rotz(deg(30)), [0, 0, 0.005]),
  };
}

/** Frames from f up to the root, f first. */
function upPath(f) {
  const p = [f];
  while (PARENT[f]) p.push((f = PARENT[f]));
  return p;
}

function worldPoses(L) {
  const T = { map: make() };
  const get = (f) => T[f] ?? (T[f] = mul(get(PARENT[f]), L[f]));
  Object.keys(NAMES).forEach(get);
  return T;
}

function lookupPath(target, source) {
  const a = upPath(target), b = upPath(source);
  const lca = a.find((f) => b.includes(f));
  return { up: a.slice(0, a.indexOf(lca)), down: b.slice(0, b.indexOf(lca)).reverse(), lca };
}

function buildTab1() {
  const opts = Object.entries(NAMES).map(([k, n]) => `<option value="${k}">${n}</option>`).join("");
  panel.innerHTML = `
    <h2>Look up a transform</h2>
    <div class="pick">
      <label for="tg">target</label><select id="tg">${opts}</select>
      <label for="sc">source</label><select id="sc">${opts}</select>
    </div>
    <div class="btn-row" id="pre1"></div>
    <div class="chain" id="chain"></div>
    <div id="m1"></div>
    <p class="note" id="n1"></p>
    <h2>The tree</h2>
    <div class="tree" id="tree"></div>
    <h2>Move the robot</h2><div id="s1"></div>`;
  const tg = panel.querySelector("#tg"), sc = panel.querySelector("#sc");
  tg.value = t1.target;
  sc.value = t1.source;
  tg.onchange = () => { t1.target = tg.value; update1(); };
  sc.onchange = () => { t1.source = sc.value; update1(); };
  const pre = (label, a, b) => button(panel.querySelector("#pre1"), label, () => { t1.target = tg.value = a; t1.source = sc.value = b; update1(); });
  pre("What the camera sees", "optical", "tag");
  pre("Tag in the map", "map", "tag");
  pre("Camera in the base", "base", "camera");
  const box = panel.querySelector("#s1");
  const mk = (key, label, min, max, unit = "°", step = 1, decimals = 0) =>
    slider(box, { label, min, max, step, value: t1[key], unit, decimals, onInput: (v) => { t1[key] = v; update1(); } });
  mk("bx", "x", -0.6, 0.6, " m", 0.01, 2);
  mk("byaw", "ψ", -90, 90);
  mk("q0", "q₀", -90, 90);
  mk("q1", "q₁", -90, 60);
  mk("q2", "q₂", 0, 150);
  mk("q3", "q₃", -90, 120);
  box.insertAdjacentHTML("beforeend", `<p class="note">x, ψ: the mobile base in the map · q₀: arm yaw · q₁: shoulder · q₂: elbow · q₃: wrist. Positive pitch tips a link down.</p>`);
  stage.onDrag = null;
  caption.innerHTML = `Every frame stores its pose relative to <b>one parent</b>. To relate any two frames, go up from one to their common ancestor and down to the other. The <b style="color:${PATH}">orange path</b> shows the links used; the dashed arrow is the translation of the result.`;
  stage.onDraw = draw1;
  update1();
}

function chainHTML(up, down) {
  const link = (f) => sym(NAMES[PARENT[f]], "T", NAMES[f]);
  const upPart = up.length ? `<span class="inv">(${[...up].reverse().map(link).join(" ")})<sup>−1</sup></span>` : "";
  const downPart = down.map(link).join(" ");
  return upPart || downPart ? `${upPart} ${downPart}` : "I (same frame)";
}

function update1() {
  const L = links(), W = worldPoses(L);
  const { up, down, lca } = lookupPath(t1.target, t1.source);
  t1.path = { up, down, lca };
  const T = mul(inv(W[t1.target]), W[t1.source]);
  panel.querySelector("#chain").innerHTML = `${sym(NAMES[t1.target], "T", NAMES[t1.source])} = ${chainHTML(up, down)}`;
  panel.querySelector("#m1").innerHTML = eq(matrix(T, { decimals: 3, cls: seCls4 }));
  const moving = [...up, ...down].filter((f) => !STATIC.has(f)).map((f) => NAMES[f]);
  const d = norm(transOf(T));
  panel.querySelector("#n1").innerHTML = (t1.target === t1.source ? "A frame relative to itself is the identity. " :
    `Common ancestor: <b>${NAMES[lca]}</b>. Links on the way up are inverted (red). ${NAMES[t1.source]}'s origin is <b>${num(d, 3)} m</b> from ${NAMES[t1.target]}'s. `) +
    (moving.length ? `This result changes when you move: ${moving.join(", ")}.` : "Every link on this path is static, so the result never changes.");

  // tree diagram
  const onPath = new Set([...up, ...down, lca]);
  const kids = (f) => Object.keys(PARENT).filter((c) => PARENT[c] === f);
  const lines = [];
  const walk = (f, prefix, last, root) => {
    const cls = [onPath.has(f) && t1.target !== t1.source ? "on" : "", f === t1.target || f === t1.source ? "end" : ""].join(" ");
    const tagTxt = root ? "" : STATIC.has(f) ? ' <span class="st">static</span>' : ' <span class="st">moves</span>';
    lines.push(`${prefix}${root ? "" : last ? "└─ " : "├─ "}<span class="${cls}">${NAMES[f]}</span>${tagTxt}`);
    const ks = kids(f);
    ks.forEach((k, i) => walk(k, prefix + (root ? "" : last ? "   " : "│  "), i === ks.length - 1, false));
  };
  walk("map", "", true, true);
  panel.querySelector("#tree").innerHTML = lines.join("\n");
  stage.draw();
}

function draw1(s) {
  s.grid({ size: 2.5, step: 0.5, z: 0 });
  const L = links(), W = worldPoses(L);
  const o = (f) => transOf(W[f]);
  // mobile base and table
  s.box(rotOf(W.base), add(o("base"), apply(rotOf(W.base), [0, 0, 0.17])), [0.55, 0.42, 0.3], { tint: "#dde3ec" });
  s.box(I3(), add(o("table"), [0, 0, -0.02]), [0.7, 0.55, 0.04], { tint: "#e8dcc8" });
  s.box(I3(), add(o("table"), [0, 0, -0.36]), [0.08, 0.08, 0.66], { tint: "#d8ccb6" });
  s.box(rotOf(W.tag), o("tag"), [0.16, 0.16, 0.006], { tint: "#2b2f36" });
  // arm
  s.line(add(o("base"), apply(rotOf(W.base), [0.1, 0, 0.3])), o("shoulder"), { color: "#7b8490", width: 7 });
  s.line(o("shoulder"), o("elbow"), { color: "#7b8490", width: 7 });
  s.line(o("elbow"), o("wrist"), { color: "#7b8490", width: 6 });
  s.line(o("wrist"), o("camera"), { color: "#7b8490", width: 4 });
  s.box(rotOf(W.camera), o("camera"), [0.05, 0.09, 0.05], { tint: "#4a525c" });

  // path highlight
  const { up, down } = t1.path;
  for (const f of [...up, ...down]) s.line(o(f), o(PARENT[f]), { color: PATH, width: 4, alpha: 0.85 });
  if (t1.target !== t1.source) s.arrow(o(t1.target), o(t1.source), { color: PURPLE, width: 1.6, dash: [6, 5] });

  const ends = new Set([t1.target, t1.source]);
  const onPath = new Set([...up, ...down, t1.path.lca]);
  for (const f of Object.keys(NAMES)) {
    const big = ends.has(f);
    s.frame(rotOf(W[f]), o(f), { size: big ? 0.24 : 0.13, width: big ? 2.6 : 1.4, alpha: big ? 1 : onPath.has(f) ? 0.75 : 0.35, axisLabels: false });
    s.text(add(o(f), [0, 0, big ? 0.13 : 0.09]), NAMES[f], {
      color: big ? "#1b1f24" : "#4a525c", font: big ? "700 12px system-ui" : "11px system-ui",
      bg: big ? "rgba(255,244,214,.95)" : "rgba(255,255,255,.75)", alpha: onPath.has(f) || big ? 1 : 0.7,
    });
  }
}

// ==========================================================================
// Tab 2: the lever arm

const t2 = { mode: 0, d: 1.5, err: 1, speed: 30, latency: 50, axis: 0 };
const AXES2 = [[0, 0, 1], [1, 0, 0], normalize([0.6, 0.8, 0])];
const CAM2 = [0, 0, 1.0];
const errAngle = () => deg(t2.mode === 0 ? t2.err : (t2.speed * t2.latency) / 1000);

function buildTab2() {
  panel.innerHTML = `
    <h2>Source of the angle error</h2><div id="mode2"></div>
    <div id="s2"></div>
    <h2>Rotation axis of the error</h2><div id="ax2"></div>
    <h2>Position error vs distance</h2><canvas class="chart" id="chart2"></canvas>
    <div id="st2"></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#mode2"), ["Calibration (mount)", "Timing (latency)"], t2.mode, (i) => { t2.mode = i; buildSliders2(); update2(); });
  segmented(panel.querySelector("#ax2"), ["about up (z)", "about the line of sight", "skewed"], t2.axis, (i) => { t2.axis = i; update2(); });
  buildSliders2();
  stage.onDrag = null;
  caption.innerHTML = `The <b style="color:${GREEN}">true</b> camera sees the object. The robot <b style="color:${ORANGE}">believes</b> the camera is turned by a small angle, so it places the object along the wrong ray. The red segment is the position error. Everything is drawn to scale, so 1° is hard to see: that's the point.`;
  stage.onDraw = draw2;
  update2();
}

function buildSliders2() {
  const box = panel.querySelector("#s2");
  box.innerHTML = "";
  slider(box, { label: "d", min: 0.2, max: 3, step: 0.01, value: t2.d, unit: " m", decimals: 2, onInput: (v) => { t2.d = v; update2(); } });
  if (t2.mode === 0) {
    slider(box, { label: "δ", min: 0, max: 5, step: 0.05, value: t2.err, unit: "°", decimals: 2, color: ORANGE, onInput: (v) => { t2.err = v; update2(); } });
  } else {
    slider(box, { label: "ω", min: 0, max: 90, step: 1, value: t2.speed, unit: "°/s", decimals: 0, onInput: (v) => { t2.speed = v; update2(); } });
    slider(box, { label: "Δt", min: 0, max: 200, step: 1, value: t2.latency, unit: " ms", decimals: 0, onInput: (v) => { t2.latency = v; update2(); } });
  }
}

/** Error for an object at distance d straight ahead (camera x), with the error rotation about AXES2[t2.axis]. */
function err2(d) {
  const p = [d, 0, 0];
  return norm(sub(apply(axisAngle(AXES2[t2.axis], errAngle()), p), p));
}

function update2() {
  const a = errAngle();
  const xs = Array.from({ length: 61 }, (_, i) => (i / 60) * 3);
  const bound = xs.map((x) => 1000 * x * Math.tan(a));
  const ys = xs.map((x) => 1000 * err2(x));
  drawChart(panel.querySelector("#chart2"), {
    series: [{ xs, ys: bound, color: "#9aa2ad", dash: [5, 4], width: 1.2 }, { xs, ys, color: RED }],
    xmax: 3, ymax: Math.max(5, 1000 * 3 * Math.tan(a) * 1.1), cursor: { x: t2.d, y: 1000 * err2(t2.d), color: RED },
    xlabel: "distance (m)", ylabel: "error (mm); dashed: d · tan δ",
  });
  const e = 1000 * err2(t2.d);
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">angle error</span><span>${num(toDeg(a), 2)}°</span><span>${num(a * 1000, 2)} mrad</span>
      <span class="hd">distance</span><span>${num(t2.d, 2)} m</span><span></span>
      <span class="hd" style="color:${RED}">position error</span><span class="${e > 10 ? "bad" : "ok"}">${num(e, 1)} mm</span><span></span>
    </div>`;
  panel.querySelector("#n2").innerHTML = t2.axis === 1
    ? "Turning about the line of sight doesn't move the object at all: only the object's orientation is wrong. Real errors are usually a mix, so the error falls between zero and the dashed bound."
    : `Error ≈ distance × angle: ${num(toDeg(a), 2)}° costs ${num(1000 * Math.tan(a), 1)} mm per metre. ` +
      (t2.mode === 1 ? `A timing error is an angle error too: ${t2.speed}°/s × ${t2.latency} ms = ${num(toDeg(a), 2)}°.` : "Translation errors in the mount don't grow like this: they pass straight through.");
  stage.draw();
}

function camFrustum(s, R, o, color, { alpha = 1, dash = null } = {}) {
  const x = col(R, 0), y = col(R, 1), z = col(R, 2);
  const c = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) => add(o, scale(add(x, add(scale(y, a * 0.45), scale(z, b * 0.32))), 0.35)));
  for (const p of c) s.line(o, p, { color, width: 1.6, alpha, dash });
  s.path([...c, c[0]], { color, width: 1.6, alpha, dash });
}

function draw2(s) {
  s.grid({ size: 3.5, step: 0.5, z: 0 });
  const a = errAngle();
  const Rerr = axisAngle(AXES2[t2.axis], a);
  const pTrue = add(CAM2, [t2.d, 0, 0]);
  const pEst = add(CAM2, apply(Rerr, [t2.d, 0, 0]));
  s.line(add(CAM2, [0, 0, -1]), CAM2, { color: "#7b8490", width: 5 });
  s.box(I3(), CAM2, [0.12, 0.16, 0.1], { tint: "#4a525c" });
  camFrustum(s, I3(), CAM2, GREEN);
  camFrustum(s, Rerr, CAM2, ORANGE, { alpha: 0.9, dash: [5, 4] });
  s.line(CAM2, pTrue, { color: GREEN, width: 2 });
  s.line(CAM2, add(CAM2, apply(Rerr, [3.4, 0, 0])), { color: ORANGE, width: 1.6, dash: [6, 5] });
  s.line(pTrue, [pTrue[0], pTrue[1], 0], { color: "#c9ced6", width: 1, dash: [3, 4] });
  s.dot(pTrue, { r: 7, color: GREEN });
  s.dot(pEst, { r: 6, color: ORANGE });
  s.line(pTrue, pEst, { color: RED, width: 3 });
  s.text(add(pTrue, [0, 0, 0.28]), `${num(1000 * err2(t2.d), 1)} mm`, { color: RED, font: "700 13px system-ui", bg: "rgba(255,255,255,.9)" });
  if (t2.axis !== 1) s.arc(CAM2, AXES2[t2.axis], t2.axis === 0 ? [1, 0, 0] : normalize(cross(AXES2[t2.axis], [0, 0, 1])), Math.max(a, 0.001) * 8, { r: 0.6, color: ORANGE, width: 2, arrowHead: false });
  s.text(add(CAM2, [0, 0, 0.3]), "camera", { color: "#4a525c", font: "600 12px system-ui" });
}

// ==========================================================================
// Tab 3: interpolating a pose

const PRESETS3 = {
  door: {
    name: "Door on a hinge",
    dims: [0.9, 0.05, 0.8],
    T0: make(I3(), [0.45, 0, 0.4]),
    T1: make(rotz(deg(100)), apply(rotz(deg(100)), [0.45, 0, 0.4])),
    hinge: [-0.45, 0, 0], // the door's hinge edge in its own frame
  },
  pick: {
    name: "Pick and place",
    dims: [0.5, 0.3, 0.2],
    T0: make(yprToR(deg(-40), 0, 0), [0.2, -1.1, 0.2]),
    T1: make(yprToR(deg(70), deg(-20), deg(80)), [0.6, 0.9, 1.1]),
  },
  nut: {
    name: "Nut on a bolt",
    dims: [0.35, 0.35, 0.12],
    T0: make(I3(), [0, 0, 0.3]),
    T1: make(rotz(deg(170)), [0, 0, 1.2]),
  },
};
const t3 = { preset: "door", s: 0, show: 0 };
const METHODS3 = [
  ["decoupled", "straight line + geodesic", ORANGE, decoupledInterp],
  ["screw", "screw motion", BLUE, screwInterp],
];

function screwAxis(P) {
  // axis direction ω̂ and a point on it, in the world: from the twist of T0⁻¹T1, expressed in {T0}
  const { phi, v } = logSE3(mul(inv(P.T0), P.T1));
  const th = norm(phi);
  if (th < 1e-6) return null;
  const w = scale(phi, 1 / th), vv = scale(v, 1 / th);
  const q = cross(w, vv); // closest point of the axis to the origin of {T0}
  const pitch = dot(w, vv); // translation along the axis per radian
  return { dir: apply(rotOf(P.T0), w), pt: point(P.T0, q), pitch, th };
}

function buildTab3() {
  panel.innerHTML = `
    <h2>Start and end pose</h2><div class="btn-row" id="p3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="sl3"></div>
    <div id="show3"></div>
    <div class="legend">${METHODS3.map(([, n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join("")}</div>
    <h2>Compare</h2><div id="st3"></div>
    <p class="note" id="n3"></p>`;
  for (const [k, P] of Object.entries(PRESETS3)) button(panel.querySelector("#p3"), P.name, () => { t3.preset = k; play3(); });
  button(panel.querySelector("#b3"), "▶ Play", play3, { primary: true });
  t3.sl = slider(panel.querySelector("#sl3"), { label: "s", min: 0, max: 1, step: 0.01, value: t3.s, decimals: 2, onInput: (v) => { cancelAnim(); t3.s = v; stage.draw(); } });
  segmented(panel.querySelector("#show3"), ["show both", "straight + geodesic", "screw"], t3.show, (i) => { t3.show = i; stage.draw(); });
  stage.onDrag = null;
  caption.innerHTML = `Two ways to fill in the poses between a start and an end (faint). <b style="color:${ORANGE}">Orange</b>: the origin moves in a straight line while the body turns. <b style="color:${BLUE}">Blue</b>: the body turns about, and slides along, one fixed screw axis (dashed blue). Thick lines trace the origins; for the door, the thinner line ending in a dot traces its hinge edge. Use “show” to look at one method at a time.`;
  stage.onDraw = draw3;
  play3();
}

function play3() {
  cancelAnim();
  const P = PRESETS3[t3.preset];
  const stats = METHODS3.map(([key, , , f]) => {
    let len = 0, drift = 0, prev = transOf(f(P.T0, P.T1, 0));
    for (let i = 1; i <= 100; i++) {
      const T = f(P.T0, P.T1, i / 100);
      len += norm(sub(transOf(T), prev));
      prev = transOf(T);
      if (P.hinge) {
        const h = point(T, P.hinge);
        drift = Math.max(drift, Math.hypot(h[0], h[1])); // distance of the hinge edge from the hinge line (world z axis)
      }
    }
    return { key, len, drift };
  });
  const ax = screwAxis(P);
  const row = (st, label, c) => `<span class="hd" style="color:${c}">${label}</span><span>${num(st.len, 2)} m</span><span class="${P.hinge && st.drift > 0.01 ? "bad" : "ok"}">${P.hinge ? `${num(100 * st.drift, 1)} cm` : ""}</span>`;
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd"></span><span class="hd">origin travels</span><span class="hd">${P.hinge ? "hinge edge leaves the hinge" : ""}</span>
      ${row(stats[0], "straight + geodesic", ORANGE)}${row(stats[1], "screw", BLUE)}
      <span class="hd">screw axis</span><span style="grid-column: span 2">turn ${num(toDeg(ax.th), 0)}°, slide ${num(ax.pitch * ax.th, 2)} m along it</span>
    </div>`;
  panel.querySelector("#n3").innerHTML = {
    door: `The screw axis is the hinge itself, so the screw path is exactly how a door moves. The straight-line version slides the door's centre across the chord, so its hinge edge comes up to ${num(100 * stats[0].drift, 0)} cm off the hinge mid-motion.`,
    pick: "For a general move the two paths differ: the straight-line version is what you usually want for a tool tip (predictable, no detours); the screw version is the one 'natural' constant-velocity motion of the whole body.",
    nut: "Here the rotation axis passes through the body's origin, so both methods give exactly the same motion: a helix along the bolt.",
  }[t3.preset];
  cancelAnim = animate(3000, (k) => { t3.s = k; t3.sl.set(k); stage.draw(); });
}

function draw3(s) {
  s.grid({ size: 2, step: 0.5, z: 0 });
  const P = PRESETS3[t3.preset];
  const body = (T, opts) => s.box(rotOf(T), transOf(T), P.dims, opts);
  body(P.T0, { ghost: true });
  body(P.T1, { ghost: true });
  const ax = screwAxis(P);
  if (ax) s.line(add(ax.pt, scale(ax.dir, -1.6)), add(ax.pt, scale(ax.dir, 1.6)), { color: BLUE, width: 1.5, dash: [7, 5], alpha: 0.8 });
  for (const [key, , c, f] of METHODS3) {
    if ((t3.show === 1 && key === "screw") || (t3.show === 2 && key === "decoupled")) continue;
    const pts = [], far = [];
    const farPt = [P.dims[0] / 2, P.dims[1] / 2, P.dims[2] / 2];
    for (let i = 0; i <= 60; i++) {
      const T = f(P.T0, P.T1, (i / 60) * t3.s);
      pts.push(transOf(T));
      far.push(point(T, P.hinge ? P.hinge : farPt));
    }
    s.path(pts, { color: c, width: 3 });
    s.path(far, P.hinge ? { color: c, width: 2.5 } : { color: c, width: 1.5, dash: [4, 4] });
    if (P.hinge) s.dot(far[far.length - 1], { r: 4.5, color: c });
    const T = f(P.T0, P.T1, t3.s);
    body(T, { alpha: key === "screw" ? 0.75 : 0.9, tint: key === "screw" ? "#cfdcf5" : "#f6dcc2" });
    s.frame(rotOf(T), transOf(T), { size: 0.3, width: 2, axisLabels: false });
  }
}

// ==========================================================================

const builders = [buildTab1, buildTab2, buildTab3];
const views = [
  { yaw: deg(-58), pitch: deg(22), dist: 2.9, target: [0.75, 0.15, 0.6] },
  { yaw: deg(-75), pitch: deg(16), dist: 3.9, target: [1.4, 0, 0.8] },
  { yaw: deg(-25), pitch: deg(48), dist: 4.6, target: [0.15, 0.2, 0.5] },
];
const selectTab = tabs(document.getElementById("tabs"), ["Tree", "Lever arm", "Interpolation"], (i) => {
  cancelAnim();
  Object.assign(stage, views[i]);
  stage.target = [...views[i].target];
  builders[i]();
});

selectTab({ "#lever": 1, "#interp": 2 }[location.hash] ?? 0);
reportHeight();
