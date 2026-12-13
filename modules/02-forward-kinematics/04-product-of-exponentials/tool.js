// PoE Lab: Lesson 2.4
//   Tab 1  "Product"          screw axes at home; play e^{[S1]θ1}⋯e^{[Sn]θn}M from the last joint to the first
//   Tab 2  "One exponential"  a screw axis anywhere, with a pitch, moving a body by e^{[S]θ}
//   Tab 3  "DH vs PoE"        tilt one of two parallel axes: DH's d jumps, the screw axis barely moves

import { deg, toDeg, add, sub, scale, dot, cross, norm, normalize, col, I3, apply } from "../../../assets/js/lib/so3.js";
import { mul, trans, rotOf, transOf, expSE3, inv, point, make } from "../../../assets/js/lib/se3.js";
import { Stage3D } from "../../../assets/js/lib/stage3d.js";
import { matrix, num, slider, tabs, button, segmented, toggle, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const stage = new Stage3D(document.getElementById("stage"), { yaw: deg(-50), pitch: deg(24), dist: 2.4 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");

const ORANGE = "#d9822b", PURPLE = "#8b3fd1", RED = "#b3261e", BLUE = "#2457d6", GREEN = "#1f883d", GREY = "#7b8490";
const AXIS_COLS = ["#2457d6", "#1f883d", "#d9822b", "#8b3fd1", "#bf8700", "#d1242f"];
const seCls4 = (i, j) => (i === 3 ? "h" : j === 3 ? "t" : "r");
const eq = (...parts) => `<div class="eq"><span>${parts.join(" ")}</span></div>`;
let cancelAnim = () => {};

// ------------------------------------------------------------------ PoE math
const screwR = (w, q, h = 0) => { w = normalize(w); return [...w, ...add(scale(cross(w, q), -1), scale(w, h))]; };
const screwP = (v) => [0, 0, 0, ...normalize(v)];
const expTwist = (S, th) => expSE3({ phi: scale(S.slice(0, 3), th), v: scale(S.slice(3), th) });
/** [Ad_T] S without building the 6×6 matrix: (Rω, p × Rω + Rv). */
const adApply = (T, S) => { const R = rotOf(T), p = transOf(T), w = apply(R, S.slice(0, 3)); return [...w, ...add(cross(p, w), apply(R, S.slice(3)))]; };
const fkSpace = (M, S, th) => mul(...S.map((s, i) => expTwist(s, th[i])), M);

// DH (for building presets, drawing links, and the comparison)
const Rz4 = (t) => { const c = Math.cos(t), s = Math.sin(t); return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]; };
const Rx4 = (t) => { const c = Math.cos(t), s = Math.sin(t); return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]; };
const dhA = (th, d, a, al) => mul(Rz4(th), trans(0, 0, d), trans(a, 0, 0), Rx4(al));
const withQ = (dh, kinds, q) => dh.map(([th, d, a, al], i) => (kinds[i] === "P" ? [th, d + q[i], a, al] : [th + q[i], d, a, al]));
function framesOf(rows) {
  const F = [trans(0, 0, 0)];
  for (const r of rows) F.push(mul(F[F.length - 1], dhA(...r)));
  return F;
}
function poeFromDH(dh, kinds) {
  const F = framesOf(withQ(dh, kinds, dh.map(() => 0)));
  const S = kinds.split("").map((k, i) => (k === "P" ? screwP(col(F[i], 2)) : screwR(col(F[i], 2), transOf(F[i]))));
  return { M: F[F.length - 1], S };
}

const ROBOTS = {
  planar: { name: "Planar 2R", kinds: "RR", dh: [[0, 0, 0.35, 0], [0, 0, 0.3, 0]], q: [deg(40), deg(70)],
    view: { yaw: deg(-70), pitch: deg(50), dist: 1.6, target: [0.25, 0.15, 0] } },
  scara: { name: "SCARA", kinds: "RRPR", dh: [[0, 0.4, 0.35, 0], [0, 0, 0.3, Math.PI], [0, 0, 0, 0], [0, 0.1, 0, 0]], q: [deg(30), deg(45), 0.15, deg(20)],
    view: { yaw: deg(-55), pitch: deg(22), dist: 1.9, target: [0.25, 0.15, 0.2] } },
  ur5: { name: "Six-axis arm", kinds: "RRRRRR",
    dh: [[0, 0.089159, 0, Math.PI / 2], [0, 0, -0.425, 0], [0, 0, -0.39225, 0], [0, 0.10915, 0, Math.PI / 2], [0, 0.09465, 0, -Math.PI / 2], [0, 0.0823, 0, 0]],
    q: [30, -60, 80, -110, -90, 0].map(deg), view: { yaw: deg(-35), pitch: deg(20), dist: 2.6, target: [-0.3, -0.15, 0.25] } },
};

function setView(v) {
  Object.assign(stage, { yaw: v.yaw, pitch: v.pitch, dist: v.dist });
  stage.target = [...v.target];
}

function drawArm(s, F, rows, { alpha = 1, color = GREY, width = 8, base = true } = {}) {
  if (base) s.box(I3(), [0, 0, -0.03], [0.14, 0.14, 0.06], { tint: "#dde3ec", alpha: Math.min(1, alpha + 0.2) });
  for (let i = 1; i < F.length; i++) {
    const o0 = transOf(F[i - 1]), mid = add(o0, scale(col(F[i - 1], 2), rows[i - 1][1]));
    s.line(o0, mid, { color, width, alpha });
    s.line(mid, transOf(F[i]), { color, width, alpha });
  }
}

function drawChart(canvas, { series, xmin, xmax, ymin, ymax, cursor = null, xlabel = "", ylabel = "", zero = true }) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const L = 8, B = 16, T = 14;
  const X = (x) => L + ((x - xmin) / (xmax - xmin)) * (w - L - 8);
  const Y = (y) => h - B - ((Math.max(ymin, Math.min(ymax, y)) - ymin) / (ymax - ymin)) * (h - B - T);
  ctx.strokeStyle = "#c9ced6";
  ctx.beginPath();
  if (zero) { ctx.moveTo(L, Y(0)); ctx.lineTo(w - 8, Y(0)); }
  ctx.moveTo(X(0), T); ctx.lineTo(X(0), h - B);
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
    ctx.beginPath();
    let pen = false;
    s.xs.forEach((x, i) => {
      const y = s.ys[i];
      if (!Number.isFinite(y) || (s.gap && Math.abs(y) > s.gap)) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y));
      pen = true;
    });
    ctx.stroke();
  }
  if (cursor) {
    ctx.fillStyle = cursor.color;
    ctx.beginPath();
    ctx.arc(X(cursor.x), Y(cursor.y), 4.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

const twistRows = (list, act = -1, changed = null) => `<table class="sx"><thead><tr><th></th><th colspan="3">ω</th><th colspan="3">v</th></tr></thead><tbody>${
  list.map((S, i) => `<tr class="${i === act ? "act" : ""}"><td>${i + 1}</td>${S.map((x, j) => `<td class="${j < 3 ? "w" : "v"} ${changed && changed[j] ? "ch" : ""}">${num(x, 3)}</td>`).join("")}</tr>`).join("")
}</tbody></table>`;

// ==========================================================================
// Tab 1: the product

const t1 = { key: "ur5", q: [...ROBOTS.ur5.q], body: 0, p: null };

function buildTab1() {
  panel.innerHTML = `
    <h2>Robot</h2><div id="rob1"></div>
    <h2>Forward kinematics</h2>
    <div class="prod" id="prod1"></div>
    <div class="btn-row" id="b1"></div>
    <p class="note" id="n1"></p>
    <h2 id="th1">Screw axes at home</h2>
    <div id="form1"></div>
    <div id="tab1"></div>
    <div id="m1"></div>
    <h2>Joint values</h2><div id="sl1"></div>`;
  const keys = Object.keys(ROBOTS);
  segmented(panel.querySelector("#rob1"), keys.map((k) => ROBOTS[k].name), keys.indexOf(t1.key), (i) => {
    cancelAnim();
    t1.p = null;
    t1.key = keys[i];
    t1.q = [...ROBOTS[t1.key].q];
    setView(ROBOTS[t1.key].view);
    sliders1();
    update1();
  });
  segmented(panel.querySelector("#form1"), ["space form 𝒮<sub>i</sub>", "body form ℬ<sub>i</sub>"], t1.body, (i) => { t1.body = i; update1(); });
  button(panel.querySelector("#b1"), "▶ Play the product, last joint first", play1, { primary: true });
  button(panel.querySelector("#b1"), "Home", () => { cancelAnim(); t1.p = 0; update1(); });
  sliders1();
  stage.onDrag = null;
  caption.innerHTML = `Each joint is a <b>screw axis</b>: a line in space (dashed, coloured). Faint dashed lines are where the axes are at <b>home</b>, θ = 0 (the faint arm). Play the product: the last joint turns first, and each joint turns about its <b>home</b> axis, because only the joints after it have moved.`;
  stage.onDraw = draw1;
  update1();
}

function sliders1() {
  const box = panel.querySelector("#sl1"), R = ROBOTS[t1.key];
  box.innerHTML = "";
  t1.sl = t1.q.map((v, i) => R.kinds[i] === "P"
    ? slider(box, { label: `θ${"₁₂₃₄₅₆"[i]}`, min: 0, max: 0.25, step: 0.005, value: v, unit: " m", decimals: 3, onInput: (x) => { cancelAnim(); t1.p = null; t1.q[i] = x; update1(); } })
    : slider(box, { label: `θ${"₁₂₃₄₅₆"[i]}`, min: -180, max: 180, step: 1, value: toDeg(v), unit: "°", decimals: 0, onInput: (x) => { cancelAnim(); t1.p = null; t1.q[i] = deg(x); update1(); } }));
}

/** Joint values shown: all of θ, or during playback the last joints first. */
function shown1() {
  const n = t1.q.length;
  if (t1.p === null) return t1.q;
  return t1.q.map((v, i) => v * Math.max(0, Math.min(1, t1.p - (n - 1 - i))));
}
const active1 = () => (t1.p === null || t1.p <= 0 || t1.p >= t1.q.length ? -1 : t1.q.length - 1 - Math.floor(t1.p));

function play1() {
  cancelAnim();
  const n = t1.q.length;
  t1.p = 0;
  cancelAnim = animate(1300 * n, (k) => { t1.p = k * n; update1(); }, () => { t1.p = null; update1(); });
}

function update1() {
  const R = ROBOTS[t1.key], { M, S } = poeFromDH(R.dh, R.kinds), n = S.length, th = shown1(), act = active1();
  const sub = "₁₂₃₄₅₆";
  const fac = S.map((_, i) => {
    const cls = i === act ? "act" : t1.p !== null && i > act && act >= 0 ? "done" : "";
    return `<span class="${cls}"><i>e</i><sup>[${t1.body ? "ℬ" : "𝒮"}${sub[i]}]θ${sub[i]}</sup></span>`;
  });
  panel.querySelector("#prod1").innerHTML = t1.body ? `<i>T</i>(θ) = <i>M</i> ${fac.join("")}` : `<i>T</i>(θ) = ${fac.join("")} <i>M</i>`;
  const range = (a, b) => (a === b ? `Joint ${a} is` : `Joints ${a}–${b} are`);
  panel.querySelector("#n1").innerHTML = act >= 0
    ? `Turning <b>joint ${act + 1}</b> now. ` +
      (act === 0 ? "It's the first joint: its axis never moves. " : `${range(1, act)} still at zero, so its axis is exactly where it was at home. `) +
      (act === n - 1 ? "It's the last joint: only the tool rides along." : `${range(act + 2, n).replace(" is", " has").replace(" are", " have")} already turned, and ride${act + 2 === n ? "s" : ""} along.`)
    : "Every 𝒮<sub>i</sub> is measured once, with the arm at home, in the base frame. No frames on the links, no placement rules.";
  const list = t1.body ? S.map((s) => adApply(inv(M), s)) : S;
  panel.querySelector("#th1").textContent = t1.body ? "Screw axes at home, in the tool frame" : "Screw axes at home, in the base frame";
  panel.querySelector("#tab1").innerHTML = twistRows(list, act);
  const T = fkSpace(M, S, th);
  const Tdh = framesOf(withQ(R.dh, R.kinds, th))[n];
  const diff = Math.max(...T.flat().map((x, i) => Math.abs(x - Tdh.flat()[i])));
  panel.querySelector("#m1").innerHTML = eq("<i>M</i> =", matrix(M, { decimals: 3, cls: seCls4 })) + eq("<i>T</i>(θ) =", matrix(T, { decimals: 3, cls: seCls4 })) +
    `<p class="small">Lesson 2.3's DH chain gives the same pose: largest difference ${diff < 1e-12 ? "below 10⁻¹²" : diff.toExponential(1)}.</p>`;
  if (t1.sl && t1.p !== null) t1.sl.forEach((sl, i) => sl.set(R.kinds[i] === "P" ? th[i] : toDeg(th[i])));
  stage.draw();
}

function draw1(s) {
  s.grid({ size: 1, step: 0.1 });
  const R = ROBOTS[t1.key], { M, S } = poeFromDH(R.dh, R.kinds), th = shown1(), act = active1(), n = S.length;
  const zero = th.map(() => 0);
  const F0 = framesOf(withQ(R.dh, R.kinds, zero)), F = framesOf(withQ(R.dh, R.kinds, th));
  drawArm(s, F0, withQ(R.dh, R.kinds, zero), { alpha: 0.15, base: false });
  drawArm(s, F, withQ(R.dh, R.kinds, th), { alpha: 0.9, base: t1.key !== "planar" });
  // axes now (coloured) and at home (faint)
  let Tacc = trans(0, 0, 0);
  for (let i = 0; i < n; i++) {
    const Si = adApply(Tacc, S[i]);
    const isP = R.kinds[i] === "P";
    const dirNow = isP ? Si.slice(3) : Si.slice(0, 3);
    const cNow = transOf(F[i]), cHome = transOf(F0[i]);
    const dirHome = isP ? S[i].slice(3) : S[i].slice(0, 3);
    const L = 0.3;
    s.line(add(cHome, scale(dirHome, -L)), add(cHome, scale(dirHome, L)), { color: AXIS_COLS[i], width: 1, dash: [3, 5], alpha: 0.45 });
    s.line(add(cNow, scale(dirNow, -L)), add(cNow, scale(dirNow, L)), { color: AXIS_COLS[i], width: i === act ? 3.5 : 1.8, dash: i === act ? null : [7, 5] });
    s.text(add(cNow, scale(dirNow, L + 0.04)), `${i + 1}`, { color: AXIS_COLS[i], font: "700 12px system-ui" });
    if (i === act && !isP) s.arc(cNow, dirNow, normalize(cross(dirNow, Math.abs(dirNow[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0])), Math.max(0.2, Math.abs(th[i])) * Math.sign(th[i] || 1), { r: 0.1, color: AXIS_COLS[i], width: 2.5 });
    Tacc = mul(Tacc, expTwist(S[i], th[i]));
  }
  s.frame(I3(), [0, 0, 0], { size: 0.12, width: 2, label: "s", axisLabels: false });
  const T = fkSpace(M, S, th);
  s.frame(rotOf(T), transOf(T), { size: 0.13, width: 2.6, label: "b", axisLabels: false });
  s.frame(rotOf(M), transOf(M), { size: 0.09, width: 1.5, label: "M", axisLabels: false, alpha: 0.4 });
}

// ==========================================================================
// Tab 2: one exponential

const t2 = { q: [0.15, 0.1, 0], az: 0, tilt: 0, h: 0.04, th: 270, d: 0.3, prism: false, s: 1 };
const BODY0 = make(I3(), [0.45, 0.05, 0.15]);
const DIMS2 = [0.16, 0.1, 0.06];

const axisDir2 = () => { const a = deg(t2.az), b = deg(t2.tilt); return [Math.sin(b) * Math.cos(a), Math.sin(b) * Math.sin(a), Math.cos(b)]; };
const S2 = () => (t2.prism ? screwP(axisDir2()) : screwR(axisDir2(), t2.q, t2.h));

function buildTab2() {
  panel.innerHTML = `
    <h2>Joint type</h2><div id="k2"></div>
    <h2>The screw axis</h2><div id="s2"></div>
    <h2>Turn it</h2><div id="th2"></div><div class="btn-row" id="b2"></div>
    <h2>Result</h2><div id="out2"></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#k2"), ["revolute / screw", "prismatic"], t2.prism ? 1 : 0, (i) => { t2.prism = i === 1; sliders2(); update2(); });
  button(panel.querySelector("#b2"), "▶ Play", () => { cancelAnim(); cancelAnim = animate(2200, (k) => { t2.s = k; update2(); }); }, { primary: true });
  button(panel.querySelector("#b2"), "Screw (h = 0.04)", () => { Object.assign(t2, { prism: false, q: [0.15, 0.1, 0], az: 0, tilt: 0, h: 0.04, th: 270 }); buildTab2(); });
  button(panel.querySelector("#b2"), "Hinge (h = 0)", () => { Object.assign(t2, { prism: false, q: [0.2, -0.1, 0], az: 90, tilt: 90, h: 0, th: 120 }); buildTab2(); });
  sliders2();
  stage.onDrag = null;
  caption.innerHTML = `A twist 𝒮 = (ω, v) followed for "time" θ: e<sup>[𝒮]θ</sup>. The body (faint: where it starts) turns about the <b style="color:${BLUE}">axis</b> by θ and slides along it by <i>h</i>θ. Every point moves on a helix; points on the axis move only along it. With ω = 0 it's a straight slide.`;
  stage.onDraw = draw2;
  update2();
}

function sliders2() {
  const box = panel.querySelector("#s2");
  box.innerHTML = "";
  if (!t2.prism) ["x", "y", "z"].forEach((c, i) => slider(box, { label: `q<sub>${c}</sub>`, min: -0.5, max: 0.5, step: 0.01, value: t2.q[i], unit: " m", decimals: 2, onInput: (v) => { t2.q[i] = v; update2(); } }));
  slider(box, { label: "az", min: -180, max: 180, step: 1, value: t2.az, unit: "°", decimals: 0, onInput: (v) => { t2.az = v; update2(); } });
  slider(box, { label: "tilt", min: 0, max: 180, step: 1, value: t2.tilt, unit: "°", decimals: 0, onInput: (v) => { t2.tilt = v; update2(); } });
  if (!t2.prism) slider(box, { label: "h", min: -0.1, max: 0.1, step: 0.005, value: t2.h, unit: "", decimals: 3, onInput: (v) => { t2.h = v; update2(); } });
  box.insertAdjacentHTML("beforeend", `<p class="small">${t2.prism ? "" : "q: a point on the axis · "}az, tilt: the axis direction (tilt from vertical)${t2.prism ? "" : " · h: pitch, metres along the axis per radian"}</p>`);
  const tb = panel.querySelector("#th2");
  tb.innerHTML = "";
  t2.thSl = t2.prism
    ? slider(tb, { label: "θ", min: -0.6, max: 0.6, step: 0.01, value: t2.d, unit: " m", decimals: 2, onInput: (v) => { cancelAnim(); t2.d = v; t2.s = 1; update2(); } })
    : slider(tb, { label: "θ", min: -360, max: 360, step: 1, value: t2.th, unit: "°", decimals: 0, onInput: (v) => { cancelAnim(); t2.th = v; t2.s = 1; update2(); } });
}

const theta2 = () => (t2.prism ? t2.d : deg(t2.th)) * t2.s;

function update2() {
  const S = S2(), th = theta2(), E = expTwist(S, th);
  panel.querySelector("#out2").innerHTML =
    `<div class="stats"><span class="hd">𝒮</span><span style="grid-column: span 2">(${S.slice(0, 3).map((x) => num(x, 2)).join(", ")} | ${S.slice(3).map((x) => num(x, 3)).join(", ")})</span></div>` +
    eq(`<i>e</i><sup>[𝒮]θ</sup> =`, matrix(E, { decimals: 3, cls: seCls4 }));
  const n2 = panel.querySelector("#n2");
  if (t2.prism) n2.innerHTML = "ω = 0: the exponential is a pure translation by vθ. Every point moves the same way: a prismatic joint has a direction but no line.";
  else {
    const onAxis = point(E, t2.q);
    n2.innerHTML = `v = −ω × q + hω. The point q on the axis ends up at (${onAxis.map((x) => num(x, 3)).join(", ")}): ${Math.abs(t2.h) < 1e-9 ? "it doesn't move, as a hinge should" : `moved ${num(t2.h * th, 3)} m along the axis, h·θ`}. Change q along the axis and 𝒮 stays the same.`;
  }
  stage.draw();
}

function draw2(s) {
  s.grid({ size: 1, step: 0.1 });
  const S = S2(), th = theta2(), u = axisDir2();
  if (t2.prism) {
    s.arrow([0, 0, 0], scale(u, 0.4), { color: BLUE, width: 3 });
    s.text(scale(u, 0.46), "v", { color: BLUE, font: "700 13px system-ui" });
  } else {
    s.line(add(t2.q, scale(u, -0.8)), add(t2.q, scale(u, 0.8)), { color: BLUE, width: 2.2, dash: [8, 5] });
    s.dot(t2.q, { r: 4.5, color: BLUE });
    s.text(t2.q, "q", { color: BLUE, offset: [10, -8], font: "700 12px system-ui" });
    s.arrow(t2.q, add(t2.q, scale(u, 0.2)), { color: BLUE, width: 3 });
  }
  s.box(I3(), transOf(BODY0), DIMS2, { ghost: true });
  const corner = [DIMS2[0] / 2, DIMS2[1] / 2, DIMS2[2] / 2];
  const trail = [], trailC = [];
  for (let i = 0; i <= 80; i++) {
    const T = mul(expTwist(S, (th * i) / 80), BODY0);
    trail.push(transOf(T));
    trailC.push(point(T, corner));
  }
  s.path(trail, { color: ORANGE, width: 2.5 });
  s.path(trailC, { color: PURPLE, width: 1.5, dash: [4, 4] });
  const T = mul(expTwist(S, th), BODY0);
  s.box(rotOf(T), transOf(T), DIMS2, { tint: "#f6dcc2" });
  s.frame(rotOf(T), transOf(T), { size: 0.12, width: 2.2, axisLabels: false });
  s.frame(I3(), [0, 0, 0], { size: 0.12, width: 2, label: "s", axisLabels: false });
}

// ==========================================================================
// Tab 3: DH vs PoE, nearly parallel axes

const t3 = { eps: 0.1 };
const GAP = 0.4;

/** DH rules (Lesson 2.3) from frame {0} = identity to the line through p along u. */
function dhStep(p, u) {
  const x0 = [1, 0, 0], z0 = [0, 0, 1];
  u = normalize(u);
  const c = cross(z0, u);
  let origin, x;
  if (norm(c) < 1e-12) {
    const f2 = add(p, scale(u, -dot(p, u)));
    origin = f2; x = normalize(f2);
  } else {
    const b = dot(z0, u), d1 = dot(z0, p), d2 = dot(u, p), den = 1 - b * b;
    const f1 = scale(z0, (d1 - b * d2) / den), f2 = add(p, scale(u, (b * d1 - d2) / den));
    const gap = norm(sub(f2, f1));
    if (gap < 1e-9 * Math.max(1, norm(f1))) { origin = f1; x = normalize(c); } else { origin = f2; x = scale(sub(f2, f1), 1 / gap); }
  }
  return {
    theta: Math.atan2(dot(cross(x0, x), z0), dot(x0, x)), d: origin[2], a: dot(origin, x),
    alpha: Math.atan2(dot(cross(z0, u), x), dot(z0, u)), origin,
  };
}
const axis3 = (eps) => [Math.sin(deg(eps)), 0, Math.cos(deg(eps))];

function buildTab3() {
  panel.innerHTML = `
    <h2>Tilt joint 2's axis</h2><div id="s3"></div>
    <div class="btn-row" id="b3"></div>
    <h2>DH row 1 (Lesson 2.3)</h2><div id="dh3"></div>
    <canvas class="chart" id="c3a"></canvas>
    <h2>PoE screw axis 𝒮<sub>2</sub></h2><div id="poe3"></div>
    <canvas class="chart" id="c3b"></canvas>
    <p class="note" id="n3"></p>`;
  t3.sl = slider(panel.querySelector("#s3"), { label: "ε", min: -1, max: 1, step: 0.01, value: t3.eps, unit: "°", decimals: 2, onInput: (v) => { t3.eps = v; update3(); } });
  for (const v of [-0.1, 0, 0.1, 1]) button(panel.querySelector("#b3"), `${v}°`, () => { t3.eps = v; t3.sl.set(v); update3(); });
  stage.onDrag = null;
  caption.innerHTML = `Two joints meant to be parallel, ${GAP} m apart (like the six-axis arm's joints 2 and 3). Tilt the second by a tiny ε, in their common plane. You can't see the tilt, but the DH frame (needed on the second axis) runs off to where the axes now meet. The screw axis just tilts.`;
  stage.onDraw = draw3;
  update3();
}

function update3() {
  const u = axis3(t3.eps), p = [GAP, 0, 0];
  const r = dhStep(p, u);
  const S = screwR(u, p), S0 = screwR([0, 0, 1], p);
  panel.querySelector("#dh3").innerHTML = `<div class="stats">
    <span class="hd">θ, d</span><span>${num(toDeg(r.theta), 1)}°</span><span class="${Math.abs(r.d) > 1 ? "bad" : ""}">${num(r.d, 2)} m</span>
    <span class="hd">a, α</span><span>${num(r.a, 3)} m</span><span>${num(toDeg(r.alpha), 2)}°</span></div>`;
  panel.querySelector("#poe3").innerHTML = twistRows([S], -1, S.map((x, j) => Math.abs(x - S0[j]) > 5e-5));
  const xs = Array.from({ length: 401 }, (_, i) => -1 + i / 200);
  const ds = xs.map((e) => (Math.abs(e) < 1e-9 ? 0 : dhStep(p, axis3(e)).d));
  drawChart(panel.querySelector("#c3a"), {
    series: [{ xs, ys: ds, color: RED, gap: 320 }], xmin: -1, xmax: 1, ymin: -300, ymax: 300,
    cursor: { x: t3.eps, y: r.d, color: RED }, xlabel: "ε (°)", ylabel: "DH d (m), clipped at ±300",
  });
  drawChart(panel.querySelector("#c3b"), {
    series: [
      { xs, ys: xs.map((e) => 1000 * screwR(axis3(e), p)[0]), color: "#6a3fb5" },
      { xs, ys: xs.map((e) => 1000 * (screwR(axis3(e), p)[4] - S0[4])), color: "#b4621b" },
    ],
    xmin: -1, xmax: 1, ymin: -20, ymax: 20, cursor: { x: t3.eps, y: 1000 * S[0], color: "#6a3fb5" }, xlabel: "ε (°)", ylabel: "change in ω_x and v_y (×1000)",
  });
  const n3 = panel.querySelector("#n3");
  n3.className = Math.abs(r.d) > 1 ? "note warn" : "note";
  n3.innerHTML = Math.abs(t3.eps) < 1e-9
    ? `Parallel: DH puts frame {1} on the common normal through o₀ (d = 0, a = ${GAP}). PoE: 𝒮₂ = (0, 0, 1 | 0, −${GAP}, 0).`
    : `A ${num(Math.abs(t3.eps), 2)}° tilt: DH's d jumps to <b>${num(r.d, 1)} m</b> and a to ${num(r.a, 3)}, and flips sign with ε. The screw axis changes by at most <b>${num(Math.abs(S[0]), 4)}</b> (shaded): small, smooth, and continuous through ε = 0. A least-squares calibration can work with that.`;
  stage.draw();
}

function draw3(s) {
  s.grid({ size: 1, step: 0.1 });
  const u = axis3(t3.eps), p = [GAP, 0, 0], r = dhStep(p, u);
  // the two joints and a link between them
  s.box(I3(), [0, 0, -0.03], [0.12, 0.12, 0.06], { tint: "#dde3ec" });
  s.line([0, 0, 0.05], [GAP, 0, 0.05], { color: GREY, width: 9 });
  s.line([GAP, 0, 0.05], [GAP + 0.3, 0, 0.05], { color: GREY, width: 7 });
  s.line([0, 0, -0.5], [0, 0, 0.7], { color: BLUE, width: 2, dash: [7, 5] });
  s.text([0, 0, 0.75], "joint 1", { color: BLUE, font: "600 12px system-ui" });
  s.line(add(p, scale(u, -0.5)), add(p, scale(u, 0.7)), { color: GREEN, width: 2.4, dash: [7, 5] });
  s.text(add(p, scale(u, 0.75)), "joint 2 (𝒮₂)", { color: GREEN, font: "600 12px system-ui" });
  s.frame(I3(), [0, 0, 0], { size: 0.14, width: 2, label: "0", axisLabels: false });
  if (Math.abs(r.d) < 0.5) {
    const x = [Math.cos(r.theta), Math.sin(r.theta), 0], y = cross(u, x);
    const Rf = [[x[0], y[0], u[0]], [x[1], y[1], u[1]], [x[2], y[2], u[2]]];
    s.frame(Rf, r.origin, { size: 0.14, width: 2.4, label: "1 (DH)", axisLabels: false, labelColor: RED });
  } else {
    const sg = Math.sign(r.d);
    s.arrow([0, 0, 0], [0, 0, 0.45 * sg], { color: RED, width: 3 });
    s.text([0, 0, 0.5 * sg], `DH frame {1} is ${num(Math.abs(r.d), 1)} m ${sg < 0 ? "down" : "up"} there`, { color: RED, font: "700 12px system-ui", bg: "rgba(255,244,214,.95)" });
  }
}

// ==========================================================================

const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Product", "One exponential", "DH vs PoE"], (i) => {
  cancelAnim();
  t1.p = null;
  if (i === 0) setView(ROBOTS[t1.key].view);
  if (i === 1) setView({ yaw: deg(-50), pitch: deg(25), dist: 2.2, target: [0.15, 0.05, 0.2] });
  if (i === 2) setView({ yaw: deg(-70), pitch: deg(15), dist: 2.4, target: [0.25, 0, 0.1] });
  builders[i]();
});

selectTab({ "#exp": 1, "#compare": 2 }[location.hash] ?? 0);
reportHeight();
