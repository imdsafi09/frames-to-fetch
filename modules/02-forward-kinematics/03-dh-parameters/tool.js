// DH Lab: Lesson 2.3
//   Tab 1  "Step through"          a frame walks base → tool, one elementary move at a time
//   Tab 2  "Find the parameters"   two joint axes → common normal → the next frame and θ, d, a, α
//   Tab 3  "Standard vs modified"  the same arm with both frame conventions and both tables

import { deg, toDeg, add, sub, scale, dot, cross, norm, normalize, col, I3 } from "../../../assets/js/lib/so3.js";
import { mul, trans, rotOf, transOf } from "../../../assets/js/lib/se3.js";
import { Stage3D } from "../../../assets/js/lib/stage3d.js";
import { matrix, num, slider, tabs, button, segmented, toggle, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const stage = new Stage3D(document.getElementById("stage"), { yaw: deg(-50), pitch: deg(24), dist: 2.4 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");

const ORANGE = "#d9822b", PURPLE = "#8b3fd1", RED = "#b3261e", BLUE = "#2457d6", GREY = "#7b8490";
const seCls4 = (i, j) => (i === 3 ? "h" : j === 3 ? "t" : "r");
const eq = (...parts) => `<div class="eq"><span>${parts.join(" ")}</span></div>`;
const S = (main, sub) => `<i>${main}</i><sub>${sub}</sub>`;
let cancelAnim = () => {};

// ------------------------------------------------------------------ DH math
const Rz4 = (t) => { const c = Math.cos(t), s = Math.sin(t); return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]; };
const Rx4 = (t) => { const c = Math.cos(t), s = Math.sin(t); return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]; };
const Tz4 = (d) => trans(0, 0, d);
const Tx4 = (a) => trans(a, 0, 0);
const ELEM = { Rz: Rz4, Tz: Tz4, Tx: Tx4, Rx: Rx4 };
const I4 = () => trans(0, 0, 0);
const dhA = (th, d, a, al) => mul(Rz4(th), Tz4(d), Tx4(a), Rx4(al));
const mdhA = (al, a, th, d) => mul(Rx4(al), Tx4(a), Rz4(th), Tz4(d));

/** Table rows with the joint variables added: θ += q (R) or d += q (P). */
const withQ = (dh, kinds, q) => dh.map(([th, d, a, al], i) => (kinds[i] === "P" ? [th, d + q[i], a, al] : [th + q[i], d, a, al]));

function framesOf(rows, link = dhA) {
  const F = [I4()];
  for (const r of rows) F.push(mul(F[F.length - 1], link(...r)));
  return F;
}

/** Modified (Craig) rows from standard rows: shift a and α down a row. */
const toModified = (rows) => rows.map(([th, d], i) => [i ? rows[i - 1][3] : 0, i ? rows[i - 1][2] : 0, th, d]);

const ROBOTS = {
  planar: {
    name: "Planar 2R", kinds: "RR", dh: [[0, 0, 0.35, 0], [0, 0, 0.3, 0]], q: [deg(30), deg(45)],
    view: { yaw: deg(-70), pitch: deg(55), dist: 1.5, target: [0.25, 0.2, 0] },
    note: "Both axes point out of the plane, so every α and every d is zero, and a<sub>i</sub> is the link length. This is Lesson 2.2's arm.",
  },
  scara: {
    name: "SCARA", kinds: "RRPR", dh: [[0, 0.4, 0.35, 0], [0, 0, 0.3, Math.PI], [0, 0, 0, 0], [0, 0.1, 0, 0]], q: [deg(30), deg(45), 0.15, deg(20)],
    view: { yaw: deg(-55), pitch: deg(22), dist: 1.9, target: [0.2, 0.2, 0.2] },
    note: "α<sub>2</sub> = 180° flips z<sub>2</sub> to point down, so the quill (joint 3, prismatic: its variable is d) lowers as q<sub>3</sub> grows, and q<sub>4</sub> turns clockwise seen from above.",
  },
  ur5: {
    name: "Six-axis arm", kinds: "RRRRRR",
    dh: [[0, 0.089159, 0, Math.PI / 2], [0, 0, -0.425, 0], [0, 0, -0.39225, 0], [0, 0.10915, 0, Math.PI / 2], [0, 0.09465, 0, -Math.PI / 2], [0, 0.0823, 0, 0]],
    q: [30, -60, 80, -110, -90, 0].map(deg),
    view: { yaw: deg(-35), pitch: deg(20), dist: 2.5, target: [-0.25, -0.2, 0.3] },
    note: "The published UR5 table. Rows 2 and 3 have α = 0: joints 2, 3 and 4 are parallel. Rows 4 and 5 have a = 0: each wrist axis meets the next. The negative a's mean x<sub>2</sub>, x<sub>3</sub> point back towards the previous axis.",
  },
};
const cloneRobot = (k) => ({ key: k, kinds: ROBOTS[k].kinds, dh: ROBOTS[k].dh.map((r) => [...r]), q: [...ROBOTS[k].q] });

// ------------------------------------------------------------------ drawing helpers
function drawArm(s, F, rows, { alpha = 1, color = GREY, width = 8, dash = null, base = true } = {}) {
  if (base) s.box(I3(), [0, 0, -0.03], [0.14, 0.14, 0.06], { tint: "#dde3ec", alpha: Math.min(1, alpha + 0.2) });
  for (let i = 1; i < F.length; i++) {
    const o0 = transOf(F[i - 1]);
    const mid = add(o0, scale(col(F[i - 1], 2), rows[i - 1][1]));
    s.line(o0, mid, { color, width, alpha, dash });
    s.line(mid, transOf(F[i]), { color, width, alpha, dash });
  }
}

function drawJoints(s, F, kinds, { alpha = 1, axes = true } = {}) {
  for (let i = 0; i < kinds.length; i++) {
    const o = transOf(F[i]), z = col(F[i], 2);
    if (axes) s.line(add(o, scale(z, -0.16)), add(o, scale(z, 0.16)), { color: "#9aa2ad", width: 1, dash: [4, 4], alpha });
    const h = kinds[i] === "P" ? 0.03 : 0.035;
    s.line(add(o, scale(z, -h)), add(o, scale(z, h)), { color: kinds[i] === "P" ? "#a07a3c" : "#3b4350", width: kinds[i] === "P" ? 9 : 13, alpha });
  }
}

function dhTableHTML(rows, kinds, { editable = false, cur = null, mod = false, shift = false } = {}) {
  const head = mod ? ["α<sub>i−1</sub>", "a<sub>i−1</sub>", "θ<sub>i</sub>", "d<sub>i</sub>"] : ["θ<sub>i</sub>", "d<sub>i</sub>", "a<sub>i</sub>", "α<sub>i</sub>"];
  const isAng = mod ? [true, false, true, false] : [true, false, false, true];
  const varCol = (i) => (mod ? (kinds[i] === "P" ? 3 : 2) : kinds[i] === "P" ? 1 : 0);
  const body = rows.map((r, i) => `<tr><td>${i + 1}</td>${r.map((v, j) => {
    const txt = isAng[j] ? `${num(toDeg(v), 0)}°` : num(v, 3);
    const cls = [j === varCol(i) ? "var" : "", cur && cur[0] === i && cur[1] === j ? "cur" : "", shift && (j === 0 || j === 1) ? "shift" : "", Math.abs(v) < 1e-9 && j !== varCol(i) ? "zero" : ""].join(" ");
    if (editable && j !== varCol(i)) {
      return `<td class="${cls}"><input type="number" data-i="${i}" data-j="${j}" step="${isAng[j] ? 15 : 0.01}" value="${isAng[j] ? +toDeg(v).toFixed(1) : +v.toFixed(5)}"></td>`;
    }
    return `<td class="${cls}">${j === varCol(i) ? `<i>q</i><sub>${i + 1}</sub>${Math.abs(v) > 1e-9 ? ` + ${txt}` : ""}` : txt}</td>`;
  }).join("")}</tr>`).join("");
  return `<table class="dh"><thead><tr><th></th>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`;
}

function jointSliders(box, R, onChange) {
  box.innerHTML = "";
  return R.q.map((v, i) => R.kinds[i] === "P"
    ? slider(box, { label: `q${"₁₂₃₄₅₆"[i]}`, min: 0, max: 0.25, step: 0.005, value: v, unit: " m", decimals: 3, onInput: (x) => { R.q[i] = x; onChange(); } })
    : slider(box, { label: `q${"₁₂₃₄₅₆"[i]}`, min: -180, max: 180, step: 1, value: toDeg(v), unit: "°", decimals: 0, onInput: (x) => { R.q[i] = deg(x); onChange(); } }));
}

function setView(v) {
  Object.assign(stage, { yaw: v.yaw, pitch: v.pitch, dist: v.dist });
  stage.target = [...v.target];
}

// ==========================================================================
// Tab 1: step through the elementary moves

const t1 = { R: cloneRobot("ur5"), k: 24, s: 0, playing: false };
const MOVE_NAMES = ["Rz", "Tz", "Tx", "Rx"];

function elems1() {
  const rows = withQ(t1.R.dh, t1.R.kinds, t1.R.q);
  return rows.flatMap((r, i) => MOVE_NAMES.map((m, j) => ({ m, v: r[j], i })));
}

function partial(E, k, s) {
  let T = I4();
  for (let j = 0; j < k; j++) T = mul(T, ELEM[E[j].m](E[j].v));
  if (s > 0 && k < E.length) T = mul(T, ELEM[E[k].m](s * E[k].v));
  return T;
}

function buildTab1() {
  panel.innerHTML = `
    <h2>Robot</h2><div id="rob1"></div>
    <p class="small" id="rnote1"></p>
    <h2>Walk from the base to the tool</h2>
    <div class="btn-row" id="b1"></div>
    <div class="stepinfo" id="info1"></div>
    <h2>DH table (standard)</h2>
    <div id="tab1"></div>
    <p class="small">Edit any constant. The orange column is the joint variable: θ for R joints, d for P joints.</p>
    <h2>Joint values</h2><div id="sl1"></div>
    <h2 id="mh1">This joint's link transform</h2><div id="m1"></div>`;
  const keys = Object.keys(ROBOTS);
  segmented(panel.querySelector("#rob1"), keys.map((k) => ROBOTS[k].name), keys.indexOf(t1.R.key), (i) => {
    cancelAnim();
    t1.R = cloneRobot(keys[i]);
    t1.k = 4 * t1.R.dh.length;
    t1.s = 0;
    setView(ROBOTS[keys[i]].view);
    t1.sl = jointSliders(panel.querySelector("#sl1"), t1.R, update1);
    update1();
  });
  const row = panel.querySelector("#b1");
  button(row, "⏮", () => { cancelAnim(); t1.playing = false; t1.k = 0; t1.s = 0; update1(); });
  button(row, "◀ Back", () => { cancelAnim(); if (!t1.playing) t1.k = Math.max(0, t1.k - 1); t1.playing = false; t1.s = 0; update1(); });
  button(row, "Next ▶", () => step1(false));
  button(row, "▶ Play all", () => { if (t1.k >= 4 * t1.R.dh.length) t1.k = 0; step1(true); }, { primary: true });
  button(row, "⏭", () => { cancelAnim(); t1.playing = false; t1.k = 4 * t1.R.dh.length; t1.s = 0; update1(); });
  panel.querySelector("#tab1").addEventListener("change", (e) => {
    const el = e.target;
    if (!el.dataset.i) return;
    const i = +el.dataset.i, j = +el.dataset.j, v = parseFloat(el.value);
    if (!Number.isFinite(v)) return;
    t1.R.dh[i][j] = j === 0 || j === 3 ? deg(v) : v;
    update1();
  });
  t1.sl = jointSliders(panel.querySelector("#sl1"), t1.R, update1);
  stage.onDrag = null;
  caption.innerHTML = `Each joint adds four moves: <b>turn about z</b> (θ), <b>slide along z</b> (d), <b>slide along the new x</b> (a), <b>twist about x</b> (α). The <b style="color:${ORANGE}">orange path</b> is where the moving frame has been; the grey arm is drawn from the same frames. Press <b>Play all</b>, or step with <b>Next</b>.`;
  stage.onDraw = draw1;
  update1();
}

function step1(chain) {
  cancelAnim();
  if (t1.playing) { // clicked again mid-move: finish this move at once, then start the next
    t1.k++;
    t1.s = 0;
    t1.playing = false;
  }
  const E = elems1();
  if (t1.k >= E.length) return;
  const dur = Math.abs(E[t1.k].v) < 1e-9 ? 250 : 750;
  t1.playing = true;
  cancelAnim = animate(dur, (s) => { t1.s = s; stage.draw(); info1(); }, () => {
    t1.k++;
    t1.s = 0;
    t1.playing = false;
    update1();
    if (chain && t1.k < E.length) step1(true);
  });
}

/** The move being shown: the one animating, else the last one completed. */
const shownMove = () => (t1.playing ? t1.k : t1.k - 1);

function info1() {
  const E = elems1(), n = t1.R.dh.length, m = shownMove();
  const el = panel.querySelector("#info1");
  if (m < 0) {
    el.innerHTML = `Step 0 / ${4 * n}. The moving frame sits on frame {0}, whose z axis is joint 1's axis. Press <b>Next</b>.`;
    return;
  }
  const { m: kind, v, i } = E[m];
  const j = i + 1, isLast = j === n;
  const ang = (x) => `${num(toDeg(x), 0)}°`, len = (x) => `${num(x, 3)} m`;
  const zero = Math.abs(v) < 1e-9 ? " It's zero here: nothing moves." : "";
  const txt = {
    Rz: `<b class="k">Rot<sub>z</sub>(θ<sub>${j}</sub> = ${ang(v)})</b>: turn about z<sub>${j - 1}</sub>, the axis of joint ${j}${t1.R.kinds[i] === "R" ? ` (θ<sub>${j}</sub> is the joint variable)` : ""}, until x points along the common normal.`,
    Tz: `<b class="k">Trans<sub>z</sub>(d<sub>${j}</sub> = ${len(v)})</b>: slide along joint ${j}'s axis to where the common normal leaves it${t1.R.kinds[i] === "P" ? ` (d<sub>${j}</sub> is the joint variable)` : ""}.`,
    Tx: `<b class="k">Trans<sub>x</sub>(a<sub>${j}</sub> = ${len(v)})</b>: slide along the common normal ${isLast ? "to the tool" : `to joint ${j + 1}'s axis`}.`,
    Rx: `<b class="k">Rot<sub>x</sub>(α<sub>${j}</sub> = ${ang(v)})</b>: twist about x until z lines up with ${isLast ? "the tool's approach direction" : `joint ${j + 1}'s axis`}. Frame {${j}} is done.`,
  }[kind];
  el.innerHTML = `Step ${m + 1} / ${4 * n} · joint ${j}, move ${(m % 4) + 1} of 4<br>${txt}${zero}`;
}

function update1() {
  const R = t1.R, rows = withQ(R.dh, R.kinds, R.q), n = rows.length;
  t1.k = Math.min(t1.k, 4 * n);
  panel.querySelector("#rnote1").innerHTML = ROBOTS[R.key].note;
  const m = shownMove();
  const cur = m >= 0 ? [Math.floor(m / 4), m % 4] : null;
  panel.querySelector("#tab1").innerHTML = dhTableHTML(R.dh, R.kinds, { editable: true, cur });
  const ji = cur ? cur[0] : 0;
  const F = framesOf(rows);
  panel.querySelector("#mh1").textContent = `Joint ${ji + 1}'s link transform, and the tool`;
  panel.querySelector("#m1").innerHTML =
    eq(`<i>A</i><sub>${ji + 1}</sub> =`, matrix(dhA(...rows[ji]), { decimals: 3, cls: seCls4 })) +
    eq(`<sup>0</sup><i>T</i><sub>${n}</sub> =`, matrix(F[n], { decimals: 3, cls: seCls4 }));
  info1();
  stage.draw();
}

function draw1(s) {
  s.grid({ size: 1, step: 0.1 });
  const R = t1.R, rows = withQ(R.dh, R.kinds, R.q), n = rows.length;
  const F = framesOf(rows), E = elems1();
  const done = t1.k >= 4 * n && !t1.playing;
  drawArm(s, F, rows, { alpha: done ? 0.9 : 0.28, base: R.key !== "planar" });
  drawJoints(s, F, R.kinds, { alpha: done ? 1 : 0.5 });
  // finished frames
  const nDone = Math.floor(t1.k / 4);
  for (let i = 0; i <= Math.min(nDone, n); i++) {
    s.frame(rotOf(F[i]), transOf(F[i]), { size: 0.09, width: 1.8, label: String(i), axisLabels: false, alpha: done ? 0.9 : 0.75 });
  }
  if (done) return;
  // the walk so far
  const pts = [[0, 0, 0]];
  for (let j = 1; j <= t1.k; j++) pts.push(transOf(partial(E, j, 0)));
  const M = partial(E, t1.k, t1.s);
  pts.push(transOf(M));
  s.path(pts, { color: ORANGE, width: 3.5 });
  // the move being animated (or the last one done)
  const m = shownMove();
  if (m >= 0) {
    const B = partial(E, m, 0), o = transOf(B), frac = t1.playing ? t1.s : 1, { m: kind, v } = E[m];
    if (kind === "Rz" && Math.abs(v) > 1e-6) s.arc(o, col(B, 2), col(B, 0), v * frac, { r: 0.13, color: ORANGE, width: 2.5 });
    if (kind === "Rx" && Math.abs(v) > 1e-6) s.arc(o, col(B, 0), col(B, 2), v * frac, { r: 0.13, color: ORANGE, width: 2.5 });
  }
  s.frame(rotOf(M), transOf(M), { size: 0.17, width: 3.4, axisLabels: true });
}

// ==========================================================================
// Tab 2: find the parameters from two axes

const t2 = { p: [0.35, 0.1, 0.3], az: 100, tilt: 60 };
const PRESETS2 = [
  ["Skew", { p: [0.35, 0.1, 0.3], az: 100, tilt: 60 }],
  ["Intersecting", { p: [0.35, 0, 0.25], az: 180, tilt: 90 }],
  ["Parallel", { p: [0.35, 0.2, 0.3], az: 0, tilt: 0 }],
  ["Same line", { p: [0, 0, 0.3], az: 0, tilt: 0 }],
  ["Nearly parallel", { p: [0.4, 0, 0.2], az: 0, tilt: 0.1 }],
];

/** The DH rules (exercise 8), from frame {i−1} = identity. */
function dhStep(p, u) {
  const x0 = [1, 0, 0], z0 = [0, 0, 1], o0 = [0, 0, 0];
  u = normalize(u);
  const c = cross(z0, u);
  let origin, x, kase, f1, f2;
  if (norm(c) < 1e-9) {
    f2 = add(p, scale(u, dot(sub(o0, p), u)));
    const v = sub(f2, o0);
    if (norm(v) < 1e-9) { kase = "same"; origin = scale(z0, dot(p, z0)); x = x0; f1 = origin; f2 = origin; }
    else { kase = "parallel"; origin = f2; x = normalize(v); f1 = o0; }
  } else {
    const w = sub(p, o0), b = dot(z0, u), d1 = dot(z0, w), d2 = dot(u, w), den = 1 - b * b;
    f1 = add(o0, scale(z0, (d1 - b * d2) / den));
    f2 = add(p, scale(u, (b * d1 - d2) / den));
    const gap = norm(sub(f2, f1));
    if (gap < 1e-9 * Math.max(1, norm(f1))) { kase = "intersecting"; origin = f1; x = normalize(c); f2 = f1; }
    else { kase = "skew"; origin = f2; x = scale(sub(f2, f1), 1 / gap); }
  }
  const theta = Math.atan2(dot(cross(x0, x), z0), dot(x0, x));
  const d = dot(sub(origin, o0), z0), a = dot(sub(origin, o0), x);
  const alpha = Math.atan2(dot(cross(z0, u), x), dot(z0, u));
  return { theta, d, a, alpha, origin, x, z: u, y: cross(u, x), f1, f2, kase };
}

const dir2 = () => {
  const az = deg(t2.az), tl = deg(t2.tilt);
  return [Math.sin(tl) * Math.cos(az), Math.sin(tl) * Math.sin(az), Math.cos(tl)];
};

function buildTab2() {
  panel.innerHTML = `
    <h2>Two joint axes</h2><div class="btn-row" id="p2"></div>
    <p class="small">Joint i's axis is z<sub>i−1</sub>, the blue axis of frame {i−1}. Move joint i+1's axis (dashed blue line) with the sliders: a point it passes through, and its direction.</p>
    <div id="s2"></div>
    <h2>The DH rules give</h2><div id="st2"></div>
    <p class="note" id="n2"></p>
    <div id="m2"></div>`;
  for (const [name, P] of PRESETS2) button(panel.querySelector("#p2"), name, () => { Object.assign(t2, { p: [...P.p], az: P.az, tilt: P.tilt }); sliders2(); update2(); });
  sliders2();
  stage.onDrag = null;
  caption.innerHTML = `Joint i turns about z<sub>i−1</sub> (frame {i−1} at the origin). The <b style="color:${PURPLE}">common normal</b> meets both axes at right angles. Frame {i} goes where it meets joint i+1's axis, with x<sub>i</sub> along it. Then <b style="color:${ORANGE}">d</b> is the slide along z<sub>i−1</sub>, <b style="color:${PURPLE}">a</b> the common normal's length, and the arcs show <b style="color:${ORANGE}">θ</b> and <b style="color:${RED}">α</b>.`;
  stage.onDraw = draw2;
  update2();
}

function sliders2() {
  const box = panel.querySelector("#s2");
  box.innerHTML = "";
  ["x", "y", "z"].forEach((c, i) => slider(box, { label: `p<sub>${c}</sub>`, min: -0.6, max: 0.6, step: 0.01, value: t2.p[i], unit: " m", decimals: 2, onInput: (v) => { t2.p[i] = v; update2(); } }));
  slider(box, { label: "az", min: -180, max: 180, step: 1, value: t2.az, unit: "°", decimals: 0, onInput: (v) => { t2.az = v; update2(); } });
  slider(box, { label: "tilt", min: 0, max: 180, step: 0.05, value: t2.tilt, unit: "°", decimals: 2, onInput: (v) => { t2.tilt = v; update2(); } });
  box.insertAdjacentHTML("beforeend", `<p class="small">az: direction in the xy plane · tilt: angle from vertical (0° = parallel to z<sub>i−1</sub>).</p>`);
}

function update2() {
  const r = dhStep(t2.p, dir2());
  t2.r = r;
  const far = Math.abs(r.d) > 2.5;
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd" style="color:${ORANGE}">θ<sub>i</sub></span><span>${num(toDeg(r.theta), 1)}°</span><span class="small">x<sub>i−1</sub> → x<sub>i</sub> about z<sub>i−1</sub></span>
      <span class="hd" style="color:${ORANGE}">d<sub>i</sub></span><span class="${far ? "bad" : ""}">${num(r.d, 3)} m</span><span class="small">along z<sub>i−1</sub></span>
      <span class="hd" style="color:${PURPLE}">a<sub>i</sub></span><span>${num(r.a, 3)} m</span><span class="small">along x<sub>i</sub></span>
      <span class="hd" style="color:${RED}">α<sub>i</sub></span><span>${num(toDeg(r.alpha), 2)}°</span><span class="small">z<sub>i−1</sub> → z<sub>i</sub> about x<sub>i</sub></span>
    </div>`;
  const notes = {
    skew: "<b>Skew axes</b> (the general case): one unique common normal. Everything is determined; a<sub>i</sub> > 0 is the shortest distance between the axes.",
    intersecting: "<b>Intersecting axes</b>: the common normal has zero length, so a<sub>i</sub> = 0. The origin goes at the intersection and x<sub>i</sub> = z<sub>i−1</sub> × z<sub>i</sub> (you could flip it: that changes the signs of θ and α).",
    parallel: "<b>Parallel axes</b>: α<sub>i</sub> = 0 or 180°, and every common normal has the same length. The usual choice passes through o<sub>i−1</sub>, so d<sub>i</sub> = 0.",
    same: "<b>The same line</b>: there's no common normal at all. Keep x<sub>i</sub> = x<sub>i−1</sub> and put the origin at your point: only d<sub>i</sub> is nonzero.",
  };
  let note = notes[r.kase];
  if (r.kase === "intersecting" && far) {
    note = `<b>Nearly parallel</b>: tilted by only ${num(t2.tilt, 2)}°, the axes now intersect, ${num(Math.abs(r.d), 1)} m ${r.d < 0 ? "below" : "above"}. So d<sub>i</sub> jumps from 0 to ${num(r.d, 1)} m and a<sub>i</sub> from ${num(Math.hypot(t2.p[0], t2.p[1]), 2)} to 0, though the axis barely moved. Tilt the other way (az + 180°) and d flips sign. This is why calibration can't fit DH parameters to nearly parallel axes.`;
  }
  const n2 = panel.querySelector("#n2");
  n2.innerHTML = note;
  n2.className = far ? "note warn" : "note";
  const T = [[...r.x, 0], [...r.y, 0], [...r.z, 0], [...r.origin, 1]];
  const Ti = T[0].map((_, i) => T.map((c) => c[i]));
  panel.querySelector("#m2").innerHTML = eq(`<sup>i−1</sup><i>T</i><sub>i</sub> = <i>A</i>(θ, d, a, α) =`, matrix(Ti, { decimals: 3, cls: seCls4 }));
  stage.draw();
}

function draw2(s) {
  s.grid({ size: 1, step: 0.1 });
  const r = t2.r, u = dir2(), p = t2.p;
  const far = Math.abs(r.d) > 2.5;
  // joint i's axis = z_{i-1}, and frame {i-1}
  s.line([0, 0, -0.7], [0, 0, 1.0], { color: BLUE, width: 1.6, dash: [7, 5], alpha: 0.7 });
  s.text([0, 0, 1.05], "joint i", { color: BLUE, font: "600 12px system-ui" });
  s.frame(I3(), [0, 0, 0], { size: 0.2, width: 2.4, label: "i−1", axisLabels: true });
  // joint i+1's axis
  s.line(add(p, scale(u, -1.1)), add(p, scale(u, 1.1)), { color: BLUE, width: 2.4, dash: [8, 5] });
  s.text(add(p, scale(u, 0.75)), "joint i+1", { color: BLUE, font: "600 12px system-ui", offset: [34, 0] });
  s.dot(p, { r: 4, color: "#9aa2ad" });
  if (far) {
    const sg = Math.sign(r.d);
    s.arrow([0, 0, 0], [0, 0, 0.6 * sg], { color: ORANGE, width: 3 });
    s.text([0, 0, 0.66 * sg], `frame {i} is ${num(Math.abs(r.d), 1)} m ${sg < 0 ? "down" : "up"} there`, { color: RED, font: "700 12px system-ui", bg: "rgba(255,244,214,.95)" });
    return;
  }
  // d along z_{i-1}, the common normal (a), and frame {i}
  const foot = [0, 0, r.d];
  if (Math.abs(r.d) > 1e-4) {
    s.line([0, 0, 0], foot, { color: ORANGE, width: 5 });
    s.text(scale(foot, 0.5), `d = ${num(r.d, 2)}`, { color: ORANGE, font: "700 12px system-ui", offset: [-34, 0], bg: "rgba(255,255,255,.85)" });
  }
  if (r.a > 1e-4) {
    s.line(foot, r.origin, { color: PURPLE, width: 4 });
    s.text(scale(add(foot, r.origin), 0.5), `a = ${num(r.a, 2)}`, { color: PURPLE, font: "700 12px system-ui", offset: [0, -14], bg: "rgba(255,255,255,.85)" });
  }
  if (Math.abs(r.theta) > 1e-3) s.arc(foot, [0, 0, 1], [1, 0, 0], r.theta, { r: 0.12, color: ORANGE, width: 2.2 });
  if (Math.abs(r.alpha) > 1e-3) s.arc(r.origin, r.x, [0, 0, 1], r.alpha, { r: 0.12, color: RED, width: 2.2 });
  // ghost x_{i-1} at the foot, so θ's arc has both ends
  s.line(foot, add(foot, [0.14, 0, 0]), { color: "#d63b3b", width: 1.4, dash: [3, 3], alpha: 0.7 });
  s.line(r.origin, add(r.origin, [0, 0, 0.14]), { color: "#2f6fd6", width: 1.4, dash: [3, 3], alpha: 0.7 });
  const R = [[r.x[0], r.y[0], r.z[0]], [r.x[1], r.y[1], r.z[1]], [r.x[2], r.y[2], r.z[2]]];
  s.frame(R, r.origin, { size: 0.2, width: 3, label: "i", axisLabels: true });
}

// ==========================================================================
// Tab 3: standard vs modified

const t3 = { R: cloneRobot("ur5"), std: true, mod: true, mix: false };

function buildTab3() {
  panel.innerHTML = `
    <h2>Robot</h2><div id="rob3"></div>
    <div id="tg3"></div>
    <div class="legend"><span><i style="background:#1b1f24"></i>standard frame {i}</span><span><i style="background:${PURPLE}"></i>modified frame {i}′</span></div>
    <h2>The same arm, two tables</h2>
    <div class="twotab"><div><h3>Standard</h3><div id="ts3"></div></div><div><h3>Modified (Craig)</h3><div id="tm3"></div></div></div>
    <p class="small">The shaded a and α columns move down one row; the last row's a and α (here <span id="tool3"></span>) become a tool transform.</p>
    <p class="note" id="n3"></p>
    <h2>Joint values</h2><div id="sl3"></div>`;
  const keys = Object.keys(ROBOTS);
  segmented(panel.querySelector("#rob3"), keys.map((k) => ROBOTS[k].name), keys.indexOf(t3.R.key), (i) => {
    t3.R = cloneRobot(keys[i]);
    setView(ROBOTS[keys[i]].view);
    jointSliders(panel.querySelector("#sl3"), t3.R, update3);
    update3();
  });
  const tg = panel.querySelector("#tg3");
  toggle(tg, "show standard frames", t3.std, (v) => { t3.std = v; stage.draw(); });
  toggle(tg, "show modified frames", t3.mod, (v) => { t3.mod = v; stage.draw(); });
  toggle(tg, `<b style="color:${RED}">mix them up</b>: feed the standard rows to the modified formula`, t3.mix, (v) => { t3.mix = v; update3(); });
  jointSliders(panel.querySelector("#sl3"), t3.R, update3);
  stage.onDrag = null;
  caption.innerHTML = `<b>Standard</b> DH puts frame {i} at the far end of link i, on joint i+1's axis. <b style="color:${PURPLE}">Modified</b> DH puts frame {i}′ at the near end, on joint i's own axis. Same arm, same numbers, regrouped: Trans<sub>x</sub> Rot<sub>x</sub> moves to the start of the next link.`;
  stage.onDraw = draw3;
  update3();
}

function update3() {
  const R = t3.R, n = R.dh.length;
  const mdh = toModified(R.dh);
  panel.querySelector("#ts3").innerHTML = dhTableHTML(R.dh, R.kinds, {});
  panel.querySelector("#tm3").innerHTML = dhTableHTML(mdh, R.kinds, { mod: true, shift: true });
  const last = R.dh[n - 1];
  panel.querySelector("#tool3").innerHTML = `a<sub>${n}</sub> = ${num(last[2], 3)}, α<sub>${n}</sub> = ${num(toDeg(last[3]), 0)}°`;
  const rows = withQ(R.dh, R.kinds, R.q);
  const Fs = framesOf(rows);
  const Fm = framesOf(rows.map(([th, d, a, al]) => [al, a, th, d]), mdhA);
  const err = norm(sub(transOf(Fm[n]), transOf(Fs[n])));
  // check: the converted table reproduces the arm
  const mrows = withQ(mdh.map(([al, a, th, d]) => [th, d, a, al]), R.kinds, R.q).map(([th, d, a, al]) => [al, a, th, d]);
  const Fconv = framesOf(mrows, mdhA);
  const check = norm(sub(transOf(mul(Fconv[n], mul(Tx4(last[2]), Rx4(last[3])))), transOf(Fs[n])));
  const n3 = panel.querySelector("#n3");
  n3.className = t3.mix ? "note warn" : "note good";
  n3.innerHTML = t3.mix
    ? `The standard rows fed to the modified formula put the tool <b>${num(1000 * err, 0)} mm</b> from the real one (red dashed arm). No error message: just a different, wrong arm. For the six-axis arm it's 0.76 m on average.`
    : `The converted modified table, plus its tool transform, reproduces the standard arm exactly (the tools differ by ${check < 1e-9 ? "less than a nanometre" : `${num(1e6 * check, 3)} µm`}). Both tables are right; to use one, you must know which formula it was written for.`;
  stage.draw();
}

function draw3(s) {
  s.grid({ size: 1, step: 0.1 });
  const R = t3.R, rows = withQ(R.dh, R.kinds, R.q), n = rows.length;
  const F = framesOf(rows);
  drawArm(s, F, rows, { alpha: 0.75, base: R.key !== "planar" });
  drawJoints(s, F, R.kinds, { axes: true });
  if (t3.std) for (let i = 0; i <= n; i++) s.frame(rotOf(F[i]), transOf(F[i]), { size: 0.1, width: 2, label: String(i), axisLabels: false });
  if (t3.mod) {
    // modified frame i = standard frame i−1 · Rot_z(θ_i) Trans_z(d_i): on joint i's axis
    for (let i = 1; i <= n; i++) {
      const M = mul(F[i - 1], Rz4(rows[i - 1][0]), Tz4(rows[i - 1][1]));
      s.frame(rotOf(M), transOf(M), { size: 0.1, width: 2, label: `${i}′`, axisLabels: false, dash: [4, 3], labelColor: PURPLE });
    }
  }
  if (t3.mix) {
    const Fm = framesOf(rows.map(([th, d, a, al]) => [al, a, th, d]), mdhA);
    for (let i = 1; i <= n; i++) s.line(transOf(Fm[i - 1]), transOf(Fm[i]), { color: RED, width: 3, dash: [6, 4], alpha: 0.85 });
    s.dot(transOf(Fm[n]), { r: 6, color: RED });
    s.line(transOf(Fm[n]), transOf(F[n]), { color: RED, width: 1.2, dash: [2, 3] });
  }
}

// ==========================================================================

const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Step through", "Find the parameters", "Standard vs modified"], (i) => {
  cancelAnim();
  t1.playing = false;
  if (i === 0) setView(ROBOTS[t1.R.key].view);
  if (i === 1) setView({ yaw: deg(-40), pitch: deg(22), dist: 2.2, target: [0.15, 0.05, 0.15] });
  if (i === 2) setView(ROBOTS[t3.R.key].view);
  builders[i]();
});

selectTab({ "#axes": 1, "#modified": 2 }[location.hash] ?? 0);
reportHeight();
