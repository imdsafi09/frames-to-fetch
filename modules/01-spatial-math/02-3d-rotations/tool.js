// Rotation Lab: Lesson 1.2
//   Tab 1  "Columns are axes"   drag a body; ᴬR_B's columns are its axes
//   Tab 2  "Order matters"      Rx·Rz vs Rz·Rx, read in the moving or the fixed frame
//   Tab 3  "Axis–angle"         Rodrigues' formula, drawn as geometry
//   Tab 4  "Integrating ω"      exponential update vs forward Euler, live

import {
  deg, toDeg, add, sub, scale, dot, cross, norm, normalize, I3, rotx, rotz, rotAbout,
  mul, transpose, col, det, orthoError, skew, axisAngle, expSO3, toAxisAngle, orthonormalize, addM, scaleM,
} from "../../../assets/js/lib/so3.js";
import { Stage3D, C3 } from "../../../assets/js/lib/stage3d.js";
import { matrix, vector, num, slider, tabs, toggle, button, reportHeight, animate, segmented } from "../../../assets/js/lib/ui.js";

const stage = new Stage3D(document.getElementById("stage"), { yaw: deg(35), pitch: deg(24), dist: 6.2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");

const PURPLE = "#8b3fd1", ORANGE = "#d9822b", TEAL = "#0e8a8a";
const colCls = (sel = -1) => (i, j) => `${["cx", "cy", "cz"][j]}${j === sel ? " hl" : ""}`;
const eq = (...parts) => `<div class="eq">${parts.join("")}</div>`;
const op = (s) => `<span class="op">${s}</span>`;
const sym = (pre, main, sub = "") => `<span class="sym"><sup>${pre}</sup><i>${main}</i>${sub ? `<sub>${sub}</sub>` : ""}</span>`;
const fmtVec = (v, d = 2) => `(${v.map((x) => num(x, d)).join(", ")})`;

let stopCurrent = () => {};

// ==========================================================================
// Tab 1: columns are axes

const t1 = { R: mul(rotz(deg(-40)), mul(rotAbout("y", deg(-25)), rotx(deg(20)))), dragBody: true, sel: 0, cancel: null };

function buildTab1() {
  panel.innerHTML = `
    <h2>Mouse drag</h2><div id="dm"></div>
    <h2>Rotate by +90°</h2>
    <div class="btn-row" id="bw"><span style="align-self:center;font-size:.85rem;width:3.4rem">World</span></div>
    <div class="btn-row" id="bb"><span style="align-self:center;font-size:.85rem;width:3.4rem">Body</span></div>
    <h2>${sym("A", "R", "B")}: columns are B's axes in {A}</h2>
    <div class="legend"><span><i style="background:var(--x)"></i>x<sub>B</sub></span><span><i style="background:var(--y)"></i>y<sub>B</sub></span><span><i style="background:var(--z)"></i>z<sub>B</sub></span></div>
    <div id="m1"></div>
    <p style="margin-top:.6rem">Show the components of <span id="selc"></span></p>
    <p class="note" id="n1"></p>
    <h2>Is it really a rotation?</h2><div id="c1"></div>`;

  segmented(panel.querySelector("#dm"), ["Rotate the body", "Orbit the camera"], t1.dragBody ? 0 : 1, (i) => (t1.dragBody = i === 0));
  for (const [where, pre] of [["#bw", true], ["#bb", false]]) {
    for (const a of ["x", "y", "z"]) {
      button(panel.querySelector(where), `${a}`, () => rotate90(a, pre));
    }
  }
  button(panel.querySelector("#bb"), "Reset", () => { t1.cancel?.(); t1.R = I3(); update1(); });
  segmented(panel.querySelector("#selc"), ["x<sub>B</sub>", "y<sub>B</sub>", "z<sub>B</sub>"], t1.sel, (i) => { t1.sel = i; update1(); });

  stage.onDrag = (dx, dy) => {
    if (!t1.dragBody) return false;
    const { right, up } = stage.camera();
    const ang = Math.hypot(dx, dy) * 0.01;
    if (ang > 0) t1.R = orthonormalize(mul(axisAngle(add(scale(up, dx), scale(right, dy)), ang), t1.R));
    update1();
    return true;
  };
  caption.innerHTML = "Drag to spin the body. Each <b>column</b> of the matrix is one of the body's axes, written in world coordinates. The dashed path walks along {A}'s axes by that column's three entries.";
  stage.onDraw = draw1;
  update1();
}

function rotate90(axis, worldFrame) {
  t1.cancel?.();
  const R0 = t1.R;
  t1.cancel = animate(550, (k) => {
    const M = rotAbout(axis, deg(90) * k);
    t1.R = worldFrame ? mul(M, R0) : mul(R0, M);
    update1();
  });
}

function update1() {
  const R = t1.R;
  const { axis, angle } = toAxisAngle(R);
  const j = t1.sel;
  const c = col(R, j);
  const name = "xyz"[j];
  panel.querySelector("#m1").innerHTML = eq(sym("A", "R", "B"), op("="), matrix(R, { decimals: 3, cls: colCls(j) }));
  panel.querySelector("#n1").innerHTML =
    `Column ${j + 1} is ${name}<sub>B</sub> = ${fmtVec(c)}: its entries are the dot products of ${name}<sub>B</sub> with x<sub>A</sub>, y<sub>A</sub> and z<sub>A</sub> (the direction cosines). ` +
    `Its length is ${num(norm(c), 3)}.`;
  panel.querySelector("#c1").innerHTML = `
    <div class="stats">
      <span class="hd">det R</span><span>${num(det(R), 4)}</span><span class="ok">must be +1</span>
      <span class="hd">‖RᵀR − I‖</span><span>${num(orthoError(R), 4)}</span><span class="ok">must be 0</span>
      <span class="hd">angle θ</span><span>${num(toDeg(angle), 1)}°</span><span></span>
      <span class="hd">axis k̂</span><span style="grid-column: span 2">${fmtVec(axis)}</span>
    </div>
    <p style="font-size:.8rem;color:var(--ink-3)">Every orientation is a single rotation θ about some axis k̂ (Euler's theorem, section 6).</p>`;
  stage.draw();
}

function draw1(s) {
  const R = t1.R;
  s.grid({ size: 2.5 });
  s.frame(I3(), [0, 0, 0], { size: 1.7, label: "A", width: 1.6, alpha: 0.55 });
  s.box(R, [0, 0, 0], [1.3, 0.8, 0.3]);
  s.frame(R, [0, 0, 0], { size: 1.25, label: "B" });

  // Walk to the tip of the selected axis along A's axes: the column entries.
  const v = scale(col(R, t1.sel), 1.25);
  const p1 = [v[0], 0, 0], p2 = [v[0], v[1], 0];
  s.line([0, 0, 0], p1, { color: C3.x, width: 2, dash: [5, 4] });
  s.line(p1, p2, { color: C3.y, width: 2, dash: [5, 4] });
  s.line(p2, v, { color: C3.z, width: 2, dash: [5, 4] });
  s.dot(p1, { r: 3, color: C3.x });
  s.dot(p2, { r: 3, color: C3.y });
  s.dot(v, { r: 4.5, color: [C3.x, C3.y, C3.z][t1.sel], overlay: true });
}

// ==========================================================================
// Tab 2: order matters

const t2 = { a: deg(90), b: deg(90), moving: true, k: 1, cancel: null };
const LEFT = [0, -1.55, 0], RIGHT = [0, 1.55, 0];

/** Orientation of each body at animation progress k ∈ [0, 1], plus the axis being turned about. */
function pose2(side, k) {
  const { a, b, moving } = t2;
  const s1 = Math.min(1, k * 2), s2 = Math.max(0, k * 2 - 1);
  // side "L" is Rx(a)·Rz(b); side "R" is Rz(b)·Rx(a).
  const [f1, ang1, f2, ang2] = side === "L" ? ["x", a, "z", b] : ["z", b, "x", a];
  if (moving) {
    // read left to right: first factor about world (= body, at start), second about the NEW body axis
    const R1 = rotAbout(f1, ang1 * s1);
    const R = mul(rotAbout(f1, ang1), rotAbout(f2, ang2 * s2));
    return k <= 0.5
      ? { R: R1, axis: unit(f1), step: 1 }
      : { R, axis: col(rotAbout(f1, ang1), "xyz".indexOf(f2)), step: 2 };
  }
  // fixed frame: read right to left: second factor first, both about WORLD axes
  const R1 = rotAbout(f2, ang2 * s1);
  const R = mul(rotAbout(f1, ang1 * s2), rotAbout(f2, ang2));
  return k <= 0.5 ? { R: R1, axis: unit(f2), step: 1 } : { R, axis: unit(f1), step: 2 };
}
const unit = (a) => ({ x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1] })[a];

function buildTab2() {
  panel.innerHTML = `
    <h2>Angles</h2><div id="s2"></div>
    <div class="btn-row" id="pre2"></div>
    <h2>Read the product in the…</h2><div id="rd"></div>
    <div class="btn-row" id="pl2"></div>
    <p class="note" id="steps2"></p>
    <h2>Results</h2><div id="e2"></div>
    <p class="note" id="n2"></p>`;
  const box = panel.querySelector("#s2");
  t2.sl = {
    a: slider(box, { label: "α", min: -180, max: 180, step: 1, value: toDeg(t2.a), unit: "°", decimals: 0, color: C3.x, onInput: (v) => { t2.a = deg(v); t2.k = 1; update2(); } }),
    b: slider(box, { label: "β", min: -180, max: 180, step: 1, value: toDeg(t2.b), unit: "°", decimals: 0, color: C3.z, onInput: (v) => { t2.b = deg(v); t2.k = 1; update2(); } }),
  };
  const preset = (label, a, b) => button(panel.querySelector("#pre2"), label, () => {
    t2.a = deg(a); t2.b = deg(b); t2.sl.a.set(a); t2.sl.b.set(b); play2();
  });
  preset("90°, 90°", 90, 90);
  preset("β = 0", 60, 0);
  preset("Small: 8°, 8°", 8, 8);
  segmented(panel.querySelector("#rd"), ["Moving (body) frame", "Fixed (world) frame"], t2.moving ? 0 : 1, (i) => { t2.moving = i === 0; play2(); });
  button(panel.querySelector("#pl2"), "▶ Play both", play2, { primary: true });

  stage.onDrag = null;
  caption.innerHTML = `Left: <b>R<sub>x</sub>(α)·R<sub>z</sub>(β)</b>. Right: <b>R<sub>z</sub>(β)·R<sub>x</sub>(α)</b>. Same two rotations, opposite order. Drag to orbit.`;
  stage.onDraw = draw2;
  update2();
}

function play2() {
  t2.cancel?.();
  t2.k = 0;
  t2.cancel = animate(2600, (k) => { t2.k = k; update2(); }, () => (t2.cancel = null));
}

function update2() {
  const L = mul(rotx(t2.a), rotz(t2.b)), Rr = mul(rotz(t2.b), rotx(t2.a));
  const diff = toDeg(toAxisAngle(mul(transpose(L), Rr)).angle);
  panel.querySelector("#e2").innerHTML =
    `<p><b>Left</b> R<sub>x</sub>(α)·R<sub>z</sub>(β)</p>` + eq(matrix(L, { cls: colCls() })) +
    `<p><b>Right</b> R<sub>z</sub>(β)·R<sub>x</sub>(α)</p>` + eq(matrix(Rr, { cls: colCls() }));
  const steps = t2.moving
    ? `<b>Moving frame</b> (read left → right). Left: turn α about x, then β about the body's <i>new</i> z. Right: turn β about z, then α about the body's <i>new</i> x.`
    : `<b>Fixed frame</b> (read right → left). Left: turn β about world z, then α about world x. Right: turn α about world x, then β about world z. The final poses match the moving-frame reading.`;
  panel.querySelector("#steps2").innerHTML = steps;
  const n = panel.querySelector("#n2");
  n.className = diff < 0.05 ? "note good" : "note warn";
  n.innerHTML = diff < 0.05
    ? "The two orders agree here: rotations about the same axis, or with one angle zero, commute."
    : `The two orientations differ by <b>${num(diff, 1)}°</b>. ` +
      (Math.abs(t2.a) < deg(15) && Math.abs(t2.b) < deg(15)
        ? "For small angles the difference is tiny (second order in the angles). That is why small rotations <i>almost</i> commute, and why angular velocity can be treated as a vector."
        : "In 3D, rotation order matters.");
  stage.draw();
}

function draw2(s) {
  s.grid({ size: 3 });
  for (const [side, o, label] of [["L", LEFT, "Rx·Rz"], ["R", RIGHT, "Rz·Rx"]]) {
    const { R, axis, step } = pose2(side, t2.k);
    s.frame(I3(), o, { size: 1.1, alpha: 0.28, width: 1.5, axisLabels: false });
    s.box(R, o, [1.1, 0.65, 0.25]);
    s.frame(R, o, { size: 1.05, axisLabels: true });
    if (t2.k > 0 && t2.k < 1) {
      // show the axis being turned about right now
      s.line(add(o, scale(axis, -1.5)), add(o, scale(axis, 1.5)), { color: C3.ink, width: 1.5, dash: [6, 5], alpha: 0.7 });
      const from = normalize(cross(axis, Math.abs(axis[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
      s.arc(add(o, scale(axis, 1.25)), axis, from, 1.8, { r: 0.3, color: C3.ink });
      s.text(add(o, [0, 0, -0.95]), `step ${step} of 2`, { color: C3.ink2, font: "12px system-ui" });
    }
    s.text(add(o, [0, 0, 1.55]), label, { font: "700 15px system-ui", bg: "rgba(255,255,255,.85)" });
  }
}

// ==========================================================================
// Tab 3: axis–angle (Rodrigues)

const t3 = { az: deg(35), el: deg(40), theta: deg(120), k: 1, p: [1.3, -0.6, 1.1], decomp: true, cancel: null };
const kHat = () => [Math.cos(t3.el) * Math.cos(t3.az), Math.cos(t3.el) * Math.sin(t3.az), Math.sin(t3.el)];

function buildTab3() {
  panel.innerHTML = `
    <h2>Axis k̂ and angle θ</h2><div id="s3"></div>
    <div class="btn-row" id="b3"></div><div id="o3"></div>
    <h2>Rodrigues' formula</h2>
    <p class="sym" style="font-size:1.05rem;color:var(--ink)"><i>R</i> = <i>I</i> + sin θ [<i>k̂</i>]<sub>×</sub> + (1 − cos θ) [<i>k̂</i>]<sub>×</sub><sup style="vertical-align:.5em">2</sup></p>
    <div id="e3"></div>
    <h2>And back again</h2><p class="note" id="n3"></p>`;
  const box = panel.querySelector("#s3");
  const mk = (key, label, min, max) => slider(box, {
    label, min, max, step: 1, value: Math.round(toDeg(t3[key])), unit: "°", decimals: 0,
    onInput: (v) => { t3[key] = deg(v); t3.cancel?.(); t3.k = 1; update3(); },
  });
  mk("az", "az", -180, 180);
  mk("el", "el", -90, 90);
  mk("theta", "θ", -180, 180);
  button(panel.querySelector("#b3"), "▶ Sweep θ", () => {
    t3.cancel?.();
    t3.cancel = animate(2200, (k) => { t3.k = k; update3(); });
  }, { primary: true });
  button(panel.querySelector("#b3"), "New point", () => {
    // keep the point well away from the axis so the circle is readable
    do t3.p = [Math.random() * 2.6 - 1.3, Math.random() * 2.6 - 1.3, Math.random() * 1.8 - 0.3];
    while (norm(sub(t3.p, scale(kHat(), dot(kHat(), t3.p)))) < 0.8);
    update3();
  });
  toggle(panel.querySelector("#o3"), "Show the decomposition v<sub>∥</sub> + cos θ v<sub>⊥</sub> + sin θ (k̂ × v)", t3.decomp, (v) => { t3.decomp = v; update3(); });

  stage.onDrag = null;
  caption.innerHTML = `The <b style="color:${PURPLE}">point</b> rotates on a circle around the axis k̂. Its <b style="color:${ORANGE}">part along k̂</b> never moves. The perpendicular part turns in the plane, which is exactly what Rodrigues' formula says.`;
  stage.onDraw = draw3;
  update3();
}

function update3() {
  const k = kHat();
  const th = t3.theta * t3.k;
  const R = axisAngle(k, th);
  const tr = R[0][0] + R[1][1] + R[2][2];
  const back = toAxisAngle(R);
  panel.querySelector("#e3").innerHTML =
    eq(`<span class="sym"><i>k̂</i></span>`, op("="), vector(k)) +
    eq(`<span class="sym">[<i>k̂</i>]<sub>×</sub></span>`, op("="), matrix(skew(k))) +
    eq(`<span class="sym"><i>R</i></span>`, op("="), matrix(R, { cls: colCls() })) +
    eq(`<span class="sym"><i>p</i>′ = <i>Rp</i></span>`, op("="), vector(mulV(R, t3.p)));
  panel.querySelector("#n3").innerHTML =
    `tr R = ${num(tr, 3)} = 1 + 2 cos θ, so θ = arccos((tr R − 1)/2) = <b>${num(toDeg(back.angle), 1)}°</b>. ` +
    `The axis from (R − Rᵀ)/(2 sin θ) is ${fmtVec(back.axis)}` +
    (th < 0 ? " (the flipped axis with a positive angle: the same rotation)." : ".");
  stage.draw();
}
const mulV = (R, v) => R.map((row) => dot(row, v));

function draw3(s) {
  const k = kHat();
  const th = t3.theta * t3.k;
  const R = axisAngle(k, th);
  const p = t3.p;
  const vpar = scale(k, dot(k, p));
  const vperp = sub(p, vpar);
  const kxv = cross(k, p);
  const p2 = mulV(R, p);

  s.grid({ size: 2.5 });
  s.frame(I3(), [0, 0, 0], { size: 1.0, width: 1.5, alpha: 0.45, axisLabels: false });
  s.line(scale(k, -2.2), scale(k, 2.0), { color: C3.ink, width: 1.5, dash: [7, 5], alpha: 0.8 });
  s.arrow(scale(k, 1.6), scale(k, 2.2), { color: C3.ink, width: 2.5 });
  s.text(scale(k, 2.38), "k̂", { font: "700 16px system-ui" });

  s.box(I3(), [0, 0, 0], [0.9, 0.55, 0.2], { ghost: true });
  s.box(R, [0, 0, 0], [0.9, 0.55, 0.2], { alpha: 0.8 });

  // the circle the point travels on
  const r = norm(vperp);
  if (r > 1e-3) {
    s.arc(vpar, k, vperp, Math.PI * 2, { r, color: PURPLE, width: 1, arrowHead: false, dash: [3, 4] });
    s.arc(vpar, k, vperp, th, { r, color: PURPLE, width: 2.5, arrowHead: Math.abs(th) > 0.3 });
  }
  if (t3.decomp) {
    s.arrow([0, 0, 0], vpar, { color: ORANGE, width: 3 });
    s.text(vpar, "v∥", { color: ORANGE, offset: [-14, -10] });
    const a = add(vpar, scale(vperp, Math.cos(th)));
    s.arrow(vpar, a, { color: PURPLE, width: 2, dash: [5, 3] });
    s.arrow(a, add(a, scale(kxv, Math.sin(th))), { color: TEAL, width: 2, dash: [5, 3] });
    s.line(vpar, p, { color: PURPLE, width: 1.2, alpha: 0.5 });
    s.text(add(vpar, scale(vperp, Math.cos(th) * 0.5)), "cos θ v⊥", { color: PURPLE, font: "12px system-ui", offset: [0, 12], bg: "rgba(255,255,255,.8)" });
    s.text(add(a, scale(kxv, Math.sin(th) * 0.5)), "sin θ (k̂×v)", { color: TEAL, font: "12px system-ui", offset: [0, -12], bg: "rgba(255,255,255,.8)" });
  }
  s.dot(p, { r: 5, color: PURPLE, alpha: 0.5, overlay: true });
  s.text(p, "p", { color: PURPLE, offset: [10, -10], font: "700 14px system-ui" });
  s.dot(p2, { r: 6, color: PURPLE, overlay: true });
  s.text(p2, "p′", { color: PURPLE, offset: [11, -10], font: "700 14px system-ui" });
}

// ==========================================================================
// Tab 4: integrating angular velocity

const t4 = {
  w: [0.6, 1.0, 1.4], rate: 20, ortho: false, running: true,
  Rexp: I3(), Reul: I3(), t: 0, acc: 0, last: null, raf: 0, steps: 0,
};
const EXP_O = [0, -1.6, 0], EUL_O = [0, 1.6, 0];

function buildTab4() {
  panel.innerHTML = `
    <h2>Body angular velocity ω<sub>b</sub> (rad/s)</h2><div id="s4"></div>
    <h2>Gyro sample rate</h2><div id="s4r"></div>
    <div class="btn-row" id="b4"></div><div id="o4"></div>
    <h2>Health check</h2><div id="st4"></div>
    <p class="note" id="n4"></p>`;
  const box = panel.querySelector("#s4");
  ["x", "y", "z"].forEach((a, i) =>
    slider(box, { label: `ω<sub>${a}</sub>`, min: -3, max: 3, step: 0.05, value: t4.w[i], color: [C3.x, C3.y, C3.z][i], onInput: (v) => { t4.w[i] = v; } }));
  slider(panel.querySelector("#s4r"), { label: "f", min: 5, max: 200, step: 1, value: t4.rate, unit: " Hz", decimals: 0, onInput: (v) => { t4.rate = v; } });
  t4.playBtn = button(panel.querySelector("#b4"), "Pause", () => { t4.running = !t4.running; t4.playBtn.textContent = t4.running ? "Pause" : "▶ Run"; }, { primary: true });
  button(panel.querySelector("#b4"), "Reset", reset4);
  toggle(panel.querySelector("#o4"), "Re-orthonormalise the Euler result every step", t4.ortho, (v) => { t4.ortho = v; reset4(); });

  stage.onDrag = null;
  caption.innerHTML = `Both bodies receive the same gyro readings. <b>Left</b>: R ← R·exp([ω]<sub>×</sub>Δt). <b>Right</b>: R ← R·(I + [ω]<sub>×</sub>Δt), the forward-Euler shortcut. Watch the right-hand frame.`;
  stage.onDraw = draw4;
  reset4();
  t4.running = true;
  t4.last = null;
  const loop = (now) => {
    t4.raf = requestAnimationFrame(loop);
    if (t4.last == null) t4.last = now;
    const real = Math.min(0.1, (now - t4.last) / 1000);
    t4.last = now;
    if (!t4.running) return;
    const h = 1 / t4.rate;
    t4.acc += real;
    while (t4.acc >= h) {
      t4.acc -= h;
      step4(h);
    }
    if (Math.max(...[0, 1, 2].map((j) => norm(col(t4.Reul, j)))) > 3.5) {
      t4.running = false;
      t4.playBtn.textContent = "▶ Run";
    }
    update4();
  };
  t4.raf = requestAnimationFrame(loop);
  stopCurrent = () => cancelAnimationFrame(t4.raf);
}

function reset4() {
  Object.assign(t4, { Rexp: I3(), Reul: I3(), t: 0, acc: 0, steps: 0 });
  t4.running = true;
  if (t4.playBtn) t4.playBtn.textContent = "Pause";
  update4();
}

function step4(h) {
  const w = t4.w;
  t4.Rexp = mul(t4.Rexp, expSO3(scale(w, h)));
  t4.Reul = mul(t4.Reul, addM(I3(), scaleM(skew(w), h)));
  if (t4.ortho) t4.Reul = orthonormalize(t4.Reul);
  t4.t += h;
  t4.steps++;
}

function update4() {
  const row = (label, f, good) => {
    const a = f(t4.Rexp), b = f(t4.Reul);
    const bad = (v) => (good(v) ? "ok" : "bad");
    return `<span class="hd">${label}</span><span class="${bad(a)}">${num(a, 3)}</span><span class="${bad(b)}">${num(b, 3)}</span>`;
  };
  const near1 = (v) => Math.abs(v - 1) < 0.01;
  panel.querySelector("#st4").innerHTML = `
    <div class="stats">
      <span class="hd">t = ${num(t4.t, 1)} s</span><span class="hd">exp</span><span class="hd">Euler</span>
      ${row("det R", det, near1)}
      ${row("|x col|", (R) => norm(col(R, 0)), near1)}
      ${row("|y col|", (R) => norm(col(R, 1)), near1)}
      ${row("|z col|", (R) => norm(col(R, 2)), near1)}
      ${row("‖RᵀR − I‖", orthoError, (v) => v < 0.01)}
    </div>`;
  const wn = norm(t4.w), h = 1 / t4.rate;
  const perStep = Math.sqrt(1 + wn * wn * h * h);
  panel.querySelector("#n4").innerHTML = t4.ortho
    ? "With re-orthonormalisation the Euler result stays a rotation. It still accumulates a small <i>angle</i> error, because each step is only first-order accurate."
    : `Each Euler step stretches the axes perpendicular to ω by √(1 + |ω|²Δt²) = <b>${num(perStep, 5)}</b>. ` +
      `After ${t4.steps} steps that compounds to as much as <b>${num(perStep ** t4.steps, 2)}×</b>. Raise the sample rate to slow it down: it never stops.`;
  stage.draw();
}

function draw4(s) {
  s.grid({ size: 3 });
  for (const [R, o, label] of [[t4.Rexp, EXP_O, "exp map"], [t4.Reul, EUL_O, t4.ortho ? "Euler + re-orthonormalise" : "forward Euler"]]) {
    s.box(R, o, [1.0, 0.6, 0.22]);
    s.frame(R, o, { size: 0.95, axisLabels: false });
    s.text(add(o, [0, 0, 1.7]), label, { font: "700 14px system-ui", bg: "rgba(255,255,255,.85)" });
  }
  // the angular-velocity vector, in world coordinates, for the exact body
  const ws = mulV(t4.Rexp, normalize(t4.w));
  s.arrow(EXP_O, add(EXP_O, scale(ws, 1.4)), { color: PURPLE, width: 2, dash: [4, 3] });
  s.text(add(EXP_O, scale(ws, 1.55)), "ω", { color: PURPLE, font: "700 14px system-ui" });
}

// ==========================================================================

const builders = [buildTab1, buildTab2, buildTab3, buildTab4];
const views = [
  { yaw: deg(35), pitch: deg(24), dist: 6.2 },
  { yaw: deg(18), pitch: deg(20), dist: 7.4 },
  { yaw: deg(30), pitch: deg(22), dist: 6.4 },
  { yaw: deg(18), pitch: deg(20), dist: 7.4 },
];
const selectTab = tabs(document.getElementById("tabs"), ["Columns are axes", "Order matters", "Axis–angle", "Integrating ω"], (i) => {
  stopCurrent();
  stopCurrent = () => {};
  t1.cancel?.(); t2.cancel?.(); t3.cancel?.();
  Object.assign(stage, views[i]);
  builders[i]();
  if (i === 1) play2();
});

selectTab({ "#order": 1, "#rodrigues": 2, "#omega": 3 }[location.hash] ?? 0);
reportHeight();
