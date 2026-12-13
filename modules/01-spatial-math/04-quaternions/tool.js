// Quaternion Lab: Lesson 1.4
//   Tab 1  "Half angles"        axis–angle → q; spin 720° to see the double cover
//   Tab 2  "SLERP and the sign" SLERP vs NLERP vs SLERP without the sign check
//   Tab 3  "Keyframes"          a camera move: piecewise SLERP vs SQUAD

import { deg, toDeg, add, sub, scale, cross, norm, normalize, I3, mul, apply, col, axisAngle, yprToR } from "../../../assets/js/lib/so3.js";
import {
  qMul, qConj, qNeg, qNormalize, qFromAxisAngle, qToR, qFromR, qDot, qAngle, qSlerp, qNlerp,
  qContinuous, squadControls, squad, qBodyRate,
} from "../../../assets/js/lib/quat.js";
import { Stage3D, C3 } from "../../../assets/js/lib/stage3d.js";
import { matrix, num, slider, tabs, toggle, button, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const stage = new Stage3D(document.getElementById("stage"), { yaw: deg(32), pitch: deg(18), dist: 7 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");

const RED = "#b3261e", ORANGE = "#d9822b", BLUE = "#2457d6", GREEN = "#2e9d4a", PURPLE = "#8b3fd1";
const colCls = (i, j) => ["cx", "cy", "cz"][j];
const eq = (...parts) => `<div class="eq">${parts.join("")}</div>`;
const fmtA = (r) => `${num(toDeg(r), 1)}°`;
const fmtQ = (q) => `(${q.map((v) => num(v, 3)).join(", ")})`;
let cancelAnim = () => {};

// ==========================================================================
// Shared drawing

function aircraft(s, R, o = [0, 0, 0], { ghost = false, k = 1 } = {}) {
  const part = (offset, dims, tint) => s.box(R, add(o, apply(R, scale(offset, k))), scale(dims, k), { ghost, tint });
  part([0, 0, 0], [1.3, 0.22, 0.2]);
  part([0.08, 0, 0.02], [0.38, 1.55, 0.04], ghost ? null : "#dde3ec");
  part([-0.55, 0, 0.17], [0.22, 0.04, 0.32], ghost ? null : "#cfdcf5");
  part([-0.56, 0, 0.04], [0.18, 0.62, 0.03], ghost ? null : "#dde3ec");
  if (!ghost) s.dot(add(o, apply(R, [0.66 * k, 0, 0])), { r: 3.5, color: C3.x });
}

/** Line chart on a 2D canvas. series: [{ xs, ys, color, width? }], marks: vertical lines. */
function drawChart(canvas, { series, xmax, ymax, cursor = null, marks = [], ylabel = "" }) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const L = 6, B = 6, T = 14;
  const X = (x) => L + (x / xmax) * (w - L - 6), Y = (y) => h - B - (y / ymax) * (h - B - T);
  ctx.strokeStyle = "#dfe3e8";
  ctx.lineWidth = 1;
  for (const m of marks) {
    ctx.beginPath();
    ctx.moveTo(X(m), T - 4);
    ctx.lineTo(X(m), h - B);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(L, Y(0));
  ctx.lineTo(w - 6, Y(0));
  ctx.stroke();
  ctx.fillStyle = "#9aa2ad";
  ctx.font = "10px system-ui";
  ctx.fillText(ylabel, L + 2, 10);
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width ?? 1.8;
    ctx.setLineDash(s.dash ?? []);
    ctx.beginPath();
    s.xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(Math.min(s.ys[i], ymax * 1.05))) : ctx.moveTo(X(x), Y(s.ys[i]))));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  if (cursor !== null) {
    ctx.strokeStyle = "rgba(27,31,36,.55)";
    ctx.beginPath();
    ctx.moveTo(X(cursor), T - 4);
    ctx.lineTo(X(cursor), h - B);
    ctx.stroke();
  }
}

// ==========================================================================
// Tab 1: half angles

const t1 = { az: -10, el: 35, theta: 120 };
const axis1 = () => [Math.cos(deg(t1.el)) * Math.cos(deg(t1.az)), Math.cos(deg(t1.el)) * Math.sin(deg(t1.az)), Math.sin(deg(t1.el))];
const q1 = () => qFromAxisAngle(axis1(), deg(t1.theta));

function buildTab1() {
  panel.innerHTML = `
    <h2>Rotation axis k̂ and angle θ</h2><div id="s1"></div>
    <div class="btn-row" id="b1"></div>
    <h2>q = (cos θ/2, sin θ/2 k̂)</h2>
    <div class="qbars" id="bars"></div>
    <canvas class="dials" id="dials"></canvas>
    <p class="note" id="n1"></p>
    <h2>R(q): identical for q and −q</h2><div id="m1"></div>`;
  const box = panel.querySelector("#s1");
  t1.sl = {
    az: slider(box, { label: "az", min: -180, max: 180, step: 1, value: t1.az, unit: "°", decimals: 0, onInput: (v) => { cancelAnim(); t1.az = v; update1(); } }),
    el: slider(box, { label: "el", min: -90, max: 90, step: 1, value: t1.el, unit: "°", decimals: 0, onInput: (v) => { cancelAnim(); t1.el = v; update1(); } }),
    theta: slider(box, { label: "θ", min: 0, max: 720, step: 1, value: t1.theta, unit: "°", decimals: 0, color: PURPLE, onInput: (v) => { cancelAnim(); t1.theta = v; update1(); } }),
  };
  const b = panel.querySelector("#b1");
  button(b, "▶ Spin 720°", spin720, { primary: true });
  button(b, "q → −q (add 360°)", () => tween1(t1.theta < 360 ? t1.theta + 360 : t1.theta - 360, 0));
  button(b, "Reset", () => { Object.assign(t1, { az: -10, el: 35 }); tween1(120); });
  stage.onDrag = null;
  caption.innerHTML = `The aircraft is turned by θ about the <b style="color:${PURPLE}">purple axis</b>. Its quaternion uses <b>half</b> the angle, so the aircraft repeats every 360° but q only repeats every 720°.`;
  stage.onDraw = draw1;
  update1();
}

function setSliders1() {
  t1.sl.az.set(t1.az);
  t1.sl.el.set(t1.el);
  t1.sl.theta.set(Math.round(t1.theta));
}

function tween1(target, ms = 700) {
  cancelAnim();
  const from = t1.theta;
  if (ms === 0) {
    t1.theta = target;
    setSliders1();
    update1();
    return;
  }
  cancelAnim = animate(ms, (k) => {
    t1.theta = from + (target - from) * (k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2);
    setSliders1();
    update1();
  });
}

function spin720() {
  cancelAnim();
  cancelAnim = animate(7000, (k) => {
    t1.theta = 720 * k;
    setSliders1();
    update1();
  });
}

function update1() {
  const q = q1();
  const names = [["w", "#4a525c"], ["x", C3.x], ["y", C3.y], ["z", C3.z]];
  panel.querySelector("#bars").innerHTML = names.map(([n, c], i) => {
    const v = q[i];
    const left = v >= 0 ? 50 : 50 + v * 50, width = Math.abs(v) * 50;
    return `<span style="color:${c};font-weight:700">${n}</span><span class="bar"><i style="left:${left}%;width:${width}%;background:${c}"></i></span><output>${num(v, 3)}</output>`;
  }).join("");
  drawDials(panel.querySelector("#dials"), t1.theta);

  const th = t1.theta, body = ((th % 360) + 360) % 360;
  const n = panel.querySelector("#n1");
  const flipped = q[0] < -1e-9;
  n.className = flipped ? "note warn" : "note";
  n.innerHTML = Math.abs(th - 360) < 0.5
    ? `<b>θ = 360°:</b> the aircraft is back where it started, but q = (−1, 0, 0, 0). That is the same rotation as (1, 0, 0, 0): the other copy.`
    : Math.abs(th - 720) < 0.5
      ? `<b>θ = 720°:</b> only now is q back to (1, 0, 0, 0).`
      : flipped
        ? `θ = ${num(th, 0)}°, so the body has turned ${num(body, 0)}° (mod 360°). Here w < 0: this q is the <b>negative</b> of the w ≥ 0 quaternion a converter would give for the same orientation. The matrix doesn't care.`
        : `θ = ${num(th, 0)}°: w = cos(θ/2) = ${num(q[0], 3)}, and the vector part is sin(θ/2) = ${num(Math.sin(deg(th / 2)), 3)} times the unit axis.`;
  panel.querySelector("#m1").innerHTML = eq(matrix(qToR(q), { decimals: 3, cls: colCls }));
  stage.draw();
}

function drawDials(canvas, theta) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const r = Math.min(44, w / 5.2);
  const dial = (cx, angle, color, title, sub, shadeNeg) => {
    const cy = 64;
    if (shadeNeg) {
      ctx.fillStyle = "#fdf0e6";
      ctx.beginPath();
      ctx.arc(cx, cy, r, Math.PI / 2, (3 * Math.PI) / 2);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = "#8a4a12";
      ctx.font = "10px system-ui";
      ctx.textAlign = "center";
      ctx.fillText("w < 0", cx - r / 2, cy + 4);
    }
    ctx.strokeStyle = "#c9ced6";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - r - 4, cy);
    ctx.lineTo(cx + r + 4, cy);
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + r * Math.cos(angle), cy - r * Math.sin(angle));
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(cx + r * Math.cos(angle), cy - r * Math.sin(angle), 4.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#1b1f24";
    ctx.font = "600 12px system-ui";
    ctx.textAlign = "center";
    ctx.fillText(title, cx, 12);
    ctx.fillStyle = "#4a525c";
    ctx.font = "11px system-ui";
    ctx.fillText(sub, cx, h - 4);
  };
  dial(w * 0.27, deg(theta), "#4a525c", "aircraft: θ", `${num(((theta % 360) + 360) % 360, 0)}° (repeats every 360°)`, false);
  dial(w * 0.73, deg(theta / 2), PURPLE, "quaternion: θ/2", `${num(theta / 2, 0)}° (repeats every 720°)`, true);
}

function draw1(s) {
  s.grid({ size: 2.6, z: -1.5 });
  s.frame(I3(), [0, 0, 0], { size: 1.9, width: 1.5, alpha: 0.4, label: "W" });
  const k = axis1();
  s.line(scale(k, -2.3), scale(k, 2.3), { color: PURPLE, width: 2.5, dash: [7, 5] });
  s.arrow(scale(k, 1.9), scale(k, 2.35), { color: PURPLE, width: 2.5 });
  s.text(scale(k, 2.55), "k̂", { color: PURPLE, font: "700 15px system-ui" });
  const ref = Math.abs(k[2]) > 0.95 ? [1, 0, 0] : normalize(cross([0, 0, 1], k));
  const body = deg(((t1.theta % 360) + 360) % 360);
  if (body > 0.02) s.arc(scale(k, 1.2), k, ref, body, { r: 0.95, color: PURPLE, width: 2.5 });
  aircraft(s, qToR(q1()), [0, 0, 0], { k: 1.35 });
}

// ==========================================================================
// Tab 2: SLERP and the sign

const PRESETS2 = {
  quarter: { name: "90° turn", a: [0, 0, 0], b: [90, 0, 0] },
  big: { name: "163° turn", a: [0, 0, 0], b: [150, -30, 40] },
  wrap: { name: "Heading across ±180°", a: [160, 0, 10], b: [-150, 10, -10] },
};
const t2 = { preset: "wrap", s: 1, flip: false };
const store = (q) => (q[0] < 0 ? qNeg(q) : q); // what a converter returns: w ≥ 0
const fromYPR = (a) => store(qFromR(yprToR(...a.map(deg))));
const OFF2 = { slerp: [0, -2.7, 0], nlerp: [0, 0, 0], raw: [0, 2.7, 0] };
const METHODS2 = [
  ["slerp", "SLERP", BLUE],
  ["nlerp", "NLERP", GREEN],
  ["raw", "SLERP, no sign check", RED],
];

function setPreset2(key) {
  t2.preset = key;
  t2.q0 = fromYPR(PRESETS2[key].a);
  t2.q1 = fromYPR(PRESETS2[key].b);
}
setPreset2("wrap");

const q1Stored = () => (t2.flip ? qNeg(t2.q1) : t2.q1);
function interp2(m, s) {
  const a = t2.q0, b = q1Stored();
  if (m === "slerp") return qSlerp(a, b, s);
  if (m === "nlerp") return qNlerp(a, qDot(a, b) < 0 ? qNeg(b) : b, s);
  return qSlerp(a, b, s, false);
}

function buildTab2() {
  panel.innerHTML = `
    <h2>Start q₀ and end q₁</h2>
    <div class="btn-row" id="p2"></div>
    <div id="o2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="sl2"></div>
    <h2>Turn rate along the way</h2>
    <div class="legend">${METHODS2.map(([, n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join("")}</div>
    <canvas class="chart" id="chart2"></canvas>
    <div id="st2"></div>
    <p class="note" id="n2"></p>`;
  for (const [key, P] of Object.entries(PRESETS2)) button(panel.querySelector("#p2"), P.name, () => { setPreset2(key); play2(); });
  t2.flipToggle = toggle(panel.querySelector("#o2"), "Store q₁ as −q₁ (the same orientation)", t2.flip, (v) => { t2.flip = v; play2(); });
  button(panel.querySelector("#b2"), "▶ Play", play2, { primary: true });
  t2.sl = slider(panel.querySelector("#sl2"), { label: "s", min: 0, max: 1, step: 0.01, value: t2.s, decimals: 2, onInput: (v) => { cancelAnim(); t2.s = v; update2(); } });

  stage.onDrag = (dx, dy) => {
    cancelAnim();
    const { right, up } = stage.camera();
    const ang = Math.hypot(dx, dy) * 0.01;
    if (ang > 0) t2.q1 = store(qNormalize(qMul(qFromAxisAngle(add(scale(up, dx), scale(right, dy)), ang), t2.q1)));
    t2.s = 1;
    t2.sl.set(1);
    update2(true);
    return true;
  };
  caption.innerHTML = `Same start (faint), same end (faint). Drag to turn the end orientation, then press Play. q₀ and q₁ are stored with w ≥ 0, as most converters return them. The lines trace each aircraft's left wingtip.`;
  stage.onDraw = draw2;
  play2();
}

function play2() {
  cancelAnim();
  update2(true);
  cancelAnim = animate(2800, (k) => {
    t2.s = k;
    t2.sl.set(k);
    update2();
  });
}

function update2(recompute = false) {
  if (recompute || !t2.curves) {
    const N = 100;
    t2.curves = {};
    for (const [m] of METHODS2) {
      const qs = Array.from({ length: N + 1 }, (_, i) => interp2(m, i / N));
      const speed = qs.slice(1).map((q, i) => toDeg(qAngle(qs[i], q)) * N);
      const turned = speed.reduce((a, v) => a + v, 0) / N;
      t2.curves[m] = { speed, turned };
    }
  }
  const xs = Array.from({ length: 100 }, (_, i) => (i + 0.5) / 100);
  const ymax = Math.max(...METHODS2.map(([m]) => Math.max(...t2.curves[m].speed))) * 1.15 || 1;
  drawChart(panel.querySelector("#chart2"), {
    series: METHODS2.map(([m, , c]) => ({ xs, ys: t2.curves[m].speed, color: c, dash: m === "nlerp" ? [5, 3] : null })),
    xmax: 1, ymax, cursor: t2.s, ylabel: "°/unit s",
  });
  const d = qDot(t2.q0, q1Stored());
  const direct = toDeg(qAngle(t2.q0, t2.q1));
  const sp = t2.curves.nlerp.speed;
  const ratio = Math.max(...sp) / Math.min(...sp);
  const row = (m, label, c) => {
    const bad = t2.curves[m].turned > direct + 1;
    return `<span class="hd" style="color:${c}">${label} turned</span><span class="${bad ? "bad" : "ok"}">${num(t2.curves[m].turned, 1)}°</span><span></span>`;
  };
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">q₀</span><span style="grid-column: span 2">${fmtQ(t2.q0)}</span>
      <span class="hd">q₁ (stored)</span><span style="grid-column: span 2">${fmtQ(q1Stored())}</span>
      <span class="hd">q₀ · q₁</span><span class="${d < 0 ? "bad" : ""}">${num(d, 3)}</span><span></span>
      <span class="hd">actual turn</span><span>${num(direct, 1)}°</span><span></span>
      ${row("slerp", "SLERP", BLUE)}${row("nlerp", "NLERP", GREEN)}${row("raw", "no check", RED)}
      <span class="hd" style="color:${GREEN}">NLERP fastest/slowest</span><span>${num(ratio, 2)}×</span><span></span>
    </div>`;
  const n = panel.querySelector("#n2");
  n.className = d < 0 ? "note warn" : "note";
  n.innerHTML = d < 0
    ? `q₀ · q₁ < 0: the stored q₁ is on the far side of the sphere. Without the sign check SLERP goes the long way, <b>${num(360 - direct, 0)}°</b> instead of ${num(direct, 0)}°. SLERP and NLERP negate q₁ first.`
    : `q₀ · q₁ ≥ 0, so all three take the short way. NLERP follows the same path as SLERP but not at constant speed: ${num(ratio, 2)}× faster in the middle than at the ends (theory: 1/cos²(Δθ/4) = ${num(1 / Math.cos(deg(direct / 4)) ** 2, 2)}). ${t2.flip ? "" : "Now tick “Store q₁ as −q₁”."}`;
  stage.draw();
}

function draw2(s) {
  s.grid({ size: 3.6, z: -1.3 });
  for (const [m, label, c] of METHODS2) {
    const o = OFF2[m];
    aircraft(s, qToR(t2.q0), o, { ghost: true, k: 1.3 });
    aircraft(s, qToR(t2.q1), o, { ghost: true, k: 1.3 });
    const pts = [];
    for (let i = 0; i <= 80; i++) pts.push(add(o, apply(qToR(interp2(m, (i / 80) * t2.s)), [0.1, 1.0, 0])));
    s.path(pts, { color: c, width: 3 });
    aircraft(s, qToR(interp2(m, t2.s)), o, { k: 1.3 });
    s.text(add(o, [0, 0, 1.35]), label, { color: c, font: "700 13px system-ui", bg: "rgba(255,255,255,.88)" });
  }
}

// ==========================================================================
// Tab 3: keyframes (the lesson's camera simulation, scaled down by 4)

const SC = 0.25, SUBJ = [0, 0, 1 * SC], KDT = 2;
const KEYS3 = [[-8, 0, 2, 0], [-5, -6, 3, 0], [2, -7, 4, 0], [7, -1, 5, 0], [5, 5, 6, 0], [0, 1.5, 10, 0], [-6, 4, 3, 25]];
const KPOS = KEYS3.map(([x, y, z]) => [x * SC, y * SC, z * SC]);
function lookAt(p, target, rollDeg) {
  const x = normalize(sub(target, p));
  const y = normalize(cross([0, 0, 1], x));
  const z = cross(x, y);
  return mul([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]], axisAngle([1, 0, 0], deg(rollDeg)));
}
const KR = KPOS.map((p, i) => lookAt(p, SUBJ, KEYS3[i][3]));
const KQ = KR.map((R) => store(qFromR(R)));
const KQc = qContinuous(KQ);
const KS = squadControls(KQc);
const T_END = KDT * (KEYS3.length - 1);
const HFOV = deg(35), VFOV = deg(24);

function camPos(t) {
  const i = Math.min(Math.floor(t / KDT), KEYS3.length - 2), h = t / KDT - i;
  const P = KPOS, p0 = P[Math.max(i - 1, 0)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(i + 2, P.length - 1)];
  return [0, 1, 2].map((j) => 0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * h + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * h * h + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * h ** 3));
}
const METHODS3 = {
  slerp: { name: "SLERP", color: BLUE, f: (i, h) => qSlerp(KQc[i], KQc[i + 1], h) },
  squad: { name: "SQUAD", color: GREEN, f: (i, h) => squad(KQc, KS, i, h) },
  raw: { name: "SLERP, no sign check", color: RED, f: (i, h) => qSlerp(KQ[i], KQ[i + 1], h, false) },
};
const camQ = (m, t) => {
  const i = Math.min(Math.floor(t / KDT), KEYS3.length - 2);
  return METHODS3[m].f(i, t / KDT - i);
};
const t3 = { t: 0, show: { slerp: true, squad: true, raw: false } };

// precompute turn rates and the statue's place in each picture, 60 samples per second
const FPS3 = 60, TS3 = Array.from({ length: T_END * FPS3 + 1 }, (_, i) => i / FPS3);
const DATA3 = Object.fromEntries(Object.keys(METHODS3).map((m) => {
  const qs = TS3.map((t) => camQ(m, t));
  const rate = qs.slice(1).map((q, i) => toDeg(norm(qBodyRate(qs[i], q, 1 / FPS3))));
  const view = qs.map((q, i) => {
    const d = apply(transpose3(qToR(q)), sub(SUBJ, camPos(TS3[i])));
    return d[0] > 1e-6 ? [-d[1] / d[0], d[2] / d[0]] : null;
  });
  return [m, { rate, view }];
}));
function transpose3(R) {
  return R[0].map((_, j) => R.map((r) => r[j]));
}

function buildTab3() {
  panel.innerHTML = `
    <h2>Show</h2><div id="o3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="sl3"></div>
    <h2>Camera turn rate |ω| (°/s)</h2>
    <canvas class="chart" id="chart3"></canvas>
    <h2>Viewfinder: where the statue is</h2>
    <canvas class="viewfinder" id="vf3"></canvas>
    <p class="note" id="n3"></p>`;
  for (const [m, M] of Object.entries(METHODS3)) {
    toggle(panel.querySelector("#o3"), `<b style="color:${M.color}">${M.name}</b>`, t3.show[m], (v) => { t3.show[m] = v; update3(); });
  }
  button(panel.querySelector("#b3"), "▶ Play the shot", play3, { primary: true });
  t3.sl = slider(panel.querySelector("#sl3"), { label: "t", min: 0, max: T_END, step: 0.01, value: t3.t, unit: " s", decimals: 2, onInput: (v) => { cancelAnim(); t3.t = v; update3(); } });
  stage.onDrag = null;
  caption.innerHTML = `A drone films a statue through 7 keyframes (dark cameras, K0…K6), as in the lesson's simulation. The coloured cameras fill in the orientation between them.`;
  stage.onDraw = draw3;
  update3();
}

function play3() {
  cancelAnim();
  cancelAnim = animate(T_END * 1000, (k) => {
    t3.t = k * T_END;
    t3.sl.set(t3.t);
    update3();
  });
}

function update3() {
  const on = Object.keys(METHODS3).filter((m) => t3.show[m]);
  const xs = TS3.slice(1).map((t) => t - 0.5 / FPS3);
  const ymax = on.includes("raw") ? 160 : 60;
  drawChart(panel.querySelector("#chart3"), {
    series: on.map((m) => ({ xs, ys: DATA3[m].rate, color: METHODS3[m].color })),
    xmax: T_END, ymax, cursor: t3.t, marks: KEYS3.map((_, i) => i * KDT), ylabel: `0 … ${ymax}°/s, keyframes every 2 s`,
  });
  drawViewfinder(panel.querySelector("#vf3"), on);
  const k = Math.min(Math.floor(t3.t / KDT), KEYS3.length - 2);
  const n = panel.querySelector("#n3");
  const nearKey = Math.abs(t3.t / KDT - Math.round(t3.t / KDT)) < 0.04 && t3.t > 0.1 && t3.t < T_END - 0.1;
  n.className = t3.show.raw && k === 3 ? "note warn" : "note";
  n.innerHTML = t3.show.raw && k === 3
    ? `Segment K3→K4: the stored keyframes have q₃ · q₄ = ${num(qDot(KQ[3], KQ[4]), 2)}. Without the sign check the camera swings ${num(360 - toDeg(qAngle(KQ[3], KQ[4])), 0)}° the wrong way and the statue leaves the picture.`
    : nearKey
      ? `At a keyframe: SLERP's turn rate has a corner here (a jerk in the footage), while SQUAD's passes through smoothly.`
      : `Segment K${k}→K${k + 1}, t = ${num(t3.t, 2)} s. Within a segment SLERP turns at a constant rate; SQUAD's rate varies, but has no corners at the keyframes.`;
  stage.draw();
}

function drawViewfinder(canvas, on) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const fh = Math.tan(HFOV), fv = Math.tan(VFOV);
  const sc = Math.min((w * 0.38) / fh, (h * 0.42) / fv);
  const cx = w / 2, cy = h / 2;
  ctx.strokeStyle = "#e6e9ee";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(cx - fh * sc, cy - fv * sc, 2 * fh * sc, 2 * fv * sc);
  ctx.strokeStyle = "rgba(230,233,238,.25)";
  ctx.beginPath();
  ctx.moveTo(cx - 8, cy); ctx.lineTo(cx + 8, cy); ctx.moveTo(cx, cy - 8); ctx.lineTo(cx, cy + 8);
  ctx.stroke();
  const i = Math.round(t3.t * FPS3);
  for (const m of on) {
    const v = DATA3[m].view;
    ctx.strokeStyle = METHODS3[m].color;
    ctx.globalAlpha = 0.7;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let started = false;
    for (let j = Math.max(0, i - 40); j <= i; j++) {
      if (!v[j]) { started = false; continue; }
      const X = cx + v[j][0] * sc, Y = cy - v[j][1] * sc;
      started ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
      started = true;
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    if (v[i]) {
      const X = Math.max(4, Math.min(w - 4, cx + v[i][0] * sc)), Y = Math.max(4, Math.min(h - 4, cy - v[i][1] * sc));
      ctx.fillStyle = METHODS3[m].color;
      ctx.beginPath();
      ctx.arc(X, Y, 5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.fillStyle = "#9aa2ad";
  ctx.font = "10px system-ui";
  ctx.fillText("frame", cx - fh * sc + 3, cy - fv * sc + 11);
  const lost = on.filter((m) => {
    const v = DATA3[m].view[i];
    return !v || Math.abs(v[0]) > fh || Math.abs(v[1]) > fv;
  });
  lost.forEach((m, j) => {
    ctx.fillStyle = METHODS3[m].color;
    ctx.font = "600 11px system-ui";
    ctx.fillText(`${METHODS3[m].name}: statue out of the picture`, 6, h - 8 - 14 * j);
  });
}

function frustum(s, R, p, color, { width = 2, alpha = 1, len = 0.55 } = {}) {
  const [x, y, z] = [col(R, 0), col(R, 1), col(R, 2)];
  const corner = (a, b) => add(p, scale(add(x, add(scale(y, a * Math.tan(HFOV)), scale(z, b * Math.tan(VFOV)))), len));
  const cs = [corner(1, 1), corner(-1, 1), corner(-1, -1), corner(1, -1)];
  for (const c of cs) s.line(p, c, { color, width, alpha });
  s.path([...cs, cs[0]], { color, width, alpha });
  s.line(corner(0.3, 1), corner(0, 1.45), { color, width, alpha }); // "up" tick on the image's top edge
  s.line(corner(-0.3, 1), corner(0, 1.45), { color, width, alpha });
}

function draw3(s) {
  s.grid({ size: 2.5, z: 0 });
  // statue
  s.box(I3(), [0, 0, SUBJ[2] / 2], [0.16, 0.16, SUBJ[2]], { tint: "#c9ced6" });
  s.dot(SUBJ, { r: 6, color: "#4a525c" });
  // path and keyframes
  const pts = [];
  for (let i = 0; i <= 240; i++) pts.push(camPos((i / 240) * T_END));
  s.path(pts, { color: "#9aa2ad", width: 1.5, dash: [5, 4] });
  KPOS.forEach((p, i) => {
    frustum(s, KR[i], p, "#4a525c", { width: 1.2, alpha: 0.45, len: 0.4 });
    s.text(add(p, [0, 0, 0.32]), `K${i}`, { color: "#4a525c", font: "600 11px system-ui" });
  });
  const p = camPos(t3.t);
  for (const [m, M] of Object.entries(METHODS3)) {
    if (!t3.show[m]) continue;
    const R = qToR(camQ(m, t3.t));
    frustum(s, R, p, M.color, { width: 2.4, len: 0.7 });
    s.line(p, add(p, scale(col(R, 0), 1.6)), { color: M.color, width: 1, dash: [4, 4], alpha: 0.7 });
  }
  s.dot(p, { r: 4, color: "#1b1f24" });
}

// ==========================================================================

const builders = [buildTab1, buildTab2, buildTab3];
const views = [
  { yaw: deg(32), pitch: deg(18), dist: 7.2, target: [0, 0, 0] },
  { yaw: deg(10), pitch: deg(20), dist: 7.4, target: [0, 0, 0] },
  { yaw: deg(-58), pitch: deg(28), dist: 6.6, target: [0, 0, 0.8] },
];
const selectTab = tabs(document.getElementById("tabs"), ["Half angles", "SLERP and the sign", "Keyframes"], (i) => {
  cancelAnim();
  Object.assign(stage, views[i]);
  builders[i]();
});

selectTab({ "#slerp": 1, "#keyframes": 2 }[location.hash] ?? 0);
reportHeight();
