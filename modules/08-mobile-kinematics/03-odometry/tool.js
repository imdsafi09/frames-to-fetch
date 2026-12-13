// Odometry Lab: Lesson 8.3
//   Tab 1  "Calibrate"    a robot whose real wheels differ from the spec drives a square both ways; odometry with the
//                         specified or the calibrated parameters
//   Tab 2  "Uncertainty"  wheel noise propagated as a covariance (2σ ellipses) against a cloud of Monte Carlo robots
//   Tab 3  "Slip"         a slippery patch: wheels alone, a gyro alone, and gyrodometry

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 60, center: [0, 0], minScale: 4 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2";
let tab = 0;
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const DEG = Math.PI / 180;
const NT = 2000, R0 = 0.05, B0 = 0.3, DT = 0.02;

// ------------------------------------------------------------------ loop, view, helpers
let loopId = null, loopGen = 0;
function startLoop(fn) {
  stopLoop();
  const gen = loopGen;
  let last = performance.now();
  const tick = (now) => {
    if (gen !== loopGen) return;
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
    last = now;
    fn(dt);
    loopId = requestAnimationFrame(tick);
  };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
  loopGen++;
  if (loopId !== null) cancelAnimationFrame(loopId);
  loopId = null;
}
function fitView(s, x0, x1, y0, y1, frac = 0.92) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function logSlider(parent, { label, e0, e1, value, onInput, fmt }) {
  const sl = slider(parent, { label, min: e0, max: e1, step: 0.05, value: Math.log10(value), decimals: 2, onInput: (e) => { out.textContent = fmt(10 ** e); onInput(10 ** e); } });
  const out = sl.el.querySelector("output");
  out.textContent = fmt(value);
  return sl;
}
const sci = (v) => { const e = Math.floor(Math.log10(v)); return `${num(v / 10 ** e, 1)}×10<sup>${e}</sup>`; };
function rng(seed) {
  let a = seed >>> 0, spare = null;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => { if (spare !== null) { const s = spare; spare = null; return s; } let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0); const f = Math.sqrt((-2 * Math.log(r)) / r); spare = y * f; return x * f; };
}
const update = (p, ds, dth) => { const a = p[2] + dth / 2; return [p[0] + ds * Math.cos(a), p[1] + ds * Math.sin(a), p[2] + dth]; };
function drawBot(s, p, color, { alpha = 1, size = 0.18 } = {}) {
  const [x, y, th] = p, c = Math.cos(th), si = Math.sin(th);
  const W = (u, v) => [x + size * (u * c - v * si), y + size * (u * si + v * c)];
  s.poly([W(1.2, 0), W(-0.8, 0.7), W(-0.5, 0), W(-0.8, -0.7)], { fill: color, stroke: INK, width: 1, alpha });
}
function ellipse(c, P, n = 2) {
  const a = P[0][0], b = P[0][1], d = P[1][1];
  const tr = (a + d) / 2, det = Math.sqrt(Math.max(0, ((a - d) / 2) ** 2 + b * b));
  const l1 = tr + det, l2 = Math.max(0, tr - det), ang = 0.5 * Math.atan2(2 * b, a - d);
  return Array.from({ length: 73 }, (_, i) => {
    const t = (i * Math.PI) / 36, u = n * Math.sqrt(l1) * Math.cos(t), v = n * Math.sqrt(l2) * Math.sin(t);
    return [c[0] + u * Math.cos(ang) - v * Math.sin(ang), c[1] + u * Math.sin(ang) + v * Math.cos(ang)];
  });
}

// ==========================================================================
// Tab 1: systematic errors and calibration

const t1 = { rl: 49.9, rr: 50.2, b: 305, mode: 0, cal: null, fit: true, play: 0, res: null };
function driveSquare(sign, rl, rr, b) {
  // the true robot drives a perfect 4 m square (0.3 m/s legs, 90° turns at 0.5 rad/s); returns cumulative integer ticks
  const cmds = [];
  for (let i = 0; i < 4; i++) cmds.push([0.3, 0, 4 / 0.3], [0, sign * 0.5, Math.PI]);
  let tl = 0, tr = 0, p = [0, 0, 0];
  const TL = [0], TR = [0], T = [p];
  for (const [v, om, D] of cmds) {
    const n = Math.round(D / DT);
    for (let k = 0; k < n; k++) {
      const sl = (v - (om * b) / 2) * DT, sr = (v + (om * b) / 2) * DT;
      tl += (sl / (2 * Math.PI * rl)) * NT; tr += (sr / (2 * Math.PI * rr)) * NT;
      TL.push(Math.floor(tl)); TR.push(Math.floor(tr));
      p = update(p, (sl + sr) / 2, (sr - sl) / b); T.push(p);
    }
  }
  return { TL, TR, T };
}
function odo(TL, TR, rl, rr, b) {
  const P = [[0, 0, 0]];
  for (let i = 1; i < TL.length; i++) {
    const sl = (2 * Math.PI * rl * (TL[i] - TL[i - 1])) / NT, sr = (2 * Math.PI * rr * (TR[i] - TR[i - 1])) / NT;
    P.push(update(P[P.length - 1], (sl + sr) / 2, (sr - sl) / b));
  }
  return P;
}
function calibrate1() {
  // the straight 5 m run and five spins, on the true robot; measured exactly
  const rl = t1.rl / 1000, rr = t1.rr / 1000, b = t1.b / 1000;
  const pl = 5 / rl, pr = 5 / rr; // wheel angles for a straight 5 m run
  const spin = 10 * Math.PI * (b / 2);
  const ql = -spin / rl, qr = spin / rr;
  // [pl pr 0; -pl pr 0; -ql qr -10π] [rl rr b] = [10 0 0]  (straight run with no heading change)
  const det2 = 2 * pl * pr;
  const erl = (10 * pr) / det2, err = (10 * pl) / det2;
  const eb = (err * qr - erl * ql) / (10 * Math.PI);
  t1.cal = [erl, err, eb];
}
function build1() {
  const rl = t1.rl / 1000, rr = t1.rr / 1000, b = t1.b / 1000;
  const par = t1.mode === 1 && t1.cal ? t1.cal : [R0, R0, B0];
  const out = {};
  for (const [name, sg] of [["ccw", 1], ["cw", -1]]) {
    const { TL, TR, T } = driveSquare(sg, rl, rr, b);
    const O = odo(TL, TR, ...par);
    const e = O[O.length - 1], tr = T[T.length - 1];
    out[name] = { O, T, err: Math.hypot(e[0] - tr[0], e[1] - tr[1]), herr: wrap(e[2] - tr[2]) / DEG };
  }
  // the two error sources, as the odometry would see them per leg and per lap
  const leg = (4 * (par[0] / rl - par[1] / rr) * (1 / par[2])) / DEG * -1;
  const lap = 360 * ((b / 2) * (par[1] / rr + par[0] / rl) / par[2] - 1);
  t1.res = { out, leg, lap, par };
}
function refresh1() {
  const { out, leg, lap, par } = t1.res;
  panel.querySelector("#st1").innerHTML = statRows([
    ["odometry uses", `r<sub>L</sub> ${num(par[0] * 1000, 2)}, r<sub>R</sub> ${num(par[1] * 1000, 2)} mm`, `b ${num(par[2] * 1000, 2)} mm`],
    [`<span style="color:${BLUE}">counter-clockwise</span>`, `${num(out.ccw.err * 1000, 1)} mm off`, `heading ${num(out.ccw.herr, 2)}°`],
    [`<span style="color:${RED}">clockwise</span>`, `${num(out.cw.err * 1000, 1)} mm off`, `heading ${num(out.cw.herr, 2)}°`],
    ["radii: veer per 4 m leg", `${num(leg, 2)}°`, "same both ways"],
    ["track: turn error per lap", `${num(lap, 2)}°`, "sign follows the turns"],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Systematic errors</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Spec: wheels ${R0 * 1000} mm, track ${B0 * 1000} mm. The sliders set what the real robot has; it drives a perfect 4 m square each way.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="seg1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">Unequal radii make each straight leg look curved the same way whichever way the square is driven; a wrong track width scales every turn in the direction of turning. So the two add one way round and cancel the other.</p>`;
  const upd = () => { t1.cal = null; if (t1.mode === 1) calibrate1(); build1(); refresh1(); t1.play = 0; };
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "r<sub>L</sub>", min: 49, max: 51, step: 0.05, value: t1.rl, unit: " mm", decimals: 2, onInput: (v) => { t1.rl = v; upd(); } });
  slider(sl, { label: "r<sub>R</sub>", min: 49, max: 51, step: 0.05, value: t1.rr, unit: " mm", decimals: 2, onInput: (v) => { t1.rr = v; upd(); } });
  slider(sl, { label: "track", min: 290, max: 320, step: 0.5, value: t1.b, unit: " mm", decimals: 1, onInput: (v) => { t1.b = v; upd(); } });
  segmented(panel.querySelector("#seg1"), ["Specification", "Calibrated"], t1.mode, (i) => { t1.mode = i; upd(); });
  button(panel.querySelector("#b1"), "Perfect robot", () => { t1.rl = 50; t1.rr = 50; t1.b = 300; buildTab1(); });
  stage.handles = [];
  caption.innerHTML = `<b>Calibrate</b>: the <span style="color:${GREY}">true square</span>, and odometry's view of it driven <span style="color:${BLUE}">counter-clockwise</span> and <span style="color:${RED}">clockwise</span>.`;
  hint.textContent = "Change the real robot, then calibrate";
  if (t1.mode === 1) calibrate1();
  build1(); refresh1();
  startLoop((dt) => { t1.play += dt / 12; if (t1.play > 1.25) t1.play = 0; stage.draw(); });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -1.5, 5.5, -5.2, 5.2); }
  s.grid({ minor: 0.25, major: 1 });
  const { out } = t1.res;
  s.poly([[0, 0], [4, 0], [4, 4], [0, 4]], { stroke: GREY, width: 5, alpha: 0.4 });
  s.poly([[0, 0], [4, 0], [4, -4], [0, -4]], { stroke: GREY, width: 5, alpha: 0.4 });
  const f = Math.min(1, t1.play);
  for (const [k, col] of [["ccw", BLUE], ["cw", RED]]) {
    const O = out[k].O, T = out[k].T, n = Math.max(1, Math.floor(f * (O.length - 1)));
    s.poly(O.slice(0, n + 1).map((p) => [p[0], p[1]]), { stroke: col, width: 1.8, closed: false });
    drawBot(s, T[n], GREY, { alpha: 0.6 });
    drawBot(s, O[n], col);
    if (f >= 1) s.line([T[n][0], T[n][1]], [O[n][0], O[n][1]], { color: col, width: 1, dash: [3, 3] });
  }
  s.dot([0, 0], { r: 4, color: INK });
}

// ==========================================================================
// Tab 2: random error

const t2 = { k: 2e-5, path: 0, fit: true, play: 0, res: null, seed: 1 };
const L2 = 20, STEP2 = 0.05, NMC = 400;
function build2() {
  const n = Math.round(L2 / STEP2), k = t2.k, R = 3;
  const [sl0, sr0] = t2.path === 0 ? [STEP2, STEP2] : [STEP2 * (R - B0 / 2) / R, STEP2 * (R + B0 / 2) / R];
  const g = rng(t2.seed);
  let X = Array.from({ length: NMC }, () => [0, 0, 0]);
  let p = [0, 0, 0], P = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const poses = [p], covs = [P], clouds = [X];
  for (let i = 0; i < n; i++) {
    X = X.map((q) => { const el = sl0 + g() * Math.sqrt(k * sl0), er = sr0 + g() * Math.sqrt(k * sr0); return update(q, (el + er) / 2, (er - el) / B0); });
    // covariance propagation (exercise 6)
    const ds = (sl0 + sr0) / 2, dth = (sr0 - sl0) / B0, a = p[2] + dth / 2, c = Math.cos(a), si = Math.sin(a);
    const Fp = [[1, 0, -ds * si], [0, 1, ds * c], [0, 0, 1]];
    const Fs = [[c / 2 + (ds * si) / (2 * B0), c / 2 - (ds * si) / (2 * B0)], [si / 2 - (ds * c) / (2 * B0), si / 2 + (ds * c) / (2 * B0)], [-1 / B0, 1 / B0]];
    const q = [k * sl0, k * sr0];
    const Pn = [0, 1, 2].map((r) => [0, 1, 2].map((cc) => {
      let v = 0;
      for (let i2 = 0; i2 < 3; i2++) for (let j = 0; j < 3; j++) v += Fp[r][i2] * P[i2][j] * Fp[cc][j];
      return v + Fs[r][0] * q[0] * Fs[cc][0] + Fs[r][1] * q[1] * Fs[cc][1];
    }));
    p = update(p, ds, dth); P = Pn;
    poses.push(p); covs.push(P); clouds.push(X);
  }
  t2.res = { poses, covs, clouds, n };
}
function stats2(i) {
  const { poses, covs, clouds } = t2.res, p = poses[i], P = covs[i], X = clouds[i];
  const c = Math.cos(p[2]), s = Math.sin(p[2]);
  // along / sideways components (rotate into the robot's frame at the estimate)
  const along = Math.sqrt(Math.max(0, c * c * P[0][0] + 2 * c * s * P[0][1] + s * s * P[1][1]));
  const side = Math.sqrt(Math.max(0, s * s * P[0][0] - 2 * c * s * P[0][1] + c * c * P[1][1]));
  let inside = 0;
  const det = P[0][0] * P[1][1] - P[0][1] ** 2;
  if (det > 0) for (const q of X) { const dx = q[0] - p[0], dy = q[1] - p[1]; if ((P[1][1] * dx * dx - 2 * P[0][1] * dx * dy + P[0][0] * dy * dy) / det <= 4) inside++; }
  let mx = 0, my = 0;
  for (const q of X) { mx += q[0]; my += q[1]; }
  mx /= X.length; my /= X.length;
  return { along, side, head: Math.sqrt(P[2][2]), inside: inside / X.length, behind: c * (p[0] - mx) + s * (p[1] - my) };
}
function refresh2() {
  const i = Math.min(t2.res.n, Math.floor(t2.play / STEP2)), st = stats2(i);
  panel.querySelector("#st2").innerHTML = statRows([
    ["distance", `${num(i * STEP2, 1)} m`, ""],
    ["σ along / sideways", `${num(st.along * 1000, 1)} / ${num(st.side * 1000, 1)} mm`, "propagated"],
    ["σ heading", `${num(st.head / DEG, 2)}°`, `${num((st.head / DEG) * 17.45, 0)} mm off course per metre`],
    ["inside the 2σ ellipse", `<span style="color:${st.inside < 0.8 ? RED : GREEN}">${num(100 * st.inside, 1)} %</span>`, "a Gaussian: 86.5 %"],
    ["cloud's mean behind the estimate", `${num(st.behind * 1000, 1)} mm`, "the banana"],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Random error</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Each wheel's distance has an error of variance k per metre rolled. ${NMC} robots drive the same commands; the red ellipses are the propagated 2σ covariance.</p>
    <div class="btn-row" id="seg2"></div>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Heading error is carried forward into position, so sideways error grows as d<sup>1.5</sup> while the error along the path grows as √d. With more noise the cloud bends into a banana that a straight ellipse can't cover.</p>`;
  const upd = () => { build2(); t2.play = 0; refresh2(); };
  segmented(panel.querySelector("#seg2"), ["Straight 20 m", "Circle, radius 3 m"], t2.path, (i) => { t2.path = i; t2.fit = true; upd(); });
  logSlider(panel.querySelector("#sl2"), { label: "noise k", e0: -6, e1: -3, value: t2.k, fmt: (v) => `${num(v / 10 ** Math.floor(Math.log10(v)), 1)}e${Math.floor(Math.log10(v))} m`, onInput: (v) => { t2.k = v; upd(); } });
  button(panel.querySelector("#b2"), "New noise", () => { t2.seed++; upd(); });
  stage.handles = [];
  caption.innerHTML = `<b>Uncertainty</b>: <span style="color:${BLUE}">Monte Carlo robots</span>, odometry's <span style="color:${INK}">estimate</span> and the <span style="color:${RED}">2σ ellipses</span> of the propagated covariance.`;
  hint.textContent = "Raise the noise; try the circle";
  upd();
  let fr = 0;
  startLoop((dt) => { t2.play += dt * 2.5; if (t2.play > L2 + 3) t2.play = 0; if (fr++ % 4 === 0) refresh2(); stage.draw(); });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; t2.path === 0 ? fitView(s, -1, 21, -4, 4) : fitView(s, -4.5, 4.5, -0.8, 7); }
  s.grid({ minor: 0.5, major: 1 });
  const { poses, covs, clouds, n } = t2.res, i = Math.min(n, Math.floor(t2.play / STEP2));
  s.poly(poses.map((p) => [p[0], p[1]]), { stroke: GREY, width: 1.5, closed: false, dash: [5, 4] });
  for (let j = 40; j <= i; j += 40) s.poly(ellipse(poses[j], covs[j]), { stroke: RED, width: 1, alpha: 0.45, closed: false });
  for (const q of clouds[i]) s.dot([q[0], q[1]], { r: 1.6, color: BLUE, alpha: 0.5 });
  if (i > 0) s.poly(ellipse(poses[i], covs[i]), { stroke: RED, width: 2, closed: false });
  drawBot(s, poses[i], INK, { size: 0.15 });
}

// ==========================================================================
// Tab 3: slip and the gyro

const t3 = { slip: 40, bias: 0.057, seed: 1, fit: true, play: 0, res: null };
const T3 = 60, THR = 0.004, K3 = 2e-6, GN = 0.005;
function build3() {
  const g = rng(100 + t3.seed), n = Math.round(T3 / DT), bias = t3.bias * DEG;
  let truth = [0, 0, 0];
  const est = { wheels: [[0, 0, 0]], gyro: [[0, 0, 0]], gyrodo: [[0, 0, 0]] }, T = [truth];
  let used = 0;
  for (let i = 0; i < n; i++) {
    const t = i * DT, om = 0.25 * Math.sin((2 * Math.PI * (i + 0.5) * DT) / 30), v = 0.3;
    const sl = (v - (om * B0) / 2) * DT, sr = (v + (om * B0) / 2) * DT;
    truth = update(truth, (sl + sr) / 2, (sr - sl) / B0); T.push(truth);
    const slip = t >= 20 && t < 21.5 ? t3.slip / 100 : 0;
    const ml = sl + g() * Math.sqrt(K3 * Math.abs(sl)), mr = sr * (1 + slip) + g() * Math.sqrt(K3 * Math.abs(sr));
    const ds = (ml + mr) / 2, dthw = (mr - ml) / B0, dthg = (om + bias + GN * g()) * DT;
    est.wheels.push(update(est.wheels[i], ds, dthw));
    est.gyro.push(update(est.gyro[i], ds, dthg));
    const useG = Math.abs(dthg - dthw) > THR;
    if (useG) used++;
    est.gyrodo.push(update(est.gyrodo[i], ds, useG ? dthg : dthw));
  }
  t3.res = { T, est, n, used };
}
const K3N = [{ k: "wheels", name: "wheels only", col: ORANGE }, { k: "gyro", name: "gyro heading only", col: PURPLE }, { k: "gyrodo", name: "gyrodometry", col: GREEN }];
function refresh3() {
  const { T, est, n, used } = t3.res, i = Math.min(n, Math.floor(t3.play / DT));
  const rows = [["", "error now", "heading error"]];
  for (const { k, name, col } of K3N) {
    const p = est[k][i];
    rows.push([`<span style="color:${col}">${name}</span>`, `${num(1000 * Math.hypot(p[0] - T[i][0], p[1] - T[i][1]), 0)} mm`, `${num(wrap(p[2] - T[i][2]) / DEG, 2)}°`]);
  }
  rows.push(["time", `${num(i * DT, 1)} s of ${T3}`, `gyro used for ${used} of ${n} steps`]);
  panel.querySelector("#st3").innerHTML = statRows(rows);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Slip, and a gyro</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">From 20 s to 21.5 s the right wheel spins faster than it rolls. Gyrodometry uses the wheels' heading change unless the gyro disagrees by more than ${THR} rad in a step.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">The wheels are fooled by slip; the gyro isn't, but its bias integrates into a heading drift that never stops. Each covers the other's weakness — and still the error grows: only absolute measurements (Module 9) can bound it.</p>`;
  const upd = () => { build3(); refresh3(); t3.play = 0; };
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "slip", min: 0, max: 100, step: 5, value: t3.slip, unit: " %", decimals: 0, onInput: (v) => { t3.slip = v; upd(); } });
  slider(sl, { label: "gyro bias", min: 0, max: 0.3, step: 0.005, value: t3.bias, unit: "°/s", decimals: 3, onInput: (v) => { t3.bias = v; upd(); } });
  button(panel.querySelector("#b3"), "New noise", () => { t3.seed++; upd(); });
  stage.handles = [];
  caption.innerHTML = `<b>Slip</b>: the <span style="color:${GREY}">true route</span> with its <span style="color:${RED}">slippery patch</span>, and <span style="color:${ORANGE}">wheels only</span>, <span style="color:${PURPLE}">gyro only</span> and <span style="color:${GREEN}">gyrodometry</span>.`;
  hint.textContent = "Change the slip and the gyro bias";
  upd();
  let fr = 0;
  startLoop((dt) => { t3.play += dt * 6; if (t3.play > T3 + 4) t3.play = 0; if (fr++ % 4 === 0) refresh3(); stage.draw(); });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -4, 8, -0.8, 13.5); }
  s.grid({ minor: 0.5, major: 1 });
  const { T, est, n } = t3.res, i = Math.min(n, Math.floor(t3.play / DT));
  s.poly(T.map((p) => [p[0], p[1]]), { stroke: GREY, width: 5, closed: false, alpha: 0.35 });
  s.poly(T.slice(Math.round(20 / DT), Math.round(21.5 / DT)).map((p) => [p[0], p[1]]), { stroke: RED, width: 9, closed: false, alpha: 0.3 });
  for (const { k, col } of K3N) {
    s.poly(est[k].slice(0, i + 1).map((p) => [p[0], p[1]]), { stroke: col, width: 1.8, closed: false });
    drawBot(s, est[k][i], col);
  }
  drawBot(s, T[i], GREY, { alpha: 0.7 });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Calibrate", "Uncertainty", "Slip"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#uncertainty": 1, "#slip": 2 }[location.hash] ?? 0);
reportHeight();
