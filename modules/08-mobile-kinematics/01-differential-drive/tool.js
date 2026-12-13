// Drive Lab: Lesson 8.1
//   Tab 1  "Drive"      two wheel-speed sliders (or arrow keys) drive the robot; the ICC and turning circle live
//   Tab 2  "Integrate"  odometry of a two-loop drive with Euler, midpoint and exact-arc steps at a chosen rate
//   Tab 3  "Sideways"   forward–turn–back–turn wiggles, or parallel parking, to move sideways

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 200, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const RW = 0.05, BW = 0.3, WMAX = 10;

// ------------------------------------------------------------------ loop, view, charts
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
const niceTop = (v) => { if (!(v > 0)) return 1; const p = 10 ** Math.floor(Math.log10(v)), m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };
function chart(cv, { xmin, xmax, series, title = "", xlabel = "", cursor = null, sym = true, unit = "" }) {
  const { ctx, w, h } = sizeCanvas(cv);
  let top = 0;
  for (const s of series) for (const y of s.ys) if (Number.isFinite(y)) top = Math.max(top, Math.abs(y));
  top = niceTop(top * 1.05);
  const ymin = sym ? -top : 0, ymax = top;
  const Lm = 40, Bm = xlabel ? 16 : 6, T = 14;
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(y, ymin, ymax) - ymin) / (ymax - ymin)) * (h - Bm - T);
  ctx.font = "10px system-ui";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const v of sym ? [-top, 0, top] : [0, top]) {
    ctx.strokeStyle = v === 0 ? "#c4c9d0" : "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(`${num(v, Math.abs(top) < 10 ? 1 : 0)}${v ? unit : ""}`, Lm - 3, Y(v) + 3);
  }
  for (const { xs, ys, color, width = 1.5 } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    let pen = false;
    xs.forEach((x, i) => {
      if (!Number.isFinite(ys[i])) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
  }
  if (cursor !== null) { ctx.strokeStyle = INK2; ctx.beginPath(); ctx.moveTo(X(cursor), T); ctx.lineTo(X(cursor), h - Bm); ctx.stroke(); }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 10);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}

// ------------------------------------------------------------------ kinematics
const toBody = (wl, wr) => [(RW * (wr + wl)) / 2, (RW * (wr - wl)) / BW];
const toWheels = (v, om) => [(v - (om * BW) / 2) / RW, (v + (om * BW) / 2) / RW];
function step(kind, p, v, om, dt) {
  const [x, y, th] = p;
  if (kind === "euler") return [x + v * Math.cos(th) * dt, y + v * Math.sin(th) * dt, th + om * dt];
  if (kind === "midpoint") { const tm = th + (om * dt) / 2; return [x + v * Math.cos(tm) * dt, y + v * Math.sin(tm) * dt, th + om * dt]; }
  if (Math.abs(om) < 1e-9) return [x + v * dt * Math.cos(th), y + v * dt * Math.sin(th), th];
  const t2 = th + om * dt;
  return [x + (v / om) * (Math.sin(t2) - Math.sin(th)), y - (v / om) * (Math.cos(t2) - Math.cos(th)), t2];
}
/** Draw the robot: a round body, two wheels, a heading mark. scale: 1 = real size (0.36 m across). */
function drawRobot(s, p, { color = BLUE, alpha = 1, scale = 1 } = {}) {
  const [x, y, th] = p, c = Math.cos(th), si = Math.sin(th);
  const W = (u, v) => [x + scale * (u * c - v * si), y + scale * (u * si + v * c)];
  const circ = Array.from({ length: 24 }, (_, i) => W(0.17 * Math.cos((i * Math.PI) / 12), 0.17 * Math.sin((i * Math.PI) / 12)));
  s.poly(circ, { fill: color, stroke: INK, width: 1, alpha: 0.35 * alpha });
  for (const sgn of [1, -1]) s.poly([W(-0.05, sgn * 0.13), W(0.05, sgn * 0.13), W(0.05, sgn * 0.17), W(-0.05, sgn * 0.17)], { fill: INK, alpha });
  s.line(W(0, 0), W(0.16, 0), { color: INK, width: 2, alpha });
}

// ==========================================================================
// Tab 1: drive

const t1 = { wl: 4, wr: 6, pose: [-1.2, -0.6, 0.3], trail: [], fit: true, mode: 1, keys: {} };
const ARENA = [-2.2, 2.2, -1.6, 1.6];
function refresh1() {
  const [v, om] = toBody(t1.wl, t1.wr), R = Math.abs(om) < 1e-9 ? Infinity : v / om;
  panel.querySelector("#st1").innerHTML = statRows([
    ["forward speed v", `${num(v, 3)} m/s`, `r(ω<sub>R</sub> + ω<sub>L</sub>)/2`],
    ["turn rate ω", `${num(om, 3)} rad/s`, `r(ω<sub>R</sub> − ω<sub>L</sub>)/b`],
    ["turning radius R = v/ω", Number.isFinite(R) ? `${num(R, 3)} m` : "∞ (straight)", Number.isFinite(R) ? (Math.abs(R) < 1e-9 ? "spin in place" : Math.abs(Math.abs(R) - BW / 2) < 1e-6 ? "pivot on a wheel" : R > 0 ? "centre on the left" : "centre on the right") : ""],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Drive with two wheels</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">ω<sub>L</sub>, ω<sub>R</sub>: wheel speeds (rad/s, limit ±${WMAX}) · r = ${RW} m, b = ${BW} m · arrow keys: drive (↑↓ speed, ←→ turn)</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.4rem 0 .2rem">With the arrow keys, a turn beyond the wheel limits is</p>
    <div class="btn-row" id="seg1"></div>
    <p class="note" id="n1">The grey dot is the instantaneous centre of curvature: the robot is rotating about it right now. Equal wheel speeds push it to infinity; opposite speeds pull it into the robot.</p>`;
  const sl = panel.querySelector("#sl1");
  const sL = slider(sl, { label: "ω<sub>L</sub>", min: -WMAX, max: WMAX, step: 0.5, value: t1.wl, unit: " rad/s", decimals: 1, onInput: (v) => { t1.wl = v; refresh1(); } });
  const sR = slider(sl, { label: "ω<sub>R</sub>", min: -WMAX, max: WMAX, step: 0.5, value: t1.wr, unit: " rad/s", decimals: 1, onInput: (v) => { t1.wr = v; refresh1(); } });
  const set = (wl, wr) => { t1.wl = wl; t1.wr = wr; sL.set(wl); sR.set(wr); refresh1(); };
  t1.set = set;
  const b1 = panel.querySelector("#b1");
  button(b1, "Stop", () => set(0, 0), { primary: true });
  button(b1, "Straight", () => set(6, 6));
  button(b1, "Spin", () => set(-3, 3));
  button(b1, "Pivot", () => set(0, 5));
  button(b1, "Arc", () => set(4, 6));
  button(b1, "Reset", () => { t1.pose = [-1.2, -0.6, 0.3]; t1.trail = []; });
  segmented(panel.querySelector("#seg1"), ["Clip each wheel", "Scale both"], t1.mode, (i) => { t1.mode = i; });
  stage.handles = [];
  caption.innerHTML = `<b>Drive</b>: set the wheel speeds and watch the robot, its <span style="color:${GREY}">turning circle</span> and the ICC. Click the canvas and use the arrow keys to drive.`;
  hint.textContent = "Move the sliders or use the arrow keys";
  refresh1();
  startLoop((dt) => {
    // keyboard: desired (v, ω), then clip or scale to the wheel limits
    const k = t1.keys;
    if (k.ArrowUp || k.ArrowDown || k.ArrowLeft || k.ArrowRight) {
      const v = (k.ArrowUp ? 0.6 : 0) - (k.ArrowDown ? 0.4 : 0), om = (k.ArrowLeft ? 3 : 0) - (k.ArrowRight ? 3 : 0);
      let [wl, wr] = toWheels(v, om);
      if (t1.mode === 0) { wl = clamp(wl, -WMAX, WMAX); wr = clamp(wr, -WMAX, WMAX); } else { const f = Math.max(1, Math.abs(wl) / WMAX, Math.abs(wr) / WMAX); wl /= f; wr /= f; }
      if (Math.abs(wl - t1.wl) > 1e-6 || Math.abs(wr - t1.wr) > 1e-6) t1.set(Math.round(wl * 100) / 100, Math.round(wr * 100) / 100);
    }
    const [v, om] = toBody(t1.wl, t1.wr);
    let p = step("exact", t1.pose, v, om, dt);
    // wrap around the arena edges
    let jumped = false;
    if (p[0] < ARENA[0]) { p[0] += ARENA[1] - ARENA[0]; jumped = true; } else if (p[0] > ARENA[1]) { p[0] -= ARENA[1] - ARENA[0]; jumped = true; }
    if (p[1] < ARENA[2]) { p[1] += ARENA[3] - ARENA[2]; jumped = true; } else if (p[1] > ARENA[3]) { p[1] -= ARENA[3] - ARENA[2]; jumped = true; }
    t1.pose = [p[0], p[1], wrap(p[2])];
    t1.trail.push(jumped ? null : [p[0], p[1]]);
    if (t1.trail.length > 900) t1.trail.shift();
    stage.draw();
  });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, ARENA[0], ARENA[1], ARENA[2], ARENA[3] + 0.3); }
  s.grid({ minor: 0.1, major: 0.5 });
  s.poly([[ARENA[0], ARENA[2]], [ARENA[1], ARENA[2]], [ARENA[1], ARENA[3]], [ARENA[0], ARENA[3]]], { stroke: "#8a7a62", width: 1.5 });
  // trail, broken where the robot wrapped
  let seg = [];
  for (const q of [...t1.trail, null]) { if (q) seg.push(q); else { if (seg.length > 1) s.poly(seg, { stroke: BLUE, width: 1.5, closed: false, alpha: 0.6 }); seg = []; } }
  const [v, om] = toBody(t1.wl, t1.wr), [x, y, th] = t1.pose;
  // the axle line and the ICC
  const n = [-Math.sin(th), Math.cos(th)];
  s.line([x - 3 * n[0], y - 3 * n[1]], [x + 3 * n[0], y + 3 * n[1]], { color: GREY, width: 1, dash: [3, 5] });
  if (Math.abs(om) > 1e-9) {
    const R = v / om, c = [x - R * Math.sin(th), y + R * Math.cos(th)];
    if (Math.abs(R) > 1e-6) s.poly(Array.from({ length: 73 }, (_, i) => [c[0] + Math.abs(R) * Math.cos((i * Math.PI) / 36), c[1] + Math.abs(R) * Math.sin((i * Math.PI) / 36)]), { stroke: GREY, width: 1.2, dash: [6, 4] });
    s.dot(c, { r: 5, color: INK2 });
    s.text(c, "ICC", { color: INK2, font: "600 11px system-ui", offset: [8, -8] });
  }
  // wheel speed arrows
  for (const [sgn, w] of [[1, t1.wl], [-1, t1.wr]]) {
    const base = [x + sgn * 0.15 * Math.sin(th), y - sgn * 0.15 * Math.cos(th)], L = (RW * w) * 0.8;
    if (Math.abs(L) > 1e-3) s.arrow(base, [base[0] + L * Math.cos(th), base[1] + L * Math.sin(th)], { color: w >= 0 ? GREEN : RED, width: 2 });
  }
  drawRobot(s, t1.pose);
  s.text([ARENA[0], ARENA[3] + 0.18], `v = ${num(v, 2)} m/s   ω = ${num(om, 2)} rad/s`, { color: INK2, font: "12px system-ui" });
}
window.addEventListener("keydown", (e) => { if (tab === 0 && e.key.startsWith("Arrow")) { t1.keys[e.key] = true; e.preventDefault(); } });
window.addEventListener("keyup", (e) => { if (e.key.startsWith("Arrow")) t1.keys[e.key] = false; });

// ==========================================================================
// Tab 2: odometry integration

const T8 = 16;
const t2 = { rate: 5, fit: true, res: null, play: 0 };
const fig8Avg = (t, dt) => { const w = (2 * Math.PI) / T8; return [0.4, (1.2 * (Math.cos(w * t) - Math.cos(w * (t + dt)))) / (w * dt)]; };
function build2() {
  const h = 0.002, truth = [[0, 0, 0]];
  for (let k = 0; k * h < T8 - 1e-9; k++) truth.push(step("exact", truth[truth.length - 1], ...fig8Avg(k * h, h), h));
  const dt = 1 / t2.rate, n = Math.round(T8 / dt), kinds = ["euler", "midpoint", "exact"], est = {}, err = {};
  for (const kd of kinds) {
    const P = [[0, 0, 0]];
    for (let k = 0; k < n; k++) P.push(step(kd, P[P.length - 1], ...fig8Avg(k * dt, dt), dt));
    est[kd] = P;
    err[kd] = P.map((p, i) => { const q = truth[Math.min(truth.length - 1, Math.round((i * dt) / h))]; return 1000 * Math.hypot(p[0] - q[0], p[1] - q[1]); });
  }
  t2.res = { truth, h, dt, est, err, ts: Array.from({ length: n + 1 }, (_, i) => i * dt) };
}
const K2 = [{ k: "euler", name: "Euler", col: ORANGE }, { k: "midpoint", name: "midpoint", col: GREEN }, { k: "exact", name: "exact arc", col: BLUE }];
function refresh2() {
  const R = t2.res, cur = Math.min(t2.play, T8);
  panel.querySelector("#st2").innerHTML = statRows([["", "worst error", "now"], ...K2.map(({ k, name, col }) => {
    const i = Math.min(R.err[k].length - 1, Math.floor(cur / R.dt));
    return [`<span style="color:${col}">${name}</span>`, `${num(Math.max(...R.err[k]), 2)} mm`, `${num(R.err[k][i], 2)} mm`];
  })]);
  chart(panel.querySelector("#e2"), { xmin: 0, xmax: T8, series: K2.map(({ k, col }) => ({ xs: R.ts, ys: R.err[k], color: col })), title: "position error (mm)", sym: false, cursor: cur, xlabel: "time (s)" });
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Odometry: integrating the encoders</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot drives two loops (0.4 m/s, 16 s); its wheel encoders are read at the rate below and integrated three ways.</p>
    <div id="sl2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="e2" style="height:130px"></canvas>
    <p class="note">Euler moves along the old heading for the whole step and cuts every turn wide: its error halves when the rate doubles. Midpoint and exact-arc steps are second order: the error quarters. Notice how Euler's error shrinks as each loop closes — check integrators along the way, not only where a path returns.</p>`;
  slider(panel.querySelector("#sl2"), { label: "rate", min: 1, max: 50, step: 1, value: t2.rate, unit: " Hz", onInput: (v) => { t2.rate = v; build2(); refresh2(); } });
  stage.handles = [];
  caption.innerHTML = `<b>Integrate</b>: the <span style="color:${GREY}">true path</span> and odometry by <span style="color:${ORANGE}">Euler</span>, <span style="color:${GREEN}">midpoint</span> and <span style="color:${BLUE}">exact-arc</span> steps. Dots: the estimates at each encoder reading.`;
  hint.textContent = "Change the encoder rate";
  build2(); refresh2();
  let fr = 0;
  startLoop((dt) => { t2.play += dt * 2; if (t2.play > T8 + 1.5) t2.play = 0; if (fr++ % 3 === 0) refresh2(); stage.draw(); });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -0.3, 2.1, -1.2, 1.1); }
  s.grid({ minor: 0.1, major: 0.5 });
  const R = t2.res, cur = Math.min(t2.play, T8);
  s.poly(R.truth.map((p) => [p[0], p[1]]), { stroke: GREY, width: 5, closed: false, alpha: 0.4 });
  for (const { k, col } of K2) {
    const i = Math.min(R.est[k].length - 1, Math.floor(cur / R.dt));
    s.poly(R.est[k].slice(0, i + 1).map((p) => [p[0], p[1]]), { stroke: col, width: 1.6, closed: false });
    if (R.est[k].length < 120) R.est[k].slice(0, i + 1).forEach((p) => s.dot([p[0], p[1]], { r: 2.5, color: col }));
    drawRobot(s, R.est[k][i], { color: col, alpha: 0.7, scale: 0.6 });
  }
  drawRobot(s, R.truth[Math.min(R.truth.length - 1, Math.round(cur / R.h))], { color: GREY, scale: 0.6 });
}

// ==========================================================================
// Tab 3: sideways

const t3 = { mode: 0, d: 0.1, phi: 20, cycles: 3, fit: true, path: null, play: 0 };
function build3() {
  const cmds = [];
  if (t3.mode === 0) {
    const ph = (t3.phi * Math.PI) / 180;
    for (let c = 0; c < t3.cycles; c++) cmds.push([0.2, 0, t3.d / 0.2], [0, 1, ph], [-0.2, 0, t3.d / 0.2], [0, -1, ph]);
  } else {
    const Rp = 0.3, ph = Math.acos(1 - 0.2 / (2 * Rp));
    cmds.push([0, 0, 0.5], [-0.2, 0.2 / Rp, (Rp * ph) / 0.2], [-0.2, -0.2 / Rp, (Rp * ph) / 0.2]);
  }
  const P = [[0, 0, 0]], T = [0];
  for (const [v, om, D] of cmds) {
    const n = Math.max(1, Math.round(D / 0.01));
    for (let k = 0; k < n; k++) { P.push(step("exact", P[P.length - 1], v, om, D / n)); T.push(T[T.length - 1] + D / n); }
  }
  t3.path = { P, T };
}
function refresh3() {
  const { P } = t3.path, end = P[P.length - 1];
  const ph = (t3.phi * Math.PI) / 180, per = t3.d * Math.sin(ph);
  const rows = t3.mode === 0
    ? [["side shift per cycle", `${num(1000 * per, 1)} mm`, `d·sin φ ≈ d·φ`], ["forward creep per cycle", `${num(1000 * t3.d * (1 - Math.cos(ph)), 1)} mm`, ""],
      [`after ${t3.cycles} cycles`, `${num(1000 * Math.abs(end[1]), 0)} mm sideways`, `heading ${num((wrap(end[2]) * 180) / Math.PI, 1)}°`],
      ["cycles for 0.20 m", `${Math.ceil(0.2 / per)}`, `${num(2 * t3.d * Math.ceil(0.2 / per), 2)} m driven`]]
    : [["parallel parking", "two reverse arcs, radius 0.30 m", `${num((Math.acos(1 - 0.2 / 0.6) * 180) / Math.PI, 1)}° each`],
      ["side shift", `${num(1000 * Math.abs(end[1]), 0)} mm`, `heading ${num((wrap(end[2]) * 180) / Math.PI, 1)}°`],
      ["kerb length used", `${num(1000 * Math.abs(end[0]), 0)} mm`, ""]];
  panel.querySelector("#st3").innerHTML = statRows(rows);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Moving sideways</h2>
    <div class="btn-row" id="seg3"></div>
    <div id="sl3"></div>
    <div id="st3"></div>
    <p class="note" id="n3">The wheels can't slide sideways, but alternating two motions they can make (drive, turn) produces the third: a sideways shift. For small moves it is proportional to the <i>product</i> d·φ — halve both and the shift drops by four. That's the Lie bracket of driving and turning.</p>`;
  const upd = () => { build3(); refresh3(); t3.play = 0; };
  segmented(panel.querySelector("#seg3"), ["Wiggle", "Parallel park"], t3.mode, (i) => { t3.mode = i; buildTab3(); });
  if (t3.mode === 0) {
    const sl = panel.querySelector("#sl3");
    slider(sl, { label: "d", min: 0.02, max: 0.3, step: 0.01, value: t3.d, unit: " m", decimals: 2, onInput: (v) => { t3.d = v; upd(); } });
    slider(sl, { label: "φ", min: 2, max: 90, step: 1, value: t3.phi, unit: "°", onInput: (v) => { t3.phi = v; upd(); } });
    slider(sl, { label: "cycles", min: 1, max: 12, step: 1, value: t3.cycles, onInput: (v) => { t3.cycles = v; upd(); } });
  }
  stage.handles = [];
  caption.innerHTML = t3.mode === 0 ? "<b>Sideways</b>: forward d, turn φ, back d, turn back — repeated. Watch the robot creep to the side." : "<b>Sideways</b>: parallel parking into a space 0.20 m to the right, with two reverse arcs.";
  hint.textContent = t3.mode === 0 ? "Change d, φ and the cycles" : "Watch it park";
  upd();
  startLoop((dt) => { t3.play += dt; if (t3.play > t3.path.T[t3.path.T.length - 1] + 1) t3.play = 0; stage.draw(); });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -0.9, 0.6, -0.55, 0.4); }
  s.grid({ minor: 0.05, major: 0.25 });
  const { P, T } = t3.path;
  if (t3.mode === 1) {
    s.poly([[-0.9, -0.38], [0.6, -0.38]], { stroke: "#8a7a62", width: 3, closed: false });
    s.text([0.3, -0.45], "kerb", { color: "#8a7a62", font: "11px system-ui" });
    for (const cx of [-0.8, 0.45]) drawRobot(s, [cx, -0.2, 0], { color: GREY, alpha: 0.6 });
  }
  s.line([-0.9, 0], [0.6, 0], { color: GREY, width: 1, dash: [4, 4] });
  let k = 0;
  while (k < T.length - 1 && T[k + 1] <= t3.play) k++;
  s.poly(P.slice(0, k + 1).map((p) => [p[0], p[1]]), { stroke: PURPLE, width: 1.8, closed: false });
  drawRobot(s, [0, 0, 0], { color: GREY, alpha: 0.35 });
  drawRobot(s, P[k], { color: PURPLE });
  s.text([-0.88, 0.33], `sideways: ${num(1000 * -P[k][1], 0)} mm   heading: ${num((wrap(P[k][2]) * 180) / Math.PI, 1)}°`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Drive", "Integrate", "Sideways"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#integrate": 1, "#sideways": 2 }[location.hash] ?? 0);
reportHeight();
