// Contact Lab: Lesson 5.4
//   Tab 1  "Bounce"      a ball dropped on a soft floor: a spring–damper contact set like MuJoCo's solref
//                         (timeconst, dampratio), integrated with semi-implicit Euler at a chosen step
//   Tab 2  "Friction"    a box on a slope: Coulomb friction, the friction cone, sticking and sliding,
//                         and the creep that smoothed (regularised) friction allows
//   Tab 3  "Constraint"  a pendulum in maximal coordinates: the rod is a constraint force, the rod length
//                         drifts as the integrator errs, and Baumgarte stabilisation pulls it back

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 100, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2e9d4a", ORANGE = "#d9822b", PURPLE = "#8b3fd1";
const G = 9.81;
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const deg = (d) => (d * Math.PI) / 180;

// ------------------------------------------------------------------ animation loop
let loopId = null;
function startLoop(fn) {
  stopLoop();
  let last = performance.now();
  const tick = (now) => { const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now; fn(dt); loopId = requestAnimationFrame(tick); };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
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

/** A small line chart. */
function chart(cv, { xmin, xmax, ymin, ymax, series, marker = null, title = "", yticks = [], xticks = null, xlabel = "" }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 38, B = xlabel || xticks ? 16 : 8, T = 16;
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(y, ymin, ymax) - ymin) / (ymax - ymin)) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const [v, lab] of yticks) {
    const yy = Y(v);
    ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, yy); ctx.lineTo(w - 8, yy); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(lab, Lm - 3, yy + 3);
  }
  if (xticks) {
    ctx.textAlign = "center";
    for (const [v, lab] of xticks) { ctx.fillStyle = "#6e7781"; ctx.fillText(lab, X(v), h - B + 11); }
  }
  for (const { xs, ys, color, width = 1.6, dash = null, dots = false } of series) {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
    let pen = false;
    xs.forEach((x, i) => {
      if (!Number.isFinite(ys[i])) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
    if (dots) xs.forEach((x, i) => { if (Number.isFinite(ys[i])) { ctx.beginPath(); ctx.arc(X(x), Y(ys[i]), 2.3, 0, 2 * Math.PI); ctx.fill(); } });
  }
  ctx.setLineDash([]);
  if (marker !== null) {
    ctx.strokeStyle = INK2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(marker), T); ctx.lineTo(X(marker), h - B); ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel && !xticks) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

/** A "nice" round number at or above x: 1, 2 or 5 × 10ⁿ. */
function niceUp(x) {
  const e = Math.pow(10, Math.floor(Math.log10(x)));
  for (const f of [1, 2, 5, 10]) if (f * e >= x * 0.999) return f * e;
  return 10 * e;
}

function circlePts(c, r, n = 48) {
  return Array.from({ length: n }, (_, i) => [c[0] + r * Math.cos((2 * Math.PI * i) / n), c[1] + r * Math.sin((2 * Math.PI * i) / n)]);
}

// ==========================================================================
// Tab 1: a ball on a soft floor

const BALL = { m: 1, r: 0.05 };
const t1 = { tc: 0.02, dr: 1, hms: 2, h0: 0.5, t: 0, play: true, slow: false, sim: null, fit: true, T: 3 };

/** The contact as a spring and damper (exercise 5): ω = 1/(timeconst·dampratio), ζ = dampratio. */
function spring1() {
  const w = 1 / (t1.tc * t1.dr);
  return { k: BALL.m * w * w, c: (2 * BALL.m) / t1.tc, w, zeta: t1.dr };
}

function simulate1() {
  const { k, c } = spring1(), h = t1.hms / 1000, n = Math.round(t1.T / h);
  let y = t1.h0, v = 0;
  const ts = [0], ys = [y], fs = [0];
  let blew = null;
  for (let i = 1; i <= n; i++) {
    const d = -y, f = d > 0 ? Math.max(0, k * d - c * v) : 0; // exercise 1: f = max(0, k d + c ḋ), ḋ = −v
    v += h * (f / BALL.m - G); // semi-implicit Euler: velocity first,
    y += h * v; //                 then position with the new velocity
    if (!Number.isFinite(y) || Math.abs(y) > 50) { blew = (i - 1) * h; break; }
    ts.push(i * h); ys.push(y); fs.push(f);
  }
  // the first impact: entry and exit of contact
  let i0 = ys.findIndex((y) => y < 0), i1 = -1, deepest = 0, bounce = 0, vin = 0, vout = 0;
  if (i0 > 0) {
    vin = (ys[i0] - ys[i0 - 1]) / h;
    for (let i = i0; i < ys.length; i++) {
      deepest = Math.max(deepest, -ys[i]);
      if (ys[i] >= 0) { i1 = i; break; }
    }
    if (i1 > 0) {
      vout = (ys[i1] - ys[i1 - 1]) / h;
      for (let i = i1; i < ys.length && ys[i] >= 0; i++) bounce = Math.max(bounce, ys[i]);
    }
  }
  t1.sim = { ts, ys, fs, blew, h, i0, i1, deepest, bounce, vin, vout, rest: -ys[ys.length - 1] };
}

function refresh1() {
  const S = t1.sim, sp = spring1(), h = S.h;
  const k = Math.min(S.ys.length - 1, Math.round(t1.t / h));
  const eTheory = sp.zeta < 1 ? Math.exp((-sp.zeta * Math.PI) / Math.sqrt(1 - sp.zeta ** 2)) : 0;
  const tTheory = sp.zeta < 1 ? Math.PI / (sp.w * Math.sqrt(1 - sp.zeta ** 2)) : NaN;
  const eMeas = S.i1 > 0 ? -S.vout / S.vin : 0;
  const nContact = S.i1 > 0 ? S.i1 - S.i0 : NaN;
  const hw = h * sp.w;
  const blown = S.blew !== null || (S.bounce > 1.05 * t1.h0);
  const rows = [
    ["sinks on impact", `<span class="${S.deepest > 0.03 ? "bad" : ""}">${num(1000 * S.deepest, 1)} mm</span>`, ""],
    ["bounces to", `<span class="${blown ? "bad" : ""}">${S.blew !== null ? "blew up" : `${num(S.bounce, 3)} m`}</span>`, `from ${num(t1.h0, 2)} m`],
    ["restitution e", S.blew !== null ? "–" : num(eMeas, 3), `theory ${num(eTheory, 3)}`],
    ["contact time", S.i1 > 0 ? `${num(1000 * nContact * h, 1)} ms` : "stays", Number.isFinite(tTheory) ? `theory ${num(1000 * tTheory, 1)} ms` : "no rebound"],
    ["steps in contact", S.i1 > 0 ? `<span class="${nContact < 8 ? "bad" : nContact < 20 ? "" : "ok"}">${nContact}</span>` : "–", ""],
    ["sinks at rest", S.blew !== null || S.bounce > 0.002 ? "–" : `${num(1000 * Math.max(0, S.rest), 2)} mm`, `mg/k: ${num((1000 * BALL.m * G) / sp.k, 2)} mm`],
  ].map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("");
  panel.querySelector("#st1").innerHTML = `<div class="stats"><span class="hd">k, c</span><span>${num(sp.k, 0)} N/m</span><span>${num(sp.c, 1)} N·s/m</span>${rows}</div>`;
  // the height over time
  const ymax = Math.max(t1.h0, Math.min(S.bounce, 2 * t1.h0)) * 1.1;
  chart(panel.querySelector("#ch1"), {
    xmin: 0, xmax: t1.T, ymin: -0.05 * ymax, ymax, marker: S.ts[k],
    series: [{ xs: [0, t1.T], ys: [0, 0], color: "#c4c9d0", width: 1 }, { xs: S.ts, ys: S.ys, color: BLUE, width: 1.4 }],
    yticks: [[0, "0"], [niceUp(ymax / 2.2), num(niceUp(ymax / 2.2), 2)]], title: "height of the ball's bottom (m)", xlabel: "time (s)",
  });
  // the force during the first impact, one dot per step
  const cv2 = panel.querySelector("#ch1b");
  if (S.i0 > 0) {
    const a = Math.max(0, S.i0 - 3), b = Math.min(S.ys.length - 1, (S.i1 > 0 ? S.i1 : S.i0 + Math.round(0.08 / h)) + 3);
    const xs = S.ts.slice(a, b + 1).map((t) => 1000 * (t - S.ts[S.i0])), ys = S.fs.slice(a, b + 1);
    const fmax = niceUp(Math.max(1, ...ys.filter(Number.isFinite)) * 1.05);
    chart(cv2, {
      xmin: xs[0], xmax: xs[xs.length - 1], ymin: 0, ymax: fmax,
      series: [{ xs, ys, color: ORANGE, width: 1.4, dots: true }],
      yticks: [[0, "0"], [fmax / 2, num(fmax / 2, 0)], [fmax, num(fmax, 0)]],
      title: "contact force in the first impact (N), one dot per step", xlabel: "ms after touching",
    });
  } else sizeCanvas(cv2);
  const n = panel.querySelector("#n1");
  n.className = blown ? "note warn" : sp.zeta >= 1 ? "note" : "note good";
  n.innerHTML = `Δt ω = ${num(hw, 2)}. ` + (blown
    ? "<b>Unstable.</b> The step is too large for this stiffness: each step in contact adds energy and the ball is thrown higher than it fell. Semi-implicit Euler needs Δt ω below 2 (less with damping). Make the step smaller or the contact softer."
    : sp.zeta >= 1
      ? "dampratio ≥ 1: critically damped or overdamped, so the ball sinks in and stays, like MuJoCo's default contact. Lower ζ to make it bounce. (MuJoCo's own floor sinks only 0.4 mm at rest: its impedance, <code>solimp</code>, blends this spring with a hard constraint.)"
      : `The ball bounces back with e ≈ ${num(eMeas, 2)}. A smaller t<sub>c</sub> makes the floor stiffer: shallower, shorter contacts, which need a smaller step.`);
}

function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Drop a ball</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">solref = (t<sub>c</sub>, ζ) = (timeconst, dampratio) · Δt: time step · z<sub>0</sub>: drop height</p>
    <div id="sl1"></div>
    <div class="btn-row" id="pr1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1" style="height:92px"></canvas>
    <canvas class="chart" id="ch1b" style="height:92px"></canvas>
    <p class="note" id="n1"></p>`;
  const sl = panel.querySelector("#sl1");
  const restart = () => { simulate1(); t1.t = 0; refresh1(); stage.draw(); };
  slider(sl, { label: "t<sub>c</sub>", min: 0.002, max: 0.05, step: 0.001, value: t1.tc, unit: " s", decimals: 3, onInput: (v) => { t1.tc = v; restart(); } });
  slider(sl, { label: "ζ", min: 0.05, max: 1.5, step: 0.05, value: t1.dr, decimals: 2, onInput: (v) => { t1.dr = v; restart(); } });
  slider(sl, { label: "Δt", min: 0.25, max: 10, step: 0.25, value: t1.hms, unit: " ms", decimals: 2, onInput: (v) => { t1.hms = v; restart(); } });
  slider(sl, { label: "z<sub>0</sub>", min: 0.1, max: 1, step: 0.05, value: t1.h0, unit: " m", decimals: 2, onInput: (v) => { t1.h0 = v; restart(); } });
  const pr = panel.querySelector("#pr1");
  const preset = (tc, dr, hms) => () => { t1.tc = tc; t1.dr = dr; t1.hms = hms; buildTab1(); };
  button(pr, "MuJoCo default", preset(0.02, 1, 2));
  button(pr, "bouncy", preset(0.03, 0.1, 1));
  button(pr, "step too big", preset(0.03, 0.1, 7));
  const b1 = panel.querySelector("#b1");
  const pb = button(b1, t1.play ? "Pause" : "Play", () => { t1.play = !t1.play; pb.textContent = t1.play ? "Pause" : "Play"; }, { primary: true });
  button(b1, "Drop again", () => { t1.t = 0; refresh1(); });
  toggle(b1, "slow motion", t1.slow, (v) => { t1.slow = v; });
  stage.handles = [];
  caption.innerHTML = "<b>Bounce</b>: a 1 kg ball on a floor that pushes back like a spring and damper, f = max(0, k d + c ḋ), with k and c set from MuJoCo's <code>solref</code>. Inset: the contact, magnified.";
  hint.textContent = "Tune the contact · change the step";
  simulate1();
  refresh1();
  let f = 0;
  startLoop((dt) => {
    if (t1.play && t1.t < t1.T) t1.t = Math.min(t1.T, t1.t + dt * (t1.slow ? 0.1 : 1));
    if (f++ % 6 === 0) refresh1();
    stage.draw();
  });
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.75, 0.75, -0.12, 1.12);
  }
  const S = t1.sim, ctx = s.ctx;
  const k = Math.min(S.ys.length - 1, Math.round(t1.t / S.h));
  const y = clamp(S.ys[k], -1, 5), f = S.fs[k];
  // the floor
  s.poly([[-3, 0], [3, 0], [3, -2], [-3, -2]], { stroke: "#b9a88f", fill: "#efe7da", width: 1.5 });
  s.grid({ minor: 0.1, major: 0.5 });
  s.line([-3, 0], [3, 0], { color: "#8a7a62", width: 2 });
  // drop height and bounce height
  s.line([-0.45, t1.h0], [0.45, t1.h0], { color: GREY, width: 1, dash: [5, 4] });
  s.text([0.47, t1.h0], `dropped from ${num(t1.h0, 2)} m`, { color: GREY, font: "11px system-ui" });
  if (S.bounce > 0.005 && S.blew === null && S.bounce < 1.2) {
    s.line([-0.45, S.bounce], [0.45, S.bounce], { color: BLUE, width: 1, dash: [2, 3] });
    s.text([0.47, S.bounce], `bounces to ${num(S.bounce, 3)} m`, { color: BLUE, font: "11px system-ui" });
  }
  // the ball
  const c = [0, y + BALL.r];
  s.poly(circlePts(c, BALL.r), { stroke: "#1b4fb8", fill: "#a9c1ef", width: 1.5 });
  if (f > 0) s.arrow([0.09, 0], [0.09, Math.min(0.6, (0.1 * f) / (BALL.m * G))], { color: ORANGE, width: 2.5 });
  if (f > 0) s.text([0.11, Math.min(0.6, (0.1 * f) / (BALL.m * G)) / 2], `${num(f, 0)} N`, { color: ORANGE, font: "600 11px system-ui" });
  // inset: the contact magnified
  const W = 170, H = 120, X0 = s.w - W - 10, Y0 = 10, depthWin = 0.06;
  const Sc = H / depthWin, cx = X0 + W / 2, cy = Y0 + H * 0.5;
  const P = (p) => [cx + p[0] * Sc, cy - p[1] * Sc];
  ctx.save();
  ctx.fillStyle = "#fff"; ctx.strokeStyle = "#c4c9d0"; ctx.lineWidth = 1;
  ctx.fillRect(X0, Y0, W, H); ctx.strokeRect(X0, Y0, W, H);
  ctx.beginPath(); ctx.rect(X0, Y0, W, H); ctx.clip();
  ctx.fillStyle = "#efe7da"; ctx.fillRect(X0, cy, W, H);
  ctx.strokeStyle = "#8a7a62"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X0, cy); ctx.lineTo(X0 + W, cy); ctx.stroke();
  // deepest point of the first impact
  if (S.deepest > 0) {
    const yd = P([0, -S.deepest])[1];
    ctx.strokeStyle = RED; ctx.lineWidth = 1; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X0, yd); ctx.lineTo(X0 + W, yd); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = RED; ctx.font = "10px system-ui"; ctx.textAlign = "left"; ctx.fillText(`deepest ${num(1000 * S.deepest, 1)} mm`, X0 + 4, yd + 11);
  }
  ctx.beginPath();
  const [bx, by] = P(c);
  ctx.arc(bx, by, BALL.r * Sc, 0, 2 * Math.PI);
  ctx.fillStyle = "rgba(169,193,239,0.75)"; ctx.fill(); ctx.strokeStyle = "#1b4fb8"; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.fillStyle = INK2; ctx.font = "600 10px system-ui"; ctx.textAlign = "left";
  ctx.fillText(`contact, magnified · depth ${y < 0 ? num(-1000 * y, 1) : "0"} mm`, X0 + 4, Y0 + 12);
  ctx.restore();
  if (S.blew !== null && t1.t >= S.blew) s.text([0, 0.6], "the simulation blew up", { color: RED, font: "600 15px system-ui", align: "center" });
}

// ==========================================================================
// Tab 2: a box on a slope

const SLOPE_LEN = 1.2, BOX = 0.06;
const t2 = { ang: 20, mu: 0.5, reg: false, eps: 0.01, s: 0, v: 0, play: true, fit: true, wait: 0 };

/** The acceleration down the slope for sliding speed v (≥ 0): exact Coulomb or regularised (exercise 2). */
function accel2(v) {
  const th = deg(t2.ang), gs = G * Math.sin(th), fmax = t2.mu * G * Math.cos(th);
  if (t2.reg) return gs - fmax * (v / Math.sqrt(v * v + t2.eps * t2.eps));
  if (v <= 1e-9) return gs > fmax ? gs - fmax : 0; // sticking: friction supplies whatever holds it, up to μ f_n
  return gs - fmax;
}

function step2(dt) {
  if (t2.wait > 0) { t2.wait -= dt; if (t2.wait <= 0) { t2.s = 0; t2.v = 0; } return; }
  const h = 0.001;
  for (let k = 0; k < Math.round(dt / h); k++) {
    t2.v = Math.max(0, t2.v + h * accel2(t2.v));
    t2.s += h * t2.v;
  }
  if (t2.s > SLOPE_LEN - 2 * BOX - 0.12) t2.wait = 0.6;
}

function refresh2() {
  const th = deg(t2.ang), fa = Math.atan(t2.mu), need = Math.tan(th);
  const slides = need > t2.mu;
  const aExact = slides ? G * (Math.sin(th) - t2.mu * Math.cos(th)) : 0;
  const creep = !slides && t2.reg ? (t2.eps * need) / Math.sqrt(t2.mu * t2.mu - need * need) : 0;
  const rows = [
    ["friction angle", `atan μ = ${num((fa * 180) / Math.PI, 1)}°`, ""],
    ["needs f_t ÷ f_n", num(need, 3), `μ = ${num(t2.mu, 2)}`],
    ["state", `<span class="${slides ? "bad" : "ok"}">${slides ? "slides" : t2.reg ? "creeps" : "sticks"}</span>`, slides ? "outside cone" : "inside cone"],
    ["acceleration", `${num(aExact, 3)} m/s²`, ""],
    ["speed now", `${num(1000 * t2.v, 1)} mm/s`, t2.reg && !slides ? `creep ≈ ${num(1000 * creep, 1)} mm/s` : ""],
  ].map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("");
  panel.querySelector("#st2").innerHTML = `<div class="stats">${rows}</div>`;
  const angs = Array.from({ length: 61 }, (_, i) => i);
  const needF = angs.map((a) => G * Math.sin(deg(a))), maxF = angs.map((a) => t2.mu * G * Math.cos(deg(a)));
  chart(panel.querySelector("#ch2"), {
    xmin: 0, xmax: 60, ymin: 0, ymax: 10, marker: t2.ang,
    series: [
      { xs: angs, ys: needF, color: GREY, width: 1.2, dash: [4, 3] },
      { xs: angs, ys: maxF, color: RED, width: 1.2, dash: [4, 3] },
      { xs: angs, ys: angs.map((a, i) => Math.min(needF[i], maxF[i])), color: GREEN, width: 2 },
    ],
    yticks: [[0, "0"], [5, "5"], [10, "10"]], xticks: [[0, "0°"], [15, "15°"], [30, "30°"], [45, "45°"], [60, "60°"]],
    title: "friction (N): needed (grey), limit (red), actual",
  });
  const n = panel.querySelector("#n2");
  n.className = slides ? "note warn" : t2.reg ? "note" : "note good";
  n.innerHTML = slides
    ? `The force that would hold the box (dashed, straight up) lies outside the friction cone, so the contact can't supply it. The contact force sits on the edge of the cone, |f<sub>t</sub>| = μ f<sub>n</sub>, and the box slides at ${num(aExact, 2)} m/s². (A solver finds that edge by projecting onto the cone: exercise 9.)`
    : t2.reg
      ? `Regularised friction has no true sticking: to make any friction force it needs a sliding speed, so the box creeps at about ${num(1000 * creep, 1)} mm/s. A smaller ε creeps slower but makes the force steeper, which needs smaller steps.`
      : "The force that holds the box, straight up and equal to its weight, lies inside the friction cone: the contact can supply it, so the box sticks. Tilt past the friction angle and it can't.";
}

function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Box on a slope</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">θ: slope · μ: friction coefficient · ε: smoothing speed of regularised friction (m/s)</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="ch2" style="height:120px"></canvas>
    <p class="note" id="n2"></p>`;
  const sl = panel.querySelector("#sl2");
  const reset = () => { t2.s = 0; t2.v = 0; t2.wait = 0; };
  slider(sl, { label: "θ", min: 0, max: 60, step: 0.5, value: t2.ang, unit: "°", decimals: 1, onInput: (v) => { t2.ang = v; t2.fit = true; refresh2(); stage.draw(); } });
  slider(sl, { label: "μ", min: 0.05, max: 1.2, step: 0.05, value: t2.mu, decimals: 2, onInput: (v) => { t2.mu = v; refresh2(); stage.draw(); } });
  slider(sl, { label: "ε", min: 0.001, max: 0.05, step: 0.001, value: t2.eps, decimals: 3, onInput: (v) => { t2.eps = v; refresh2(); } });
  const b2 = panel.querySelector("#b2");
  segmented(b2, ["Coulomb", "regularised"], t2.reg ? 1 : 0, (i) => { t2.reg = i === 1; reset(); refresh2(); stage.draw(); });
  button(b2, "Restart", () => { reset(); refresh2(); });
  stage.handles = [];
  caption.innerHTML = "<b>Friction</b>: a 1 kg box on a slope. The shaded wedge is the friction cone at the contact: the contact can push with any force inside it, |f<sub>t</sub>| ≤ μ f<sub>n</sub>.";
  hint.textContent = "Tilt the slope · change μ";
  refresh2();
  let f = 0;
  startLoop((dt) => {
    if (t2.play) step2(dt);
    if (f++ % 6 === 0) refresh2();
    stage.draw();
  });
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.85, 0.85, -0.6, 0.75);
  }
  s.grid({ minor: 0.1, major: 0.5 });
  const th = deg(t2.ang), d = [Math.cos(th), -Math.sin(th)], nrm = [Math.sin(th), Math.cos(th)];
  const B = [0.62, -0.5], T = [B[0] - SLOPE_LEN * d[0], B[1] - SLOPE_LEN * d[1]];
  s.poly([T, B, [T[0], B[1]]], { stroke: "#8a7a62", fill: "#efe7da", width: 2 });
  if (t2.ang > 2) s.text([T[0] + 0.35 * Math.cos(th / 2) + 0.04, B[1] + 0.05], `θ = ${num(t2.ang, 1)}°`, { color: INK2, font: "11px system-ui" });
  const along = 0.12 + BOX + t2.s;
  const cp = [T[0] + along * d[0], T[1] + along * d[1]]; // contact point, under the box's centre
  const cen = [cp[0] + BOX * nrm[0], cp[1] + BOX * nrm[1]];
  const corner = (a, b) => [cen[0] + a * BOX * d[0] + b * BOX * nrm[0], cen[1] + a * BOX * d[1] + b * BOX * nrm[1]];
  s.poly([corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)], { stroke: "#1b4fb8", fill: "#a9c1ef", width: 1.5 });
  // the friction cone at the contact
  const fa = Math.atan(t2.mu), Lc = 0.36;
  const rot = (v, a) => [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];
  const e1 = rot(nrm, fa), e2 = rot(nrm, -fa);
  s.poly([cp, [cp[0] + Lc * e1[0], cp[1] + Lc * e1[1]], [cp[0] + Lc * e2[0], cp[1] + Lc * e2[1]]], { stroke: GREEN, fill: GREEN, width: 1, alpha: 0.18 });
  s.line(cp, [cp[0] + Lc * e1[0], cp[1] + Lc * e1[1]], { color: GREEN, width: 1.2 });
  s.line(cp, [cp[0] + Lc * e2[0], cp[1] + Lc * e2[1]], { color: GREEN, width: 1.2 });
  // forces, 0.025 m per newton
  const K = 0.025, fn = G * Math.cos(th), slides = Math.tan(th) > t2.mu;
  const ft = t2.reg ? t2.mu * fn * (t2.v / Math.sqrt(t2.v * t2.v + t2.eps * t2.eps)) : slides ? t2.mu * fn : G * Math.sin(th);
  const hold = [cp[0], cp[1] + K * G]; // the force that would hold the box: straight up, m g
  s.arrow(cp, hold, { color: INK2, width: 1.5, dash: [5, 4] });
  const fc = [fn * nrm[0] - ft * d[0], fn * nrm[1] - ft * d[1]];
  s.arrow(cp, [cp[0] + K * fc[0], cp[1] + K * fc[1]], { color: slides ? RED : GREEN, width: 2.5 });
  s.arrow(cen, [cen[0], cen[1] - K * G], { color: PURPLE, width: 2 });
  s.text([cen[0] + 0.02, cen[1] - K * G], "m g", { color: PURPLE, font: "600 11px system-ui" });
  s.text([cp[0] + K * fc[0], cp[1] + K * fc[1]], !slides && !t2.reg ? "contact force = needed to hold" : "contact force", { color: slides ? RED : GREEN, font: "600 11px system-ui", offset: [8, -6] });
  if (slides || t2.reg) s.text(hold, "needed to hold", { color: INK2, font: "11px system-ui", offset: [-8, -8], align: "right" });
}

// ==========================================================================
// Tab 3: a pendulum in maximal coordinates

const t3 = { a0: 90, hms: 5, beta: 0, T: 20, t: 0, play: true, sim: null, ref: null, fit: true };

/** Semi-implicit Euler on the free particle with the rod force of exercises 7 and 8; L = 1 m, m = 1 kg. */
function simulate3(beta) {
  const h = t3.hms / 1000, n = Math.round(t3.T / h);
  let px = Math.sin(deg(t3.a0)), py = -Math.cos(deg(t3.a0)), vx = 0, vy = 0;
  const E = (px, py, vx, vy) => 0.5 * (vx * vx + vy * vy) + G * (py + 1);
  const E0 = E(px, py, vx, vy);
  const ts = [0], ps = [[px, py]], errs = [0], es = [1];
  let blew = null;
  for (let i = 1; i <= n; i++) {
    const pp = px * px + py * py, C = 0.5 * (pp - 1), pv = px * vx + py * vy;
    const mu = -(vx * vx + vy * vy - G * py + 2 * beta * pv + beta * beta * C) / pp;
    vx += h * mu * px; vy += h * (-G + mu * py);
    px += h * vx; py += h * vy;
    const L = Math.hypot(px, py);
    if (!Number.isFinite(L) || L > 5) { blew = i * h; break; }
    ts.push(i * h); ps.push([px, py]); errs.push(L - 1); es.push(E(px, py, vx, vy) / E0);
  }
  return { ts, ps, errs, es, blew, h };
}

function refresh3() {
  const S = t3.sim, k = Math.min(S.ps.length - 1, Math.round(t3.t / S.h));
  const emax = Math.max(...S.errs.slice(0, k + 1).map(Math.abs));
  const bh = t3.beta * S.h;
  const rows = [
    ["rod length now", `<span class="${Math.abs(S.errs[k]) > 0.01 ? "bad" : "ok"}">${num(1 + S.errs[k], 4)} m</span>`, "should be 1"],
    ["largest error", `${num(1000 * emax, 1)} mm`, `t ≤ ${num(S.ts[k], 1)} s`],
    ["energy change", S.blew !== null ? "<span class=\"bad\">blew up</span>" : `${S.es[k] >= 1 ? "+" : "−"}${num(Math.abs(100 * (S.es[k] - 1)), 1)}%`, ""],
    ["β h", `<span class="${bh > 0.5 ? "bad" : ""}">${num(bh, 3)}</span>`, "keep ≪ 1"],
  ].map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("");
  panel.querySelector("#st3").innerHTML = `<div class="stats">${rows}</div>`;
  const all = [...S.errs, ...(t3.ref ? t3.ref.errs : [])].map((e) => Math.abs(1000 * e)).filter(Number.isFinite);
  const top = niceUp(Math.max(1, Math.min(1000, ...[Math.max(...all)])));
  const series = [{ xs: [0, t3.T], ys: [0, 0], color: "#c4c9d0", width: 1 }];
  if (t3.ref) series.push({ xs: t3.ref.ts, ys: t3.ref.errs.map((e) => 1000 * e), color: GREY, width: 1.2, dash: [4, 3] });
  series.push({ xs: S.ts, ys: S.errs.map((e) => 1000 * e), color: RED, width: 1.5 });
  chart(panel.querySelector("#ch3"), {
    xmin: 0, xmax: t3.T, ymin: -top, ymax: top, marker: S.ts[k], series,
    yticks: [[-top, `−${num(top, 0)}`], [0, "0"], [top, num(top, 0)]],
    title: t3.ref ? "rod length − 1 m (mm); dashed: without Baumgarte" : "rod length − 1 m (mm)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n3");
  n.className = S.blew !== null ? "note warn" : t3.beta === 0 ? "note warn" : emax < 0.01 ? "note good" : "note";
  n.innerHTML = S.blew !== null
    ? `<b>Unstable.</b> β h = ${num(bh, 2)} is too large: the correction overshoots by more each step. Pull β down or shrink the step.`
    : t3.beta === 0
      ? "The rod force keeps the constraint's <i>acceleration</i> at zero (exercise 7), but every step's small error in position and velocity stays, and they add up: the rod stretches. Raise β."
      : "Baumgarte (exercise 8) adds a spring and damper on the constraint error, C̈ + 2β Ċ + β² C = 0, which pulls the length back to 1 m. It fixes the length, not the energy: semi-implicit Euler still errs in that.";
}

function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>A rod as a constraint</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">θ<sub>0</sub>: release angle · Δt: time step · β: Baumgarte rate</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3" style="height:130px"></canvas>
    <p class="note" id="n3"></p>`;
  const sl = panel.querySelector("#sl3");
  const restart = () => { recompute3(); t3.t = 0; refresh3(); stage.draw(); };
  slider(sl, { label: "θ<sub>0</sub>", min: 10, max: 170, step: 5, value: t3.a0, unit: "°", decimals: 0, onInput: (v) => { t3.a0 = v; restart(); } });
  slider(sl, { label: "Δt", min: 1, max: 40, step: 1, value: t3.hms, unit: " ms", decimals: 0, onInput: (v) => { t3.hms = v; restart(); } });
  slider(sl, { label: "β", min: 0, max: 60, step: 1, value: t3.beta, unit: " /s", decimals: 0, onInput: (v) => { t3.beta = v; restart(); } });
  const b3 = panel.querySelector("#b3");
  const pb = button(b3, t3.play ? "Pause" : "Play", () => { t3.play = !t3.play; pb.textContent = t3.play ? "Pause" : "Play"; }, { primary: true });
  button(b3, "Restart", () => { t3.t = 0; refresh3(); });
  button(b3, "Jump to end", () => { t3.t = t3.T; refresh3(); stage.draw(); });
  stage.handles = [];
  caption.innerHTML = "<b>Constraint</b>: the bob is a free particle and the rod is a force along it, chosen to keep the length at 1 m. The grey circle is where the bob should stay.";
  hint.textContent = "Change the step · raise β";
  recompute3();
  refresh3();
  let f = 0;
  startLoop((dt) => {
    if (t3.play && t3.t < t3.T) t3.t = Math.min(t3.T, t3.t + dt);
    if (f++ % 6 === 0) refresh3();
    stage.draw();
  });
}

function recompute3() {
  t3.sim = simulate3(t3.beta);
  t3.ref = t3.beta > 0 ? simulate3(0) : null;
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -1.5, 1.5, -1.45, 1.45);
  }
  s.grid({ minor: 0.1, major: 0.5 });
  const S = t3.sim, k = Math.min(S.ps.length - 1, Math.round(t3.t / S.h));
  s.poly(circlePts([0, 0], 1, 120), { stroke: "#c4c9d0", width: 4 });
  // the last 1.5 s of the trail
  const k0 = Math.max(0, k - Math.round(1.5 / S.h));
  const trail = S.ps.slice(k0, k + 1).map((p) => [clamp(p[0], -3, 3), clamp(p[1], -3, 3)]);
  if (trail.length > 1) s.poly(trail, { stroke: RED, width: 1.4, closed: false, alpha: 0.6 });
  const p = S.ps[k].map((v) => clamp(v, -3, 3));
  s.line([0, 0], p, { color: INK2, width: 3 });
  s.dot([0, 0], { r: 4, color: INK2 });
  s.dot(p, { r: 9, color: "#a9c1ef", stroke: "#1b4fb8" });
  const L = 1 + S.errs[k];
  s.text([p[0] / 2, p[1] / 2], `${num(L, 3)} m`, { color: Math.abs(L - 1) > 0.01 ? RED : INK2, font: "600 12px system-ui", offset: [10, 0] });
  if (S.blew !== null && t3.t >= S.blew) s.text([0, 0.9], "the simulation blew up", { color: RED, font: "600 15px system-ui", align: "center" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Bounce", "Friction", "Constraint"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#friction": 1, "#constraint": 2 }[location.hash] ?? 0);
reportHeight();
