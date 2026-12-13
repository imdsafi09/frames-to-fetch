// PID Tuner: Lesson 6.1
//   Tab 1  "Step response"  a robot joint lifted against gravity by P, PD or PID: gains, a torque limit,
//                            anti-windup and gravity feed-forward, with the angle and torque over time
//   Tab 2  "Poles"           drag the PD design pole in the s-plane; the gains, the closed-loop poles (with
//                            the integral's third pole), Routh–Hurwitz and the step response follow
//   Tab 3  "Practical"       encoder resolution, a derivative filter and the sample rate: chatter, delay, instability

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 100, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2e9d4a", ORANGE = "#d9822b", PURPLE = "#8b3fd1";
const G = 9.81;
const J = 0.05, B = 0.1, MGL = 1.0 * G * 0.2; // the joint of the lesson
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const deg = (d) => (d * Math.PI) / 180;
const todeg = (r) => (r * 180) / Math.PI;

// shared gains
const gains = { kp: 5, ki: 10, kd: 0.6 };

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
function chart(cv, { xmin, xmax, ymin, ymax, series, marker = null, title = "", yticks = [], xlabel = "" }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 38, Bm = xlabel ? 16 : 8, T = 16;
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(y, ymin, ymax) - ymin) / (ymax - ymin)) * (h - Bm - T);
  ctx.font = "10px system-ui";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const [v, lab] of yticks) {
    const yy = Y(v);
    ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, yy); ctx.lineTo(w - 8, yy); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(lab, Lm - 3, yy + 3);
  }
  for (const { xs, ys, color, width = 1.6, dash = null } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
    let pen = false;
    xs.forEach((x, i) => {
      if (!Number.isFinite(ys[i])) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);
  if (marker !== null) {
    ctx.strokeStyle = INK2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(marker), T); ctx.lineTo(X(marker), h - Bm); ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

function circlePts(c, r, a0 = 0, a1 = 2 * Math.PI, n = 48) {
  return Array.from({ length: n + 1 }, (_, i) => { const a = a0 + ((a1 - a0) * i) / n; return [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]; });
}

// ------------------------------------------------------------------ the joint and its controller
/** A discrete PID: derivative on the measurement (filtered with tau_f), output limit, conditional-integration anti-windup. */
function makePID({ kp, ki, kd, umax = Infinity, tauf = 0, aw = true, ff = 0 }) {
  let I = 0, yPrev = null, d = 0;
  return (r, y, dt) => {
    const e = r - y;
    if (yPrev !== null) d = (tauf * d + (y - yPrev)) / (tauf + dt);
    yPrev = y;
    const trial = I + e * dt;
    let u = kp * e + ki * trial - kd * d + ff;
    if (aw && Math.abs(u) > umax && Math.sign(u) === Math.sign(e)) u = kp * e + ki * I - kd * d + ff;
    else I = trial;
    return clamp(u, -umax, umax);
  };
}

/** The joint under control: plant at h (semi-implicit Euler), controller every Ts with its torque held.
 *  Returns arrays sampled every `keep` plant steps. */
function simulateJoint({ kp, ki, kd, umax = Infinity, aw = true, grav = true, ff = false, r0, r1, T, h = 0.001, Ts = 0.001, quant = 0, tauf = 0, keep = 1 }) {
  const ctrl = makePID({ kp, ki, kd, umax, tauf, aw, ff: ff && grav ? MGL * Math.cos(r1) : 0 });
  const n = Math.round(T / h), every = Math.max(1, Math.round(Ts / h));
  let th = r0, om = 0, u = 0, blew = null;
  const ts = [], ys = [], us = [];
  for (let k = 0; k <= n; k++) {
    if (k % every === 0) {
      const y = quant ? quant * Math.round(th / quant) : th;
      u = ctrl(r1, y, every * h);
    }
    if (k % keep === 0) { ts.push(k * h); ys.push(th); us.push(u); }
    const load = grav ? -MGL * Math.cos(th) : 0;
    om += (h * (u + load - B * om)) / J;
    th += h * om;
    if (!Number.isFinite(th) || Math.abs(th) > 60) { blew = k * h; break; }
  }
  return { ts, ys, us, blew };
}

function metrics(ts, ys, target, y0) {
  const step = target - y0;
  const frac = ys.map((y) => (y - y0) / step);
  const fmax = Math.max(...frac);
  const over = Math.max(0, fmax - 1);
  const i10 = frac.findIndex((f) => f >= 0.1), i90 = frac.findIndex((f) => f >= 0.9);
  const rise = i90 >= 0 && i10 >= 0 ? ts[i90] - ts[i10] : Infinity;
  let last = -1;
  for (let i = 0; i < ys.length; i++) if (Math.abs(ys[i] - target) > 0.02 * Math.abs(step)) last = i;
  const settle = last === ys.length - 1 ? Infinity : last < 0 ? 0 : ts[last + 1];
  return { over, rise, settle, ss: target - ys[ys.length - 1] };
}

const fmtT = (x) => (Number.isFinite(x) ? `${num(x, 2)} s` : "never");

/** The roots of J s³ + (b+Kd) s² + Kp s + Ki (or the quadratic if Ki = 0), as [re, im] pairs. */
function poles(kp, ki, kd) {
  const a = J, b = B + kd, c = kp;
  if (ki === 0) {
    const disc = b * b - 4 * a * c;
    if (disc >= 0) return [[(-b + Math.sqrt(disc)) / (2 * a), 0], [(-b - Math.sqrt(disc)) / (2 * a), 0]];
    return [[-b / (2 * a), Math.sqrt(-disc) / (2 * a)], [-b / (2 * a), -Math.sqrt(-disc) / (2 * a)]];
  }
  // cubic: Durand–Kerner on the monic polynomial
  const p = [b / a, c / a, ki / a];
  const f = (z) => { // z³ + p0 z² + p1 z + p2, complex
    const z2 = cm(z, z), z3 = cm(z2, z);
    return [z3[0] + p[0] * z2[0] + p[1] * z[0] + p[2], z3[1] + p[0] * z2[1] + p[1] * z[1]];
  };
  let r = [[0.4, 0.9], [-0.65, 0.72], [-0.3, -1.1]].map((z) => [z[0] * 10, z[1] * 10]);
  for (let it = 0; it < 500; it++) {
    let move = 0;
    r = r.map((z, i) => {
      let den = [1, 0];
      r.forEach((w, j) => { if (j !== i) den = cm(den, [z[0] - w[0], z[1] - w[1]]); });
      const q = cdiv(f(z), den);
      move += Math.hypot(q[0], q[1]);
      return [z[0] - q[0], z[1] - q[1]];
    });
    if (move < 1e-12) break;
  }
  return r.map((z) => (Math.abs(z[1]) < 1e-7 ? [z[0], 0] : z));
}
const cm = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
const cdiv = (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; };

const routhOK = (kp, ki, kd) => (ki === 0 ? B + kd > 0 && kp > 0 : B + kd > 0 && kp > 0 && ki > 0 && (B + kd) * kp > J * ki);
const kiLimit = (kp, kd) => ((B + kd) * kp) / J;

/** Draw the link at angle th (from the horizontal) with the torque as an arc around the joint. */
function drawLink(s, th, { target = null, u = 0, umax = 5, color = "#1b4fb8", ghost = [] } = {}) {
  const L = 1;
  s.poly([[-0.35, -0.12], [0.05, -0.12], [0.05, 0.12], [-0.35, 0.12]], { stroke: "#8a7a62", fill: "#efe7da", width: 1.5 });
  if (target !== null) {
    s.line([0, 0], [1.25 * Math.cos(target), 1.25 * Math.sin(target)], { color: GREY, width: 1.2, dash: [6, 5] });
    s.text([1.3 * Math.cos(target), 1.3 * Math.sin(target)], `target ${num(todeg(target), 0)}°`, { color: GREY, font: "11px system-ui", align: Math.cos(target) < 0 ? "right" : "left" });
  }
  for (const [g, a] of ghost) s.line([0, 0], [L * Math.cos(g), L * Math.sin(g)], { color, width: 6, alpha: a });
  const tip = [L * Math.cos(th), L * Math.sin(th)];
  s.line([0, 0], tip, { color, width: 10 });
  s.dot(tip, { r: 7, color, stroke: "#fff" });
  s.dot([0, 0], { r: 9, color: "#fff", stroke: INK2 });
  // gravity at the centre of mass
  const com = [0.5 * Math.cos(th), 0.5 * Math.sin(th)];
  s.arrow(com, [com[0], com[1] - 0.25], { color: PURPLE, width: 2, head: 8 });
  // the motor torque as an arc
  const frac = clamp(u / umax, -1, 1);
  if (Math.abs(frac) > 0.02) {
    const r = 0.22, a0 = th, a1 = th + frac * 1.6 * Math.PI / 2;
    const pts = circlePts([0, 0], r, a0, a1, 24);
    s.poly(pts, { stroke: Math.abs(frac) > 0.999 ? RED : ORANGE, width: 3, closed: false });
    const end = pts[pts.length - 1], prev = pts[pts.length - 3];
    s.arrow(prev, end, { color: Math.abs(frac) > 0.999 ? RED : ORANGE, width: 3, head: 9 });
  }
}

// ==========================================================================
// Tab 1: step response

const t1 = { move: 0, umax: 5, aw: true, grav: true, ff: false, t: 0, play: true, sim: null, fit: true, T: 4 };
const MOVES = [[-30, 30], [-90, 60]];

function simulate1() {
  const [a, b] = MOVES[t1.move];
  t1.sim = simulateJoint({ ...gains, umax: t1.umax, aw: t1.aw, grav: t1.grav, ff: t1.ff, r0: deg(a), r1: deg(b), T: t1.T });
}

function refresh1() {
  const S = t1.sim, [a, b] = MOVES[t1.move], r0 = deg(a), r1 = deg(b);
  const k = Math.min(S.ts.length - 1, Math.round(t1.t / 0.001));
  const m = metrics(S.ts, S.ys, r1, r0);
  const sat = S.us.filter((u) => Math.abs(u) >= t1.umax - 1e-9).length / S.us.length;
  const rows = [
    ["overshoot", `<span class="${m.over > 0.2 ? "bad" : m.over < 0.1 ? "ok" : ""}">${num(100 * m.over, 1)}%</span>`, `peak ${num(todeg(Math.max(...S.ys)), 1)}°`],
    ["rise (10–90%)", fmtT(m.rise), ""],
    ["settling (2%)", `<span class="${Number.isFinite(m.settle) ? "" : "bad"}">${fmtT(m.settle)}</span>`, ""],
    ["left short by", `<span class="${Math.abs(todeg(m.ss)) > 0.5 ? "bad" : "ok"}">${num(todeg(m.ss), 2)}°</span>`, "at t = 4 s"],
    ["at the limit", `${num(100 * sat, 0)}% of the time`, `±${num(t1.umax, 1)} N·m`],
  ].map(([x, y, z]) => `<span class="hd">${x}</span><span>${y}</span><span>${z}</span>`).join("");
  panel.querySelector("#st1").innerHTML = `<div class="stats">${rows}</div>`;
  const ysd = S.ys.map(todeg);
  const lo = Math.min(a, ...ysd) - 5, hi = Math.max(b, ...ysd) + 5;
  const ylo = clamp(lo, -200, 0), yhi = clamp(hi, 0, 200);
  chart(panel.querySelector("#ch1"), {
    xmin: 0, xmax: t1.T, ymin: ylo, ymax: yhi, marker: S.ts[k],
    series: [{ xs: [0, t1.T], ys: [b, b], color: GREY, width: 1, dash: [4, 3] }, { xs: S.ts, ys: ysd, color: BLUE, width: 1.5 }],
    yticks: [[a, `${a}°`], [0, "0"], [b, `${b}°`]].filter(([v]) => v >= ylo && v <= yhi), title: "angle (°)",
  });
  const U = Math.max(t1.umax === Infinity ? 5 : t1.umax, 1) * 1.15;
  chart(panel.querySelector("#ch1b"), {
    xmin: 0, xmax: t1.T, ymin: -U, ymax: U, marker: S.ts[k],
    series: [
      { xs: [0, t1.T], ys: [t1.umax, t1.umax], color: RED, width: 1, dash: [4, 3] },
      { xs: [0, t1.T], ys: [-t1.umax, -t1.umax], color: RED, width: 1, dash: [4, 3] },
      { xs: S.ts, ys: S.us, color: ORANGE, width: 1.3 },
    ],
    yticks: [[-t1.umax, `−${num(t1.umax, 0)}`], [0, "0"], [t1.umax, num(t1.umax, 0)]], title: "motor torque (N·m), limit dashed", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n1");
  const unstable = S.blew !== null || !routhOK(gains.kp, gains.ki, gains.kd) || Math.abs(m.ss) > 1;
  const droop = t1.grav && gains.ki === 0 && !t1.ff;
  n.className = unstable ? "note warn" : droop ? "note warn" : m.over > 0.3 ? "note warn" : "note good";
  n.innerHTML = unstable
    ? `<b>Unstable</b> (or never settling). With these gains Routh–Hurwitz needs K<sub>i</sub> &lt; ${num(kiLimit(gains.kp, gains.kd), 1)}${gains.kd + B <= 0 ? " and K<sub>d</sub> &gt; −b" : ""}.`
    : droop
      ? `No integral: the loop settles where its spring K<sub>p</sub> e balances gravity, ${num(Math.abs(todeg(m.ss)), 1)}° short. Add K<sub>i</sub>, or turn on gravity feed-forward.`
      : m.over > 0.3
        ? `${num(100 * m.over, 0)}% overshoot. ${t1.aw ? "Too little damping or too much integral: raise K<sub>d</sub> or lower K<sub>i</sub>." : "Integrator windup: while the motor is saturated the integral keeps growing. Turn anti-windup back on."}`
        : "The link reaches the target and stays: the integral (or feed-forward) supplies the torque gravity needs.";
}

function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Lift the link</h2>
    <div id="mv1"></div>
    <div id="sl1"></div>
    <div id="tg1" style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:0 .4rem;margin:.2rem 0"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1" style="height:96px"></canvas>
    <canvas class="chart" id="ch1b" style="height:96px"></canvas>
    <p class="note" id="n1"></p>`;
  const restart = () => { simulate1(); t1.t = 0; refresh1(); stage.draw(); };
  segmented(panel.querySelector("#mv1"), ["−30° → +30°", "−90° → +60°"], t1.move, (i) => { t1.move = i; restart(); });
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "K<sub>p</sub>", min: 0, max: 40, step: 0.1, value: gains.kp, decimals: 1, onInput: (v) => { gains.kp = v; restart(); } });
  slider(sl, { label: "K<sub>i</sub>", min: 0, max: 100, step: 0.5, value: gains.ki, decimals: 1, onInput: (v) => { gains.ki = v; restart(); } });
  slider(sl, { label: "K<sub>d</sub>", min: 0, max: 3, step: 0.01, value: gains.kd, decimals: 2, onInput: (v) => { gains.kd = v; restart(); } });
  slider(sl, { label: "τ<sub>max</sub>", min: 1, max: 20, step: 0.5, value: t1.umax, unit: " N·m", decimals: 1, onInput: (v) => { t1.umax = v; restart(); } });
  const tg = panel.querySelector("#tg1");
  toggle(tg, "gravity", t1.grav, (v) => { t1.grav = v; restart(); });
  toggle(tg, "anti-windup", t1.aw, (v) => { t1.aw = v; restart(); });
  toggle(tg, "feed-forward", t1.ff, (v) => { t1.ff = v; restart(); });
  const b1 = panel.querySelector("#b1");
  const pb = button(b1, t1.play ? "Pause" : "Play", () => { t1.play = !t1.play; pb.textContent = t1.play ? "Pause" : "Play"; }, { primary: true });
  button(b1, "Restart", () => { t1.t = 0; refresh1(); });
  const preset = (kp, ki, kd) => () => { gains.kp = kp; gains.ki = ki; gains.kd = kd; buildTab1(); };
  button(b1, "P", preset(5, 0, 0));
  button(b1, "PD", preset(5, 0, 0.6));
  button(b1, "PID", preset(5, 10, 0.6));
  stage.handles = [];
  caption.innerHTML = "<b>Step response</b>: a 1 kg link on a torque-limited motor, τ = K<sub>p</sub> e + K<sub>i</sub>∫e dt − K<sub>d</sub> θ̇. Orange arc: the motor torque (red at the limit). Purple: gravity.";
  hint.textContent = "Tune the gains · try the presets";
  simulate1();
  refresh1();
  let f = 0;
  startLoop((dt) => {
    if (t1.play && t1.t < t1.T) t1.t = Math.min(t1.T, t1.t + dt);
    if (f++ % 6 === 0) refresh1();
    stage.draw();
  });
}

function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -1.6, 1.8, -1.35, 1.45); }
  s.grid({ minor: 0.25, major: 1 });
  const S = t1.sim, k = Math.min(S.ts.length - 1, Math.round(t1.t / 0.001));
  const ghost = [];
  for (let j = 1; j <= 6; j++) { const i = k - j * 40; if (i >= 0) ghost.push([S.ys[i], 0.08 * (1 - j / 7)]); }
  drawLink(s, clamp(S.ys[k], -20, 20), { target: deg(MOVES[t1.move][1]), u: S.us[k], umax: t1.umax, ghost });
  s.text([-1.5, -1.25], `t = ${num(S.ts[k], 2)} s   θ = ${num(todeg(S.ys[k]), 1)}°   τ = ${num(S.us[k], 2)} N·m`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================
// Tab 2: poles

const t2 = { fit: true };

/** The PD design (ωn, ζ) from the gains: the poles of J s² + (b+Kd) s + Kp. */
function designPole() {
  const wn = Math.sqrt(Math.max(gains.kp, 1e-6) / J), z = (B + gains.kd) / (2 * Math.sqrt(Math.max(gains.kp, 1e-6) * J));
  return { wn, z, p: z < 1 ? [-z * wn, wn * Math.sqrt(1 - z * z)] : [-z * wn + wn * Math.sqrt(z * z - 1), 0] };
}

function refresh2() {
  const P = poles(gains.kp, gains.ki, gains.kd), { wn, z } = designPole();
  const ok = routhOK(gains.kp, gains.ki, gains.kd), lim = kiLimit(gains.kp, gains.kd);
  const fmtP = (p) => `${num(p[0], 2)}${Math.abs(p[1]) > 1e-6 ? ` ${p[1] < 0 ? "−" : "+"} ${num(Math.abs(p[1]), 2)}j` : ""}`;
  const rows = [
    ["K<sub>p</sub>, K<sub>d</sub>", `${num(gains.kp, 2)}`, `${num(gains.kd, 3)}`],
    ["ω<sub>n</sub>, ζ (PD)", `${num(wn, 2)} rad/s`, `${num(z, 3)}`],
    ...P.filter((p) => p[1] >= -1e-9).map((p, i) => [i === 0 ? "poles" : "", `<span class="${p[0] > 0 ? "bad" : ""}">${fmtP(p)}</span>`, Math.abs(p[1]) > 1e-6 ? "and its conjugate" : "real"]),
    ["Routh", `<span class="${ok ? "ok" : "bad"}">${ok ? "stable" : "unstable"}</span>`, gains.ki > 0 ? `K<sub>i</sub> &lt; ${num(lim, 1)}` : "PD: K<sub>p</sub>, b + K<sub>d</sub> &gt; 0"],
  ].map(([x, y, w]) => `<span class="hd">${x}</span><span>${y}</span><span>${w}</span>`).join("");
  panel.querySelector("#st2").innerHTML = `<div class="stats">${rows}</div>`;
  // step response: horizontal joint, no limit, 1 rad step
  const S = simulateJoint({ ...gains, grav: false, r0: 0, r1: 1, T: 3, keep: 5 });
  const po = z < 1 ? Math.exp((-z * Math.PI) / Math.sqrt(1 - z * z)) : 0;
  chart(panel.querySelector("#ch2"), {
    xmin: 0, xmax: 3, ymin: 0, ymax: 2,
    series: [{ xs: [0, 3], ys: [1, 1], color: GREY, width: 1, dash: [4, 3] }, { xs: [0, 3], ys: [1 + po, 1 + po], color: GREEN, width: 1, dash: [2, 3] }, { xs: S.ts, ys: S.ys, color: BLUE, width: 1.6 }],
    yticks: [[0, "0"], [1, "1"], [2, "2"]], title: "1 rad step, no gravity (green: PD formula's peak)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n2");
  n.className = ok ? (gains.ki > 0.6 * lim ? "note warn" : "note good") : "note warn";
  n.innerHTML = !ok
    ? "<b>A pole is in the right half-plane</b>: the response grows. Lower K<sub>i</sub>, or raise K<sub>d</sub> or K<sub>p</sub> to push the limit up."
    : gains.ki === 0
      ? `PD only: the two poles sit where you put the handle. ζ = cos of their angle from the negative real axis, ω<sub>n</sub> their distance from 0. Predicted overshoot ${num(100 * po, 1)}%.`
      : gains.ki > 0.6 * lim
        ? "The integral's pole pulls the complex pair towards the imaginary axis: the response rings longer. Past the Routh limit they cross it."
        : "The integral adds a third pole on the real axis and nudges the PD pair. A small K<sub>i</sub> leaves the response close to the PD design and removes steady-state error slowly.";
}

function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Place the poles</h2>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="ch2" style="height:130px"></canvas>
    <p class="note" id="n2"></p>`;
  slider(panel.querySelector("#sl2"), { label: "K<sub>i</sub>", min: 0, max: 100, step: 0.5, value: gains.ki, decimals: 1, onInput: (v) => { gains.ki = v; refresh2(); stage.draw(); } });
  const b2 = panel.querySelector("#b2");
  const place = (wn, z) => () => { gains.kp = J * wn * wn; gains.kd = 2 * z * wn * J - B; refresh2(); stage.draw(); };
  button(b2, "ζ = 0.3", place(10, 0.3));
  button(b2, "ζ = 0.7", place(10, 0.7));
  button(b2, "ζ = 1", place(10, 1));
  button(b2, "Ki = 0", () => { gains.ki = 0; buildTab2(); });
  stage.handles = [];
  stage.addHandle({
    get: () => designPole().p,
    set: (p) => {
      const sig = clamp(p[0], -24, -0.3), om = clamp(p[1], 0, 14);
      const wn = Math.hypot(sig, om), z = -sig / wn;
      gains.kp = J * wn * wn; gains.kd = 2 * z * wn * J - B;
      refresh2();
    },
    color: BLUE, radius: 9,
  });
  caption.innerHTML = "<b>Poles</b>: drag the blue handle to place the PD poles; K<sub>p</sub> = J ω<sub>n</sub>², K<sub>d</sub> = 2ζω<sub>n</sub>J − b. Crosses: the actual closed-loop poles, including the integral's.";
  hint.textContent = "Drag the pole · add K_i";
  refresh2();
  stage.draw();
}

function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -26, 6, -15, 15); }
  const ctx = s.ctx;
  // the unstable half-plane
  s.poly([[0, -100], [100, -100], [100, 100], [0, 100]], { stroke: "rgba(0,0,0,0)", fill: "#fbe9ea", width: 0 });
  s.grid({ minor: 1, major: 5 });
  s.line([-100, 0], [100, 0], { color: INK2, width: 1 });
  s.line([0, -100], [0, 100], { color: INK2, width: 1.5 });
  s.text([0.4, 13.8], "unstable", { color: RED, font: "600 11px system-ui" });
  s.text([5.5, -0.8], "Re s", { color: INK2, font: "11px system-ui", align: "right" });
  s.text([0.4, -13.8], "Im s", { color: INK2, font: "11px system-ui" });
  // a constant-ζ line and the ωn circle through the design pole
  const { wn, z } = designPole();
  for (const zz of [0.3, 0.7]) {
    const a = Math.acos(zz);
    s.line([0, 0], [-30 * Math.cos(a), 30 * Math.sin(a)], { color: "#c4c9d0", width: 1, dash: [4, 4] });
    s.line([0, 0], [-30 * Math.cos(a), -30 * Math.sin(a)], { color: "#c4c9d0", width: 1, dash: [4, 4] });
    s.text([-13 * Math.cos(a), 13 * Math.sin(a)], `ζ = ${zz}`, { color: GREY, font: "10px system-ui", offset: [4, -6] });
  }
  s.poly(circlePts([0, 0], wn, Math.PI / 2, (3 * Math.PI) / 2, 60), { stroke: "#b8c9ee", width: 1, closed: false, dash: [3, 3] });
  // the closed-loop poles
  const P = poles(gains.kp, gains.ki, gains.kd);
  for (const p of P) {
    const [x, y] = s.toScreen([clamp(p[0], -40, 20), clamp(p[1], -40, 40)]);
    ctx.save(); ctx.strokeStyle = p[0] > 0 ? RED : "#1b1f24"; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(x - 6, y - 6); ctx.lineTo(x + 6, y + 6); ctx.moveTo(x + 6, y - 6); ctx.lineTo(x - 6, y + 6); ctx.stroke(); ctx.restore();
  }
  const dp = designPole().p;
  s.text(dp, `ωn = ${num(wn, 1)}, ζ = ${num(z, 2)}`, { color: BLUE, font: "600 12px system-ui", offset: [12, -12] });
}

// ==========================================================================
// Tab 3: practical effects

const ENC = [{ name: "1024", q: (2 * Math.PI) / 1024 }, { name: "4096", q: (2 * Math.PI) / 4096 }, { name: "16384", q: (2 * Math.PI) / 16384 }, { name: "ideal", q: 0 }];
const t3 = { enc: 1, tauf: 0, tsms: 1, t: 0, play: true, sim: null, fit: true, T: 3 };

function simulate3() {
  t3.sim = simulateJoint({ ...gains, umax: 5, grav: true, r0: deg(-30), r1: deg(30), T: t3.T, h: 0.0002, Ts: t3.tsms / 1000, quant: ENC[t3.enc].q, tauf: t3.tauf / 1000, keep: 5 });
}

function refresh3() {
  const S = t3.sim, r1 = deg(30), r0 = deg(-30);
  const k = Math.min(S.ts.length - 1, Math.round(t3.t / 0.001));
  const late = S.ys.filter((_, i) => S.ts[i] > 2);
  const swing = todeg(Math.max(...late) - Math.min(...late));
  const blown = S.blew !== null || Math.max(...S.ys.map(Math.abs)) > 3 || swing > 3;
  const m = metrics(S.ts, S.ys, r1, r0);
  const tail = S.us.filter((_, i) => S.ts[i] > 2);
  const mean = tail.reduce((a, b) => a + b, 0) / Math.max(1, tail.length);
  const chatter = Math.sqrt(tail.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, tail.length));
  const { wn } = designPole();
  const q = ENC[t3.enc].q;
  const rows = [
    ["torque chatter", `<span class="${chatter > 0.3 ? "bad" : chatter < 0.1 ? "ok" : ""}">${blown ? "–" : `${num(chatter, 3)} N·m`}</span>`, "std at rest"],
    ["one count", q ? `${num((q * 60 * 180) / Math.PI, 1)} arcmin` : "–", q ? `${num(q / (t3.tsms / 1000), 2)} rad/s in one sample` : ""],
    ["overshoot", blown ? "<span class=\"bad\">unstable</span>" : `${num(100 * m.over, 1)}%`, `settles ${blown ? "never" : fmtT(m.settle)}`],
    ["ω<sub>n</sub> Δt", `<span class="${wn * t3.tsms / 1000 > 0.5 ? "bad" : ""}">${num((wn * t3.tsms) / 1000, 3)}</span>`, `${num(1000 / t3.tsms, 0)} Hz loop`],
  ].map(([x, y, w]) => `<span class="hd">${x}</span><span>${y}</span><span>${w}</span>`).join("");
  panel.querySelector("#st3").innerHTML = `<div class="stats">${rows}</div>`;
  chart(panel.querySelector("#ch3"), {
    xmin: 0, xmax: t3.T, ymin: -40, ymax: 50, marker: S.ts[k],
    series: [{ xs: [0, t3.T], ys: [30, 30], color: GREY, width: 1, dash: [4, 3] }, { xs: S.ts, ys: S.ys.map(todeg), color: BLUE, width: 1.4 }],
    yticks: [[-30, "−30°"], [0, "0"], [30, "30°"]], title: "angle (°)",
  });
  chart(panel.querySelector("#ch3b"), {
    xmin: 0, xmax: t3.T, ymin: -6, ymax: 6, marker: S.ts[k],
    series: [{ xs: S.ts, ys: S.us, color: ORANGE, width: 1 }],
    yticks: [[-5, "−5"], [0, "0"], [5, "5"]], title: "motor torque (N·m)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n3");
  n.className = blown ? "note warn" : chatter > 0.3 ? "note warn" : "note good";
  n.innerHTML = blown
    ? `<b>Unstable.</b> Sampling every ${num(t3.tsms, 0)} ms holds each torque for a whole sample: a delay of about Δt/2 that eats the loop's damping${t3.tauf > 0 ? ", and the derivative filter adds more delay" : ""}.${S.blew === null && swing > 3 ? ` Only the torque limit stops it growing: the link keeps swinging by ${num(swing, 0)}° (a limit cycle).` : ""}`
    : chatter > 0.3
      ? `Each encoder count looks like a velocity spike of ${num(q / (t3.tsms / 1000), 2)} rad/s, which K<sub>d</sub> turns into a torque spike. Filter the derivative (a few ms) or use a finer encoder.`
      : t3.tauf > 25
        ? "Quiet, but a slow derivative filter delays the damping: watch the overshoot grow."
        : t3.tauf > 0
          ? "Quiet torque and an unchanged response: the filter is much faster than the loop, so it removes noise without costing damping."
          : t3.tsms > 1
            ? `Sampling every ${num(t3.tsms, 0)} ms: a count now looks like only ${q ? num(q / (t3.tsms / 1000), 2) : 0} rad/s, but each torque is held for a whole sample, a delay of about Δt/2. Above ω<sub>n</sub> Δt ≈ 0.5 that delay eats the damping${gains.kp >= 20 ? "; past about 1 the loop goes unstable." : ": try \"Stiff PD\"."}`
            : "A perfect encoder gives a clean raw derivative. Real encoders count: pick one.";
}

function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Encoder, filter, rate</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">encoder counts per turn · τ<sub>f</sub>: derivative filter · Δt: sample period. Gains from the other tabs.</p>
    <div id="en3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3" style="height:96px"></canvas>
    <canvas class="chart" id="ch3b" style="height:96px"></canvas>
    <p class="note" id="n3"></p>`;
  const restart = () => { simulate3(); t3.t = 0; refresh3(); stage.draw(); };
  segmented(panel.querySelector("#en3"), ENC.map((e) => e.name), t3.enc, (i) => { t3.enc = i; restart(); });
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "τ<sub>f</sub>", min: 0, max: 40, step: 1, value: t3.tauf, unit: " ms", decimals: 0, onInput: (v) => { t3.tauf = v; restart(); } });
  slider(sl, { label: "Δt", min: 1, max: 60, step: 1, value: t3.tsms, unit: " ms", decimals: 0, onInput: (v) => { t3.tsms = v; restart(); } });
  const b3 = panel.querySelector("#b3");
  const pb = button(b3, t3.play ? "Pause" : "Play", () => { t3.play = !t3.play; pb.textContent = t3.play ? "Pause" : "Play"; }, { primary: true });
  button(b3, "Restart", () => { t3.t = 0; refresh3(); });
  button(b3, "Lesson gains", () => { gains.kp = 5; gains.ki = 10; gains.kd = 0.6; buildTab3(); });
  button(b3, "Stiff PD", () => { gains.kp = 20; gains.ki = 0; gains.kd = 1.3; buildTab3(); });
  stage.handles = [];
  caption.innerHTML = "<b>Practical</b>: the same lift, now with a real encoder (the controller sees whole counts), a low-pass filter on the derivative and a slower controller.";
  hint.textContent = "Change the encoder · filter · rate";
  simulate3();
  refresh3();
  let f = 0;
  startLoop((dt) => {
    if (t3.play && t3.t < t3.T) t3.t = Math.min(t3.T, t3.t + dt);
    if (f++ % 6 === 0) refresh3();
    stage.draw();
  });
}

function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -1.6, 1.8, -1.35, 1.45); }
  s.grid({ minor: 0.25, major: 1 });
  const S = t3.sim, k = Math.min(S.ts.length - 1, Math.round(t3.t / 0.001));
  drawLink(s, clamp(S.ys[k], -20, 20), { target: deg(30), u: S.us[k], umax: 5 });
  // the encoder: its counts around the joint, magnified so a few are visible
  const q = ENC[t3.enc].q;
  if (q) {
    const ctx = s.ctx;
    const W = 210, H = 70, X0 = s.w - W - 12, Y0 = s.h - H - 12;
    ctx.save();
    ctx.fillStyle = "#fff"; ctx.strokeStyle = "#c4c9d0"; ctx.fillRect(X0, Y0, W, H); ctx.strokeRect(X0, Y0, W, H);
    ctx.fillStyle = INK2; ctx.font = "600 10px system-ui"; ctx.textAlign = "left";
    ctx.fillText("what the controller sees (last 50 ms)", X0 + 6, Y0 + 12);
    const i1 = k, i0 = Math.max(0, k - 50);
    const ys = S.ys.slice(i0, i1 + 1);
    if (ys.length > 1) {
      const mid = ys[ys.length - 1], span = Math.max(4 * q, Math.max(...ys) - Math.min(...ys)) * 0.6;
      const X = (i) => X0 + 8 + ((W - 16) * i) / 50, Y = (y) => Y0 + 42 - ((y - mid) / span) * 22;
      ctx.strokeStyle = "#b8c9ee"; ctx.lineWidth = 1.5; ctx.beginPath(); ys.forEach((y, i) => (i ? ctx.lineTo(X(i), Y(y)) : ctx.moveTo(X(i), Y(y)))); ctx.stroke();
      ctx.strokeStyle = BLUE; ctx.lineWidth = 1.5; ctx.beginPath();
      ys.forEach((y, i) => { const yq = q * Math.round(y / q); i ? ctx.lineTo(X(i), Y(yq)) : ctx.moveTo(X(i), Y(yq)); });
      ctx.stroke();
      ctx.fillStyle = GREY; ctx.font = "10px system-ui"; ctx.fillText("light: true angle · dark: counts", X0 + 6, Y0 + H - 5);
    }
    ctx.restore();
  }
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Step response", "Poles", "Practical"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#poles": 1, "#practical": 2 }[location.hash] ?? 0);
reportHeight();
