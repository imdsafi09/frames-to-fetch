// Arm Control Lab: Lesson 6.3
//   Tab 1  "Track"       the two-link arm follows a quintic move to wherever you drag the target, under PD, PD + gravity,
//                        PD + feed-forward or computed torque, with an unknown payload and a torque limit
//   Tab 2  "Energy"      PD and PD + gravity compensation holding a pose: the droop, and the Lyapunov function draining
//   Tab 3  "Decoupling"  a 10° error corrected in any pose: PD + gravity against computed torque

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 300, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2e9d4a", ORANGE = "#d9822b", PURPLE = "#8b3fd1";
const G = 9.81, H = 0.001; // controller period and integration step (s)
const ARM = { L: [0.4, 0.3], m: [3.0, 2.0], lc: [0.18, 0.14], Ic: [0.05, 0.02] };
const KP0 = [60, 15], KD0 = [8, 1.5];
const Q_HANG = [-Math.PI / 2, 0];
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const deg = (r) => (r * 180) / Math.PI;
const rad = (d) => (d * Math.PI) / 180;

// ------------------------------------------------------------------ animation loop and charts
let loopId = null, loopGen = 0;
function startLoop(fn) {
  stopLoop();
  const gen = loopGen;
  let last = performance.now();
  const tick = (now) => {
    if (gen !== loopGen) return; // a newer loop has replaced this one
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
function chart(cv, { xmin, xmax, ymin, ymax, series, title = "", yticks = [], xlabel = "", log = false }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 38, Bm = xlabel ? 16 : 8, T = 16;
  const tf = (y) => (log ? Math.log10(Math.max(y, 1e-12)) : y);
  const lo = tf(ymin), hi = tf(ymax);
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(tf(y), lo, hi) - lo) / (hi - lo)) * (h - Bm - T);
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
      if (!Number.isFinite(ys[i]) || x < xmin) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

// ------------------------------------------------------------------ the arm
function massMatrix(q, a) {
  const c2 = Math.cos(q[1]);
  const m22 = a.Ic[1] + a.m[1] * a.lc[1] ** 2;
  const m12 = m22 + a.m[1] * a.L[0] * a.lc[1] * c2;
  const m11 = a.Ic[0] + a.m[0] * a.lc[0] ** 2 + a.Ic[1] + a.m[1] * (a.L[0] ** 2 + a.lc[1] ** 2 + 2 * a.L[0] * a.lc[1] * c2);
  return [[m11, m12], [m12, m22]];
}
function coriolisTimesQd(q, qd, a) {
  const h = -a.m[1] * a.L[0] * a.lc[1] * Math.sin(q[1]);
  return [h * qd[1] * qd[0] + h * (qd[0] + qd[1]) * qd[1], -h * qd[0] * qd[0]];
}
function gravity(q, a) {
  const g2 = a.m[1] * a.lc[1] * G * Math.cos(q[0] + q[1]);
  return [(a.m[0] * a.lc[0] + a.m[1] * a.L[0]) * G * Math.cos(q[0]) + g2, g2];
}
const mv = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
function accel(q, qd, tau, a) {
  const M = massMatrix(q, a), c = coriolisTimesQd(q, qd, a), g = gravity(q, a);
  const r = [tau[0] - c[0] - g[0], tau[1] - c[1] - g[1]];
  const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
  return [(M[1][1] * r[0] - M[0][1] * r[1]) / det, (M[0][0] * r[1] - M[1][0] * r[0]) / det];
}
function rk4(x, tau, a, h) {
  const f = (s) => { const qa = accel([s[0], s[1]], [s[2], s[3]], tau, a); return [s[2], s[3], qa[0], qa[1]]; };
  const k1 = f(x), k2 = f(x.map((v, i) => v + (h / 2) * k1[i])), k3 = f(x.map((v, i) => v + (h / 2) * k2[i])), k4 = f(x.map((v, i) => v + h * k3[i]));
  return x.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}
function addPayload(a, mp) {
  const m2 = a.m[1] + mp, lc2 = (a.m[1] * a.lc[1] + mp * a.L[1]) / m2;
  return { L: a.L, m: [a.m[0], m2], lc: [a.lc[0], lc2], Ic: [a.Ic[0], a.Ic[1] + a.m[1] * (a.lc[1] - lc2) ** 2 + mp * (a.L[1] - lc2) ** 2] };
}
function fk(q, a = ARM) {
  const p1 = [a.L[0] * Math.cos(q[0]), a.L[0] * Math.sin(q[0])];
  return [p1, [p1[0] + a.L[1] * Math.cos(q[0] + q[1]), p1[1] + a.L[1] * Math.sin(q[0] + q[1])]];
}
/** Inverse kinematics; picks the elbow branch nearest q2near. */
function ik(p, q2near) {
  const [L1, L2] = ARM.L;
  let r = Math.hypot(p[0], p[1]);
  r = clamp(r, Math.abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3);
  const x = (p[0] / Math.hypot(p[0], p[1] || 1e-9)) * r, y = (p[1] / Math.hypot(p[0], p[1] || 1e-9)) * r;
  const c2 = clamp((r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1);
  const sols = [Math.acos(c2), -Math.acos(c2)].map((q2) => [Math.atan2(y, x) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2)), q2]);
  return Math.abs(sols[0][1] - q2near) <= Math.abs(sols[1][1] - q2near) ? sols[0] : sols[1];
}
function quintic(q0, q1, T, t) {
  const s = clamp(t / T, 0, 1);
  const b = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, bd = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T, bdd = (60 * s - 180 * s ** 2 + 120 * s ** 3) / T ** 2;
  const d = [q1[0] - q0[0], q1[1] - q0[1]];
  return [[q0[0] + b * d[0], q0[1] + b * d[1]], [bd * d[0], bd * d[1]], [bdd * d[0], bdd * d[1]]];
}

// ------------------------------------------------------------------ controllers (model = nominal ARM)
const CTRL = ["PD", "PD + gravity", "PD + feed-forward", "computed torque"];
const CTRL_COL = [RED, ORANGE, GREEN, BLUE];
function control(kind, q, qd, ref, wn) {
  const s = wn / 10, Kp = [KP0[0] * s * s, KP0[1] * s * s], Kd = [KD0[0] * s, KD0[1] * s];
  const [qr, qdr, qddr] = ref;
  if (kind === 0 || kind === 1) {
    const g = kind === 1 ? gravity(q, ARM) : [0, 0];
    return [0, 1].map((i) => Kp[i] * (qr[i] - q[i]) - Kd[i] * qd[i] + g[i]);
  }
  if (kind === 2) {
    const ff = mv(massMatrix(qr, ARM), qddr), c = coriolisTimesQd(qr, qdr, ARM), g = gravity(qr, ARM);
    return [0, 1].map((i) => ff[i] + c[i] + g[i] + Kp[i] * (qr[i] - q[i]) + Kd[i] * (qdr[i] - qd[i]));
  }
  const kp = wn * wn, kd = 2 * wn;
  const v = [0, 1].map((i) => qddr[i] + kd * (qdr[i] - qd[i]) + kp * (qr[i] - q[i]));
  const Mv = mv(massMatrix(q, ARM), v), c = coriolisTimesQd(q, qd, ARM), g = gravity(q, ARM);
  return [Mv[0] + c[0] + g[0], Mv[1] + c[1] + g[1]];
}

// ------------------------------------------------------------------ drawing
function drawArm(s, q, { color = "#1b1f24", width = 6, alpha = 1, dash = null, payload = 0, joints = true } = {}) {
  const [p1, p2] = fk(q);
  s.line([0, 0], p1, { color, width, alpha, dash });
  s.line(p1, p2, { color, width: width * 0.8, alpha, dash });
  if (joints) {
    s.dot([0, 0], { r: 6, color: "#fff", stroke: INK2 });
    s.dot(p1, { r: 5, color: "#fff", stroke: INK2 });
  }
  if (payload > 0) {
    const r = 0.025 + 0.012 * Math.sqrt(payload);
    s.poly([[p2[0] - r, p2[1] - r], [p2[0] + r, p2[1] - r], [p2[0] + r, p2[1] + r], [p2[0] - r, p2[1] + r]], { stroke: "#5b4636", fill: "#b08d6e", width: 1.5 });
    s.text([p2[0], p2[1] - r], `${num(payload, 1)} kg`, { color: "#5b4636", font: "10px system-ui", align: "center", baseline: "top", offset: [0, 3] });
  }
  return [p1, p2];
}
function base(s) {
  s.grid({ minor: 0.1, major: 0.5 });
  s.poly([[-0.06, -0.03], [0.06, -0.03], [0.04, 0.02], [-0.04, 0.02]], { stroke: INK2, fill: "#d8dce2", width: 1 });
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}

// ==========================================================================
// Tab 1: track

const t1 = {
  kind: 3, T: 1.0, mp: 0, taumax: 30, wn: 10, fit: true,
  x: [...Q_HANG, 0, 0], t: 0, q0: [...Q_HANG], goal: [0, Math.PI / 2], tStart: 0, hist: [], maxErr: 0, tau: [0, 0], dragT: -1,
};
const ref1 = () => quintic(t1.q0, t1.goal, t1.T, t1.t - t1.tStart);
function newMove(goal) {
  t1.q0 = ref1()[0];
  t1.goal = goal;
  t1.tStart = t1.t;
  t1.maxErr = 0;
}
function refresh1() {
  const r = ref1();
  const e = [deg(r[0][0] - t1.x[0]), deg(r[0][1] - t1.x[1])];
  const sat = t1.tau.map((v) => Math.abs(v) >= t1.taumax - 1e-9);
  const moving = t1.t - t1.tStart < t1.T;
  panel.querySelector("#st1").innerHTML = statRows([
    ["", "joint 1", "joint 2"],
    ["error now", `${num(e[0], 3)}°`, `${num(e[1], 3)}°`],
    ["torque", `<span class="${sat[0] ? "bad" : ""}">${num(t1.tau[0], 1)} N·m</span>`, `<span class="${sat[1] ? "bad" : ""}">${num(t1.tau[1], 1)} N·m</span>`],
    ["largest error", `${num(t1.maxErr, t1.maxErr < 1 ? 3 : 1)}°`, moving ? "moving…" : "this move"],
  ]);
  const Hh = t1.hist, t0 = Math.max(0, t1.t - 4);
  const ts = Hh.map((h) => h[0]);
  const E = Math.max(0.05, ...Hh.map((h) => Math.max(Math.abs(h[1]), Math.abs(h[2]))));
  const top = E > 10 ? Math.ceil(E / 10) * 10 : E > 1 ? Math.ceil(E) : E > 0.1 ? Math.ceil(E * 10) / 10 : Math.ceil(E * 100) / 100;
  chart(panel.querySelector("#ch1"), {
    xmin: t0, xmax: t0 + 4, ymin: -top, ymax: top,
    series: [{ xs: [t0, t0 + 4], ys: [0, 0], color: "#c4c9d0", width: 1 }, { xs: ts, ys: Hh.map((h) => h[1]), color: CTRL_COL[t1.kind], width: 1.5 }, { xs: ts, ys: Hh.map((h) => h[2]), color: CTRL_COL[t1.kind], width: 1.2, dash: [4, 3] }],
    yticks: [[-top, `−${num(top, top < 1 ? 2 : 0)}°`], [0, "0"], [top, `${num(top, top < 1 ? 2 : 0)}°`]], title: "tracking error: joint 1 solid, joint 2 dashed",
  });
  const U = Math.min(t1.taumax * 1.15, Math.max(5, ...Hh.map((h) => Math.max(Math.abs(h[3]), Math.abs(h[4])))) * 1.1);
  chart(panel.querySelector("#ch1b"), {
    xmin: t0, xmax: t0 + 4, ymin: -U, ymax: U,
    series: [{ xs: [t0, t0 + 4], ys: [t1.taumax, t1.taumax], color: RED, width: 1, dash: [4, 3] }, { xs: [t0, t0 + 4], ys: [-t1.taumax, -t1.taumax], color: RED, width: 1, dash: [4, 3] },
      { xs: ts, ys: Hh.map((h) => h[3]), color: INK2, width: 1.4 }, { xs: ts, ys: Hh.map((h) => h[4]), color: PURPLE, width: 1.2 }],
    yticks: [[-Math.round(U / 1.1), `−${Math.round(U / 1.1)}`], [0, "0"], [Math.round(U / 1.1), `${Math.round(U / 1.1)}`]], title: "torque (N·m): joint 1 grey, joint 2 purple; red: limit", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n1");
  const notes = [
    "<b>PD</b> knows nothing of the arm: it lags during the move and droops at the end, until the springs carry the weight.",
    "<b>PD + gravity</b> ends exactly on target, but lags during the move: a PD only makes torque from error, and its damper brakes the motion.",
    "<b>PD + feed-forward</b> supplies the torque the reference needs, M(q<sub>ref</sub>)q̈<sub>ref</sub> + C q̇<sub>ref</sub> + g(q<sub>ref</sub>); the PD only corrects what's left.",
    "<b>Computed torque</b> cancels the dynamics at the measured state: q̈ = v, and the error obeys ë + K<sub>d</sub>ė + K<sub>p</sub>e = 0 in every pose.",
  ];
  let extra = "";
  if (sat[0] || sat[1]) extra = " <b>The torque limit is hit</b>: the controller can't produce what it asks for. Give the move more time.";
  else if (t1.mp > 0 && t1.kind >= 1) extra = ` The ${num(t1.mp, 1)} kg payload isn't in the model, so ${t1.kind === 3 ? "the cancellation is off and the error doesn't vanish" : "gravity compensation falls short and it droops"}.`;
  n.className = sat[0] || sat[1] ? "note warn" : "note";
  n.innerHTML = notes[t1.kind] + extra;
}

function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Follow the target</h2>
    <div class="btn-row" id="seg1"></div>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">T: move time · m<sub>p</sub>: payload the controller doesn't know · τ<sub>max</sub>: motor limit · ω<sub>n</sub>: stiffness (PD gains scale with it)</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1" style="height:100px"></canvas>
    <canvas class="chart" id="ch1b" style="height:96px"></canvas>
    <p class="note" id="n1"></p>`;
  segmented(panel.querySelector("#seg1"), ["PD", "PD + g", "PD + ff", "computed τ"], t1.kind, (i) => { t1.kind = i; t1.maxErr = 0; refresh1(); });
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "T", min: 0.2, max: 3, step: 0.05, value: t1.T, unit: " s", decimals: 2, onInput: (v) => { t1.T = v; } });
  slider(sl, { label: "m<sub>p</sub>", min: 0, max: 3, step: 0.1, value: t1.mp, unit: " kg", decimals: 1, onInput: (v) => { t1.mp = v; } });
  slider(sl, { label: "τ<sub>max</sub>", min: 5, max: 100, step: 1, value: t1.taumax, unit: " N·m", decimals: 0, onInput: (v) => { t1.taumax = v; } });
  slider(sl, { label: "ω<sub>n</sub>", min: 3, max: 40, step: 0.5, value: t1.wn, unit: " rad/s", decimals: 1, onInput: (v) => { t1.wn = v; } });
  const b1 = panel.querySelector("#b1");
  button(b1, "Lift up", () => newMove([0, Math.PI / 2]), { primary: true });
  button(b1, "Reach out", () => newMove([0, 0]));
  button(b1, "Fold", () => newMove([rad(60), rad(-150)]));
  button(b1, "Hang", () => newMove([...Q_HANG]));
  stage.handles = [];
  stage.addHandle({
    get: () => fk(t1.goal)[1],
    set: (p) => { const g = ik(p, t1.goal[1]); t1.dragT = performance.now(); t1.pendingGoal = g; t1.goal = g; t1.q0 = ref1()[0]; t1.tStart = t1.t + 1e9; },
    color: GREEN, radius: 11,
  });
  caption.innerHTML = "<b>Track</b>: the arm (black) follows a quintic move (dashed ghost) to the green target. Drag the target anywhere; the move starts when you let go.";
  hint.textContent = "Drag the green target · switch controller";
  refresh1();
  let fr = 0;
  startLoop((dt) => {
    if (t1.pendingGoal && performance.now() - t1.dragT > 120) { t1.tStart = t1.t; t1.maxErr = 0; t1.pendingGoal = null; }
    const truth = t1.mp > 0 ? addPayload(ARM, t1.mp) : ARM;
    const n = Math.round(dt / H);
    for (let k = 0; k < n; k++) {
      const r = t1.pendingGoal ? [t1.q0, [0, 0], [0, 0]] : ref1();
      const tau = control(t1.kind, [t1.x[0], t1.x[1]], [t1.x[2], t1.x[3]], r, t1.wn).map((v) => clamp(v, -t1.taumax, t1.taumax));
      t1.tau = tau;
      t1.x = rk4(t1.x, tau, truth, H);
      t1.t += H;
      if (!t1.x.every(Number.isFinite) || Math.abs(t1.x[2]) > 200) { t1.x = [...Q_HANG, 0, 0]; t1.q0 = [...Q_HANG]; t1.goal = [...Q_HANG]; t1.tStart = t1.t; }
      const rr = t1.pendingGoal ? t1.q0 : ref1()[0];
      t1.maxErr = Math.max(t1.maxErr, deg(Math.abs(rr[0] - t1.x[0])), deg(Math.abs(rr[1] - t1.x[1])));
      if (k % 10 === 0) t1.hist.push([t1.t, deg(rr[0] - t1.x[0]), deg(rr[1] - t1.x[1]), tau[0], tau[1]]);
    }
    while (t1.hist.length && t1.hist[0][0] < t1.t - 4) t1.hist.shift();
    if (fr++ % 4 === 0) refresh1();
    stage.draw();
  });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -0.75, 0.75, -0.75, 0.75); }
  base(s);
  s.dot([0, 0], { r: 0.7 * 0.7 * s.scale, color: "rgba(46,157,74,0.04)" });
  const r = t1.pendingGoal ? t1.q0 : ref1()[0];
  drawArm(s, t1.goal, { color: GREEN, width: 2, alpha: 0.35, dash: [3, 4], joints: false });
  drawArm(s, r, { color: GREY, width: 4, alpha: 0.8, dash: [6, 5], joints: false });
  drawArm(s, [t1.x[0], t1.x[1]], { color: "#1b1f24", width: 7, payload: t1.mp });
  // torque arcs at the joints
  const [p1] = fk([t1.x[0], t1.x[1]]);
  [[0, 0], p1].forEach((c, i) => {
    const frac = clamp(t1.tau[i] / t1.taumax, -1, 1), rr = (i ? 0.045 : 0.06) * s.scale, ctx = s.ctx, [cx, cy] = s.toScreen(c);
    if (Math.abs(frac) < 0.01) return;
    ctx.save(); ctx.strokeStyle = Math.abs(frac) > 0.999 ? RED : i ? PURPLE : INK2; ctx.lineWidth = 3; ctx.beginPath();
    ctx.arc(cx, cy, rr, -Math.PI / 2, -Math.PI / 2 - frac * Math.PI * 1.5, frac > 0); ctx.stroke(); ctx.restore();
  });
}

// ==========================================================================
// Tab 2: energy

const t2 = { goal: [rad(20), rad(70)], kscale: 1, fit: true, sims: null, t: 0, hist: [], dragT: -1 };
function droop(goal, Kp) {
  const F = (q) => { const g = gravity(q, ARM); return [Kp[0] * (goal[0] - q[0]) - g[0], Kp[1] * (goal[1] - q[1]) - g[1]]; };
  let q = [...goal];
  for (let it = 0; it < 60; it++) {
    const f0 = F(q), J = [[0, 0], [0, 0]];
    for (let k = 0; k < 2; k++) {
      const qp = [...q], qm = [...q]; qp[k] += 1e-7; qm[k] -= 1e-7;
      const fp = F(qp), fm = F(qm);
      J[0][k] = (fp[0] - fm[0]) / 2e-7; J[1][k] = (fp[1] - fm[1]) / 2e-7;
    }
    const det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    const step = [(-J[1][1] * f0[0] + J[0][1] * f0[1]) / det, (J[1][0] * f0[0] - J[0][0] * f0[1]) / det];
    q = [q[0] + step[0], q[1] + step[1]];
    if (Math.max(Math.abs(step[0]), Math.abs(step[1])) < 1e-12) break;
  }
  return q;
}
const gains2 = () => ({ Kp: [KP0[0] * t2.kscale, KP0[1] * t2.kscale], Kd: [KD0[0] * Math.sqrt(t2.kscale), KD0[1] * Math.sqrt(t2.kscale)] });
function V(x, goal, Kp) {
  const M = massMatrix([x[0], x[1]], ARM), qd = [x[2], x[3]], Mq = mv(M, qd), e = [goal[0] - x[0], goal[1] - x[1]];
  return 0.5 * (qd[0] * Mq[0] + qd[1] * Mq[1]) + 0.5 * (Kp[0] * e[0] ** 2 + Kp[1] * e[1] ** 2);
}
function release2() { t2.sims = [[...Q_HANG, 0, 0], [...Q_HANG, 0, 0]]; t2.t = 0; t2.hist = []; }
function refresh2() {
  const { Kp } = gains2();
  const qs = droop(t2.goal, Kp), g = gravity(t2.goal, ARM);
  const [a, b] = t2.sims;
  const err = (x) => `(${num(deg(t2.goal[0] - x[0]), 2)}°, ${num(deg(t2.goal[1] - x[1]), 2)}°)`;
  panel.querySelector("#st2").innerHTML = statRows([
    ["gravity at target", `${num(g[0], 2)} N·m`, `${num(g[1], 2)} N·m`],
    ["droop predicted", `${num(deg(t2.goal[0] - qs[0]), 2)}°`, `${num(deg(t2.goal[1] - qs[1]), 2)}°`],
    ["<span style=\"color:#d1242f\">PD</span> error now", err(a), `V = ${num(V(a, t2.goal, Kp), 2)} J`],
    ["<span style=\"color:#d9822b\">PD + g</span> error now", err(b), `V = ${num(V(b, t2.goal, Kp), V(b, t2.goal, Kp) < 0.01 ? 5 : 2)} J`],
  ]);
  const Hh = t2.hist;
  chart(panel.querySelector("#ch2"), {
    xmin: 0, xmax: Math.max(3, t2.t), ymin: 1e-6, ymax: 200, log: true,
    series: [{ xs: Hh.map((h) => h[0]), ys: Hh.map((h) => h[1]), color: RED, width: 1.5 }, { xs: Hh.map((h) => h[0]), ys: Hh.map((h) => h[2]), color: ORANGE, width: 1.5 }],
    yticks: [[1e-6, "10⁻⁶"], [1e-3, "10⁻³"], [1, "1"], [100, "100"]], title: "V = ½q̇ᵀMq̇ + ½eᵀK_p e (J, log scale)", xlabel: "time since release (s)",
  });
  const n = panel.querySelector("#n2");
  n.className = "note";
  n.innerHTML = "With gravity compensation, V̇ = −q̇ᵀK<sub>d</sub>q̇: the damper drains V towards zero, and the arm ends exactly on target. Without it, V levels off above zero: the springs stay stretched by the droop, holding the arm's weight.";
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Gravity, droop and energy</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">K<sub>p</sub> ×: scales the PD gains from K<sub>p</sub> = (60, 15) N·m/rad, K<sub>d</sub> = (8, 1.5) N·m·s/rad</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="ch2" style="height:130px"></canvas>
    <p class="note" id="n2"></p>`;
  slider(panel.querySelector("#sl2"), { label: "K<sub>p</sub> ×", min: 0.25, max: 4, step: 0.05, value: t2.kscale, decimals: 2, onInput: (v) => { t2.kscale = v; release2(); } });
  button(panel.querySelector("#b2"), "Release from hanging", release2, { primary: true });
  stage.handles = [];
  stage.addHandle({ get: () => fk(t2.goal)[1], set: (p) => { t2.goal = ik(p, t2.goal[1]); t2.dragT = performance.now(); }, color: GREEN, radius: 11 });
  caption.innerHTML = "<b>Energy</b>: two copies of the arm released from hanging towards the green target: <span style=\"color:#d1242f\">PD alone</span> and <span style=\"color:#d9822b\">PD + gravity compensation</span>. The faint red arm is where PD is predicted to stop.";
  hint.textContent = "Drag the target · change the gains";
  release2();
  refresh2();
  let fr = 0;
  startLoop((dt) => {
    if (performance.now() - t2.dragT < 150) { release2(); }
    const { Kp, Kd } = gains2();
    for (let k = 0; k < Math.round(dt / H); k++) {
      t2.sims = t2.sims.map((x, j) => {
        const g = j ? gravity([x[0], x[1]], ARM) : [0, 0];
        const tau = [0, 1].map((i) => Kp[i] * (t2.goal[i] - x[i]) - Kd[i] * x[2 + i] + g[i]);
        return rk4(x, tau, ARM, H);
      });
      t2.t += H;
      if (k % 10 === 0 && t2.t < 30) t2.hist.push([t2.t, V(t2.sims[0], t2.goal, Kp), V(t2.sims[1], t2.goal, Kp)]);
    }
    if (fr++ % 4 === 0) refresh2();
    stage.draw();
  });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -0.75, 0.75, -0.75, 0.75); }
  base(s);
  const { Kp } = gains2();
  drawArm(s, droop(t2.goal, Kp), { color: RED, width: 3, alpha: 0.3, joints: false });
  drawArm(s, t2.goal, { color: GREEN, width: 3, alpha: 0.6, dash: [5, 4], joints: false });
  drawArm(s, [t2.sims[0][0], t2.sims[0][1]], { color: RED, width: 6, alpha: 0.85 });
  drawArm(s, [t2.sims[1][0], t2.sims[1][1]], { color: ORANGE, width: 6, alpha: 0.85 });
}

// ==========================================================================
// Tab 3: decoupling

const t3 = { q2: 0, e0: 10, wn: 10, fit: true, res: null, t: 0 };
function run3() {
  const qc = [0, rad(t3.q2)], x0 = [qc[0] - rad(t3.e0), qc[1] - rad(t3.e0), 0, 0];
  const hold = [qc, [0, 0], [0, 0]];
  const out = {};
  for (const kind of [1, 3]) {
    let x = [...x0];
    const ts = [], e1 = [], e2 = [], qs = [];
    for (let k = 0; k <= 1500; k++) {
      if (k % 5 === 0) { ts.push(k * H); e1.push(deg(qc[0] - x[0])); e2.push(deg(qc[1] - x[1])); qs.push([x[0], x[1]]); }
      x = rk4(x, control(kind, [x[0], x[1]], [x[2], x[3]], hold, t3.wn), ARM, H);
    }
    const settle = (e) => { let last = 0; e.forEach((v, i) => { if (Math.abs(v) > 0.02 * t3.e0) last = ts[i]; }); return last; };
    out[kind] = { ts, e1, e2, qs, s1: settle(e1), s2: settle(e2), os: Math.max(0, -Math.min(...e1)) };
  }
  t3.res = out; t3.qc = qc;
}
function refresh3() {
  const r = t3.res, M = massMatrix(t3.qc, ARM);
  panel.querySelector("#st3").innerHTML = statRows([
    ["shoulder inertia", `M<sub>11</sub> = ${num(M[0][0], 3)}`, `M<sub>22</sub> = ${num(M[1][1], 4)} kg·m²`],
    ["<span style=\"color:#d9822b\">PD + g</span> settles", `${num(r[1].s1, 3)} s / ${num(r[1].s2, 3)} s`, `overshoot ${num(r[1].os, 2)}°`],
    ["<span style=\"color:#2457d6\">computed τ</span> settles", `${num(r[3].s1, 3)} s / ${num(r[3].s2, 3)} s`, `overshoot ${num(r[3].os, 2)}°`],
  ]);
  const { ts } = r[1];
  chart(panel.querySelector("#ch3"), {
    xmin: 0, xmax: 1.5, ymin: -0.3 * t3.e0, ymax: 1.05 * t3.e0,
    series: [{ xs: [0, 1.5], ys: [0, 0], color: "#c4c9d0", width: 1 },
      { xs: ts, ys: r[1].e1, color: ORANGE, width: 1.6 }, { xs: ts, ys: r[1].e2, color: ORANGE, width: 1.2, dash: [4, 3] },
      { xs: ts, ys: r[3].e1, color: BLUE, width: 1.6 }, { xs: ts, ys: r[3].e2, color: BLUE, width: 1.2, dash: [4, 3] }],
    yticks: [[0, "0"], [t3.e0, `${t3.e0}°`]], title: "error: joint 1 solid, joint 2 dashed (settled = within 2 %)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n3");
  n.className = "note";
  n.innerHTML = `Move the elbow slider: PD + gravity's fixed torque gains meet a shoulder inertia from 0.33 (folded) to 0.75 kg·m² (stretched), so its response changes with the pose. Computed torque multiplies by M(q): both joints follow e₀(1 + ω<sub>n</sub>t)e<sup>−ω<sub>n</sub>t</sup> in every pose.`;
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Same error, any pose</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">q<sub>2</sub>: elbow angle of the pose · e<sub>0</sub>: starting error on both joints · ω<sub>n</sub>: computed torque's design frequency (PD gains scale with it)</p>
    <div id="sl3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3" style="height:140px"></canvas>
    <p class="note" id="n3"></p>`;
  const sl = panel.querySelector("#sl3");
  const upd = () => { run3(); refresh3(); t3.t = 0; };
  slider(sl, { label: "q<sub>2</sub>", min: -160, max: 160, step: 5, value: t3.q2, unit: "°", decimals: 0, onInput: (v) => { t3.q2 = v; upd(); } });
  slider(sl, { label: "e<sub>0</sub>", min: 2, max: 30, step: 1, value: t3.e0, unit: "°", decimals: 0, onInput: (v) => { t3.e0 = v; upd(); } });
  slider(sl, { label: "ω<sub>n</sub>", min: 4, max: 25, step: 0.5, value: t3.wn, unit: " rad/s", decimals: 1, onInput: (v) => { t3.wn = v; upd(); } });
  stage.handles = [];
  caption.innerHTML = "<b>Decoupling</b>: the arm starts with the same error on both joints and returns to the dashed pose, replayed in a loop: <span style=\"color:#d9822b\">PD + gravity</span> and <span style=\"color:#2457d6\">computed torque</span>.";
  hint.textContent = "Change the pose and the error";
  upd();
  startLoop((dt) => { t3.t = (t3.t + dt * 0.6) % 2.0; stage.draw(); });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -0.75, 0.75, -0.75, 0.75); }
  base(s);
  drawArm(s, t3.qc, { color: GREEN, width: 3, alpha: 0.6, dash: [5, 4], joints: false });
  const i = Math.min(t3.res[1].qs.length - 1, Math.floor(clamp(t3.t - 0.25, 0, 1.5) / (5 * H)));
  drawArm(s, t3.res[1].qs[i], { color: ORANGE, width: 6, alpha: 0.85 });
  drawArm(s, t3.res[3].qs[i], { color: BLUE, width: 6, alpha: 0.85 });
  s.text([-0.7, 0.68], `t = ${num(clamp(t3.t - 0.25, 0, 1.5), 2)} s`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Track", "Energy", "Decoupling"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#energy": 1, "#decoupling": 2 }[location.hash] ?? 0);
reportHeight();
