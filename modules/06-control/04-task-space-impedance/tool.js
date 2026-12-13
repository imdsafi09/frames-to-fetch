// Impedance Lab: Lesson 6.4
//   Tab 1  "Wall"   press the hand into a wall under impedance or admittance control: drag the set-point and the wall
//   Tab 2  "Push"   pull the hand with the mouse: a Jacobian-transpose spring, impedance with a chosen mass, or admittance
//   Tab 3  "Paths"  A → B under joint PD, a Jacobian-transpose spring and operational-space control, with Λ's ellipse

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 300, center: [0.3, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2e9d4a", ORANGE = "#d9822b", PURPLE = "#8b3fd1";
const G = 9.81, H = 0.001;
const ARM = { L: [0.4, 0.3], m: [3.0, 2.0], lc: [0.18, 0.14], Ic: [0.05, 0.02] };
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// ------------------------------------------------------------------ loop, view, charts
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
function chart(cv, { xmin, xmax, ymin, ymax, series, title = "", yticks = [], xlabel = "" }) {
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
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function logSlider(parent, label, lo, hi, value, unit, onValue) {
  const fmt = (v) => num(v, v < 0.1 ? 3 : v < 10 ? 2 : 0) + unit;
  const s = slider(parent, { label, min: Math.log10(lo), max: Math.log10(hi), step: 0.02, value: Math.log10(value), onInput: (lv) => { out.textContent = fmt(10 ** lv); onValue(10 ** lv); } });
  const out = s.el.querySelector("output");
  out.textContent = fmt(value);
  return s;
}

// ------------------------------------------------------------------ 2 × 2 algebra and the arm
const mv = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
const mtv = (M, v) => [M[0][0] * v[0] + M[1][0] * v[1], M[0][1] * v[0] + M[1][1] * v[1]];
const inv2 = (M) => { const d = M[0][0] * M[1][1] - M[0][1] * M[1][0]; return [[M[1][1] / d, -M[0][1] / d], [-M[1][0] / d, M[0][0] / d]]; };
const mm = (A, B) => [[A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]], [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]];
const add2 = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const sc = (a, k) => [a[0] * k, a[1] * k];

function massMatrix(q) {
  const a = ARM, c2 = Math.cos(q[1]);
  const m22 = a.Ic[1] + a.m[1] * a.lc[1] ** 2, m12 = m22 + a.m[1] * a.L[0] * a.lc[1] * c2;
  const m11 = a.Ic[0] + a.m[0] * a.lc[0] ** 2 + a.Ic[1] + a.m[1] * (a.L[0] ** 2 + a.lc[1] ** 2 + 2 * a.L[0] * a.lc[1] * c2);
  return [[m11, m12], [m12, m22]];
}
function cqd(q, qd) {
  const h = -ARM.m[1] * ARM.L[0] * ARM.lc[1] * Math.sin(q[1]);
  return [h * qd[1] * qd[0] + h * (qd[0] + qd[1]) * qd[1], -h * qd[0] * qd[0]];
}
function gravity(q) {
  const a = ARM, g2 = a.m[1] * a.lc[1] * G * Math.cos(q[0] + q[1]);
  return [(a.m[0] * a.lc[0] + a.m[1] * a.L[0]) * G * Math.cos(q[0]) + g2, g2];
}
const fk = (q) => [ARM.L[0] * Math.cos(q[0]) + ARM.L[1] * Math.cos(q[0] + q[1]), ARM.L[0] * Math.sin(q[0]) + ARM.L[1] * Math.sin(q[0] + q[1])];
const elbow = (q) => [ARM.L[0] * Math.cos(q[0]), ARM.L[0] * Math.sin(q[0])];
function jac(q) {
  const [L1, L2] = ARM.L, s1 = Math.sin(q[0]), c1 = Math.cos(q[0]), s12 = Math.sin(q[0] + q[1]), c12 = Math.cos(q[0] + q[1]);
  return [[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]];
}
function jdqd(q, qd) {
  const [L1, L2] = ARM.L, w1 = qd[0], w12 = qd[0] + qd[1];
  return [-L1 * w1 * w1 * Math.cos(q[0]) - L2 * w12 * w12 * Math.cos(q[0] + q[1]), -L1 * w1 * w1 * Math.sin(q[0]) - L2 * w12 * w12 * Math.sin(q[0] + q[1])];
}
function ik(p) {
  const [L1, L2] = ARM.L;
  const r = clamp(Math.hypot(p[0], p[1]), 0.105, 0.695), a = Math.atan2(p[1], p[0]);
  const c2 = clamp((r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1), q2 = Math.acos(c2);
  return [a - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2)), q2];
}
const clampReach = (p, lo = 0.12, hi = 0.67) => { const r = Math.hypot(p[0], p[1]), k = clamp(r, lo, hi) / (r || 1); return [p[0] * k, p[1] * k]; };
const taskMass = (q) => { const J = jac(q), Mi = inv2(massMatrix(q)); return inv2(mm(mm(J, Mi), [[J[0][0], J[1][0]], [J[0][1], J[1][1]]])); };

/** Joint torques that give the hand acceleration a (operational space). */
function osTorque(q, qd, a) {
  const qdd = mv(inv2(jac(q)), add2(a, jdqd(q, qd), -1));
  return add2(add2(mv(massMatrix(q), qdd), cqd(q, qd)), gravity(q));
}
/** One RK4 step with joint torques tau and a hand force function fext(q, qd). */
function step(x, tau, fext, h = H) {
  const f = (s) => {
    const q = [s[0], s[1]], qd = [s[2], s[3]];
    const r = add2(add2(tau, mtv(jac(q), fext(q, qd))), add2(cqd(q, qd), gravity(q)), -1);
    const qdd = mv(inv2(massMatrix(q)), r);
    return [s[2], s[3], qdd[0], qdd[1]];
  };
  const k1 = f(x), k2 = f(x.map((v, i) => v + (h / 2) * k1[i])), k3 = f(x.map((v, i) => v + (h / 2) * k2[i])), k4 = f(x.map((v, i) => v + h * k3[i]));
  return x.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}
const handOf = (x) => fk([x[0], x[1]]);
const handVel = (x) => mv(jac([x[0], x[1]]), [x[2], x[3]]);

function drawArm(s, q, { color = "#1b1f24", width = 7, alpha = 1 } = {}) {
  const e = elbow(q), h = fk(q);
  s.line([0, 0], e, { color, width, alpha });
  s.line(e, h, { color, width: width * 0.8, alpha });
  s.dot([0, 0], { r: 6, color: "#fff", stroke: INK2 });
  s.dot(e, { r: 5, color: "#fff", stroke: INK2 });
  s.dot(h, { r: 5, color, stroke: "#fff" });
}
function base(s) {
  s.grid({ minor: 0.05, major: 0.25 });
  s.poly([[-0.05, -0.03], [0.05, -0.03], [0.035, 0.02], [-0.035, 0.02]], { stroke: INK2, fill: "#d8dce2", width: 1 });
}
/** An ellipse for a symmetric 2 × 2 matrix S: semi-axes k·eigenvalue along each eigenvector. */
function ellipse(s, c, S, k, opts) {
  const a = S[0][0], b = S[0][1], d = S[1][1];
  const tr = (a + d) / 2, det = Math.sqrt(((a - d) / 2) ** 2 + b * b);
  const l1 = tr + det, l2 = tr - det, ang = 0.5 * Math.atan2(2 * b, a - d);
  const pts = [];
  for (let i = 0; i <= 48; i++) {
    const t = (2 * Math.PI * i) / 48, u = k * l1 * Math.cos(t), v = k * l2 * Math.sin(t);
    pts.push([c[0] + u * Math.cos(ang) - v * Math.sin(ang), c[1] + u * Math.sin(ang) + v * Math.cos(ang)]);
  }
  s.poly(pts, { closed: true, ...opts });
  return { l1, l2, ang };
}

// ==========================================================================
// Tab 1: wall

const t1 = { mode: 0, K: 300, kw: 5000, Ma: 1.0, wallX: 0.5, sp: [0.55, 0.0], fit: true, x: null, t: 0, hist: [], adm: null, f: [0, 0] };
function reset1() {
  const q = ik([0.42, 0.0]);
  t1.x = [q[0], q[1], 0, 0];
  t1.adm = [[0.42, 0.0], [0, 0]];
  t1.hist = [];
}
const wallF = (q, qd) => {
  const p = fk(q), v = mv(jac(q), qd), d = p[0] - t1.wallX;
  return d <= 0 ? [0, 0] : [-Math.max(0, t1.kw * d + 20 * v[0]), 0];
};
function ctrl1(q, qd, fm) {
  if (t1.mode === 0) {
    const D = 2 * Math.sqrt(t1.K * 1.0), e = add2(t1.sp, fk(q), -1), v = mv(jac(q), qd);
    return add2(mtv(jac(q), [t1.K * e[0] - D * v[0], t1.K * e[1] - D * v[1]]), gravity(q));
  }
  const Da = 2 * Math.sqrt(t1.Ma * t1.K);
  const [xc, vc] = t1.adm;
  const acc = [0, 1].map((i) => (fm[i] - Da * vc[i] - t1.K * (xc[i] - t1.sp[i])) / t1.Ma);
  const vn = add2(vc, sc(acc, H)), xn = add2(xc, sc(vn, H));
  t1.adm = [clampReach(xn, 0.12, 0.69), vn];
  const v = mv(jac(q), qd);
  return osTorque(q, qd, [0, 1].map((i) => 60 * (vn[i] - v[i]) + 900 * (t1.adm[0][i] - fk(q)[i])));
}
function predicted1() {
  const d = t1.sp[0] - t1.wallX;
  if (d <= 0) return 0;
  return (t1.K * t1.kw) / (t1.K + t1.kw) * d;
}
function refresh1() {
  const H_ = t1.hist, last = H_.filter((h) => h[0] > t1.t - 0.5).map((h) => h[1]);
  const mean = last.reduce((a, b) => a + b, 0) / Math.max(1, last.length);
  const sd = Math.sqrt(last.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, last.length));
  const chatter = sd > 0.15 * Math.abs(mean) + 0.3;
  const p = handOf(t1.x);
  panel.querySelector("#st1").innerHTML = statRows([
    ["contact force", `<span class="${chatter ? "bad" : ""}">${num(-t1.f[0], 2)} N</span>`, chatter ? "chattering" : "steady"],
    [t1.mode === 0 ? "series springs" : "virtual spring", t1.mode === 0 ? `${num(predicted1(), 2)} N predicted` : `${num(t1.K * Math.max(0, t1.sp[0] - t1.wallX), 2)} N asked`, t1.mode === 0 ? "K k<sub>w</sub> d / (K + k<sub>w</sub>)" : "K<sub>a</sub> d"],
    ["penetration", `${num(Math.max(0, 1000 * (p[0] - t1.wallX)), 2)} mm`, `set-point ${num(1000 * (t1.sp[0] - t1.wallX), 0)} mm past`],
  ]);
  const t0 = Math.max(0, t1.t - 4), ts = H_.map((h) => h[0]);
  const top = Math.max(5, ...H_.map((h) => h[1])) * 1.1;
  chart(panel.querySelector("#ch1"), {
    xmin: t0, xmax: t0 + 4, ymin: -0.05 * top, ymax: top,
    series: [{ xs: [t0, t0 + 4], ys: [predicted1(), predicted1()], color: GREY, width: 1, dash: [4, 3] }, { xs: ts, ys: H_.map((h) => h[1]), color: t1.mode ? PURPLE : BLUE, width: 1.4 }],
    yticks: [[0, "0"], [Math.round(top / 1.1), `${Math.round(top / 1.1)} N`]], title: "contact force (dashed: series-spring prediction)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n1");
  n.className = chatter ? "note warn" : "note";
  n.innerHTML = t1.mode === 0
    ? "<b>Impedance</b>: the hand is a spring K pulled towards the green set-point. Behind the wall it presses with about K × (how far past), whatever the wall's stiffness: the soft spring sets the force."
    : chatter
      ? "<b>Admittance is chattering.</b> The stiff wall turns tiny motions into big forces, and the light virtual mass turns big forces into big motions. Raise M<sub>a</sub> or soften the wall."
      : "<b>Admittance</b>: the measured force drives a virtual mass–spring–damper (M<sub>a</sub>, K<sub>a</sub> = K) and a stiff position loop follows it. Try a light M<sub>a</sub> on a stiff wall.";
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Press on a wall</h2>
    <div class="btn-row" id="seg1"></div>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">K: controller stiffness (N/m) · k<sub>w</sub>: wall stiffness · M<sub>a</sub>: admittance's virtual mass (admittance only)</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1" style="height:130px"></canvas>
    <p class="note" id="n1"></p>`;
  segmented(panel.querySelector("#seg1"), ["Impedance", "Admittance"], t1.mode, (i) => { t1.mode = i; reset1(); refresh1(); });
  const sl = panel.querySelector("#sl1");
  logSlider(sl, "K", 30, 3000, t1.K, "", (v) => { t1.K = v; });
  logSlider(sl, "k<sub>w</sub>", 500, 100000, t1.kw, "", (v) => { t1.kw = v; });
  logSlider(sl, "M<sub>a</sub>", 0.02, 10, t1.Ma, " kg", (v) => { t1.Ma = v; });
  const b1 = panel.querySelector("#b1");
  button(b1, "Soft wall", () => { t1.kw = 2000; buildTab1(); });
  button(b1, "Stiff wall", () => { t1.kw = 50000; buildTab1(); });
  button(b1, "Start over", () => { reset1(); }, { primary: true });
  stage.handles = [];
  stage.addHandle({ get: () => t1.sp, set: (p) => { t1.sp = clampReach(p); }, color: GREEN, radius: 10 });
  stage.addHandle({ get: () => [t1.wallX, 0.3], set: (p) => { t1.wallX = clamp(p[0], 0.25, 0.68); }, color: "#8a7a62", radius: 10 });
  caption.innerHTML = "<b>Wall</b>: drag the green set-point past the wall, or drag the wall (brown handle). The hand stops at the surface and presses.";
  hint.textContent = "Drag the set-point · drag the wall";
  if (!t1.x) reset1();
  refresh1();
  let fr = 0;
  startLoop((dt) => {
    for (let k = 0; k < Math.round(dt / H); k++) {
      const q = [t1.x[0], t1.x[1]], qd = [t1.x[2], t1.x[3]];
      const fm = wallF(q, qd);
      const tau = ctrl1(q, qd, fm);
      t1.x = step(t1.x, tau, wallF);
      t1.t += H;
      t1.f = fm;
      if (!t1.x.every(Number.isFinite) || Math.abs(t1.x[2]) + Math.abs(t1.x[3]) > 300) { reset1(); break; }
      if (k % 5 === 0) t1.hist.push([t1.t, -fm[0]]);
    }
    while (t1.hist.length && t1.hist[0][0] < t1.t - 4) t1.hist.shift();
    if (fr++ % 4 === 0) refresh1();
    stage.draw();
  });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -0.15, 0.8, -0.45, 0.45); }
  base(s);
  s.poly([[t1.wallX, -0.5], [t1.wallX + 0.4, -0.5], [t1.wallX + 0.4, 0.5], [t1.wallX, 0.5]], { stroke: "#8a7a62", fill: "rgba(176,141,110,0.25)", width: 2 });
  s.line(handOf(t1.x), t1.sp, { color: GREEN, width: 1.5, dash: [3, 3] });
  if (t1.mode === 1) s.dot(t1.adm[0], { r: 4, color: PURPLE });
  drawArm(s, [t1.x[0], t1.x[1]]);
  s.dot(t1.sp, { r: 7, color: GREEN, stroke: "#fff" });
  if (Math.abs(t1.f[0]) > 0.05) { const p = handOf(t1.x); s.arrow(p, [p[0] + clamp(t1.f[0] * 0.004, -0.25, 0), p[1]], { color: RED, width: 3, head: 8 }); }
}

// ==========================================================================
// Tab 2: push

const t2 = { mode: 0, kx: 300, ky: 100, ang: 0, Md: 1, home: [0.45, 0.0], fit: true, x: null, adm: null, grab: null, trail: [], f: [0, 0] };
function reset2() { const q = ik(t2.home); t2.x = [q[0], q[1], 0, 0]; t2.adm = [[...t2.home], [0, 0]]; t2.trail = []; }
function Kmat() {
  const c = Math.cos((t2.ang * Math.PI) / 180), s_ = Math.sin((t2.ang * Math.PI) / 180), R = [[c, -s_], [s_, c]];
  return mm(mm(R, [[t2.kx, 0], [0, t2.ky]]), [[c, s_], [-s_, c]]);
}
const pushF = (q) => {
  if (!t2.grab) return [0, 0];
  const p = fk(q), f = sc(add2(t2.grab, p, -1), 400), m = Math.hypot(f[0], f[1]);
  return m > 30 ? sc(f, 30 / m) : f;
};
function ctrl2(q, qd, fm) {
  const K = Kmat(), J = jac(q), p = fk(q), v = mv(J, qd), e = add2(p, t2.home, -1);
  const D = [[2 * Math.sqrt(t2.kx * t2.Md), 0], [0, 2 * Math.sqrt(t2.ky * t2.Md)]];
  const c = Math.cos((t2.ang * Math.PI) / 180), s_ = Math.sin((t2.ang * Math.PI) / 180), R = [[c, -s_], [s_, c]];
  const Dw = mm(mm(R, D), [[c, s_], [-s_, c]]);
  if (t2.mode === 0) {
    const Dj = [[2 * Math.sqrt(t2.kx * 1.0), 0], [0, 2 * Math.sqrt(t2.ky * 1.0)]], Djw = mm(mm(R, Dj), [[c, s_], [-s_, c]]);
    const f = add2(sc(mv(K, e), -1), mv(Djw, v), -1);
    return add2(mtv(J, f), gravity(q));
  }
  if (t2.mode === 1) {
    const a = mv(inv2([[t2.Md, 0], [0, t2.Md]]), add2(add2(fm, mv(Dw, v), -1), mv(K, e), -1));
    return add2(osTorque(q, qd, a), mtv(J, fm), -1);
  }
  const [xc, vc] = t2.adm;
  const acc = sc(add2(add2(fm, mv(Dw, vc), -1), mv(K, add2(xc, t2.home, -1)), -1), 1 / t2.Md);
  const vn = add2(vc, sc(acc, H)), xn = clampReach(add2(xc, sc(vn, H)), 0.12, 0.69);
  t2.adm = [xn, vn];
  return osTorque(q, qd, [0, 1].map((i) => 60 * (vn[i] - v[i]) + 900 * (xn[i] - p[i])));
}
function refresh2() {
  const p = handOf(t2.x), d = add2(p, t2.home, -1), K = Kmat();
  const want = mv(inv2(K), t2.f);
  panel.querySelector("#st2").innerHTML = statRows([
    ["your pull", `${num(Math.hypot(t2.f[0], t2.f[1]), 1)} N`, t2.grab ? "pulling" : "let go"],
    ["hand moved", `(${num(1000 * d[0], 1)}, ${num(1000 * d[1], 1)}) mm`, ""],
    ["static K⁻¹f", `(${num(1000 * want[0], 1)}, ${num(1000 * want[1], 1)}) mm`, "where a still hand would sit"],
  ]);
  const n = panel.querySelector("#n2");
  n.className = "note";
  n.innerHTML = [
    "<b>Jacobian-transpose spring</b>: stiffness K at the hand, but the hand keeps its own lopsided mass Λ, so a pull in one direction can make it swing in another.",
    "<b>Impedance with a force sensor</b>: the hand answers your pull like a mass M<sub>d</sub> on the springs you set, the same in every direction. Make M<sub>d</sub> small and it feels light.",
    "<b>Admittance</b>: your measured force drives a virtual mass M<sub>d</sub> on springs K, and a stiff position loop follows it. Set K low to guide the arm freely.",
  ][t2.mode];
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Pull the hand</h2>
    <div class="btn-row" id="seg2"></div>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">k<sub>1</sub>, k<sub>2</sub>: stiffness along and across the direction φ (N/m) · M<sub>d</sub>: apparent (virtual) mass, for impedance and admittance</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#seg2"), ["Jᵀ spring", "Impedance", "Admittance"], t2.mode, (i) => { t2.mode = i; reset2(); });
  const sl = panel.querySelector("#sl2");
  logSlider(sl, "k<sub>1</sub>", 5, 2000, t2.kx, "", (v) => { t2.kx = v; });
  logSlider(sl, "k<sub>2</sub>", 5, 2000, t2.ky, "", (v) => { t2.ky = v; });
  slider(sl, { label: "φ", min: -90, max: 90, step: 5, value: t2.ang, unit: "°", decimals: 0, onInput: (v) => { t2.ang = v; } });
  logSlider(sl, "M<sub>d</sub>", 0.1, 10, t2.Md, " kg", (v) => { t2.Md = v; });
  button(panel.querySelector("#b2"), "Reset", reset2, { primary: true });
  stage.handles = [];
  stage.addHandle({
    get: () => t2.grab || handOf(t2.x),
    set: (p) => { t2.grab = clampReach(p, 0.05, 0.9); t2.grabT = performance.now(); },
    color: RED, radius: 12,
  });
  caption.innerHTML = "<b>Push</b>: grab the hand (red) and pull: your mouse is tied to it by a spring (up to 30 N). The ellipse shows how far it gives per newton in each direction (K⁻¹).";
  hint.textContent = "Drag the hand and let go";
  if (!t2.x) reset2();
  refresh2();
  let fr = 0;
  startLoop((dt) => {
    if (t2.grab && performance.now() - t2.grabT > 150) t2.grab = null;
    for (let k = 0; k < Math.round(dt / H); k++) {
      const q = [t2.x[0], t2.x[1]], qd = [t2.x[2], t2.x[3]];
      const fm = pushF(q);
      t2.x = step(t2.x, ctrl2(q, qd, fm), pushF);
      t2.f = fm;
      if (!t2.x.every(Number.isFinite) || Math.abs(t2.x[2]) + Math.abs(t2.x[3]) > 300) { reset2(); break; }
      if (k % 10 === 0) { t2.trail.push(handOf(t2.x)); if (t2.trail.length > 300) t2.trail.shift(); }
    }
    if (fr++ % 4 === 0) refresh2();
    stage.draw();
  });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -0.15, 0.8, -0.45, 0.45); }
  base(s);
  ellipse(s, t2.home, inv2(Kmat()), 4, { stroke: GREEN, fill: "rgba(46,157,74,0.08)", width: 1.5 });
  s.text([t2.home[0], t2.home[1] - 0.012], "home", { color: GREEN, font: "10px system-ui", align: "center", baseline: "top" });
  if (t2.trail.length > 1) s.poly(t2.trail, { stroke: GREY, width: 1, closed: false });
  drawArm(s, [t2.x[0], t2.x[1]], { color: ["#1b1f24", BLUE, PURPLE][t2.mode] });
  s.dot(t2.home, { r: 3, color: GREEN });
  if (t2.grab) {
    const p = handOf(t2.x);
    s.line(p, t2.grab, { color: RED, width: 1.5, dash: [3, 3] });
    s.arrow(p, add2(p, sc(t2.f, 0.006)), { color: RED, width: 3, head: 8 });
  }
}

// ==========================================================================
// Tab 3: paths

const t3 = { A: [0.3, -0.25], B: [0.45, 0.2], fit: true, res: null, t: 0, show: [true, true, true] };
const NAMES3 = ["joint PD + gravity", "Jᵀ spring, K = 300 N/m", "operational space"];
const COL3 = [ORANGE, GREEN, BLUE];
function run3() {
  const qa = ik(t3.A), qb = ik(t3.B), B = t3.B;
  const ctrls = [
    (q, qd) => [60 * (qb[0] - q[0]) - 8 * qd[0] + gravity(q)[0], 15 * (qb[1] - q[1]) - 1.5 * qd[1] + gravity(q)[1]],
    (q, qd) => { const e = add2(B, fk(q), -1), v = mv(jac(q), qd); return add2(mtv(jac(q), [300 * e[0] - 30 * v[0], 300 * e[1] - 30 * v[1]]), gravity(q)); },
    (q, qd) => { const e = add2(B, fk(q), -1), v = mv(jac(q), qd); return osTorque(q, qd, [100 * e[0] - 20 * v[0], 100 * e[1] - 20 * v[1]]); },
  ];
  const d = add2(t3.B, t3.A, -1), nrm = Math.hypot(d[0], d[1]), n = [-d[1] / nrm, d[0] / nrm];
  t3.res = ctrls.map((c) => {
    let x = [qa[0], qa[1], 0, 0];
    const qs = [], ps = [];
    let dev = 0, peak = 0;
    for (let k = 0; k <= 2500; k++) {
      const q = [x[0], x[1]], qd = [x[2], x[3]];
      const tau = c(q, qd);
      peak = Math.max(peak, Math.abs(tau[0]), Math.abs(tau[1]));
      if (k % 10 === 0) { qs.push(q); ps.push(fk(q)); }
      const p = fk(q);
      dev = Math.max(dev, Math.abs((p[0] - t3.A[0]) * n[0] + (p[1] - t3.A[1]) * n[1]));
      x = step(x, tau, () => [0, 0]);
      if (!x.every(Number.isFinite)) break;
    }
    return { qs, ps, dev, peak };
  });
}
function refresh3() {
  panel.querySelector("#st3").innerHTML = statRows([
    ["", "off the line", "peak torque"],
    ...t3.res.map((r, i) => [`<span style="color:${COL3[i]}">${NAMES3[i]}</span>`, `${num(1000 * r.dev, 1)} mm`, `${num(r.peak, 1)} N·m`]),
  ]);
  const L = taskMass(ik(t3.B)), a = L[0][0], b = L[0][1], d = L[1][1];
  const tr = (a + d) / 2, det = Math.sqrt(((a - d) / 2) ** 2 + b * b);
  const n = panel.querySelector("#n3");
  n.className = "note";
  n.innerHTML = `The purple ellipses are the hand's mass Λ = (J M⁻¹ Jᵀ)⁻¹: long where the hand is heavy. At B it weighs ${num(tr - det, 2)} kg one way and ${num(tr + det, 2)} kg the other. The Jᵀ spring pulls equally in all directions, so the light way moves first and the path bends; operational-space control multiplies by Λ and goes straight. Drag A or B towards full reach (0.7 m) and watch the ellipse stretch.`;
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>From A to B</h2>
    <div id="st3"></div>
    <p class="note" id="n3"></p>`;
  stage.handles = [];
  const upd = () => { run3(); refresh3(); t3.t = 0; };
  stage.addHandle({ get: () => t3.A, set: (p) => { t3.A = clampReach(p, 0.15, 0.68); upd(); }, color: INK2, radius: 10 });
  stage.addHandle({ get: () => t3.B, set: (p) => { t3.B = clampReach(p, 0.15, 0.68); upd(); }, color: INK2, radius: 10 });
  caption.innerHTML = `<b>Paths</b>: the hand from A to B under <span style="color:${ORANGE}">joint PD + gravity</span>, a <span style="color:${GREEN}">Jacobian-transpose spring</span> and <span style="color:${BLUE}">operational-space control</span>, replayed in a loop.`;
  hint.textContent = "Drag A and B";
  upd();
  startLoop((dt) => { t3.t = (t3.t + dt * 0.7) % 2.2; stage.draw(); });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -0.15, 0.8, -0.45, 0.45); }
  base(s);
  s.dot([0, 0], { r: 0.7 * s.scale, color: "rgba(0,0,0,0.025)" });
  s.line(t3.A, t3.B, { color: GREY, width: 1, dash: [5, 4] });
  [0, 0.5, 1].forEach((f) => {
    const p = add2(t3.A, add2(t3.B, t3.A, -1), f);
    ellipse(s, p, taskMass(ik(p)), 0.02, { stroke: PURPLE, fill: "rgba(139,63,209,0.06)", width: 1.2 });
  });
  t3.res.forEach((r, i) => s.poly(r.ps, { stroke: COL3[i], width: 1.6, closed: false }));
  const k = Math.min(t3.res[0].qs.length - 1, Math.floor(clamp(t3.t - 0.2, 0, 2.5) / 0.01));
  t3.res.forEach((r, i) => drawArm(s, r.qs[Math.min(k, r.qs.length - 1)], { color: COL3[i], width: 5, alpha: 0.75 }));
  s.text(t3.A, "A", { color: INK2, font: "600 13px system-ui", offset: [10, 10] });
  s.text(t3.B, "B", { color: INK2, font: "600 13px system-ui", offset: [10, -10] });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Wall", "Push", "Paths"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#push": 1, "#paths": 2 }[location.hash] ?? 0);
reportHeight();
