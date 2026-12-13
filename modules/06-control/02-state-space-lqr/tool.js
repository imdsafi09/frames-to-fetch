// LQR Lab: Lesson 6.2
//   Tab 1  "Balance"    a live, nonlinear cart-pole under LQR: tune Q and R, limit the force, push it or drag the pole
//   Tab 2  "Poles"      open-loop and closed-loop poles, the LQR locus as R sweeps, against pole placement at any speed
//   Tab 3  "Stability"  any 2 × 2 linear system as a phase portrait, with its eigenvalues, eigenvectors and type

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 100, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2e9d4a", ORANGE = "#d9822b", PURPLE = "#8b3fd1";
const G = 9.81, M = 1.0, MP = 0.2, L = 0.5, BF = 0.1;
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const deg = (d) => (d * Math.PI) / 180;
const todeg = (r) => (r * 180) / Math.PI;

// ------------------------------------------------------------------ animation loop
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
      if (!Number.isFinite(ys[i])) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

// ------------------------------------------------------------------ small linear algebra
const zeros = (r, c) => Array.from({ length: r }, () => Array(c).fill(0));
const eye = (n) => zeros(n, n).map((row, i) => row.map((_, j) => (i === j ? 1 : 0)));
const mul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const add = (A, B, b = 1) => A.map((r, i) => r.map((a, j) => a + b * B[i][j]));
const scale = (A, s) => A.map((r) => r.map((a) => a * s));
/** Solve A X = B (B a matrix) by Gaussian elimination with partial pivoting. */
function solve(A, B) {
  const n = A.length, m = B[0].length;
  const a = A.map((r, i) => [...r, ...B[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = a[r][c] / a[c][c];
      if (f !== 0) for (let k = c; k < n + m; k++) a[r][k] -= f * a[c][k];
    }
  }
  return a.map((r, i) => r.slice(n).map((v) => v / a[i][i]));
}
/** Eigenvalues of a small real matrix: Faddeev–LeVerrier characteristic polynomial, then Durand–Kerner. */
function eig(A) {
  const n = A.length;
  const c = Array(n + 1).fill(0); c[n] = 1;
  let Mk = zeros(n, n);
  for (let k = 1; k <= n; k++) {
    Mk = add(mul(A, Mk), scale(eye(n), c[n - k + 1]));
    const AM = mul(A, Mk);
    c[n - k] = -AM.reduce((s, r, i) => s + r[i], 0) / k;
  }
  const cm = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
  const cdiv = (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; };
  const p = (z) => { let r = [c[n], 0]; for (let k = n - 1; k >= 0; k--) r = [cm(r, z)[0] + c[k], cm(r, z)[1]]; return r; };
  const R = 1 + Math.max(...c.slice(0, n).map(Math.abs));
  let zs = Array.from({ length: n }, (_, i) => [R * 0.6 * Math.cos(0.4 + (2 * Math.PI * i) / n), R * 0.6 * Math.sin(0.4 + (2 * Math.PI * i) / n)]);
  for (let it = 0; it < 800; it++) {
    let move = 0;
    zs = zs.map((z, i) => {
      let den = [1, 0];
      zs.forEach((w, j) => { if (j !== i) den = cm(den, [z[0] - w[0], z[1] - w[1]]); });
      const q = cdiv(p(z), den);
      move += Math.hypot(q[0], q[1]);
      return [z[0] - q[0], z[1] - q[1]];
    });
    if (move < 1e-13 * R) break;
  }
  return zs.map((z) => (Math.abs(z[1]) < 1e-7 * R ? [z[0], 0] : z));
}

// ------------------------------------------------------------------ the cart-pole and its controllers
const A0 = [[0, 1, 0, 0], [0, -BF / M, (-MP * G) / M, 0], [0, 0, 0, 1], [0, BF / (M * L), ((M + MP) * G) / (M * L), 0]];
const B0 = [[0], [1 / M], [0], [-1 / (M * L)]];

function f(s, u) {
  const [, xd, th, thd] = s;
  const c = Math.cos(th), sn = Math.sin(th);
  const r1 = u - BF * xd + MP * L * thd * thd * sn, r2 = MP * G * L * sn;
  const det = (M + MP) * MP * L * L - (MP * L * c) ** 2;
  return [xd, (MP * L * L * r1 - MP * L * c * r2) / det, thd, ((M + MP) * r2 - MP * L * c * r1) / det];
}
function rk4(s, u, h) {
  const k1 = f(s, u), k2 = f(s.map((v, i) => v + (h / 2) * k1[i]), u);
  const k3 = f(s.map((v, i) => v + (h / 2) * k2[i]), u), k4 = f(s.map((v, i) => v + h * k3[i]), u);
  return s.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}

function ctrb(A, B) {
  const blocks = [B];
  for (let k = 1; k < A.length; k++) blocks.push(mul(A, blocks[k - 1]));
  return A.map((_, i) => blocks.map((b) => b[i][0]));
}
/** Ackermann's formula: K (1 × n) placing the poles of A − B K at the given real poles. */
function acker(A, B, poles) {
  const n = A.length;
  let coef = [1];
  for (const p of poles) coef = [...coef, 0].map((c, i) => c - p * (i > 0 ? coef[i - 1] : 0));
  let phi = zeros(n, n);
  for (const c of coef) phi = add(mul(phi, A), scale(eye(n), c));
  const e = [Array(n).fill(0)]; e[0][n - 1] = 1;
  return mul(e, solve(ctrb(A, B), phi));
}
/** Solve Aᵀ P + P A + Qb = 0 (Lyapunov) through the Kronecker form. */
function lyap(A, Qb) {
  const n = A.length, N = n * n;
  const Kr = zeros(N, N), rhs = zeros(N, 1);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const r = i * n + j;
    rhs[r][0] = -Qb[i][j];
    for (let k = 0; k < n; k++) { Kr[r][k * n + j] += A[k][i]; Kr[r][i * n + k] += A[k][j]; }
  }
  const v = solve(Kr, rhs);
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => v[i * n + j][0]));
}
/** Continuous LQR by Newton–Kleinman: start from a stabilising gain, alternate Lyapunov solves and gain updates. */
function lqr(A, B, Q, R, K0 = null) {
  let K = K0 || acker(A, B, [-1, -1.5, -2, -2.5]);
  let P = null;
  for (let it = 0; it < 40; it++) {
    const Acl = add(A, mul(B, K), -1);
    P = lyap(Acl, add(Q, scale(mul(tr(K), K), R)));
    const Kn = scale(mul(tr(B), P), 1 / R);
    const d = Math.max(...Kn[0].map((v, i) => Math.abs(v - K[0][i])));
    K = Kn;
    if (d < 1e-10 * (1 + Math.max(...K[0].map(Math.abs)))) break;
  }
  return { K, P };
}
const Qmat = (qx, qth) => [[qx, 0, 0, 0], [0, 0, 0, 0], [0, 0, qth, 0], [0, 0, 0, 0]];
/** A slider that moves in log10 steps but shows (and reports) the real value. */
function logSlider(parent, label, lo, hi, value, onValue) {
  const fmt = (v) => num(v, v < 0.1 ? 3 : v < 10 ? 2 : 0);
  const s = slider(parent, { label, min: Math.log10(lo), max: Math.log10(hi), step: 0.05, value: Math.log10(value), onInput: (lv) => { out.textContent = fmt(10 ** lv); onValue(10 ** lv); } });
  const out = s.el.querySelector("output");
  out.textContent = fmt(value);
  return s;
}
const fmtK = (K) => K[0].map((v) => num(v, 1)).join(", ");
const fmtPole = (p) => `${num(p[0], 2)}${Math.abs(p[1]) > 1e-6 ? ` ± ${num(Math.abs(p[1]), 2)}j` : ""}`;
const uniqPoles = (P) => P.filter((p) => p[1] >= -1e-9).sort((a, b) => b[0] - a[0]);

/** Simulate the nonlinear cart-pole from a tilt under u = −K s (clipped). */
function response(K, tilt, { T = 6, h = 0.005, umax = Infinity } = {}) {
  let s = [0, 0, tilt, 0];
  const ts = [], th = [], xs = [], us = [];
  let fell = false;
  for (let k = 0; k <= T / h; k++) {
    const u = clamp(-K[0].reduce((a, kk, i) => a + kk * s[i], 0), -umax, umax);
    ts.push(k * h); th.push(s[2]); xs.push(s[0]); us.push(u);
    s = rk4(s, u, h);
    if (Math.abs(s[2]) > Math.PI / 2 || !Number.isFinite(s[2])) { fell = true; break; }
  }
  return { ts, th, xs, us, fell, peak: Math.max(...us.map(Math.abs)), travel: Math.max(...xs) - Math.min(...xs) };
}

// ------------------------------------------------------------------ drawing the cart-pole
const DRAW_L = 0.9; // drawn pole length (the mass sits at its end)
function drawCartPole(s, st, u, { umax = Infinity, fallen = false } = {}) {
  const [x, , th] = st;
  s.line([-50, -0.1], [50, -0.1], { color: "#8a7a62", width: 2 });
  for (let k = -3; k <= 3; k++) s.text([k, -0.22], `${k} m`, { color: GREY, font: "10px system-ui", align: "center" });
  const cw = 0.36, ch = 0.16, pivot = [x, ch - 0.1];
  s.poly([[x - cw / 2, -0.1], [x + cw / 2, -0.1], [x + cw / 2, ch - 0.1], [x - cw / 2, ch - 0.1]], { stroke: "#1b4fb8", fill: "#a9c1ef", width: 1.5 });
  s.dot([x - cw / 3, -0.1], { r: 4, color: INK2 }); s.dot([x + cw / 3, -0.1], { r: 4, color: INK2 });
  const tip = [pivot[0] + DRAW_L * Math.sin(th), pivot[1] + DRAW_L * Math.cos(th)];
  s.line(pivot, [pivot[0], pivot[1] + DRAW_L * 1.05], { color: "#c4c9d0", width: 1, dash: [4, 4] });
  s.line(pivot, tip, { color: fallen ? RED : "#1b1f24", width: 4 });
  s.dot(tip, { r: 10, color: fallen ? RED : "#d1242f", stroke: "#fff" });
  s.dot(pivot, { r: 4, color: "#fff", stroke: INK2 });
  if (Math.abs(u) > 0.05) {
    const sat = Math.abs(u) >= umax - 1e-9;
    const len = clamp(0.03 * u, -1.2, 1.2), y = ch / 2 - 0.1, start = u > 0 ? x - cw / 2 - Math.abs(len) - 0.03 : x + cw / 2 + Math.abs(len) + 0.03;
    s.arrow([start, y], [start + len, y], { color: sat ? RED : ORANGE, width: 3, head: 9 });
  }
  return tip;
}

// ==========================================================================
// Tab 1: balance

const t1 = { qx: 1, qth: 10, R: 0.1, umax: 20, s: [0, 0, deg(10), 0], t: 0, hist: [], K: null, fit: true, fallenAt: null, dragT: -1, play: true };

function design1() { t1.K = lqr(A0, B0, Qmat(t1.qx, t1.qth), t1.R).K; }
const u1 = () => clamp(-t1.K[0].reduce((a, k, i) => a + k * t1.s[i], 0), -t1.umax, t1.umax);

function refresh1() {
  const cl = eig(add(A0, mul(B0, t1.K), -1));
  const rows = [
    ["gains K", fmtK(t1.K), "(x, ẋ, θ, θ̇)"],
    ["closed-loop poles", uniqPoles(cl).map(fmtPole).join(", "), ""],
    ["now", `θ = ${num(todeg(t1.s[2]), 1)}°`, `x = ${num(t1.s[0], 2)} m`],
    ["force", `<span class="${Math.abs(u1()) >= t1.umax - 1e-9 ? "bad" : ""}">${num(u1(), 1)} N</span>`, `limit ±${num(t1.umax, 0)} N`],
  ].map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("");
  panel.querySelector("#st1").innerHTML = `<div class="stats">${rows}</div>`;
  const H = t1.hist, t0 = Math.max(0, t1.t - 10);
  const ts = H.map((h) => h[0]);
  chart(panel.querySelector("#ch1"), {
    xmin: t0, xmax: t0 + 10, ymin: -30, ymax: 30,
    series: [{ xs: [t0, t0 + 10], ys: [0, 0], color: "#c4c9d0", width: 1 }, { xs: ts, ys: H.map((h) => todeg(h[1])), color: RED, width: 1.4 }, { xs: ts, ys: H.map((h) => 20 * h[2]), color: BLUE, width: 1.4 }],
    yticks: [[-30, "−30"], [0, "0"], [30, "30"]], title: "pole angle (°, red) · cart position (×20 m, blue)",
  });
  const U = Math.min(t1.umax, 60) * 1.1;
  chart(panel.querySelector("#ch1b"), {
    xmin: t0, xmax: t0 + 10, ymin: -U, ymax: U,
    series: [{ xs: [t0, t0 + 10], ys: [t1.umax, t1.umax], color: RED, width: 1, dash: [4, 3] }, { xs: [t0, t0 + 10], ys: [-t1.umax, -t1.umax], color: RED, width: 1, dash: [4, 3] }, { xs: ts, ys: H.map((h) => h[3]), color: ORANGE, width: 1.3 }],
    yticks: [[-Math.round(U / 1.1), `−${Math.round(U / 1.1)}`], [0, "0"], [Math.round(U / 1.1), `${Math.round(U / 1.1)}`]], title: "force on the cart (N)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n1");
  n.className = t1.fallenAt !== null ? "note warn" : "note";
  n.innerHTML = t1.fallenAt !== null
    ? "<b>It fell.</b> The linear controller asked for more than the motor gives, or the pole was too far over. Raise the force limit or lower R, then reset."
    : `LQR minimises ∫(q<sub>x</sub> x² + q<sub>θ</sub> θ² + R u²) dt. Lower R and the gains grow: quicker, more forceful. Raise q<sub>x</sub> and the cart returns to the middle faster. Push the cart, or drag the pole's ball.`;
}

function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Balance the pole</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">weights (log scale): q<sub>x</sub> cart position, q<sub>θ</sub> pole angle, R force · F<sub>max</sub>: force limit</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1" style="height:100px"></canvas>
    <canvas class="chart" id="ch1b" style="height:96px"></canvas>
    <p class="note" id="n1"></p>`;
  const sl = panel.querySelector("#sl1");
  const lg = (label, key, lo, hi) => logSlider(sl, label, lo, hi, t1[key], (v) => { t1[key] = v; design1(); refresh1(); });
  lg("q<sub>x</sub>", "qx", 0.01, 100);
  lg("q<sub>θ</sub>", "qth", 0.1, 1000);
  lg("R", "R", 0.001, 100);
  slider(sl, { label: "F<sub>max</sub>", min: 2, max: 60, step: 1, value: t1.umax, unit: " N", decimals: 0, onInput: (v) => { t1.umax = v; } });
  const b1 = panel.querySelector("#b1");
  button(b1, "← push", () => { t1.s[1] -= 0.8; });
  button(b1, "push →", () => { t1.s[1] += 0.8; });
  button(b1, "Reset to 10°", () => { t1.s = [0, 0, deg(10), 0]; t1.fallenAt = null; t1.hist = []; t1.t = 0; }, { primary: true });
  stage.handles = [];
  stage.addHandle({
    get: () => [t1.s[0] + DRAW_L * Math.sin(t1.s[2]), 0.06 + DRAW_L * Math.cos(t1.s[2])],
    set: (p) => { t1.s[2] = clamp(Math.atan2(p[0] - t1.s[0], p[1] - 0.06), -1.4, 1.4); t1.s[3] = 0; t1.dragT = performance.now(); t1.fallenAt = null; },
    color: RED, radius: 12,
  });
  caption.innerHTML = "<b>Balance</b>: the nonlinear cart-pole (1 kg cart, 0.2 kg pole mass 0.5 m up) under LQR, u = −K s, simulated live. The force is clipped to F<sub>max</sub>.";
  hint.textContent = "Drag the ball · push the cart · tune Q, R";
  design1();
  refresh1();
  let fr = 0;
  startLoop((dt) => {
    const dragging = performance.now() - t1.dragT < 80;
    if (!dragging && t1.fallenAt === null) {
      const h = 0.002;
      for (let k = 0; k < Math.round(dt / h); k++) {
        t1.s = rk4(t1.s, u1(), h);
        t1.t += h;
        if (Math.abs(t1.s[2]) > Math.PI / 2 || Math.abs(t1.s[0]) > 6 || !t1.s.every(Number.isFinite)) { t1.fallenAt = t1.t; break; }
      }
      t1.hist.push([t1.t, t1.s[2], t1.s[0], u1()]);
      while (t1.hist.length && t1.hist[0][0] < t1.t - 10) t1.hist.shift();
    }
    if (fr++ % 6 === 0) refresh1();
    stage.draw();
  });
}

function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -2.2, 2.2, -0.35, 1.25); }
  s.grid({ minor: 0.25, major: 1 });
  // follow the cart if it wanders
  if (Math.abs(t1.s[0] - s.center[0]) > 1.6) s.center = [t1.s[0], s.center[1]];
  drawCartPole(s, t1.s, t1.fallenAt === null ? u1() : 0, { umax: t1.umax, fallen: t1.fallenAt !== null });
  if (t1.fallenAt !== null) s.text([t1.s[0], 1.1], "fallen: press Reset", { color: RED, font: "600 14px system-ui", align: "center" });
}

// ==========================================================================
// Tab 2: poles

const t2 = { logR: -1, speed: 1, fit: true, locus: null };

function buildLocus() {
  const Q = Qmat(1, 10);
  const pts = [];
  let K0 = null;
  for (let lr = -3; lr <= 3.001; lr += 0.1) {
    const { K } = lqr(A0, B0, Q, 10 ** lr, K0);
    K0 = K;
    pts.push({ lr, poles: eig(add(A0, mul(B0, K), -1)) });
  }
  t2.locus = pts;
}

function refresh2() {
  const R = 10 ** t2.logR;
  const Kl = lqr(A0, B0, Qmat(1, 10), R).K;
  const pp = [-2, -3, -4, -5].map((p) => p * t2.speed);
  const Kp = acker(A0, B0, pp);
  const tilt = deg(10);
  const rl = response(Kl, tilt), rp = response(Kp, tilt);
  t2.cur = { Kl, Kp, rl, rp, pl: eig(add(A0, mul(B0, Kl), -1)), pp };
  const rows = [
    ["", "<b style=\"color:#2457d6\">LQR</b>", "<b style=\"color:#d9822b\">placement</b>"],
    ["gains K", fmtK(Kl), fmtK(Kp)],
    ["peak force", `${num(rl.peak, 1)} N`, `${num(rp.peak, 1)} N`],
    ["cart travel", `${num(rl.travel, 2)} m`, `${num(rp.travel, 2)} m`],
  ].map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("");
  panel.querySelector("#st2").innerHTML = `<div class="stats">${rows}</div>`;
  chart(panel.querySelector("#ch2"), {
    xmin: 0, xmax: 6, ymin: -12, ymax: 12,
    series: [{ xs: [0, 6], ys: [0, 0], color: "#c4c9d0", width: 1 }, { xs: rl.ts, ys: rl.th.map(todeg), color: BLUE, width: 1.5 }, { xs: rp.ts, ys: rp.th.map(todeg), color: ORANGE, width: 1.5 }],
    yticks: [[-10, "−10°"], [0, "0"], [10, "10°"]], title: "pole angle from a 10° tilt", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n2");
  n.className = "note";
  n.innerHTML = `Open loop (red ×): one pole at +4.84, the pole falling. LQR (blue) moves it into the left half-plane; as R grows the closed-loop poles slide towards the stable open-loop ones and the <i>mirror image</i> of the unstable one (−4.84). Pole placement (orange) puts them where you say, and the force follows: ${t2.speed >= 2 ? `at ${num(t2.speed, 1)}× speed the peak force is ${num(rp.peak, 0)} N.` : "try 2× or 3× speed."}`;
}

function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Where the poles go</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">LQR with Q = diag(1, 0, 10, 0) and effort weight R · pole placement at speed × (−2, −3, −4, −5)</p>
    <div id="sl2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="ch2" style="height:120px"></canvas>
    <p class="note" id="n2"></p>`;
  const sl = panel.querySelector("#sl2");
  logSlider(sl, "R", 0.001, 1000, 10 ** t2.logR, (v) => { t2.logR = Math.log10(v); refresh2(); stage.draw(); });
  slider(sl, { label: "speed", min: 0.5, max: 3, step: 0.05, value: t2.speed, unit: "×", decimals: 2, onInput: (v) => { t2.speed = v; refresh2(); stage.draw(); } });
  stage.handles = [];
  caption.innerHTML = "<b>Poles</b>: × open loop · faint dots: the LQR closed-loop poles as R goes from 0.001 (cheap force) to 1000 (expensive) · blue: the current R · orange: pole placement.";
  hint.textContent = "Sweep R · change the placement speed";
  if (!t2.locus) buildLocus();
  refresh2();
  stage.draw();
}

function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -16, 6, -7, 7); }
  s.poly([[0, -100], [100, -100], [100, 100], [0, 100]], { stroke: "rgba(0,0,0,0)", fill: "#fbe9ea", width: 0 });
  s.grid({ minor: 1, major: 5 });
  s.line([-100, 0], [100, 0], { color: INK2, width: 1 });
  s.line([0, -100], [0, 100], { color: INK2, width: 1.5 });
  s.text([0.3, 6.4], "unstable", { color: RED, font: "600 11px system-ui" });
  s.text([-15.5, -0.5], "Re s →", { color: INK2, font: "11px system-ui" });
  for (const { lr, poles } of t2.locus) for (const p of poles) s.dot([clamp(p[0], -60, 10), p[1]], { r: 2, color: lr < 0 ? "#9fb6e8" : "#c9b3ea" });
  const cross = (p, color, size = 7) => {
    const [x, y] = s.toScreen([clamp(p[0], -60, 10), clamp(p[1], -30, 30)]), ctx = s.ctx;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.beginPath();
    ctx.moveTo(x - size, y - size); ctx.lineTo(x + size, y + size); ctx.moveTo(x + size, y - size); ctx.lineTo(x - size, y + size); ctx.stroke(); ctx.restore();
  };
  for (const p of eig(A0)) cross(p, RED, 8);
  const { pl, pp } = t2.cur;
  for (const p of pl) s.dot(p, { r: 7, color: BLUE, stroke: "#fff" });
  for (const p of pp) s.dot([clamp(p, -60, 10), 0], { r: 6, color: ORANGE, stroke: "#fff" });
  s.text([4.84, 0.6], "+4.84: falling", { color: RED, font: "11px system-ui", align: "center" });
}

// ==========================================================================
// Tab 3: 2 × 2 stability

const PRESETS = [
  { name: "stable spiral", A: [[-0.5, 2], [-2, -0.5]] },
  { name: "stable node", A: [[-2, 0.5], [0.3, -1]] },
  { name: "saddle", A: [[1, 0], [0, -1.5]] },
  { name: "centre", A: [[0, 1.5], [-1.5, 0]] },
  { name: "unstable spiral", A: [[0.3, 2], [-2, 0.3]] },
  { name: "pole (θ, θ̇)", A: [[0, 1], [23.54 / 16, 0]] },
];
const t3 = { A: PRESETS[0].A.map((r) => r.slice()), preset: 0, fit: true, starts: null };

function classify(A) {
  const T = A[0][0] + A[1][1], D = A[0][0] * A[1][1] - A[0][1] * A[1][0], disc = T * T - 4 * D;
  const lam = disc >= 0 ? [[(T + Math.sqrt(disc)) / 2, 0], [(T - Math.sqrt(disc)) / 2, 0]] : [[T / 2, Math.sqrt(-disc) / 2], [T / 2, -Math.sqrt(-disc) / 2]];
  let type;
  if (D < -1e-9) type = "saddle (unstable)";
  else if (Math.abs(D) <= 1e-9) type = "degenerate (an eigenvalue at 0)";
  else if (disc < 0) type = Math.abs(T) < 1e-9 ? "centre (marginally stable)" : T < 0 ? "stable spiral" : "unstable spiral";
  else type = T < 0 ? "stable node" : "unstable node";
  return { T, D, disc, lam, type, stable: T < 0 && D > 0 };
}

function refresh3() {
  const c = classify(t3.A);
  const rows = [
    ["A", `[${num(t3.A[0][0], 2)}, ${num(t3.A[0][1], 2)}]`, `[${num(t3.A[1][0], 2)}, ${num(t3.A[1][1], 2)}]`],
    ["eigenvalues", c.lam.map((l) => `${num(l[0], 2)}${Math.abs(l[1]) > 1e-9 ? `${l[1] < 0 ? " − " : " + "}${num(Math.abs(l[1]), 2)}j` : ""}`).join(", "), ""],
    ["trace, det", num(c.T, 2), num(c.D, 2)],
    ["type", `<span class="${c.stable ? "ok" : "bad"}">${c.type}</span>`, ""],
  ].map(([a, b, d]) => `<span class="hd">${a}</span><span>${b}</span><span>${d}</span>`).join("");
  panel.querySelector("#st3").innerHTML = `<div class="stats">${rows}</div>`;
  // the trace–determinant plane
  const cv = panel.querySelector("#ch3");
  const { ctx, w, h } = sizeCanvas(cv);
  const X = (T) => w / 2 + (T / 4) * (w / 2 - 10), Y = (D) => h - 14 - ((D + 2) / 6) * (h - 26);
  ctx.fillStyle = "#e9f6ec"; ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(-4), Y(0)); ctx.lineTo(X(-4), Y(4)); ctx.lineTo(X(0), Y(4)); ctx.fill();
  ctx.strokeStyle = "#c4c9d0"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(X(-4), Y(0)); ctx.lineTo(X(4), Y(0)); ctx.moveTo(X(0), Y(-2)); ctx.lineTo(X(0), Y(4)); ctx.stroke();
  ctx.strokeStyle = PURPLE; ctx.beginPath();
  for (let T = -4; T <= 4.001; T += 0.05) { const y = Y((T * T) / 4); T === -4 ? ctx.moveTo(X(T), y) : ctx.lineTo(X(T), y); }
  ctx.stroke();
  ctx.font = "10px system-ui"; ctx.fillStyle = "#6e7781"; ctx.textAlign = "left";
  ctx.fillText("trace–determinant plane: green = stable", 6, 11);
  ctx.fillText("spirals above the purple parabola, nodes below, saddles under det = 0", 6, h - 3);
  ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(X(clamp(c.T, -4, 4)), Y(clamp(c.D, -2, 4)), 4.5, 0, 2 * Math.PI); ctx.fill();
  const n = panel.querySelector("#n3");
  n.className = c.stable ? "note good" : "note warn";
  n.innerHTML = c.stable
    ? "Both eigenvalues have negative real parts: every trajectory decays to the origin."
    : t3.preset === 5 && Math.abs(t3.A[1][0] - 23.54 / 16) < 1e-6
      ? "The upright pole alone (s = (θ, θ̇/4), time slowed 4× so it fits): a saddle. Only trajectories exactly on the stable eigenvector come back; any other falls away along the unstable one. That is what LQR has to fix."
      : "At least one eigenvalue has a non-negative real part: trajectories grow, or (centre) circle forever.";
}

function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Stability of ṡ = A s</h2>
    <div class="btn-row" id="b3"></div>
    <div id="sl3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3" style="height:120px"></canvas>
    <p class="note" id="n3"></p>`;
  const b3 = panel.querySelector("#b3");
  PRESETS.forEach((p, i) => button(b3, p.name, () => { t3.A = p.A.map((r) => r.slice()); t3.preset = i; buildTab3(); }));
  const sl = panel.querySelector("#sl3");
  [[0, 0], [0, 1], [1, 0], [1, 1]].forEach(([i, j]) => slider(sl, { label: `a<sub>${i + 1}${j + 1}</sub>`, min: -3, max: 3, step: 0.05, value: clamp(t3.A[i][j], -3, 3), decimals: 2, onInput: (v) => { t3.A[i][j] = v; t3.preset = -1; refresh3(); stage.draw(); } }));
  stage.handles = [];
  caption.innerHTML = "<b>Stability</b>: the phase portrait of ṡ = A s for a 2 × 2 A: arrows show the flow, curves are trajectories from the grey dots, dashed lines the real eigenvectors.";
  hint.textContent = "Pick a preset · change A";
  refresh3();
  let fr = 0;
  t3.phase = 0;
  startLoop((dt) => { t3.phase = (t3.phase + dt * 0.25) % 1; if (fr++ % 2 === 0) stage.draw(); });
}

function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -3.2, 3.2, -2.4, 2.4); }
  s.grid({ minor: 0.5, major: 1 });
  s.line([-50, 0], [50, 0], { color: INK2, width: 1 });
  s.line([0, -50], [0, 50], { color: INK2, width: 1 });
  const A = t3.A;
  const F = (p) => [A[0][0] * p[0] + A[0][1] * p[1], A[1][0] * p[0] + A[1][1] * p[1]];
  // flow arrows
  for (let x = -3; x <= 3.01; x += 0.5) for (let y = -2.5; y <= 2.51; y += 0.5) {
    const v = F([x, y]), m = Math.hypot(v[0], v[1]);
    if (m < 1e-9) continue;
    const l = 0.18;
    s.arrow([x, y], [x + (l * v[0]) / m, y + (l * v[1]) / m], { color: "#c4c9d0", width: 1.2, head: 5 });
  }
  // eigenvectors
  const c = classify(A);
  if (c.disc >= 0) {
    for (const [lam] of c.lam) {
      let v = Math.abs(A[0][1]) > 1e-9 ? [A[0][1], lam - A[0][0]] : Math.abs(A[1][0]) > 1e-9 ? [lam - A[1][1], A[1][0]] : lam === A[0][0] ? [1, 0] : [0, 1];
      const m = Math.hypot(v[0], v[1]); v = [v[0] / m, v[1] / m];
      s.line([-6 * v[0], -6 * v[1]], [6 * v[0], 6 * v[1]], { color: lam < 0 ? GREEN : RED, width: 1.5, dash: [6, 4] });
      s.text([2.2 * v[0], 2.2 * v[1]], `λ = ${num(lam, 2)}`, { color: lam < 0 ? GREEN : RED, font: "600 11px system-ui", offset: [6, -6] });
    }
  }
  // trajectories from a ring of starting points, with a moving dot
  const starts = [];
  for (let k = 0; k < 12; k++) { const a = (2 * Math.PI * k) / 12 + 0.13; starts.push([2.2 * Math.cos(a), 1.8 * Math.sin(a)]); }
  for (const p0 of starts) {
    const pts = [p0];
    let p = p0;
    const h = 0.02;
    for (let k = 0; k < 400; k++) {
      const k1 = F(p), k2 = F([p[0] + (h / 2) * k1[0], p[1] + (h / 2) * k1[1]]), k3 = F([p[0] + (h / 2) * k2[0], p[1] + (h / 2) * k2[1]]), k4 = F([p[0] + h * k3[0], p[1] + h * k3[1]]);
      p = [p[0] + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), p[1] + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])];
      if (Math.abs(p[0]) > 8 || Math.abs(p[1]) > 8) break;
      pts.push(p);
    }
    s.poly(pts, { stroke: c.stable ? BLUE : ORANGE, width: 1.4, closed: false, alpha: 0.75 });
    s.dot(p0, { r: 3, color: GREY });
    const i = Math.floor(t3.phase * (pts.length - 1));
    s.dot(pts[i], { r: 4, color: c.stable ? BLUE : ORANGE });
  }
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Balance", "Poles", "Stability"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#poles": 1, "#stability": 2 }[location.hash] ?? 0);
reportHeight();
