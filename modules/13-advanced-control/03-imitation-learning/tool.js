// Imitation Lab: Lesson 13.3
//   Tab 1  "Cloning"        demonstrate lane keeping, train a regression policy, drive it; DAgger asks the expert
//   Tab 2  "Two ways round" demonstrations that pass an obstacle on either side: regression against the nearest demo
//   Tab 3  "Inverse"        recover the cost behind an LQR expert, and re-plan for a new pole

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, toggle, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", GREY = "#9aa2ad";
let tab = 0;

// ------------------------------------------------------------------ helpers
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}
const stats = (rows) => `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
function solve(A, b) {
  const n = b.length, M = A.map((r) => Float64Array.from(r)), x = Float64Array.from(b);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]]; [x[c], x[p]] = [x[p], x[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; if (f === 0) continue; for (let k = c; k < n; k++) M[r][k] -= f * M[c][k]; x[r] -= f * x[c]; }
  }
  for (let c = n - 1; c >= 0; c--) { let s = x[c]; for (let k = c + 1; k < n; k++) s -= M[c][k] * x[k]; x[c] = s / M[c][c]; }
  return x;
}
// ridge regression on Gaussian RBF features (exercises 4 and 5); at most maxN samples, evenly strided
function fitRBF(Xs, Us, C, width, lam = 1e-3, maxN = 2500) {
  const stride = Math.max(1, Math.ceil(Xs.length / maxN)), M = C.length + 1, A = Array.from({ length: M }, () => new Float64Array(M)), b = new Float64Array(M);
  let n = 0, sse = 0;
  const feats = (x) => { const f = new Float64Array(M); for (let j = 0; j < C.length; j++) { let d = 0; for (let k = 0; k < x.length; k++) d += (x[k] - C[j][k]) ** 2; f[j] = Math.exp(-d / (2 * width * width)); } f[M - 1] = 1; return f; };
  for (let i = 0; i < Xs.length; i += stride) {
    const f = feats(Xs[i]); n++;
    for (let p = 0; p < M; p++) { if (f[p] < 1e-9) continue; b[p] += f[p] * Us[i]; for (let q = 0; q < M; q++) A[p][q] += f[p] * f[q]; }
  }
  for (let p = 0; p < M; p++) A[p][p] += lam;
  const W = solve(A, b), pred = (x) => { const f = feats(x); let s = 0; for (let j = 0; j < M; j++) s += f[j] * W[j]; return s; };
  for (let i = 0; i < Xs.length; i += stride) sse += (pred(Xs[i]) - Us[i]) ** 2;
  return { pred, n, rmse: Math.sqrt(sse / n) };
}
let gen = 0;
function startLoop(fn) { const my = ++gen; const frame = () => { if (my !== gen) return; if (fn() === false) { gen++; stage.draw(); return; } stage.draw(); requestAnimationFrame(frame); }; requestAnimationFrame(frame); }
function stopLoop() { gen++; }

// ------------------------------------------------------------------ a road (a function of x) and a unicycle on it
const V = 2, DT = 0.05, WMAX = 2, DS = 0.02, KE = 1.5, KPSI = 3;
function makeRoad(len, yf, dyf, ddyf) {
  const n = Math.round(len / DS), X = new Float64Array(n), Y = new Float64Array(n), H = new Float64Array(n), K = new Float64Array(n);
  for (let i = 0; i < n; i++) { const x = i * DS, dy = dyf(x); X[i] = x; Y[i] = yf(x); H[i] = Math.atan(dy); K[i] = ddyf(x) / (1 + dy * dy) ** 1.5; }
  return { X, Y, H, K, n };
}
function frenet(road, px, py, h) {                            // exercise 1, searching only nearby points
  const i0 = Math.min(road.n - 1, Math.max(0, Math.round(px / DS)));
  let best = Infinity, bi = i0;
  for (let i = Math.max(0, i0 - 100); i <= Math.min(road.n - 1, i0 + 100); i++) { const d = (road.X[i] - px) ** 2 + (road.Y[i] - py) ** 2; if (d < best) { best = d; bi = i; } }
  const hh = road.H[bi], e = (px - road.X[bi]) * -Math.sin(hh) + (py - road.Y[bi]) * Math.cos(hh);
  const psi = ((h - hh + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  return [e, psi, bi];
}
const lane = (e, psi, kap) => Math.max(-WMAX, Math.min(WMAX, V * kap - KPSI * psi - KE * e));       // exercise 2

// ==========================================================================
// Tab 1: behaviour cloning and DAgger on a winding road

const ROAD = makeRoad(50, (x) => 1.5 * Math.sin((2 * Math.PI * x) / 16), (x) => 1.5 * ((2 * Math.PI) / 16) * Math.cos((2 * Math.PI * x) / 16), (x) => -1.5 * ((2 * Math.PI) / 16) ** 2 * Math.sin((2 * Math.PI * x) / 16));
let KMAX = 0; for (const k of ROAD.K) KMAX = Math.max(KMAX, Math.abs(k));
const HALF = 0.6, ROAD_C = [];
for (let a = 0; a < 7; a++) for (let b = 0; b < 7; b++) for (let c = 0; c < 5; c++) ROAD_C.push([-2 + (4 * a) / 6, -2 + (4 * b) / 6, -1 + (2 * c) / 4]);
const rin = (e, psi, kap) => [e / 0.5, psi / 0.4, kap / KMAX];                                        // exercise 3
const S1 = { demoNoise: 0, testNoise: 0.3, width: 0.3, data: { X: [], U: [] }, demos: [], drives: [], model: null, r: rng(3), labels: 0 };
function drive1(policy, noise, cleanStart, record, mixExpert = 0) {
  const r = S1.r, path = [];
  let px = 0, py = cleanStart ? 0 : -0.2 + 0.4 * r.u(), h = ROAD.H[0] + (cleanStart ? 0 : -0.1 + 0.2 * r.u()), ok = true;
  for (let k = 0; k < 600 && px < 46; k++) {
    const [e, psi, i] = frenet(ROAD, px, py, h), kap = ROAD.K[i];
    if (Math.abs(e) > HALF) { ok = false; break; }
    const ue = lane(e, psi, kap);
    if (record) { S1.data.X.push(rin(e, psi, kap)); S1.data.U.push(ue); S1.labels++; }
    let u = mixExpert && r.u() < mixExpert ? ue : policy(e, psi, kap);
    u = Math.max(-WMAX, Math.min(WMAX, u + noise * r.n()));
    path.push([px, py]);
    px += DT * V * Math.cos(h); py += DT * V * Math.sin(h); h += DT * u;
  }
  path.push([px, py]);
  return { path, ok };
}
const learner1 = () => (S1.model ? (e, psi, kap) => S1.model.pred(rin(e, psi, kap)) : () => 0);
function train1() { if (S1.data.X.length) S1.model = fitRBF(S1.data.X, S1.data.U, ROAD_C, S1.width); }
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st) return;
  const done = S1.drives.length, ok = S1.drives.filter((d) => d.ok).length;
  st.innerHTML = stats([
    ["data", `${S1.data.X.length} states`, `${S1.demos.length} demos`],
    ["fit error", S1.model ? `${num(S1.model.rmse, 3)} rad/s` : "-", "on its own data"],
    ["drives", done ? `${ok} of ${done}` : "-", "in the lane"],
  ]);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Behaviour cloning</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The expert keeps a robot in a 1.2 m lane. <b>Demonstrate</b> records it driving; <b>Train</b> fits a regression from (offset, heading error, curvature) to its turn rate; <b>Drive ×10</b> tests the learner with steering noise (<b>demo</b> and <b>test</b> set the noise, in rad/s). <b>Ask the expert</b> is one round of DAgger: the learner drives, and the expert labels where it went.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div class="btn-row" id="b1b"></div>
    <div id="st1"></div>
    <p class="note">With clean demonstrations the fit error is tiny and every drive leaves the lane: the demos never showed a correction. Raise the <b>demo</b> noise (DART) or ask the expert once or twice (DAgger), and it holds the lane. A wider <b>width</b> sometimes extrapolates the correction by luck.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "demo", min: 0, max: 0.6, step: 0.05, value: S1.demoNoise, decimals: 2, onInput: (v) => { S1.demoNoise = v; } });
  slider(sl, { label: "test", min: 0, max: 0.6, step: 0.05, value: S1.testNoise, decimals: 2, color: RED, onInput: (v) => { S1.testNoise = v; } });
  slider(sl, { label: "width", min: 0.2, max: 1.0, step: 0.05, value: S1.width, decimals: 2, onInput: (v) => { S1.width = v; train1(); S1.drives = []; refresh1(); stage.draw(); } });
  const b = panel.querySelector("#b1");
  button(b, "Demonstrate", () => { const d = drive1(() => 0, S1.demoNoise, true, true, 1); S1.demos.push(d.path); refresh1(); stage.draw(); });
  button(b, "Train", () => { train1(); S1.drives = []; refresh1(); stage.draw(); }, { primary: true });
  button(b, "Drive ×10", () => { const p = learner1(); S1.drives = Array.from({ length: 10 }, () => drive1(p, S1.testNoise, false, false)); refresh1(); stage.draw(); });
  const b2 = panel.querySelector("#b1b");
  button(b2, "Ask the expert", () => { if (!S1.model) train1(); drive1(learner1(), S1.testNoise, false, true); train1(); S1.drives = []; refresh1(); stage.draw(); });
  button(b2, "Clear", () => { Object.assign(S1, { data: { X: [], U: [] }, demos: [], drives: [], model: null, labels: 0 }); refresh1(); stage.draw(); });
  caption.innerHTML = `<b>Cloning</b>: the road and its lane edges, the demonstrations (grey), and the learner's drives (<span style="color:${GREEN}">made it</span> / <span style="color:${RED}">left the lane</span>). Below: the training data's offsets and heading errors.`;
  hint.textContent = "Demonstrate, Train, Drive";
  ptr = { down() {}, move() {}, up() {} };
  refresh1();
}
function draw1(s) {
  const { ctx } = s, top = 100, pad = 20, W = s.w - 2 * pad, k = W / 47, cy = top + 30 + 2.6 * k;
  const P = (x, y) => [pad + x * k, cy - y * k];
  ctx.lineWidth = 1;
  for (const sg of [-1, 0, 1]) {
    ctx.strokeStyle = sg ? "#9aa2ad" : "#d6dbe1"; ctx.setLineDash(sg ? [] : [6, 5]); ctx.beginPath();
    for (let i = 0; i < ROAD.n; i += 10) { const off = (sg * HALF) / Math.cos(ROAD.H[i]), q = P(ROAD.X[i], ROAD.Y[i] + off); i ? ctx.lineTo(...q) : ctx.moveTo(...q); }
    ctx.stroke(); ctx.setLineDash([]);
  }
  const line = (path, col, w) => { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath(); path.forEach((q, i) => (i ? ctx.lineTo(...P(...q)) : ctx.moveTo(...P(...q)))); ctx.stroke(); };
  for (const d of S1.demos) line(d, "rgba(89,99,110,.45)", 1);
  for (const d of S1.drives) { line(d.path, d.ok ? GREEN : RED, 1.6); if (!d.ok) { const q = P(...d.path[d.path.length - 1]); ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(...q, 4, 0, 7); ctx.fill(); } }
  // coverage of the training data in (offset, heading error)
  const by = cy + 2.6 * k + 40, bh = s.h - by - 24, bw = Math.min(bh * 1.6, W);
  ctx.fillStyle = "#f6f7f9"; ctx.fillRect(pad, by, bw, bh); ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(pad, by, bw, bh);
  ctx.font = "600 11px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText("training data: offset e (across, ±0.6 m) and heading error ψ (up, ±0.4 rad)", pad, by - 4);
  const E = (e) => pad + bw / 2 + (e / 0.6) * (bw / 2), Ps = (p) => by + bh / 2 - (p / 0.4) * (bh / 2);
  ctx.strokeStyle = "#d6dbe1"; ctx.beginPath(); ctx.moveTo(E(0), by); ctx.lineTo(E(0), by + bh); ctx.moveTo(pad, Ps(0)); ctx.lineTo(pad + bw, Ps(0)); ctx.stroke();
  ctx.fillStyle = "rgba(36,87,214,.35)";
  const st = Math.max(1, Math.floor(S1.data.X.length / 3000));
  for (let i = 0; i < S1.data.X.length; i += st) { const x = S1.data.X[i]; ctx.fillRect(E(x[0] * 0.5) - 1, Ps(x[1] * 0.4) - 1, 2, 2); }
}

// ==========================================================================
// Tab 2: two ways round an obstacle

const STRAIGHT = makeRoad(32, () => 0, () => 0, () => 0), OX = 15, OR = 0.5, RR = 0.2, SIG = 1.2, AMP = 1.1;
const OBS_C = [];
for (let a = 0; a < 9; a++) for (let b = 0; b < 5; b++) for (let c = 0; c < 8; c++) OBS_C.push([-3 + (6 * a) / 8, -2 + b, -2 + (5.4 * c) / 7]);
const oin = (e, psi, x) => [e / 0.5, psi / 0.4, Math.max(-6, Math.min(10, OX - x)) / 3];
function swerveExpert(e, psi, x, side) {
  const g = Math.exp(-(((x - OX) / SIG) ** 2)), d = side * AMP * g, dd = d * ((-2 * (x - OX)) / SIG ** 2);
  return Math.max(-WMAX, Math.min(WMAX, -KPSI * (psi - Math.atan(dd)) - KE * (e - d)));
}
const S2 = { both: true, learner: 0, noise: 0.05, demos: [], data: null, drives: [], model: null, r: rng(5) };
function pass2(policy, noise, record) {
  const r = S2.r, path = [];
  let px = 0, py = -0.05 + 0.1 * r.u(), h = -0.03 + 0.06 * r.u(), hit = false;
  for (let k = 0; k < 300 && px < 30; k++) {
    const [e, psi] = frenet(STRAIGHT, px, py, h), u0 = policy(e, psi, px);
    if (record) { record.X.push(oin(e, psi, px)); record.U.push(u0); }
    path.push([px, py]);
    h += DT * Math.max(-WMAX, Math.min(WMAX, u0 + noise * r.n())); px += DT * V * Math.cos(h); py += DT * V * Math.sin(h);
    if (Math.hypot(px - OX, py) < OR + RR) { hit = true; path.push([px, py]); break; }
  }
  return { path, hit };
}
function demos2() {
  S2.data = { X: [], U: [] }; S2.demos = []; S2.drives = [];
  for (let i = 0; i < 60; i++) { const side = S2.both && i % 2 ? -1 : 1; S2.demos.push(pass2((e, psi, x) => swerveExpert(e, psi, x, side), 0.6, S2.data).path); }
  S2.model = fitRBF(S2.data.X, S2.data.U, OBS_C, 1.2, 1e-3, 2500);
  buildGrid2();
}
// exercise 7 with k = 1, using a grid of buckets so each query looks only at nearby demonstrated states
const CELL = 0.4, key = (a, b, c) => `${a},${b},${c}`;
function buildGrid2() {
  const g = new Map();
  S2.data.X.forEach((x, i) => { const k = key(...x.map((v) => Math.floor(v / CELL))); (g.get(k) || g.set(k, []).get(k)).push(i); });
  S2.grid = g;
}
function nearest2(x) {
  const X = S2.data.X, c = x.map((v) => Math.floor(v / CELL));
  for (let r = 1; r <= 6; r++) {
    let best = Infinity, bi = -1;
    for (let a = -r; a <= r; a++) for (let b = -r; b <= r; b++) for (let d = -r; d <= r; d++) {
      const list = S2.grid.get(key(c[0] + a, c[1] + b, c[2] + d));
      if (list) for (const i of list) { const dd = (X[i][0] - x[0]) ** 2 + (X[i][1] - x[1]) ** 2 + (X[i][2] - x[2]) ** 2; if (dd < best) { best = dd; bi = i; } }
    }
    if (bi >= 0 && Math.sqrt(best) <= r * CELL) return S2.data.U[bi];   // nothing outside the searched cells can be nearer
  }
  let best = Infinity, bi = 0;
  for (let i = 0; i < X.length; i++) { const dd = (X[i][0] - x[0]) ** 2 + (X[i][1] - x[1]) ** 2 + (X[i][2] - x[2]) ** 2; if (dd < best) { best = dd; bi = i; } }
  return S2.data.U[bi];
}
const learner2 = () => (S2.learner === 0 ? (e, psi, x) => S2.model.pred(oin(e, psi, x)) : (e, psi, x) => nearest2(oin(e, psi, x)));
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st) return;
  const n = S2.drives.length, hits = S2.drives.filter((d) => d.hit).length;
  st.innerHTML = stats([
    ["demos", S2.both ? "30 left, 30 right" : "60 left", `${S2.data ? S2.data.X.length : 0} states`],
    ["learner", S2.learner === 0 ? "regression" : "nearest demo", ""],
    ["drives", n ? `${hits} of ${n} hit` : "-", "the obstacle"],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Two ways round</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">An obstacle sits in the middle of a straight road. The expert swerves late, sometimes left and sometimes right. A regression learns the <b>average</b> action; the nearest-demonstration learner copies one demonstration.</p>
    <div class="btn-row" id="k2"></div>
    <div class="btn-row" id="k2b"></div>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">With demos on both sides, the regression averages "left" and "right" into "straight", and most drives hit the obstacle. With demos on one side only it is fine. The nearest-demonstration learner commits to one side either way.</p>`;
  segmented(panel.querySelector("#k2"), ["Both sides", "Left only"], S2.both ? 0 : 1, (i) => { S2.both = !i; demos2(); refresh2(); stage.draw(); });
  segmented(panel.querySelector("#k2b"), ["Regression", "Nearest demo"], S2.learner, (i) => { S2.learner = i; S2.drives = []; refresh2(); stage.draw(); });
  slider(panel.querySelector("#sl2"), { label: "noise", min: 0, max: 0.3, step: 0.01, value: S2.noise, decimals: 2, color: RED, onInput: (v) => { S2.noise = v; } });
  button(panel.querySelector("#b2"), "Drive ×10", () => { const p = learner2(); S2.drives = Array.from({ length: 10 }, () => pass2(p, S2.noise, null)); refresh2(); stage.draw(); }, { primary: true });
  caption.innerHTML = `<b>Two ways round</b>: the demonstrations (grey) and the learner's drives (<span style="color:${GREEN}">passed</span> / <span style="color:${RED}">hit</span>).`;
  hint.textContent = "Drive the learner";
  ptr = { down() {}, move() {}, up() {} };
  if (!S2.data) demos2();
  refresh2();
}
function draw2(s) {
  if (!S2.data) return;
  const { ctx } = s, top = 100, pad = 20, W = s.w - 2 * pad, k = W / 30, cy = top + (s.h - top) / 2;
  const P = (x, y) => [pad + x * k, cy - y * k];
  ctx.strokeStyle = "#9aa2ad"; ctx.lineWidth = 1;
  for (const y of [-1.8, 1.8]) { ctx.beginPath(); ctx.moveTo(...P(0, y)); ctx.lineTo(...P(30, y)); ctx.stroke(); }
  const line = (path, col, w) => { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath(); path.forEach((q, i) => (i ? ctx.lineTo(...P(...q)) : ctx.moveTo(...P(...q)))); ctx.stroke(); };
  S2.demos.forEach((d) => line(d, "rgba(89,99,110,.22)", 1));
  ctx.fillStyle = "#59636e"; ctx.beginPath(); ctx.arc(...P(OX, 0), OR * k, 0, 7); ctx.fill();
  for (const d of S2.drives) line(d.path, d.hit ? RED : GREEN, 2);
}

// ==========================================================================
// Tab 3: inverse optimal control on the cart-pole

const MC = 1.0, BF = 0.1, G0 = 9.81, CDT = 0.05, QT = [1, 0.1, 10, 0.1], RW = 0.1;
function cpf(s, u, m, l) {
  const [, xd, th, thd] = s, c = Math.cos(th), sn = Math.sin(th);
  const a11 = MC + m, a12 = m * l * c, a22 = m * l * l, r1 = u - BF * xd + m * l * thd * thd * sn, r2 = m * G0 * l * sn, det = a11 * a22 - a12 * a12;
  return [xd, (a22 * r1 - a12 * r2) / det, thd, (a11 * r2 - a12 * r1) / det];
}
function cpStep(s, u, m, l) {
  const h = CDT / 5;
  for (let i = 0; i < 5; i++) {
    const k1 = cpf(s, u, m, l), k2 = cpf(s.map((v, j) => v + h / 2 * k1[j]), u, m, l), k3 = cpf(s.map((v, j) => v + h / 2 * k2[j]), u, m, l), k4 = cpf(s.map((v, j) => v + h * k3[j]), u, m, l);
    s = s.map((v, j) => v + h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
  }
  return s;
}
const mm = (P, Q) => P.map((r) => Q[0].map((_, j) => r.reduce((s, v, k) => s + v * Q[k][j], 0)));
const T = (X) => X[0].map((_, j) => X.map((r) => r[j]));
function cpModel(m, l) {
  const eps = 1e-6, cols = [];
  for (let j = 0; j < 4; j++) { const d = [0, 0, 0, 0]; d[j] = eps; const a = cpf(d, 0, m, l), b = cpf(d.map((v) => -v), 0, m, l); cols.push(a.map((v, i) => (v - b[i]) / (2 * eps))); }
  const a = cpf([0, 0, 0, 0], eps, m, l), b = cpf([0, 0, 0, 0], -eps, m, l), Bc = a.map((v, i) => (v - b[i]) / (2 * eps));
  const M = Array.from({ length: 5 }, (_, i) => Array.from({ length: 5 }, (_, j) => (i < 4 && j < 4 ? cols[j][i] * CDT : i < 4 && j === 4 ? Bc[i] * CDT : 0)));
  let E = M.map((r, i) => r.map((_, j) => (i === j ? 1 : 0))), term = E.map((r) => r.slice());
  for (let j = 1; j < 20; j++) { term = mm(term, M).map((r) => r.map((v) => v / j)); E = E.map((r, i) => r.map((v, k) => v + term[i][k])); }
  return { A: E.slice(0, 4).map((r) => r.slice(0, 4)), B: E.slice(0, 4).map((r) => [r[4]]) };
}
function dlqr(A, B, q, tol = 1e-9) {
  const Q = q.map((v, i) => q.map((_, j) => (i === j ? v : 0)));
  let P = Q.map((r) => r.slice()), K = [[0, 0, 0, 0]];
  for (let it = 0; it < 20000; it++) {
    const BtP = mm(T(B), P), sc = RW + mm(BtP, B)[0][0];
    K = mm(BtP, A).map((r) => r.map((v) => v / sc));
    const APA = mm(mm(T(A), P), A.map((r, i) => r.map((v, j) => v - B[i][0] * K[0][j])));
    const Pn = Q.map((r, i) => r.map((v, j) => v + 0.5 * (APA[i][j] + APA[j][i])));
    let d = 0, mx = 1; Pn.forEach((r, i) => r.forEach((v, j) => { d = Math.max(d, Math.abs(v - P[i][j])); mx = Math.max(mx, Math.abs(v)); }));
    P = Pn; if (d < tol * mx) break;
  }
  return K[0];
}
const NOM = cpModel(0.2, 0.5), KSTAR = dlqr(NOM.A, NOM.B, QT, 1e-11);
const S3 = { m: 0.6, l: 1.5, qhat: null, mis: null, sim: null };
const mismatch = (lq) => { const K = dlqr(NOM.A, NOM.B, lq.map(Math.exp), 1e-7); let d = 0, n = 0; K.forEach((v, i) => { d += (v - KSTAR[i]) ** 2; n += KSTAR[i] ** 2; }); return Math.sqrt(d / n); };
function recover3() {                                         // exercise 9: coordinate search in log q
  let q = [0, 0, 0, 0], best = mismatch(q), step = 1;
  while (step >= 1e-3) {
    let improved = false;
    for (let i = 0; i < 4 && !improved; i++) for (const sgn of [1, -1]) { const t = q.slice(); t[i] += sgn * step; const m = mismatch(t); if (m < best) { q = t; best = m; improved = true; break; } }
    if (!improved) step /= 2;
  }
  S3.qhat = q.map(Math.exp); S3.mis = best;
}
function start3() {
  const md = cpModel(S3.m, S3.l), Kirl = S3.qhat ? dlqr(md.A, md.B, S3.qhat) : null;
  S3.sim = { t: 0, carts: [{ K: KSTAR, s: [0.3, 0, 0.15, 0], fell: false, J: 0, name: "cloned gain" }, ...(Kirl ? [{ K: Kirl, s: [0.3, 0, 0.15, 0], fell: false, J: 0, name: "LQR, recovered cost" }] : [])], Kirl };
  startLoop(() => {
    const sim = S3.sim;
    if (sim.t > 20) return false;
    for (let k = 0; k < 2; k++) {
      for (const c of sim.carts) {
        if (c.fell) continue;
        const u = Math.max(-20, Math.min(20, -c.K.reduce((s, v, i) => s + v * c.s[i], 0)));
        c.J += QT.reduce((s, v, i) => s + v * c.s[i] ** 2, 0) + RW * u * u;
        c.s = cpStep(c.s, u, S3.m, S3.l);
        if (Math.abs(c.s[2]) > Math.PI / 2) c.fell = true;
      }
      sim.t += CDT;
    }
    refresh3();
    return true;
  });
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st) return;
  const q = S3.qhat, sim = S3.sim;
  st.innerHTML = stats([
    ["true Q", QT.map((v) => num(v, 2)).join(", "), "hidden from the learner"],
    ["recovered Q", q ? q.map((v) => num(v, 2)).join(", ") : "-", q ? `gain ${num(100 * S3.mis, 2)} % off` : "press Recover"],
    ["cloned gain", KSTAR.map((v) => num(-v, 1)).join(", "), "learned on 0.2 kg, 0.5 m"],
    ...(sim ? sim.carts.map((c) => [c.name, c.fell ? "<b style='color:#d1242f'>fell</b>" : "balancing", `cost ${num(c.J, 1)}`]) : []),
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Inverse optimal control</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The expert balances the 0.2 kg, 0.5 m cart-pole with LQR for a cost it keeps to itself. Cloning copies its gain. <b>Recover</b> searches for a Q whose LQR gain matches the expert's; then any pole can be re-planned for.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note"><b>Recover</b> (a few seconds), then <b>Run</b> on a heavier, longer pole like the 0.6 kg, 1.5 m one set here: the cloned gain was right only for the pole it saw, and drops this one; LQR re-solved with the recovered cost balances it. The recovered Q differs from the true one where the gain doesn't care.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "mass", min: 0.1, max: 2, step: 0.05, value: S3.m, unit: " kg", decimals: 2, onInput: (v) => { S3.m = v; stopLoop(); S3.sim = null; refresh3(); stage.draw(); } });
  slider(sl, { label: "length", min: 0.25, max: 1.5, step: 0.05, value: S3.l, unit: " m", decimals: 2, onInput: (v) => { S3.l = v; stopLoop(); S3.sim = null; refresh3(); stage.draw(); } });
  const b = panel.querySelector("#b3");
  button(b, "Recover", () => { recover3(); refresh3(); stage.draw(); }, { primary: true });
  button(b, "Run", start3);
  caption.innerHTML = `<b>Inverse</b>: on the pole you choose, the <span style="color:${RED}">cloned gain</span> and <span style="color:${BLUE}">LQR with the recovered cost</span>, both starting 9° over and 0.3 m off centre. Bars: the true and recovered weights (log scale).`;
  hint.textContent = "Recover, choose a pole, Run";
  ptr = { down() {}, move() {}, up() {} };
  refresh3();
}
function draw3(s) {
  const { ctx } = s, top = 100, pad = 30, W = s.w - 2 * pad;
  // weights, log scale
  const by = top + 20, bh = 110, names = ["x", "ẋ", "θ", "θ̇"], bw = W / 4, Y = (v) => by + bh - ((Math.log10(Math.max(v, 1e-3)) + 3) / 5) * bh;
  ctx.fillStyle = "#f6f7f9"; ctx.fillRect(pad, by, W, bh); ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(pad, by, W, bh);
  ctx.font = "600 11px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText("cost weights Q: true (grey) and recovered (blue), log scale 0.001 to 100", pad, by - 4);
  names.forEach((nm, j) => {
    const x = pad + j * bw + bw * 0.25;
    ctx.fillStyle = GREY; ctx.fillRect(x, Y(QT[j]), bw * 0.2, by + bh - Y(QT[j]));
    if (S3.qhat) { ctx.fillStyle = BLUE; ctx.fillRect(x + bw * 0.22, Y(S3.qhat[j]), bw * 0.2, by + bh - Y(S3.qhat[j])); }
    ctx.fillStyle = "#59636e"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(nm, x + bw * 0.21, by + bh + 3);
  });
  // carts
  const sim = S3.sim, sc = Math.min(70, (s.h - by - bh - 80) / (2 * (S3.l + 0.4)));
  const rows = sim ? sim.carts : [{ s: [0, 0, 0.15, 0], name: "cloned gain" }];
  rows.forEach((c, i) => {
    const y0 = by + bh + 40 + (i + 1) * (S3.l + 0.3) * sc + i * 20, cx = pad + W / 2 + c.s[0] * sc, col = i ? BLUE : RED;
    ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, y0 + 8); ctx.lineTo(pad + W, y0 + 8); ctx.stroke();
    ctx.fillStyle = col; ctx.fillRect(cx - 0.25 * sc, y0 - 6, 0.5 * sc, 12);
    ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx, y0); ctx.lineTo(cx + S3.l * Math.sin(c.s[2]) * sc, y0 - S3.l * Math.cos(c.s[2]) * sc); ctx.stroke();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(cx + S3.l * Math.sin(c.s[2]) * sc, y0 - S3.l * Math.cos(c.s[2]) * sc, 4 + 3 * S3.m, 0, 7); ctx.fill();
    ctx.font = "11px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText(c.name, pad, y0 - 6);
  });
}

// ==========================================================================
let ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => ptr.down(pos(e)));

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Cloning", "Two ways round", "Inverse"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#two-ways": 1, "#inverse": 2 }[location.hash] ?? 0);
reportHeight();
