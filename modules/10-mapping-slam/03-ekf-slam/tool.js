// SLAM Lab: Lesson 10.3
//   Tab 1  "Drive"        EKF-SLAM live on the lesson's loop: 2σ ellipses, dead reckoning, sensor range, odometry
//                         noise, and the noise the filter assumes; loop closure and NEES
//   Tab 2  "Matrix"       the same run's correlation matrix, and absolute against relative landmark σ
//   Tab 3  "Association"  one scan from a pose with a heading error: Euclidean against Mahalanobis matching

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 30, center: [10, 7], minScale: 2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };
const DEG = Math.PI / 180;

// ------------------------------------------------------------------ loop, helpers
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
function fitView(s, x0, x1, y0, y1, frac = 0.94) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function gauss(seed) {
  let a = seed >>> 0, spare = null;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const g = () => { if (spare !== null) { const s = spare; spare = null; return s; } let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0); const f = Math.sqrt((-2 * Math.log(r)) / r); spare = y * f; return x * f; };
  return g;
}
/** 2σ-style ellipse of the 2 × 2 covariance [a b; b c] scaled by k. */
function ellipsePts([cx, cy], a, b, c, k, n = 28) {
  const m = (a + c) / 2, d = Math.sqrt(((a - c) / 2) ** 2 + b * b), l1 = Math.max(m + d, 0), l2 = Math.max(m - d, 0), ph = 0.5 * Math.atan2(2 * b, a - c);
  const cp = Math.cos(ph), sp = Math.sin(ph), r1 = k * Math.sqrt(l1), r2 = k * Math.sqrt(l2), pts = [];
  for (let i = 0; i < n; i++) { const t = (2 * Math.PI * i) / n, u = r1 * Math.cos(t), v = r2 * Math.sin(t); pts.push([cx + u * cp - v * sp, cy + u * sp + v * cp]); }
  return pts;
}
function cross(s, [x, y], r, color, width = 1.5) {
  s.line([x - r, y], [x + r, y], { color, width });
  s.line([x, y - r], [x, y + r], { color, width });
}

// ------------------------------------------------------------------ the world (the simulation's 24 poles)
const LMS = [[12.38, 12.16], [6.20, 11.86], [0.60, 11.18], [15.64, 6.58], [6.26, 4.12], [5.34, 6.29], [10.09, 7.70], [19.41, 10.80], [12.14, 1.07], [1.18, 7.19], [9.36, 12.42], [12.46, 7.18], [0.72, 3.00], [7.52, 0.55], [12.65, 10.14], [7.36, 8.28], [1.63, 5.54], [19.10, 8.17], [12.00, 8.79], [18.89, 3.30], [13.26, 4.41], [3.00, 11.49], [18.45, 12.25], [4.16, 12.56]];
const WP = [[4, 3], [16, 3], [17.5, 5], [17.5, 9], [16, 11], [4, 11], [2.5, 9], [2.5, 5]];
const DT = 0.1, SR = 0.1, SB = 2 * DEG, SV = 0.1, SW = 5 * DEG;

// ------------------------------------------------------------------ EKF-SLAM (dense, plain arrays)
function motion(p, v, w) { return [p[0] + v * DT * Math.cos(p[2]), p[1] + v * DT * Math.sin(p[2]), wrap(p[2] + w * DT)]; }
function ekfPredict(F, v, w, Mv, Mw) {
  const { mu, S } = F, n = mu.length, th = mu[2];
  const g02 = -v * DT * Math.sin(th), g12 = v * DT * Math.cos(th);
  for (let c = 0; c < n; c++) { const d = S[2][c]; S[0][c] += g02 * d; S[1][c] += g12 * d; }
  for (let r = 0; r < n; r++) { const d = S[r][2]; S[r][0] += g02 * d; S[r][1] += g12 * d; }
  const c = Math.cos(th) * DT, s = Math.sin(th) * DT;
  S[0][0] += c * c * Mv; S[0][1] += c * s * Mv; S[1][0] += c * s * Mv; S[1][1] += s * s * Mv; S[2][2] += DT * DT * Mw;
  const p = motion(mu, v, w);
  mu[0] = p[0]; mu[1] = p[1]; mu[2] = p[2];
}
function hH(mu, j) {
  const a = 3 + 2 * j, dx = mu[a] - mu[0], dy = mu[a + 1] - mu[1], q = dx * dx + dy * dy, s = Math.sqrt(q);
  return { z: [s, wrap(Math.atan2(dy, dx) - mu[2])], cols: [0, 1, 2, a, a + 1], H: [[-dx / s, -dy / s, 0, dx / s, dy / s], [dy / q, -dx / q, -1, -dy / q, dx / q]] };
}
function innovation(F, z, j) {
  const { mu, S } = F, n = mu.length, { z: zh, cols, H } = hH(mu, j);
  const PHt = new Array(n);
  for (let r = 0; r < n; r++) {
    let a = 0, b = 0;
    for (let k = 0; k < 5; k++) { const v = S[r][cols[k]]; a += v * H[0][k]; b += v * H[1][k]; }
    PHt[r] = [a, b];
  }
  let s00 = SR * SR, s01 = 0, s11 = SB * SB;
  for (let k = 0; k < 5; k++) { const r = PHt[cols[k]]; s00 += H[0][k] * r[0]; s01 += H[0][k] * r[1]; s11 += H[1][k] * r[1]; }
  const nu = [z[0] - zh[0], wrap(z[1] - zh[1])];
  return { PHt, s00, s01, s11, nu };
}
function mahal2(F, z, j) {
  const { s00, s01, s11, nu } = innovation(F, z, j), det = s00 * s11 - s01 * s01;
  return (s11 * nu[0] * nu[0] - 2 * s01 * nu[0] * nu[1] + s00 * nu[1] * nu[1]) / det;
}
function ekfUpdate(F, z, j) {
  const { mu, S } = F, n = mu.length, { PHt, s00, s01, s11, nu } = innovation(F, z, j);
  const det = s00 * s11 - s01 * s01, i00 = s11 / det, i01 = -s01 / det, i11 = s00 / det;
  const K = PHt.map(([a, b]) => [a * i00 + b * i01, a * i01 + b * i11]);
  for (let r = 0; r < n; r++) mu[r] += K[r][0] * nu[0] + K[r][1] * nu[1];
  mu[2] = wrap(mu[2]);
  for (let r = 0; r < n; r++) for (let c = r; c < n; c++) {
    const v = S[r][c] - (K[r][0] * PHt[c][0] + K[r][1] * PHt[c][1]);
    S[r][c] = v; S[c][r] = v;
  }
}
function ekfAdd(F, z) {
  const { mu, S } = F, n = mu.length, a = mu[2] + z[1], c = Math.cos(a), s = Math.sin(a), r = z[0];
  const Gr = [[1, 0, -r * s], [0, 1, r * c]], Gz = [[c, -r * s], [s, r * c]];
  const cr = [0, 1].map((i) => { const row = new Array(n).fill(0); for (let col = 0; col < n; col++) for (let k = 0; k < 3; k++) row[col] += Gr[i][k] * S[k][col]; return row; });
  const L = [[0, 0], [0, 0]];
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
    let v = 0;
    for (let k = 0; k < 3; k++) v += cr[i][k] * Gr[j][k];
    v += Gz[i][0] * Gz[j][0] * SR * SR + Gz[i][1] * Gz[j][1] * SB * SB;
    L[i][j] = v;
  }
  for (let i = 0; i < n; i++) S[i].push(cr[0][i], cr[1][i]);
  S.push([...cr[0], L[0][0], L[0][1]], [...cr[1], L[1][0], L[1][1]]);
  mu.push(mu[0] + r * c, mu[1] + r * s);
}

// ==========================================================================
// Tabs 1 and 2: the live run

const sim = { range: 3, noise: 1, assume: 1, play: 1, speed: 4, seed: 2, st: null };
function resetSim() {
  sim.st = {
    rnd: gauss(100 + sim.seed), F: { mu: [4, 3, 0], S: [[0, 0, 0], [0, 0, 0], [0, 0, 0]] }, x: [4, 3, 0], dr: [4, 3, 0], wi: 1, k: 0, acc: 0,
    ids: [], seenAt: {}, firstLap: new Set(), closure: null, trail: [], etrail: [], dtrail: [], obs: [], neesSum: 0, neesN: 0, nees: NaN,
  };
}
function stepSim() {
  const S = sim.st, g = S.rnd;
  let tgt = WP[S.wi];
  if (Math.hypot(tgt[0] - S.x[0], tgt[1] - S.x[1]) < 0.5) { S.wi = (S.wi + 1) % WP.length; tgt = WP[S.wi]; }
  const he = wrap(Math.atan2(tgt[1] - S.x[1], tgt[0] - S.x[0]) - S.x[2]);
  const v = 0.6, w = clamp(1.5 * he, -0.8, 0.8);
  S.x = motion(S.x, v, w);
  const vn = v + sim.noise * SV * g(), wn = w + sim.noise * SW * g();
  const a2 = sim.assume * sim.assume * sim.noise * sim.noise;
  ekfPredict(S.F, vn, wn, a2 * SV * SV, a2 * SW * SW);
  S.dr = motion(S.dr, vn, wn);
  S.k++;
  const t = S.k * DT, before = Math.hypot(Math.sqrt(S.F.S[0][0]), Math.sqrt(S.F.S[1][1]));
  S.obs = [];
  let closed = false;
  LMS.forEach((l, i) => {
    const dx = l[0] - S.x[0], dy = l[1] - S.x[1], r = Math.hypot(dx, dy);
    if (r >= sim.range) return;
    S.obs.push(i);
    const z = [r + SR * g(), wrap(Math.atan2(dy, dx) - S.x[2] + SB * g())];
    const j = S.ids.indexOf(i);
    if (j < 0) { ekfAdd(S.F, z); S.ids.push(i); if (t < 30) S.firstLap.add(i); S.seenAt[i] = t; return; }
    if (!S.closure && t > 60 && S.firstLap.has(i) && t - S.seenAt[i] > 30) closed = true;
    S.seenAt[i] = t;
    ekfUpdate(S.F, z, j);
  });
  if (closed) S.closure = { t, before, after: Math.hypot(Math.sqrt(S.F.S[0][0]), Math.sqrt(S.F.S[1][1])) };
  const mu = S.F.mu, e = [S.x[0] - mu[0], S.x[1] - mu[1], wrap(S.x[2] - mu[2])];
  S.nees = nees3(e, S.F.S);
  if (Number.isFinite(S.nees)) { S.neesSum += S.nees; S.neesN++; }
  if (S.k % 3 === 0) { S.trail.push([S.x[0], S.x[1]]); S.etrail.push([mu[0], mu[1]]); S.dtrail.push([S.dr[0], S.dr[1]]); }
}
function nees3(e, S) {
  const P = [[S[0][0], S[0][1], S[0][2]], [S[1][0], S[1][1], S[1][2]], [S[2][0], S[2][1], S[2][2]]];
  const d = P[0][0] * (P[1][1] * P[2][2] - P[1][2] * P[2][1]) - P[0][1] * (P[1][0] * P[2][2] - P[1][2] * P[2][0]) + P[0][2] * (P[1][0] * P[2][1] - P[1][1] * P[2][0]);
  if (!(d > 1e-18)) return NaN;
  const inv = [
    [P[1][1] * P[2][2] - P[1][2] * P[2][1], P[0][2] * P[2][1] - P[0][1] * P[2][2], P[0][1] * P[1][2] - P[0][2] * P[1][1]],
    [P[1][2] * P[2][0] - P[1][0] * P[2][2], P[0][0] * P[2][2] - P[0][2] * P[2][0], P[0][2] * P[1][0] - P[0][0] * P[1][2]],
    [P[1][0] * P[2][1] - P[1][1] * P[2][0], P[0][1] * P[2][0] - P[0][0] * P[2][1], P[0][0] * P[1][1] - P[0][1] * P[1][0]],
  ];
  let v = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) v += e[i] * (inv[i][j] / d) * e[j];
  return v;
}
function simControls(host) {
  const sl = document.createElement("div");
  host.appendChild(sl);
  slider(sl, { label: "range", min: 1.5, max: 6, step: 0.5, value: sim.range, unit: " m", decimals: 1, color: RED, onInput: (v) => { sim.range = v; } });
  slider(sl, { label: "noise", min: 0.5, max: 3, step: 0.25, value: sim.noise, unit: "×", decimals: 2, color: ORANGE, onInput: (v) => { sim.noise = v; } });
  slider(sl, { label: "model", min: 0.25, max: 3, step: 0.25, value: sim.assume, unit: "×", decimals: 2, color: BLUE, onInput: (v) => { sim.assume = v; } });
  const b = document.createElement("div");
  b.className = "btn-row";
  host.appendChild(b);
  const pb = button(b, sim.play ? "Pause" : "Play", () => { sim.play = 1 - sim.play; pb.textContent = sim.play ? "Pause" : "Play"; }, { primary: true });
  button(b, "Restart", () => { sim.seed++; resetSim(); });
}
function runLoop(refresh) {
  let fr = 0;
  startLoop((dt) => {
    const S = sim.st;
    if (sim.play && S.k < 3400) { S.acc += dt * sim.speed; let n = 0; while (S.acc >= DT && n++ < 6) { S.acc -= DT; stepSim(); } }
    if (fr++ % 8 === 0) refresh();
    stage.draw();
  });
}

function refresh1() {
  const S = sim.st, mu = S.F.mu, P = S.F.S;
  const err = Math.hypot(S.x[0] - mu[0], S.x[1] - mu[1]), sig = Math.hypot(Math.sqrt(P[0][0]), Math.sqrt(P[1][1]));
  const mean = S.neesN ? S.neesSum / S.neesN : NaN;
  panel.querySelector("#st1").innerHTML = statRows([
    ["t", `${num(S.k * DT, 0)} s`, `${S.ids.length} landmarks in the state (${mu.length} numbers)`],
    ["SLAM position error", `<span style="color:${err < 2 * sig ? GREEN : RED}">${num(err, 2)} m</span>`, `σ = ${num(sig, 2)} m, heading σ ${num(Math.sqrt(P[2][2]) / DEG, 1)}°`],
    ["dead reckoning error", `${num(Math.hypot(S.x[0] - S.dr[0], S.x[1] - S.dr[1]), 2)} m`, "the same odometry, no landmarks"],
    ["NEES of the pose", `${num(S.nees, 1)}`, `mean so far ${num(mean, 1)} (an honest filter averages 3)`],
    ["loop closure", S.closure ? `at ${num(S.closure.t, 1)} s` : "not yet", S.closure ? `σ ${num(S.closure.before, 2)} → ${num(S.closure.after, 2)} m in one step` : "after a lap, a pole from the start comes back into view"],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>EKF-SLAM, live</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot drives the loop at 4× real time, measuring range and bearing to every pole within range. One EKF estimates its pose and every pole it has seen. Ellipses are 2σ. "noise" scales the real odometry noise; "model" is the noise the filter assumes, relative to the real one.</p>
    <div id="c1"></div>
    <div id="st1"></div>
    <p class="note">Watch the red ellipse grow during the first lap, then collapse when an early pole comes back into view, and every blue ellipse shrink with it. Set "model" (the odometry noise the filter assumes, as a multiple of the real noise) below 1 and the NEES climbs; the error leaves the ellipse. Restart a few times: even with the right noise, some runs end overconfident, as section 6 of the lesson explains.</p>`;
  simControls(panel.querySelector("#c1"));
  stage.handles = [];
  caption.innerHTML = `<b>EKF-SLAM</b>: true poles +, estimates with 2σ ellipses, the <span style="color:${GREY}">true path</span>, the <span style="color:${BLUE}">SLAM estimate</span> and <span style="color:${ORANGE}">dead reckoning</span>.`;
  hint.textContent = "Change the range or the noise; Restart for new noise";
  if (!sim.st) resetSim();
  runLoop(refresh1);
}
function draw1(s) {
  if (s.fitted !== 1 && s.w > 50) { s.fitted = 1; fitView(s, -1, 21, -1, 15); }
  const S = sim.st, mu = S.F.mu, P = S.F.S;
  s.poly([...WP, WP[0]], { stroke: "#e4e7eb", width: 8, closed: false });
  for (const l of LMS) cross(s, l, 0.22, INK, 1.4);
  s.poly(ellipsePts([S.x[0], S.x[1]], sim.range ** 2, 0, sim.range ** 2, 1, 48), { stroke: RED, width: 0.8, alpha: 0.35, dash: [4, 4] });
  for (const i of S.obs) s.line([S.x[0], S.x[1]], LMS[i], { color: RED, width: 0.8, alpha: 0.4 });
  if (S.trail.length > 1) {
    s.poly(S.trail, { stroke: GREY, width: 1.2, closed: false });
    s.poly(S.dtrail, { stroke: ORANGE, width: 1.3, closed: false });
    s.poly(S.etrail, { stroke: BLUE, width: 1.5, closed: false });
  }
  for (let j = 0; j < S.ids.length; j++) {
    const a = 3 + 2 * j;
    s.poly(ellipsePts([mu[a], mu[a + 1]], P[a][a], P[a][a + 1], P[a + 1][a + 1], 2), { stroke: BLUE, fill: BLUE, alpha: 0.18, width: 1 });
    s.dot([mu[a], mu[a + 1]], { r: 3, color: BLUE });
  }
  s.poly(ellipsePts([mu[0], mu[1]], P[0][0], P[0][1], P[1][1], 2), { stroke: RED, fill: RED, alpha: 0.2, width: 1.5 });
  s.dot([S.x[0], S.x[1]], { r: 5, color: GREY });
  s.dot([mu[0], mu[1]], { r: 5, color: RED });
  s.line([mu[0], mu[1]], [mu[0] + 0.6 * Math.cos(mu[2]), mu[1] + 0.6 * Math.sin(mu[2])], { color: RED, width: 2.5 });
  s.dot([S.dr[0], S.dr[1]], { r: 4, color: ORANGE });
}

function corrStats() {
  const S = sim.st, mu = S.F.mu, P = S.F.S, n = S.ids.length;
  if (n < 2) return null;
  let cc = 0, m = 0, ab = 0, rel = 0;
  for (let i = 0; i < n; i++) {
    const a = 3 + 2 * i;
    ab += Math.sqrt(P[a][a] + P[a + 1][a + 1]);
    let bj = -1, bd = Infinity;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const b = 3 + 2 * j;
      cc += Math.abs(P[a][b] / Math.sqrt(P[a][a] * P[b][b])); m++;
      const d = Math.hypot(mu[a] - mu[b], mu[a + 1] - mu[b + 1]);
      if (d < bd) { bd = d; bj = j; }
    }
    const b = 3 + 2 * bj;
    rel += Math.sqrt(P[a][a] + P[b][b] - 2 * P[a][b] + P[a + 1][a + 1] + P[b + 1][b + 1] - 2 * P[a + 1][b + 1]);
  }
  return { cc: cc / m, ab: ab / n, rel: rel / n };
}
function refresh2() {
  const S = sim.st, c = corrStats();
  panel.querySelector("#st2").innerHTML = statRows([
    ["t", `${num(S.k * DT, 0)} s`, `${S.ids.length} landmarks: a ${S.F.mu.length} × ${S.F.mu.length} matrix`],
    ["mean |correlation|", c ? num(c.cc, 3) : "–", "between landmark x coordinates"],
    ["σ of a landmark", c ? `${num(c.ab, 3)} m` : "–", "mean, absolute"],
    ["σ to its nearest neighbour", c ? `<b>${num(c.rel, 3)} m</b>` : "–", "mean: the map's shape is known far better"],
    ["loop closure", S.closure ? `at ${num(S.closure.t, 1)} s` : "not yet", ""],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>The correlation matrix</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The same run as the Drive tab. Each entry is the correlation between two numbers of the state: the robot's x, y, θ, then each landmark's x and y in the order first seen. Red: errors move together; blue: they move opposite ways.</p>
    <div id="c2"></div>
    <div id="st2"></div>
    <p class="note">Early on, landmarks seen far apart in time are barely correlated. As the robot revisits them and the loop closes, the matrix saturates into a checkerboard: the landmarks' errors are shared, so the vector between neighbours is known to a few centimetres while each landmark's own σ stays tens of centimetres.</p>`;
  simControls(panel.querySelector("#c2"));
  stage.handles = [];
  caption.innerHTML = `<b>Correlation matrix</b> of the EKF-SLAM state: <span style="color:${RED}">+1</span> … 0 … <span style="color:${BLUE}">−1</span>.`;
  hint.textContent = "Let the run continue; restart to watch it fill in";
  if (!sim.st) resetSim();
  runLoop(refresh2);
}
function rdbu(v) {
  v = clamp(v, -1, 1);
  const t = Math.abs(v), base = v >= 0 ? [178, 24, 43] : [33, 102, 172];
  return `rgb(${Math.round(255 + (base[0] - 255) * t)},${Math.round(255 + (base[1] - 255) * t)},${Math.round(255 + (base[2] - 255) * t)})`;
}
function draw2(s) {
  const { ctx, w: W, h: H } = s, S = sim.st, P = S.F.S, n = P.length;
  const size = Math.min(W - 80, H - 100), cell = size / Math.max(n, 9), x0 = (W - cell * n) / 2 + 10, y0 = 84;
  const sd = P.map((r, i) => Math.sqrt(Math.max(r[i], 1e-18)));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    ctx.fillStyle = rdbu(P[i][j] / (sd[i] * sd[j]));
    ctx.fillRect(x0 + j * cell, y0 + i * cell, Math.ceil(cell), Math.ceil(cell));
  }
  ctx.strokeStyle = INK; ctx.lineWidth = 1.2;
  ctx.strokeRect(x0, y0, cell * n, cell * n);
  if (n > 3) { ctx.beginPath(); ctx.moveTo(x0 + 3 * cell, y0); ctx.lineTo(x0 + 3 * cell, y0 + n * cell); ctx.moveTo(x0, y0 + 3 * cell); ctx.lineTo(x0 + n * cell, y0 + 3 * cell); ctx.stroke(); }
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "center";
  ctx.fillText("robot", x0 + 1.5 * cell, y0 - 6);
  if (n > 3) ctx.fillText(`landmarks 1 … ${(n - 3) / 2}, in the order first seen`, x0 + (3 + (n - 3) / 2) * cell, y0 - 6);
}

// ==========================================================================
// Tab 3: data association

const BASE3 = [[2.0, 1.4], [3.2, -0.6], [4.4, 1.6], [2.6, -2.4], [5.2, -1.8], [1.6, 3.0], [4.0, 3.4], [5.6, 0.4]];
const TWIN_DIR = [1.9, 0.3, 2.6, 4.1, 1.0, 5.2, 3.3, 2.2];
const t3 = { gap: 0.8, herr: 6, hsig: 4, mode: 1, fit: true };
function scene3() {
  const truth = [];
  BASE3.forEach((p, i) => { truth.push(p); truth.push([p[0] + t3.gap * Math.cos(TWIN_DIR[i]), p[1] + t3.gap * Math.sin(TWIN_DIR[i])]); });
  const est = [0, 0, t3.herr * DEG], Srr = [[0.1 ** 2, 0, 0], [0, 0.1 ** 2, 0], [0, 0, (t3.hsig * DEG) ** 2]], SL = 0.05 ** 2;
  const z = truth.map((l) => [Math.hypot(l[0], l[1]), Math.atan2(l[1], l[0])]);        // the true pose is (0, 0, 0)
  const proj = z.map(([r, b]) => [est[0] + r * Math.cos(est[2] + b), est[1] + r * Math.sin(est[2] + b)]);
  // per landmark: the gate in measurement space, and its world-space picture
  const F = { mu: [...est], S: [] };
  truth.forEach((l) => F.mu.push(l[0], l[1]));
  const n = F.mu.length;
  F.S = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? (i < 3 ? Srr[i][i] : SL) : 0)));
  const gates = truth.map((l) => {
    const dx = l[0] - est[0], dy = l[1] - est[1], r = Math.hypot(dx, dy), a = Math.atan2(dy, dx), c = Math.cos(a), s = Math.sin(a);
    const Gr = [[1, 0, -r * s], [0, 1, r * c]], Gz = [[c, -r * s], [s, r * c]];
    const C = [[SL, 0], [0, SL]];
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
      for (let k = 0; k < 3; k++) C[i][j] += Gr[i][k] * Srr[k][k] * Gr[j][k];
      C[i][j] += Gz[i][0] * Gz[j][0] * SR * SR + Gz[i][1] * Gz[j][1] * SB * SB;
    }
    return C;
  });
  const res = z.map((zz, i) => {
    let ej = -1, ed = Infinity;
    truth.forEach((l, j) => { const d = Math.hypot(proj[i][0] - l[0], proj[i][1] - l[1]); if (d < ed) { ed = d; ej = j; } });
    const d2 = truth.map((_, j) => mahal2(F, zz, j));
    const order = d2.map((d, j) => [d, j]).sort((a, b) => a[0] - b[0]);
    return {
      euclid: ed < 1 ? ej : -1,
      mahal: order[0][0] < 9.21 ? order[0][1] : -1,
      ambiguous: order[0][0] < 9.21 && order[1][0] < 9.21,
      d2: order[0][0],
    };
  });
  return { truth, est, proj, gates, res };
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Which landmark was that?</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot (at the origin, facing +x) sees 16 poles in 8 close pairs. Its estimate of its own heading is wrong by "error", and "σ" is the heading uncertainty it believes it has; "gap" separates each pair. Each measurement is projected into the map from the <i>estimated</i> pose (○) and matched to a pole.</p>
    <div class="btn-row" id="m3"></div>
    <div id="sl3"></div>
    <div id="st3"></div>
    <p class="note">A heading error swings far measurements sideways onto the twin. Euclidean matching takes the nearest pole and gets them wrong. Mahalanobis matching knows the uncertainty is stretched across the beam, so its gates (ellipses) follow the swing. Set the believed σ much smaller than the real error and it fails too: gating is only as good as the covariance.</p>`;
  segmented(panel.querySelector("#m3"), ["Euclidean (1 m)", "Mahalanobis (gated)"], t3.mode, (i) => { t3.mode = i; refresh3(); stage.draw(); });
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "error", min: -15, max: 15, step: 1, value: t3.herr, unit: "°", decimals: 0, color: RED, onInput: (v) => { t3.herr = v; refresh3(); stage.draw(); } });
  slider(sl, { label: "σ", min: 0.5, max: 12, step: 0.5, value: t3.hsig, unit: "°", decimals: 1, color: BLUE, onInput: (v) => { t3.hsig = v; refresh3(); stage.draw(); } });
  slider(sl, { label: "gap", min: 0.3, max: 2, step: 0.1, value: t3.gap, unit: " m", decimals: 1, color: GREY, onInput: (v) => { t3.gap = v; refresh3(); stage.draw(); } });
  stage.handles = [];
  caption.innerHTML = `<b>Data association</b>: poles +, measurements projected from the estimated pose ○, matched <span style="color:${GREEN}">correctly</span>, <span style="color:${RED}">wrongly</span>, or <span style="color:${ORANGE}">called new</span>.`;
  hint.textContent = "Change the heading error, the believed σ and the gap";
  refresh3();
}
function refresh3() {
  const sc = scene3(), r = sc.res, count = (key) => r.filter((x, i) => x[key] >= 0 && x[key] !== i).length, nw = (key) => r.filter((x) => x[key] < 0).length;
  t3.sc = sc;
  panel.querySelector("#st3").innerHTML = statRows([
    ["", "Euclidean", "Mahalanobis"],
    ["wrong matches", `<span style="color:${count("euclid") ? RED : GREEN}">${count("euclid")} of 16</span>`, `<span style="color:${count("mahal") ? RED : GREEN}">${count("mahal")} of 16</span>`],
    ["called new", `${nw("euclid")}`, `${nw("mahal")}`],
    ["ambiguous", "", `${r.filter((x) => x.ambiguous).length} with two poles inside the gate`],
  ]);
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -0.8, 7.2, -4.4, 5.4); }
  const sc = t3.sc || scene3(), key = t3.mode ? "mahal" : "euclid";
  for (let x = -1; x <= 7; x++) s.line([x, -4.4], [x, 5.4], { color: "#eef0f3", width: 1 });
  for (let y = -4; y <= 5; y++) s.line([-1, y], [7.2, y], { color: "#eef0f3", width: 1 });
  sc.truth.forEach((l, j) => {
    if (t3.mode) { const C = sc.gates[j]; s.poly(ellipsePts(l, C[0][0], C[0][1], C[1][1], Math.sqrt(9.21)), { stroke: BLUE, width: 0.8, alpha: 0.16, fill: BLUE }); }
    else s.poly(ellipsePts(l, 1, 0, 1, 1), { stroke: GREY, width: 0.6, alpha: 0.5, dash: [3, 3] });
  });
  sc.truth.forEach((l) => cross(s, l, 0.14, INK, 1.6));
  sc.proj.forEach((p, i) => {
    const j = sc.res[i][key], col = j < 0 ? ORANGE : j === i ? GREEN : RED;
    if (j >= 0) s.line(p, sc.truth[j], { color: col, width: 1.6 });
    s.dot(p, { r: 4.5, color: "#fff", stroke: col });
  });
  s.dot([0, 0], { r: 6, color: INK });
  s.line([0, 0], [0.7, 0], { color: GREY, width: 2, dash: [3, 3] });
  s.line([0, 0], [0.7 * Math.cos(t3.herr * DEG), 0.7 * Math.sin(t3.herr * DEG)], { color: RED, width: 2.5 });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Drive", "Matrix", "Association"], (i) => {
  stopLoop();
  tab = i;
  stage.fitted = 0;
  t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#matrix": 1, "#association": 2 }[location.hash] ?? 0);
reportHeight();
