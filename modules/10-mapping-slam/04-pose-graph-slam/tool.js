// Pose Graph Lab: Lesson 10.4
//   Tab 1  "Optimise"  two laps of a track as a pose graph from noisy odometry; loop closures on or off;
//                      Gauss-Newton one iteration at a time; drag any pose and let the graph pull it back
//   Tab 2  "Outliers"  false loop closures: least squares against the Cauchy kernel, edges coloured by weight
//   Tab 3  "Sparsity"  the information matrix H, block by block

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], minScale: 2 });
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
  g.u = u;
  return g;
}

// ------------------------------------------------------------------ SE(2)
const compose = (a, b) => { const c = Math.cos(a[2]), s = Math.sin(a[2]); return [a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])]; };
const inverse = ([x, y, th]) => { const c = Math.cos(th), s = Math.sin(th); return [-(c * x + s * y), s * x - c * y, -th]; };
const rel = (a, b) => compose(inverse(a), b);

// ------------------------------------------------------------------ the graph
const PER_LAP = 30, LAPS = 2, N = PER_LAP * LAPS;
const SXY = 0.05, SLC = [0.05, 0.05, 1 * DEG];
function trackPose(s, r) {
  // a stadium: straights of length 4 at y = ±r, half-circles of radius r centred at x = ±2
  const L = 8 + 2 * Math.PI * r;
  s = ((s % L) + L) % L;
  if (s < 4) return [-2 + s, -r, 0];
  s -= 4;
  if (s < Math.PI * r) { const a = -Math.PI / 2 + s / r; return [2 + r * Math.cos(a), r * Math.sin(a), wrap(a + Math.PI / 2)]; }
  s -= Math.PI * r;
  if (s < 4) return [2 - s, r, Math.PI];
  s -= 4;
  const a = Math.PI / 2 + s / r;
  return [-2 + r * Math.cos(a), r * Math.sin(a), wrap(a + Math.PI / 2)];
}
const G = { sth: 3, seed: 1, closures: true, falses: [], robust: 1, truth: [], odo: [], lc: [], est: [], it: 0, chi: NaN, w: null };
function buildGraph() {
  const g = gauss(500 + G.seed);
  G.truth = [];
  for (let k = 0; k < N; k++) {
    const lap = Math.floor(k / PER_LAP), r = 3 - 0.35 * lap, L = 8 + 2 * Math.PI * r;
    G.truth.push(trackPose(((k % PER_LAP) / PER_LAP) * L, r));
  }
  const sth = G.sth * DEG;
  G.odo = [];
  for (let k = 0; k < N - 1; k++) {
    const z = rel(G.truth[k], G.truth[k + 1]);
    G.odo.push({ i: k, j: k + 1, z: [z[0] + SXY * g(), z[1] + SXY * g(), wrap(z[2] + sth * g())], om: [1 / SXY ** 2, 1 / SXY ** 2, 1 / sth ** 2], kind: "odo" });
  }
  G.lc = [];
  for (let k = 0; k < PER_LAP; k += 3) {
    const j = k + PER_LAP, z = rel(G.truth[k], G.truth[j]);
    G.lc.push({ i: k, j, z: [z[0] + SLC[0] * g(), z[1] + SLC[1] * g(), wrap(z[2] + SLC[2] * g())], om: SLC.map((s) => 1 / s ** 2), kind: "lc" });
  }
  G.falses = [];
  resetEst();
}
function resetEst() {
  G.est = [G.truth[0].slice()];
  for (const e of G.odo) G.est.push(compose(G.est[G.est.length - 1], e.z));
  G.it = 0; G.w = null;
  G.chi = chi2().total;
}
function edges() { return [...G.odo, ...(G.closures ? G.lc : []), ...G.falses]; }
function errJac(xi, xj, z) {
  const ci = Math.cos(xi[2]), si = Math.sin(xi[2]), cz = Math.cos(z[2]), sz = Math.sin(z[2]);
  const dx = xj[0] - xi[0], dy = xj[1] - xi[1];
  const ax = ci * dx + si * dy - z[0], ay = -si * dx + ci * dy - z[1];          // R_iᵀ(t_j − t_i) − t_z
  const e = [cz * ax + sz * ay, -sz * ax + cz * ay, wrap(xj[2] - xi[2] - z[2])];
  // RzᵀRiᵀ = R(−(θi + θz))
  const c = Math.cos(xi[2] + z[2]), s = Math.sin(xi[2] + z[2]);
  const M = [[c, s], [-s, c]];
  const dRx = -si * dx + ci * dy, dRy = -ci * dx - si * dy;                      // (dRiᵀ/dθ)(t_j − t_i)
  const A = [[-M[0][0], -M[0][1], cz * dRx + sz * dRy], [-M[1][0], -M[1][1], -sz * dRx + cz * dRy], [0, 0, -1]];
  const B = [[M[0][0], M[0][1], 0], [M[1][0], M[1][1], 0], [0, 0, 1]];
  return { e, A, B };
}
function chi2() {
  const per = edges().map((ed) => { const { e } = errJac(G.est[ed.i], G.est[ed.j], ed.z); return ed.om[0] * e[0] ** 2 + ed.om[1] * e[1] ** 2 + ed.om[2] * e[2] ** 2; });
  return { per, total: per.reduce((a, b) => a + b, 0) };
}
function gnStep() {
  const E = edges(), n = 3 * N;
  const per = chi2().per;
  G.w = G.robust ? per.map((c) => 1 / (1 + c / 9)) : per.map(() => 1);
  const H = Array.from({ length: n }, () => new Float64Array(n)), b = new Float64Array(n);
  E.forEach((ed, k) => {
    const { e, A, B } = errJac(G.est[ed.i], G.est[ed.j], ed.z), w = G.w[k];
    const blocks = [[ed.i, A], [ed.j, B]];
    for (const [p, P] of blocks) {
      for (let r = 0; r < 3; r++) {
        let g = 0;
        for (let t = 0; t < 3; t++) g += P[t][r] * w * ed.om[t] * e[t];
        b[3 * p + r] += g;
      }
      for (const [q, Q] of blocks) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let t = 0; t < 3; t++) v += P[t][r] * w * ed.om[t] * Q[t][c];
        H[3 * p + r][3 * q + c] += v;
      }
    }
  });
  for (let r = 0; r < 3; r++) H[r][r] += 1e8;
  const dx = cholSolve(H, b.map((v) => -v));
  for (let k = 1; k < N; k++) { G.est[k][0] += dx[3 * k]; G.est[k][1] += dx[3 * k + 1]; G.est[k][2] = wrap(G.est[k][2] + dx[3 * k + 2]); }
  G.it++;
  G.chi = chi2().total;
  return Math.max(...Array.from(dx, Math.abs));
}
function cholSolve(A, b) {
  const n = b.length, L = A.map((r) => Float64Array.from(r));
  for (let j = 0; j < n; j++) {
    let d = L[j][j];
    for (let k = 0; k < j; k++) d -= L[j][k] * L[j][k];
    d = Math.sqrt(Math.max(d, 1e-12));
    L[j][j] = d;
    for (let i = j + 1; i < n; i++) {
      let v = L[i][j];
      const Li = L[i], Lj = L[j];
      for (let k = 0; k < j; k++) v -= Li[k] * Lj[k];
      L[i][j] = v / d;
    }
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) { let v = b[i]; for (let k = 0; k < i; k++) v -= L[i][k] * y[k]; y[i] = v / L[i][i]; }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) { let v = y[i]; for (let k = i + 1; k < n; k++) v -= L[k][i] * x[k]; x[i] = v / L[i][i]; }
  return x;
}
function optimizeAll(maxIt = 25) { for (let k = 0; k < maxIt; k++) if (gnStep() < 1e-6) break; }
function rmsErr() {
  let s = 0;
  for (let k = 0; k < N; k++) s += (G.est[k][0] - G.truth[k][0]) ** 2 + (G.est[k][1] - G.truth[k][1]) ** 2;
  return Math.sqrt(s / N);
}
function dof() { return 3 * edges().length - 3 * (N - 1); }
function addFalse() {
  const g = gauss(900 + G.falses.length * 31 + G.seed * 7);
  for (let tries = 0; tries < 200; tries++) {
    const i = Math.floor(g.u() * N), j = Math.floor(g.u() * N);
    if (Math.abs(i - j) < 8) continue;
    const d = Math.hypot(G.truth[i][0] - G.truth[j][0], G.truth[i][1] - G.truth[j][1]);
    if (d < 3) continue;
    G.falses.push({ i: Math.min(i, j), j: Math.max(i, j), z: [0.2 * g(), 0.2 * g(), 0], om: SLC.map((s) => 1 / s ** 2), kind: "false" });
    return;
  }
}

// ------------------------------------------------------------------ drawing the graph
function heat(v) { // 0 → green, 1 → red
  v = clamp(v, 0, 1);
  const a = [42, 157, 111], b = [209, 36, 47];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * v)},${Math.round(a[1] + (b[1] - a[1]) * v)},${Math.round(a[2] + (b[2] - a[2]) * v)})`;
}
function drawGraph(s, colorBy) {
  if (s.fitted !== 1 && s.w > 50) { s.fitted = 1; fitView(s, -6.5, 6.5, -5.2, 5.2); }
  s.poly(G.truth.slice(0, PER_LAP), { stroke: "#e2e5ea", width: 6, closed: true });
  s.poly(G.truth.slice(PER_LAP), { stroke: "#e2e5ea", width: 6, closed: true });
  const E = edges(), per = chi2().per;
  E.forEach((ed, k) => {
    const a = G.est[ed.i], b = G.est[ed.j];
    let col, width = 1.6, dash = null, alpha = 1;
    if (colorBy === "weight" && G.w && G.w.length === E.length) {
      const w = G.w[k];
      col = heat(1 - w); alpha = 0.25 + 0.75 * w;
      width = ed.kind === "odo" ? 1.6 : 2;
    } else {
      col = heat(Math.sqrt(per[k] / 3) / 4);
    }
    if (ed.kind !== "odo") dash = ed.kind === "false" ? [5, 4] : [2, 3];
    s.line([a[0], a[1]], [b[0], b[1]], { color: col, width, dash, alpha });
  });
  for (let k = 0; k < N; k++) {
    const p = G.est[k];
    s.line([p[0], p[1]], [p[0] + 0.3 * Math.cos(p[2]), p[1] + 0.3 * Math.sin(p[2])], { color: INK, width: 1.2 });
    s.dot([p[0], p[1]], { r: k === 0 ? 6 : 3.5, color: k === 0 ? INK : k < PER_LAP ? BLUE : ORANGE });
  }
}

// ==========================================================================
// Tab 1: optimise

function refresh1() {
  panel.querySelector("#st1").innerHTML = statRows([
    ["iteration", `${G.it}`, `${N} poses, ${edges().length} edges (${G.closures ? G.lc.length : 0} loop closures)`],
    ["χ²", num(G.chi, 1), `${dof()} degrees of freedom: a converged, honest graph ends near this`],
    ["position error", `<b>${num(rmsErr(), 3)} m</b>`, "RMS against the truth (pose 0 is the anchor)"],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Springs between poses</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Two laps of a track (blue, then orange), one pose every metre, placed by chaining noisy odometry. Every edge is a spring: solid lines are odometry, dotted lines loop closures from lap 2 back to lap 1. Colour shows how stretched each spring is (green relaxed, red strained). The black pose is the anchor.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div class="btn-row" id="b1b"></div>
    <div id="st1"></div>
    <p class="note">Without loop closures the odometry chain is already the answer: there is nothing to fix. Turn them on: the springs go red, and two or three iterations pull both laps into place. Then drag any pose away and run to convergence again.</p>`;
  slider(panel.querySelector("#sl1"), { label: "odometry", min: 0.5, max: 8, step: 0.5, value: G.sth, unit: "°", decimals: 1, color: ORANGE, onInput: (v) => { G.sth = v; buildGraph(); setHandles(); refresh1(); } });
  const b = panel.querySelector("#b1");
  button(b, "One iteration", () => { gnStep(); refresh1(); stage.draw(); }, { primary: true });
  button(b, "Run to convergence", () => { optimizeAll(); refresh1(); stage.draw(); });
  button(b, "Reset to odometry", () => { resetEst(); refresh1(); stage.draw(); });
  const b2 = panel.querySelector("#b1b");
  const cb = button(b2, G.closures ? "Loop closures: on" : "Loop closures: off", () => { G.closures = !G.closures; cb.textContent = G.closures ? "Loop closures: on" : "Loop closures: off"; G.chi = chi2().total; refresh1(); stage.draw(); });
  button(b2, "New noise", () => { G.seed++; buildGraph(); setHandles(); refresh1(); stage.draw(); });
  caption.innerHTML = `<b>Pose graph</b>: lap 1 <span style="color:${BLUE}">●</span>, lap 2 <span style="color:${ORANGE}">●</span>, the true track in grey; springs coloured from <span style="color:${GREEN}">relaxed</span> to <span style="color:${RED}">strained</span>.`;
  hint.textContent = "One iteration, or run to convergence; drag any pose out of place";
  setHandles();
  G.robust = 0;
  refresh1();
}
function setHandles() {
  stage.handles = [];
  if (tab !== 0) return;
  for (let k = 1; k < N; k++) stage.addHandle({ get: () => [G.est[k][0], G.est[k][1]], set: (p) => { G.est[k][0] = p[0]; G.est[k][1] = p[1]; G.chi = chi2().total; refresh1(); }, color: "rgba(0,0,0,0)", radius: 7 });
}

// ==========================================================================
// Tab 2: outliers

function refresh2() {
  const nf = G.falses.length, E = edges();
  const wf = G.w && G.w.length === E.length ? G.w.slice(E.length - nf) : [];
  const wt = G.w && G.w.length === E.length ? G.w.slice(G.odo.length, G.odo.length + G.lc.length) : [];
  panel.querySelector("#st2").innerHTML = statRows([
    ["false closures", `${nf}`, nf ? "places more than 3 m apart claimed to coincide" : "add some"],
    ["position error", `<b style="color:${rmsErr() < 0.6 ? GREEN : RED}">${num(rmsErr(), 3)} m</b>`, `after optimising from odometry (${G.it} iterations)`],
    ["weights of false closures", wf.length && G.robust ? `max ${num(Math.max(...wf), 4)}` : "1 (least squares)", ""],
    ["weights of true closures", wt.length && G.robust ? `min ${num(Math.min(...wt), 3)}` : "1 (least squares)", ""],
  ]);
}
function rerun2() { resetEst(); optimizeAll(30); refresh2(); stage.draw(); }
function buildTab2() {
  stopLoop();
  G.closures = true;
  panel.innerHTML = `
    <h2>When a loop closure lies</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The same graph, optimised from odometry every time you change something. A false loop closure (dashed) claims two distant poses are at the same place. Edges are coloured by their weight in the final iteration: green is full weight, red is ignored.</p>
    <div class="btn-row" id="m2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">One false closure is enough to crumple the least-squares map. The Cauchy kernel reweights every edge by how well it fits (w = 1 / (1 + χ²/9)): the true closures agree with each other and keep their weight; the false ones fade to almost nothing. Add enough of them and even the kernel can be outvoted.</p>`;
  segmented(panel.querySelector("#m2"), ["Least squares", "Cauchy kernel"], G.robust, (i) => { G.robust = i; rerun2(); });
  const b = panel.querySelector("#b2");
  button(b, "Add a false closure", () => { addFalse(); rerun2(); }, { primary: true });
  button(b, "Remove them", () => { G.falses = []; rerun2(); });
  stage.handles = [];
  caption.innerHTML = `<b>Robust optimisation</b>: edges coloured by weight, from <span style="color:${GREEN}">1</span> to <span style="color:${RED}">0</span>; false closures dashed.`;
  hint.textContent = "Add false closures; switch the kernel";
  if (G.robust === undefined) G.robust = 1;
  rerun2();
}

// ==========================================================================
// Tab 3: sparsity

function refresh3() {
  const E = edges(), blocks = new Set();
  for (let k = 0; k < N; k++) blocks.add(`${k},${k}`);
  for (const e of E) { blocks.add(`${e.i},${e.j}`); blocks.add(`${e.j},${e.i}`); }
  const nnz = blocks.size * 9, n = 3 * N;
  panel.querySelector("#st3").innerHTML = statRows([
    ["H", `${n} × ${n}`, `${n * n} entries`],
    ["non-zero blocks", `${blocks.size} of ${N * N}`, `${num((100 * nnz) / (n * n), 1)} % of the entries (at most)`],
    ["edges", `${E.length}`, `${G.odo.length} odometry, ${G.closures ? G.lc.length : 0} loop closures, ${G.falses.length} false`],
  ]);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>The information matrix</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">H has a 3 × 3 block for every pair of poses. A block is non-zero only on the diagonal and where an edge joins two poses: odometry fills the band next to the diagonal, each loop closure adds one block (and its mirror) far from it.</p>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">With thousands of poses, H stays almost empty, and a sparse Cholesky factorisation solves it in a time that grows roughly with the number of edges, not with the cube of the number of poses. EKF-SLAM's covariance, by contrast, is dense.</p>`;
  const b = panel.querySelector("#b3");
  const cb = button(b, G.closures ? "Loop closures: on" : "Loop closures: off", () => { G.closures = !G.closures; cb.textContent = G.closures ? "Loop closures: on" : "Loop closures: off"; refresh3(); stage.draw(); });
  stage.handles = [];
  caption.innerHTML = `<b>Sparsity of H</b>: diagonal blocks, <span style="color:${INK}">odometry</span>, <span style="color:${GREEN}">loop closures</span>, <span style="color:${RED}">false closures</span>.`;
  hint.textContent = "Toggle the loop closures";
  refresh3();
}
function draw3(s) {
  const { ctx, w: W, h: H } = s, size = Math.min(W - 60, H - 110), c = size / N, x0 = (W - size) / 2, y0 = 92;
  ctx.fillStyle = "#fafbfc"; ctx.fillRect(x0, y0, size, size);
  const fill = (i, j, col) => { ctx.fillStyle = col; ctx.fillRect(x0 + j * c, y0 + i * c, Math.max(c - 0.5, 1), Math.max(c - 0.5, 1)); };
  for (let k = 0; k < N; k++) fill(k, k, "#4a525c");
  for (const e of edges()) {
    const col = e.kind === "odo" ? INK : e.kind === "lc" ? GREEN : RED;
    fill(e.i, e.j, col); fill(e.j, e.i, col);
  }
  ctx.strokeStyle = GREY; ctx.lineWidth = 1; ctx.strokeRect(x0, y0, size, size);
  ctx.strokeStyle = "#cfd4da"; ctx.beginPath(); ctx.moveTo(x0 + PER_LAP * c, y0); ctx.lineTo(x0 + PER_LAP * c, y0 + size); ctx.moveTo(x0, y0 + PER_LAP * c); ctx.lineTo(x0 + size, y0 + PER_LAP * c); ctx.stroke();
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "center";
  ctx.fillText("lap 1 poses", x0 + (PER_LAP / 2) * c, y0 - 6);
  ctx.fillText("lap 2 poses", x0 + (1.5 * PER_LAP) * c, y0 - 6);
}

// ==========================================================================

stage.onDraw = (s) => (tab === 2 ? draw3(s) : drawGraph(s, tab === 1 ? "weight" : "strain"));
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Optimise", "Outliers", "Sparsity"], (i) => {
  stopLoop();
  tab = i;
  stage.fitted = 0;
  if (i === 1) G.robust = 1;
  builders[i]();
  stage.draw();
});

buildGraph();
selectTab({ "#outliers": 1, "#sparsity": 2 }[location.hash] ?? 0);
reportHeight();
