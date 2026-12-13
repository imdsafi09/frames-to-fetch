// MPC Lab: Lesson 13.1
//   Tab 1  "Horizon"    a block on a rail driven to a target next to a wall: the plan redrawn every step, the horizon,
//                       the force and speed limits and the terminal cost
//   Tab 2  "Cart-pole"  clipped LQR and MPC side by side on a short track, with shoves and hard or soft track limits
//   Tab 3  "Obstacles"  a wheeled robot among draggable obstacles: linearized MPC with half-plane constraints

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, toggle, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", GREY = "#9aa2ad";
let tab = 0;

// ------------------------------------------------------------------ linear algebra (dense, small)
const zeros = (r, c) => Array.from({ length: r }, () => new Float64Array(c));
const eye = (n) => { const M = zeros(n, n); for (let i = 0; i < n; i++) M[i][i] = 1; return M; };
function mm(A, B) {
  const r = A.length, k = B.length, c = B[0].length, C = zeros(r, c);
  for (let i = 0; i < r; i++) { const Ai = A[i], Ci = C[i]; for (let p = 0; p < k; p++) { const a = Ai[p]; if (a === 0) continue; const Bp = B[p]; for (let j = 0; j < c; j++) Ci[j] += a * Bp[j]; } }
  return C;
}
const mv = (A, x) => A.map((r) => { let s = 0; for (let j = 0; j < x.length; j++) s += r[j] * x[j]; return s; });
const tr = (A) => { const C = zeros(A[0].length, A.length); A.forEach((r, i) => r.forEach((v, j) => (C[j][i] = v))); return C; };
const madd = (A, B, s = 1) => A.map((r, i) => r.map((v, j) => v + s * B[i][j]));
const rows = (A, idx) => idx.map((i) => A[i]);
function blockDiag(blocks) {
  const R = blocks.reduce((s, b) => s + b.length, 0), Cn = blocks.reduce((s, b) => s + b[0].length, 0), M = zeros(R, Cn);
  let r = 0, c = 0;
  for (const b of blocks) { b.forEach((row, i) => row.forEach((v, j) => (M[r + i][c + j] = v))); r += b.length; c += b[0].length; }
  return M;
}
const vstack = (...Ms) => Ms.flat();
const hstack = (...Ms) => Ms[0].map((_, i) => Float64Array.from(Ms.flatMap((M) => Array.from(M[i]))));
function solve(A, b) {                                   // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r) => Float64Array.from(r)), x = Float64Array.from(b);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-300) throw new Error("singular");
    [M[c], M[p]] = [M[p], M[c]]; [x[c], x[p]] = [x[p], x[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; if (f === 0) continue; for (let k = c; k < n; k++) M[r][k] -= f * M[c][k]; x[r] -= f * x[c]; }
  }
  for (let c = n - 1; c >= 0; c--) { let s = x[c]; for (let k = c + 1; k < n; k++) s -= M[c][k] * x[k]; x[c] = s / M[c][c]; }
  return x;
}
// minimize 1/2 z'Hz + f'z subject to lo <= Gz <= hi: a primal-dual interior-point method (Mehrotra), as in the sim
function qp(H, f, G, lo, hi, tolRel = 1e-7, maxIt = 40) {
  const A = [], b = [];
  G.forEach((g, i) => { if (isFinite(hi[i])) { A.push(g); b.push(hi[i]); } if (isFinite(lo[i])) { A.push(g.map((v) => -v)); b.push(-lo[i]); } });
  const nz = f.length, nc = b.length;
  let z = new Float64Array(nz), s = b.map((v) => Math.max(v, 1)), lam = new Float64Array(nc).fill(1);
  const tol = tolRel * Math.max(1, ...f.map(Math.abs), ...b.map(Math.abs));
  const At = tr(A);
  for (let it = 1; it <= maxIt; it++) {
    const Az = mv(A, z), rd = mv(H, z).map((v, i) => v + f[i] + mv([At[i]], lam)[0]), rp = Az.map((v, i) => v + s[i] - b[i]);
    let mu = 0; for (let i = 0; i < nc; i++) mu += s[i] * lam[i]; mu /= Math.max(nc, 1);
    if (Math.max(...rd.map(Math.abs)) < tol && Math.max(0, ...rp.map(Math.abs)) < tol && mu < tol) return { z, it, ok: true };
    const D = lam.map((l, i) => l / s[i]), M = H.map((r) => Float64Array.from(r));
    for (let i = 0; i < nc; i++) { const a = A[i], d = D[i]; for (let p = 0; p < nz; p++) { const ap = a[p] * d; if (ap === 0) continue; for (let q = 0; q < nz; q++) M[p][q] += ap * a[q]; } }
    for (let p = 0; p < nz; p++) M[p][p] += 1e-10;
    const step = (rc) => {
      const t = rc.map((v, i) => (-v + lam[i] * rp[i]) / s[i]);
      const rhs = rd.map((v, p) => { let acc = -v; for (let i = 0; i < nc; i++) acc -= A[i][p] * t[i]; return acc; });
      const dz = solve(M, rhs), Adz = mv(A, dz), ds = rp.map((v, i) => -v - Adz[i]), dl = ds.map((v, i) => (-rc[i] - lam[i] * v) / s[i]);
      return [dz, ds, dl];
    };
    const maxStep = (v, dv) => { let a = 1; for (let i = 0; i < v.length; i++) if (dv[i] < 0) a = Math.min(a, -v[i] / dv[i]); return a; };
    let dz, ds, dl;
    try { [dz, ds, dl] = step(s.map((v, i) => v * lam[i])); } catch (e) { return { z, it, ok: false }; }
    const aa = Math.min(maxStep(s, ds), maxStep(lam, dl));
    let muAff = 0; for (let i = 0; i < nc; i++) muAff += (s[i] + aa * ds[i]) * (lam[i] + aa * dl[i]); muAff /= Math.max(nc, 1);
    const sig = (muAff / mu) ** 3;
    try { [dz, ds, dl] = step(s.map((v, i) => v * lam[i] + ds[i] * dl[i] - sig * mu)); } catch (e) { return { z, it, ok: false }; }
    const a = 0.99 * Math.min(maxStep(s, ds), maxStep(lam, dl));
    z = z.map((v, i) => v + a * dz[i]); s = s.map((v, i) => v + a * ds[i]); lam = lam.map((v, i) => v + a * dl[i]);
  }
  return { z, it: maxIt, ok: false };
}
function predictionMatrices(A, B, N) {
  const n = A.length, m = B[0].length, Phi = zeros(N * n, n), Gam = zeros(N * n, N * m), pw = [];
  let Ak = eye(n);
  for (let k = 0; k < N; k++) { pw.push(mm(Ak, B)); Ak = mm(A, Ak); for (let i = 0; i < n; i++) Phi[k * n + i] = Float64Array.from(Ak[i]); }
  for (let k = 0; k < N; k++) for (let j = 0; j <= k; j++) for (let i = 0; i < n; i++) for (let q = 0; q < m; q++) Gam[k * n + i][j * m + q] = pw[k - j][i][q];
  return { Phi, Gam };
}
function dlqr(A, B, Q, R) {                               // single input
  let P = Q.map((r) => Float64Array.from(r)), K;
  for (let it = 0; it < 20000; it++) {
    const PB = mm(P, B), s = R + mm(tr(B), PB)[0][0];
    K = [mm(tr(PB), A)[0].map((v) => v / s)];
    const Pn = madd(Q, mm(mm(tr(A), P), madd(A, mm(B, K), -1)));
    let d = 0; Pn.forEach((r, i) => r.forEach((v, j) => (d = Math.max(d, Math.abs(v - P[i][j])))));
    P = Pn.map((r, i) => r.map((v, j) => 0.5 * (v + Pn[j][i])));
    if (d < 1e-11) break;
  }
  return { K, P };
}
let gen = 0;
function startLoop(stepFn, dt) {
  const my = ++gen; let last = performance.now(), acc = 0;
  const frame = (t) => {
    if (my !== gen) return;
    acc += Math.min(0.1, (t - last) / 1000); last = t;
    let n = 0;
    while (acc >= dt && n < 4) { if (stepFn() === false) { stopLoop(); break; } acc -= dt; n++; }
    stage.draw();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
function stopLoop() { gen++; }
const stats = (rowsArr) => `<div class="stats">${rowsArr.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
function plotFrame(ctx, x, y, w, h, title) {
  ctx.fillStyle = "#f6f7f9"; ctx.fillRect(x, y, w, h); ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(x, y, w, h);
  ctx.font = "600 11px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText(title, x, y - 4);
}

// ==========================================================================
// Tab 1: the receding horizon on a double integrator

const DT1 = 0.1, T1 = 10;
const A1 = [[1, DT1], [0, 1]], B1 = [[DT1 * DT1 / 2], [DT1]];
const Q1 = [[10, 0], [0, 1]], R1 = 1;
const S1 = { N: 15, umax: 1, vmax: 2.5, wall: 3.4, target: 3.0, term: true, x: [0, 0], t: 0, hist: [], plan: null, fails: 0, hit: false };
function setup1() {
  const N = S1.N, { Phi, Gam } = predictionMatrices(A1, B1, N), P = S1.term ? dlqr(A1, B1, Q1, R1).P : Q1;
  const Qb = blockDiag([...Array(N - 1).fill(Q1), P]), GtQ = mm(tr(Gam), Qb);
  const H = madd(mm(GtQ, Gam), eye(N), R1).map((r) => r.map((v) => 2 * v));
  const F = mm(GtQ, Phi).map((r) => r.map((v) => 2 * v));
  const posRows = Gam.filter((_, i) => i % 2 === 0), velRows = Gam.filter((_, i) => i % 2 === 1);
  Object.assign(S1, { Phi, Gam, H, F, G: vstack(eye(N), posRows, velRows) });
}
function reset1() { stopLoop(); Object.assign(S1, { x: [0, 0], t: 0, hist: [{ t: 0, p: 0, v: 0, u: 0 }], plan: null, fails: 0, hit: false }); setup1(); plan1(); refresh1(); stage.draw(); }
function plan1() {
  const N = S1.N, e = [S1.x[0] - S1.target, S1.x[1]], f = mv(S1.F, e), free = mv(S1.Phi, S1.x);
  const lo = [], hi = [];
  for (let k = 0; k < N; k++) { lo.push(-S1.umax); hi.push(S1.umax); }
  for (let k = 0; k < N; k++) { lo.push(-Infinity); hi.push(S1.wall - free[2 * k]); }
  for (let k = 0; k < N; k++) { lo.push(-S1.vmax - free[2 * k + 1]); hi.push(S1.vmax - free[2 * k + 1]); }
  const r = qp(S1.H, f, S1.G, lo, hi);
  if (r.ok) {
    const X = mv(S1.Gam, r.z).map((v, i) => v + free[i]);
    S1.plan = { U: Array.from(r.z), X, ok: true };
  } else {
    S1.fails++;
    const brake = -Math.sign(S1.x[1]) * Math.min(S1.umax, Math.abs(S1.x[1]) / DT1);
    S1.plan = { U: [brake], X: null, ok: false };
  }
}
function step1() {
  if (S1.t >= T1 - 1e-9) return false;
  const u = S1.plan.U[0];
  S1.x = [S1.x[0] + DT1 * S1.x[1] + 0.5 * DT1 * DT1 * u, S1.x[1] + DT1 * u];
  if (S1.x[0] > S1.wall) { S1.hit = true; S1.x = [S1.wall, 0]; }
  S1.t += DT1;
  S1.hist.push({ t: S1.t, p: S1.x[0], v: S1.x[1], u });
  plan1();
  refresh1();
  return true;
}
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st) return;
  const maxp = Math.max(...S1.hist.map((h) => h.p));
  st.innerHTML = stats([
    ["time", `${num(S1.t, 1)} s`, `of ${T1} s`],
    ["position", `${num(S1.x[0], 2)} m`, `${num(S1.x[1], 2)} m/s`],
    ["closest", `${num(S1.wall - maxp, 2)} m`, "to the wall"],
    ["this plan", S1.plan && S1.plan.ok ? "found" : "<b style='color:#d1242f'>none</b>", `${S1.fails} steps with none`],
    ["outcome", S1.hit ? "<b style='color:#d1242f'>hit the wall</b>" : Math.abs(S1.x[0] - S1.target) < 0.02 && Math.abs(S1.x[1]) < 0.02 ? "at the target" : "moving", ""],
  ]);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>The receding horizon</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A block on a rail must reach the target, close to a wall, under force and speed limits. Every 0.1 s MPC plans the next N steps (dashed), applies the first force, and plans again from where the block really is.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div class="btn-row" id="t1"></div>
    <div id="st1"></div>
    <p class="note">Turn the <b>terminal cost</b> off: the plan counts only the next N steps, so it rushes at the target. Then shorten the horizon to 8 or less: it sees the wall too late, finds no plan that can brake in time, and hits it. With LQR's terminal cost even N = 4 arrives gently. Give it more <b>force</b> and the short horizons cope again.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "N", min: 3, max: 40, step: 1, value: S1.N, decimals: 0, onInput: (v) => { S1.N = v; reset1(); } });
  slider(sl, { label: "force", min: 0.5, max: 4, step: 0.1, value: S1.umax, unit: " m/s²", decimals: 1, onInput: (v) => { S1.umax = v; reset1(); } });
  slider(sl, { label: "speed", min: 0.5, max: 4, step: 0.1, value: S1.vmax, unit: " m/s", decimals: 1, onInput: (v) => { S1.vmax = v; reset1(); } });
  const b = panel.querySelector("#b1");
  button(b, "Run", () => startLoop(step1, DT1), { primary: true });
  button(b, "Step", () => { stopLoop(); step1(); stage.draw(); });
  button(b, "Reset", reset1);
  toggle(panel.querySelector("#t1"), "terminal cost", S1.term, (v) => { S1.term = v; reset1(); });
  caption.innerHTML = `<b>Horizon</b>: the rail (top), position and force against time: the path taken (solid) and the <span style="color:${ORANGE}">current plan</span> (dashed).`;
  hint.textContent = "Run, or step through";
  ptr = { down() {}, move() {}, up() {} };
  reset1();
}
function draw1(s) {
  const { ctx } = s, top = 96, pad = 50, W = s.w - pad - 20;
  const X0 = pad, sx = W / 4.2, P = (p) => X0 + (p + 0.4) * sx;
  // the rail
  const yr = top + 34;
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(P(-0.4), yr + 12); ctx.lineTo(P(S1.wall), yr + 12); ctx.stroke();
  ctx.fillStyle = "#59636e"; ctx.fillRect(P(S1.wall), yr - 22, 8, 40);
  ctx.strokeStyle = GREEN; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(P(S1.target), yr - 24); ctx.lineTo(P(S1.target), yr + 20); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = GREEN; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText("target", P(S1.target), yr - 25);
  ctx.fillStyle = "#59636e"; ctx.fillText("wall", P(S1.wall) + 4, yr - 25);
  if (S1.plan && S1.plan.X) { ctx.fillStyle = "rgba(217,130,43,.35)"; for (let k = 0; k < S1.N; k += 2) ctx.fillRect(P(S1.plan.X[2 * k]) - 2, yr - 6, 4, 12); }
  ctx.fillStyle = S1.hit ? RED : BLUE; ctx.fillRect(P(S1.x[0]) - 14, yr - 10, 28, 20);
  // position and force plots
  const y1 = yr + 52, h1 = (s.h - y1 - 70) * 0.58, y2 = y1 + h1 + 30, h2 = s.h - y2 - 24;
  const T = (t) => X0 + (t / T1) * W;
  const plotLine = (pts, Y, col, dash) => { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.setLineDash(dash ? [5, 4] : []); ctx.beginPath(); pts.forEach(([t, v], i) => (i ? ctx.lineTo(T(t), Y(v)) : ctx.moveTo(T(t), Y(v)))); ctx.stroke(); ctx.setLineDash([]); };
  plotFrame(ctx, X0, y1, W, h1, "position (m)");
  const Yp = (p) => y1 + h1 - ((p + 0.3) / 4.0) * h1;
  ctx.strokeStyle = "#59636e"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X0, Yp(S1.wall)); ctx.lineTo(X0 + W, Yp(S1.wall)); ctx.stroke();
  ctx.strokeStyle = GREEN; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X0, Yp(S1.target)); ctx.lineTo(X0 + W, Yp(S1.target)); ctx.stroke(); ctx.setLineDash([]);
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const p of [0, 1, 2, 3]) ctx.fillText(p, X0 - 5, Yp(p));
  plotLine(S1.hist.map((h) => [h.t, h.p]), Yp, BLUE, false);
  if (S1.plan && S1.plan.X) plotLine([[S1.t, S1.x[0]], ...S1.plan.X.filter((_, i) => i % 2 === 0).map((p, k) => [S1.t + (k + 1) * DT1, p])].filter(([t]) => t <= T1 + 1e-9), Yp, ORANGE, true);
  plotFrame(ctx, X0, y2, W, h2, "force (m/s²)");
  const Yu = (u) => y2 + h2 / 2 - (u / (S1.umax * 1.25)) * (h2 / 2);
  ctx.strokeStyle = RED; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
  for (const u of [S1.umax, -S1.umax]) { ctx.beginPath(); ctx.moveTo(X0, Yu(u)); ctx.lineTo(X0 + W, Yu(u)); ctx.stroke(); }
  ctx.setLineDash([]);
  plotLine(S1.hist.slice(1).map((h) => [h.t - DT1, h.u]), Yu, BLUE, false);
  if (S1.plan && S1.plan.ok) plotLine(S1.plan.U.map((u, k) => [S1.t + k * DT1, u]).filter(([t]) => t <= T1 + 1e-9), Yu, ORANGE, true);
  ctx.fillStyle = "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let t = 0; t <= T1; t += 2) ctx.fillText(`${t} s`, T(t), y2 + h2 + 3);
  ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(T(S1.t), y1); ctx.lineTo(T(S1.t), y2 + h2); ctx.stroke();
}

// ==========================================================================
// Tab 2: the cart-pole, clipped LQR against MPC

const MC = 1.0, MP = 0.2, LP = 0.5, BF = 0.1, G0 = 9.81, DT2 = 0.05, N2 = 30;
function cpf(s, u) {
  const [x, xd, th, thd] = s, c = Math.cos(th), sn = Math.sin(th);
  const a11 = MC + MP, a12 = MP * LP * c, a22 = MP * LP * LP, r1 = u - BF * xd + MP * LP * thd * thd * sn, r2 = MP * G0 * LP * sn, det = a11 * a22 - a12 * a12;
  return [xd, (a22 * r1 - a12 * r2) / det, thd, (a11 * r2 - a12 * r1) / det];
}
function cpStep(s, u) {
  const h = DT2 / 5;
  for (let i = 0; i < 5; i++) {
    const k1 = cpf(s, u), k2 = cpf(s.map((v, j) => v + h / 2 * k1[j]), u), k3 = cpf(s.map((v, j) => v + h / 2 * k2[j]), u), k4 = cpf(s.map((v, j) => v + h * k3[j]), u);
    s = s.map((v, j) => v + h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
  }
  return s;
}
const CP = (() => {
  const eps = 1e-6, Ac = zeros(4, 4), Bc = zeros(4, 1);
  for (let j = 0; j < 4; j++) { const d = [0, 0, 0, 0]; d[j] = eps; const a = cpf(d, 0), b = cpf(d.map((v) => -v), 0); for (let i = 0; i < 4; i++) Ac[i][j] = (a[i] - b[i]) / (2 * eps); }
  { const a = cpf([0, 0, 0, 0], eps), b = cpf([0, 0, 0, 0], -eps); for (let i = 0; i < 4; i++) Bc[i][0] = (a[i] - b[i]) / (2 * eps); }
  const M = zeros(5, 5); for (let i = 0; i < 4; i++) { for (let j = 0; j < 4; j++) M[i][j] = Ac[i][j] * DT2; M[i][4] = Bc[i][0] * DT2; }
  let E = eye(5), term = eye(5);
  for (let j = 1; j < 20; j++) { term = mm(term, M).map((r) => r.map((v) => v / j)); E = madd(E, term); }
  const A = E.slice(0, 4).map((r) => Float64Array.from(r.slice(0, 4))), B = E.slice(0, 4).map((r) => Float64Array.from([r[4]]));
  const Q = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 10, 0], [0, 0, 0, 0]].map((r) => Float64Array.from(r)), R = 0.1;
  const { K, P } = dlqr(A, B, Q, R);
  // pre-stabilized prediction: u_k = -K x_k + c_k
  const Acl = madd(A, mm(B, K), -1), { Phi, Gam } = predictionMatrices(Acl, B, N2);
  const Sx = vstack(eye(4), Phi), Sc = vstack(zeros(4, N2), Gam);
  const Kb = blockDiag(Array(N2).fill(K)), Mx = mm(Kb, Sx.slice(0, 4 * N2)).map((r) => r.map((v) => -v)), Mc = madd(eye(N2), mm(Kb, Sc.slice(0, 4 * N2)), -1);
  const Qall = blockDiag([...Array(N2).fill(Q), P]), Rb = eye(N2).map((r) => r.map((v) => v * R));
  const ScT = tr(Sc), McT = tr(Mc);
  const H = madd(mm(mm(ScT, Qall), Sc), mm(mm(McT, Rb), Mc)).map((r) => r.map((v) => 2 * v));
  const F = madd(mm(mm(ScT, Qall), Sx), mm(mm(McT, Rb), Mx)).map((r) => r.map((v) => 2 * v));
  const Gx = Sc.slice(4).filter((_, i) => i % 4 === 0);
  return { A, B, K, P, Sx, Sc, Mx, Mc, H, F, Gx };
})();
const S2 = { tilt: 12, umax: 10, xmax: 0.2, soft: false, carts: null, shove: 1.6 };
function mpcCart(e, c) {
  const N = N2, f = mv(CP.F, e), uf = mv(CP.Mx, e), xf = mv(CP.Sx, e).slice(4).filter((_, i) => i % 4 === 0);
  let H, ff, G, lo, hi;
  if (!S2.soft) {
    H = CP.H; ff = f; G = vstack(CP.Mc, CP.Gx);
    lo = [...uf.map((v) => -S2.umax - v), ...xf.map((v) => -S2.xmax - v)];
    hi = [...uf.map((v) => S2.umax - v), ...xf.map((v) => S2.xmax - v)];
  } else {
    const I = eye(N), Z = zeros(N, N);
    H = blockDiag([CP.H, I.map((r) => r.map((v) => 2000 * v))]); ff = [...f, ...Array(N).fill(100)];
    G = vstack(hstack(CP.Mc, Z), hstack(CP.Gx, I.map((r) => r.map((v) => -v))), hstack(CP.Gx, I), hstack(Z, I));
    lo = [...uf.map((v) => -S2.umax - v), ...Array(N).fill(-Infinity), ...xf.map((v) => -S2.xmax - v), ...Array(N).fill(0)];
    hi = [...uf.map((v) => S2.umax - v), ...xf.map((v) => S2.xmax - v), ...Array(N).fill(Infinity), ...Array(N).fill(Infinity)];
  }
  const t0 = performance.now(), r = qp(H, ff, G, lo, hi);
  c.ms = 0.9 * (c.ms || 0) + 0.1 * (performance.now() - t0);
  if (!r.ok) {
    c.fails++;
    c.U = c.U ? [...c.U.slice(1), 0] : [0];
    return c.U[0];
  }
  const C = r.z.slice(0, N);
  c.U = mv(CP.Mc, C).map((v, i) => Math.max(-S2.umax, Math.min(S2.umax, v + uf[i])));
  c.plan = mv(CP.Sc, C).map((v, i) => v + mv([CP.Sx[i]], e)[0]);
  return c.U[0];
}
function reset2() {
  stopLoop();
  const th = (S2.tilt * Math.PI) / 180;
  S2.carts = ["LQR, clipped", "MPC"].map((name) => ({ name, s: [0, 0, th, 0], hist: [], maxx: 0, peak: 0, fails: 0, fallen: false, plan: null, U: null, ms: 0 }));
  S2.t = 0;
  refresh2(); stage.draw();
}
function step2() {
  if (S2.t > 12) return false;
  for (const c of S2.carts) {
    if (c.fallen) continue;
    const u = c.name === "MPC" ? mpcCart(c.s, c) : Math.max(-S2.umax, Math.min(S2.umax, -mv(CP.K, c.s)[0]));
    c.s = cpStep(c.s, u);
    c.hist.push(u);
    c.maxx = Math.max(c.maxx, Math.abs(c.s[0])); c.peak = Math.max(c.peak, Math.abs(u));
    if (Math.abs(c.s[2]) > Math.PI / 2) c.fallen = true;
  }
  S2.t += DT2;
  refresh2();
  return true;
}
function shove2() { for (const c of S2.carts) if (!c.fallen) { c.s = [c.s[0], c.s[1] + S2.shove, c.s[2], c.s[3] - S2.shove]; } }
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st || !S2.carts) return;
  const [l, m] = S2.carts, status = (c) => (c.fallen ? "<b style='color:#d1242f'>pole fell</b>" : c.maxx > S2.xmax + 0.005 ? "<b style='color:#d1242f'>off the track</b>" : "on the track");
  st.innerHTML = stats([
    ["", "LQR, clipped", "MPC"],
    ["travel", `${num(l.maxx, 3)} m`, `${num(m.maxx, 3)} m`],
    ["peak force", `${num(l.peak, 1)} N`, `${num(m.peak, 1)} N`],
    ["status", status(l), status(m)],
    ["MPC", `${m.fails} steps, no plan`, `${num(m.ms, 1)} ms / solve`],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Clipping against planning</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The cart-pole of Lesson 6.2 on a short track. Top: LQR with its force clipped. Bottom: MPC with the same cost, planning 1.5 s ahead with the force and track limits. Without the limits in play the two are identical.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div class="btn-row" id="t2"></div>
    <div id="st2"></div>
    <p class="note">From 6° the two match. From 10–12° LQR runs off the track; MPC pushes harder, only when it must, and stops at the end. Past about 13° no plan stays on a 0.4 m track. <b>Shove</b> both carts: with a <b>hard</b> limit a big shove leaves MPC with no plan; <b>soft</b>, it overshoots a little and recovers.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "tilt", min: 0, max: 30, step: 1, value: S2.tilt, unit: "°", decimals: 0, onInput: (v) => { S2.tilt = v; reset2(); } });
  slider(sl, { label: "force", min: 3, max: 20, step: 0.5, value: S2.umax, unit: " N", decimals: 1, onInput: (v) => { S2.umax = v; reset2(); } });
  slider(sl, { label: "track", min: 0.1, max: 0.6, step: 0.01, value: S2.xmax, unit: " m", decimals: 2, onInput: (v) => { S2.xmax = v; reset2(); } });
  slider(sl, { label: "shove", min: 0.5, max: 3, step: 0.1, value: S2.shove, unit: " m/s", decimals: 1, color: RED, onInput: (v) => { S2.shove = v; } });
  const b = panel.querySelector("#b2");
  button(b, "Run", () => startLoop(step2, DT2), { primary: true });
  button(b, "Shove", () => { shove2(); stage.draw(); });
  button(b, "Reset", reset2);
  toggle(panel.querySelector("#t2"), "soft track limit", S2.soft, (v) => { S2.soft = v; reset2(); });
  caption.innerHTML = `<b>Cart-pole</b>: each cart may travel ±${"<i>track</i>"} from the centre; the faint poles are MPC's plan. Below: the forces, with the limit dashed.`;
  hint.textContent = "Run, then shove";
  ptr = { down() {}, move() {}, up() {} };
  reset2();
}
function draw2(s) {
  if (!S2.carts) return;
  const { ctx } = s, top = 100, pad = 30, rowH = (s.h - top - 140) / 2, sc = Math.min((s.w - 2 * pad) / 1.6, rowH / 0.75);
  S2.carts.forEach((c, i) => {
    const y0 = top + 20 + i * (rowH + 14) + rowH * 0.85, cx = s.w / 2, X = (x) => cx + x * sc;
    ctx.font = "600 12px system-ui"; ctx.fillStyle = i ? BLUE : "#59636e"; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText(c.name === "MPC" ? `MPC (${S2.soft ? "soft" : "hard"} track limit)` : "LQR, force clipped", pad, y0 - rowH * 0.8);
    ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(pad, y0 + 12); ctx.lineTo(s.w - pad, y0 + 12); ctx.stroke();
    ctx.fillStyle = "rgba(89,99,110,.85)";
    for (const sg of [-1, 1]) ctx.fillRect(X(sg * (S2.xmax + 0.12)) - (sg < 0 ? 6 : 0), y0 - 30, 6, 44);
    if (c.plan && i === 1 && !c.fallen) {
      ctx.strokeStyle = "rgba(36,87,214,.22)"; ctx.lineWidth = 2;
      for (let k = 4; k < N2; k += 5) { const x = c.plan[4 * k], th = c.plan[4 * k + 2]; ctx.beginPath(); ctx.moveTo(X(x), y0); ctx.lineTo(X(x + LP * Math.sin(th)), y0 - LP * Math.cos(th) * sc); ctx.stroke(); }
    }
    const [x, , th] = c.s, off = Math.abs(x) > S2.xmax + 0.005, col = c.fallen || off ? RED : i ? BLUE : "#59636e";
    ctx.fillStyle = col; ctx.fillRect(X(x) - 0.12 * sc, y0 - 8, 0.24 * sc, 16);
    ctx.strokeStyle = col; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(X(x), y0); ctx.lineTo(X(x + LP * Math.sin(th)), y0 - LP * Math.cos(th) * sc); ctx.stroke();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(x + LP * Math.sin(th)), y0 - LP * Math.cos(th) * sc, 7, 0, 7); ctx.fill();
  });
  // forces
  const py = s.h - 92, ph = 74, px = pad + 20, pw = s.w - 2 * pad - 20;
  plotFrame(ctx, px, py, pw, ph, "force (N)");
  const Y = (u) => py + ph / 2 - (u / (S2.umax * 1.15)) * (ph / 2), T = (k) => px + (k / 240) * pw;
  ctx.strokeStyle = RED; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
  for (const u of [S2.umax, -S2.umax]) { ctx.beginPath(); ctx.moveTo(px, Y(u)); ctx.lineTo(px + pw, Y(u)); ctx.stroke(); }
  ctx.setLineDash([]);
  S2.carts.forEach((c, i) => { ctx.strokeStyle = i ? BLUE : GREY; ctx.lineWidth = 1.6; ctx.beginPath(); c.hist.slice(0, 240).forEach((u, k) => (k ? ctx.lineTo(T(k), Y(u)) : ctx.moveTo(T(k), Y(u)))); ctx.stroke(); });
}

// ==========================================================================
// Tab 3: a wheeled robot among obstacles

const DT3 = 0.1, VREF = 1.0, VMAX = 1.5, WMAX = 1.2, RR = 0.25, GOAL = 12;
const S3 = { N: 20, side: true, soft: true, obst: [{ c: [4, 0], r: 0.6 }, { c: [8, -0.3], r: 0.7 }], drag: -1 };
const uniStep = (s, u) => [s[0] + DT3 * u[0] * Math.cos(s[2]), s[1] + DT3 * u[0] * Math.sin(s[2]), s[2] + DT3 * u[1]];
function reset3() { stopLoop(); Object.assign(S3, { s: [0, 0, 0], t: 0, path: [[0, 0]], U: null, plan: null, planes: [], fails: 0, clear: Infinity, done: false, ms: 0, stalled: 0 }); plan3(); refresh3(); stage.draw(); }
function plan3() {
  const N = S3.N, m = 2, s = S3.s;
  const Ug = S3.U ? [...S3.U.slice(m), ...S3.U.slice(-m)] : Array.from({ length: N }, () => [VREF, 0]).flat();
  const xs = [s]; for (let j = 0; j < N - 1; j++) xs.push(uniStep(xs[j], [Ug[2 * j], Ug[2 * j + 1]]));
  // time-varying linear model along the guess, chained into X = Phi s + Gam U + w (only Gam and the free response are needed)
  let prevG = zeros(3, N * m), prevF = s.slice();
  const Gam = [], free = [];
  for (let j = 0; j < N; j++) {
    const [, , th] = xs[j], v = Ug[2 * j];
    const A = [[1, 0, -DT3 * v * Math.sin(th)], [0, 1, DT3 * v * Math.cos(th)], [0, 0, 1]], B = [[DT3 * Math.cos(th), 0], [DT3 * Math.sin(th), 0], [0, DT3]];
    const fx = uniStep(xs[j], [Ug[2 * j], Ug[2 * j + 1]]), c = fx.map((val, i) => val - mv([A[i]], xs[j])[0] - mv([B[i]], [Ug[2 * j], Ug[2 * j + 1]])[0]);
    const Gk = mm(A, prevG); for (let i = 0; i < 3; i++) { Gk[i][j * m] += B[i][0]; Gk[i][j * m + 1] += B[i][1]; }
    const Fk = mv(A, prevF).map((val, i) => val + c[i]);
    Gam.push(...Gk); free.push(...Fk);
    prevG = Gk; prevF = Fk;
  }
  const ref = Array.from({ length: N }, (_, k) => [Math.min(VREF * (S3.t + (k + 1) * DT3), GOAL), 0, 0]).flat();
  const Qd = [3, 3, 0.3], Rd = [0.5, 0.3];
  // H = 2 (Gam' Q Gam + R),  f = 2 Gam' Q (free - ref) - 2 R uref
  const nz = N * m, H = zeros(nz, nz), f = new Float64Array(nz);
  for (let i = 0; i < 3 * N; i++) { const q = Qd[i % 3], g = Gam[i], e = free[i] - ref[i]; for (let p = 0; p < nz; p++) { if (g[p] === 0) continue; f[p] += 2 * q * g[p] * e; for (let r = 0; r < nz; r++) H[p][r] += 2 * q * g[p] * g[r]; } }
  for (let p = 0; p < nz; p++) { H[p][p] += 2 * Rd[p % 2]; if (p % 2 === 0) f[p] -= 2 * Rd[0] * VREF; }
  // half-planes for guessed positions near an obstacle
  const Xg = mv(Gam, Ug).map((v, i) => v + free[i]), hrows = [], hlo = [], planes = [];
  for (const o of S3.obst) {
    const R = o.r + RR + 0.05;
    for (let j = 0; j < N; j++) {
      const p = [Xg[3 * j], Xg[3 * j + 1]], d = [p[0] - o.c[0], p[1] - o.c[1]], dist = Math.hypot(...d);
      if (dist > R + 2) continue;
      let a;
      if (S3.side && dist < R) { const left = [-Math.sin(Xg[3 * j + 2]), Math.cos(Xg[3 * j + 2])]; a = d[0] * left[0] + d[1] * left[1] >= 0 ? left : left.map((v) => -v); }
      else a = dist > 1e-9 ? [d[0] / dist, d[1] / dist] : [1, 0];
      const b = a[0] * o.c[0] + a[1] * o.c[1] + R;
      hrows.push(Gam[3 * j].map((v, q) => a[0] * v + a[1] * Gam[3 * j + 1][q]));
      hlo.push(b - a[0] * free[3 * j] - a[1] * free[3 * j + 1]);
      if (j % 3 === 0) planes.push({ a, b, p: [o.c[0] + a[0] * R, o.c[1] + a[1] * R] });
    }
  }
  const lob = Array.from({ length: N }, () => [0, -WMAX]).flat(), hib = Array.from({ length: N }, () => [VMAX, WMAX]).flat(), nh = hrows.length;
  let r;
  const t0 = performance.now();
  if (!S3.soft || nh === 0) {
    r = qp(H, f, vstack(eye(nz), hrows), [...lob, ...hlo], [...hib, ...Array(nh).fill(Infinity)]);
  } else {
    const I = eye(nh), Z1 = zeros(nz, nh), Z2 = zeros(nh, nz);
    const Hs = blockDiag([H, I.map((row) => row.map((v) => 6000 * v))]), fs = [...f, ...Array(nh).fill(300)];
    const G = vstack(hstack(eye(nz), Z1), hstack(hrows, I), hstack(Z2, I));
    r = qp(Hs, fs, G, [...lob, ...hlo, ...Array(nh).fill(0)], [...hib, ...Array(2 * nh).fill(Infinity)]);
  }
  S3.ms = 0.8 * S3.ms + 0.2 * (performance.now() - t0);
  S3.planes = planes;
  if (r.ok) {
    S3.U = Array.from(r.z.slice(0, nz)).map((v, i) => Math.max(lob[i], Math.min(hib[i], v)));
    const X = mv(Gam, S3.U).map((v, i) => v + free[i]);
    S3.plan = Array.from({ length: N }, (_, k) => [X[3 * k], X[3 * k + 1]]);
    S3.ok = true;
  } else {
    S3.fails++; S3.ok = false;
    S3.U = new Array(nz).fill(0);                      // no plan: stop (the safe fallback)
    S3.plan = null;
  }
}
function step3() {
  if (S3.done || S3.t > 25) return false;
  S3.s = uniStep(S3.s, [S3.U[0], S3.U[1]]);
  S3.t += DT3;
  S3.path.push([S3.s[0], S3.s[1]]);
  for (const o of S3.obst) S3.clear = Math.min(S3.clear, Math.hypot(S3.s[0] - o.c[0], S3.s[1] - o.c[1]) - o.r - RR);
  S3.stalled = Math.abs(S3.U[0]) < 1e-3 ? S3.stalled + 1 : 0;
  if (S3.s[0] >= GOAL - 0.05) S3.done = true;
  plan3();
  refresh3();
  return true;
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st) return;
  const status = S3.done ? "reached the end" : S3.clear < 0 ? "<b style='color:#d1242f'>collided</b>" : S3.stalled > 10 ? "<b style='color:#d1242f'>stopped</b>" : "driving";
  st.innerHTML = stats([
    ["time", `${num(S3.t, 1)} s`, status],
    ["clearance", isFinite(S3.clear) ? `${num(S3.clear * 100, 0)} cm` : "-", "closest so far"],
    ["this plan", S3.ok ? "found" : "<b style='color:#d1242f'>none</b>", `${S3.fails} steps with none`],
    ["solve", `${num(S3.ms, 1)} ms`, `${S3.planes.length} half-planes shown`],
  ]);
}
const L3 = {};
function buildTab3() {
  panel.innerHTML = `
    <h2>Obstacles as half-planes</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A wheeled robot follows the dashed line at 1 m/s. Every 0.1 s MPC linearizes the robot along its last plan and keeps each predicted position near an obstacle on the safe side of a line. <b>Drag the obstacles.</b></p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div class="btn-row" id="t3"></div>
    <div id="st3"></div>
    <p class="note">With the first obstacle dead ahead, turn off the <b>sideways rule</b>: the line faces the robot head-on and it waits in front forever. Turn the rule back on but make the constraints <b>hard</b>: one step with no plan, and it stops for good. Move an obstacle off the line and every version gets through.</p>`;
  slider(panel.querySelector("#sl3"), { label: "N", min: 5, max: 30, step: 1, value: S3.N, decimals: 0, onInput: (v) => { S3.N = v; reset3(); } });
  const b = panel.querySelector("#b3");
  button(b, "Run", () => startLoop(step3, DT3), { primary: true });
  button(b, "Step", () => { stopLoop(); step3(); stage.draw(); });
  button(b, "Reset", reset3);
  const t3 = panel.querySelector("#t3");
  toggle(t3, "sideways rule", S3.side, (v) => { S3.side = v; reset3(); });
  toggle(t3, "soft", S3.soft, (v) => { S3.soft = v; reset3(); });
  caption.innerHTML = `<b>Obstacles</b>: the robot (<span style="color:${GREEN}">green</span>), its <span style="color:${ORANGE}">plan</span>, and some of the <span style="color:${RED}">half-plane</span> boundaries; dotted circles add the robot's radius.`;
  hint.textContent = "Drag the obstacles, then Run";
  ptr = {
    down(p) { const w = toWorld3(p); S3.drag = S3.obst.findIndex((o) => Math.hypot(w[0] - o.c[0], w[1] - o.c[1]) < o.r + 0.2); if (S3.drag >= 0) drag = {}; },
    move(p) { if (S3.drag < 0 || !drag) return; const w = toWorld3(p); S3.obst[S3.drag].c = [Math.max(1.5, Math.min(11, w[0])), Math.max(-2.2, Math.min(2.2, w[1]))]; reset3(); },
    up() { S3.drag = -1; },
  };
  reset3();
}
const toWorld3 = (p) => [(p[0] - L3.x0) / L3.k, -(p[1] - L3.y0) / L3.k];
function draw3(s) {
  const { ctx } = s, top = 100, pad = 20;
  L3.k = Math.min((s.w - 2 * pad) / 13, (s.h - top - pad) / 5.4); L3.x0 = pad + 0.5 * L3.k; L3.y0 = top + (s.h - top) / 2;
  const P = (x, y) => [L3.x0 + x * L3.k, L3.y0 - y * L3.k];
  ctx.strokeStyle = "#c9ced6"; ctx.setLineDash([6, 4]); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(...P(0, 0)); ctx.lineTo(...P(GOAL, 0)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = GREEN; ctx.fillRect(P(GOAL, 0)[0] - 2, P(0, 0.6)[1], 4, 1.2 * L3.k);
  for (const o of S3.obst) {
    const [cx, cy] = P(...o.c);
    ctx.fillStyle = "rgba(209,36,47,.22)"; ctx.beginPath(); ctx.arc(cx, cy, o.r * L3.k, 0, 7); ctx.fill();
    ctx.strokeStyle = "rgba(209,36,47,.6)"; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.arc(cx, cy, (o.r + RR) * L3.k, 0, 7); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.strokeStyle = "rgba(209,36,47,.75)"; ctx.lineWidth = 1.2;
  for (const h of S3.planes) {
    const t = [-h.a[1], h.a[0]], a = P(h.p[0] - 0.5 * t[0], h.p[1] - 0.5 * t[1]), b = P(h.p[0] + 0.5 * t[0], h.p[1] + 0.5 * t[1]);
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  }
  ctx.strokeStyle = GREEN; ctx.lineWidth = 2; ctx.beginPath(); S3.path.forEach((q, i) => (i ? ctx.lineTo(...P(...q)) : ctx.moveTo(...P(...q)))); ctx.stroke();
  if (S3.plan) { ctx.strokeStyle = ORANGE; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(...P(S3.s[0], S3.s[1])); S3.plan.forEach((q) => ctx.lineTo(...P(...q))); ctx.stroke(); ctx.fillStyle = ORANGE; S3.plan.forEach((q) => { ctx.beginPath(); ctx.arc(...P(...q), 2, 0, 7); ctx.fill(); }); }
  const [rx, ry] = P(S3.s[0], S3.s[1]);
  ctx.fillStyle = S3.clear < 0 ? "rgba(209,36,47,.7)" : "rgba(42,157,111,.7)"; ctx.beginPath(); ctx.arc(rx, ry, RR * L3.k, 0, 7); ctx.fill();
  ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx + Math.cos(S3.s[2]) * RR * L3.k, ry - Math.sin(S3.s[2]) * RR * L3.k); ctx.stroke();
  ctx.fillStyle = "#59636e"; ctx.font = "10px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let x = 0; x <= 12; x += 2) ctx.fillText(`${x} m`, P(x, -2.5)[0], P(x, -2.5)[1]);
}

// ==========================================================================
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { ptr.down(pos(e)); if (drag) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => { if (drag) ptr.move(pos(e)); });
const up = () => { if (drag) { ptr.up(); drag = null; } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Horizon", "Cart-pole", "Obstacles"], (i) => {
  stopLoop();
  drag = null;
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#cart-pole": 1, "#obstacles": 2 }[location.hash] ?? 0);
reportHeight();
