// Swarm Lab: Lesson 14.3
//   Tab 1  "Consensus"  drag robots, set the radio range: the communication graph, lambda_2, rendezvous or a formation
//   Tab 2  "Avoidance"  robots swap across a circle with nothing, velocity obstacles or reciprocal velocity obstacles
//   Tab 3  "Warehouse"  independent shortest paths against prioritized planning in space and time

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", GREY = "#9aa2ad";
const COLS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#393b79", "#637939"];
let tab = 0;
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}
const stats = (rows) => `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
let gen = 0;
function startLoop(fn) { const my = ++gen; let last = performance.now(); const frame = (t) => { if (my !== gen) return; const dt = Math.max(0, Math.min(0.1, (t - last) / 1000)); last = t; if (fn(dt) === false) { gen++; stage.draw(); return; } stage.draw(); requestAnimationFrame(frame); }; requestAnimationFrame(frame); }
function stopLoop() { gen++; }

// ==========================================================================
// Graphs

function diskGraph(P, r) {
  const n = P.length, A = P.map(() => new Array(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (Math.hypot(P[i][0] - P[j][0], P[i][1] - P[j][1]) <= r) A[i][j] = A[j][i] = 1;
  return A;
}
function laplacian(A) { return A.map((row, i) => row.map((a, j) => (i === j ? row.reduce((s, v) => s + v, 0) : -a))); }
function eigSym(M) {                                   // Jacobi rotations; fine for a dozen robots
  const n = M.length, a = M.map((r) => r.slice());
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-15) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const kp = a[k][p], kq = a[k][q]; a[k][p] = c * kp - s * kq; a[k][q] = s * kp + c * kq; }
      for (let k = 0; k < n; k++) { const pk = a[p][k], qk = a[q][k]; a[p][k] = c * pk - s * qk; a[q][k] = s * pk + c * qk; }
    }
  }
  return a.map((r, i) => r[i]).sort((x, y) => x - y);
}
function components(A) {
  const n = A.length, comp = new Array(n).fill(-1);
  let c = 0;
  for (let i = 0; i < n; i++) {
    if (comp[i] >= 0) continue;
    const st = [i]; comp[i] = c;
    while (st.length) { const u = st.pop(); for (let v = 0; v < n; v++) if (A[u][v] && comp[v] < 0) { comp[v] = c; st.push(v); } }
    c++;
  }
  return { comp, count: c };
}

// ==========================================================================
// Tab 1: consensus

const W1 = 20;
const S1 = { n: 12, range: 6, mode: 0, P: [], seed: 1, drag: -1, steps: 0 };
function scatter1() { const r = rng(S1.seed++ * 7919); S1.P = Array.from({ length: S1.n }, () => [1 + 18 * r.u(), 1 + 18 * r.u()]); S1.steps = 0; }
const OFF1 = () => S1.P.map((_, k) => [3 * Math.cos((2 * Math.PI * k) / S1.n), 3 * Math.sin((2 * Math.PI * k) / S1.n)]);
function step1() {
  const A = diskGraph(S1.P, S1.range), L = laplacian(A), off = S1.mode ? OFF1() : null, eps = 0.05;
  const Q = S1.P.map((p, i) => (off ? [p[0] - off[i][0], p[1] - off[i][1]] : p));
  S1.P = S1.P.map((p, i) => {
    if (i === S1.drag) return p;
    let dx = 0, dy = 0;
    for (let j = 0; j < S1.n; j++) { dx += L[i][j] * Q[j][0]; dy += L[i][j] * Q[j][1]; }
    return [p[0] - eps * dx, p[1] - eps * dy];
  });
  S1.steps++;
}
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st) return;
  const A = diskGraph(S1.P, S1.range), lam = eigSym(laplacian(A)), cc = components(A);
  const links = A.flat().reduce((s, v) => s + v, 0) / 2;
  const cx = S1.P.reduce((s, p) => s + p[0], 0) / S1.n, cy = S1.P.reduce((s, p) => s + p[1], 0) / S1.n;
  st.innerHTML = stats([
    ["links", `${links}`, `of ${(S1.n * (S1.n - 1)) / 2} possible`],
    ["λ₂", num(Math.max(0, lam[1]), 3), lam[1] > 1e-9 ? "connected" : "disconnected"],
    ["groups", `${cc.count}`, cc.count > 1 ? "can't hear each other" : "one team"],
    ["average", `(${num(cx, 2)}, ${num(cy, 2)})`, "kept while connected"],
  ]);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Consensus over a radio</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Twelve robots, each hearing only those within radio range (grey lines). Each step every robot moves a little towards its neighbours: <i>x</i> ← <i>x</i> − ε<i>Lx</i>. <b>Drag a robot</b> to move it.</p>
    <div class="btn-row" id="k1"></div>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note"><b>Rendezvous</b> meets at a point; <b>Circle</b> runs consensus on position minus a place on a circle of radius 3 m. With a short range the team splits, and each group meets on its own: λ₂ = 0 means there are separate groups. The cross marks the average position, which consensus never changes while nobody is being dragged.</p>`;
  segmented(panel.querySelector("#k1"), ["Rendezvous", "Circle"], S1.mode, (i) => { S1.mode = i; });
  slider(panel.querySelector("#sl1"), { label: "range", min: 2, max: 20, step: 0.5, value: S1.range, unit: " m", decimals: 1, onInput: (v) => { S1.range = v; refresh1(); stage.draw(); } });
  button(panel.querySelector("#b1"), "Scatter", () => { scatter1(); refresh1(); stage.draw(); }, { primary: true });
  caption.innerHTML = `<b>Consensus</b>: the disk graph (grey) and the robots, coloured by group. The cross is the average position.`;
  hint.textContent = "Drag a robot";
  if (!S1.P.length) scatter1();
  ptr = {
    down(p) { if (!L1.k) return; let best = -1, bd = 14; S1.P.forEach((q, i) => { const c = P1(q); const d = Math.hypot(c[0] - p[0], c[1] - p[1]); if (d < bd) { bd = d; best = i; } }); S1.drag = best; },
    move(p) { if (S1.drag < 0) return; const x = (p[0] - L1.x) / L1.k, y = W1 - (p[1] - L1.y) / L1.k; S1.P[S1.drag] = [Math.min(W1, Math.max(0, x)), Math.min(W1, Math.max(0, y))]; },
    up() { S1.drag = -1; },
  };
  refresh1();
  let acc = 0;
  startLoop((dt) => { acc += dt; while (acc > 1 / 12) { step1(); acc -= 1 / 12; } refresh1(); return true; });
}
const L1 = {};
const P1 = (q) => [L1.x + q[0] * L1.k, L1.y + (W1 - q[1]) * L1.k];
function draw1(s) {
  const ctx = s.ctx, top = 100, k = Math.min((s.w - 40) / W1, (s.h - top - 20) / W1);
  Object.assign(L1, { k, x: (s.w - W1 * k) / 2, y: top });
  ctx.strokeStyle = "rgba(0,0,0,.15)"; ctx.lineWidth = 1; ctx.strokeRect(L1.x, L1.y, W1 * k, W1 * k);
  const A = diskGraph(S1.P, S1.range), cc = components(A);
  ctx.strokeStyle = "rgba(120,130,140,.55)"; ctx.lineWidth = 1.2;
  for (let i = 0; i < S1.n; i++) for (let j = i + 1; j < S1.n; j++) if (A[i][j]) { ctx.beginPath(); ctx.moveTo(...P1(S1.P[i])); ctx.lineTo(...P1(S1.P[j])); ctx.stroke(); }
  if (S1.drag >= 0) { const c = P1(S1.P[S1.drag]); ctx.strokeStyle = "rgba(36,87,214,.35)"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.arc(c[0], c[1], S1.range * k, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
  S1.P.forEach((q, i) => { const c = P1(q); ctx.fillStyle = COLS[cc.comp[i] % COLS.length]; ctx.beginPath(); ctx.arc(c[0], c[1], 7, 0, 7); ctx.fill(); });
  const cx = S1.P.reduce((a, p) => a + p[0], 0) / S1.n, cy = S1.P.reduce((a, p) => a + p[1], 0) / S1.n, c = P1([cx, cy]);
  ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(c[0] - 7, c[1] - 7); ctx.lineTo(c[0] + 7, c[1] + 7); ctx.moveTo(c[0] + 7, c[1] - 7); ctx.lineTo(c[0] - 7, c[1] + 7); ctx.stroke();
}

// ==========================================================================
// Tab 2: avoidance

function ttc(px, py, vx, vy, R) {
  const c = px * px + py * py - R * R;
  if (c <= 0) return 0;
  const a = vx * vx + vy * vy, b = -2 * (px * vx + py * vy), disc = b * b - 4 * a * c;
  if (a < 1e-12 || disc <= 0 || b >= 0) return Infinity;
  const t = (-b - Math.sqrt(disc)) / (2 * a);
  return t >= 0 ? t : Infinity;
}
const CANDS = [[0, 0]];
for (const sp of [0.25, 0.5, 0.75, 1.0]) for (let k = 0; k < 32; k++) { const a = -Math.PI + (2 * Math.PI * k) / 32; CANDS.push([sp * Math.cos(a), sp * Math.sin(a)]); }
function candTTC(v, vc, nbs, R, recip) {
  const vt = recip ? [2 * v[0] - vc[0], 2 * v[1] - vc[1]] : v;
  let m = Infinity;
  for (const [p, vo] of nbs) m = Math.min(m, ttc(p[0], p[1], vt[0] - vo[0], vt[1] - vo[1], R));
  return m;
}
function chooseVelocity(vp, vc, nbs, R, tau, recip) {
  let best = null, bk = null;
  for (const v of CANDS) {
    const t = candTTC(v, vc, nbs, R, recip), d = Math.hypot(v[0] - vp[0], v[1] - vp[1]);
    const key = t > tau ? [0, d, 0] : [1, -t, d];
    if (!bk || key[0] < bk[0] || (key[0] === bk[0] && (key[1] < bk[1] || (key[1] === bk[1] && key[2] < bk[2])))) { best = v; bk = key; }
  }
  return best;
}
const S2 = { mode: 2, n: 8, tau: 2, run: 0, sel: -1, sys: null };
function newSwap() {
  const r = rng(1000 + S2.run++), n = S2.n, P = [], G = [];
  for (let i = 0; i < n; i++) { const th = (2 * Math.PI * i) / n + 0.05 * r.n(); P.push([4 * Math.cos(th), 4 * Math.sin(th)]); G.push([-P[i][0], -P[i][1]]); }
  return { P, G, V: P.map(() => [0, 0]), trails: P.map((p) => [p.slice()]), t: 0, coll: new Set(), minD: Infinity, done: null, wig: 0, prevH: P.map(() => NaN), acc: 0 };
}
function prefVel(s, i) { const dx = s.G[i][0] - s.P[i][0], dy = s.G[i][1] - s.P[i][1], d = Math.hypot(dx, dy); if (d < 0.05) return [0, 0]; const sp = Math.min(1, d / 0.5); return [(dx / d) * sp, (dy / d) * sp]; }
function nbsOf(s, i) { const out = []; for (let j = 0; j < s.P.length; j++) if (j !== i && Math.hypot(s.P[j][0] - s.P[i][0], s.P[j][1] - s.P[i][1]) < 4) out.push([[s.P[j][0] - s.P[i][0], s.P[j][1] - s.P[i][1]], s.V[j]]); return out; }
function step2(s) {
  const n = s.P.length, dt = 0.1, R = 0.6;
  const Vn = s.P.map((_, i) => { const vp = prefVel(s, i); return S2.mode === 0 ? vp : chooseVelocity(vp, s.V[i], nbsOf(s, i), R, S2.tau, S2.mode === 2); });
  s.V = Vn;
  for (let i = 0; i < n; i++) {
    s.P[i] = [s.P[i][0] + dt * s.V[i][0], s.P[i][1] + dt * s.V[i][1]];
    s.trails[i].push(s.P[i].slice());
    const sp = Math.hypot(...s.V[i]);
    if (sp > 0.05) { const h = Math.atan2(s.V[i][1], s.V[i][0]); if (!isNaN(s.prevH[i])) s.wig += Math.abs(((h - s.prevH[i] + 3 * Math.PI) % (2 * Math.PI)) - Math.PI); s.prevH[i] = h; }
  }
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const d = Math.hypot(s.P[i][0] - s.P[j][0], s.P[i][1] - s.P[j][1]); s.minD = Math.min(s.minD, d); if (d < R) s.coll.add(i * 100 + j); }
  s.t += dt;
  if (!s.done && s.P.every((p, i) => Math.hypot(p[0] - s.G[i][0], p[1] - s.G[i][1]) < 0.1)) s.done = s.t;
}
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st || !S2.sys) return;
  const s = S2.sys;
  st.innerHTML = stats([
    ["time", `${num(s.t, 1)} s`, s.done ? `all in at ${num(s.done, 1)} s` : "on the way"],
    ["collisions", `${s.coll.size}`, "pairs touched"],
    ["closest pair", s.minD < Infinity ? `${num(s.minD, 2)} m` : "–", "touching below 0.60"],
    ["heading wiggle", `${Math.round((s.wig * 180) / Math.PI / s.P.length)}°`, "per robot"],
  ]);
}
function reset2() {
  stopLoop(); S2.sys = newSwap(); refresh2(); stage.draw();
  startLoop((dt) => { const s = S2.sys; s.acc += dt; while (s.acc > 0.1) { step2(s); s.acc -= 0.1; } refresh2(); return !(s.done && s.t > s.done + 1) && s.t < 40; });
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Getting out of each other's way</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Robots of radius 0.3 m on a circle swap to the opposite side, all through the middle. Each picks a velocity from 129 candidates every 0.1 s. <b>Click a robot</b> to see its candidates.</p>
    <div class="btn-row" id="k2"></div>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note"><b>VO</b> (velocity obstacles) assumes the others keep their velocity: everyone swerves, then swings back, and robots swing into each other. <b>RVO</b> (reciprocal) assumes the other does half the avoiding, testing 2<i>v</i> − <i>v</i><sub>now</sub>: no collisions, much less wiggle. Candidates: red would collide within the horizon, green would not; orange is where the robot wants to go.</p>`;
  segmented(panel.querySelector("#k2"), ["None", "VO", "RVO"], S2.mode, (i) => { S2.mode = i; reset2(); });
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "robots", min: 2, max: 12, step: 1, value: S2.n, decimals: 0, onInput: (v) => { S2.n = v; S2.sel = -1; reset2(); } });
  slider(sl, { label: "horizon", min: 0.5, max: 4, step: 0.25, value: S2.tau, unit: " s", decimals: 2, onInput: (v) => { S2.tau = v; } });
  button(panel.querySelector("#b2"), "Run again", reset2, { primary: true });
  caption.innerHTML = `<b>Avoidance</b>: each robot heads for the point opposite its start. Red rings: robots touching.`;
  hint.textContent = "Click a robot";
  ptr = { down(p) { if (!L2.k || !S2.sys) return; let best = -1, bd = 0.5 * L2.k; S2.sys.P.forEach((q, i) => { const c = P2(q); const d = Math.hypot(c[0] - p[0], c[1] - p[1]); if (d < bd) { bd = d; best = i; } }); S2.sel = best; stage.draw(); } };
  reset2();
}
const L2 = {};
const P2 = (q) => [L2.cx + q[0] * L2.k, L2.cy - q[1] * L2.k];
function draw2(s) {
  if (!S2.sys) return;
  const ctx = s.ctx, top = 100, k = Math.min((s.w - 40) / 10.4, (s.h - top - 20) / 10.4);
  Object.assign(L2, { k, cx: s.w / 2, cy: top + 5.2 * k });
  const sy = S2.sys;
  ctx.strokeStyle = "rgba(0,0,0,.08)"; ctx.beginPath(); ctx.arc(L2.cx, L2.cy, 4 * k, 0, 7); ctx.stroke();
  sy.trails.forEach((tr, i) => { ctx.strokeStyle = COLS[i % COLS.length]; ctx.lineWidth = 1.3; ctx.beginPath(); tr.forEach((p, j) => (j ? ctx.lineTo(...P2(p)) : ctx.moveTo(...P2(p)))); ctx.stroke(); });
  sy.G.forEach((g, i) => { const c = P2(g); ctx.strokeStyle = COLS[i % COLS.length]; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(c[0] - 5, c[1] - 5); ctx.lineTo(c[0] + 5, c[1] + 5); ctx.moveTo(c[0] + 5, c[1] - 5); ctx.lineTo(c[0] - 5, c[1] + 5); ctx.stroke(); });
  const n = sy.P.length;
  sy.P.forEach((p, i) => {
    const c = P2(p); let touching = false;
    for (let j = 0; j < n; j++) if (j !== i && Math.hypot(sy.P[j][0] - p[0], sy.P[j][1] - p[1]) < 0.6) touching = true;
    ctx.fillStyle = COLS[i % COLS.length]; ctx.globalAlpha = 0.75; ctx.beginPath(); ctx.arc(c[0], c[1], 0.3 * k, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
    if (touching) { ctx.strokeStyle = RED; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(c[0], c[1], 0.3 * k + 3, 0, 7); ctx.stroke(); }
  });
  if (S2.sel >= 0 && S2.sel < n) {
    const i = S2.sel, c = P2(sy.P[i]), nbs = nbsOf(sy, i), vp = prefVel(sy, i), recip = S2.mode === 2;
    for (const v of CANDS) { const t = candTTC(v, sy.V[i], nbs, 0.6, recip); ctx.fillStyle = t > S2.tau ? GREEN : RED; ctx.beginPath(); ctx.arc(c[0] + v[0] * k, c[1] - v[1] * k, 2.2, 0, 7); ctx.fill(); }
    ctx.strokeStyle = ORANGE; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...c); ctx.lineTo(c[0] + vp[0] * k, c[1] - vp[1] * k); ctx.stroke();
    ctx.strokeStyle = INK; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(...c); ctx.lineTo(c[0] + sy.V[i][0] * k, c[1] - sy.V[i][1] * k); ctx.stroke();
    ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(c[0], c[1], 1.0 * k, 0, 7); ctx.stroke();
  }
}

// ==========================================================================
// Tab 3: warehouse

const GW = 24, GH = 12;
const GRID = Array.from({ length: GH }, () => new Array(GW).fill(0));
for (const y of [3, 4, 7, 8]) for (const x0 of [3, 9, 15]) for (let x = x0; x < x0 + 5; x++) GRID[y][x] = 1;
const PICKS = [];
for (const y of [2, 5, 6, 9]) for (let x = 3; x < 20; x++) if (!GRID[y][x]) PICKS.push([x, y]);
const DIRS = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]];
const key = (x, y, t) => `${x},${y},${t}`;
const ekey = (a, b, t) => `e${a[0]},${a[1]},${b[0]},${b[1]},${t}`;
function bfsPath(s, g) {
  const prev = new Map([[`${s[0]},${s[1]}`, null]]), q = [s];
  for (let h = 0; h < q.length; h++) {
    const c = q[h]; if (c[0] === g[0] && c[1] === g[1]) break;
    for (const [dx, dy] of DIRS.slice(1)) { const n = [c[0] + dx, c[1] + dy], kk = `${n[0]},${n[1]}`; if (n[0] < 0 || n[1] < 0 || n[0] >= GW || n[1] >= GH || GRID[n[1]][n[0]] || prev.has(kk)) continue; prev.set(kk, c); q.push(n); }
  }
  const out = []; let c = g;
  while (c) { out.push(c); c = prev.get(`${c[0]},${c[1]}`); }
  return out.reverse();
}
function heapPush(h, x) { h.push(x); let i = h.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (h[p][0] <= h[i][0]) break; [h[p], h[i]] = [h[i], h[p]]; i = p; } }
function heapPop(h) { const top = h[0], last = h.pop(); if (h.length) { h[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < h.length && h[l][0] < h[m][0]) m = l; if (r < h.length && h[r][0] < h[m][0]) m = r; if (m === i) break; [h[m], h[i]] = [h[i], h[m]]; i = m; } } return top; }
function spaceTimeAstar(s, g, res, goalLast, maxT) {
  const lastG = goalLast.get(`${g[0]},${g[1]}`) ?? -1, hf = (c) => Math.abs(c[0] - g[0]) + Math.abs(c[1] - g[1]);
  const open = [[hf(s), 0, s]], came = new Map(), seen = new Set([key(s[0], s[1], 0)]);
  let tie = 0;
  while (open.length) {
    const [, t, c] = heapPop(open);
    if (c[0] === g[0] && c[1] === g[1] && t > lastG) {
      const path = [c]; let kk = key(c[0], c[1], t);
      while (came.has(kk)) { const [pc, pt] = came.get(kk); path.push(pc); kk = key(pc[0], pc[1], pt); }
      return path.reverse();
    }
    if (t >= maxT) continue;
    for (const [dx, dy] of DIRS) {
      const n = [c[0] + dx, c[1] + dy];
      if (n[0] < 0 || n[1] < 0 || n[0] >= GW || n[1] >= GH || GRID[n[1]][n[0]]) continue;
      const nk = key(n[0], n[1], t + 1);
      if (res.has(nk) || res.has(ekey(n, c, t)) || seen.has(nk)) continue;
      seen.add(nk); came.set(nk, [c, t]);
      heapPush(open, [t + 1 + hf(n) + 1e-6 * tie++, t + 1, n]);
    }
  }
  return null;
}
function prioritized(S, G, order, maxT = 120) {
  const res = new Set(), goalLast = new Map(), paths = new Array(S.length);
  for (let k = 0; k < order.length; k++) {
    const i = order[k], r = new Set(res);
    for (const j of order.slice(k + 1)) { r.add(key(S[j][0], S[j][1], 0)); r.add(key(S[j][0], S[j][1], 1)); }
    const p = spaceTimeAstar(S[i], G[i], r, goalLast, maxT);
    if (!p) return null;
    paths[i] = p;
    p.forEach((c, t) => { res.add(key(c[0], c[1], t)); if (t + 1 < p.length) res.add(ekey(c, p[t + 1], t)); const kk = `${c[0]},${c[1]}`; goalLast.set(kk, Math.max(goalLast.get(kk) ?? -1, t)); });
    const e = p[p.length - 1];
    for (let t = p.length; t <= maxT; t++) res.add(key(e[0], e[1], t));
  }
  return paths;
}
const at = (p, t) => p[Math.max(0, Math.min(t, p.length - 1))];
function conflictsAt(paths, t) {
  const cells = new Map(), out = [];
  paths.forEach((p, i) => { const c = at(p, t), kk = `${c[0]},${c[1]}`; if (cells.has(kk)) out.push(c); else cells.set(kk, i); });
  for (let i = 0; i < paths.length; i++) for (let j = i + 1; j < paths.length; j++) {
    const a0 = at(paths[i], t), a1 = at(paths[i], t + 1), b0 = at(paths[j], t), b1 = at(paths[j], t + 1);
    if (a0[0] === b1[0] && a0[1] === b1[1] && b0[0] === a1[0] && b0[1] === a1[1] && (a0[0] !== a1[0] || a0[1] !== a1[1])) out.push([(a0[0] + a1[0]) / 2, (a0[1] + a1[1]) / 2]);
  }
  return out;
}
const S3 = { n: 8, mode: 1, seed: 3, W: null, t: 0 };
function newWarehouse() {
  const r = rng(S3.seed * 104729), idx = PICKS.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const S = Array.from({ length: S3.n }, (_, i) => [2 + 2 * i, 0]), G = idx.slice(0, S3.n).map((i) => PICKS[i]);
  const ind = S.map((s, i) => bfsPath(s, G[i]));
  let order = S.map((_, i) => i), pri = prioritized(S, G, order), tries = 1;
  while (!pri && tries < 10) { for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } pri = prioritized(S, G, order); tries++; }
  const count = (paths) => { if (!paths) return 0; const T = Math.max(...paths.map((p) => p.length)); let c = 0; for (let t = 0; t < T; t++) c += conflictsAt(paths, t).length; return c; };
  S3.W = { S, G, ind, pri, tries, cInd: count(ind), cPri: count(pri) };
  S3.t = 0;
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st || !S3.W) return;
  const w = S3.W, paths = S3.mode ? w.pri : w.ind;
  if (!paths) { st.innerHTML = stats([["prioritized", "failed", `no order of ${w.tries} worked`]]); return; }
  const mk = Math.max(...paths.map((p) => p.length - 1)), soc = paths.reduce((s, p) => s + p.length - 1, 0), socI = w.ind.reduce((s, p) => s + p.length - 1, 0);
  st.innerHTML = stats([
    ["step", `${Math.min(Math.floor(S3.t), mk)}`, `of ${mk} (the makespan)`],
    ["conflicts", `${S3.mode ? w.cPri : w.cInd}`, "robots in one cell, or swapping"],
    ["total steps", `${soc}`, S3.mode ? `${num(100 * (soc / socI - 1), 1)} % more than ignoring each other` : "each robot's own shortest path"],
    ["orders tried", S3.mode ? `${w.tries}` : "–", S3.mode ? "priority orders until one worked" : ""],
  ]);
}
function play3() { stopLoop(); S3.t = 0; startLoop((dt) => { const paths = S3.mode ? S3.W.pri : S3.W.ind; if (!paths) return false; const T = Math.max(...paths.map((p) => p.length)); S3.t += dt * 3; refresh3(); return S3.t < T + 1; }); }
function buildTab3() {
  panel.innerHTML = `
    <h2>Planning routes together</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Robots leave the dock at the bottom for pick points (crosses) between the shelves. One step per cell; waiting is a step too.</p>
    <div class="btn-row" id="k3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note"><b>Independent</b>: each robot takes its own shortest path and ignores the others; red rings mark conflicts as they happen. <b>Prioritized</b>: robots are planned one after another with A* in space and time, treating the earlier robots' paths as moving obstacles. No conflicts, at the price of some waiting and detours.</p>`;
  segmented(panel.querySelector("#k3"), ["Independent", "Prioritized"], S3.mode, (i) => { S3.mode = i; play3(); });
  slider(panel.querySelector("#sl3"), { label: "robots", min: 2, max: 11, step: 1, value: S3.n, decimals: 0, onInput: (v) => { S3.n = v; newWarehouse(); play3(); } });
  const b = panel.querySelector("#b3");
  button(b, "New goals", () => { S3.seed++; newWarehouse(); play3(); }, { primary: true });
  button(b, "Replay", play3);
  caption.innerHTML = `<b>Warehouse</b>: shelves (dark), each robot's planned path (thin) and its goal (cross).`;
  hint.textContent = "Switch Independent / Prioritized";
  ptr = { down() {} };
  if (!S3.W) newWarehouse();
  play3();
}
const L3 = {};
function draw3(s) {
  if (!S3.W) return;
  const ctx = s.ctx, top = 100, k = Math.min((s.w - 40) / GW, (s.h - top - 20) / GH);
  Object.assign(L3, { k, x: (s.w - GW * k) / 2, y: top });
  const C = (x, y) => [L3.x + (x + 0.5) * k, L3.y + (GH - 0.5 - y) * k];
  for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) { ctx.fillStyle = GRID[y][x] ? "#4a4f57" : (x + y) % 2 ? "#f4f5f7" : "#eceef1"; ctx.fillRect(L3.x + x * k, L3.y + (GH - 1 - y) * k, k, k); }
  ctx.fillStyle = "rgba(36,87,214,.08)"; ctx.fillRect(L3.x, L3.y + (GH - 1) * k, GW * k, k);
  const w = S3.W, paths = S3.mode ? w.pri : w.ind;
  if (!paths) return;
  paths.forEach((p, i) => { ctx.strokeStyle = COLS[i % COLS.length]; ctx.globalAlpha = 0.35; ctx.lineWidth = 2; ctx.beginPath(); p.forEach((c, j) => (j ? ctx.lineTo(...C(...c)) : ctx.moveTo(...C(...c)))); ctx.stroke(); ctx.globalAlpha = 1; });
  w.G.forEach((g, i) => { const c = C(...g), r = k * 0.28; ctx.strokeStyle = COLS[i % COLS.length]; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(c[0] - r, c[1] - r); ctx.lineTo(c[0] + r, c[1] + r); ctx.moveTo(c[0] + r, c[1] - r); ctx.lineTo(c[0] - r, c[1] + r); ctx.stroke(); });
  const t = S3.t, ti = Math.floor(t), f = t - ti;
  paths.forEach((p, i) => { const a = at(p, ti), b = at(p, ti + 1), c = C(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])); ctx.fillStyle = COLS[i % COLS.length]; ctx.beginPath(); ctx.arc(c[0], c[1], k * 0.36, 0, 7); ctx.fill(); });
  for (const c of conflictsAt(paths, ti)) { const q = C(...c); ctx.strokeStyle = RED; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(q[0], q[1], k * 0.55, 0, 7); ctx.stroke(); }
}

// ==========================================================================
let ptr = { down() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { ptr.down(pos(e)); if (ptr.move) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => ptr.move && ptr.move(pos(e)));
canvas.addEventListener("pointerup", (e) => ptr.up && ptr.up(pos(e)));
canvas.addEventListener("pointercancel", () => ptr.up && ptr.up());

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Consensus", "Avoidance", "Warehouse"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#avoid": 1, "#warehouse": 2 }[location.hash] ?? 0);
reportHeight();
