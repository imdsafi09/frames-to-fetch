// RRT Lab: Lesson 11.3
//   Tab 1  "RRT"   a tree growing live; step size and goal bias on sliders; shortcut the path
//   Tab 2  "RRT*"  choose-parent and rewire: the path keeps shortening; cost against iterations
//   Tab 3  "PRM"   a roadmap built once; drag start and goal and every query is answered instantly (or not)

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7c4dbd";
const SIZE = 10, RES = 0.05;
let tab = 0;

// ------------------------------------------------------------------ loop, helpers
let loopId = null, loopGen = 0;
function startLoop(fn) {
  stopLoop();
  const gen = loopGen;
  const tick = () => {
    if (gen !== loopGen) return;
    if (fn() === false) { loopId = null; return; }
    loopId = requestAnimationFrame(tick);
  };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
  loopGen++;
  if (loopId !== null) cancelAnimationFrame(loopId);
  loopId = null;
}
const running = () => loopId !== null;
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function rngFrom(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
let seed = 1;

// ------------------------------------------------------------------ the world
const FIELDS = {
  field: { rects: [[2, 0, 2.5, 6], [4.5, 4, 5, 10], [7, 0, 7.5, 6.5]], circs: [[3.5, 8, 0.6], [6, 7.6, 0.5], [8.6, 3, 0.7], [1.2, 4.2, 0.4], [3.4, 2.5, 0.5], [6, 2, 0.6]] },
  narrow: { rects: [[4.8, 0, 5.2, 4.85], [4.8, 5.15, 5.2, 10]], circs: [] },
  open: { rects: [], circs: [[5, 5, 1.2]] },
};
const W = { rects: [], circs: [], s: [1, 1], g: [9, 9], name: "field" };
function loadField(name) { W.name = name; W.rects = FIELDS[name].rects.map((r) => r.slice()); W.circs = FIELDS[name].circs.map((c) => c.slice()); W.s = [1, 1]; W.g = [9, 9]; }
loadField("field");
function free(x, y) {
  if (x < 0 || y < 0 || x > SIZE || y > SIZE) return false;
  for (const [x0, y0, x1, y1] of W.rects) if (x >= x0 && x <= x1 && y >= y0 && y <= y1) return false;
  for (const [cx, cy, r] of W.circs) if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) return false;
  return true;
}
function segFree(a, b) {
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]), k = Math.max(1, Math.ceil(L / RES));
  for (let i = 0; i <= k; i++) { const t = i / k; if (!free(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))) return false; }
  return true;
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const plen = (P) => { let s = 0; for (let k = 1; k < P.length; k++) s += dist(P[k - 1], P[k]); return s; };
function shortcut(P, rnd, tries = 200) {
  P = P.map((p) => p.slice());
  for (let t = 0; t < tries && P.length > 2; t++) {
    const seg = [], cum = [0];
    for (let k = 1; k < P.length; k++) { seg.push(dist(P[k - 1], P[k])); cum.push(cum[k - 1] + seg[k - 1]); }
    let s1 = rnd() * cum[cum.length - 1], s2 = rnd() * cum[cum.length - 1];
    if (s1 > s2) [s1, s2] = [s2, s1];
    let i1 = 0, i2 = 0;
    while (i1 < seg.length - 1 && cum[i1 + 1] <= s1) i1++;
    while (i2 < seg.length - 1 && cum[i2 + 1] <= s2) i2++;
    if (i2 <= i1) continue;
    const lerp = (i, s) => { const f = (s - cum[i]) / Math.max(seg[i], 1e-12); return [P[i][0] + f * (P[i + 1][0] - P[i][0]), P[i][1] + f * (P[i + 1][1] - P[i][1])]; };
    const a = lerp(i1, s1), b = lerp(i2, s2);
    if (segFree(a, b)) P = P.slice(0, i1 + 1).concat([a, b], P.slice(i2 + 1));
  }
  return P;
}

// ------------------------------------------------------------------ layout
const L = {};
function layout(s, plot = false) {
  const top = 58, pad = 14;
  const avail = plot ? Math.min(s.w * 0.6, s.w - 260) : s.w - 2 * pad;
  L.size = Math.max(80, Math.min(avail, s.h - top - pad));
  L.x0 = plot ? pad : (s.w - L.size) / 2;
  L.y0 = top + Math.max(0, (s.h - top - pad - L.size) / 2);
  L.px0 = L.x0 + L.size + 26; L.pw = s.w - L.px0 - pad; L.py0 = L.y0; L.ph = Math.min(L.size * 0.6, 260);
}
const toS = ([x, y]) => [L.x0 + (x / SIZE) * L.size, L.y0 + (1 - y / SIZE) * L.size];
const toW = ([sx, sy]) => [((sx - L.x0) / L.size) * SIZE, (1 - (sy - L.y0) / L.size) * SIZE];
function drawWorld(ctx) {
  ctx.fillStyle = "#fbfbfc"; ctx.fillRect(L.x0, L.y0, L.size, L.size);
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.strokeRect(L.x0, L.y0, L.size, L.size);
  ctx.fillStyle = GREY;
  const k = L.size / SIZE;
  for (const [x0, y0, x1, y1] of W.rects) { const [sx, sy] = toS([x0, y1]); ctx.fillRect(sx, sy, (x1 - x0) * k, (y1 - y0) * k); }
  for (const [cx, cy, r] of W.circs) { const [sx, sy] = toS([cx, cy]); ctx.beginPath(); ctx.arc(sx, sy, r * k, 0, 2 * Math.PI); ctx.fill(); }
}
function drawEnds(ctx) {
  for (const [p, col, lbl] of [[W.s, GREEN, "S"], [W.g, RED, "G"]]) {
    const [x, y] = toS(p);
    ctx.fillStyle = col; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 9, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = "bold 10px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(lbl, x, y + 0.5);
  }
}
function drawTree(ctx, N, P, n, col, width = 0.8, alpha = 0.8) {
  ctx.strokeStyle = col; ctx.lineWidth = width; ctx.globalAlpha = alpha; ctx.beginPath();
  for (let i = 1; i < n; i++) { if (P[i] < 0) continue; const a = toS(N[P[i]]), b = toS(N[i]); ctx.moveTo(...a); ctx.lineTo(...b); }
  ctx.stroke(); ctx.globalAlpha = 1;
}
function drawPath(ctx, P, col, width = 3, dash = null) {
  if (!P) return;
  ctx.strokeStyle = col; ctx.lineWidth = width; ctx.lineJoin = "round"; if (dash) ctx.setLineDash(dash);
  ctx.beginPath(); P.forEach((p, i) => (i ? ctx.lineTo(...toS(p)) : ctx.moveTo(...toS(p)))); ctx.stroke(); ctx.setLineDash([]);
}

// ------------------------------------------------------------------ pointer: drag S/G, click adds or removes a post
let drag = null, onWorld = () => {};
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => {
  const p = pos(e);
  if (p[0] < L.x0 || p[0] > L.x0 + L.size || p[1] < L.y0 || p[1] > L.y0 + L.size) return;
  const w = toW(p);
  for (const key of ["s", "g"]) {
    const sp = toS(W[key]);
    if (Math.hypot(sp[0] - p[0], sp[1] - p[1]) < 13) { drag = key; return; }
  }
  const ci = W.circs.findIndex(([cx, cy, r]) => Math.hypot(cx - w[0], cy - w[1]) <= r);
  if (ci >= 0) W.circs.splice(ci, 1);
  else W.circs.push([w[0], w[1], 0.45]);
  if (!free(...W.s) || !free(...W.g)) { if (ci < 0) W.circs.pop(); return; }
  onWorld(true);
});
canvas.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const w = toW(pos(e));
  if (!free(w[0], w[1])) return;
  W[drag] = w;
  onWorld(false);
});
const up = () => { if (drag) { drag = null; onWorld(true); } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);
function worldButtons(parent, rebuild) {
  segmented(parent, ["Field", "Narrow gap", "Open"], ["field", "narrow", "open"].indexOf(W.name), (i) => { stopLoop(); loadField(["field", "narrow", "open"][i]); rebuild(); });
}

// ==========================================================================
// Tab 1: RRT

const R = { step: 0.5, bias: 0.05, N: [], P: [], it: 0, path: null, sc: null, rnd: null, speed: 3 };
function rrtReset() { R.N = [W.s.slice()]; R.P = [-1]; R.it = 0; R.path = null; R.sc = null; R.rnd = rngFrom(seed * 7919); }
function rrtStep() {
  if (R.path) return;
  R.it++;
  const tgt = R.rnd() < R.bias ? W.g : [R.rnd() * SIZE, R.rnd() * SIZE];
  let bi = 0, bd = Infinity;
  for (let i = 0; i < R.N.length; i++) { const d = (R.N[i][0] - tgt[0]) ** 2 + (R.N[i][1] - tgt[1]) ** 2; if (d < bd) { bd = d; bi = i; } }
  const near = R.N[bi], L0 = Math.sqrt(bd);
  const q = L0 <= R.step ? tgt.slice() : [near[0] + ((tgt[0] - near[0]) * R.step) / L0, near[1] + ((tgt[1] - near[1]) * R.step) / L0];
  if (!segFree(near, q)) return;
  R.N.push(q); R.P.push(bi);
  if (dist(q, W.g) <= R.step && segFree(q, W.g)) {
    R.N.push(W.g.slice()); R.P.push(R.N.length - 2);
    const path = [];
    for (let j = R.N.length - 1; j !== -1; j = R.P[j]) path.push(R.N[j]);
    R.path = path.reverse();
  }
}
function refresh1() {
  panel.querySelector("#st1").innerHTML = statRows([
    ["iterations", `${R.it}`, `${R.N.length} nodes (failed extensions are discarded)`],
    ["path", R.path ? `<b>${num(plen(R.path), 2)} m</b>` : running() ? "growing…" : "none yet", R.path ? `${R.path.length - 1} edges` : ""],
    ["after shortcutting", R.sc ? `<b style="color:${GREEN}">${num(plen(R.sc), 2)} m</b>` : "–", R.sc ? `${num(100 * (1 - plen(R.sc) / plen(R.path)), 0)} % shorter` : "press Shortcut once a path is found"],
  ]);
}
function grow1() {
  rrtReset(); refresh1();
  startLoop(() => {
    for (let k = 0; k < R.speed && !R.path && R.it < 20000; k++) rrtStep();
    refresh1(); stage.draw();
    return !R.path && R.it < 20000;
  });
}
function buildTab1() {
  panel.innerHTML = `
    <h2>A tree that rushes into empty space</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Each iteration draws a random point (or, with the goal-bias probability, the goal), finds the nearest node of the tree, and steps towards the point. The new node is kept if the edge is free. The tree stops when a node can see the goal.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="w1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">The tree reaches into open space first: a node at the edge of the tree is closest to a large region of the field, so random points pick it often. Try a 2 m step, and a goal bias of 0.5. Then switch to the narrow gap: the tree spreads over the whole left half before it finds the way through.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "step", min: 0.1, max: 2, step: 0.05, value: R.step, unit: " m", decimals: 2, color: BLUE, onInput: (v) => { R.step = v; grow1(); } });
  slider(sl, { label: "bias", min: 0, max: 0.6, step: 0.01, value: R.bias, unit: "", decimals: 2, color: RED, onInput: (v) => { R.bias = v; grow1(); } });
  slider(sl, { label: "speed", min: 1, max: 30, step: 1, value: R.speed, unit: "", decimals: 0, color: GREY, onInput: (v) => { R.speed = v; } });
  worldButtons(panel.querySelector("#w1"), () => { grow1(); stage.draw(); });
  const b = panel.querySelector("#b1");
  button(b, "Grow again", () => { seed++; grow1(); }, { primary: true });
  button(b, "Shortcut", () => { if (R.path) { R.sc = shortcut(R.path, rngFrom(seed * 31)); refresh1(); stage.draw(); } });
  button(b, "Finish", () => { stopLoop(); while (!R.path && R.it < 20000) rrtStep(); refresh1(); stage.draw(); });
  caption.innerHTML = `<b>RRT</b>: the tree in <span style="color:${BLUE}">blue</span>, its path in <span style="color:${RED}">red</span>, the shortcut path dashed <span style="color:${GREEN}">green</span>.`;
  hint.textContent = "Drag S or G; click to add or remove a post";
  onWorld = (final) => { if (final) grow1(); else { stopLoop(); rrtReset(); while (!R.path && R.it < 20000) rrtStep(); refresh1(); stage.draw(); } };
  grow1();
}
function draw1(s) {
  layout(s);
  const { ctx } = s;
  drawWorld(ctx);
  drawTree(ctx, R.N, R.P, R.N.length, BLUE);
  drawPath(ctx, R.path, RED, 3);
  drawPath(ctx, R.sc, GREEN, 2.5, [7, 5]);
  drawEnds(ctx);
}

// ==========================================================================
// Tab 2: RRT*

const S = { step: 0.5, gamma: 6, maxIt: 3000, N: [], P: [], C: [], K: [], it: 0, hist: [], best: null, rnd: null, speed: 25 };
function starReset() { S.N = [W.s.slice()]; S.P = [-1]; S.C = [0]; S.K = [[]]; S.it = 0; S.hist = []; S.best = null; S.rnd = rngFrom(seed * 104729); }
function starStep() {
  S.it++;
  const tgt = S.rnd() < 0.05 ? W.g : [S.rnd() * SIZE, S.rnd() * SIZE];
  let bi = 0, bd = Infinity;
  const n = S.N.length;
  for (let i = 0; i < n; i++) { const d = (S.N[i][0] - tgt[0]) ** 2 + (S.N[i][1] - tgt[1]) ** 2; if (d < bd) { bd = d; bi = i; } }
  const near = S.N[bi], L0 = Math.sqrt(bd);
  const q = L0 <= S.step ? tgt.slice() : [near[0] + ((tgt[0] - near[0]) * S.step) / L0, near[1] + ((tgt[1] - near[1]) * S.step) / L0];
  if (!segFree(near, q)) return;
  const r = Math.min(S.step, S.gamma * Math.sqrt(Math.log(n + 1) / (n + 1)));
  const nb = [];
  for (let i = 0; i < n; i++) { const d = dist(S.N[i], q); if (d <= r) nb.push([i, d]); }
  let best = bi, bc = S.C[bi] + dist(near, q);
  nb.sort((a, b) => S.C[a[0]] + a[1] - (S.C[b[0]] + b[1]));
  for (const [i, d] of nb) { if (S.C[i] + d >= bc - 1e-12) break; if (segFree(S.N[i], q)) { best = i; bc = S.C[i] + d; break; } }
  S.N.push(q); S.P.push(best); S.C.push(bc); S.K.push([]); S.K[best].push(n);
  for (const [i, d] of nb) {
    if (i === best) continue;
    const c = bc + d;
    if (c < S.C[i] - 1e-12 && segFree(q, S.N[i])) {
      const ks = S.K[S.P[i]]; ks.splice(ks.indexOf(i), 1);
      S.P[i] = n; S.K[n].push(i);
      const delta = c - S.C[i], stack = [i];
      while (stack.length) { const u = stack.pop(); S.C[u] += delta; for (const v of S.K[u]) stack.push(v); }
    }
  }
}
function starBest() {
  let bj = -1, bc = Infinity;
  for (let j = 0; j < S.N.length; j++) {
    const dg = dist(S.N[j], W.g);
    if (dg <= S.step && S.C[j] + dg < bc && segFree(S.N[j], W.g)) { bj = j; bc = S.C[j] + dg; }
  }
  if (bj < 0) { S.best = null; return; }
  const path = [W.g.slice()];
  for (let j = bj; j !== -1; j = S.P[j]) path.push(S.N[j]);
  S.best = path.reverse();
}
function refresh2() {
  panel.querySelector("#st2").innerHTML = statRows([
    ["iterations", `${S.it} of ${S.maxIt}`, `${S.N.length} nodes`],
    ["best path", S.best ? `<b>${num(plen(S.best), 2)} m</b>` : "none yet", S.hist.length > 1 && S.best ? `first found: ${num(S.hist.find((h) => isFinite(h[1]))?.[1] ?? NaN, 2)} m` : ""],
    ["rewiring radius", num(Math.min(S.step, S.gamma * Math.sqrt(Math.log(S.N.length + 1) / (S.N.length + 1))), 2) + " m", "min(step, γ·√(log n / n))"],
  ]);
}
function grow2() {
  starReset(); refresh2();
  startLoop(() => {
    for (let k = 0; k < S.speed && S.it < S.maxIt; k++) starStep();
    starBest();
    S.hist.push([S.it, S.best ? plen(S.best) : Infinity]);
    refresh2(); stage.draw();
    return S.it < S.maxIt;
  });
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Choose a parent, then rewire</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">RRT* adds each node like RRT, then looks at every node within the rewiring radius. It connects the new node to whichever neighbour gives the cheapest path from the start, and re-parents any neighbour that becomes cheaper through the new node. It never stops: the path keeps shortening.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="w2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">The tree's branches straighten into rays fanning out from the start: each node ends up with close to its shortest way home. The plot shows the best path against iterations, falling quickly at first and then slowly towards the optimum. Set γ to 0 and RRT* becomes plain RRT.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "γ", min: 0, max: 12, step: 0.5, value: S.gamma, unit: "", decimals: 1, color: PURPLE, onInput: (v) => { S.gamma = v; grow2(); } });
  slider(sl, { label: "step", min: 0.2, max: 1.5, step: 0.05, value: S.step, unit: " m", decimals: 2, color: BLUE, onInput: (v) => { S.step = v; grow2(); } });
  worldButtons(panel.querySelector("#w2"), () => { grow2(); stage.draw(); });
  const b = panel.querySelector("#b2");
  button(b, "Run again", () => { seed++; grow2(); }, { primary: true });
  button(b, "Pause", () => { stopLoop(); refresh2(); });
  caption.innerHTML = `<b>RRT*</b>: the tree in <span style="color:${PURPLE}">purple</span>, the best path so far in <span style="color:${RED}">red</span>.`;
  hint.textContent = "Drag S or G; click to add or remove a post";
  onWorld = (final) => { if (final) grow2(); else { stopLoop(); starReset(); stage.draw(); } };
  grow2();
}
function draw2(s) {
  layout(s, true);
  const { ctx } = s;
  drawWorld(ctx);
  drawTree(ctx, S.N, S.P, S.N.length, PURPLE, 0.7, 0.55);
  drawPath(ctx, S.best, RED, 3);
  drawEnds(ctx);
  // plot: best cost against iterations
  const x0 = L.px0, y0 = L.py0, w = L.pw, h = L.ph;
  if (w < 120) return;
  ctx.fillStyle = "#fafbfc"; ctx.fillRect(x0, y0, w, h); ctx.strokeStyle = "#e2e5ea"; ctx.strokeRect(x0, y0, w, h);
  const pts = S.hist.filter((p) => isFinite(p[1]));
  ctx.fillStyle = "#4a525c"; ctx.font = "600 12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText("best path length against iterations", x0, y0 - 8);
  if (pts.length < 2) return;
  const lo = Math.min(...pts.map((p) => p[1])) * 0.97, hi = Math.max(...pts.map((p) => p[1])) * 1.02;
  const X = (it) => x0 + 34 + ((w - 44) * it) / S.maxIt, Y = (v) => y0 + h - 20 - ((h - 34) * (v - lo)) / Math.max(hi - lo, 1e-6);
  ctx.strokeStyle = RED; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke();
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  ctx.fillText(`${num(hi, 1)} m`, x0 + 30, Y(hi)); ctx.fillText(`${num(lo, 1)} m`, x0 + 30, Y(lo));
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  ctx.fillText("0", X(0), y0 + h - 16); ctx.fillText(`${S.maxIt}`, X(S.maxIt), y0 + h - 16);
}

// ==========================================================================
// Tab 3: PRM

const M = { n: 150, k: 10, V: [], adj: [], comp: [], nc: 0, path: null, tb: 0, tq: 0 };
function prmBuild() {
  const rnd = rngFrom(seed * 15485863), t0 = performance.now();
  M.V = [];
  while (M.V.length < M.n) { const q = [rnd() * SIZE, rnd() * SIZE]; if (free(...q)) M.V.push(q); }
  M.adj = M.V.map(() => []);
  const have = new Set();
  for (let i = 0; i < M.n; i++) {
    const order = M.V.map((q, j) => [dist(q, M.V[i]), j]).sort((a, b) => a[0] - b[0]).slice(1, M.k + 1);
    for (const [d, j] of order) {
      const key = Math.min(i, j) * 100000 + Math.max(i, j);
      if (have.has(key)) continue;
      have.add(key);
      if (segFree(M.V[i], M.V[j])) { M.adj[i].push([j, d]); M.adj[j].push([i, d]); }
    }
  }
  M.comp = new Int32Array(M.n).fill(-1); M.nc = 0;
  for (let s0 = 0; s0 < M.n; s0++) {
    if (M.comp[s0] >= 0) continue;
    const st = [s0]; M.comp[s0] = M.nc;
    while (st.length) { const u = st.pop(); for (const [v] of M.adj[u]) if (M.comp[v] < 0) { M.comp[v] = M.nc; st.push(v); } }
    M.nc++;
  }
  M.tb = performance.now() - t0;
  prmQuery();
}
function prmQuery() {
  const t0 = performance.now(), n = M.n, S0 = n, G0 = n + 1;
  const g = M.adj.map((e) => e.slice()); g.push([], []);
  const pts = [W.s, W.g];
  pts.forEach((q, idx) => {
    const node = n + idx;
    M.V.map((v, j) => [dist(v, q), j]).sort((a, b) => a[0] - b[0]).slice(0, M.k).forEach(([d, j]) => { if (segFree(q, M.V[j])) { g[node].push([j, d]); g[j].push([node, d]); } });
  });
  if (segFree(W.s, W.g)) { const d = dist(W.s, W.g); g[S0].push([G0, d]); g[G0].push([S0, d]); }
  const D = new Float64Array(n + 2).fill(Infinity), came = new Int32Array(n + 2).fill(-1), done = new Uint8Array(n + 2);
  D[S0] = 0;
  for (;;) {
    let u = -1, du = Infinity;
    for (let i = 0; i < n + 2; i++) if (!done[i] && D[i] < du) { du = D[i]; u = i; }
    if (u < 0 || u === G0) break;
    done[u] = 1;
    for (const [v, w] of g[u]) if (du + w < D[v]) { D[v] = du + w; came[v] = u; }
  }
  const at = (i) => (i === S0 ? W.s : i === G0 ? W.g : M.V[i]);
  if (!isFinite(D[G0])) M.path = null;
  else { const p = []; for (let u = G0; u !== -1; u = came[u]) p.push(at(u)); M.path = p.reverse(); }
  M.tq = performance.now() - t0;
}
function refresh3() {
  panel.querySelector("#st3").innerHTML = statRows([
    ["roadmap", `${M.n} samples`, `${M.adj.reduce((a, e) => a + e.length, 0) / 2} edges, built in ${num(M.tb, 0)} ms`],
    ["components", M.nc === 1 ? `<b style="color:${GREEN}">1</b>` : `<b style="color:${RED}">${M.nc}</b>`, M.nc === 1 ? "one connected roadmap" : "separate islands, in different colours"],
    ["query", M.path ? `<b>${num(plen(M.path), 2)} m</b>` : `<b style="color:${RED}">no path</b>`, `answered in ${num(M.tq, 1)} ms`],
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Build once, query many times</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The roadmap is n free samples, each joined to its k nearest neighbours by free edges. A query joins the start and goal to the roadmap and runs Dijkstra over it (Lesson 11.2). Drag S and G: every new query reuses the same roadmap.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="w3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">On the narrow gap, with a hundred or so samples, the roadmap often falls into two islands (two colours), and queries across the wall fail although a path exists. Press Resample a few times, then add samples: the islands join once a sample lands near the gap.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "n", min: 20, max: 1200, step: 10, value: M.n, unit: "", decimals: 0, color: BLUE, onInput: (v) => { M.n = v; prmBuild(); refresh3(); stage.draw(); } });
  slider(sl, { label: "k", min: 2, max: 20, step: 1, value: M.k, unit: "", decimals: 0, color: BLUE, onInput: (v) => { M.k = v; prmBuild(); refresh3(); stage.draw(); } });
  worldButtons(panel.querySelector("#w3"), () => { prmBuild(); refresh3(); stage.draw(); });
  button(panel.querySelector("#b3"), "Resample", () => { seed++; prmBuild(); refresh3(); stage.draw(); }, { primary: true });
  caption.innerHTML = `<b>PRM</b>: roadmap edges coloured by connected component; the query's path in <span style="color:${RED}">red</span>.`;
  hint.textContent = "Drag S or G; click to add or remove a post";
  onWorld = (final) => { if (final) prmBuild(); else prmQuery(); refresh3(); stage.draw(); };
  prmBuild(); refresh3();
}
const COMP_COL = [BLUE, ORANGE, PURPLE, GREEN, "#c2417a", "#2b8cbe", "#8c6d1f"];
function draw3(s) {
  layout(s);
  const { ctx } = s;
  drawWorld(ctx);
  ctx.lineWidth = 0.8; ctx.globalAlpha = 0.6;
  for (let i = 0; i < M.V.length; i++) {
    ctx.strokeStyle = COMP_COL[M.comp[i] % COMP_COL.length];
    ctx.beginPath();
    for (const [j] of M.adj[i]) if (j > i) { ctx.moveTo(...toS(M.V[i])); ctx.lineTo(...toS(M.V[j])); }
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  for (let i = 0; i < M.V.length; i++) { ctx.fillStyle = COMP_COL[M.comp[i] % COMP_COL.length]; const p = toS(M.V[i]); ctx.beginPath(); ctx.arc(p[0], p[1], 2.2, 0, 2 * Math.PI); ctx.fill(); }
  drawPath(ctx, M.path, RED, 3);
  drawEnds(ctx);
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["RRT", "RRT*", "PRM"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#rrt-star": 1, "#prm": 2 }[location.hash] ?? 0);
reportHeight();
