// Search Lab: Lesson 11.2
//   Tab 1  "Search"      draw walls, drag start and goal; BFS, Dijkstra, A* (with a weight) or greedy best-first,
//                        animated cell by cell
//   Tab 2  "Heuristics"  the true cost-to-go h*, a heuristic h, or the ratio h / h*, cell by cell
//   Tab 3  "Costmap"     inflation by the robot's radius plus a soft cost near walls, and what they do to the path

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b";
const SQ2 = Math.SQRT2;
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
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}

// ------------------------------------------------------------------ the grid
const NR = 30, NC = 48;
const walls = new Uint8Array(NR * NC);
const id = (r, c) => r * NC + c;
let start = [4, 3], goal = [9, 43];
function defaultMap() {
  walls.fill(0);
  const box = (r0, c0, r1, c1) => { for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) walls[id(r, c)] = 1; };
  box(0, 0, 0, NC - 1); box(NR - 1, 0, NR - 1, NC - 1); box(0, 0, NR - 1, 0); box(0, NC - 1, NR - 1, NC - 1);
  box(1, 20, 11, 20); box(18, 20, NR - 2, 20);          // the dividing wall, with a doorway in rows 12-17
  box(13, 31, 13, NC - 2);                               // the right-hand wall
  box(7, 5, 11, 9); box(21, 12, 24, 14); box(4, 34, 5, 37); box(20, 33, 23, 36); box(5, 28, 6, 28);
  start = [4, 3]; goal = [9, 43];
}
defaultMap();

class Heap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  push(k1, k2, v) {
    const a = this.a; a.push([k1, k2, v]);
    let i = a.length - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (this.lt(a[i], a[p])) { [a[i], a[p]] = [a[p], a[i]]; i = p; } else break; }
  }
  pop() {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      a[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < a.length && this.lt(a[l], a[m])) m = l;
        if (r < a.length && this.lt(a[r], a[m])) m = r;
        if (m === i) break;
        [a[i], a[m]] = [a[m], a[i]]; i = m;
      }
    }
    return top;
  }
  lt(x, y) { return x[0] < y[0] - 1e-12 || (Math.abs(x[0] - y[0]) <= 1e-12 && x[1] < y[1]); }
}
function* nbrs(block, r, c) {
  for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const a = r + dr, b = c + dc;
    if (a >= 0 && a < NR && b >= 0 && b < NC && !block[id(a, b)]) yield [a, b, 1];
  }
  for (const [dr, dc] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const a = r + dr, b = c + dc;
    if (a >= 0 && a < NR && b >= 0 && b < NC && !block[id(a, b)] && !block[id(r + dr, c)] && !block[id(r, c + dc)]) yield [a, b, SQ2];
  }
}
const HEUR = {
  zero: () => 0,
  euclidean: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]),
  octile: (a, b) => { const dr = Math.abs(a[0] - b[0]), dc = Math.abs(a[1] - b[1]); return Math.max(dr, dc) + (SQ2 - 1) * Math.min(dr, dc); },
  manhattan: (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]),
};
// a search that can be stepped: algo ∈ bfs | dijkstra | astar | greedy
function makeSearch(block, s, g, { algo = "astar", kind = "octile", weight = 1, cost = null } = {}) {
  const S = { g: new Float64Array(NR * NC).fill(Infinity), came: new Int32Array(NR * NC).fill(-1), closed: new Uint8Array(NR * NC),
    open: new Uint8Array(NR * NC), expanded: 0, done: false, path: null, cost: Infinity };
  const h = algo === "dijkstra" || algo === "bfs" ? HEUR.zero : HEUR[kind];
  const si = id(...s), gi = id(...g);
  S.g[si] = 0;
  if (block[si] || block[gi]) { S.done = true; return S; }
  const heap = new Heap(), queue = [si];
  let qh = 0;
  if (algo !== "bfs") heap.push(algo === "greedy" ? h(s, g) : weight * h(s, g), h(s, g), si);
  S.open[si] = 1;
  S.step = () => {
    if (S.done) return;
    let u;
    if (algo === "bfs") {
      if (qh >= queue.length) { S.done = true; return; }
      u = queue[qh++];
    } else {
      for (;;) {
        if (!heap.size) { S.done = true; return; }
        u = heap.pop()[2];
        if (!S.closed[u]) break;
      }
    }
    S.closed[u] = 1; S.open[u] = 0; S.expanded++;
    if (u === gi) {
      S.done = true; S.cost = S.g[u]; S.path = [];
      for (let v = u; v !== -1; v = S.came[v]) S.path.push(v);
      S.path.reverse();
      return;
    }
    const ur = Math.floor(u / NC), uc = u % NC;
    for (const [a, b, L] of nbrs(block, ur, uc)) {
      const v = id(a, b);
      if (algo === "bfs") {
        if (S.came[v] !== -1 || v === si) continue;
        S.came[v] = u; S.g[v] = S.g[u] + L; S.open[v] = 1; queue.push(v);
        continue;
      }
      const gv = S.g[u] + L * (cost ? cost[v] : 1);
      if (gv < S.g[v] - 1e-12) {
        S.g[v] = gv; S.came[v] = u; S.open[v] = 1;
        const hv = h([a, b], g);
        heap.push(algo === "greedy" ? hv : gv + weight * hv, hv, v);
      }
    }
  };
  return S;
}
function runAll(block, s, g, opts) { const S = makeSearch(block, s, g, opts); while (!S.done) S.step(); return S; }
const pathLen = (p) => { let L = 0; for (let k = 1; k < p.length; k++) { const a = p[k - 1], b = p[k]; L += Math.hypot(Math.floor(a / NC) - Math.floor(b / NC), (a % NC) - (b % NC)); } return L; };
function costToGo(block, g) {
  const H = new Float64Array(NR * NC).fill(Infinity), heap = new Heap();
  const gi = id(...g);
  if (block[gi]) return H;
  H[gi] = 0; heap.push(0, 0, gi);
  while (heap.size) {
    const [d, , u] = heap.pop();
    if (d > H[u]) continue;
    for (const [a, b, L] of nbrs(block, Math.floor(u / NC), u % NC)) {
      const v = id(a, b);
      if (d + L < H[v] - 1e-12) { H[v] = d + L; heap.push(H[v], 0, v); }
    }
  }
  return H;
}
function obstacleDistance() {
  const D = new Float64Array(NR * NC).fill(Infinity), heap = new Heap();
  for (let k = 0; k < walls.length; k++) if (walls[k]) { D[k] = 0; heap.push(0, 0, k); }
  while (heap.size) {
    const [d, , u] = heap.pop();
    if (d > D[u]) continue;
    const r = Math.floor(u / NC), c = u % NC;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      if (!dr && !dc) continue;
      const a = r + dr, b = c + dc;
      if (a < 0 || a >= NR || b < 0 || b >= NC) continue;
      const nd = d + (dr && dc ? SQ2 : 1), v = id(a, b);
      if (nd < D[v] - 1e-12) { D[v] = nd; heap.push(nd, 0, v); }
    }
  }
  return D;
}

// ------------------------------------------------------------------ layout and drawing
const L = {};
function layout(s) {
  const top = 58, pad = 14;
  L.cs = Math.max(4, Math.min((s.w - 2 * pad) / NC, (s.h - top - pad - 26) / NR));
  L.x0 = (s.w - L.cs * NC) / 2; L.y0 = top + Math.max(0, (s.h - top - pad - 26 - L.cs * NR) / 2);
}
const cellAt = ([sx, sy]) => { const c = Math.floor((sx - L.x0) / L.cs), r = Math.floor((sy - L.y0) / L.cs); return r >= 0 && r < NR && c >= 0 && c < NC ? [r, c] : null; };
const ctr = (r, c) => [L.x0 + (c + 0.5) * L.cs, L.y0 + (r + 0.5) * L.cs];
function fillCell(ctx, k, col) { ctx.fillStyle = col; ctx.fillRect(L.x0 + (k % NC) * L.cs, L.y0 + Math.floor(k / NC) * L.cs, L.cs + 0.5, L.cs + 0.5); }
function drawGridBase(ctx, { inflated = null } = {}) {
  ctx.fillStyle = "#fbfbfc"; ctx.fillRect(L.x0, L.y0, NC * L.cs, NR * L.cs);
  if (inflated) for (let k = 0; k < walls.length; k++) if (inflated[k] && !walls[k]) fillCell(ctx, k, "#c9ced6");
}
function drawWalls(ctx) {
  for (let k = 0; k < walls.length; k++) if (walls[k]) fillCell(ctx, k, "#3d444d");
  ctx.strokeStyle = "rgba(0,0,0,0.05)"; ctx.lineWidth = 1; ctx.beginPath();
  for (let r = 0; r <= NR; r++) { ctx.moveTo(L.x0, L.y0 + r * L.cs); ctx.lineTo(L.x0 + NC * L.cs, L.y0 + r * L.cs); }
  for (let c = 0; c <= NC; c++) { ctx.moveTo(L.x0 + c * L.cs, L.y0); ctx.lineTo(L.x0 + c * L.cs, L.y0 + NR * L.cs); }
  ctx.stroke();
}
function drawPath(ctx, p, col = RED, width = 3) {
  if (!p) return;
  ctx.strokeStyle = col; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.beginPath();
  p.forEach((k, i) => { const q = ctr(Math.floor(k / NC), k % NC); i ? ctx.lineTo(...q) : ctx.moveTo(...q); });
  ctx.stroke();
}
function drawEnds(ctx) {
  for (const [rc, col, lbl] of [[start, GREEN, "S"], [goal, RED, "G"]]) {
    const [x, y] = ctr(...rc);
    ctx.fillStyle = col; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, Math.max(6, L.cs * 0.55), 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = `bold ${Math.max(9, L.cs * 0.6)}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(lbl, x, y + 0.5);
  }
}

// ------------------------------------------------------------------ pointer: drag ends, or paint walls
let drag = null, onEdit = () => {};
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => {
  const rc = cellAt(pos(e));
  if (!rc) return;
  stopLoop();
  if (rc[0] === start[0] && rc[1] === start[1]) drag = { end: "start" };
  else if (rc[0] === goal[0] && rc[1] === goal[1]) drag = { end: "goal" };
  else drag = { paint: walls[id(...rc)] ? 0 : 1 };
  move(rc);
});
canvas.addEventListener("pointermove", (e) => { if (drag) { const rc = cellAt(pos(e)); if (rc) move(rc); } });
const up = () => { if (drag) { drag = null; onEdit(true); } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);
function move(rc) {
  const k = id(...rc);
  if (drag.end) {
    if (walls[k]) return;
    if (drag.end === "start") start = rc; else goal = rc;
  } else {
    if ((rc[0] === start[0] && rc[1] === start[1]) || (rc[0] === goal[0] && rc[1] === goal[1])) return;
    if (rc[0] === 0 || rc[1] === 0 || rc[0] === NR - 1 || rc[1] === NC - 1) return;          // keep the border
    walls[k] = drag.paint;
  }
  onEdit(false);
}
function mapButtons(parent) {
  button(parent, "Clear the walls", () => { stopLoop(); walls.fill(0); for (let r = 0; r < NR; r++) for (let c = 0; c < NC; c++) if (!r || !c || r === NR - 1 || c === NC - 1) walls[id(r, c)] = 1; onEdit(true); });
  button(parent, "The building", () => { stopLoop(); defaultMap(); onEdit(true); });
}

// ==========================================================================
// Tab 1: search

const T1 = { algo: "astar", weight: 1, S: null, speed: 6 };
const ALGOS = ["bfs", "dijkstra", "astar", "greedy"];
function newSearch() { T1.S = makeSearch(walls, start, goal, { algo: T1.algo, kind: "octile", weight: T1.weight }); }
function refresh1() {
  const S = T1.S, opt = runAll(walls, start, goal, { algo: "dijkstra" });
  const L1 = S.path ? pathLen(S.path) : null, Lo = opt.path ? pathLen(opt.path) : null;
  let free = 0; for (let k = 0; k < walls.length; k++) free += !walls[k];
  panel.querySelector("#st1").innerHTML = statRows([
    ["expanded", `<b>${S.expanded}</b>`, `of ${free} free cells (${num((100 * S.expanded) / free, 1)} %)`],
    ["path", S.done ? (L1 !== null ? `<b>${num(L1, 2)} cells</b>` : `<b style="color:${RED}">none</b>`) : "searching…",
      S.done && L1 !== null && Lo !== null ? (L1 - Lo < 1e-6 ? `<b style="color:${GREEN}">optimal</b>` : `<b style="color:${RED}">+${num((100 * (L1 - Lo)) / Lo, 1)} %</b> over optimal`) : ""],
    ["optimal", Lo !== null ? `${num(Lo, 2)} cells` : "no path exists", "from Dijkstra, for comparison"],
  ]);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>One loop, four algorithms</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Each step takes the best cell off the frontier (green) and expands it (blue): its neighbours join the frontier with their cost so far. Only the order changes between algorithms. BFS uses first in, first out; Dijkstra the cost so far g; A* g + w·h, with h the octile distance to the goal; greedy h alone.</p>
    <div class="btn-row" id="m1"></div>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div class="btn-row" id="b1m"></div>
    <div id="st1"></div>
    <p class="note">Dijkstra spreads out in a circle. A* leans towards the goal, and finds the same length. Raise the weight, or pick greedy: far fewer cells, but put a wall across its way and watch it walk into the dead end first, then return a longer path.</p>`;
  segmented(panel.querySelector("#m1"), ["BFS", "Dijkstra", "A*", "Greedy"], ALGOS.indexOf(T1.algo), (i) => { T1.algo = ALGOS[i]; play(); });
  slider(panel.querySelector("#sl1"), { label: "weight", min: 1, max: 5, step: 0.1, value: T1.weight, unit: "", decimals: 1, color: BLUE, onInput: (v) => { T1.weight = v; if (T1.algo === "astar") { stopLoop(); newSearch(); while (!T1.S.done) T1.S.step(); refresh1(); stage.draw(); } } });
  const b = panel.querySelector("#b1");
  button(b, "Play", play, { primary: true });
  button(b, "One step", () => { stopLoop(); if (!T1.S || T1.S.done) newSearch(); T1.S.step(); refresh1(); stage.draw(); });
  button(b, "Finish", () => { stopLoop(); if (!T1.S) newSearch(); while (!T1.S.done) T1.S.step(); refresh1(); stage.draw(); });
  mapButtons(panel.querySelector("#b1m"));
  caption.innerHTML = `<b>Graph search</b>: <span style="color:${BLUE}">expanded</span>, <span style="color:${GREEN}">frontier</span>, the path in <span style="color:${RED}">red</span>. The weight applies to A* only.`;
  hint.textContent = "Drag S or G; click and drag to draw or erase walls";
  onEdit = (final) => { stopLoop(); newSearch(); while (!T1.S.done) T1.S.step(); refresh1(); stage.draw(); };
  newSearch(); while (!T1.S.done) T1.S.step();
  refresh1();
}
function play() {
  newSearch(); refresh1();
  startLoop(() => { for (let k = 0; k < T1.speed && !T1.S.done; k++) T1.S.step(); refresh1(); stage.draw(); return !T1.S.done; });
}
function draw1(s) {
  const { ctx } = s, S = T1.S;
  drawGridBase(ctx);
  if (S) {
    for (let k = 0; k < walls.length; k++) {
      if (S.closed[k]) fillCell(ctx, k, "rgba(36,87,214,0.28)");
      else if (S.open[k]) fillCell(ctx, k, "rgba(42,157,111,0.45)");
    }
  }
  drawWalls(ctx);
  if (S?.path) drawPath(ctx, S.path);
  drawEnds(ctx);
}

// ==========================================================================
// Tab 2: heuristics

const T2 = { kind: "octile", view: 2, H: null };
const KINDS = ["euclidean", "octile", "manhattan"];
function refresh2() {
  T2.H = costToGo(walls, goal);
  const h = HEUR[T2.kind];
  let n = 0, over = 0, worst = 0, ratio = 0, nr = 0;
  for (let k = 0; k < walls.length; k++) {
    const hs = T2.H[k];
    if (!isFinite(hs)) continue;
    const hv = h([Math.floor(k / NC), k % NC], goal);
    n++;
    if (hv > hs + 1e-9) { over++; worst = Math.max(worst, hv - hs); }
    if (hs > 0) { ratio += hv / hs; nr++; }
  }
  panel.querySelector("#st2").innerHTML = statRows([
    ["cells where h > h*", over ? `<b style="color:${RED}">${over}</b>` : `<b style="color:${GREEN}">0</b>`, `of ${n} that can reach the goal (${num((100 * over) / Math.max(n, 1), 1)} %)`],
    ["largest overestimate", `${num(worst, 2)} cells`, over ? "inadmissible: A* may return a longer path" : "admissible: A* is optimal"],
    ["mean h / h*", num(ratio / Math.max(nr, 1), 3), "closer to 1 (without going over) means fewer expansions"],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>How good is the guess?</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">h* is the true cost from each cell to the goal: Dijkstra run backwards from the goal. A heuristic h is admissible if it never exceeds h*. The ratio view shows h / h* per cell: blue is an underestimate, white exact, red an overestimate.</p>
    <div class="btn-row" id="m2a"></div>
    <div class="btn-row" id="m2b"></div>
    <div class="btn-row" id="b2m"></div>
    <div id="st2"></div>
    <p class="note">In open space the octile distance is exact: white all the way to the goal, until a wall forces a detour. Manhattan counts a diagonal step as 2 instead of √2 and goes red along the diagonals. Draw a wall in front of the goal: every heuristic becomes a worse guess behind it.</p>`;
  segmented(panel.querySelector("#m2a"), ["Euclidean", "Octile", "Manhattan"], KINDS.indexOf(T2.kind), (i) => { T2.kind = KINDS[i]; refresh2(); stage.draw(); });
  segmented(panel.querySelector("#m2b"), ["True cost-to-go h*", "Heuristic h", "h / h*"], T2.view, (i) => { T2.view = i; stage.draw(); });
  mapButtons(panel.querySelector("#b2m"));
  caption.innerHTML = `<b>Heuristics</b>: drag G to move the goal; walls can be drawn as before.`;
  hint.textContent = "Drag G; switch heuristic and view";
  onEdit = () => { refresh2(); stage.draw(); };
  refresh2();
}
function draw2(s) {
  const { ctx } = s, H = T2.H, h = HEUR[T2.kind];
  drawGridBase(ctx);
  let mx = 0; for (let k = 0; k < H.length; k++) if (isFinite(H[k])) mx = Math.max(mx, H[k]);
  for (let k = 0; k < walls.length; k++) {
    if (walls[k] || !isFinite(H[k])) continue;
    const hv = h([Math.floor(k / NC), k % NC], goal);
    let col;
    if (T2.view === 0 || T2.view === 1) {
      const v = Math.min(1, (T2.view === 0 ? H[k] : hv) / Math.max(mx, 1));
      col = `hsl(${220 - 190 * v}, 70%, ${88 - 40 * v}%)`;
    } else {
      const rt = H[k] > 0 ? hv / H[k] : 1;
      if (rt > 1 + 1e-9) col = `rgba(209,36,47,${Math.min(1, 0.25 + 2.5 * (rt - 1))})`;
      else col = `rgba(36,87,214,${Math.min(0.9, 1.6 * (1 - rt))})`;
    }
    fillCell(ctx, k, col);
  }
  drawWalls(ctx);
  drawEnds(ctx);
  ctx.fillStyle = "#4a525c"; ctx.font = "12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "top";
  const lbl = T2.view === 0 ? `h*: true cost to the goal (blue near, red far; max ${num(mx, 1)} cells)` : T2.view === 1 ? `h: the ${T2.kind} estimate, same colour scale` : "h / h*: blue = underestimate, white = exact, red = overestimate";
  ctx.fillText(lbl, L.x0, L.y0 + NR * L.cs + 4);
}

// ==========================================================================
// Tab 3: costmap

const T3 = { radius: 1.5, penalty: 10, falloff: 2 };
let T3res = null;
function plan3() {
  const D = obstacleDistance(), inflated = new Uint8Array(NR * NC), cost = new Float64Array(NR * NC);
  for (let k = 0; k < D.length; k++) {
    inflated[k] = D[k] <= T3.radius ? 1 : 0;
    cost[k] = 1 + T3.penalty * Math.exp(-Math.max(D[k] - T3.radius, 0) / T3.falloff);
  }
  const plain = runAll(inflated, start, goal, { algo: "astar", kind: "octile" });
  const soft = runAll(inflated, start, goal, { algo: "astar", kind: "octile", cost });
  const raw = runAll(walls, start, goal, { algo: "astar", kind: "octile" });
  T3res = { D, inflated, cost, plain, soft, raw };
}
function clearance(p, D) { if (!p) return [NaN, NaN]; const v = p.map((k) => D[k]); return [Math.min(...v), v.reduce((a, b) => a + b, 0) / v.length]; }
function refresh3() {
  plan3();
  const { D, plain, soft, raw } = T3res;
  const hits = raw.path ? raw.path.filter((k) => D[k] <= T3.radius).length : 0;
  const row = (S, name) => {
    if (!S.path) return [name, `<b style="color:${RED}">no path</b>`, "the passage is narrower than the robot"];
    const [mn, me] = clearance(S.path, D);
    return [name, `${num(pathLen(S.path), 1)} cells`, `clearance min ${num(mn, 1)}, mean ${num(me, 1)}`];
  };
  panel.querySelector("#st3").innerHTML = statRows([
    ["raw map (point robot)", raw.path ? `${num(pathLen(raw.path), 1)} cells` : "no path", hits ? `<b style="color:${RED}">body hits a wall at ${hits} cells</b>` : "no collisions"],
    row(plain, "inflated"),
    row(soft, "inflated + soft cost"),
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Keep away from the walls</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Light grey cells are within the robot's radius (in cells) of a wall: its centre can't go there (Lesson 11.1). The shading is the soft cost, 1 + penalty · exp(−(d − radius) / falloff), with d the distance to the nearest wall. Dashed: the shortest path on the inflated map. Red: the cheapest path with the soft cost.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3m"></div>
    <div id="st3"></div>
    <p class="note">The dashed path grazes the inflated corners: shortest means hugging. The soft cost trades a little length for clearance, wherever there is room. Grow the radius until the doorway closes: the planner correctly reports no path.</p>`;
  const sl = panel.querySelector("#sl3");
  const re = () => { refresh3(); stage.draw(); };
  slider(sl, { label: "radius", min: 0, max: 4, step: 0.5, value: T3.radius, unit: "", decimals: 1, color: GREY, onInput: (v) => { T3.radius = v; re(); } });
  slider(sl, { label: "penalty", min: 0, max: 30, step: 1, value: T3.penalty, unit: "", decimals: 0, color: ORANGE, onInput: (v) => { T3.penalty = v; re(); } });
  slider(sl, { label: "falloff", min: 0.5, max: 6, step: 0.5, value: T3.falloff, unit: "", decimals: 1, color: ORANGE, onInput: (v) => { T3.falloff = v; re(); } });
  mapButtons(panel.querySelector("#b3m"));
  caption.innerHTML = `<b>Costmap</b>: walls dark, inflation light grey, soft cost in <span style="color:${ORANGE}">orange</span>; shortest path dashed, cheapest path in <span style="color:${RED}">red</span>.`;
  hint.textContent = "Drag S or G; change radius and penalty";
  onEdit = () => { refresh3(); stage.draw(); };
  refresh3();
}
function draw3(s) {
  const { ctx } = s, { inflated, cost, plain, soft } = T3res;
  drawGridBase(ctx, { inflated });
  const cmax = 1 + Math.max(T3.penalty, 1);
  for (let k = 0; k < walls.length; k++) {
    if (inflated[k]) continue;
    const v = (cost[k] - 1) / (cmax - 1);
    if (v > 0.01) fillCell(ctx, k, `rgba(217,130,43,${0.65 * v})`);
  }
  drawWalls(ctx);
  ctx.setLineDash([6, 5]); drawPath(ctx, plain.path, INK, 2); ctx.setLineDash([]);
  drawPath(ctx, soft.path, RED, 3);
  drawEnds(ctx);
}

// ==========================================================================

stage.onDraw = (s) => { layout(s); [draw1, draw2, draw3][tab](s); };
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Search", "Heuristics", "Costmap"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#heuristics": 1, "#costmap": 2 }[location.hash] ?? 0);
reportHeight();
