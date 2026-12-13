// C-Space Explorer: Lesson 11.1
//   Tab 1  "Arm"        a 2-link arm among round obstacles beside its C-space; drag the arm, the obstacles,
//                       or the point in C-space, and see one move the other
//   Tab 2  "Path"       start and goal in C-space; the straight joint-space line against grid search,
//                       on the torus or with walls at ±π; play the path
//   Tab 3  "Minkowski"  a translating polygon robot: its C-obstacle is a Minkowski sum; rotate it and the
//                       C-obstacle changes (the third dimension)

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b";
const OBS_COL = ["#d9822b", "#7c4dbd", "#2a9d6f", "#c2417a", "#2b8cbe", "#8c6d1f"];
const PI = Math.PI, TAU = 2 * Math.PI;
let tab = 0;
const wrap = (a) => { a = (a + PI) % TAU; if (a < 0) a += TAU; return a - PI; };
const hexA = (hex, a) => { const n = parseInt(hex.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255, Math.round(255 * a)]; };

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
    if (fn(dt) === false) { loopId = null; return; }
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

// ------------------------------------------------------------------ the arm and its C-space
const DEFAULT_OBS = [[1.1, 0.75, 0.28], [-0.9, 1.0, 0.32], [0.35, -1.35, 0.3], [-1.25, -0.55, 0.22]];
const A = { l1: 1.0, l2: 0.8, w: 0.05, obs: DEFAULT_OBS.map((o) => o.slice()), q: [-0.5, 1.2] };
const N = 120;
const ang = (i, n = N) => -PI + ((i + 0.5) * TAU) / n;
let cgrid = new Int8Array(N * N), cdirty = true;
const off = document.createElement("canvas");
off.width = off.height = N;

function fk(q) {
  const e = [A.l1 * Math.cos(q[0]), A.l1 * Math.sin(q[0])];
  return [e, [e[0] + A.l2 * Math.cos(q[0] + q[1]), e[1] + A.l2 * Math.sin(q[0] + q[1])]];
}
function segDist(ax, ay, bx, by, cx, cy) {
  const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
  let t = L2 > 0 ? ((cx - ax) * dx + (cy - ay) * dy) / L2 : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(ax + t * dx - cx, ay + t * dy - cy);
}
function hitIndex(q) {
  const [e, t] = fk(q);
  for (let k = 0; k < A.obs.length; k++) {
    const [cx, cy, r] = A.obs[k], R = r + A.w;
    if (segDist(0, 0, e[0], e[1], cx, cy) < R || segDist(e[0], e[1], t[0], t[1], cx, cy) < R) return k;
  }
  return -1;
}
function rebuildC() {
  if (!cdirty) return;
  cdirty = false;
  const img = off.getContext("2d").createImageData(N, N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const k = hitIndex([ang(i), ang(j)]);
    cgrid[i * N + j] = k;
    const px = 4 * ((N - 1 - j) * N + i);
    const c = k < 0 ? [250, 251, 252, 255] : hexA(OBS_COL[k % OBS_COL.length], 0.85);
    img.data[px] = c[0]; img.data[px + 1] = c[1]; img.data[px + 2] = c[2]; img.data[px + 3] = 255;
    if (k >= 0) { // blend over white
      const a = c[3] / 255;
      img.data[px] = Math.round(255 * (1 - a) + c[0] * a); img.data[px + 1] = Math.round(255 * (1 - a) + c[1] * a); img.data[px + 2] = Math.round(255 * (1 - a) + c[2] * a);
    }
  }
  off.getContext("2d").putImageData(img, 0, 0);
}
const cfrac = () => { let s = 0; for (let k = 0; k < cgrid.length; k++) s += cgrid[k] >= 0; return s / cgrid.length; };

// ------------------------------------------------------------------ layout: workspace left, C-space right
const L = {};
function layout(s) {
  const pad = 18, cw = (s.w - 3 * pad) / 2;
  const size = Math.max(60, Math.min(cw, s.h - 58 - 44));
  L.size = size; L.top = Math.max(58, (s.h - size - 44) / 2 + 10);
  L.wx = pad + (cw - size) / 2; L.cx = 2 * pad + cw + (cw - size) / 2;
  L.R = 2.35;
}
const ws = ([x, y]) => [L.wx + ((x + L.R) / (2 * L.R)) * L.size, L.top + ((L.R - y) / (2 * L.R)) * L.size];
const wsInv = ([sx, sy]) => [((sx - L.wx) / L.size) * 2 * L.R - L.R, L.R - ((sy - L.top) / L.size) * 2 * L.R];
const cs = ([a, b]) => [L.cx + ((a + PI) / TAU) * L.size, L.top + ((PI - b) / TAU) * L.size];
const csInv = ([sx, sy]) => [((sx - L.cx) / L.size) * TAU - PI, PI - ((sy - L.top) / L.size) * TAU];
const inWs = ([sx, sy]) => sx >= L.wx && sx <= L.wx + L.size && sy >= L.top && sy <= L.top + L.size;
const inCs = ([sx, sy]) => sx >= L.cx && sx <= L.cx + L.size && sy >= L.top && sy <= L.top + L.size;
const pxPerM = () => L.size / (2 * L.R);

function title(ctx, x, text) {
  ctx.fillStyle = "#4a525c"; ctx.font = "600 12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText(text, x, L.top + L.size + 34);
}
function drawWorkspace(ctx, { ghosts = [], armQ = A.q, armColor = null } = {}) {
  ctx.fillStyle = "#fafbfc"; ctx.fillRect(L.wx, L.top, L.size, L.size);
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.strokeRect(L.wx, L.top, L.size, L.size);
  const [ox, oy] = ws([0, 0]), k = pxPerM();
  ctx.setLineDash([3, 4]); ctx.strokeStyle = "#cfd4da";
  ctx.beginPath(); ctx.arc(ox, oy, (A.l1 + A.l2) * k, 0, TAU); ctx.stroke(); ctx.setLineDash([]);
  A.obs.forEach(([x, y, r], i) => {
    const [sx, sy] = ws([x, y]);
    ctx.fillStyle = OBS_COL[i % OBS_COL.length]; ctx.globalAlpha = 0.75;
    ctx.beginPath(); ctx.arc(sx, sy, r * k, 0, TAU); ctx.fill(); ctx.globalAlpha = 1;
  });
  for (const g of ghosts) drawArm(ctx, g.q, g.color, 0.35);
  if (armQ) drawArm(ctx, armQ, armColor ?? (hitIndex(armQ) >= 0 ? RED : BLUE), 1);
  title(ctx, L.wx, "workspace (drag the arm or the obstacles)");
}
function drawArm(ctx, q, color, alpha) {
  const [e, t] = fk(q), k = pxPerM();
  const P = [ws([0, 0]), ws(e), ws(t)];
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = Math.max(3, 2 * A.w * k); ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(...P[0]); ctx.lineTo(...P[1]); ctx.lineTo(...P[2]); ctx.stroke();
  ctx.fillStyle = INK;
  for (const p of P) { ctx.beginPath(); ctx.arc(p[0], p[1], 3.5, 0, TAU); ctx.fill(); }
  ctx.globalAlpha = 1; ctx.lineCap = "butt";
}
function drawCspace(ctx, label) {
  rebuildC();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, L.cx, L.top, L.size, L.size);
  ctx.imageSmoothingEnabled = true;
  ctx.strokeStyle = GREY; ctx.lineWidth = 1; ctx.strokeRect(L.cx, L.top, L.size, L.size);
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const [v, s] of [[-PI, "−π"], [0, "0"], [PI, "π"]]) {
    const [x] = cs([v, 0]), [, y] = cs([0, v]);
    ctx.fillText(s, x, L.top + L.size + 4);
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(s, L.cx - 4, y); ctx.textAlign = "center"; ctx.textBaseline = "top";
  }
  ctx.fillText("θ1", L.cx + L.size * 0.75, L.top + L.size + 4);
  ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText("θ2", L.cx - 4, L.top + L.size * 0.25);
  title(ctx, L.cx, label);
}
function polyline(ctx, Q, mapper) { // break the line where it crosses the seam
  ctx.beginPath();
  Q.forEach((q, k) => {
    const p = mapper([wrap(q[0]), wrap(q[1])]);
    if (k === 0) { ctx.moveTo(...p); return; }
    const pq = [wrap(Q[k - 1][0]), wrap(Q[k - 1][1])];
    if (Math.abs(wrap(q[0]) - pq[0]) > PI || Math.abs(wrap(q[1]) - pq[1]) > PI) ctx.moveTo(...p);
    else ctx.lineTo(...p);
  });
  ctx.stroke();
}
function dotAt(ctx, p, r, fill, stroke = "#fff") {
  ctx.fillStyle = fill; ctx.strokeStyle = stroke; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, TAU); ctx.fill(); ctx.stroke();
}

// ------------------------------------------------------------------ pointer handling (all tabs)
let drag = null;
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { drag = pickers[tab]?.(pos(e)) ?? null; if (drag) { drag(pos(e)); stage.draw(); } });
canvas.addEventListener("pointermove", (e) => { if (drag) { drag(pos(e)); stage.draw(); } });
const endDrag = () => { if (drag?.end) drag.end(); drag = null; };
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);

function pickObstacle(p) {
  const k = pxPerM();
  for (let i = A.obs.length - 1; i >= 0; i--) {
    const [sx, sy] = ws(A.obs[i]);
    if (Math.hypot(sx - p[0], sy - p[1]) <= Math.max(10, A.obs[i][2] * k)) {
      const o = A.obs[i], w0 = wsInv(p), d = [o[0] - w0[0], o[1] - w0[1]];
      const f = (pp) => { const w = wsInv(pp); o[0] = w[0] + d[0]; o[1] = w[1] + d[1]; cdirty = true; afterChange(); };
      return f;
    }
  }
  return null;
}
let afterChange = () => {};

// ==========================================================================
// Tab 1: arm

function refresh1() {
  rebuildC();
  const h = hitIndex(A.q);
  panel.querySelector("#st1").innerHTML = statRows([
    ["configuration", `(${num(A.q[0], 2)}, ${num(A.q[1], 2)}) rad`, `θ1 = ${num((A.q[0] * 180) / PI, 0)}°, θ2 = ${num((A.q[1] * 180) / PI, 0)}°`],
    ["arm", h >= 0 ? `<b style="color:${RED}">in collision</b>` : `<b style="color:${GREEN}">free</b>`, h >= 0 ? `obstacle ${h + 1}` : ""],
    ["C-obstacles", `${num(100 * cfrac(), 1)} %`, `of C-space (3° cells)`],
  ]);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Every placement is a point</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Left: a 2-link arm among round obstacles. Right: its configuration space, θ1 across and θ2 up. Each coloured region is the set of configurations where the arm touches the obstacle of that colour: its C-obstacle.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">Drag an obstacle close to the base: link 1 hits it for every θ2, and its C-obstacle becomes a band right across C-space. Leave C-space through the right edge and you come back on the left: θ = π and θ = −π are the same angle, so the square is really a torus.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "link 1", min: 0.5, max: 1.2, step: 0.05, value: A.l1, unit: " m", decimals: 2, color: BLUE, onInput: (v) => { A.l1 = v; cdirty = true; refresh1(); stage.draw(); } });
  slider(sl, { label: "link 2", min: 0.4, max: 1.0, step: 0.05, value: A.l2, unit: " m", decimals: 2, color: BLUE, onInput: (v) => { A.l2 = v; cdirty = true; refresh1(); stage.draw(); } });
  const b = panel.querySelector("#b1");
  button(b, "Add an obstacle", () => {
    if (A.obs.length >= 6) return;
    const a = Math.random() * TAU, d = 0.6 + Math.random() * 1.2;
    A.obs.push([d * Math.cos(a), d * Math.sin(a), 0.15 + Math.random() * 0.15]); cdirty = true; refresh1(); stage.draw();
  }, { primary: true });
  button(b, "Remove the last", () => { if (A.obs.length) { A.obs.pop(); cdirty = true; refresh1(); stage.draw(); } });
  button(b, "Reset", () => { A.obs = DEFAULT_OBS.map((o) => o.slice()); A.l1 = 1.0; A.l2 = 0.8; cdirty = true; buildTab1(); stage.draw(); });
  caption.innerHTML = `<b>Arm and C-space</b>: the arm turns <span style="color:${RED}">red</span> when it touches an obstacle, exactly when its point in C-space is inside a coloured region.`;
  hint.textContent = "Drag the elbow, the tip or an obstacle; or drag in C-space";
  afterChange = refresh1;
  refresh1();
}
const pickers = [];
pickers[0] = (p) => {
  if (inCs(p)) return (pp) => { const q = csInv(pp); A.q = [wrap(q[0]), wrap(q[1])]; refresh1(); };
  if (!inWs(p)) return null;
  const [e, t] = fk(A.q), se = ws(e), st = ws(t);
  if (Math.hypot(st[0] - p[0], st[1] - p[1]) < 14) return (pp) => { const w = wsInv(pp), [e2] = fk(A.q); A.q[1] = wrap(Math.atan2(w[1] - e2[1], w[0] - e2[0]) - A.q[0]); refresh1(); };
  if (Math.hypot(se[0] - p[0], se[1] - p[1]) < 14) return (pp) => { const w = wsInv(pp); A.q[0] = Math.atan2(w[1], w[0]); refresh1(); };
  const o = pickObstacle(p);
  if (o) return o;
  return (pp) => { const w = wsInv(pp); A.q[0] = Math.atan2(w[1], w[0]); refresh1(); };
};
function draw1(s) {
  const { ctx } = s;
  drawWorkspace(ctx);
  drawCspace(ctx, "C-space (click or drag to move the arm)");
  dotAt(ctx, cs(A.q), 6, hitIndex(A.q) >= 0 ? RED : BLUE);
}

// ==========================================================================
// Tab 2: path

const P = { qs: [2.48, 1.92], qg: [-2.2, 0.1], torus: true, path: null, play: -1, fine: null };
function cellOf(q) { return [Math.floor(((wrap(q[0]) + PI) / TAU) * N) % N, Math.floor(((wrap(q[1]) + PI) / TAU) * N) % N]; }
function bfs(s, g, torus) {
  const prev = new Int32Array(N * N).fill(-2), id = (i, j) => i * N + j;
  const S = id(...s), Gi = id(...g);
  if (cgrid[S] >= 0 || cgrid[Gi] >= 0) return null;
  prev[S] = -1;
  const queue = new Int32Array(N * N);
  let h = 0, t = 0;
  queue[t++] = S;
  while (h < t) {
    const u = queue[h++];
    if (u === Gi) break;
    const ui = Math.floor(u / N), uj = u % N;
    for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
      if (!di && !dj) continue;
      let a = ui + di, b = uj + dj;
      if (torus) { a = (a + N) % N; b = (b + N) % N; } else if (a < 0 || a >= N || b < 0 || b >= N) continue;
      const v = id(a, b);
      if (prev[v] !== -2 || cgrid[v] >= 0) continue;
      prev[v] = u; queue[t++] = v;
    }
  }
  if (prev[Gi] === -2) return null;
  const cells = [];
  for (let v = Gi; v !== -1; v = prev[v]) cells.push(v);
  cells.reverse();
  const Q = cells.map((v) => [ang(Math.floor(v / N)), ang(v % N)]);
  Q[0] = P.qs.slice(); Q[Q.length - 1] = P.qg.slice();
  return Q;
}
const tlen = (Q) => { let s = 0; for (let k = 1; k < Q.length; k++) s += Math.hypot(wrap(Q[k][0] - Q[k - 1][0]), wrap(Q[k][1] - Q[k - 1][1])); return s; };
function straight(k = 240) {
  const d = [wrap(P.qg[0] - P.qs[0]), wrap(P.qg[1] - P.qs[1])];
  return Array.from({ length: k + 1 }, (_, i) => [P.qs[0] + (d[0] * i) / k, P.qs[1] + (d[1] * i) / k]);
}
function densify(Q, step = 0.02) {
  const out = [Q[0]];
  for (let k = 1; k < Q.length; k++) {
    const a = Q[k - 1], d = [wrap(Q[k][0] - a[0]), wrap(Q[k][1] - a[1])], m = Math.max(1, Math.ceil(Math.hypot(...d) / step));
    for (let i = 1; i <= m; i++) out.push([a[0] + (d[0] * i) / m, a[1] + (d[1] * i) / m]);
  }
  return out;
}
function replan() {
  rebuildC();
  P.path = bfs(cellOf(P.qs), cellOf(P.qg), P.torus);
  P.fine = P.path ? densify(P.path) : null;
  P.play = -1;
  refresh2();
}
function refresh2() {
  const S = straight(), hits = S.filter((q) => hitIndex(q) >= 0).length / S.length;
  const bad = (q) => hitIndex(q) >= 0;
  panel.querySelector("#st2").innerHTML = statRows([
    ["start, goal", `(${num(P.qs[0], 2)}, ${num(P.qs[1], 2)}) → (${num(P.qg[0], 2)}, ${num(P.qg[1], 2)})`, bad(P.qs) || bad(P.qg) ? `<b style="color:${RED}">${bad(P.qs) ? "the start" : "the goal"} is in collision</b>` : "both free"],
    ["straight line", `${num(tlen(S), 2)} rad`, hits > 0 ? `<b style="color:${RED}">${num(100 * hits, 0)} % collides</b>` : `<b style="color:${GREEN}">free</b>`],
    ["grid search", P.path ? `<b style="color:${GREEN}">${num(tlen(P.path), 2)} rad</b>` : `<b style="color:${RED}">no path</b>`, P.path ? `${P.path.length} cells` : P.torus ? "separate free regions" : "try the torus"],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Planning is a path for a point</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Drag the start (green) and the goal (red) in C-space. The dashed line moves every joint straight to its goal value; the blue line is breadth-first search through the free cells. Obstacles can still be dragged in the workspace.</p>
    <div class="btn-row" id="m2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">From the default start, the only way to the goal swings the base round through ±π: it leaves C-space at the right edge and comes back at the left. With walls at ±π, the thin band where link 1 reaches the purple obstacle cuts the start off completely. Section 4 of the lesson has the numbers.</p>`;
  segmented(panel.querySelector("#m2"), ["On the torus", "Walls at ±π"], P.torus ? 0 : 1, (i) => { P.torus = i === 0; replan(); stage.draw(); });
  const b = panel.querySelector("#b2");
  button(b, "Play the path", () => {
    if (!P.fine) return;
    P.play = 0;
    startLoop((dt) => { P.play = Math.min(P.fine.length - 1, P.play + dt * 40); stage.draw(); return P.play < P.fine.length - 1; });
  }, { primary: true });
  button(b, "Swap start and goal", () => { [P.qs, P.qg] = [P.qg, P.qs]; replan(); stage.draw(); });
  button(b, "Reset", () => { stopLoop(); P.qs = [2.48, 1.92]; P.qg = [-2.2, 0.1]; A.obs = DEFAULT_OBS.map((o) => o.slice()); A.l1 = 1.0; A.l2 = 0.8; cdirty = true; replan(); stage.draw(); });
  caption.innerHTML = `<b>Path planning in C-space</b>: start <span style="color:${GREEN}">●</span>, goal <span style="color:${RED}">●</span>; the straight joint-space line, dashed, red where it collides; grid search in <span style="color:${BLUE}">blue</span>.`;
  hint.textContent = "Drag the start or goal in C-space; switch torus / walls; play";
  afterChange = replan;
  replan();
}
pickers[1] = (p) => {
  if (inCs(p)) {
    const ds = Math.hypot(...[0, 1].map((k) => cs(P.qs)[k] - p[k])), dg = Math.hypot(...[0, 1].map((k) => cs(P.qg)[k] - p[k]));
    if (Math.min(ds, dg) > 16) return null;
    const key = ds < dg ? "qs" : "qg";
    stopLoop();
    const f = (pp) => { const q = csInv(pp); P[key] = [wrap(q[0]), wrap(q[1])]; P.path = null; P.fine = null; P.play = -1; refresh2(); };
    f.end = () => { replan(); stage.draw(); };
    return f;
  }
  if (inWs(p)) { stopLoop(); return pickObstacle(p); }
  return null;
};
function draw2(s) {
  const { ctx } = s;
  const cur = P.play >= 0 && P.fine ? P.fine[Math.floor(P.play)] : null;
  drawWorkspace(ctx, { ghosts: [{ q: P.qs, color: GREEN }, { q: P.qg, color: RED }], armQ: cur });
  drawCspace(ctx, "C-space (drag the start and the goal)");
  // straight line, red where it collides
  const S = straight();
  ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
  for (let k = 1; k < S.length; k++) {
    ctx.strokeStyle = hitIndex(S[k]) >= 0 ? RED : "#6e7781";
    polyline(ctx, [S[k - 1], S[k]], cs);
  }
  ctx.setLineDash([]);
  if (P.path) { ctx.strokeStyle = BLUE; ctx.lineWidth = 2.5; polyline(ctx, P.fine, cs); }
  dotAt(ctx, cs(P.qs), 7, GREEN); dotAt(ctx, cs(P.qg), 7, RED);
  if (cur) dotAt(ctx, cs([wrap(cur[0]), wrap(cur[1])]), 5, BLUE);
}

// ==========================================================================
// Tab 3: Minkowski

const SHAPES_O = {
  bar: [[-0.7, -0.2], [0.7, -0.2], [0.7, 0.2], [-0.7, 0.2]],
  square: [[-0.45, -0.45], [0.45, -0.45], [0.45, 0.45], [-0.45, 0.45]],
  hexagon: Array.from({ length: 6 }, (_, k) => [0.55 * Math.cos((k * PI) / 3), 0.55 * Math.sin((k * PI) / 3)]),
};
const SHAPES_R = {
  triangle: [[-0.35, -0.15], [0.55, 0], [-0.35, 0.15]],
  bar: [[-0.45, -0.1], [0.45, -0.1], [0.45, 0.1], [-0.45, 0.1]],
  disk: Array.from({ length: 20 }, (_, k) => [0.3 * Math.cos((k * TAU) / 20), 0.3 * Math.sin((k * TAU) / 20)]),
};
const M = { o: "bar", r: "triangle", th: 0, p: [1.1, 0.6], slices: false };
function rotP(Pt, th) { const c = Math.cos(th), s = Math.sin(th); return Pt.map(([x, y]) => [c * x - s * y, s * x + c * y]); }
function hull(pts) {
  const Pp = pts.map((p) => [Math.round(p[0] * 1e9) / 1e9, Math.round(p[1] * 1e9) / 1e9]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const p of Pp) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of Pp.slice().reverse()) { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}
function minkowski(O, R) { const pts = []; for (const o of O) for (const r of R) pts.push([o[0] - r[0], o[1] - r[1]]); return hull(pts); }
function area(Pt) { let s = 0; for (let k = 0; k < Pt.length; k++) { const a = Pt[k], b = Pt[(k + 1) % Pt.length]; s += a[0] * b[1] - b[0] * a[1]; } return Math.abs(s) / 2; }
function insideConvex(Pt, p) { for (let k = 0; k < Pt.length; k++) { const a = Pt[k], b = Pt[(k + 1) % Pt.length]; if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= 0) return false; } return true; }
function sat(Aa, Bb) {
  for (const Pt of [Aa, Bb]) for (let k = 0; k < Pt.length; k++) {
    const a = Pt[k], b = Pt[(k + 1) % Pt.length], n = [a[1] - b[1], b[0] - a[0]];
    const pa = Aa.map((v) => v[0] * n[0] + v[1] * n[1]), pb = Bb.map((v) => v[0] * n[0] + v[1] * n[1]);
    if (Math.max(...pa) <= Math.min(...pb) || Math.max(...pb) <= Math.min(...pa)) return false;
  }
  return true;
}
// layout for tab 3 reuses L: left = the plane (range ±1.9), right = area against heading
const MR = 1.9;
const ms = ([x, y]) => [L.wx + ((x + MR) / (2 * MR)) * L.size, L.top + ((MR - y) / (2 * MR)) * L.size];
const msInv = ([sx, sy]) => [((sx - L.wx) / L.size) * 2 * MR - MR, MR - ((sy - L.top) / L.size) * 2 * MR];
function robotNow() { return rotP(SHAPES_R[M.r], M.th).map(([x, y]) => [x + M.p[0], y + M.p[1]]); }
function refresh3() {
  const O = SHAPES_O[M.o], R = rotP(SHAPES_R[M.r], M.th), C = minkowski(O, R);
  const hitPoly = sat(O, robotNow()), inC = insideConvex(C, M.p);
  panel.querySelector("#st3").innerHTML = statRows([
    ["robot touches obstacle", hitPoly ? `<b style="color:${RED}">yes</b>` : `<b style="color:${GREEN}">no</b>`, "separating axes"],
    ["reference point in C-obstacle", inC ? `<b style="color:${RED}">yes</b>` : `<b style="color:${GREEN}">no</b>`, "always the same answer"],
    ["C-obstacle at this heading", `${num(area(C), 3)} m²`, `obstacle alone ${num(area(O), 2)} m²`],
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Shrink the robot to a point</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A robot that only translates is placed by its reference point (black dot). It touches the obstacle exactly when that point is inside the orange region: the obstacle ⊕ the robot reflected through its reference point, a Minkowski sum.</p>
    <div class="btn-row" id="m3a"></div>
    <div class="btn-row" id="m3b"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="t3"></div>
    <div id="st3"></div>
    <p class="note">Drag the robot along the edge of the orange region: it slides around the obstacle just touching it. Now rotate it: each heading has its own C-obstacle, so a robot that turns lives in a 3D C-space (x, y, θ). Only the disk looks the same at every heading, which is why round robots can plan on a 2D map of grown obstacles.</p>`;
  segmented(panel.querySelector("#m3a"), ["Bar", "Square", "Hexagon"], ["bar", "square", "hexagon"].indexOf(M.o), (i) => { M.o = ["bar", "square", "hexagon"][i]; refresh3(); stage.draw(); });
  segmented(panel.querySelector("#m3b"), ["Triangle robot", "Bar robot", "Disk robot"], ["triangle", "bar", "disk"].indexOf(M.r), (i) => { M.r = ["triangle", "bar", "disk"][i]; refresh3(); stage.draw(); });
  slider(panel.querySelector("#sl3"), { label: "heading", min: 0, max: 360, step: 1, value: (M.th * 180) / PI, unit: "°", decimals: 0, color: BLUE, onInput: (v) => { M.th = (v * PI) / 180; refresh3(); stage.draw(); } });
  toggle(panel.querySelector("#t3"), "show the C-obstacle at other headings", M.slices, (v) => { M.slices = v; stage.draw(); });
  caption.innerHTML = `<b>Minkowski sum</b>: obstacle in grey, the robot in <span style="color:${BLUE}">blue</span> (<span style="color:${RED}">red</span> when touching), its C-obstacle in <span style="color:${ORANGE}">orange</span>.`;
  hint.textContent = "Drag the robot; change its heading";
  refresh3();
}
pickers[2] = (p) => {
  if (!inWs(p)) return null;
  const w0 = msInv(p), d = [M.p[0] - w0[0], M.p[1] - w0[1]];
  return (pp) => { const w = msInv(pp); M.p = [Math.max(-MR, Math.min(MR, w[0] + d[0])), Math.max(-MR, Math.min(MR, w[1] + d[1]))]; refresh3(); };
};
function fillPoly(ctx, Pt, mapper, fill, stroke = null, alpha = 1) {
  ctx.beginPath();
  Pt.forEach((p, k) => (k ? ctx.lineTo(...mapper(p)) : ctx.moveTo(...mapper(p))));
  ctx.closePath();
  ctx.globalAlpha = alpha;
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  ctx.globalAlpha = 1;
}
function draw3(s) {
  const { ctx } = s;
  ctx.fillStyle = "#fafbfc"; ctx.fillRect(L.wx, L.top, L.size, L.size);
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.strokeRect(L.wx, L.top, L.size, L.size);
  const O = SHAPES_O[M.o], R = rotP(SHAPES_R[M.r], M.th);
  if (M.slices) for (let d = 0; d < 180; d += 15) fillPoly(ctx, minkowski(O, rotP(SHAPES_R[M.r], (d * PI) / 180)), ms, null, "#e0b48a", 0.8);
  const C = minkowski(O, R);
  fillPoly(ctx, C, ms, "#f3d2b3", "#d9822b", 0.85);
  fillPoly(ctx, O, ms, "#9aa2ad");
  const hit = sat(O, robotNow());
  fillPoly(ctx, robotNow(), ms, hit ? RED : BLUE, null, 0.8);
  dotAt(ctx, ms(M.p), 4.5, INK);
  title(ctx, L.wx, "the plane: drag the robot");

  // right: C-obstacle area against heading
  const x0 = L.cx, y0 = L.top, W = L.size, H = L.size * 0.62;
  ctx.fillStyle = "#fafbfc"; ctx.fillRect(x0, y0, W, H);
  ctx.strokeStyle = "#e2e5ea"; ctx.strokeRect(x0, y0, W, H);
  const areas = Array.from({ length: 121 }, (_, k) => area(minkowski(O, rotP(SHAPES_R[M.r], (k * TAU) / 120))));
  const amax = Math.max(...areas) * 1.15, amin = 0;
  const X = (deg) => x0 + 30 + ((W - 40) * deg) / 360, Y = (a) => y0 + H - 22 - ((H - 32) * (a - amin)) / (amax - amin);
  ctx.strokeStyle = ORANGE; ctx.lineWidth = 2; ctx.beginPath();
  areas.forEach((a, k) => (k ? ctx.lineTo(X(k * 3), Y(a)) : ctx.moveTo(X(0), Y(a)))); ctx.stroke();
  const ao = area(O);
  ctx.strokeStyle = GREY; ctx.setLineDash([4, 4]); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(0), Y(ao)); ctx.lineTo(X(360), Y(ao)); ctx.stroke(); ctx.setLineDash([]);
  const deg = ((M.th * 180) / PI) % 360;
  dotAt(ctx, [X(deg), Y(area(C))], 5, BLUE);
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const d of [0, 90, 180, 270, 360]) ctx.fillText(`${d}°`, X(d), y0 + H - 18);
  ctx.textAlign = "left"; ctx.fillText("obstacle alone", X(4), Y(ao) + 2);
  ctx.fillText(`max ${num(Math.max(...areas), 2)} m²`, x0 + 34, y0 + 6);
  title(ctx, x0, "C-obstacle area against heading θ");
  ctx.fillStyle = "#4a525c"; ctx.font = "12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "top";
  const lines = M.r === "disk"
    ? ["A disk looks the same at every heading:", "one C-obstacle for all θ, so a 2D map is enough."]
    : ["Every heading has its own slice:", "stacked up, the C-obstacle is a twisted solid", "in (x, y, θ), a 3D configuration space."];
  lines.forEach((t, k) => ctx.fillText(t, x0 + 4, y0 + H + 16 + 17 * k));
}

// ==========================================================================

stage.onDraw = (s) => { layout(s); [draw1, draw2, draw3][tab](s); };
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Arm", "Path", "Minkowski"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#path": 1, "#minkowski": 2 }[location.hash] ?? 0);
reportHeight();
