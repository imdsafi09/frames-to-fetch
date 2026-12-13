// Potential Field Lab: Lesson 11.4
//   Tab 1  "Field"   the potential as a heat map with force arrows; drag goal and obstacles; click to drop a robot
//   Tab 2  "Minima"  the basin map of a trap; escapes by random walks or a wavefront navigation function
//   Tab 3  "Arm"     a 3-link arm driven by tau = sum J^T F; drag the goal and the post

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", YELLOW = "#ffd166";
const STEP = 0.05, TOL = 0.1, WINDOW = 40;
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
function stopLoop() { loopGen++; if (loopId !== null) cancelAnimationFrame(loopId); loopId = null; }
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function rngFrom(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
let seed = 1;
const plen = (P) => { let s = 0; for (let k = 1; k < P.length; k++) s += Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1]); return s; };

// ------------------------------------------------------------------ the field
const P = { zeta: 1, dstar: 2, eta: 1, rho0: 1 };
function closest(x, y, o) {
  if (o.t === "c") {
    const dx = x - o.x, dy = y - o.y, d = Math.hypot(dx, dy);
    if (d <= o.r) return [0, x, y];
    return [d - o.r, o.x + (dx * o.r) / d, o.y + (dy * o.r) / d];
  }
  const px = Math.min(Math.max(x, o.x0), o.x1), py = Math.min(Math.max(y, o.y0), o.y1);
  return [Math.hypot(x - px, y - py), px, py];
}
function force(x, y, obs, g, p = P) {
  const ex = x - g[0], ey = y - g[1], d = Math.hypot(ex, ey);
  let fx, fy;
  if (d <= p.dstar) { fx = -p.zeta * ex; fy = -p.zeta * ey; } else { fx = (-p.dstar * p.zeta * ex) / d; fy = (-p.dstar * p.zeta * ey) / d; }
  for (const o of obs) {
    const [rho, px, py] = closest(x, y, o);
    if (rho > 0 && rho < p.rho0) {
      const m = (p.eta * (1 / rho - 1 / p.rho0)) / (rho * rho * rho);
      fx += m * (x - px); fy += m * (y - py);
    }
  }
  return [fx, fy];
}
function potential(x, y, obs, g, p = P) {
  const d = Math.hypot(x - g[0], y - g[1]);
  let U = d <= p.dstar ? 0.5 * p.zeta * d * d : p.dstar * p.zeta * d - 0.5 * p.zeta * p.dstar * p.dstar;
  for (const o of obs) {
    const rho = closest(x, y, o)[0];
    if (rho <= 0) return Infinity;
    if (rho < p.rho0) U += 0.5 * p.eta * (1 / rho - 1 / p.rho0) ** 2;
  }
  return U;
}
const blocked = (x, y, obs) => obs.some((o) => closest(x, y, o)[0] <= 0);

// a robot that descends step by step: {path, status, recent}
function newRobot(q) { return { path: [q.slice()], status: null, walks: 0, walkLeft: 0, walked: [] }; }
function stepRobot(R, obs, g, p = P) {
  if (R.status) return;
  const q = R.path[R.path.length - 1];
  if (Math.hypot(q[0] - g[0], q[1] - g[1]) < TOL) { R.status = "goal"; return; }
  const [fx, fy] = force(q[0], q[1], obs, g, p), n = Math.hypot(fx, fy);
  if (n < 1e-12) { R.status = "stuck"; return; }
  R.path.push([q[0] + (STEP * fx) / n, q[1] + (STEP * fy) / n]);
  R.sinceWalk = (R.sinceWalk || 0) + 1;
  const k = R.path.length - 1;
  if (R.sinceWalk > WINDOW) {
    const a = R.path[k], b = R.path[k - WINDOW];
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 2 * STEP) R.status = "stuck";
  }
}

// ------------------------------------------------------------------ layout and drawing
const L = { wx0: 0, wy0: 0, ws: 10 };
function layout(s, world = [0, 0, 10]) {
  const top = 58, pad = 14;
  [L.wx0, L.wy0, L.ws] = world;
  L.size = Math.max(80, Math.min(s.w - 2 * pad, s.h - top - pad));
  L.x0 = (s.w - L.size) / 2;
  L.y0 = top + Math.max(0, (s.h - top - pad - L.size) / 2);
}
const toS = ([x, y]) => [L.x0 + ((x - L.wx0) / L.ws) * L.size, L.y0 + (1 - (y - L.wy0) / L.ws) * L.size];
const toW = ([sx, sy]) => [L.wx0 + ((sx - L.x0) / L.size) * L.ws, L.wy0 + (1 - (sy - L.y0) / L.size) * L.ws];
const k = () => L.size / L.ws;

const VIR = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function vir(t) {
  t = Math.min(1, Math.max(0, t)) * (VIR.length - 1);
  const i = Math.min(VIR.length - 2, Math.floor(t)), f = t - i;
  return VIR[i].map((c, j) => Math.round(c + f * (VIR[i + 1][j] - c)));
}
const heat = { cv: document.createElement("canvas"), key: "" };
function buildHeat(obs, g, N = 110) {
  heat.cv.width = heat.cv.height = N;
  const cx = heat.cv.getContext("2d"), img = cx.createImageData(N, N);
  const vals = new Float32Array(N * N);
  let hi = 0;
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const x = ((c + 0.5) / N) * 10, y = (1 - (r + 0.5) / N) * 10;
    const v = Math.log1p(Math.min(potential(x, y, obs, g), 60));
    vals[r * N + c] = v; if (isFinite(v)) hi = Math.max(hi, v);
  }
  for (let i = 0; i < N * N; i++) {
    const [R, G, B] = vir(vals[i] / hi);
    img.data[4 * i] = R; img.data[4 * i + 1] = G; img.data[4 * i + 2] = B; img.data[4 * i + 3] = 255;
  }
  cx.putImageData(img, 0, 0);
}
function drawObs(ctx, obs, rho0 = null) {
  for (const o of obs) {
    ctx.fillStyle = GREY;
    if (o.t === "c") {
      const [x, y] = toS([o.x, o.y]);
      if (rho0) { ctx.strokeStyle = "rgba(255,255,255,.45)"; ctx.setLineDash([3, 4]); ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(x, y, (o.r + rho0) * k(), 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]); }
      ctx.beginPath(); ctx.arc(x, y, o.r * k(), 0, 2 * Math.PI); ctx.fill();
    } else {
      const [x, y] = toS([o.x0, o.y1]);
      ctx.fillRect(x, y, (o.x1 - o.x0) * k(), (o.y1 - o.y0) * k());
    }
  }
}
function drawGoal(ctx, g, col = RED) {
  const [x, y] = toS(g);
  ctx.fillStyle = col; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, r = i % 2 ? 5 : 12; ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a)); }
  ctx.closePath(); ctx.fill(); ctx.stroke();
}
function drawPath(ctx, path, col, w = 2.5, alpha = 1) {
  if (!path || path.length < 2) return;
  ctx.strokeStyle = col; ctx.lineWidth = w; ctx.globalAlpha = alpha; ctx.lineJoin = "round";
  ctx.beginPath(); path.forEach((p, i) => (i ? ctx.lineTo(...toS(p)) : ctx.moveTo(...toS(p)))); ctx.stroke(); ctx.globalAlpha = 1;
}
function drawBot(ctx, q, status) {
  const [x, y] = toS(q);
  ctx.fillStyle = status === "stuck" ? RED : status === "goal" ? GREEN : YELLOW;
  ctx.strokeStyle = "#1b1f24"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(x, y, 6.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
}
function arrow(ctx, x, y, dx, dy, col, w = 1.3, head = 4) {
  const L2 = Math.hypot(dx, dy); if (L2 < 1) return;
  ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = w;
  ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + dx, y + dy); ctx.stroke();
  const ux = dx / L2, uy = dy / L2;
  ctx.beginPath(); ctx.moveTo(x + dx, y + dy); ctx.lineTo(x + dx - head * (ux - 0.6 * uy), y + dy - head * (uy + 0.6 * ux)); ctx.lineTo(x + dx - head * (ux + 0.6 * uy), y + dy - head * (uy - 0.6 * ux)); ctx.closePath(); ctx.fill();
}

// ------------------------------------------------------------------ pointer
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { const p = pos(e); if (p[0] < L.x0 || p[0] > L.x0 + L.size || p[1] < L.y0 || p[1] > L.y0 + L.size) return; ptr.down(p, toW(p)); });
canvas.addEventListener("pointermove", (e) => { if (drag) ptr.move(toW(pos(e))); });
const up = () => { if (drag) { ptr.up(); drag = null; } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);
function hitObs(obs, w) {
  for (let i = obs.length - 1; i >= 0; i--) if (closest(w[0], w[1], obs[i])[0] <= 0.05) return i;
  return -1;
}
function moveObs(o, dx, dy) { if (o.t === "c") { o.x += dx; o.y += dy; } else { o.x0 += dx; o.x1 += dx; o.y0 += dy; o.y1 += dy; } }

// ==========================================================================
// Tab 1: Field

const FPRE = {
  posts: { g: [9, 9], obs: () => [{ t: "c", x: 3, y: 3.4, r: 0.8 }, { t: "c", x: 6.4, y: 6.2, r: 0.9 }, { t: "c", x: 7.2, y: 2.6, r: 0.6 }, { t: "c", x: 3, y: 7.4, r: 0.6 }, { t: "r", x0: 4.3, y0: 4.6, x1: 5.1, y1: 5.4 }], start: [1, 1] },
  wall: { g: [9, 5], obs: () => [{ t: "r", x0: 9.5, y0: 2, x1: 10, y1: 8 }], start: [2, 5] },
  gap: { g: [9, 5], obs: () => [{ t: "c", x: 5, y: 6.3, r: 1 }, { t: "c", x: 5, y: 3.7, r: 1 }], start: [1, 5.05] },
};
const F1 = { pre: "posts", g: [9, 9], obs: [], bots: [], arrows: true };
function loadF(name) { F1.pre = name; F1.g = FPRE[name].g.slice(); F1.obs = FPRE[name].obs(); F1.bots = []; }
loadF("posts");
function refresh1() {
  const b = F1.bots[F1.bots.length - 1];
  let gap = "";
  if (F1.pre === "gap" && F1.obs.length === 2 && F1.obs.every((o) => o.t === "c")) {
    const [a, c] = F1.obs;
    gap = `${num(Math.hypot(a.x - c.x, a.y - c.y) - a.r - c.r, 2)} m gap between the posts`;
  }
  panel.querySelector("#st1").innerHTML = statRows([
    ["robot", b ? `<b style="color:${b.status === "stuck" ? RED : b.status === "goal" ? GREEN : "inherit"}">${b.status || "moving…"}</b>` : "click to drop one", b ? `${b.path.length - 1} steps, ${num(plen(b.path), 2)} m` : gap],
    ["closest approach", b ? `${num(Math.min(...b.path.map((q) => Math.min(...F1.obs.map((o) => closest(q[0], q[1], o)[0])))), 2)} m` : "–", b && b.status === "stuck" ? `${num(Math.hypot(b.path.at(-1)[0] - F1.g[0], b.path.at(-1)[1] - F1.g[1]), 2)} m from the goal` : ""],
    ["far-field pull", `${num(P.dstar * P.zeta, 2)}`, "d*·ζ, beyond d*"],
  ]);
}
function run1() {
  startLoop(() => {
    let moving = false;
    for (const b of F1.bots) { for (let i = 0; i < 4; i++) stepRobot(b, F1.obs, F1.g); if (!b.status) moving = true; }
    refresh1(); stage.draw();
    return moving;
  });
}
function rebuild1() { buildHeat(F1.obs, F1.g); for (const b of F1.bots) { b.path = [b.path[0]]; b.status = null; b.sinceWalk = 0; } refresh1(); stage.draw(); run1(); }
function buildTab1() {
  panel.innerHTML = `
    <h2>Downhill to the goal</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The colour is the potential U (dark is low): a bowl at the goal plus a steep hill around every obstacle. The arrows show the force −∇U. A robot moves in 5 cm steps along it, looking only at the slope where it stands.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="w1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">Try <b>Goal by a wall</b>: the goal sits inside the wall's repulsion, so the robot stops short; raise η and it stops further away. In <b>Gap</b>, the posts push back from both sides and the robot won't go through. Drag them apart until it does.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "ζ", min: 0.2, max: 3, step: 0.1, value: P.zeta, unit: "", decimals: 1, color: GREEN, onInput: (v) => { P.zeta = v; rebuild1(); } });
  slider(sl, { label: "η", min: 0.02, max: 5, step: 0.02, value: P.eta, unit: "", decimals: 2, color: RED, onInput: (v) => { P.eta = v; rebuild1(); } });
  slider(sl, { label: "ρ0", min: 0.2, max: 2.5, step: 0.05, value: P.rho0, unit: " m", decimals: 2, color: RED, onInput: (v) => { P.rho0 = v; rebuild1(); } });
  const names = ["posts", "wall", "gap"];
  segmented(panel.querySelector("#w1"), ["Posts", "Goal by a wall", "Gap"], names.indexOf(F1.pre), (i) => { stopLoop(); loadF(names[i]); F1.bots = [newRobot(FPRE[names[i]].start)]; rebuild1(); });
  const b = panel.querySelector("#b1");
  button(b, "Robot from the start", () => { F1.bots = [newRobot(FPRE[F1.pre].start)]; refresh1(); run1(); }, { primary: true });
  button(b, "Clear robots", () => { stopLoop(); F1.bots = []; refresh1(); stage.draw(); });
  button(b, "Arrows", () => { F1.arrows = !F1.arrows; stage.draw(); });
  caption.innerHTML = `<b>Field</b>: potential (dark low, yellow high), force arrows; robots <span style="color:#b8860b">moving</span>, <span style="color:${GREEN}">arrived</span>, <span style="color:${RED}">stuck</span>.`;
  hint.textContent = "Click to drop a robot; drag the goal or an obstacle";
  ptr = {
    down(p, w) {
      const gs = toS(F1.g);
      if (Math.hypot(gs[0] - p[0], gs[1] - p[1]) < 14) { drag = { kind: "goal" }; return; }
      const i = hitObs(F1.obs, w);
      if (i >= 0) { drag = { kind: "obs", i, last: w }; return; }
      if (blocked(w[0], w[1], F1.obs)) return;
      F1.bots.push(newRobot(w)); if (F1.bots.length > 6) F1.bots.shift();
      run1();
    },
    move(w) {
      if (drag.kind === "goal") { if (!blocked(w[0], w[1], F1.obs)) F1.g = w; }
      else { moveObs(F1.obs[drag.i], w[0] - drag.last[0], w[1] - drag.last[1]); drag.last = w; }
      rebuild1();
    },
    up() {},
  };
  if (!F1.bots.length) F1.bots = [newRobot(FPRE[F1.pre].start)];
  rebuild1();
}
function draw1(s) {
  layout(s);
  const { ctx } = s;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heat.cv, L.x0, L.y0, L.size, L.size);
  if (F1.arrows) {
    const n = 20, cell = L.size / n;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const x = ((c + 0.5) / n) * 10, y = ((r + 0.5) / n) * 10;
      if (blocked(x, y, F1.obs)) continue;
      const [fx, fy] = force(x, y, F1.obs, F1.g), m = Math.hypot(fx, fy);
      if (m < 1e-9) continue;
      const [sx, sy] = toS([x, y]), len = cell * 0.42;
      arrow(ctx, sx - (fx / m) * len * 0.5, sy + (fy / m) * len * 0.5, (fx / m) * len, (-fy / m) * len, "rgba(255,255,255,.55)", 1, 3.5);
    }
  }
  drawObs(ctx, F1.obs, P.rho0);
  for (const b of F1.bots) { drawPath(ctx, b.path, "#fff", 2.2); }
  drawGoal(ctx, F1.g);
  for (const b of F1.bots) drawBot(ctx, b.path.at(-1), b.status);
}

// ==========================================================================
// Tab 2: Minima

const MPRE = {
  cup: () => [{ t: "r", x0: 5, y0: 3, x1: 5.4, y1: 7 }, { t: "r", x0: 3, y0: 6.6, x1: 5.4, y1: 7 }, { t: "r", x0: 3, y0: 3, x1: 5.4, y1: 3.4 }],
  deep: () => [{ t: "r", x0: 5, y0: 2.5, x1: 5.4, y1: 7.5 }, { t: "r", x0: 1.5, y0: 7.1, x1: 5.4, y1: 7.5 }, { t: "r", x0: 1.5, y0: 2.5, x1: 5.4, y1: 2.9 }],
  wall: () => [{ t: "r", x0: 5, y0: 2.5, x1: 5.4, y1: 7.5 }],
  post: () => [{ t: "c", x: 5, y: 5, r: 1.6 }],
};
const M = { pre: "cup", obs: MPRE.cup(), g: [9, 5], basin: null, nb: 50, frac: 0, mode: 0, walkN: 200, bot: null, D: null, wpath: null };
function computeBasin() {
  const n = M.nb, out = new Int8Array(n * n);
  let stuck = 0, tot = 0;
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const x = ((c + 0.5) / n) * 10, y = ((r + 0.5) / n) * 10;
    if (blocked(x, y, M.obs)) continue;
    const R = newRobot([x, y]);
    for (let i = 0; i < 1500 && !R.status; i++) stepRobot(R, M.obs, M.g);
    out[r * n + c] = R.status === "goal" ? 1 : 2;
    tot++; if (R.status !== "goal") stuck++;
  }
  M.basin = out; M.frac = stuck / tot;
}
const GR = 0.1, GN = 100;
function computeWave() {
  const free = new Uint8Array(GN * GN);
  for (let r = 0; r < GN; r++) for (let c = 0; c < GN; c++) {
    const x = (c + 0.5) * GR, y = (r + 0.5) * GR;
    free[r * GN + c] = M.obs.every((o) => closest(x, y, o)[0] > 0.15) ? 1 : 0;
  }
  const D = new Float32Array(GN * GN).fill(Infinity);
  const gc = Math.min(GN - 1, Math.floor(M.g[0] / GR)), gr = Math.min(GN - 1, Math.floor(M.g[1] / GR));
  D[gr * GN + gc] = 0;
  const q = [gr * GN + gc];
  for (let h = 0; h < q.length; h++) {
    const id = q[h], r = Math.floor(id / GN), c = id % GN;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      if (!dr && !dc) continue;
      const rr = r + dr, cc = c + dc;
      if (rr < 0 || cc < 0 || rr >= GN || cc >= GN) continue;
      const j = rr * GN + cc;
      if (!free[j] || D[j] !== Infinity) continue;
      if (dr && dc && !(free[(r + dr) * GN + c] && free[r * GN + c + dc])) continue;
      D[j] = D[id] + 1; q.push(j);
    }
  }
  M.D = D; M.free = free;
}
function wavePath(q0) {
  let c = Math.min(GN - 1, Math.floor(q0[0] / GR)), r = Math.min(GN - 1, Math.floor(q0[1] / GR));
  if (!isFinite(M.D[r * GN + c])) return null;
  const path = [q0.slice()];
  while (M.D[r * GN + c] > 0) {
    let br = r, bc = c, bv = M.D[r * GN + c];
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      const rr = r + dr, cc = c + dc;
      if ((!dr && !dc) || rr < 0 || cc < 0 || rr >= GN || cc >= GN) continue;
      if (dr && dc && !(isFinite(M.D[(r + dr) * GN + c]) && isFinite(M.D[r * GN + c + dc]))) continue;
      if (M.D[rr * GN + cc] < bv) { bv = M.D[rr * GN + cc]; br = rr; bc = cc; }
    }
    r = br; c = bc;
    path.push([(c + 0.5) * GR, (r + 0.5) * GR]);
  }
  return path;
}
function stepEscaper(R, rnd) {
  if (R.status === "goal") return;
  if (R.walkLeft > 0) {
    const q = R.path.at(-1), a = rnd() * 2 * Math.PI, x = q[0] + 0.2 * Math.cos(a), y = q[1] + 0.2 * Math.sin(a);
    if (x >= 0 && y >= 0 && x <= 10 && y <= 10 && !blocked(x, y, M.obs)) { R.path.push([x, y]); R.walked.push(R.path.length - 1); }
    if (--R.walkLeft === 0) R.sinceWalk = 0;
    return;
  }
  if (R.status === "stuck") {
    if (M.mode === 1 && R.walks < 40) { R.walks++; R.walkLeft = M.walkN; R.status = null; }
    return;
  }
  stepRobot(R, M.obs, M.g);
}
function refresh2() {
  const b = M.bot;
  const st = b ? (b.status === "goal" ? `<b style="color:${GREEN}">arrived</b>` : b.status === "stuck" && (M.mode !== 1 || b.walks >= 40) ? `<b style="color:${RED}">stuck</b>` : b.walkLeft > 0 ? "random walk…" : "descending…") : "click to drop one";
  panel.querySelector("#st2").innerHTML = statRows([
    ["basin map", `<b style="color:${RED}">${num(100 * M.frac, 0)} %</b> stuck`, `${M.nb}×${M.nb} starts`],
    ["robot", st, b ? `${num(plen(b.path), 1)} m${M.mode === 1 ? `, ${b.walks} walk${b.walks === 1 ? "" : "s"}` : ""}` : ""],
    M.mode === 2 ? ["wavefront path", M.wpath ? `<b style="color:${GREEN}">${num(plen(M.wpath), 2)} m</b>` : "–", "descending the wavefront"] : ["walk spread", M.mode === 1 ? `${num(0.2 * Math.sqrt(M.walkN), 1)} m` : "–", M.mode === 1 ? `about 0.2 m × √n` : "with Random walks"],
  ]);
}
function run2() {
  const rnd = rngFrom(seed * 7919);
  startLoop(() => {
    const b = M.bot;
    if (!b) return false;
    for (let i = 0; i < (b.walkLeft > 0 ? 25 : 5); i++) stepEscaper(b, rnd);
    refresh2(); stage.draw();
    return !(b.status === "goal" || (b.status === "stuck" && (M.mode !== 1 || b.walks >= 40)));
  });
}
function drop2(q) {
  stopLoop();
  M.bot = M.mode === 2 ? null : newRobot(q);
  M.wpath = M.mode === 2 ? wavePath(q) : null;
  M.q0 = q.slice();
  refresh2(); stage.draw();
  if (M.bot) run2();
}
function rebuild2() { computeBasin(); if (M.mode === 2) computeWave(); refresh2(); stage.draw(); }
function buildTab2() {
  panel.innerHTML = `
    <h2>Trapped in a cup</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Every square is a start: green if plain descent from it reaches the goal, red if it ends stuck in a local minimum. Inside the cup the goal's pull points into the back wall, and the wall's push balances it.</p>
    <div class="btn-row" id="w2"></div>
    <div class="btn-row" id="m2"></div>
    <div id="sl2"></div>
    <div id="st2"></div>
    <p class="note">With <b>Random walks</b>, a stuck robot wanders randomly, then descends again. Short walks just slide back into the same minimum: try 50 steps, then 300. The <b>Wavefront</b> counts moves to the goal on a 10 cm grid (darker is closer); descending it can't get stuck. Even a convex <b>Wall</b> traps: behind it the push is straight back, and the pull's sideways part slides the robot to the middle. Behind a round <b>Post</b> the push fans outwards, leaving only a saddle line.</p>`;
  const names = ["cup", "deep", "wall", "post"];
  segmented(panel.querySelector("#w2"), ["Cup", "Deep cup", "Wall", "Post"], names.indexOf(M.pre), (i) => { stopLoop(); M.pre = names[i]; M.obs = MPRE[names[i]](); M.bot = null; M.wpath = null; rebuild2(); });
  segmented(panel.querySelector("#m2"), ["Plain descent", "Random walks", "Wavefront"], M.mode, (i) => { M.mode = i; if (i === 2) computeWave(); if (M.q0) drop2(M.q0); else { refresh2(); stage.draw(); } });
  slider(panel.querySelector("#sl2"), { label: "n", min: 20, max: 400, step: 10, value: M.walkN, unit: "", decimals: 0, color: ORANGE, onInput: (v) => { M.walkN = v; refresh2(); } });
  caption.innerHTML = `<b>Minima</b>: starts that <span style="color:${GREEN}">arrive</span> or get <span style="color:${RED}">stuck</span>; random walks in <span style="color:${ORANGE}">orange</span>.`;
  hint.textContent = "Click to drop a robot; drag the goal";
  ptr = {
    down(p, w) {
      const gs = toS(M.g);
      if (Math.hypot(gs[0] - p[0], gs[1] - p[1]) < 14) { drag = { kind: "goal" }; return; }
      if (!blocked(w[0], w[1], M.obs)) { seed++; drop2(w); }
    },
    move(w) { if (!blocked(w[0], w[1], M.obs)) { M.g = w; M.bot = null; M.wpath = null; stage.draw(); } },
    up() { rebuild2(); },
  };
  rebuild2();
  if (!M.q0) drop2([1.6, 5.6]); else drop2(M.q0);
}
function draw2(s) {
  layout(s);
  const { ctx } = s;
  ctx.fillStyle = "#fbfbfc"; ctx.fillRect(L.x0, L.y0, L.size, L.size);
  if (M.mode === 2 && M.D) {
    let hi = 0; for (const v of M.D) if (isFinite(v)) hi = Math.max(hi, v);
    const cs = L.size / GN;
    for (let r = 0; r < GN; r++) for (let c = 0; c < GN; c++) {
      const v = M.D[r * GN + c]; if (!isFinite(v)) continue;
      const [R, G, B] = vir(v / hi);
      ctx.fillStyle = `rgb(${R},${G},${B})`;
      ctx.fillRect(L.x0 + c * cs, L.y0 + (GN - 1 - r) * cs, cs + 0.6, cs + 0.6);
    }
  } else if (M.basin) {
    const n = M.nb, cs = L.size / n;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const v = M.basin[r * n + c]; if (!v) continue;
      ctx.fillStyle = v === 1 ? "#d4eedf" : "#f6c9cc";
      ctx.fillRect(L.x0 + c * cs, L.y0 + (n - 1 - r) * cs, cs + 0.6, cs + 0.6);
    }
  }
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.strokeRect(L.x0, L.y0, L.size, L.size);
  drawObs(ctx, M.obs);
  if (M.mode === 2) {
    drawPath(ctx, M.wpath, "#fff", 4);
    drawPath(ctx, M.wpath, GREEN, 2.5);
    if (M.q0) drawBot(ctx, M.q0, M.wpath ? "goal" : "stuck");
  } else if (M.bot) {
    const b = M.bot, wset = new Set(b.walked);
    ctx.lineWidth = 2; ctx.lineJoin = "round";
    for (let i = 1; i < b.path.length; i++) {
      const walk = wset.has(i);
      ctx.strokeStyle = walk ? ORANGE : "#1b1f24"; ctx.lineWidth = walk ? 1 : 2.2; ctx.globalAlpha = walk ? 0.6 : 1;
      ctx.beginPath(); ctx.moveTo(...toS(b.path[i - 1])); ctx.lineTo(...toS(b.path[i])); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    drawBot(ctx, b.path.at(-1), b.walkLeft > 0 ? null : b.status === "stuck" && M.mode === 1 && b.walks < 40 ? null : b.status);
  }
  drawGoal(ctx, M.g);
}

// ==========================================================================
// Tab 3: Arm

const LEN = [1.0, 0.8, 0.6], Q0 = [-0.2, 0.3, 0.3];
const A = { q: Q0.slice(), g: [-0.3, 1.9], post: { x: 1.5, y: 1.5, r: 0.25 }, eta: 0.02, rho0: 0.3, status: null, hist: [], forces: [], clear: Infinity, steps: 0 };
function joints(q) {
  const J = [[0, 0]]; let a = 0;
  for (let i = 0; i < 3; i++) { a += q[i]; J.push([J[i][0] + LEN[i] * Math.cos(a), J[i][1] + LEN[i] * Math.sin(a)]); }
  return J;
}
function torquesAt(J, link, p, F, tau) {
  for (let j = 0; j <= link; j++) tau[j] += -(p[1] - J[j][1]) * F[0] + (p[0] - J[j][0]) * F[1];
}
function armTau(q) {
  const J = joints(q), tip = J[3], ex = tip[0] - A.g[0], ey = tip[1] - A.g[1], d = Math.hypot(ex, ey), ds = 0.5;
  const Fa = d <= ds ? [-ex, -ey] : [(-ds * ex) / d, (-ds * ey) / d];
  const tau = [0, 0, 0], forces = [{ p: tip, F: Fa, att: true }];
  torquesAt(J, 2, tip, Fa, tau);
  let clear = Infinity;
  const c = A.post;
  for (let i = 0; i < 3; i++) {
    const a = J[i], b = J[i + 1], bx = b[0] - a[0], by = b[1] - a[1];
    const t = Math.min(1, Math.max(0, ((c.x - a[0]) * bx + (c.y - a[1]) * by) / (bx * bx + by * by)));
    const p = [a[0] + t * bx, a[1] + t * by], vx = p[0] - c.x, vy = p[1] - c.y, dist = Math.hypot(vx, vy), rho = dist - c.r;
    clear = Math.min(clear, rho);
    if (rho > 0 && rho < A.rho0) {
      const m = (A.eta * (1 / rho - 1 / A.rho0)) / (rho * rho * dist);
      const F = [m * vx, m * vy];
      torquesAt(J, i, p, F, tau); forces.push({ p, F });
    }
  }
  return { tau, forces, clear };
}
function armStep() {
  if (A.status) return;
  const tip = joints(A.q)[3];
  if (Math.hypot(tip[0] - A.g[0], tip[1] - A.g[1]) < 0.03) { A.status = "goal"; return; }
  const { tau, forces, clear } = armTau(A.q);
  A.forces = forces; A.clear = Math.min(A.clear, clear); A.tau = tau;
  const n = Math.hypot(...tau);
  if (n < 1e-12) { A.status = "stuck"; return; }
  A.q = A.q.map((v, i) => v + (0.01 * tau[i]) / n);
  A.steps++;
  A.hist.push(A.q.slice()); if (A.hist.length > 61) A.hist.shift();
  if (A.hist.length > 60 && Math.hypot(...A.q.map((v, i) => v - A.hist[0][i])) < 0.02) A.status = "stuck";
}
function refresh3() {
  const tip = joints(A.q)[3];
  panel.querySelector("#st3").innerHTML = statRows([
    ["arm", A.status ? `<b style="color:${A.status === "goal" ? GREEN : RED}">${A.status === "goal" ? "arrived" : "stuck"}</b>` : "moving…", `${A.steps} steps`],
    ["tip to goal", `${num(Math.hypot(tip[0] - A.g[0], tip[1] - A.g[1]), 2)} m`, `link–post ${isFinite(A.clear) ? num(A.clear, 2) + " m" : "–"}`],
    ["τ direction", A.tau ? A.tau.map((v) => num(v / Math.hypot(...A.tau), 2)).join(", ") : "–", "τ/|τ|"],
  ]);
}
function restart3() { A.q = Q0.slice(); A.status = null; A.hist = []; A.clear = Infinity; A.steps = 0; run3(); }
function run3() {
  startLoop(() => {
    for (let i = 0; i < 3; i++) armStep();
    refresh3(); stage.draw();
    return !A.status;
  });
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Forces on links, torques at joints</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The tip is pulled towards the goal (green arrow). Each link is pushed away from the post at its closest point (red arrows). Each force F at a point p becomes joint torques J(p)ᵀF, and the joints move along their sum τ.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">Goal A: the arm swings up and round the post, its links pushed clear. Goal B lies just beyond the post: the tip's pull points through it, the links press into its repulsion, and the arm stalls. Drag the post a little and try again.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "η", min: 0.002, max: 0.1, step: 0.002, value: A.eta, unit: "", decimals: 3, color: RED, onInput: (v) => { A.eta = v; restart3(); } });
  slider(sl, { label: "ρ0", min: 0.1, max: 0.6, step: 0.02, value: A.rho0, unit: " m", decimals: 2, color: RED, onInput: (v) => { A.rho0 = v; restart3(); } });
  const b = panel.querySelector("#b3");
  button(b, "Goal A", () => { A.g = [-0.3, 1.9]; A.post = { x: 1.5, y: 1.5, r: 0.25 }; restart3(); }, { primary: true });
  button(b, "Goal B", () => { A.g = [0.9, 2.0]; A.post = { x: 1.5, y: 1.5, r: 0.25 }; restart3(); });
  button(b, "Restart", restart3);
  caption.innerHTML = `<b>Arm</b>: τ = Σ J(p)ᵀF; attraction at the tip in <span style="color:${GREEN}">green</span>, repulsion on the links in <span style="color:${RED}">red</span>.`;
  hint.textContent = "Drag the goal or the post; the arm restarts";
  ptr = {
    down(p, w) {
      const gs = toS(A.g), ps = toS([A.post.x, A.post.y]);
      if (Math.hypot(gs[0] - p[0], gs[1] - p[1]) < 14) drag = { kind: "goal" };
      else if (Math.hypot(ps[0] - p[0], ps[1] - p[1]) < A.post.r * k() + 6) drag = { kind: "post", last: w };
    },
    move(w) {
      if (drag.kind === "goal") A.g = w; else { A.post.x += w[0] - drag.last[0]; A.post.y += w[1] - drag.last[1]; drag.last = w; }
      A.q = Q0.slice(); A.status = null; A.hist = []; A.clear = Infinity; A.steps = 0; A.forces = []; stage.draw();
    },
    up() { restart3(); },
  };
  restart3();
}
function draw3(s) {
  layout(s, [-2.5, -1.6, 5.3]);
  const { ctx } = s;
  ctx.fillStyle = "#fbfbfc"; ctx.fillRect(L.x0, L.y0, L.size, L.size);
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.strokeRect(L.x0, L.y0, L.size, L.size);
  const [bx, by] = toS([0, 0]);
  ctx.strokeStyle = "#cfd4da"; ctx.setLineDash([3, 5]); ctx.beginPath(); ctx.arc(bx, by, 2.4 * k(), 0, 2 * Math.PI); ctx.stroke();
  const [px, py] = toS([A.post.x, A.post.y]);
  ctx.strokeStyle = GREY; ctx.beginPath(); ctx.arc(px, py, (A.post.r + A.rho0) * k(), 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = GREY; ctx.beginPath(); ctx.arc(px, py, A.post.r * k(), 0, 2 * Math.PI); ctx.fill();
  const J = joints(A.q).map(toS);
  ctx.strokeStyle = A.status === "stuck" ? RED : BLUE; ctx.lineWidth = 6; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath(); J.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.stroke(); ctx.lineCap = "butt";
  ctx.fillStyle = "#fff"; ctx.strokeStyle = "#1b1f24"; ctx.lineWidth = 1.5;
  for (const [x, y] of J.slice(0, 3)) { ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
  ctx.fillStyle = "#1b1f24"; ctx.fillRect(bx - 7, by - 7, 14, 14);
  const fs = 0.35 * k();
  for (const f of A.forces) {
    const [x, y] = toS(f.p), m = Math.hypot(...f.F), sc = f.att ? fs / 0.5 : Math.min(fs * 2.5, fs * 10 * m) / Math.max(m, 1e-9);
    arrow(ctx, x, y, f.F[0] * sc, -f.F[1] * sc, f.att ? GREEN : RED, 2.2, 7);
  }
  drawGoal(ctx, A.g, GREEN);
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Field", "Minima", "Arm"], (i) => {
  stopLoop();
  drag = null;
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#minima": 1, "#arm": 2 }[location.hash] ?? 0);
reportHeight();
