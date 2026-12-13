// DWA Lab: Lesson 11.5
//   Tab 1  "Window"    the robot's rollouts in the world, beside its velocity space: all velocities, the dynamic
//                      window, the ones it couldn't stop in time for, the scores and the choice
//   Tab 2  "Deadlock"  a goal behind a post or inside a cup: DWA alone stalls; following an A* path it gets round
//   Tab 3  "Crowd"     people crossing: obstacles frozen in the rollouts, or moved at their current velocity

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24";
const LIM = { v_max: 1, w_max: 2, a_v: 1, a_w: 3 };
const RADIUS = 0.2, MARGIN = 0.1, DT = 0.1, NSTEP = 20, NV = 7, NW = 15, TOL = 0.3;
const Wt = { alpha: 0.5, beta: 2, gamma: 1, d_cap: 2 };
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
const running = () => loopId !== null;
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function rngFrom(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// ------------------------------------------------------------------ the robot and DWA
function step(p, v, w, dt) {
  if (Math.abs(w) < 1e-9) return [p[0] + v * dt * Math.cos(p[2]), p[1] + v * dt * Math.sin(p[2]), p[2]];
  const R = v / w, th = p[2] + w * dt;
  return [p[0] + R * (Math.sin(th) - Math.sin(p[2])), p[1] - R * (Math.cos(th) - Math.cos(p[2])), th];
}
function rollout(p, v, w) { const P = [p]; for (let k = 0; k < NSTEP; k++) P.push(step(P[k], v, w, DT)); return P; }
// obstacles: [{x, y, r, vx, vy}]; predict moves them along their velocity over the rollout
function gapAt(x, y, obs, t, predict) {
  let g = Infinity;
  for (const o of obs) {
    const ox = predict ? o.x + (o.vx || 0) * t : o.x, oy = predict ? o.y + (o.vy || 0) * t : o.y;
    const d = Math.hypot(x - ox, y - oy) - o.r;
    if (d < g) g = d;
  }
  return g;
}
function evaluate(p, v, w, goal, obs, wts, predict, rad = RADIUS + MARGIN) {
  const P = rollout(p, v, w);
  let dist = Infinity, travelled = 0;
  for (let k = 0; k < P.length; k++) {
    if (k) travelled += Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1]);
    if (gapAt(P[k][0], P[k][1], obs, k * DT, predict) - rad < 0) {
      dist = 0; for (let j = 1; j < k; j++) dist += Math.hypot(P[j][0] - P[j - 1][0], P[j][1] - P[j - 1][1]);
      break;
    }
  }
  const ok = dist === Infinity || v * DT + (v * v) / (2 * LIM.a_v) <= dist;
  const e = P[P.length - 1];
  let a = Math.atan2(goal[1] - e[1], goal[0] - e[0]) - e[2];
  a = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  const head = Math.PI - Math.abs(a);
  const G = wts.alpha * head / Math.PI + wts.beta * Math.min(dist, wts.d_cap) / wts.d_cap + wts.gamma * v / LIM.v_max;
  return { v, w, P, ok, G: ok ? G : -Infinity, dist, head };
}
function windowOf(v, w) {
  return [Math.max(0, v - LIM.a_v * DT), Math.min(LIM.v_max, v + LIM.a_v * DT), Math.max(-LIM.w_max, w - LIM.a_w * DT), Math.min(LIM.w_max, w + LIM.a_w * DT)];
}
function choose(p, v, w, goal, obs, wts = Wt, predict = false) {
  const [vl, vh, wl, wh] = windowOf(v, w);
  const C = [];
  let best = null;
  for (let i = 0; i < NV; i++) for (let j = 0; j < NW; j++) {
    const c = evaluate(p, vl + ((vh - vl) * i) / (NV - 1), wl + ((wh - wl) * j) / (NW - 1), goal, obs, wts, predict);
    C.push(c);
    if (c.ok && (!best || c.G > best.G)) best = c;
  }
  return { C, best };
}
// a robot run: state, history, status
function newRun(pose) { return { p: pose.slice(), v: 0, w: 0, t: 0, trail: [pose.slice()], status: null, minGap: Infinity, last: null }; }
function advance(R, goal, obs, wts, predict = false, moveObs = null, target = null) {
  if (R.status) return;
  if (Math.hypot(goal[0] - R.p[0], goal[1] - R.p[1]) < TOL) { R.status = "goal"; return; }
  const dec = choose(R.p, R.v, R.w, target || goal, obs, wts, predict);
  R.last = dec;
  const b = dec.best;
  const vc = b ? b.v : 0, wc = b ? b.w : 0;
  R.v = Math.min(Math.max(vc, R.v - LIM.a_v * DT), R.v + LIM.a_v * DT);
  R.w = Math.min(Math.max(wc, R.w - LIM.a_w * DT), R.w + LIM.a_w * DT);
  R.p = step(R.p, R.v, R.w, DT);
  R.t += DT;
  R.trail.push(R.p.slice());
  if (moveObs) moveObs();
  const g = gapAt(R.p[0], R.p[1], obs, 0, false) - RADIUS;
  R.minGap = Math.min(R.minGap, g);
  if (g < 0) R.status = "collision";
  else if (R.t > 60) R.status = "timeout";
  else if (R.trail.length > 50) {
    const a = R.trail[R.trail.length - 51];
    if (Math.hypot(R.p[0] - a[0], R.p[1] - a[1]) < 0.1 && Math.abs(R.p[2] - a[2]) < 0.1) R.status = "stuck";
  }
}

// ------------------------------------------------------------------ the global planner (A* on a 10 cm grid)
function astar(obs, s, g, inflate = RADIUS + MARGIN + 0.05) {
  const N = 100, GR = 0.1, free = new Uint8Array(N * N);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) free[r * N + c] = gapAt((c + 0.5) * GR, (r + 0.5) * GR, obs, 0, false) > inflate ? 1 : 0;
  const cell = (p) => Math.min(N - 1, Math.floor(p[1] / GR)) * N + Math.min(N - 1, Math.floor(p[0] / GR));
  const si = cell(s), gi = cell(g);
  free[si] = free[gi] = 1;
  const gr = Math.floor(gi / N), gc = gi % N;
  const h = (i) => { const dr = Math.abs(Math.floor(i / N) - gr), dc = Math.abs((i % N) - gc); return GR * (Math.max(dr, dc) + (Math.SQRT2 - 1) * Math.min(dr, dc)); };
  const D = new Float64Array(N * N).fill(Infinity), came = new Int32Array(N * N).fill(-1), done = new Uint8Array(N * N);
  const heap = [];
  const push = (f, i) => { heap.push([f, i]); let k = heap.length - 1; while (k) { const pa = (k - 1) >> 1; if (heap[pa][0] <= heap[k][0]) break; [heap[pa], heap[k]] = [heap[k], heap[pa]]; k = pa; } };
  const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; let k = 0; for (;;) { const l = 2 * k + 1, r = l + 1; let m = k; if (l < heap.length && heap[l][0] < heap[m][0]) m = l; if (r < heap.length && heap[r][0] < heap[m][0]) m = r; if (m === k) break; [heap[m], heap[k]] = [heap[k], heap[m]]; k = m; } } return top; };
  D[si] = 0; push(h(si), si);
  while (heap.length) {
    const [, u] = pop();
    if (done[u]) continue;
    if (u === gi) break;
    done[u] = 1;
    const r = Math.floor(u / N), c = u % N;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      if (!dr && !dc) continue;
      const rr = r + dr, cc = c + dc;
      if (rr < 0 || cc < 0 || rr >= N || cc >= N || !free[rr * N + cc]) continue;
      if (dr && dc && !(free[(r + dr) * N + c] && free[r * N + c + dc])) continue;
      const nd = D[u] + GR * (dr && dc ? Math.SQRT2 : 1);
      if (nd < D[rr * N + cc]) { D[rr * N + cc] = nd; came[rr * N + cc] = u; push(nd + h(rr * N + cc), rr * N + cc); }
    }
  }
  if (!isFinite(D[gi])) return null;
  const path = [];
  for (let u = gi; u !== -1; u = came[u]) path.push([((u % N) + 0.5) * GR, (Math.floor(u / N) + 0.5) * GR]);
  path.reverse();
  path[0] = [s[0], s[1]]; path[path.length - 1] = g.slice();
  return path;
}
function carrot(P, q, L = 1) {
  let bj = 0, bt = 0, bd = Infinity;
  for (let j = 0; j < P.length - 1; j++) {
    const dx = P[j + 1][0] - P[j][0], dy = P[j + 1][1] - P[j][1], L2 = dx * dx + dy * dy || 1e-12;
    const t = Math.min(1, Math.max(0, ((q[0] - P[j][0]) * dx + (q[1] - P[j][1]) * dy) / L2));
    const d = Math.hypot(P[j][0] + t * dx - q[0], P[j][1] + t * dy - q[1]);
    if (d < bd) { bd = d; bj = j; bt = t; }
  }
  let a = [P[bj][0] + bt * (P[bj + 1][0] - P[bj][0]), P[bj][1] + bt * (P[bj + 1][1] - P[bj][1])], left = L;
  for (let k = bj; k < P.length - 1; k++) {
    const seg = Math.hypot(P[k + 1][0] - a[0], P[k + 1][1] - a[1]);
    if (seg >= left) return [a[0] + ((P[k + 1][0] - a[0]) * left) / seg, a[1] + ((P[k + 1][1] - a[1]) * left) / seg];
    left -= seg; a = P[k + 1];
  }
  return P[P.length - 1].slice();
}

// ------------------------------------------------------------------ layout and drawing
const L = {};
function layout(s, plot = false) {
  const top = 58, pad = 14;
  const avail = plot ? Math.min(s.w * 0.58, s.w - 270) : s.w - 2 * pad;
  L.size = Math.max(80, Math.min(avail, s.h - top - pad));
  L.x0 = plot ? pad : (s.w - L.size) / 2;
  L.y0 = top + Math.max(0, (s.h - top - pad - L.size) / 2);
  L.px0 = L.x0 + L.size + 44; L.pw = s.w - L.px0 - pad; L.py0 = L.y0 + 18; L.ph = Math.min(L.size - 40, L.pw * 0.75);
}
const toS = ([x, y]) => [L.x0 + (x / 10) * L.size, L.y0 + (1 - y / 10) * L.size];
const toW = ([sx, sy]) => [((sx - L.x0) / L.size) * 10, (1 - (sy - L.y0) / L.size) * 10];
const k = () => L.size / 10;
function drawField(ctx) {
  ctx.fillStyle = "#fbfbfc"; ctx.fillRect(L.x0, L.y0, L.size, L.size);
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.strokeRect(L.x0, L.y0, L.size, L.size);
}
function drawObs(ctx, obs, col = GREY) {
  ctx.fillStyle = col;
  for (const o of obs) { const [x, y] = toS([o.x, o.y]); ctx.beginPath(); ctx.arc(x, y, Math.max(1.5, o.r * k()), 0, 2 * Math.PI); ctx.fill(); }
}
function drawGoal(ctx, g) {
  const [x, y] = toS(g);
  ctx.fillStyle = RED; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, r = i % 2 ? 5 : 12; ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a)); }
  ctx.closePath(); ctx.fill(); ctx.stroke();
}
function drawLine(ctx, P, col, w = 2, alpha = 1, dash = null) {
  if (!P || P.length < 2) return;
  ctx.strokeStyle = col; ctx.lineWidth = w; ctx.globalAlpha = alpha; if (dash) ctx.setLineDash(dash);
  ctx.beginPath(); P.forEach((p, i) => (i ? ctx.lineTo(...toS(p)) : ctx.moveTo(...toS(p)))); ctx.stroke();
  ctx.setLineDash([]); ctx.globalAlpha = 1;
}
function drawRobot(ctx, p, col = BLUE) {
  const [x, y] = toS(p), r = RADIUS * k();
  ctx.fillStyle = col; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + r * Math.cos(p[2]), y - r * Math.sin(p[2])); ctx.stroke();
}
function drawFan(ctx, dec) {
  if (!dec) return;
  for (const c of dec.C) drawLine(ctx, c.P, c.ok ? "#9fb7e8" : "#f2a7ab", 1, 0.9);
  if (dec.best) drawLine(ctx, dec.best.P, GREEN, 2.5);
}
const statusHtml = (st) => st ? `<b style="color:${st === "goal" ? GREEN : RED}">${st === "goal" ? "arrived" : st}</b>` : (running() ? "driving…" : "paused");

// pointer
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { const p = pos(e); if (p[0] < L.x0 || p[0] > L.x0 + L.size || p[1] < L.y0 || p[1] > L.y0 + L.size) return; ptr.down(p, toW(p)); });
canvas.addEventListener("pointermove", (e) => { if (drag) ptr.move(toW(pos(e))); });
const up = () => { if (drag) { ptr.up(); drag = null; } };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);
function grab(p, w, goal, obs) {
  const gs = toS(goal);
  if (Math.hypot(gs[0] - p[0], gs[1] - p[1]) < 14) return { kind: "goal" };
  for (let i = obs.length - 1; i >= 0; i--) if (Math.hypot(w[0] - obs[i].x, w[1] - obs[i].y) <= obs[i].r + 0.1) return { kind: "obs", i, last: w };
  return null;
}

// ==========================================================================
// Tab 1: Window

const FIELD1 = () => [[2.5, 2.0, 0.5], [4.6, 3.4, 0.6], [3.0, 5.5, 0.5], [6.5, 5.0, 0.7], [5.4, 7.6, 0.5], [7.8, 2.8, 0.5], [8.1, 7.3, 0.4], [1.6, 7.8, 0.4]].map(([x, y, r]) => ({ x, y, r }));
const A = { obs: FIELD1(), g: [9, 9], run: newRun([1, 1, 0]), speed: 1 };
function refresh1() {
  const R = A.run, dec = R.last;
  const nok = dec ? dec.C.filter((c) => c.ok).length : 0;
  panel.querySelector("#st1").innerHTML = statRows([
    ["robot", statusHtml(R.status), `t = ${num(R.t, 1)} s, closest ${isFinite(R.minGap) ? num(R.minGap, 2) + " m" : "–"}`],
    ["velocity", `${num(R.v, 2)} m/s`, `${num(R.w, 2)} rad/s`],
    ["candidates", `${nok} of ${NV * NW}`, "pass the braking check"],
  ]);
}
function play1() {
  startLoop(() => {
    for (let i = 0; i < A.speed; i++) advance(A.run, A.g, A.obs, Wt);
    refresh1(); stage.draw();
    return !A.run.status;
  });
}
function reset1() { stopLoop(); A.run = newRun([1, 1, 0]); A.run.last = choose(A.run.p, 0, 0, A.g, A.obs); refresh1(); stage.draw(); }
function buildTab1() {
  panel.innerHTML = `
    <h2>Velocities, not positions</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Every 0.1 s the robot tries ${NV} × ${NW} velocities inside its <b>dynamic window</b> (the speeds it can reach in 0.1 s), rolls each one out 2 s, drops the ones it couldn't stop in time for (red), and drives the best (green).</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">On the right, the velocity space: the grey box is every velocity the motors allow, the blue square the window reachable from the current one. Red shading marks velocities with no way to stop before an obstacle. The dots are the candidates, coloured by score. Raise α to 1.5: the robot heads straight for the goal, drives up to a post on the way and stalls there. Set β to 0 and it only turns once it must brake.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "α", min: 0, max: 3, step: 0.1, value: Wt.alpha, unit: "", decimals: 1, color: BLUE, onInput: (v) => { Wt.alpha = v; } });
  slider(sl, { label: "β", min: 0, max: 3, step: 0.1, value: Wt.beta, unit: "", decimals: 1, color: RED, onInput: (v) => { Wt.beta = v; } });
  slider(sl, { label: "γ", min: 0, max: 3, step: 0.1, value: Wt.gamma, unit: "", decimals: 1, color: GREEN, onInput: (v) => { Wt.gamma = v; } });
  const b = panel.querySelector("#b1");
  button(b, "Play", () => { if (A.run.status) reset1(); play1(); }, { primary: true });
  button(b, "Pause", () => { stopLoop(); refresh1(); });
  button(b, "Step", () => { stopLoop(); advance(A.run, A.g, A.obs, Wt); refresh1(); stage.draw(); });
  button(b, "Reset", reset1);
  caption.innerHTML = `<b>Window</b>: rollouts that pass the braking check (<span style="color:${BLUE}">blue</span>), fail it (<span style="color:${RED}">red</span>), chosen (<span style="color:${GREEN}">green</span>).`;
  hint.textContent = "Drag the goal or a post";
  ptr = {
    down(p, w) { drag = grab(p, w, A.g, A.obs); },
    move(w) {
      if (drag.kind === "goal") A.g = w; else { A.obs[drag.i].x += w[0] - drag.last[0]; A.obs[drag.i].y += w[1] - drag.last[1]; drag.last = w; }
      A.run.last = choose(A.run.p, A.run.v, A.run.w, A.g, A.obs); stage.draw();
    },
    up() { if (A.run.status) A.run.status = null; refresh1(); },
  };
  reset1();
}
function draw1(s) {
  layout(s, true);
  const { ctx } = s;
  drawField(ctx);
  drawObs(ctx, A.obs);
  drawLine(ctx, A.run.trail, BLUE, 1.8, 0.6);
  drawFan(ctx, A.run.last);
  drawGoal(ctx, A.g);
  drawRobot(ctx, A.run.p);
  // velocity space: w along x (left = turn right... we keep w increasing to the left, as seen from the robot), v up
  const x0 = L.px0, y0 = L.py0, w = L.pw, h = L.ph;
  if (w < 140) return;
  const X = (om) => x0 + ((LIM.w_max - om) / (2 * LIM.w_max)) * w, Y = (v) => y0 + h - (v / LIM.v_max) * h;
  ctx.fillStyle = "#f4f5f7"; ctx.fillRect(x0, y0, w, h); ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(x0, y0, w, h);
  // inadmissible region over the whole velocity space
  const nx = 32, ny = 16, cw = w / nx, ch = h / ny;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const om = LIM.w_max - ((i + 0.5) / nx) * 2 * LIM.w_max, v = ((j + 0.5) / ny) * LIM.v_max;
    const c = evaluate(A.run.p, v, om, A.g, A.obs, Wt, false);
    if (!c.ok) { ctx.fillStyle = "rgba(209,36,47,.22)"; ctx.fillRect(x0 + i * cw, y0 + h - (j + 1) * ch, cw + 0.5, ch + 0.5); }
  }
  const [vl, vh, wl, wh] = windowOf(A.run.v, A.run.w);
  ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.strokeRect(X(wh), Y(vh), X(wl) - X(wh), Y(vl) - Y(vh));
  const dec = A.run.last;
  if (dec) {
    const oks = dec.C.filter((c) => c.ok), lo = Math.min(...oks.map((c) => c.G)), hi = Math.max(...oks.map((c) => c.G));
    for (const c of dec.C) {
      const cx = X(c.w), cy = Y(c.v);
      if (!c.ok) { ctx.strokeStyle = RED; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(cx - 2.5, cy - 2.5); ctx.lineTo(cx + 2.5, cy + 2.5); ctx.moveTo(cx + 2.5, cy - 2.5); ctx.lineTo(cx - 2.5, cy + 2.5); ctx.stroke(); continue; }
      const t = hi > lo ? (c.G - lo) / (hi - lo) : 1;
      ctx.fillStyle = `rgb(${Math.round(220 - 180 * t)},${Math.round(225 - 90 * t)},${Math.round(235 - 20 * t)})`;
      ctx.beginPath(); ctx.arc(cx, cy, 2.6, 0, 2 * Math.PI); ctx.fill();
    }
    if (dec.best) { ctx.fillStyle = GREEN; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(X(dec.best.w), Y(dec.best.v), 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
  }
  ctx.strokeStyle = INK; ctx.lineWidth = 1.5; const cx = X(A.run.w), cy = Y(A.run.v);
  ctx.beginPath(); ctx.moveTo(cx - 5, cy); ctx.lineTo(cx + 5, cy); ctx.moveTo(cx, cy - 5); ctx.lineTo(cx, cy + 5); ctx.stroke();
  ctx.fillStyle = "#4a525c"; ctx.font = "600 12px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText("velocity space", x0, y0 - 8);
  ctx.font = "11px system-ui"; ctx.fillStyle = "#6e7781"; ctx.textBaseline = "top"; ctx.textAlign = "center";
  ctx.fillText("ω: turn left  ←  0  →  turn right", x0 + w / 2, y0 + h + 4);
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  ctx.fillText(`${LIM.v_max} m/s`, x0 - 4, y0 + 6); ctx.fillText("v = 0", x0 - 4, y0 + h - 6);
}

// ==========================================================================
// Tab 2: Deadlock

const wallDiscs = (x0, y0, x1, y1) => { const n = Math.max(2, Math.round(Math.hypot(x1 - x0, y1 - y0) / 0.1) + 1), out = []; for (let i = 0; i < n; i++) out.push({ x: x0 + ((x1 - x0) * i) / (n - 1), y: y0 + ((y1 - y0) * i) / (n - 1), r: 0.05 }); return out; };
const DPRE = {
  cup: () => [...wallDiscs(6, 3.5, 6, 6.5), ...wallDiscs(4, 3.5, 6, 3.5), ...wallDiscs(4, 6.5, 6, 6.5)],
  room: () => [...wallDiscs(5, 3.5, 5, 6.5), ...wallDiscs(5, 3.5, 8, 3.5), ...wallDiscs(5, 6.5, 8, 6.5), ...wallDiscs(8, 3.5, 8, 4.2), ...wallDiscs(8, 5.8, 8, 6.5)],
};
const DGOAL = { cup: [9, 5], room: [6.5, 5] };
const B = { pre: "cup", obs: DPRE.cup(), g: [9, 5], guided: 0, run: null, path: null, speed: 2 };
function refresh2() {
  const R = B.run;
  panel.querySelector("#st2").innerHTML = statRows([
    ["robot", statusHtml(R.status), `t = ${num(R.t, 1)} s`],
    ["velocity", `${num(R.v, 2)} m/s`, `${num(R.w, 2)} rad/s`],
    ["global path", B.guided ? (B.path ? `A*: ${B.path.length} cells` : `<b style="color:${RED}">none</b>`) : "off", B.guided ? "a carrot 1 m ahead on it" : "heading towards the goal itself"],
  ]);
}
function reset2() {
  stopLoop();
  B.run = newRun([1, 5, 0]);
  B.path = B.guided ? astar(B.obs, [1, 5], B.g) : null;
  refresh2(); stage.draw();
  startLoop(() => {
    for (let i = 0; i < B.speed; i++) advance(B.run, B.g, B.obs, Wt, false, null, B.path ? carrot(B.path, B.run.p) : null);
    refresh2(); stage.draw();
    return !B.run.status;
  });
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Deadlocks</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">DWA looks 2 s ahead and wants to face the goal. Inside a cup, or against the back wall of a room whose door is on the far side, every turn lowers its heading score and every forward speed fails the braking check, so standing still scores best.</p>
    <div class="btn-row" id="w2"></div>
    <div class="btn-row" id="m2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Switch on <b>Follow an A* path</b>: a global planner (Lesson 11.2) finds a route on a 10 cm grid, and DWA heads for a point 1 m ahead on it instead of the goal. DWA keeps doing what it is good at: respecting the robot's dynamics and reacting to what is near.</p>`;
  const names = ["cup", "room"];
  segmented(panel.querySelector("#w2"), ["Cup", "Room"], names.indexOf(B.pre), (i) => { B.pre = names[i]; B.obs = DPRE[names[i]](); B.g = DGOAL[names[i]].slice(); reset2(); });
  segmented(panel.querySelector("#m2"), ["DWA alone", "Follow an A* path"], B.guided, (i) => { B.guided = i; reset2(); });
  button(panel.querySelector("#b2"), "Restart", reset2, { primary: true });
  caption.innerHTML = `<b>Deadlock</b>: the robot's path in <span style="color:${BLUE}">blue</span>, the A* path dotted, its carrot in <span style="color:${ORANGE}">orange</span>.`;
  hint.textContent = "Drag the goal";
  ptr = {
    down(p, w) { const gs = toS(B.g); if (Math.hypot(gs[0] - p[0], gs[1] - p[1]) < 14) drag = { kind: "goal" }; },
    move(w) { B.g = w; stage.draw(); },
    up() { reset2(); },
  };
  reset2();
}
function draw2(s) {
  layout(s);
  const { ctx } = s;
  drawField(ctx);
  drawObs(ctx, B.obs);
  if (B.path) drawLine(ctx, B.path, INK, 1.2, 0.7, [3, 4]);
  drawLine(ctx, B.run.trail, BLUE, 2);
  drawFan(ctx, B.run.last);
  if (B.path) { const [x, y] = toS(carrot(B.path, B.run.p)); ctx.fillStyle = ORANGE; ctx.beginPath(); ctx.arc(x, y, 5, 0, 2 * Math.PI); ctx.fill(); }
  drawGoal(ctx, B.g);
  drawRobot(ctx, B.run.p, B.run.status === "stuck" ? RED : BLUE);
}

// ==========================================================================
// Tab 3: Crowd

const Cw = { predict: 1, seed: 1, people: [], run: null, hits: 0 };
function makeCrowd() {
  const rnd = rngFrom(Cw.seed * 2654435761);
  Cw.people = [];
  for (let i = 0; i < 6; i++) {
    const sp = 0.4 + 0.4 * rnd();
    Cw.people.push({ x: 2.5 + 5 * rnd(), y: 10 * rnd(), r: 0.3, vx: 0, vy: rnd() < 0.5 ? sp : -sp });
  }
}
function moveCrowd() {
  for (const p of Cw.people) { p.y += p.vy * DT; if (p.y > 10.5) p.y = -0.5; if (p.y < -0.5) p.y = 10.5; }
}
function refresh3() {
  const R = Cw.run;
  panel.querySelector("#st3").innerHTML = statRows([
    ["robot", statusHtml(R.status), `t = ${num(R.t, 1)} s`],
    ["closest", isFinite(R.minGap) ? `${num(R.minGap, 2)} m` : "–", "gap to any person"],
    ["velocity", `${num(R.v, 2)} m/s`, `${num(R.w, 2)} rad/s`],
  ]);
}
function reset3() {
  stopLoop();
  makeCrowd();
  Cw.run = newRun([1, 5, 0]);
  refresh3(); stage.draw();
  startLoop(() => {
    advance(Cw.run, [9, 5], Cw.people, Wt, !!Cw.predict, moveCrowd);
    refresh3(); stage.draw();
    return !Cw.run.status;
  });
}
function buildTab3() {
  panel.innerHTML = `
    <h2>People crossing</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Six people walk up and down across the robot's way. In each 2 s rollout DWA either treats them as frozen where they are now, or moves them along at their current velocity.</p>
    <div class="btn-row" id="m3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">With frozen people, an arc that passes just behind someone now passes right through them two seconds later. Predicted, the rollouts see the person arrive (faint circles: where each will be in 1 and 2 s). Try several crowds with each setting.</p>`;
  segmented(panel.querySelector("#m3"), ["Frozen", "Predicted"], Cw.predict, (i) => { Cw.predict = i; reset3(); });
  const b = panel.querySelector("#b3");
  button(b, "Same crowd again", reset3, { primary: true });
  button(b, "New crowd", () => { Cw.seed++; reset3(); });
  caption.innerHTML = `<b>Crowd</b>: people in <span style="color:${ORANGE}">orange</span>${""}; the robot heads from (1, 5) to (9, 5).`;
  hint.textContent = "";
  ptr = { down() {}, move() {}, up() {} };
  reset3();
}
function draw3(s) {
  layout(s);
  const { ctx } = s;
  drawField(ctx);
  if (Cw.predict) for (const t of [1, 2]) drawObs(ctx, Cw.people.map((p) => ({ x: p.x + p.vx * t, y: p.y + p.vy * t, r: p.r })), `rgba(217,130,43,${t === 1 ? 0.22 : 0.12})`);
  drawObs(ctx, Cw.people, ORANGE);
  drawLine(ctx, Cw.run.trail, BLUE, 2);
  drawFan(ctx, Cw.run.last);
  drawGoal(ctx, [9, 5]);
  drawRobot(ctx, Cw.run.p, Cw.run.status === "collision" ? RED : BLUE);
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Window", "Deadlock", "Crowd"], (i) => {
  stopLoop();
  drag = null;
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#deadlock": 1, "#crowd": 2 }[location.hash] ?? 0);
reportHeight();
