// Loop Lab: Lesson 0.1
//   Tab 1  "Loop"           the sense-plan-act loop on a robot driving a tour: rate, latency, noise, gain, open loop
//   Tab 2  "React or plan"  a potential-field robot and a grid planner around a U-shaped obstacle; click to move the goal
//   Tab 3  "Course map"     every module, what it needs first and what it leads to; click one for its lessons

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#8250df", INK = "#1b1f24", GREY = "#9aa2ad";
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
// The lesson's functions

function wrap(a) { a = (a + Math.PI) % (2 * Math.PI); if (a <= 0) a += 2 * Math.PI; return a - Math.PI; }
const step = (p, v, w, dt) => [p[0] + v * dt * Math.cos(p[2]), p[1] + v * dt * Math.sin(p[2]), p[2] + w * dt];
function goToGoal(p, g, kv, kw, vmax) { const dx = g[0] - p[0], dy = g[1] - p[1], e = wrap(Math.atan2(dy, dx) - p[2]); return [Math.min(vmax, kv * Math.hypot(dx, dy)) * Math.max(0, Math.cos(e)), kw * e]; }
const reached = (p, g, tol) => Math.hypot(g[0] - p[0], g[1] - p[1]) <= tol;
function openLoopPlan(p, g, v, w, dt) {
  const e = wrap(Math.atan2(g[1] - p[1], g[0] - p[0]) - p[2]), nt = Math.round(Math.abs(e) / (w * dt)), nd = Math.round(Math.hypot(g[0] - p[0], g[1] - p[1]) / (v * dt));
  return [...Array(nt).fill([0, Math.sign(e) * w]), ...Array(nd).fill([v, 0])];
}
const DT = 0.05;

// ==========================================================================
// Tab 1: the loop

const TOUR = [[4, 1], [4, 3], [1, 3], [1, 1]], START = [1, 1, 0];
const S1 = { closed: 1, rate: 10, latency: 0, noise: 0.03, kw: 3, bias: 0.03, seed: 1, sim: null, speed: 1 };
function newTour() {
  const r = rng(S1.seed * 977 + 5);
  const s = { r, truth: START.slice(), est: START.slice(), q: [], meas: [], wp: 0, t: 0, k: 0, trail: [START.slice(0, 2)], estTrail: [START.slice(0, 2)], cmds: [], flash: { sense: 0, plan: 0, act: 0 }, arrive: [], done: false, plan: null, model: START.slice() };
  if (!S1.closed) { s.plan = []; let m = START.slice(); for (const g of TOUR) { const c = openLoopPlan(m, g, 0.5, 1.0, DT); c.forEach(([v, w]) => { m = step(m, v, w, DT); }); s.plan.push(...c.map((x, i) => [...x, i === c.length - 1 ? 1 : 0])); } }
  return s;
}
function act(s, v, w) {
  const vt = v * (1 + 0.05 * s.r.n()), wt = w * (1 + 0.05 * s.r.n()) + (Math.abs(v) > 1e-9 || Math.abs(w) > 1e-9 ? S1.bias : 0);
  s.truth = step(s.truth, vt, wt, DT);
  s.flash.act = 0.15;
  s.trail.push(s.truth.slice(0, 2));
}
function step1(s) {
  if (s.done) return;
  if (!S1.closed) {
    const c = s.plan[s.k];
    if (!c) { s.done = true; return; }
    s.flash.plan = 0.05;
    act(s, c[0], c[1]); s.model = step(s.model, c[0], c[1], DT); s.est = s.model; s.estTrail.push(s.est.slice(0, 2));
    if (c[2]) { s.arrive.push(Math.hypot(s.truth[0] - TOUR[s.wp][0], s.truth[1] - TOUR[s.wp][1])); s.wp++; }
    s.t += DT; s.k++; s.cmds.push(c[1]);
    if (s.k >= s.plan.length) s.done = true;
    return;
  }
  const every = Math.max(1, Math.round(1 / (S1.rate * DT)));
  if (s.k % every === 0) {
    const z = [s.truth[0] + S1.noise * s.r.n(), s.truth[1] + S1.noise * s.r.n(), s.truth[2] + (2 / 3) * S1.noise * s.r.n()];
    s.q.push([s.t + S1.latency, z]); s.flash.sense = 0.2;
  }
  while (s.q.length && s.q[0][0] <= s.t + 1e-9) { const z = s.q.shift()[1]; s.est = z; s.meas.push(z.slice(0, 2)); if (s.meas.length > 60) s.meas.shift(); }
  if (reached(s.est, TOUR[s.wp], 0.08)) { s.arrive.push(Math.hypot(s.truth[0] - TOUR[s.wp][0], s.truth[1] - TOUR[s.wp][1])); s.wp++; if (s.wp >= TOUR.length) { s.done = true; return; } }
  let [v, w] = goToGoal(s.est, TOUR[s.wp], 1, S1.kw, 0.5);
  w = Math.max(-2.5, Math.min(2.5, w));
  s.flash.plan = 0.1;
  act(s, v, w);
  s.est = step(s.est, v, w, DT); s.estTrail.push(s.est.slice(0, 2));
  s.cmds.push(w); s.t += DT; s.k++;
  if (s.t > 120) s.done = true;
}
function crossTrack(p) {
  const path = [START.slice(0, 2), ...TOUR]; let b = Infinity;
  for (let k = 0; k + 1 < path.length; k++) { const [ax, ay] = path[k], [bx, by] = path[k + 1], ex = bx - ax, ey = by - ay, t = Math.max(0, Math.min(1, ((p[0] - ax) * ex + (p[1] - ay) * ey) / (ex * ex + ey * ey))); b = Math.min(b, Math.hypot(ax + t * ex - p[0], ay + t * ey - p[1])); }
  return b;
}
function refresh1() {
  const st = panel.querySelector("#st1"), s = S1.sim; if (!st || !s) return;
  let wig = 0; for (let i = 1; i < s.cmds.length; i++) wig += Math.abs(s.cmds[i] - s.cmds[i - 1]);
  const ct = s.trail.length ? s.trail.filter((_, i) => i % 4 === 0).reduce((a, p) => a + crossTrack(p), 0) / Math.ceil(s.trail.length / 4) : 0;
  st.innerHTML = stats([
    ["time", `${num(s.t, 1)} s`, s.done ? (s.wp >= TOUR.length ? "tour done" : "gave up") : `to corner ${s.wp + 1} of 4`],
    ["corner errors", s.arrive.length ? s.arrive.map((e) => `${num(100 * e, 0)}`).join(", ") + " cm" : "–", "true distance at each 'arrival'"],
    ["off the path", `${num(100 * ct, 1)} cm`, "mean distance from the dashed tour"],
    ["wiggle", `${num(wig / Math.max(s.t, 1e-9), 2)}`, "turning-command jumps per second"],
  ]);
}
function reset1() { stopLoop(); S1.sim = newTour(); refresh1(); stage.draw(); let acc = 0; startLoop((dt) => { const s = S1.sim; acc += dt * S1.speed; for (const k in s.flash) s.flash[k] = Math.max(0, s.flash[k] - dt); while (acc >= DT && !s.done) { step1(s); acc -= DT; } refresh1(); return !s.done || Object.values(s.flash).some((v) => v > 0); }); }
function buildTab1() {
  panel.innerHTML = `
    <h2>The loop</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot drives the dashed tour. Its turning is biased and its wheels slip, so the model is never quite right. The boxes light up as each part of the loop runs.</p>
    <div class="btn-row" id="k1"></div>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note"><b>Open loop</b>: every command is worked out from the model first and played back blind. <b>Closed loop</b>: sense, estimate (dead reckoning between measurements), steer. Try a <b>latency</b> of 0.6 s, then 1 s; a <b>gain</b> of 30 with noise 0.08; a <b>rate</b> of 0.2 Hz.</p>`;
  segmented(panel.querySelector("#k1"), ["Open loop", "Closed loop"], S1.closed, (i) => { S1.closed = i; reset1(); });
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "rate", min: 0.2, max: 20, step: 0.2, value: S1.rate, unit: " Hz", decimals: 1, onInput: (v) => { S1.rate = v; } });
  slider(sl, { label: "latency", min: 0, max: 1.2, step: 0.05, value: S1.latency, unit: " s", decimals: 2, onInput: (v) => { S1.latency = v; } });
  slider(sl, { label: "noise", min: 0, max: 0.1, step: 0.005, value: S1.noise, unit: " m", decimals: 3, onInput: (v) => { S1.noise = v; } });
  slider(sl, { label: "gain", min: 0.5, max: 30, step: 0.5, value: S1.kw, decimals: 1, onInput: (v) => { S1.kw = v; } });
  slider(sl, { label: "bias", min: 0, max: 0.1, step: 0.005, value: S1.bias, unit: " rad/s", decimals: 3, onInput: (v) => { S1.bias = v; } });
  slider(sl, { label: "speed", min: 1, max: 8, step: 1, value: S1.speed, unit: "×", decimals: 0, onInput: (v) => { S1.speed = v; } });
  button(panel.querySelector("#b1"), "Run again", () => { S1.seed++; reset1(); }, { primary: true });
  caption.innerHTML = `<b>Loop</b>: the true robot (black) and where it thinks it is (<span style="color:${BLUE}">blue</span>); <span style="color:${ORANGE}">orange</span> dots are measurements as they arrive.`;
  hint.textContent = "Change the loop, then Run again";
  ptr = { down() {} };
  reset1();
}
function draw1(s) {
  const sim = S1.sim; if (!sim) return;
  const ctx = s.ctx, top = 100, k = Math.min((s.w * 0.68 - 30) / 5, (s.h - top - 20) / 4), ox = 20, oy = top + 4 * k;
  const P = (x, y) => [ox + x * k, oy - y * k];
  ctx.strokeStyle = "rgba(0,0,0,.2)"; ctx.lineWidth = 1; ctx.strokeRect(ox, top, 5 * k, 4 * k);
  ctx.setLineDash([5, 4]); ctx.strokeStyle = GREY; ctx.beginPath(); [START, ...TOUR].forEach((p, i) => (i ? ctx.lineTo(...P(p[0], p[1])) : ctx.moveTo(...P(p[0], p[1])))); ctx.stroke(); ctx.setLineDash([]);
  TOUR.forEach((p, i) => { const c = P(...p); ctx.fillStyle = i < sim.wp ? GREEN : INK; ctx.beginPath(); ctx.arc(c[0], c[1], 5, 0, 7); ctx.fill(); });
  const line = (pts, col, w, dash) => { if (pts.length < 2) return; ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...P(...p)) : ctx.moveTo(...P(...p)))); ctx.stroke(); ctx.setLineDash([]); };
  line(sim.estTrail, BLUE, 1.3, [4, 3]);
  line(sim.trail, INK, 2);
  ctx.fillStyle = ORANGE; for (const m of sim.meas) { const c = P(...m); ctx.beginPath(); ctx.arc(c[0], c[1], 2.5, 0, 7); ctx.fill(); }
  for (const [p, col] of [[sim.est, BLUE], [sim.truth, INK]]) { const c = P(p[0], p[1]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(c[0], c[1], 0.15 * k, 0, 7); ctx.stroke(); ctx.beginPath(); ctx.moveTo(...c); ctx.lineTo(c[0] + 0.25 * k * Math.cos(p[2]), c[1] - 0.25 * k * Math.sin(p[2])); ctx.stroke(); }
  // the loop diagram
  const bx = ox + 5 * k + 30, bw = Math.min(170, s.w - bx - 20), cx = bx + bw / 2;
  const boxes = [["SENSE", "measure the pose", sim.flash.sense, S1.closed], ["PLAN", "steer for the corner", sim.flash.plan, 1], ["ACT", "drive the wheels", sim.flash.act, 1]];
  ctx.font = "bold 13px system-ui";
  boxes.forEach(([name, sub, f, on], i) => {
    const y = top + 20 + i * 80;
    ctx.fillStyle = !on ? "#eef0f3" : f > 0 ? ["#fde7c9", "#dbe6fb", "#d6f0e5"][i] : "#fff"; ctx.strokeStyle = on ? [ORANGE, BLUE, GREEN][i] : GREY; ctx.lineWidth = f > 0 ? 3 : 1.5;
    ctx.beginPath(); ctx.roundRect(bx, y, bw, 48, 8); ctx.fill(); ctx.stroke();
    ctx.fillStyle = on ? INK : GREY; ctx.textAlign = "center"; ctx.fillText(name, cx, y + 20); ctx.font = "11px system-ui"; ctx.fillText(on ? sub : "off: open loop", cx, y + 37); ctx.font = "bold 13px system-ui"; ctx.textAlign = "left";
    if (i < 2) { ctx.strokeStyle = GREY; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(cx, y + 50); ctx.lineTo(cx, y + 78); ctx.stroke(); ctx.beginPath(); ctx.moveTo(cx - 5, y + 72); ctx.lineTo(cx, y + 78); ctx.lineTo(cx + 5, y + 72); ctx.stroke(); }
  });
  ctx.strokeStyle = S1.closed ? GREY : "#d7dbe0"; ctx.setLineDash(S1.closed ? [] : [4, 4]); ctx.beginPath(); ctx.moveTo(bx + bw, top + 204); ctx.lineTo(bx + bw + 14, top + 204); ctx.lineTo(bx + bw + 14, top + 44); ctx.lineTo(bx + bw, top + 44); ctx.stroke(); ctx.setLineDash([]);
  ctx.font = "11px system-ui"; ctx.fillStyle = GREY; ctx.fillText("the world changes", bx, top + 274);
}

// ==========================================================================
// Tab 2: react or plan

const CUP = [[[3.0, 1.0], [3.8, 1.0]], [[3.8, 1.0], [3.8, 3.0]], [[3.8, 3.0], [3.0, 3.0]]], ROOM = [[[0, 0], [6, 0]], [[6, 0], [6, 4]], [[6, 4], [0, 4]], [[0, 4], [0, 0]]];
const OBST = [];
for (const [a, b] of [...CUP, ...ROOM]) { const n = Math.floor(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05) + 1; for (let k = 0; k <= n; k++) OBST.push([a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]); }
const S2 = { goal: [5.2, 2.0], start: [1.0, 2.0, 0], react: null, plan: null };
function plan2() {
  const res = 0.1, W = 60, H = 40, blocked = new Uint8Array(W * H);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const x = (i + 0.5) * res, y = (j + 0.5) * res; for (const o of OBST) if (Math.hypot(x - o[0], y - o[1]) < 0.3) { blocked[j * W + i] = 1; break; } }
  const s = [Math.floor(S2.start[0] / res), Math.floor(S2.start[1] / res)], g = [Math.floor(S2.goal[0] / res), Math.floor(S2.goal[1] / res)];
  if (blocked[g[1] * W + g[0]]) return { wps: null, blocked, expanded: [] };
  const prev = new Map([[s[1] * W + s[0], -1]]), q = [s[1] * W + s[0]], gi = g[1] * W + g[0];
  for (let h = 0; h < q.length; h++) { const u = q[h]; if (u === gi) break; const ux = u % W, uy = (u / W) | 0; for (const [v, ok] of [[u + 1, ux + 1 < W], [u - 1, ux > 0], [u + W, uy + 1 < H], [u - W, uy > 0]]) if (ok && !blocked[v] && !prev.has(v)) { prev.set(v, u); q.push(v); } }
  if (!prev.has(gi)) return { wps: null, blocked, expanded: q };
  const cells = []; for (let u = gi; u !== -1; u = prev.get(u)) cells.push([u % W, (u / W) | 0]); cells.reverse();
  const corners = [cells[0]]; for (let k = 1; k + 1 < cells.length; k++) { const d1 = [cells[k][0] - cells[k - 1][0], cells[k][1] - cells[k - 1][1]], d2 = [cells[k + 1][0] - cells[k][0], cells[k + 1][1] - cells[k][1]]; if (d1[0] !== d2[0] || d1[1] !== d2[1]) corners.push(cells[k]); } corners.push(cells[cells.length - 1]);
  const wps = corners.slice(1).map((c) => [(c[0] + 0.5) * res, (c[1] + 0.5) * res]); wps[wps.length - 1] = S2.goal.slice();
  return { wps, blocked, expanded: q, cells: cells.length };
}
function reset2() {
  stopLoop();
  const pl = plan2();
  S2.react = { p: S2.start.slice(), trail: [S2.start.slice(0, 2)], t: 0, done: false, stuck: false };
  S2.plan = { p: S2.start.slice(), trail: [S2.start.slice(0, 2)], t: 0, done: false, k: 0, ...pl };
  refresh2(); stage.draw();
  let acc = 0;
  startLoop((dt) => {
    acc += dt * 2;
    while (acc >= DT) {
      acc -= DT;
      const r = S2.react;
      if (!r.done && r.t < 60) {
        const g = [S2.goal[0] - r.p[0], S2.goal[1] - r.p[1]], gn = Math.hypot(...g); let F = [g[0] / gn, g[1] / gn];
        for (const o of OBST) { const dx = o[0] - r.p[0], dy = o[1] - r.p[1], d = Math.hypot(dx, dy); if (d < 0.7) { const w = (0.05 * (1 / d - 1 / 0.7)) / (d * d); F[0] -= (w * dx) / d; F[1] -= (w * dy) / d; } }
        const [v, w] = goToGoal(r.p, [r.p[0] + F[0], r.p[1] + F[1]], 1, 3, 0.5);
        r.p = step(r.p, v, Math.max(-2.5, Math.min(2.5, w)), DT); r.trail.push(r.p.slice(0, 2)); r.t += DT;
        if (reached(r.p, S2.goal, 0.1)) r.done = true;
      }
      const p = S2.plan;
      if (p.wps && !p.done && p.t < 60) {
        if (reached(p.p, p.wps[p.k], p.k < p.wps.length - 1 ? 0.12 : 0.1)) { p.k++; if (p.k >= p.wps.length) p.done = true; }
        if (!p.done) { const [v, w] = goToGoal(p.p, p.wps[p.k], 1, 3, 0.5); p.p = step(p.p, v, Math.max(-2.5, Math.min(2.5, w)), DT); p.trail.push(p.p.slice(0, 2)); p.t += DT; }
      }
    }
    refresh2();
    return !((S2.react.done || S2.react.t >= 60) && (S2.plan.done || !S2.plan.wps || S2.plan.t >= 60));
  });
}
function refresh2() {
  const st = panel.querySelector("#st2"); if (!st || !S2.react) return;
  const len = (tr) => tr.reduce((a, p, i) => (i ? a + Math.hypot(p[0] - tr[i - 1][0], p[1] - tr[i - 1][1]) : 0), 0);
  const r = S2.react, p = S2.plan;
  st.innerHTML = stats([
    ["react", r.done ? `reached in ${num(r.t, 1)} s` : r.t >= 60 ? "gave up at 60 s" : `${num(r.t, 1)} s`, `${num(len(r.trail), 2)} m driven`],
    ["plan", !p.wps ? "no path" : p.done ? `reached in ${num(p.t, 1)} s` : `${num(p.t, 1)} s`, p.wps ? `${p.cells} cells searched into ${p.wps.length} corners` : "the goal is blocked or walled in"],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>React or plan</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Two robots start on the left. <span style="color:${RED}">Red</span> reacts: a pull towards the goal plus a push from anything within 0.7 m. <span style="color:${BLUE}">Blue</span> plans: it searches a grid of the room first (shaded: too close to a wall for the robot), then drives the plan's corners. <b>Click</b> to move the goal.</p>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Put the goal behind the U, then in front of it: reacting is all you need when nothing is in the way. Inside the U the pull and the push cancel out, and the reactive robot has no way of knowing that going back out leads anywhere.</p>`;
  button(panel.querySelector("#b2"), "Run again", reset2, { primary: true });
  caption.innerHTML = `<b>React or plan</b>: the walls (black), the goal (green star), the planner's corners (blue dots).`;
  hint.textContent = "Click to move the goal";
  ptr = { down(p) { if (!L2.k) return; const x = (p[0] - L2.ox) / L2.k, y = (L2.oy - p[1]) / L2.k; if (x > 0.2 && x < 5.8 && y > 0.2 && y < 3.8) { S2.goal = [x, y]; reset2(); } } };
  reset2();
}
const L2 = {};
function draw2(s) {
  if (!S2.react) return;
  const ctx = s.ctx, top = 100, k = Math.min((s.w - 40) / 6, (s.h - top - 20) / 4), ox = (s.w - 6 * k) / 2, oy = top + 4 * k;
  Object.assign(L2, { k, ox, oy });
  const P = (x, y) => [ox + x * k, oy - y * k], p = S2.plan;
  ctx.fillStyle = "rgba(209,36,47,.07)";
  for (let j = 0; j < 40; j++) for (let i = 0; i < 60; i++) if (p.blocked[j * 60 + i]) { const c = P(i * 0.1, (j + 1) * 0.1); ctx.fillRect(c[0], c[1], 0.1 * k + 0.5, 0.1 * k + 0.5); }
  ctx.strokeStyle = INK; ctx.lineWidth = 4; for (const [a, b] of [...CUP, ...ROOM]) { ctx.beginPath(); ctx.moveTo(...P(...a)); ctx.lineTo(...P(...b)); ctx.stroke(); }
  const line = (tr, col) => { ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath(); tr.forEach((q, i) => (i ? ctx.lineTo(...P(...q)) : ctx.moveTo(...P(...q)))); ctx.stroke(); };
  line(S2.react.trail, RED); line(p.trail, BLUE);
  if (p.wps) { ctx.fillStyle = BLUE; for (const w of p.wps) { const c = P(...w); ctx.beginPath(); ctx.arc(c[0], c[1], 3.5, 0, 7); ctx.fill(); } }
  const g = P(...S2.goal); ctx.fillStyle = GREEN; ctx.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? 4 : 10; ctx.lineTo(g[0] + rr * Math.cos(a), g[1] + rr * Math.sin(a)); } ctx.fill();
  for (const [q, col] of [[S2.react.p, RED], [p.p, BLUE]]) { const c = P(q[0], q[1]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(c[0], c[1], 0.15 * k, 0, 7); ctx.stroke(); }
}

// ==========================================================================
// Tab 3: the course map

const NEEDS = { 1: [0], 2: [1], 3: [2], 4: [2, 3], 5: [4], 6: [5], 7: [3], 8: [1], 9: [8], 10: [9], 11: [8, 10], 12: [1, 9], 13: [6, 11], 14: [1, 8, 9], 15: [3, 7, 10, 11, 12, 14] };
const ROLE = { 0: "start", 1: "language", 2: "act", 3: "act", 4: "act", 5: "act", 6: "act", 7: "plan", 8: "act", 9: "sense", 10: "sense", 11: "plan", 12: "sense", 13: "plan", 14: "system", 15: "system" };
const ROLE_COL = { start: GREY, language: PURPLE, act: GREEN, plan: BLUE, sense: ORANGE, system: INK };
const POS = { 0: [0.06, 0.5], 1: [0.2, 0.5], 2: [0.35, 0.2], 3: [0.5, 0.2], 4: [0.65, 0.12], 5: [0.65, 0.3], 6: [0.8, 0.3], 7: [0.65, 0.46], 8: [0.35, 0.72], 9: [0.5, 0.72], 10: [0.65, 0.72], 11: [0.8, 0.6], 12: [0.65, 0.9], 13: [0.94, 0.4], 14: [0.8, 0.86], 15: [0.94, 0.72] };
const S3 = { course: null, sel: 15 };
const ancestors = (m, acc = new Set()) => { for (const p of NEEDS[m] || []) if (!acc.has(p)) { acc.add(p); ancestors(p, acc); } return acc; };
const children = (m) => Object.keys(NEEDS).map(Number).filter((c) => NEEDS[c].includes(m));
function refresh3() {
  const st = panel.querySelector("#st3"); if (!st) return;
  const mod = S3.course?.parts.flatMap((p) => p.modules).find((m) => +m.id === S3.sel);
  if (!mod) { st.innerHTML = "<p>Loading the course…</p>"; return; }
  const need = [...ancestors(S3.sel)].sort((a, b) => a - b), next = children(S3.sel);
  st.innerHTML = `<h3 style="margin:.3rem 0">${mod.id} ${mod.title}</h3>
    <p style="font-size:.8rem;margin:.2rem 0">Part of the loop: <b style="color:${ROLE_COL[ROLE[S3.sel]]}">${ROLE[S3.sel]}</b>. Needs first: ${need.length ? need.join(", ") : "nothing"}. Leads to: ${next.length ? next.join(", ") : "–"}.</p>
    <ul style="font-size:.82rem;padding-left:1.1rem;margin:.3rem 0">${mod.lessons.map((l) => `<li>${l.path ? `<a href="../../../${l.path}" target="_top">${l.id} ${l.title}</a>` : `${l.id} ${l.title} <span style="color:var(--ink-2)">(planned)</span>`}</li>`).join("")}</ul>`;
}
function buildTab3() {
  panel.innerHTML = `
    <h2>A map of the course</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem"><b>Click a module</b>. Everything it needs first is highlighted, and its lessons are listed here with links.</p>
    <div id="st3"></div>
    <p class="note">Colours show the part of the loop each module serves: <span style="color:${GREEN}">act</span>, <span style="color:${ORANGE}">sense</span>, <span style="color:${BLUE}">plan</span>, <span style="color:${PURPLE}">the language of frames</span>, and <b>systems</b> that run the whole loop. Two tracks: manipulators along the top, mobile robots along the bottom; they meet at the capstone.</p>`;
  caption.innerHTML = `<b>Course map</b>: an arrow from A to B means B builds on A.`;
  hint.textContent = "Click a module";
  ptr = { down(p) { for (const [m, q] of Object.entries(POS)) { const c = L3.P(q); if (Math.abs(p[0] - c[0]) < L3.bw / 2 && Math.abs(p[1] - c[1]) < 16) { S3.sel = +m; refresh3(); stage.draw(); return; } } } };
  if (!S3.course) fetch("../../../assets/course.json").then((r) => r.json()).then((c) => { S3.course = c; refresh3(); stage.draw(); }).catch(() => { const st = panel.querySelector("#st3"); if (st) st.textContent = "Couldn't load the course list (open this page through a web server)."; });
  refresh3();
}
const L3 = {};
function draw3(s) {
  const ctx = s.ctx, top = 100, h = s.h - top - 30, w = s.w - 40;
  L3.P = (q) => [20 + q[0] * w, top + 10 + q[1] * h]; L3.bw = Math.min(110, w * 0.11);
  const anc = ancestors(S3.sel), kids = new Set(children(S3.sel));
  const title = (m) => { const mod = S3.course?.parts.flatMap((p) => p.modules).find((x) => +x.id === +m); return mod ? mod.title : ""; };
  for (const [c, ps] of Object.entries(NEEDS)) for (const p of ps) {
    const a = L3.P(POS[p]), b = L3.P(POS[c]), hot = (+c === S3.sel && anc.has(p)) || (anc.has(+c) && anc.has(p)) || (p === S3.sel && kids.has(+c));
    const dx = b[0] - a[0], dy = b[1] - a[1], d = Math.hypot(dx, dy), ux = dx / d, uy = dy / d, sx = a[0] + ux * (L3.bw / 2), sy = a[1] + uy * 16, ex = b[0] - ux * (L3.bw / 2 + 2), ey = b[1] - uy * 18;
    ctx.strokeStyle = hot ? (p === S3.sel ? GREEN : ORANGE) : "rgba(154,162,173,.5)"; ctx.lineWidth = hot ? 2.5 : 1.2;
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex - 7 * ux + 4 * uy, ey - 7 * uy - 4 * ux); ctx.lineTo(ex - 7 * ux - 4 * uy, ey - 7 * uy + 4 * ux); ctx.closePath(); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
  }
  ctx.textAlign = "center";
  for (const [m, q] of Object.entries(POS)) {
    const c = L3.P(q), sel = +m === S3.sel, need = anc.has(+m), col = ROLE_COL[ROLE[m]];
    ctx.fillStyle = sel ? col : need ? "#fff4e5" : kids.has(+m) ? "#e9f7f0" : "#fff"; ctx.strokeStyle = col; ctx.lineWidth = sel ? 3 : 1.6;
    ctx.beginPath(); ctx.roundRect(c[0] - L3.bw / 2, c[1] - 16, L3.bw, 32, 7); ctx.fill(); ctx.stroke();
    ctx.fillStyle = sel ? "#fff" : INK; ctx.font = "bold 12px system-ui"; ctx.fillText(m, c[0], c[1] - 2);
    ctx.font = "10px system-ui"; const t = title(m); ctx.fillText(t.length > 18 ? t.slice(0, 17) + "…" : t, c[0], c[1] + 11);
  }
  ctx.textAlign = "left";
}

// ==========================================================================
let ptr = { down() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => ptr.down(pos(e)));

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Loop", "React or plan", "Course map"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#react": 1, "#map": 2 }[location.hash] ?? 0);
reportHeight();
