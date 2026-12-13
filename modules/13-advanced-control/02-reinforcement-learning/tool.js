// RL Lab: Lesson 13.2
//   Tab 1  "Values"         value iteration on a torque-limited pendulum: V sweep by sweep; click a state to swing up from it
//   Tab 2  "Q-learning"     the same task with no model: 64 pendulums learn a Q table, and the greedy policy is tested
//   Tab 3  "Policy search"  random search or REINFORCE learn the cart-pole's feedback gains, against LQR; reward hacking

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, toggle, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", GREY = "#9aa2ad";
let tab = 0;

// ------------------------------------------------------------------ helpers
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}
const VIR = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function viridis(t) {
  t = Math.min(1, Math.max(0, t)) * (VIR.length - 1);
  const i = Math.min(VIR.length - 2, Math.floor(t)), f = t - i;
  return VIR[i].map((v, k) => Math.round(v + f * (VIR[i + 1][k] - v)));
}
const stats = (rows) => `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
let gen = 0;
function startLoop(fn) {
  const my = ++gen;
  const frame = () => { if (my !== gen) return; if (fn() === false) { gen++; stage.draw(); return; } stage.draw(); requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
}
function stopLoop() { gen++; }
function plotFrame(ctx, x, y, w, h, title) {
  ctx.fillStyle = "#f6f7f9"; ctx.fillRect(x, y, w, h); ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.strokeRect(x, y, w, h);
  ctx.font = "600 11px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText(title, x, y - 4);
}
const off = document.createElement("canvas");
function heatmap(ctx, vals, n, x, y, w, h, lo, hi) {
  off.width = n; off.height = n;
  const c = off.getContext("2d"), im = c.createImageData(n, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {            // i: angle (x axis), j: speed (y axis, up)
    const [r, g, b] = viridis((vals[i * n + j] - lo) / (hi - lo || 1)), p = 4 * ((n - 1 - j) * n + i);
    im.data[p] = r; im.data[p + 1] = g; im.data[p + 2] = b; im.data[p + 3] = 255;
  }
  c.putImageData(im, 0, 0);
  ctx.imageSmoothingEnabled = false; ctx.drawImage(off, x, y, w, h);
  ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(x, y, w, h);
}

// ------------------------------------------------------------------ the pendulum (theta from upright)
const PG = 9.81, PB = 0.1, PDT = 0.05, WMAX = 8;
function pstep(th, w, u) {
  const h = PDT / 4, f = (t, ww) => [ww, PG * Math.sin(t) - PB * ww + u];
  for (let i = 0; i < 4; i++) {
    const k1 = f(th, w), k2 = f(th + h / 2 * k1[0], w + h / 2 * k1[1]), k3 = f(th + h / 2 * k2[0], w + h / 2 * k2[1]), k4 = f(th + h * k3[0], w + h * k3[1]);
    th += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); w += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
  }
  th = ((th + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  return [th, Math.max(-WMAX, Math.min(WMAX, w))];
}
const preward = (th, w, u, kind) => (kind === "shaped" ? -(th * th + 0.1 * w * w + 0.01 * u * u) * PDT : Math.abs(th) < 0.25 && Math.abs(w) < 1.5 ? 1 : 0);
function interp(th, w, n) {                                  // bilinear weights on the n x n grid (exercise 1)
  const gx = Math.min(n - 1, Math.max(0, ((th + Math.PI) / (2 * Math.PI)) * (n - 1))), gy = Math.min(n - 1, Math.max(0, ((w + WMAX) / (2 * WMAX)) * (n - 1)));
  const i = Math.min(n - 2, Math.floor(gx)), j = Math.min(n - 2, Math.floor(gy)), fx = gx - i, fy = gy - j;
  return [[i * n + j, (1 - fx) * (1 - fy)], [(i + 1) * n + j, fx * (1 - fy)], [i * n + j + 1, (1 - fx) * fy], [(i + 1) * n + j + 1, fx * fy]];
}
const nearest = (th, w, n) => Math.round(Math.min(n - 1, Math.max(0, ((th + Math.PI) / (2 * Math.PI)) * (n - 1)))) * n + Math.round(Math.min(n - 1, Math.max(0, ((w + WMAX) / (2 * WMAX)) * (n - 1))));
const nodeState = (s, n) => [-Math.PI + (Math.floor(s / n) * 2 * Math.PI) / (n - 1), -WMAX + ((s % n) * 2 * WMAX) / (n - 1)];
function drawPendulum(ctx, cx, cy, r, th, u, umax) {
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, r, 0, 7); ctx.stroke();
  const x = cx + r * Math.sin(th), y = cy - r * Math.cos(th);
  ctx.strokeStyle = BLUE; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
  ctx.fillStyle = BLUE; ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.fill();
  ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(cx, cy, 4, 0, 7); ctx.fill();
  if (u) {                                                   // the torque, as an arc
    ctx.strokeStyle = ORANGE; ctx.lineWidth = 3; ctx.beginPath();
    const a = (Math.abs(u) / umax) * 1.2;
    if (u > 0) ctx.arc(cx, cy, 22, -Math.PI / 2, -Math.PI / 2 + a); else ctx.arc(cx, cy, 22, -Math.PI / 2 - a, -Math.PI / 2);
    ctx.stroke();
  }
}
function drawTrail(ctx, trail, X, Y) {
  ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 1.4; ctx.beginPath();
  trail.forEach(([t, w], k) => { const p = [X(t), Y(w)]; if (k && Math.abs(t - trail[k - 1][0]) > Math.PI) ctx.moveTo(...p); else if (k) ctx.lineTo(...p); else ctx.moveTo(...p); });
  ctx.stroke();
  if (trail.length) { const [t, w] = trail[trail.length - 1]; ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(X(t), Y(w), 5, 0, 7); ctx.fill(); }
}

// ==========================================================================
// Tab 1: value iteration

const S1 = { n: 41, gamma: 0.99, tau: 3, kind: "shaped", V: null, sweeps: 0, delta: 0, run: null, policy: false };
function model1() {
  const n = S1.n, acts = [-S1.tau, -S1.tau / 2, 0, S1.tau / 2, S1.tau], N = n * n;
  const nxt = [], R = [];
  for (let s = 0; s < N; s++) {
    const [th, w] = nodeState(s, n);
    nxt.push(acts.map((u) => interp(...pstep(th, w, u), n)));
    R.push(acts.map((u) => preward(th, w, u, S1.kind)));
  }
  Object.assign(S1, { acts, nxt, R, V: new Float64Array(N), sweeps: 0, delta: 0, run: null });
}
function sweep1(k) {
  const N = S1.n * S1.n;
  for (let r = 0; r < k; r++) {
    const Vn = new Float64Array(N);
    let d = 0;
    for (let s = 0; s < N; s++) {
      let best = -Infinity;
      for (let a = 0; a < S1.acts.length; a++) { let q = S1.R[s][a]; for (const [i, wt] of S1.nxt[s][a]) q += S1.gamma * wt * S1.V[i]; if (q > best) best = q; }
      Vn[s] = best; d = Math.max(d, Math.abs(best - S1.V[s]));
    }
    S1.V = Vn; S1.delta = d; S1.sweeps++;
  }
}
function choose1(th, w) {
  let best = -Infinity, bu = 0;
  for (const u of S1.acts) { const [t2, w2] = pstep(th, w, u); let q = preward(th, w, u, S1.kind); for (const [i, wt] of interp(t2, w2, S1.n)) q += S1.gamma * wt * S1.V[i]; if (q > best) { best = q; bu = u; } }
  return bu;
}
function startRun1(th, w) {
  S1.run = { th, w, u: 0, t: 0, trail: [[th, w]], up: null };
  startLoop(() => {
    const r = S1.run;
    if (!r || r.t >= 12) return false;
    for (let k = 0; k < 2; k++) {
      r.u = choose1(r.th, r.w);
      [r.th, r.w] = pstep(r.th, r.w, r.u); r.t += PDT; r.trail.push([r.th, r.w]);
      if (Math.abs(r.th) < 0.1 && Math.abs(r.w) < 0.5) { if (r.up === null) r.up = r.t; } else if (Math.abs(r.th) > 0.3) r.up = null;
    }
    refresh1();
    return true;
  });
}
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st) return;
  const r = S1.run;
  st.innerHTML = stats([
    ["sweeps", `${S1.sweeps}`, `last change ${S1.delta.toExponential(1)}`],
    ["grid", `${S1.n} × ${S1.n}`, `${S1.n * S1.n} states`],
    ["run", r ? `${num(r.t, 1)} s` : "-", r ? (r.up !== null ? `upright at ${num(r.up, 2)} s` : "not upright") : "click the map"],
  ]);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Value iteration</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A pendulum with at most <b>τ</b> of torque, far less than needed to lift it straight up, must swing itself upright. The map is the value V(angle, speed); each sweep applies the Bellman backup to every state. <b>Click the map</b> to start the pendulum there.</p>
    <div class="btn-row" id="k1"></div>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">Sweep a few times and watch value spread outwards from the top along spirals: the swing-up paths. Run it from hanging (the middle of the left or right edge) after 50 sweeps and after it has converged. With the <b>sparse</b> reward the picture is different, the behaviour much the same. Lower <b>γ</b>: with an exact model the swing survives even 0.8, because a tiny but nonzero future reward still ranks the actions. A learner, estimating values from noisy experience, would lose it.</p>`;
  segmented(panel.querySelector("#k1"), ["Shaped reward", "Sparse reward"], S1.kind === "shaped" ? 0 : 1, (i) => { S1.kind = i ? "sparse" : "shaped"; stopLoop(); model1(); refresh1(); stage.draw(); });
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "γ", min: 0.8, max: 0.995, step: 0.005, value: S1.gamma, decimals: 3, onInput: (v) => { S1.gamma = v; stopLoop(); model1(); refresh1(); stage.draw(); } });
  slider(sl, { label: "τ", min: 1, max: 10, step: 0.5, value: S1.tau, unit: " N m", decimals: 1, onInput: (v) => { S1.tau = v; stopLoop(); model1(); refresh1(); stage.draw(); } });
  slider(sl, { label: "grid", min: 11, max: 61, step: 2, value: S1.n, decimals: 0, onInput: (v) => { S1.n = v; stopLoop(); model1(); refresh1(); stage.draw(); } });
  const b = panel.querySelector("#b1");
  button(b, "1 sweep", () => { sweep1(1); refresh1(); stage.draw(); });
  button(b, "10 sweeps", () => { sweep1(10); refresh1(); stage.draw(); });
  button(b, "Solve", () => { let k = 0; do { sweep1(10); k += 10; } while (S1.delta > 1e-5 && k < 5000); refresh1(); stage.draw(); }, { primary: true });
  button(b, "From hanging", () => startRun1(Math.PI - 0.01, 0));
  caption.innerHTML = `<b>Values</b>: V over angle (across, upright in the middle) and speed (up); bright is good. The <span style="color:${RED}">dot</span> and white trail are the pendulum's state.`;
  hint.textContent = "Sweep, then click the map";
  ptr = { down(p) { const q = fromMap1(p); if (q) startRun1(...q); }, move() {}, up() {} };
  if (!S1.V) model1();
  refresh1();
}
const L1 = {};
const fromMap1 = (p) => {
  if (!L1.w) return null;
  const fx = (p[0] - L1.x) / L1.w, fy = (p[1] - L1.y) / L1.h;
  return fx >= 0 && fx <= 1 && fy >= 0 && fy <= 1 ? [-Math.PI + fx * 2 * Math.PI, WMAX - fy * 2 * WMAX] : null;
};
function draw1(s) {
  const { ctx } = s, top = 96, pad = 40, side = Math.min(s.h - top - 40, s.w - 280);
  Object.assign(L1, { x: pad, y: top + 10, w: side, h: side });
  let lo = Infinity, hi = -Infinity; for (const v of S1.V) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  heatmap(ctx, S1.V, S1.n, L1.x, L1.y, L1.w, L1.h, lo, hi);
  const X = (t) => L1.x + ((t + Math.PI) / (2 * Math.PI)) * L1.w, Y = (w) => L1.y + ((WMAX - w) / (2 * WMAX)) * L1.h;
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const d of [-180, -90, 0, 90, 180]) ctx.fillText(`${d}°`, X((d * Math.PI) / 180), L1.y + L1.h + 3);
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const w of [-8, -4, 0, 4, 8]) ctx.fillText(w, L1.x - 4, Y(w));
  ctx.save(); ctx.translate(12, L1.y + L1.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("speed (rad/s)", 0, 0); ctx.restore();
  if (S1.run) drawTrail(ctx, S1.run.trail, X, Y);
  const cx = L1.x + L1.w + (s.w - L1.x - L1.w) / 2, cy = L1.y + 120;
  drawPendulum(ctx, cx, cy, 80, S1.run ? S1.run.th : Math.PI, S1.run ? S1.run.u : 0, S1.tau);
  ctx.font = "11px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  ctx.fillText(`torque limit ${num(S1.tau, 1)} N m (lifting needs 9.8)`, cx, cy + 100);
}

// ==========================================================================
// Tab 2: Q-learning

const N2 = 41, ACT2 = [-3, 0, 3], E2 = 64;
const S2 = { kind: "shaped", starts: "hanging", eps: 0.1, alpha: 0.2, gamma: 0.99 };
function reset2() {
  stopLoop();
  const r = rng(7);
  Object.assign(S2, { Q: new Float64Array(N2 * N2 * 3), visits: new Uint32Array(N2 * N2), r, episodes: 0, steps: 0, curve: [], k: 0, envs: null, demo: null });
  newEpisodes2();
  refresh2(); stage.draw();
}
function newEpisodes2() {
  const r = S2.r;
  S2.envs = Array.from({ length: E2 }, () => S2.starts === "hanging" ? [Math.PI - 0.05 * r.n(), 0.05 * r.n()] : [-Math.PI + 2 * Math.PI * r.u(), -WMAX + 2 * WMAX * r.u()]);
  S2.envs.forEach((e) => (e[0] = ((e[0] + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI));
  S2.k = 0;
}
const greedy2 = (s) => { const q = S2.Q; let a = 0; for (let b = 1; b < 3; b++) if (q[s * 3 + b] > q[s * 3 + a]) a = b; return a; };
function learn2(vsteps) {
  const { Q, r } = S2;
  for (let v = 0; v < vsteps; v++) {
    for (const e of S2.envs) {
      const s = nearest(e[0], e[1], N2), a = r.u() < S2.eps ? Math.floor(r.u() * 3) : greedy2(s), u = ACT2[a];
      const rew = preward(e[0], e[1], u, S2.kind);
      [e[0], e[1]] = pstep(e[0], e[1], u);
      const s2 = nearest(e[0], e[1], N2);
      const target = rew + S2.gamma * Math.max(Q[s2 * 3], Q[s2 * 3 + 1], Q[s2 * 3 + 2]);
      Q[s * 3 + a] += S2.alpha * (target - Q[s * 3 + a]);
      S2.visits[s]++;
    }
    S2.steps += E2;
    if (++S2.k >= 200) {
      S2.episodes += E2;
      newEpisodes2();
      if (S2.episodes % 640 === 0) evaluate2();
    }
  }
}
function evaluate2() {
  let th = Math.PI - 0.01, w = 0, up = null;
  const trail = [[th, w]];
  for (let k = 0; k < 200; k++) {
    [th, w] = pstep(th, w, ACT2[greedy2(nearest(th, w, N2))]);
    trail.push([th, w]);
    if (Math.abs(th) < 0.1 && Math.abs(w) < 0.5) { if (up === null) up = (k + 1) * PDT; } else if (Math.abs(th) > 0.3) up = null;
  }
  S2.curve.push([S2.episodes, up]);
  S2.demo = { trail, i: 0 };
}
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st) return;
  let seen = 0; for (const v of S2.visits) if (v) seen++;
  const last = S2.curve.length ? S2.curve[S2.curve.length - 1][1] : undefined;
  const first = S2.curve.find((c) => c[1] !== null);
  st.innerHTML = stats([
    ["episodes", `${S2.episodes}`, `${(S2.steps / 1e6).toFixed(2)} M steps`],
    ["states seen", `${num((100 * seen) / (N2 * N2), 0)} %`, `of ${N2 * N2}`],
    ["last test", last === undefined ? "-" : last === null ? "<b style='color:#d1242f'>no swing-up</b>" : `upright at ${num(last, 1)} s`, "from hanging"],
    ["first success", first ? `${first[0]} episodes` : "not yet", ""],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Q-learning</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The same pendulum, but now nobody gives the learner the model. 64 pendulums try things (ε-greedy) and update a Q table from what happens. Every 640 episodes the greedy policy is tested from hanging.</p>
    <div class="btn-row" id="k2"></div>
    <div class="btn-row" id="k2b"></div>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">With the shaped reward and starts from hanging it learns in a few thousand episodes. Switch to the <b>sparse</b> reward: from hanging the random flailing almost never reaches the top, and it learns nothing. Start episodes <b>anywhere</b> and some begin next to the reward. Compare <b>states seen</b>.</p>`;
  segmented(panel.querySelector("#k2"), ["Shaped", "Sparse"], S2.kind === "shaped" ? 0 : 1, (i) => { S2.kind = i ? "sparse" : "shaped"; reset2(); });
  segmented(panel.querySelector("#k2b"), ["From hanging", "Anywhere"], S2.starts === "hanging" ? 0 : 1, (i) => { S2.starts = i ? "anywhere" : "hanging"; reset2(); });
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "ε", min: 0, max: 0.5, step: 0.01, value: S2.eps, decimals: 2, onInput: (v) => { S2.eps = v; } });
  slider(sl, { label: "α", min: 0.02, max: 1, step: 0.02, value: S2.alpha, decimals: 2, onInput: (v) => { S2.alpha = v; } });
  const b = panel.querySelector("#b2");
  button(b, "Learn", () => startLoop(() => { learn2(25); if (S2.demo) S2.demo.i = Math.min(S2.demo.trail.length - 1, S2.demo.i + 3); refresh2(); return S2.episodes < 40000; }), { primary: true });
  button(b, "Pause", stopLoop);
  button(b, "Reset", reset2);
  caption.innerHTML = `<b>Q-learning</b>: max<sub>a</sub> Q over angle and speed (left), the last test from hanging (white), and the swing-up time at each test (right; red marks: no swing-up).`;
  hint.textContent = "Learn, and compare rewards";
  ptr = { down() {}, move() {}, up() {} };
  reset2();
}
function draw2(s) {
  if (!S2.Q) return;
  const { ctx } = s, top = 96, pad = 40, side = Math.min(s.h - top - 40, (s.w - 3 * pad) * 0.55);
  const x0 = pad, y0 = top + 10, V = new Float64Array(N2 * N2);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < N2 * N2; i++) { V[i] = Math.max(S2.Q[3 * i], S2.Q[3 * i + 1], S2.Q[3 * i + 2]); lo = Math.min(lo, V[i]); hi = Math.max(hi, V[i]); }
  heatmap(ctx, V, N2, x0, y0, side, side, lo, hi);
  const X = (t) => x0 + ((t + Math.PI) / (2 * Math.PI)) * side, Y = (w) => y0 + ((WMAX - w) / (2 * WMAX)) * side;
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const d of [-180, 0, 180]) ctx.fillText(`${d}°`, X((d * Math.PI) / 180), y0 + side + 3);
  if (S2.demo) drawTrail(ctx, S2.demo.trail.slice(0, S2.demo.i + 1), X, Y);
  // learning curve
  const px = x0 + side + pad, pw = s.w - px - 20, py = y0 + 20, ph = side * 0.55;
  plotFrame(ctx, px, py, pw, ph, "swing-up time at each test (s)");
  const maxE = Math.max(6400, S2.episodes), Xe = (e) => px + (e / maxE) * pw, Yt = (t) => py + ph - (t / 10) * ph;
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const t of [0, 5, 10]) ctx.fillText(t, px - 4, Yt(t));
  ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(`${maxE} episodes`, px + pw - 30, py + ph + 3);
  for (const [e, t] of S2.curve) {
    if (t === null) { ctx.strokeStyle = RED; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(Xe(e) - 4, py + 4); ctx.lineTo(Xe(e) + 4, py + 12); ctx.moveTo(Xe(e) + 4, py + 4); ctx.lineTo(Xe(e) - 4, py + 12); ctx.stroke(); }
    else { ctx.fillStyle = GREEN; ctx.beginPath(); ctx.arc(Xe(e), Yt(t), 4, 0, 7); ctx.fill(); }
  }
  if (S2.demo) { const [th] = S2.demo.trail[S2.demo.i]; drawPendulum(ctx, px + pw / 2, py + ph + 100, 60, th, 0, 3); }
}

// ==========================================================================
// Tab 3: policy search on the cart-pole

const MC = 1.0, MP = 0.2, LP = 0.5, BF = 0.1, G0 = 9.81, CDT = 0.05, UMAX = 20, TEP = 100;
function cpf(s, u) {
  const [, xd, th, thd] = s, c = Math.cos(th), sn = Math.sin(th);
  const a11 = MC + MP, a12 = MP * LP * c, a22 = MP * LP * LP, r1 = u - BF * xd + MP * LP * thd * thd * sn, r2 = MP * G0 * LP * sn, det = a11 * a22 - a12 * a12;
  return [xd, (a22 * r1 - a12 * r2) / det, thd, (a11 * r2 - a12 * r1) / det];
}
function cpStep(s, u) {
  const h = CDT / 5;
  for (let i = 0; i < 5; i++) {
    const k1 = cpf(s, u), k2 = cpf(s.map((v, j) => v + h / 2 * k1[j]), u), k3 = cpf(s.map((v, j) => v + h / 2 * k2[j]), u), k4 = cpf(s.map((v, j) => v + h * k3[j]), u);
    s = s.map((v, j) => v + h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
  }
  return s;
}
const dot4 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
const S3 = { method: "ARS", posReward: true, slope: false, alpha: 1.0, noise: 2.0 };
function episode3(theta, x0, sigma, r, record) {
  const qw = [S3.posReward ? 1 : 0, 0, 10, 0];
  let s = x0.slice(), alive = true, tot = 0;
  const rec = record ? { X: [], U: [], R: [] } : null;
  for (let k = 0; k < TEP; k++) {
    const u = dot4(theta, s) + (sigma ? sigma * r.n() : 0), uc = Math.max(-UMAX, Math.min(UMAX, u));
    const rew = alive ? -(qw[0] * s[0] ** 2 + qw[2] * s[2] ** 2 + 0.1 * uc * uc) * CDT : -1;
    if (rec) { rec.X.push(s.slice()); rec.U.push(u); rec.R.push(rew); }
    tot += rew;
    if (alive) { s = cpStep(s, uc); if (Math.abs(s[2]) > Math.PI / 4 || Math.abs(s[0]) > 2.4) alive = false; }
  }
  return rec ? Object.assign(rec, { tot }) : tot;
}
const start3 = (r) => [-0.3 + 0.6 * r.u(), 0, -0.17 + 0.34 * r.u(), 0];
const LQR3 = (() => {                                       // LQR on the linearized sampled model, for the same cost
  const eps = 1e-6, Ac = [], Bc = [];
  for (let j = 0; j < 4; j++) { const d = [0, 0, 0, 0]; d[j] = eps; const a = cpf(d, 0), b = cpf(d.map((v) => -v), 0); Ac.push(a.map((v, i) => (v - b[i]) / (2 * eps))); }
  const A = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => Ac[j][i]));
  { const a = cpf([0, 0, 0, 0], eps), b = cpf([0, 0, 0, 0], -eps); for (let i = 0; i < 4; i++) Bc.push((a[i] - b[i]) / (2 * eps)); }
  // zero-order hold by a series for exp([[A, B], [0, 0]] dt)
  const M = Array.from({ length: 5 }, (_, i) => Array.from({ length: 5 }, (_, j) => (i < 4 && j < 4 ? A[i][j] * CDT : i < 4 && j === 4 ? Bc[i] * CDT : 0)));
  const mm = (P, Q) => P.map((r) => Q[0].map((_, j) => r.reduce((s, v, k) => s + v * Q[k][j], 0)));
  let E = M.map((r, i) => r.map((_, j) => (i === j ? 1 : 0))), term = E.map((r) => r.slice());
  for (let j = 1; j < 20; j++) { term = mm(term, M).map((r) => r.map((v) => v / j)); E = E.map((r, i) => r.map((v, k) => v + term[i][k])); }
  const Ad = E.slice(0, 4).map((r) => r.slice(0, 4)), Bd = E.slice(0, 4).map((r) => r[4]);
  const T = (X) => X[0].map((_, j) => X.map((r) => r[j]));
  const lqr = (qx) => {
    const Q = [[qx * CDT, 0, 0, 0], [0, 0, 0, 0], [0, 0, 10 * CDT, 0], [0, 0, 0, 0]], R = 0.1 * CDT, B = Bd.map((v) => [v]);
    let P = Q.map((r) => r.slice()), K = [[0, 0, 0, 0]];
    for (let it = 0; it < 20000; it++) {
      const BtP = mm(T(B), P), sc = R + mm(BtP, B)[0][0];
      K = mm(BtP, Ad).map((r) => r.map((v) => v / sc));
      const ABK = Ad.map((r, i) => r.map((v, j) => v - B[i][0] * K[0][j]));
      const APA = mm(mm(T(Ad), P), ABK);
      const Pn = Q.map((r, i) => r.map((v, j) => v + 0.5 * (APA[i][j] + APA[j][i])));
      let d = 0; Pn.forEach((r, i) => r.forEach((v, j) => (d = Math.max(d, Math.abs(v - P[i][j])))));
      P = Pn; if (d < 1e-12) break;
    }
    return K[0].map((v) => -v);
  };  return { full: lqr(1), angle: lqr(0) };
})();
function reset3() {
  stopLoop();
  const r = rng(11), ev = rng(99);
  Object.assign(S3, { theta: [0, 0, 0, 0], r, episodes: 0, curve: [], m: [0, 0, 0, 0], v: [0, 0, 0, 0], it: 0, evalStarts: Array.from({ length: 40 }, () => start3(ev)), demo: null });
  S3.lqrJ = evalPolicy3(S3.posReward ? LQR3.full : LQR3.angle);
  S3.curve.push([0, evalPolicy3(S3.theta)]);
  newDemo3();
  refresh3(); stage.draw();
}
const evalPolicy3 = (th) => S3.evalStarts.reduce((s, x0) => s + episode3(th, x0, 0, null, false), 0) / S3.evalStarts.length;
function iterate3() {
  const r = S3.r;
  if (S3.method === "ARS") {
    const N = 8, nu = S3.noise, ds = [], rp = [], rm = [];
    for (let i = 0; i < N; i++) {
      const d = [r.n(), r.n(), r.n(), r.n()], x0 = start3(r);
      ds.push(d); rp.push(episode3(S3.theta.map((v, j) => v + nu * d[j]), x0, 0, null, false)); rm.push(episode3(S3.theta.map((v, j) => v - nu * d[j]), x0, 0, null, false));
    }
    S3.episodes += 2 * N;
    const keep = [...Array(N).keys()].sort((a, b) => Math.max(rp[b], rm[b]) - Math.max(rp[a], rm[a])).slice(0, 4);
    const all = keep.flatMap((i) => [rp[i], rm[i]]), mean = all.reduce((s, v) => s + v, 0) / all.length;
    const sR = Math.sqrt(all.reduce((s, v) => s + (v - mean) ** 2, 0) / all.length);
    if (sR > 0) keep.forEach((i) => { for (let j = 0; j < 4; j++) S3.theta[j] += (S3.alpha / (4 * sR)) * (rp[i] - rm[i]) * ds[i][j]; });
  } else {
    const E = 16, sigma = 2 * S3.noise, eps = Array.from({ length: E }, () => episode3(S3.theta, start3(r), sigma, r, true));
    S3.episodes += E;
    // returns-to-go, a time-dependent baseline, then the score-function gradient
    const G = eps.map((e) => { const g = new Array(TEP); let acc = 0; for (let t = TEP - 1; t >= 0; t--) { acc = e.R[t] + 0.99 * acc; g[t] = acc; } return g; });
    const b = Array.from({ length: TEP }, (_, t) => G.reduce((s, g) => s + g[t], 0) / E);
    const grad = [0, 0, 0, 0];
    eps.forEach((e, k) => { for (let t = 0; t < TEP; t++) { const c = ((e.U[t] - dot4(S3.theta, e.X[t])) / sigma ** 2) * (G[k][t] - b[t]); for (let j = 0; j < 4; j++) grad[j] += (c * e.X[t][j]) / E; } });
    S3.it++;
    for (let j = 0; j < 4; j++) {                           // Adam
      S3.m[j] = 0.9 * S3.m[j] + 0.1 * grad[j]; S3.v[j] = 0.999 * S3.v[j] + 0.001 * grad[j] ** 2;
      S3.theta[j] += (S3.alpha * (S3.m[j] / (1 - 0.9 ** S3.it))) / (Math.sqrt(S3.v[j] / (1 - 0.999 ** S3.it)) + 1e-8);
    }
  }
}
function newDemo3() { S3.demo = { s: [0, 0, 0.1, 0], t: 0, trail: [] }; }
function demoStep3() {
  const d = S3.demo;
  const u = Math.max(-UMAX, Math.min(UMAX, dot4(S3.theta, d.s))) + (S3.slope ? 1 : 0);
  d.s = cpStep(d.s, u); d.t += CDT; d.trail.push(d.s[0]);
  if (Math.abs(d.s[2]) > Math.PI / 2 || Math.abs(d.s[0]) > 3 || d.t > 15) newDemo3();
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st) return;
  const J = S3.curve[S3.curve.length - 1][1], L = S3.posReward ? LQR3.full : LQR3.angle;
  st.innerHTML = stats([
    ["episodes", `${S3.episodes}`, `${num((S3.episodes * 5) / 3600, 1)} h balancing`],
    ["return", num(J, 3), `LQR ${num(S3.lqrJ, 3)}`],
    ["gains x, ẋ", S3.theta.slice(0, 2).map((v) => num(v, 1)).join(", "), `LQR ${L.slice(0, 2).map((v) => num(v, 1)).join(", ")}`],
    ["gains θ, θ̇", S3.theta.slice(2).map((v) => num(v, 1)).join(", "), `LQR ${L.slice(2).map((v) => num(v, 1)).join(", ")}`],
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Policy search</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Learn the cart-pole's feedback u = θ·x from 5 s episodes, starting up to 10° over, with the cost of Lesson 6.2 as the (negative) reward. No model: only returns. The dashed line is LQR, which knows the model.</p>
    <div class="btn-row" id="k3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div class="btn-row" id="t3"></div>
    <div id="st3"></div>
    <p class="note">Random search climbs to LQR's score in about 2000 episodes; REINFORCE follows a noisier path. Turn off <b>reward x</b> and retrain: the pole still balances, but the gain on x is left to chance. Then tilt the floor with <b>slope</b> and watch where the cart settles.</p>`;
  segmented(panel.querySelector("#k3"), ["Random search", "REINFORCE"], S3.method === "ARS" ? 0 : 1, (i) => { S3.method = i ? "REINFORCE" : "ARS"; reset3(); });
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "step", min: 0.1, max: 3, step: 0.1, value: S3.alpha, decimals: 1, onInput: (v) => { S3.alpha = v; } });
  slider(sl, { label: "explore", min: 0.2, max: 5, step: 0.1, value: S3.noise, decimals: 1, onInput: (v) => { S3.noise = v; } });
  const b = panel.querySelector("#b3");
  button(b, "Learn", () => startLoop(() => {
    if (S3.episodes < 4000) { iterate3(); if (S3.episodes % 64 < (S3.method === "ARS" ? 16 : 16)) S3.curve.push([S3.episodes, evalPolicy3(S3.theta)]); }
    for (let k = 0; k < 2; k++) demoStep3();
    refresh3();
    return true;
  }), { primary: true });
  button(b, "Pause", stopLoop);
  button(b, "Reset", reset3);
  const t = panel.querySelector("#t3");
  toggle(t, "reward x", S3.posReward, (v) => { S3.posReward = v; reset3(); });
  toggle(t, "slope", S3.slope, (v) => { S3.slope = v; newDemo3(); });
  caption.innerHTML = `<b>Policy search</b>: the cost (minus the return) as learning goes on, the gains against LQR's, and the current policy balancing (a fresh 6° start every 15 s).`;
  hint.textContent = "Learn, then try the slope";
  ptr = { down() {}, move() {}, up() {} };
  reset3();
}
function draw3(s) {
  if (!S3.curve) return;
  const { ctx } = s, top = 100, pad = 50, W = s.w - pad - 20;
  // learning curve (log cost)
  const py = top + 14, ph = (s.h - top) * 0.36;
  plotFrame(ctx, pad, py, W, ph, "cost (minus the average return), log scale");
  const maxE = Math.max(2000, S3.episodes), lc = (J) => Math.log10(Math.max(1e-3, -J)), lo = -1, hi = 2.2;
  const X = (e) => pad + (e / maxE) * W, Y = (J) => py + ph - ((lc(J) - lo) / (hi - lo)) * ph;
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const v of [0.1, 1, 10, 100]) ctx.fillText(v, pad - 4, Y(-v));
  ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(`${maxE} episodes`, pad + W - 40, py + ph + 3);
  ctx.strokeStyle = RED; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(pad, Y(S3.lqrJ)); ctx.lineTo(pad + W, Y(S3.lqrJ)); ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = S3.method === "ARS" ? BLUE : GREEN; ctx.lineWidth = 2; ctx.beginPath();
  S3.curve.forEach(([e, J], i) => (i ? ctx.lineTo(X(e), Y(J)) : ctx.moveTo(X(e), Y(J)))); ctx.stroke();
  // gains as bars, normalized by LQR's
  const gy = py + ph + 34, gh = 70, L = S3.posReward ? LQR3.full : LQR3.angle, names = ["x", "ẋ", "θ", "θ̇"], bw = W / 4;
  plotFrame(ctx, pad, gy, W, gh, "gains: learned (bars) and LQR's (ticks)");
  const gmax = Math.max(...L.map(Math.abs), ...S3.theta.map(Math.abs), 1) * 1.1;
  names.forEach((nm, j) => {
    const x = pad + j * bw + bw * 0.3, ref = Math.max(Math.abs(L[j]), Math.abs(S3.theta[j]), 1) * 1.15, scale = (v) => (Math.abs(v) / ref) * (gh - 16);
    const h = Math.min(gh - 16, scale(S3.theta[j]));
    ctx.fillStyle = S3.method === "ARS" ? BLUE : GREEN; ctx.fillRect(x, gy + gh - 4 - h, bw * 0.4, h);
    ctx.strokeStyle = RED; ctx.lineWidth = 2; const ly = gy + gh - 4 - Math.min(gh - 16, scale(L[j])); ctx.beginPath(); ctx.moveTo(x - 6, ly); ctx.lineTo(x + bw * 0.4 + 6, ly); ctx.stroke();
    ctx.fillStyle = "#59636e"; ctx.font = "11px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(`${nm}: ${num(S3.theta[j], 1)}`, x + bw * 0.45, gy + 4);
  });
  // the current policy, balancing
  const cy = s.h - 40, sc = Math.min(80, W / 7), cx = pad + W / 2;
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(pad, cy + 10); ctx.lineTo(pad + W, cy + 10); ctx.stroke();
  ctx.fillStyle = "#59636e"; ctx.font = "10px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let x = -3; x <= 3; x++) ctx.fillText(`${x} m`, cx + x * sc, cy + 13);
  if (S3.slope) { ctx.fillStyle = ORANGE; ctx.textAlign = "left"; ctx.fillText("slope: a constant 1 N push towards +x", pad, cy - 70); }
  const d = S3.demo, x = cx + d.s[0] * sc;
  ctx.fillStyle = BLUE; ctx.fillRect(x - 0.2 * sc, cy - 6, 0.4 * sc, 12);
  ctx.strokeStyle = BLUE; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x, cy); ctx.lineTo(x + LP * Math.sin(d.s[2]) * sc, cy - LP * Math.cos(d.s[2]) * sc); ctx.stroke();
}

// ==========================================================================
let drag = null, ptr = { down() {}, move() {}, up() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => ptr.down(pos(e)));

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Values", "Q-learning", "Policy search"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#q-learning": 1, "#policy-search": 2 }[location.hash] ?? 0);
reportHeight();
