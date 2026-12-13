// Tracking Lab: Lesson 8.4
//   Tab 1  "Pure pursuit"   drive the test course with the goal point and pursuit arc live; lookahead, speed, lag, noise
//   Tab 2  "Stanley"        the same course with the front-axle error and the two steering terms; gain, speed, lag, noise
//   Tab 3  "Step response"  both controllers from an offset on a straight road: cross-track error against time

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 18, center: [0, 0], minScale: 2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const DEG = Math.PI / 180;
const L = 2.7, DMAX = 35 * DEG, RATE = 0.6, DT = 0.01, NOISE = [0.03, 0.3 * DEG];

// ------------------------------------------------------------------ loop, view, helpers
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
function fitView(s, x0, x1, y0, y1, frac = 0.92) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function sizeCanvas(cv) {
  const ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function chart(cv, { xmax, series, title, ymin, ymax }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 36, Bm = 16, T = 14;
  const X = (x) => Lm + (x / xmax) * (w - Lm - 8), Y = (y) => T + (1 - (clamp(y, ymin, ymax) - ymin) / (ymax - ymin)) * (h - Bm - T);
  ctx.font = "10px system-ui"; ctx.textAlign = "right"; ctx.lineWidth = 1;
  for (const v of [ymin, 0, ymax]) { ctx.strokeStyle = v === 0 ? "#c4c9d0" : "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke(); ctx.fillStyle = "#6e7781"; ctx.fillText(num(v, 1), Lm - 3, Y(v) + 3); }
  ctx.fillStyle = "rgba(42,157,111,.1)"; ctx.fillRect(Lm, Y(0.1), w - Lm - 8, Y(-0.1) - Y(0.1));
  for (const { ys, color } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    ys.forEach((y, i) => (i ? ctx.lineTo(X(i * DT), Y(y)) : ctx.moveTo(X(0), Y(y))));
    ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 10);
  ctx.textAlign = "center"; ctx.fillText("time (s)", (Lm + w) / 2, h - 3);
}
function gauss(seed) {
  let a = seed >>> 0, spare = null;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => { if (spare !== null) { const s = spare; spare = null; return s; } let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0); const f = Math.sqrt((-2 * Math.log(r)) / r); spare = y * f; return x * f; };
}

// ------------------------------------------------------------------ path, car, controllers
function course(ds = 0.2) {
  const pts = [[0, 0]];
  let th = 0;
  const last = () => pts[pts.length - 1];
  const straight = (m) => { for (let i = 0; i < Math.round(m / ds); i++) pts.push([last()[0] + ds * Math.cos(th), last()[1] + ds * Math.sin(th)]); };
  const arc = (R, ang) => { const n = Math.round((Math.abs(ang) * R) / ds); for (let i = 0; i < n; i++) { th += ang / n; const h = th - ang / n / 2; pts.push([last()[0] + ds * Math.cos(h), last()[1] + ds * Math.sin(h)]); } };
  const lane = (shift, len) => { const n = Math.round(len / ds), b = [...last()], u = [Math.cos(th), Math.sin(th)], w = [-Math.sin(th), Math.cos(th)]; for (let i = 1; i <= n; i++) { const a = (len * i) / n, c = (shift * (1 - Math.cos((Math.PI * i) / n))) / 2; pts.push([b[0] + u[0] * a + w[0] * c, b[1] + u[1] * a + w[1] * c]); } };
  straight(30); arc(25, Math.PI / 2); straight(30); lane(-3.5, 30); straight(20); arc(25, -Math.PI / 2); straight(30);
  return pts;
}
class Path {
  constructor(P) {
    this.P = P; this.s = [0];
    for (let i = 1; i < P.length; i++) this.s.push(this.s[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]));
    this.end = this.s[this.s.length - 1]; this.i = 0;
  }
  project(q) {
    const P = this.P, a = Math.max(0, this.i - 30), b = Math.min(P.length - 1, this.i + 80);
    let best = Infinity, out = null;
    for (let i = a; i < b; i++) {
      const dx = P[i + 1][0] - P[i][0], dy = P[i + 1][1] - P[i][1], dd = dx * dx + dy * dy;
      const t = clamp(((q[0] - P[i][0]) * dx + (q[1] - P[i][1]) * dy) / dd, 0, 1);
      const fx = P[i][0] + t * dx, fy = P[i][1] + t * dy, dist = Math.hypot(q[0] - fx, q[1] - fy);
      if (dist < best) { best = dist; const psi = Math.atan2(dy, dx); out = { i, s: this.s[i] + t * Math.sqrt(dd), f: [fx, fy], psi, e: -(q[0] - fx) * Math.sin(psi) + (q[1] - fy) * Math.cos(psi) }; }
    }
    this.i = out.i;
    return out;
  }
  at(s) {
    s = clamp(s, 0, this.end);
    let lo = 0, hi = this.s.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (this.s[m] <= s) lo = m; else hi = m; }
    const t = (s - this.s[lo]) / (this.s[hi] - this.s[lo] || 1);
    return [this.P[lo][0] + t * (this.P[hi][0] - this.P[lo][0]), this.P[lo][1] + t * (this.P[hi][1] - this.P[lo][1])];
  }
}
function step(p, v, d) {
  const [x, y, th] = p, om = (v * Math.tan(d)) / L;
  if (Math.abs(om) < 1e-12) return [x + v * DT * Math.cos(th), y + v * DT * Math.sin(th), th];
  const t2 = th + om * DT;
  return [x + (v / om) * (Math.sin(t2) - Math.sin(th)), y - (v / om) * (Math.cos(t2) - Math.cos(th)), t2];
}
function actuator(d, cmd, tau, rate = RATE) {
  const tgt = clamp(cmd, -DMAX, DMAX), move = tau <= DT ? tgt - d : ((tgt - d) * DT) / tau;
  return d + clamp(move, -rate * DT, rate * DT);
}
/** One control decision. Returns { cmd, ...things to draw }. */
function control(kind, path, q, v, gain) {
  if (kind === "pp") {
    const pr = path.project(q), g = path.at(pr.s + gain);
    const alpha = wrap(Math.atan2(g[1] - q[1], g[0] - q[0]) - q[2]), d = Math.hypot(g[0] - q[0], g[1] - q[1]);
    return { cmd: Math.atan2(2 * L * Math.sin(alpha), d), g, kappa: (2 * Math.sin(alpha)) / d };
  }
  const f = [q[0] + L * Math.cos(q[2]), q[1] + L * Math.sin(q[2])], pr = path.project(f);
  const head = -wrap(q[2] - pr.psi), corr = -Math.atan2(gain * pr.e, 1 + v);
  return { cmd: head + corr, foot: pr.f, front: f, head, corr };
}
function drawCar(s, p, d, color) {
  const [x, y, th] = p, c = Math.cos(th), si = Math.sin(th);
  const W = (u, v) => [x + u * c - v * si, y + u * si + v * c];
  s.poly([W(-0.9, -0.9), W(3.6, -0.9), W(3.6, 0.9), W(-0.9, 0.9)], { fill: color, stroke: INK, width: 1, alpha: 0.35 });
  for (const [u, v, a] of [[0, 0.8, 0], [0, -0.8, 0], [L, 0.8, d], [L, -0.8, d]]) {
    const cx = x + u * c - v * si, cy = y + u * si + v * c, h = th + a, ch = Math.cos(h), sh = Math.sin(h);
    const Q = (uu, vv) => [cx + uu * ch - vv * sh, cy + uu * sh + vv * ch];
    s.poly([Q(-0.33, -0.12), Q(0.33, -0.12), Q(0.33, 0.12), Q(-0.33, 0.12)], { fill: INK, stroke: INK, width: 1 });
  }
}

// ==========================================================================
// Tabs 1 and 2: driving the course

const PATH_PTS = course();
const mk = (kind, gain) => ({ kind, gain, v: 10, tau: 0.15, noise: 1, seed: 1, fit: true, st: null });
const t1 = mk("pp", 4), t2 = mk("st", 2.5);
function reset(t) {
  t.st = { p: [0, 0, 0], d: 0, path: new Path(PATH_PTS), truePath: new Path(PATH_PTS), trail: [], rng: gauss(t.seed++), worst: 0, se2: 0, n: 0, act2: 0, prevd: 0, info: null, e: 0, off: false, laps: t.st ? t.st.laps : [] };
}
function advance(t, dt) {
  const S = t.st;
  if (S.off) { S.offT = (S.offT || 0) + dt; if (S.offT > 1.5) { S.laps.push({ off: true }); reset(t); } return; }
  const n = Math.round(dt / DT);
  for (let k = 0; k < n; k++) {
    const q = t.noise ? [S.p[0] + NOISE[0] * S.rng(), S.p[1] + NOISE[0] * S.rng(), S.p[2] + NOISE[1] * S.rng()] : S.p;
    S.info = control(t.kind, S.path, q, t.v, t.gain);
    const nd = actuator(S.d, S.info.cmd, t.tau);
    S.act2 += ((nd - S.d) / DT) ** 2; S.d = nd;
    S.p = step(S.p, t.v, S.d);
    const off = t.kind === "pp" ? 0 : L, pr = S.truePath.project([S.p[0] + off * Math.cos(S.p[2]), S.p[1] + off * Math.sin(S.p[2])]);
    S.e = pr.e; S.worst = Math.max(S.worst, Math.abs(pr.e)); S.se2 += pr.e * pr.e; S.n++;
    if (S.n % 5 === 0) S.trail.push([S.p[0], S.p[1]]);
    if (Math.abs(pr.e) > 5) { S.off = true; return; }
    if (pr.s >= S.truePath.end - 0.5) { S.laps.push({ worst: S.worst, rms: Math.sqrt(S.se2 / S.n), act: Math.sqrt(S.act2 / S.n) / DEG }); reset(t); return; }
  }
}
function refreshDrive(t) {
  const S = t.st, lap = S.laps[S.laps.length - 1];
  const rows = [
    ["now", `e = ${num(S.e * 100, 1)} cm`, `δ = ${num(S.d / DEG, 2)}°`],
    ["this lap", `worst ${num(S.worst, 3)} m`, `RMS ${num(Math.sqrt(S.se2 / Math.max(1, S.n)), 3)} m`],
    ["steering activity", `${num(Math.sqrt(S.act2 / Math.max(1, S.n)) / DEG, 1)}°/s`, "RMS steering rate"],
  ];
  if (t.kind === "pp") rows.push(["lookahead time L<sub>d</sub>/v", `${num(t.gain / t.v, 2)} s`, `${t.gain / t.v < 2 * t.tau ? `<span style="color:${RED}">close to the lag (${t.tau} s)</span>` : `lag ${t.tau} s`}`]);
  else if (S.info) rows.push(["terms", `heading ${num(S.info.head / DEG, 2)}°`, `correction ${num(S.info.corr / DEG, 2)}°`]);
  rows.push(["last lap", lap ? (lap.off ? `<span style="color:${RED}">left the road</span>` : `worst ${num(lap.worst, 3)} m`) : "—", lap && !lap.off ? `activity ${num(lap.act, 1)}°/s` : ""]);
  panel.querySelector("#stD").innerHTML = statRows(rows);
}
function buildDrive(t) {
  stopLoop();
  const pp = t.kind === "pp";
  panel.innerHTML = `
    <h2>${pp ? "Pure pursuit" : "Stanley"}</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">${pp ? "Steer the rear axle along the arc through a goal point L<sub>d</sub> ahead on the path: δ = atan(2L sin α / d)." : "At the front axle: δ = −(heading error) − atan(k e / (1 + v))."} The course: straight, 90° left (R 25 m), straight, 3.5 m lane change, 90° right, straight.</p>
    <div id="slD"></div>
    <div class="btn-row" id="segD"></div>
    <div id="stD"></div>
    <p class="note">${pp ? "Short lookahead: tight tracking, busy steering, and weaving once L<sub>d</sub>/v nears the steering lag. Long lookahead: calm steering, corners cut. Try 1.5 m at 10 m/s, then 20 m." : "The heading term lines the wheels up with the path; the correction term steers back to it. High gain tracks tighter but passes every bit of noise to the steering."}</p>`;
  const sl = panel.querySelector("#slD"), restart = () => { t.st.laps = []; reset(t); };
  if (pp) slider(sl, { label: "L<sub>d</sub>", min: 1, max: 20, step: 0.5, value: t.gain, unit: " m", decimals: 1, onInput: (v) => { t.gain = v; restart(); } });
  else slider(sl, { label: "k", min: 0.2, max: 10, step: 0.1, value: t.gain, decimals: 1, onInput: (v) => { t.gain = v; restart(); } });
  slider(sl, { label: "speed", min: 2, max: 16, step: 0.5, value: t.v, unit: " m/s", decimals: 1, onInput: (v) => { t.v = v; restart(); } });
  slider(sl, { label: "lag τ", min: 0, max: 0.5, step: 0.01, value: t.tau, unit: " s", decimals: 2, onInput: (v) => { t.tau = v; restart(); } });
  segmented(panel.querySelector("#segD"), ["Perfect localisation", "Noise (3 cm, 0.3°)"], t.noise, (i) => { t.noise = i; restart(); });
  stage.handles = [];
  caption.innerHTML = pp
    ? `<b>Pure pursuit</b>: the <span style="color:${GREY}">path</span>, the car's <span style="color:${BLUE}">trail</span>, the <span style="color:${ORANGE}">goal point</span> and the <span style="color:${ORANGE}">pursuit arc</span>. The view follows the car.`
    : `<b>Stanley</b>: the <span style="color:${GREY}">path</span>, the car's <span style="color:${GREEN}">trail</span>, and the front axle's <span style="color:${RED}">cross-track error</span>. The view follows the car.`;
  hint.textContent = pp ? "Change the lookahead and speed" : "Change the gain and speed";
  reset(t);
  let fr = 0;
  startLoop((dt) => { advance(t, dt); if (fr++ % 6 === 0) refreshDrive(t); stage.draw(); });
}
function drawDrive(s, t) {
  const S = t.st;
  if (t.fit && s.w > 50) { t.fit = false; s.scale = Math.min(s.w / 46, s.h / 34); }
  s.center = [S.p[0] + 6 * Math.cos(S.p[2]), S.p[1] + 6 * Math.sin(S.p[2])];
  s.grid({ minor: 1, major: 5 });
  s.poly(PATH_PTS, { stroke: GREY, width: 6, closed: false, alpha: 0.35 });
  s.poly(PATH_PTS, { stroke: INK2, width: 1, closed: false, dash: [6, 6] });
  if (S.trail.length > 1) s.poly([...S.trail, [S.p[0], S.p[1]]], { stroke: t.kind === "pp" ? BLUE : GREEN, width: 1.8, closed: false });
  const I = S.info;
  if (I && t.kind === "pp") {
    // the pursuit arc from the rear axle through the goal point
    const [x, y, th] = S.p, k = I.kappa, pts = [];
    const len = Math.hypot(I.g[0] - x, I.g[1] - y);
    for (let i = 0; i <= 30; i++) { const u = (i / 30) * len * 1.05; pts.push(Math.abs(k) < 1e-6 ? [x + u * Math.cos(th), y + u * Math.sin(th)] : [x + (Math.sin(th + k * u) - Math.sin(th)) / k, y - (Math.cos(th + k * u) - Math.cos(th)) / k]); }
    s.poly(pts, { stroke: ORANGE, width: 1.5, closed: false, dash: [4, 3] });
    s.line([x, y], I.g, { color: ORANGE, width: 1, alpha: 0.5 });
    s.dot(I.g, { r: 5, color: ORANGE });
  }
  if (I && t.kind === "st") {
    s.line(I.front, I.foot, { color: RED, width: 2 });
    s.dot(I.foot, { r: 3.5, color: RED });
  }
  drawCar(s, S.p, S.d, t.kind === "pp" ? BLUE : GREEN);
  if (S.off) s.text([S.p[0], S.p[1] + 4], "left the road: unstable", { color: RED, font: "600 13px system-ui" });
  const pr = S.truePath;
  s.text(s.toWorld([12, s.h - 14]), `s = ${num(pr.s[pr.i], 0)} of ${num(pr.end, 0)} m   v = ${num(t.v, 1)} m/s`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================
// Tab 3: step response

const t3 = { off: 2, v: 10, tau: 0.15, Ld: 5, k: 2.5, fit: true, res: null, play: 0 };
const LINE = Array.from({ length: 1201 }, (_, i) => [-5 + i * 0.25, 0]);
function sim3(kind, gain) {
  const path = new Path(LINE), tp = new Path(LINE);
  let p = [0, t3.off, 0], d = 0;
  const P = [p], E = [], Dd = [];
  for (let i = 0; i < 800; i++) {
    const c = control(kind, path, p, t3.v, gain);
    const off = kind === "pp" ? 0 : L, pr = tp.project([p[0] + off * Math.cos(p[2]), p[1] + off * Math.sin(p[2])]);
    E.push(pr.e);
    d = actuator(d, c.cmd, t3.tau);
    Dd.push(d);
    p = step(p, t3.v, d); P.push(p);
    if (Math.abs(pr.e) > 8) break;
  }
  let idx = E.length;
  while (idx > 0 && Math.abs(E[idx - 1]) < 0.1) idx--;
  return { P, E, D: Dd, tIn: idx < E.length ? idx * DT : NaN, over: Math.max(0, -Math.min(...E)) / t3.off, diverged: E.length < 800 || Math.max(...E.slice(-200).map(Math.abs)) > 0.5 * t3.off };
}
function build3() { t3.res = { pp: sim3("pp", t3.Ld), st: sim3("st", t3.k) }; }
function refresh3() {
  const { pp, st } = t3.res;
  const row = (name, col, r) => [`<span style="color:${col}">${name}</span>`, r.diverged ? `<span style="color:${RED}">unstable</span>` : Number.isFinite(r.tIn) ? `within 0.1 m after ${num(r.tIn, 2)} s` : "not within 0.1 m in 8 s", r.diverged ? "" : `overshoot ${num(100 * r.over, 1)} %`];
  panel.querySelector("#st3").innerHTML = statRows([
    row(`pure pursuit, L<sub>d</sub> = ${t3.Ld} m`, BLUE, pp),
    row(`Stanley, k = ${t3.k}`, GREEN, st),
    ["lookahead time", `${num(t3.Ld / t3.v, 2)} s`, `lag ${t3.tau} s · ideal PP: 4.3 %`],
    ["Stanley's rate kv/(1+v)", `${num((t3.k * t3.v) / (1 + t3.v), 2)} /s`, "for small errors"],
  ]);
  chart(panel.querySelector("#c3"), { xmax: 8, series: [{ ys: pp.E, color: BLUE }, { ys: st.E, color: GREEN }], title: "cross-track error (m)", ymin: -Math.max(1, t3.off), ymax: Math.max(1, t3.off) });
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Step response</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Both controllers start beside a straight road, parallel to it. No noise.</p>
    <div id="sl3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="c3" style="height:130px"></canvas>
    <p class="note">With ideal steering (lag 0) pure pursuit overshoots 4.3 % for every lookahead and speed: ζ = 0.707. Add lag, and short lookaheads overshoot, then go unstable. Stanley's small-error response is a pure exponential.</p>`;
  const upd = () => { build3(); refresh3(); t3.play = 0; };
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "offset", min: 0.2, max: 4, step: 0.1, value: t3.off, unit: " m", decimals: 1, onInput: (v) => { t3.off = v; upd(); } });
  slider(sl, { label: "speed", min: 2, max: 16, step: 0.5, value: t3.v, unit: " m/s", decimals: 1, onInput: (v) => { t3.v = v; upd(); } });
  slider(sl, { label: "lag τ", min: 0, max: 0.5, step: 0.01, value: t3.tau, unit: " s", decimals: 2, onInput: (v) => { t3.tau = v; upd(); } });
  slider(sl, { label: "L<sub>d</sub>", min: 1, max: 20, step: 0.5, value: t3.Ld, unit: " m", decimals: 1, color: BLUE, onInput: (v) => { t3.Ld = v; upd(); } });
  slider(sl, { label: "k", min: 0.2, max: 10, step: 0.1, value: t3.k, decimals: 1, color: GREEN, onInput: (v) => { t3.k = v; upd(); } });
  stage.handles = [];
  caption.innerHTML = `<b>Step response</b>: <span style="color:${BLUE}">pure pursuit</span> and <span style="color:${GREEN}">Stanley</span> joining the road from an offset.`;
  hint.textContent = "Add steering lag; shorten the lookahead";
  upd();
  startLoop((dt) => { t3.play += dt; if (t3.play > 8.5) t3.play = 0; stage.draw(); });
}
function draw3(s) {
  const span = Math.max(40, t3.v * 8);
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -3, span, -5, 6); }
  s.grid({ minor: 1, major: 5 });
  s.poly([[-10, 0], [400, 0]], { stroke: GREY, width: 6, closed: false, alpha: 0.35 });
  const k = Math.round(t3.play / DT);
  for (const [r, col] of [[t3.res.pp, BLUE], [t3.res.st, GREEN]]) {
    const n = Math.min(r.P.length - 1, k);
    s.poly(r.P.slice(0, n + 1).map((p) => [p[0], p[1]]), { stroke: col, width: 1.8, closed: false });
    drawCar(s, r.P[n], r.D[Math.max(0, n - 1)] ?? 0, col);
  }
}

// ==========================================================================

stage.onDraw = (s) => [(q) => drawDrive(q, t1), (q) => drawDrive(q, t2), draw3][tab](s);
const builders = [() => buildDrive(t1), () => buildDrive(t2), buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Pure pursuit", "Stanley", "Step response"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#stanley": 1, "#step": 2 }[location.hash] ?? 0);
reportHeight();
