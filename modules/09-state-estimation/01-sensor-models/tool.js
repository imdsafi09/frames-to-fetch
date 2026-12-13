// Sensor Lab: Lesson 9.1
//   Tab 1  "Gyro"         a gyro at rest from its noise parameters: Allan deviation and heading drift
//   Tab 2  "Tilt fusion"  a swinging board: gyro, accelerometer and a complementary filter, live
//   Tab 3  "Lidar"        a scan in a mapped room, scored by a plain Gaussian and by the beam model

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 50, center: [5, 3], minScale: 5 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const DEG = Math.PI / 180, G = 9.81;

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
function gauss(seed) {
  let a = seed >>> 0, spare = null;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const g = () => { if (spare !== null) { const s = spare; spare = null; return s; } let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0); const f = Math.sqrt((-2 * Math.log(r)) / r); spare = y * f; return x * f; };
  g.u = u;
  return g;
}
function sizeCanvas(cv) {
  const ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
/** A small line chart in a panel canvas. series: [{xs, ys, color, dash, width}] */
function chart(cv, { x0, x1, y0, y1, series, title, xlabel, ticks = [] }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 34, Bm = 16, T = 14;
  const X = (x) => Lm + ((x - x0) / (x1 - x0)) * (w - Lm - 8), Y = (y) => T + (1 - (clamp(y, y0, y1) - y0) / (y1 - y0)) * (h - Bm - T);
  ctx.font = "10px system-ui"; ctx.textAlign = "right"; ctx.lineWidth = 1;
  for (const v of ticks) { ctx.strokeStyle = v === 0 ? "#c4c9d0" : "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke(); ctx.fillStyle = "#6e7781"; ctx.fillText(num(v, Math.abs(v) < 10 && v % 1 ? 1 : 0), Lm - 3, Y(v) + 3); }
  for (const { xs, ys, color, dash, width } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width ?? 1.5; ctx.setLineDash(dash ?? []); ctx.beginPath();
    ys.forEach((y, i) => (i ? ctx.lineTo(X(xs[i]), Y(y)) : ctx.moveTo(X(xs[i]), Y(y))));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 10);
  ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3);
}

// ==========================================================================
// Tab 1: gyro

const t1 = { N: 0.01, sb: 0.001, K: 1e-4, bias: 0.25, seed: 1, res: null };
function gyroRecord(n, dt, g, withBias) {
  const r = new Float64Array(n), phi = Math.exp(-dt / 100), q = t1.sb * Math.sqrt(1 - phi * phi);
  let gm = t1.sb * g(), rw = 0;
  const wn = t1.N / Math.sqrt(dt), kq = t1.K * Math.sqrt(dt);
  for (let k = 0; k < n; k++) {
    gm = phi * gm + q * g();
    rw += kq * g();
    r[k] = wn * g() + gm + rw + (withBias ? t1.bias : 0);
  }
  return r; // °/s
}
function allan(rate, dt) {
  const n = rate.length, taus = [], adev = [];
  let last = 0;
  for (let i = 0; i <= 40; i++) {
    const m = Math.round(Math.pow(n / 9, i / 40));
    if (m <= last) continue;
    last = m;
    const K = Math.floor(n / m);
    let prev = null, acc = 0;
    for (let k = 0; k < K; k++) {
      let s = 0;
      for (let j = k * m; j < (k + 1) * m; j++) s += rate[j];
      s /= m;
      if (prev !== null) acc += (s - prev) ** 2;
      prev = s;
    }
    taus.push(m * dt); adev.push(Math.sqrt((0.5 * acc) / (K - 1)));
  }
  return { taus, adev };
}
function allanParams(taus, adev) {
  const lt = taus.map(Math.log), la = adev.map(Math.log), n = taus.length;
  const sl = la.map((_, i) => (i === 0 ? (la[1] - la[0]) / (lt[1] - lt[0]) : i === n - 1 ? (la[i] - la[i - 1]) / (lt[i] - lt[i - 1]) : (la[i + 1] - la[i - 1]) / (lt[i + 1] - lt[i - 1])));
  let i = 0, j = 0;
  sl.forEach((s, k) => { if (Math.abs(s + 0.5) < Math.abs(sl[i] + 0.5)) i = k; if (Math.abs(s - 0.5) < Math.abs(sl[j] - 0.5)) j = k; });
  const mn = Math.min(...adev);
  return { N: adev[i] * Math.sqrt(taus[i]), B: mn / 0.664, K: adev[j] * Math.sqrt(3 / taus[j]), tmin: taus[adev.indexOf(mn)], maxSlope: Math.max(...sl) };
}
function compute1() {
  const g = gauss(t1.seed * 7919 + 3), dt = 0.05;
  const rec = gyroRecord(Math.round(3 * 3600 / dt), dt, g, false);
  const al = allan(rec, dt);
  const p = allanParams(al.taus, al.adev);
  // heading drift: 10 s still calibration, then 600 s
  const d2 = 0.1, run = gyroRecord(Math.round(610 / d2), d2, g, true);
  let cal = 0;
  for (let k = 0; k < 100; k++) cal += run[k];
  cal /= 100;
  const ts = [], raw = [], fixed = [], env = [];
  let hr = 0, hc = 0;
  for (let k = 100; k < run.length; k++) {
    hr += run[k] * d2; hc += (run[k] - cal) * d2;
    if (k % 10 === 0) { const t = (k - 100) * d2; ts.push(t); raw.push(hr); fixed.push(hc); env.push(t1.N * Math.sqrt(t)); }
  }
  t1.res = { ...al, p, ts, raw, fixed, env };
}
function refresh1() {
  const { p, ts, raw, fixed, env } = t1.res, n = ts.length - 1;
  panel.querySelector("#st1").innerHTML = statRows([
    ["read off the plot", "set", ""],
    [`N = ${num(p.N, 4)} °/s/√Hz`, `${num(t1.N, 4)}`, `${num(p.N * 60, 2)} °/√h`],
    [`B = ${num(p.B * 3600, 1)} °/h`, `bias σ ${num(t1.sb * 3600, 1)} °/h`, `floor at τ ≈ ${num(p.tmin, 0)} s`],
    [`K = ${p.maxSlope > 0.3 ? num(p.K * 1e4, 2) + "e−4" : "—"} °/s/√s`, `${num(t1.K * 1e4, 2)}e−4`, p.maxSlope > 0.3 ? "from the +½ slope" : "no +½ slope in 3 h"],
    ["heading after 600 s", `raw ${num(raw[n], 1)}°`, `calibrated ${num(fixed[n], 2)}°`],
  ]);
  const ylim = Math.max(1, ...fixed.map(Math.abs), ...env) * 1.2;
  chart(panel.querySelector("#c1"), {
    x0: 0, x1: 600, y0: -ylim, y1: ylim, ticks: [-ylim / 1.2, 0, ylim / 1.2].map((v) => Math.round(v * 10) / 10), xlabel: "time (s)", title: "heading at rest after 10 s calibration (°)",
    series: [{ xs: ts, ys: env, color: ORANGE, dash: [4, 3], width: 1 }, { xs: ts, ys: env.map((v) => -v), color: ORANGE, dash: [4, 3], width: 1 }, { xs: ts, ys: fixed, color: BLUE }],
  });
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Gyro at rest</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Three hours of a gyro sitting still, simulated from its noise parameters. Its Allan deviation separates them.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="c1"></canvas>
    <div class="key"><span><i style="background:${BLUE}"></i>calibrated heading</span><span><i style="background:${ORANGE}"></i>±N√t (white noise alone)</span></div>
    <p class="note">“Wander” is the bias instability, “bias₀” the turn-on bias that calibration removes. Slope −½: white noise, read at τ = 1 s. Flat floor: bias instability. Slope +½: rate random walk, read at τ = 3 s. Raise the bias wander and watch the calibrated heading drift beyond the N√t envelope.</p>`;
  const sl = panel.querySelector("#sl1"), upd = () => { compute1(); refresh1(); stage.draw(); };
  slider(sl, { label: "N", min: 0.002, max: 0.05, step: 0.001, value: t1.N, unit: " °/s/√Hz", decimals: 3, color: ORANGE, onInput: (v) => { t1.N = v; upd(); } });
  slider(sl, { label: "wander", min: 0, max: 0.005, step: 0.0001, value: t1.sb, unit: " °/s", decimals: 4, color: GREEN, onInput: (v) => { t1.sb = v; upd(); } });
  slider(sl, { label: "K", min: 0, max: 0.0005, step: 0.00001, value: t1.K, unit: " °/s/√s", decimals: 5, color: PURPLE, onInput: (v) => { t1.K = v; upd(); } });
  slider(sl, { label: "bias₀", min: 0, max: 1, step: 0.01, value: t1.bias, unit: " °/s", decimals: 2, onInput: (v) => { t1.bias = v; upd(); } });
  button(panel.querySelector("#b1"), "New recording", () => { t1.seed++; upd(); });
  stage.handles = [];
  caption.innerHTML = `<b>Allan deviation</b> of the simulated gyro (<span style="color:${BLUE}">dots</span>), with the lines read off it: <span style="color:${ORANGE}">N/√τ</span>, <span style="color:${GREEN}">0.664 B</span> and <span style="color:${PURPLE}">K√(τ/3)</span>.`;
  hint.textContent = "Change the noise parameters";
  upd();
}
function draw1(s) {
  const { ctx, w, h } = s, { taus, adev, p } = t1.res;
  const L = 58, R = w - 18, T = 54, B = h - 40;
  const lx0 = -1.5, lx1 = 4.2, ys = adev.map((a) => Math.log10(a * 3600));
  const ly0 = Math.floor(Math.min(...ys, Math.log10(0.664 * p.B * 3600)) - 0.3), ly1 = Math.ceil(Math.max(...ys) + 0.2);
  const X = (lt) => L + ((lt - lx0) / (lx1 - lx0)) * (R - L), Y = (ly) => B - ((clamp(ly, ly0 - 0.5, ly1 + 0.5) - ly0) / (ly1 - ly0)) * (B - T);
  ctx.save();
  ctx.beginPath(); ctx.rect(L, T, R - L, B - T); ctx.clip();
  ctx.lineWidth = 1;
  for (let d = Math.floor(lx0); d <= lx1; d++) for (let m = 1; m < 10; m++) { const x = X(d + Math.log10(m)); ctx.strokeStyle = m === 1 ? "#d5d9df" : "#eef0f3"; ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, B); ctx.stroke(); }
  for (let d = ly0; d <= ly1; d++) for (let m = 1; m < 10; m++) { const y = Y(d + Math.log10(m)); ctx.strokeStyle = m === 1 ? "#d5d9df" : "#eef0f3"; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(R, y); ctx.stroke(); }
  const line = (f, color) => { ctx.strokeStyle = color; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.4; ctx.beginPath(); for (let i = 0; i <= 60; i++) { const lt = lx0 + ((lx1 - lx0) * i) / 60, v = f(Math.pow(10, lt)); const y = Y(Math.log10(Math.max(v, 1e-9) * 3600)); i ? ctx.lineTo(X(lt), y) : ctx.moveTo(X(lt), y); } ctx.stroke(); ctx.setLineDash([]); };
  line((t) => p.N / Math.sqrt(t), ORANGE);
  line(() => 0.664 * p.B, GREEN);
  if (p.maxSlope > 0.3) line((t) => p.K * Math.sqrt(t / 3), PURPLE);
  ctx.strokeStyle = BLUE; ctx.lineWidth = 1.8; ctx.beginPath();
  taus.forEach((t, i) => (i ? ctx.lineTo(X(Math.log10(t)), Y(ys[i])) : ctx.moveTo(X(Math.log10(t)), Y(ys[i]))));
  ctx.stroke();
  ctx.fillStyle = BLUE;
  taus.forEach((t, i) => { ctx.beginPath(); ctx.arc(X(Math.log10(t)), Y(ys[i]), 2.6, 0, 7); ctx.fill(); });
  ctx.restore();
  ctx.strokeStyle = "#c4c9d0"; ctx.strokeRect(L, T, R - L, B - T);
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "center";
  for (let d = Math.ceil(lx0); d <= lx1; d++) ctx.fillText(d >= 0 ? String(10 ** d) : `0.${"0".repeat(-d - 1)}1`, X(d), B + 14);
  ctx.fillText("averaging time τ (s)", (L + R) / 2, B + 30);
  ctx.textAlign = "right";
  for (let d = ly0; d <= ly1; d++) ctx.fillText(d >= 0 ? String(10 ** d) : `0.${"0".repeat(-d - 1)}1`, L - 5, Y(d) + 4);
  ctx.save(); ctx.translate(16, (T + B) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("σ(τ) (°/h)", 0, 0); ctx.restore();
}

// ==========================================================================
// Tab 2: tilt fusion

const t2 = { alpha: 0.98, bias: 0.3, vib: 0.5, shoves: 1, g: gauss(5), st: null };
const DT2 = 0.01, WIN = 30;
function reset2() {
  t2.st = { t: 0, gyro: 0, comp: 0, buf: [], pulses: [], nextShove: 3 };
}
function trueTilt(t) { return 20 * Math.sin(0.4 * t) + 10 * Math.sin(1.3 * t); }
function trueRate(t) { return 20 * 0.4 * Math.cos(0.4 * t) + 10 * 1.3 * Math.cos(1.3 * t); }
function advance2(dt) {
  const S = t2.st, g = t2.g;
  for (let k = 0; k < Math.round(dt / DT2); k++) {
    S.t += DT2;
    const t = S.t, th = trueTilt(t) * DEG;
    if (t2.shoves && t > S.nextShove) { S.pulses.push({ c: t + 0.3, a: (g.u() < 0.5 ? -1 : 1) * 3 }); S.nextShove = t + 3 + 5 * g.u(); }
    let push = 0;
    for (const p of S.pulses) push += p.a * Math.exp(-0.5 * ((t - p.c) / 0.2) ** 2);
    S.pulses = S.pulses.filter((p) => p.c > t - 1);
    const w = trueRate(t) + t2.bias + 0.1 * g();
    const ax = -G * Math.sin(th) + push + t2.vib * g(), az = G * Math.cos(th) + t2.vib * g();
    const acc = Math.atan2(-ax, az) / DEG;
    S.gyro += w * DT2;
    S.comp = t2.alpha * (S.comp + w * DT2) + (1 - t2.alpha) * acc;
    S.buf.push([t, trueTilt(t), S.gyro, acc, S.comp]);
  }
  while (S.buf.length && S.buf[0][0] < S.t - WIN) S.buf.shift();
}
function refresh2() {
  const b = t2.st.buf;
  if (!b.length) return;
  const rms = (j) => Math.sqrt(b.reduce((s, r) => s + (r[j] - r[1]) ** 2, 0) / b.length);
  const tau = (t2.alpha * DT2) / (1 - t2.alpha);
  panel.querySelector("#st2").innerHTML = statRows([
    ["RMS error, last 30 s", "", ""],
    [`<span style="color:${RED}">gyro alone</span>`, `${num(rms(2), 2)}°`, "drifts with the bias"],
    [`<span style="color:${GREY}">accelerometer</span>`, `${num(rms(3), 2)}°`, "noisy, shoved"],
    [`<span style="color:${BLUE}">complementary</span>`, `${num(rms(4), 2)}°`, `τ = ${num(tau, 2)} s`],
    ["steady bias error bτ", `${num(t2.bias * tau, 2)}°`, ""],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Tilt fusion</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A board swings at 100 Hz sampling. θ̂ ← α(θ̂ + ω dt) + (1 − α) θ<sub>acc</sub>: the gyro over short times, the accelerometer over long ones.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="seg2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Small α follows the accelerometer, shoves and all. α near 1 trusts the gyro, and its bias builds a steady error bτ. Find the α with the smallest error, then double the vibration and look again.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "α", min: 0.8, max: 0.999, step: 0.001, value: t2.alpha, decimals: 3, color: BLUE, onInput: (v) => { t2.alpha = v; } });
  slider(sl, { label: "gyro bias", min: 0, max: 1, step: 0.01, value: t2.bias, unit: " °/s", decimals: 2, color: RED, onInput: (v) => { t2.bias = v; } });
  slider(sl, { label: "vibration", min: 0, max: 2, step: 0.05, value: t2.vib, unit: " m/s²", decimals: 2, onInput: (v) => { t2.vib = v; } });
  segmented(panel.querySelector("#seg2"), ["No shoves", "Shoves every few seconds"], t2.shoves, (i) => { t2.shoves = i; });
  button(panel.querySelector("#b2"), "Shove now", () => { t2.st.pulses.push({ c: t2.st.t + 0.3, a: 3 }); });
  button(panel.querySelector("#b2"), "Reset", () => reset2());
  stage.handles = [];
  caption.innerHTML = `<b>Tilt</b>: <span style="color:${INK}">true</span>, <span style="color:${RED}">gyro alone</span>, <span style="color:${GREY}">accelerometer alone</span> and the <span style="color:${BLUE}">complementary filter</span>, over the last 30 s.`;
  hint.textContent = "Tune α; shove the board";
  reset2();
  let fr = 0;
  startLoop((dt) => { advance2(dt); if (fr++ % 8 === 0) refresh2(); stage.draw(); });
}
function draw2(s) {
  const { ctx, w, h } = s, S = t2.st;
  const bx = Math.min(170, w * 0.24), L = bx * 2 - 10, R = w - 14, T = 40, B = h - 34;
  const X = (t) => L + ((t - (S.t - WIN)) / WIN) * (R - L), Y = (a) => (T + B) / 2 - (clamp(a, -50, 50) / 50) * ((B - T) / 2);
  // strip chart
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.font = "10px system-ui"; ctx.fillStyle = "#6e7781"; ctx.textAlign = "right";
  for (const a of [-40, -20, 0, 20, 40]) { ctx.beginPath(); ctx.moveTo(L, Y(a)); ctx.lineTo(R, Y(a)); ctx.stroke(); ctx.fillText(`${a}°`, L - 4, Y(a) + 3); }
  ctx.textAlign = "center";
  ctx.fillText("last 30 s", (L + R) / 2, B + 22);
  const trace = (j, color, width) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); S.buf.forEach((r, i) => (i ? ctx.lineTo(X(r[0]), Y(r[j])) : ctx.moveTo(X(r[0]), Y(r[j])))); ctx.stroke(); };
  ctx.save(); ctx.beginPath(); ctx.rect(L, T - 4, R - L, B - T + 8); ctx.clip();
  trace(3, "rgba(154,162,173,.7)", 0.8); trace(1, INK, 2.2); trace(2, RED, 1.2); trace(4, BLUE, 1.6);
  ctx.restore();
  // the board
  const last = S.buf[S.buf.length - 1];
  if (!last) return;
  const cx = bx, cy = (T + B) / 2, len = bx * 0.8;
  const board = (a, color, width, dash) => { const c = Math.cos(a * DEG), si = Math.sin(a * DEG); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath(); ctx.moveTo(cx - len * c, cy + len * si); ctx.lineTo(cx + len * c, cy - len * si); ctx.stroke(); ctx.setLineDash([]); };
  board(last[1], INK, 7); board(last[3], GREY, 1.5, [3, 3]); board(last[2], RED, 1.5, [6, 3]); board(last[4], BLUE, 2.5);
  ctx.fillStyle = INK; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx - 12, cy + 26); ctx.lineTo(cx + 12, cy + 26); ctx.closePath(); ctx.fill();
  ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.fillText(`true ${num(last[1], 1)}°  ·  estimate ${num(last[4], 1)}°`, cx, cy + 46);
}

// ==========================================================================
// Tab 3: lidar

const WALLS = [[[0, 0], [10, 0]], [[10, 0], [10, 6]], [[10, 6], [0, 6]], [[0, 6], [0, 0]], [[6, 0], [6, 2.2]], [[6, 3.8], [6, 6]], [[2, 4.5], [3.5, 4.5]]];
const ZMAX = 8, NB = 90, LAM = 0.5;
const t3 = { pose: [3, 2.5, 0.3], people: [[4.6, 3.2, 0.25], [2.0, 1.2, 0.2]], out: 0.06, sig: 0.05, axis: 0, fit: true, res: null };
function cast(px, py, ang, circles = []) {
  const dx = Math.cos(ang), dy = Math.sin(ang);
  let best = ZMAX;
  for (const [[ax, ay], [bx, by]] of WALLS) {
    const ex = bx - ax, ey = by - ay, den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-12) continue;
    const t = ((ax - px) * ey - (ay - py) * ex) / den, u = ((ax - px) * dy - (ay - py) * dx) / den;
    if (t > 1e-9 && u >= 0 && u <= 1) best = Math.min(best, t);
  }
  for (const [cx, cy, r] of circles) {
    const fx = px - cx, fy = py - cy, b = fx * dx + fy * dy, disc = b * b - (fx * fx + fy * fy - r * r);
    if (disc >= 0 && -b - Math.sqrt(disc) > 1e-9) best = Math.min(best, -b - Math.sqrt(disc));
  }
  return best;
}
const BEAM = Array.from({ length: NB }, (_, i) => -Math.PI + (2 * Math.PI * i) / NB);
const erf = (x) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-x * x); return x >= 0 ? y : -y; };
const Phi = (x) => 0.5 * (1 + erf(x / Math.SQRT2));
function pMix(z, ze) {
  const s = t3.sig, eta = Phi((ZMAX - ze) / s) - Phi(-ze / s);
  const hit = Math.exp(-0.5 * ((z - ze) / s) ** 2) / (s * Math.sqrt(2 * Math.PI)) / eta;
  const short = z <= ze ? (LAM * Math.exp(-LAM * z)) / (1 - Math.exp(-LAM * ze)) : 0;
  return 0.8 * hit + 0.1 * short + 0.05 * (z >= ZMAX ? 1 : 0) + 0.05 * (z < ZMAX ? 1 / ZMAX : 0);
}
function compute3() {
  const g = gauss(42), [px, py, pth] = t3.pose;
  const z = [], kind = [];
  for (let i = 0; i < NB; i++) {
    const a = pth + BEAM[i], clean = cast(px, py, a, t3.people), mapped = cast(px, py, a);
    const u = g.u(), n = g(), r = g.u();
    let zi = clean >= ZMAX ? ZMAX : clean + 0.03 * n, k = clean < mapped - 0.05 ? 1 : 0;
    if (u < t3.out * 0.6) { zi = ZMAX; k = 2; } else if (u < t3.out) { zi = r * ZMAX; k = 3; }
    z.push(clamp(zi, 0, ZMAX)); kind.push(k);
  }
  const span = t3.axis === 2 ? 0.2 : 0.5, offs = [], LG = [], LM = [];
  for (let j = -40; j <= 40; j++) {
    const o = (span * j) / 40, p = [...t3.pose];
    p[t3.axis] += o;
    let lg = 0, lm = 0;
    for (let i = 0; i < NB; i++) {
      const ze = cast(p[0], p[1], p[2] + BEAM[i]);
      lg += -0.5 * ((z[i] - ze) / t3.sig) ** 2;
      lm += Math.log(pMix(z[i], ze));
    }
    offs.push(o); LG.push(lg); LM.push(lm);
  }
  const am = (A) => A.indexOf(Math.max(...A));
  t3.res = { z, kind, offs, LG, LM, bg: offs[am(LG)], bm: offs[am(LM)] };
}
function refresh3() {
  const { offs, LG, LM, bg, bm, kind } = t3.res, rad = t3.axis === 2;
  const f = (v) => (rad ? `${num(v / DEG, 1)}°` : `${num(v * 100, 0)} cm`);
  const cnt = (k) => kind.filter((x) => x === k).length;
  panel.querySelector("#st3").innerHTML = statRows([
    ["beams", `${cnt(1)} hit people`, `${cnt(2)} no return · ${cnt(3)} random`],
    [`<span style="color:${RED}">plain Gaussian</span>`, `best pose off by ${f(bg)}`, ""],
    [`<span style="color:${BLUE}">beam model</span>`, `best pose off by ${f(bm)}`, ""],
  ]);
  const sc = (A) => { const mx = Math.max(...A), mn = Math.min(...A); return A.map((v) => (v - mx) / (mx - mn || 1)); };
  const xs = offs.map((o) => (rad ? o / DEG : o * 100));
  chart(panel.querySelector("#c3"), {
    x0: xs[0], x1: xs[xs.length - 1], y0: -1.05, y1: 0.05, ticks: [-1, -0.5, 0], xlabel: rad ? "heading offset (°)" : `${t3.axis ? "y" : "x"} offset (cm)`, title: "log-likelihood, scaled to its own range",
    series: [{ xs: [0, 0], ys: [-1.05, 0.05], color: "#c4c9d0", width: 1 }, { xs, ys: sc(LG), color: RED }, { xs, ys: sc(LM), color: BLUE }],
  });
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Lidar beam model</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A 90-beam scan in a mapped room. The people aren't in the map. Poses near the truth are scored against the map, one coordinate at a time.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="seg3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="c3"></canvas>
    <p class="note">Drag the robot, its heading and the people. The beam model (hit, short, max, random) shrugs off beams that hit people or return nothing; the plain Gaussian bends the pose to explain them.</p>`;
  const sl = panel.querySelector("#sl3"), upd = () => { compute3(); refresh3(); stage.draw(); };
  slider(sl, { label: "outliers", min: 0, max: 0.3, step: 0.01, value: t3.out, decimals: 2, onInput: (v) => { t3.out = v; upd(); } });
  slider(sl, { label: "σ<sub>hit</sub>", min: 0.02, max: 0.3, step: 0.01, value: t3.sig, unit: " m", decimals: 2, onInput: (v) => { t3.sig = v; upd(); } });
  segmented(panel.querySelector("#seg3"), ["Score x", "Score y", "Score heading"], t3.axis, (i) => { t3.axis = i; upd(); });
  stage.handles = [];
  const P = t3.pose;
  stage.addHandle({ get: () => [P[0], P[1]], set: ([x, y]) => { P[0] = clamp(x, 0.3, 9.7); P[1] = clamp(y, 0.3, 5.7); upd(); }, color: INK });
  stage.addHandle({ get: () => [P[0] + 0.8 * Math.cos(P[2]), P[1] + 0.8 * Math.sin(P[2])], set: ([x, y]) => { P[2] = Math.atan2(y - P[1], x - P[0]); upd(); }, color: INK2, ring: true, radius: 6 });
  for (const q of t3.people) stage.addHandle({ get: () => [q[0], q[1]], set: ([x, y]) => { q[0] = clamp(x, 0.3, 9.7); q[1] = clamp(y, 0.3, 5.7); upd(); }, color: ORANGE });
  caption.innerHTML = `<b>Lidar</b>: beams that <span style="color:${BLUE}">hit the map</span>, <span style="color:${ORANGE}">hit a person</span>, <span style="color:${RED}">return nothing</span> or are <span style="color:${PURPLE}">random</span>. Ghosts: the best pose by the <span style="color:${RED}">plain Gaussian</span> and by the <span style="color:${BLUE}">beam model</span>.`;
  hint.textContent = "Drag the robot and the people";
  upd();
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -0.5, 10.5, -0.4, 7.9, 0.95); }
  s.grid({ minor: 0.5, major: 1, labels: false });
  for (const [a, b] of WALLS) s.line(a, b, { color: INK, width: 3 });
  for (const [cx, cy, r] of t3.people) s.poly(Array.from({ length: 24 }, (_, i) => [cx + r * Math.cos((i * Math.PI) / 12), cy + r * Math.sin((i * Math.PI) / 12)]), { fill: ORANGE, stroke: ORANGE, alpha: 0.4 });
  const { z, kind, bg, bm } = t3.res, [px, py, pth] = t3.pose, cols = [BLUE, ORANGE, RED, PURPLE];
  for (let i = 0; i < NB; i++) {
    const a = pth + BEAM[i], e = [px + z[i] * Math.cos(a), py + z[i] * Math.sin(a)];
    if (kind[i] === 2) s.line([px, py], e, { color: RED, width: 0.8, dash: [3, 4], alpha: 0.6 });
    else { s.line([px, py], e, { color: cols[kind[i]], width: 0.5, alpha: 0.15 }); s.dot(e, { r: 2.6, color: cols[kind[i]] }); }
  }
  const ghost = (off, color) => {
    const p = [...t3.pose]; p[t3.axis] += off;
    const c = Math.cos(p[2]), si = Math.sin(p[2]);
    s.poly([[p[0] + 0.35 * c, p[1] + 0.35 * si], [p[0] - 0.2 * c - 0.2 * si, p[1] - 0.2 * si + 0.2 * c], [p[0] - 0.2 * c + 0.2 * si, p[1] - 0.2 * si - 0.2 * c]], { stroke: color, width: 2, fill: null });
  };
  ghost(bg, RED); ghost(bm, BLUE);
  const c = Math.cos(pth), si = Math.sin(pth);
  s.poly([[px + 0.35 * c, py + 0.35 * si], [px - 0.2 * c - 0.2 * si, py - 0.2 * si + 0.2 * c], [px - 0.2 * c + 0.2 * si, py - 0.2 * si - 0.2 * c]], { fill: INK, stroke: INK, alpha: 0.85 });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Gyro", "Tilt fusion", "Lidar"], (i) => {
  stopLoop();
  tab = i;
  t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#tilt": 1, "#lidar": 2 }[location.hash] ?? 0);
reportHeight();
