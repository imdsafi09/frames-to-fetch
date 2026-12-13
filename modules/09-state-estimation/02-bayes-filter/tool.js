// Bayes Lab: Lesson 9.2
//   Tab 1  "Bayes' rule"       is the door open? prior x likelihood -> posterior, reading by reading
//   Tab 2  "Histogram filter"  the corridor robot localising itself; true and assumed models; kidnapping
//   Tab 3  "Gaussians"         one predict-update cycle with Gaussians: the Kalman formulas live

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 30, center: [0, 0.4], minScale: 5 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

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
function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function sizeCanvas(cv) {
  const ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function bars(ctx, x, y, w, h, vals, colors, labels, title) {
  // a little two-bar chart in screen coords: (x, y) top-left, values in [0, 1]
  ctx.fillStyle = "#6e7781"; ctx.font = "12px system-ui"; ctx.textAlign = "center";
  ctx.fillText(title, x + w / 2, y - 8);
  ctx.strokeStyle = "#c4c9d0"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, y + h); ctx.lineTo(x + w, y + h); ctx.stroke();
  const bw = w / (vals.length * 1.6);
  vals.forEach((v, i) => {
    const bx = x + (i + 0.3) * (w / vals.length) + (w / vals.length - bw) / 2 - 0.3 * (w / vals.length) / 2;
    ctx.fillStyle = colors[i]; ctx.fillRect(bx, y + h - v * h, bw, v * h);
    ctx.fillStyle = INK; ctx.font = "600 12px system-ui"; ctx.fillText(num(v, 3), bx + bw / 2, y + h - v * h - 5);
    ctx.fillStyle = "#6e7781"; ctx.font = "11px system-ui"; ctx.fillText(labels[i], bx + bw / 2, y + h + 14);
  });
}

// ==========================================================================
// Tab 1: Bayes' rule

const t1 = { prior: 0.5, pO: 0.6, pC: 0.3, hist: [], last: null };
function belief1() { return t1.hist.length ? t1.hist[t1.hist.length - 1].p : t1.prior; }
function read(z) {
  const p = belief1(), lo = z ? t1.pO : 1 - t1.pO, lc = z ? t1.pC : 1 - t1.pC;
  const post = (lo * p) / (lo * p + lc * (1 - p));
  t1.last = { prior: p, lo, lc, post, z };
  t1.hist.push({ p: post, z });
  refresh1(); stage.draw();
}
function refresh1() {
  const p = belief1(), l = Math.log(p / (1 - p));
  const L = t1.last;
  panel.querySelector("#st1").innerHTML = statRows([
    ["P(open)", num(p, 3), `log-odds ${num(l, 2)}`],
    ["readings", t1.hist.map((h) => (h.z ? "O" : "C")).join("") || "—", `${t1.hist.length}`],
    ["each “open” adds", num(Math.log(t1.pO / t1.pC), 2), `each “closed” ${num(Math.log((1 - t1.pO) / (1 - t1.pC)), 2)}`],
    ["last update", L ? `${num(L.lo, 2)}×${num(L.prior, 3)} / (… + ${num(L.lc, 2)}×${num(1 - L.prior, 3)})` : "—", ""],
  ]);
  const xs = [0, ...t1.hist.map((_, i) => i + 1)], ys = [t1.prior, ...t1.hist.map((h) => h.p)];
  const { ctx, w, h } = sizeCanvas(panel.querySelector("#c1"));
  const n = Math.max(8, xs.length), X = (i) => 30 + (i / n) * (w - 40), Y = (v) => 12 + (1 - v) * (h - 28);
  ctx.font = "10px system-ui"; ctx.fillStyle = "#6e7781"; ctx.textAlign = "right";
  for (const v of [0, 0.5, 1]) { ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(30, Y(v)); ctx.lineTo(w - 10, Y(v)); ctx.stroke(); ctx.fillText(v, 26, Y(v) + 3); }
  ctx.strokeStyle = BLUE; ctx.lineWidth = 1.8; ctx.beginPath(); ys.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.stroke();
  ys.forEach((v, i) => { ctx.fillStyle = i === 0 ? ORANGE : t1.hist[i - 1].z ? GREEN : RED; ctx.beginPath(); ctx.arc(X(i), Y(v), 3.5, 0, 7); ctx.fill(); });
  ctx.textAlign = "left"; ctx.fillText("P(open) after each reading", 34, 10);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Is the door open?</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">posterior = likelihood × prior / normaliser. Each reading's posterior is the next one's prior.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="c1"></canvas>
    <p class="note">A reading the sensor gives as often for an open as a closed door (equal likelihoods) changes nothing. Lower the prior to 0.02 to see how much evidence a rare state needs.</p>`;
  const sl = panel.querySelector("#sl1"), reset = () => { t1.hist = []; t1.last = null; refresh1(); stage.draw(); };
  slider(sl, { label: "prior", min: 0.01, max: 0.99, step: 0.01, value: t1.prior, decimals: 2, color: ORANGE, onInput: (v) => { t1.prior = v; reset(); } });
  slider(sl, { label: "P(“open”|open)", min: 0.05, max: 0.99, step: 0.01, value: t1.pO, decimals: 2, color: GREEN, onInput: (v) => { t1.pO = v; reset(); } });
  slider(sl, { label: "P(“open”|closed)", min: 0.01, max: 0.95, step: 0.01, value: t1.pC, decimals: 2, color: RED, onInput: (v) => { t1.pC = v; reset(); } });
  const b = panel.querySelector("#b1");
  button(b, "Sensor says “open”", () => read(1), { primary: true });
  button(b, "Sensor says “closed”", () => read(0));
  button(b, "Reset", reset);
  stage.handles = [];
  caption.innerHTML = `<b>Bayes' rule</b>: the <span style="color:${ORANGE}">prior</span> times the <span style="color:${GREEN}">likelihood</span> of the last reading, normalised, gives the <span style="color:${BLUE}">posterior</span>.`;
  hint.textContent = "Take readings";
  reset();
}
function draw1(s) {
  const { ctx, w, h } = s, L = t1.last;
  const prior = L ? L.prior : t1.prior, lik = L ? [L.lo, L.lc] : [t1.pO, t1.pC], post = L ? L.post : t1.prior;
  const top = 90, bh = Math.max(80, h - top - 70), gw = Math.min(200, (w - 120) / 3);
  const xs = [(w - 3 * gw - 80) / 2, (w - 3 * gw - 80) / 2 + gw + 40, (w - 3 * gw - 80) / 2 + 2 * gw + 80];
  bars(ctx, xs[0], top, gw, bh, [prior, 1 - prior], [ORANGE, "#f0c79b"], ["open", "closed"], "prior");
  bars(ctx, xs[1], top, gw, bh, lik, [GREEN, "#9fd3bd"], ["open", "closed"], L ? `likelihood of “${L.z ? "open" : "closed"}”` : "likelihood of “open”");
  bars(ctx, xs[2], top, gw, bh, [post, 1 - post], [BLUE, "#9db4ec"], ["open", "closed"], "posterior");
  ctx.fillStyle = INK; ctx.font = "26px system-ui"; ctx.textAlign = "center";
  ctx.fillText("×", xs[1] - 20, top + bh / 2); ctx.fillText("∝", xs[2] - 20, top + bh / 2);
}

// ==========================================================================
// Tab 2: histogram filter

const N = 100, U = 2, DOORS = new Array(N).fill(false);
for (const [a, b] of [[8, 15], [28, 35], [61, 68]]) for (let i = a; i < b; i++) DOORS[i] = true;
const MODELS = [
  { name: "True models", k: [0.1, 0.8, 0.1], hit: 0.8, fa: 0.1 },
  { name: "Overconfident sensor", k: [0.1, 0.8, 0.1], hit: 0.99, fa: 0.001 },
  { name: "Overconfident motion", k: [1], hit: 0.8, fa: 0.1 },
  { name: "Cautious", k: [0.2, 0.6, 0.2], hit: 0.7, fa: 0.2 },
];
const t2 = { model: 0, eps: 0, play: 1, speed: 4, seed: 1, st: null };
function reset2() {
  const r = rng(t2.seed++ * 977);
  t2.st = { r, x: Math.floor(r() * N), bel: new Array(N).fill(1 / N), prior: null, z: null, t: 0, phase: 0, acc: 0, kidnapped: null };
}
function entropy(b) { return -b.reduce((s, p) => s + (p > 0 ? p * Math.log2(p) : 0), 0); }
function near(b, c, w = 4) { let s = 0; for (let j = -w; j <= w; j++) s += b[(((c + j) % N) + N) % N]; return s; }
function step2() {
  const S = t2.st, M = MODELS[t2.model];
  if (S.phase === 0) {
    // move (true slip) and predict
    const u = S.r();
    S.x = (S.x + U + (u < 0.1 ? -1 : u > 0.9 ? 1 : 0) + N) % N;
    const m = Math.floor(M.k.length / 2), nb = new Array(N).fill(0);
    for (let i = 0; i < N; i++) M.k.forEach((kj, j) => { nb[(i + U + j - m + N) % N] += kj * S.bel[i]; });
    for (let i = 0; i < N; i++) nb[i] = (1 - t2.eps) * nb[i] + t2.eps / N;
    S.prior = nb; S.bel = nb; S.t++;
    S.z = S.r() < (DOORS[S.x] ? 0.8 : 0.1) ? 1 : 0;
    S.phase = 1;
  } else {
    // update
    const nb = S.prior.map((p, i) => p * (S.z ? (DOORS[i] ? M.hit : M.fa) : DOORS[i] ? 1 - M.hit : 1 - M.fa));
    const sum = nb.reduce((a, b) => a + b, 0);
    S.bel = nb.map((p) => p / sum);
    S.phase = 0;
  }
  refresh2();
}
function refresh2() {
  const S = t2.st, b = S.bel;
  let mp = 0;
  b.forEach((p, i) => { if (p > b[mp]) mp = i; });
  const err = Math.min((mp - S.x + N) % N, (S.x - mp + N) % N);
  const sure = near(b, mp) > 0.9;
  panel.querySelector("#st2").innerHTML = statRows([
    ["step", `${S.t}`, S.phase === 1 ? "predicted" : "updated"],
    ["sensor", S.z === null ? "—" : S.z ? "door" : "no door", `truth: cell ${S.x}${DOORS[S.x] ? " (door)" : ""}`],
    ["best guess", `cell ${mp}`, `error ${err} cells${sure && err > 6 ? ` <span style="color:${RED}">sure and wrong</span>` : ""}`],
    ["entropy", `${num(entropy(b), 2)} bits`, `of ${num(Math.log2(N), 2)}`],
    ["P(±4 cells of truth)", num(near(b, S.x), 3), S.kidnapped !== null ? `kidnapped at step ${S.kidnapped}` : ""],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Histogram filter</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A 10 m circular corridor, 100 cells, three doors. The robot commands 2 cells per step and slips ±1 (10 % each way). Its door sensor: 80 % hits, 10 % false alarms. Below, what the <i>filter</i> assumes, and ε, the uniform floor added after each prediction.</p>
    <div class="btn-row" id="seg2"></div>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Watch one peak per door appear, then the spacing pick one. Try the overconfident sensor and wait for a false alarm. Kidnap the robot with ε = 0 and with ε = 0.01.</p>`;
  segmented(panel.querySelector("#seg2"), MODELS.map((m) => m.name), t2.model, (i) => { t2.model = i; });
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "ε", min: 0, max: 0.1, step: 0.001, value: t2.eps, decimals: 3, onInput: (v) => { t2.eps = v; } });
  slider(sl, { label: "speed", min: 1, max: 12, step: 1, value: t2.speed, unit: " /s", decimals: 0, onInput: (v) => { t2.speed = v; } });
  const b = panel.querySelector("#b2");
  const playBtn = button(b, t2.play ? "Pause" : "Play", () => { t2.play = 1 - t2.play; playBtn.textContent = t2.play ? "Pause" : "Play"; }, { primary: true });
  button(b, "Step", () => { step2(); stage.draw(); });
  button(b, "Kidnap", () => { const S = t2.st; S.x = (S.x + 35 + Math.floor(S.r() * 30)) % N; S.kidnapped = S.t; refresh2(); stage.draw(); });
  button(b, "Restart", () => { reset2(); refresh2(); stage.draw(); });
  stage.handles = [];
  caption.innerHTML = `<b>Histogram filter</b>: the belief <span style="color:${ORANGE}">after predicting</span> and <span style="color:${BLUE}">after the door sensor</span>. Doors grey, the robot ▼.`;
  hint.textContent = "Play, change the assumed models, kidnap";
  reset2(); refresh2();
  startLoop((dt) => {
    if (t2.play) { t2.st.acc += dt * t2.speed * 2; while (t2.st.acc >= 1) { t2.st.acc -= 1; step2(); } }
    stage.draw();
  });
}
function draw2(s) {
  const { ctx, w, h } = s, S = t2.st;
  const L = 40, R = w - 20, cw = (R - L) / N, top = 80, ch = 46, bt = top + ch + 40, bb = h - 40;
  // corridor
  ctx.fillStyle = "#f3f4f6"; ctx.fillRect(L, top, R - L, ch);
  ctx.fillStyle = "#c4c9d0";
  for (let i = 0; i < N; i++) if (DOORS[i]) ctx.fillRect(L + i * cw, top, cw + 0.5, ch);
  ctx.strokeStyle = INK2; ctx.strokeRect(L, top, R - L, ch);
  const rx = L + (S.x + 0.5) * cw;
  ctx.fillStyle = INK; ctx.beginPath(); ctx.moveTo(rx - 8, top - 18); ctx.lineTo(rx + 8, top - 18); ctx.lineTo(rx, top - 4); ctx.closePath(); ctx.fill();
  ctx.font = "12px system-ui"; ctx.textAlign = "left"; ctx.fillStyle = INK2;
  if (S.z !== null) ctx.fillText(`step ${S.t}: the sensor says ${S.z ? "DOOR" : "no door"}`, L, top + ch + 18);
  // belief
  const pr = S.prior || S.bel, mx = Math.max(0.1, ...pr, ...S.bel) * 1.1;
  const Y = (p) => bb - (p / mx) * (bb - bt);
  ctx.strokeStyle = "#e2e5ea"; ctx.fillStyle = "#6e7781"; ctx.font = "10px system-ui"; ctx.textAlign = "right";
  for (let v = 0; v <= mx; v += mx > 0.5 ? 0.2 : mx > 0.2 ? 0.1 : 0.05) { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(R, Y(v)); ctx.stroke(); ctx.fillText(num(v, 2), L - 4, Y(v) + 3); }
  ctx.fillStyle = "rgba(217,130,43,.35)";
  pr.forEach((p, i) => ctx.fillRect(L + i * cw, Y(p), cw, bb - Y(p)));
  if (S.phase === 0) { ctx.fillStyle = BLUE; S.bel.forEach((p, i) => ctx.fillRect(L + i * cw + cw * 0.2, Y(p), cw * 0.6, bb - Y(p))); }
  ctx.strokeStyle = INK; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(rx, bt - 6); ctx.lineTo(rx, bb); ctx.stroke(); ctx.setLineDash([]);
  ctx.textAlign = "center"; ctx.fillStyle = "#6e7781";
  for (let i = 0; i <= N; i += 20) ctx.fillText(`${i / 10} m`, L + i * cw, bb + 14);
}

// ==========================================================================
// Tab 3: Gaussians

const t3 = { m: -3, s: 1.5, u: 2, q: 1, z: 1.5, r: 1, fit: true };
const pdf = (x, m, v) => Math.exp((-0.5 * (x - m) ** 2) / v) / Math.sqrt(2 * Math.PI * v);
function cycle() {
  const mp = t3.m + t3.u, vp = t3.s ** 2 + t3.q ** 2, R = t3.r ** 2;
  const v = 1 / (1 / vp + 1 / R), m = v * (mp / vp + t3.z / R), K = vp / (vp + R);
  return { mp, vp, R, v, m, K };
}
function refresh3() {
  const c = cycle();
  panel.querySelector("#st3").innerHTML = statRows([
    ["belief", `N(${num(t3.m, 2)}, ${num(t3.s ** 2, 2)})`, "mean, variance"],
    [`<span style="color:${PURPLE}">predict</span>`, `N(${num(c.mp, 2)}, ${num(c.vp, 2)})`, "m + u, v + q²"],
    [`<span style="color:${BLUE}">update</span>`, `N(${num(c.m, 2)}, ${num(c.v, 3)})`, "precisions add"],
    ["gain K = v⁻/(v⁻+r²)", num(c.K, 3), `m = m⁻ + K(z − m⁻)`],
  ]);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Bayes with Gaussians</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Belief N(m, σ²); move u with noise σ q; sensor noise σ r. Predict: move by u with noise q, so the means add and the variances add. Update: multiply by the measurement's Gaussian, so the precisions (1/variance) add.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">Drag the orange and green dots. The posterior always lies between prediction and measurement, nearer the narrower one, and is narrower than both. That weighting, K, is the Kalman gain of Lesson 9.3. “Next cycle” makes the posterior the new belief.</p>`;
  const sl = panel.querySelector("#sl3"), upd = () => { refresh3(); stage.draw(); };
  const sS = slider(sl, { label: "σ", min: 0.2, max: 4, step: 0.05, value: t3.s, decimals: 2, color: ORANGE, onInput: (v) => { t3.s = v; upd(); } });
  slider(sl, { label: "u", min: -5, max: 5, step: 0.1, value: t3.u, decimals: 1, color: PURPLE, onInput: (v) => { t3.u = v; upd(); } });
  slider(sl, { label: "q", min: 0, max: 3, step: 0.05, value: t3.q, decimals: 2, color: PURPLE, onInput: (v) => { t3.q = v; upd(); } });
  slider(sl, { label: "r", min: 0.2, max: 4, step: 0.05, value: t3.r, decimals: 2, color: GREEN, onInput: (v) => { t3.r = v; upd(); } });
  button(panel.querySelector("#b3"), "Next cycle", () => {
    const c = cycle();
    t3.m = clamp(c.m, -9, 9); t3.s = Math.sqrt(c.v); sS.set(t3.s);
    t3.z = clamp(t3.m + t3.u + (Math.random() * 2 - 1) * t3.r * 1.5, -9.5, 9.5);
    upd();
  }, { primary: true });
  stage.handles = [];
  stage.addHandle({ get: () => [t3.m, 0], set: ([x]) => { t3.m = clamp(x, -9.5, 9.5); upd(); }, color: ORANGE });
  stage.addHandle({ get: () => [t3.z, 0], set: ([x]) => { t3.z = clamp(x, -9.5, 9.5); upd(); }, color: GREEN });
  caption.innerHTML = `<b>One cycle</b>: <span style="color:${ORANGE}">belief</span> → <span style="color:${PURPLE}">predicted</span>, × <span style="color:${GREEN}">measurement</span> → <span style="color:${BLUE}">posterior</span>.`;
  hint.textContent = "Drag the belief and the measurement";
  upd();
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -10.5, 10.5, -1.8, 13.5, 0.96); }
  const c = cycle(), Y = 10, CAP = 12.5;  // density -> world height scale
  s.line([-10, 0], [10, 0], { color: INK2, width: 1 });
  for (let x = -10; x <= 10; x += 2) { s.line([x, 0], [x, -0.25], { color: INK2, width: 1 }); s.text([x, -0.75], String(x), { color: "#6e7781", font: "11px system-ui", align: "center" }); }
  const curve = (m, v, color, width, dash, fill) => {
    const pts = [];
    for (let i = 0; i <= 300; i++) { const x = -10 + (20 * i) / 300; pts.push([x, Math.min(CAP, Y * pdf(x, m, v))]); }
    if (fill) s.poly([[-10, 0], ...pts, [10, 0]], { fill: color, stroke: color, alpha: 0.12, width: 0 });
    s.poly(pts, { stroke: color, width, closed: false, dash });
  };
  curve(t3.m, t3.s ** 2, ORANGE, 1.8);
  curve(c.mp, c.vp, PURPLE, 1.8, [6, 4]);
  curve(t3.z, c.R, GREEN, 1.8);
  curve(c.m, c.v, BLUE, 2.6, null, true);
  if (Math.abs(t3.u) > 0.05) s.arrow([t3.m, 0.7], [c.mp, 0.7], { color: PURPLE, width: 1.5, head: 8 });
  s.line([c.m, 0], [c.m, Math.min(CAP, Y * pdf(c.m, c.m, c.v))], { color: BLUE, width: 1, dash: [3, 3] });
  s.text([c.m, -1.4], `posterior ${num(c.m, 2)}`, { color: BLUE, font: "600 11px system-ui", align: "center" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Bayes' rule", "Histogram filter", "Gaussians"], (i) => {
  stopLoop();
  tab = i;
  t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#histogram": 1, "#gaussians": 2 }[location.hash] ?? 0);
reportHeight();
