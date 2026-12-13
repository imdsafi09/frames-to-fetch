// Newton Lab: Lesson 3.2
//   Tab 1  "Newton steps"     step Newton–Raphson (or the Jacobian transpose) by hand: the linear prediction vs the real move
//   Tab 2  "Basins"           which solution each starting configuration of the 2R arm leads to, and the 2-cycles
//   Tab 3  "Pseudo-inverse"   a redundant 3R arm: the minimum-norm step, and the null space you can add to it

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { matrix, num, slider, tabs, button, segmented, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 400, center: [0.2, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const eq = (...parts) => `<div class="eq"><span>${parts.join("")}</span></div>`;
let cancelAnim = () => {};
let tab = 0;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => Math.hypot(...v);
const dir = (t) => [Math.cos(t), Math.sin(t)];

// ------------------------------------------------------------------ kinematics
function chain(q, L) {
  let a = 0, p = [0, 0];
  const pts = [p];
  q.forEach((qi, i) => { a += qi; p = add(p, dir(a), L[i]); pts.push(p); });
  return pts;
}
const fk = (q, L) => chain(q, L)[q.length];

/** 2 × n Jacobian: column i is the vector from joint i to the tip, turned by 90°. */
function jac(q, L) {
  const P = chain(q, L), tip = P[q.length];
  const cols = q.map((_, i) => { const r = sub(tip, P[i]); return [-r[1], r[0]]; });
  return [cols.map((c) => c[0]), cols.map((c) => c[1])];
}

/** SVD-based pseudo-inverse of a 2 × n matrix (n ≥ 1), via the 2 × 2 matrix J Jᵀ. Returns {P, s}. */
function pinv2(J, rcond = 1e-10) {
  const n = J[0].length;
  const a = J[0].reduce((s, x) => s + x * x, 0), b = J[0].reduce((s, x, i) => s + x * J[1][i], 0), d = J[1].reduce((s, x) => s + x * x, 0);
  // eigen-decomposition of [[a, b], [b, d]]
  const tr = a + d, det = a * d - b * b, disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
  const l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
  let u1 = Math.abs(b) > 1e-15 ? [b, l1 - a] : a >= d ? [1, 0] : [0, 1];
  const nu = norm(u1); u1 = [u1[0] / nu, u1[1] / nu];
  const u2 = [-u1[1], u1[0]];
  const s = [Math.sqrt(l1), Math.sqrt(l2)];
  const P = Array.from({ length: n }, () => [0, 0]);
  [[u1, s[0]], [u2, s[1]]].forEach(([u, sg]) => {
    if (sg <= rcond * s[0] || sg === 0) return;
    for (let j = 0; j < n; j++) {
      const v = (J[0][j] * u[0] + J[1][j] * u[1]) / sg; // v = Jᵀu / σ
      P[j][0] += (v * u[0]) / sg;
      P[j][1] += (v * u[1]) / sg;
    }
  });
  return { P, s };
}

const mulMV = (P, e) => P.map((r) => r[0] * e[0] + r[1] * e[1]);
const mulJV = (J, v) => [J[0].reduce((s, x, i) => s + x * v[i], 0), J[1].reduce((s, x, i) => s + x * v[i], 0)];

// ------------------------------------------------------------------ drawing helpers
function bar(s, a, b, color, w, alpha = 1, dash = null) {
  const ctx = s.ctx;
  const [ax, ay] = s.toScreen(a), [bx, by] = s.toScreen(b);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = w;
  ctx.lineCap = "round";
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.stroke();
  ctx.restore();
}

function drawArm(s, pts, color = INK2, { alpha = 1, w = 7, dash = null } = {}) {
  for (let i = 0; i + 1 < pts.length; i++) bar(s, pts[i], pts[i + 1], color, w, alpha, dash);
  if (w >= 4) pts.slice(0, -1).forEach((p) => s.dot(p, { r: 4.5, color: "white", stroke: color, alpha }));
  s.dot(pts[pts.length - 1], { r: w >= 4 ? 4 : 2.5, color, alpha });
}

function baseGlyph(s, p) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(p);
  ctx.save();
  ctx.fillStyle = "#d6dae0";
  ctx.strokeStyle = GREY;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x - 12, y + 17);
  ctx.lineTo(x + 12, y + 17);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function circle(s, c, r, { fill = null, stroke = null, width = 1, dash = null } = {}) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(c);
  ctx.save();
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0, r * s.scale), 0, 2 * Math.PI);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  ctx.restore();
}

function reach(s, L) {
  const R = L.reduce((a, b) => a + b, 0);
  const longest = Math.max(...L), r = Math.max(0, 2 * longest - R);
  circle(s, [0, 0], R, { stroke: GREY, dash: [5, 5] });
  if (r > 0.003) circle(s, [0, 0], r, { stroke: GREY, dash: [5, 5] });
}

function fitView(s, x0, x1, y0, y1, frac = 0.88) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}

function sizeCanvas(cv) {
  const ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr;
  cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** Error per iteration on a log axis, 1 … 1e-16. */
function logChart(cv, series, { tol = null } = {}) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 30, B = 16, T = 8;
  const n = Math.max(8, ...series.map((s) => s.ys.length));
  const X = (i) => Lm + (i / (n - 1)) * (w - Lm - 8);
  const Y = (y) => T + ((0 - Math.log10(Math.max(y, 1e-17))) / 17) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.fillStyle = "#6e7781";
  ctx.strokeStyle = "#e2e5ea";
  ctx.textAlign = "right";
  for (const e of [0, -4, -8, -12, -16]) {
    ctx.beginPath(); ctx.moveTo(Lm, Y(10 ** e)); ctx.lineTo(w - 8, Y(10 ** e)); ctx.stroke();
    ctx.fillText(`1e${e}`, Lm - 3, Y(10 ** e) + 3);
  }
  if (tol) {
    ctx.strokeStyle = GREY; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(Lm, Y(tol)); ctx.lineTo(w - 8, Y(tol)); ctx.stroke(); ctx.setLineDash([]);
  }
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.fillStyle = s.color; ctx.lineWidth = 1.8;
    ctx.beginPath();
    s.ys.forEach((y, i) => (i ? ctx.lineTo(X(i), Y(y)) : ctx.moveTo(X(i), Y(y))));
    ctx.stroke();
    s.ys.forEach((y, i) => { ctx.beginPath(); ctx.arc(X(i), Y(y), 2.6, 0, 2 * Math.PI); ctx.fill(); });
  }
  ctx.textAlign = "right"; ctx.fillStyle = "#6e7781";
  ctx.fillText("step", w - 8, h - 3);
  ctx.textAlign = "left";
  ctx.fillText("|e| (m)", Lm + 3, T + 8);
}

const degs = (v, d = 1) => v.map((x) => `${num(toDeg(x), d)}°`).join(", ");

// ==========================================================================
// Tab 1: Newton steps

const ARMS = { 2: [0.35, 0.3], 3: [0.4, 0.3, 0.2] };
const PRESETS = {
  "Easy": { n: 2, q0: [-40, 60], target: [0.42, -0.18] },
  "Near-singular start": { n: 2, q0: [-20, 1.5], target: [0.42, -0.18] },
  "2-cycle": { n: 2, q0: [117.6, -90.9], target: [0.42, -0.18] },
  "Out of reach": { n: 2, q0: [17, 29], target: [0.8, 0.0] },
};
const t1 = { n: 2, q: [], hist: [], errs: [], target: [0.42, -0.18], method: 0, alpha: 1, s: 0, fit: true };

function loadPreset(name) {
  const p = PRESETS[name];
  Object.assign(t1, { n: p.n, target: [...p.target] });
  resetTo(p.q0.map(deg));
}

function resetTo(q) {
  cancelAnim();
  t1.q = [...q];
  t1.hist = [[...q]];
  t1.errs = [norm(sub(t1.target, fk(q, ARMS[t1.n])))];
  t1.s = 0;
}

/** The step the method would take from q. */
function step1(q) {
  const L = ARMS[t1.n];
  const J = jac(q, L);
  const e = sub(t1.target, fk(q, L));
  const { P, s } = pinv2(J);
  const dq = t1.method === 0 ? mulMV(P, e) : [0, 1, 2].slice(0, t1.n).map((i) => t1.alpha * (J[0][i] * e[0] + J[1][i] * e[1]));
  return { J, e, dq, s, pred: add(fk(q, L), mulJV(J, dq)) };
}

function takeStep(animated = true, done = () => {}) {
  const st = step1(t1.q);
  const q0 = [...t1.q];
  const finish = () => {
    t1.q = q0.map((v, i) => v + st.dq[i]);
    t1.s = 0;
    t1.hist.push([...t1.q]);
    t1.errs.push(norm(sub(t1.target, fk(t1.q, ARMS[t1.n]))));
    refresh1();
    done();
  };
  if (!animated) return finish();
  cancelAnim();
  cancelAnim = animate(Math.min(1400, 500 + 60 * Math.log10(1 + norm(st.dq) * 100)), (k) => { t1.s = k; stage.draw(); }, finish);
}

/** Has the iteration settled into a 2-cycle (q_k = q_{k−2} ≠ q_{k−1}, modulo full turns)? */
function isCycle() {
  const H = t1.hist, k = H.length - 1;
  const d = (a, b) => Math.hypot(...a.map((v, i) => wrap(v - b[i])));
  return d(H[k], H[k - 2]) < 1e-7 && d(H[k - 1], H[k - 3]) < 1e-7 && d(H[k], H[k - 1]) > 1e-3;
}

function refresh1() {
  const L = ARMS[t1.n];
  const st = step1(t1.q);
  const k = t1.hist.length - 1;
  const err = t1.errs[k];
  panel.querySelector("#j1").innerHTML =
    `<div class="eq"><span>J =</span>${matrix(st.J, { decimals: 3 })}<span>σ = ${num(st.s[0], 3)}, ${num(st.s[1], st.s[1] < 1e-3 ? 6 : 3)}</span></div>` +
    eq(`e = target − tip = (${num(st.e[0], 4)}, ${num(st.e[1], 4)}) m`) +
    eq(`Δq = ${t1.method === 0 ? "J<sup>+</sup>e" : "α J<sup>T</sup>e"} = (${degs(st.dq)})`, Math.abs(Math.max(...st.dq.map(Math.abs))) > 3 ? ` <b style="color:${RED}">huge</b>` : "");
  panel.querySelector("#st1").innerHTML = `
    <div class="stats">
      <span class="hd">step</span><span>${k}</span><span></span>
      <span class="hd">angles</span><span style="grid-column: span 2">${degs(t1.q.map(wrap))}</span>
      <span class="hd">error</span><span class="${err < 1e-10 ? "ok" : ""}">${err.toExponential(2)} m</span><span></span>
    </div>`;
  logChart(panel.querySelector("#ch1"), [{ ys: t1.errs, color: t1.method === 0 ? BLUE : ORANGE }], { tol: 1e-10 });
  const n = panel.querySelector("#n1");
  const R = L.reduce((a, b) => a + b, 0);
  if (err < 1e-10) {
    n.className = "note good";
    n.innerHTML = `<b>Converged in ${k} steps.</b> ${t1.method === 0 && k > 2 ? "Look at the chart: the exponent roughly doubles each step (quadratic convergence)." : ""}`;
  } else if (norm(t1.target) > R) {
    n.className = "note warn";
    n.innerHTML = `<b>The target is out of reach</b> (${num(norm(t1.target), 3)} m > ${num(R, 2)} m). There is no solution, so Newton can't converge; watch the error wander.`;
  } else if (st.s[1] < 0.02 * st.s[0]) {
    n.className = "note warn";
    n.innerHTML = `<b>Near a singularity:</b> σ<sub>min</sub> = ${num(st.s[1], 5)}. The step divides by it, so it's ${num(norm(st.dq), 1)} rad long. The linear prediction (hollow circle) is right, but only for a tiny step.`;
  } else if (k >= 3 && isCycle()) {
    n.className = "note warn";
    n.innerHTML = "<b>A 2-cycle.</b> Each step lands exactly where the previous one started from. Newton will bounce between these two configurations forever: always limit the number of steps.";
  } else {
    n.className = "note";
    n.innerHTML = t1.method === 0
      ? "The <b>hollow circle</b> is where the linearisation says the tip will land; the <b>dashed curve</b> is where it really goes as the joints turn by Δq. Close to the solution the two agree."
      : "The transpose step goes downhill on |e|², without inverting J. It is safe near singularities, but slow: compare the chart with Newton's.";
  }
  stage.draw();
}

function buildTab1() {
  if (!t1.q.length) loadPreset("Easy");
  panel.innerHTML = `
    <h2>Setup</h2>
    <div id="arm1"></div>
    <div id="m1"></div>
    <div id="a1"></div>
    <div class="btn-row" id="b1"></div>
    <div class="grp">examples</div>
    <div class="btn-row" id="p1"></div>
    <h2>This step</h2>
    <div id="j1"></div>
    <h2>Progress</h2>
    <div id="st1"></div>
    <canvas class="chart" id="ch1"></canvas>
    <p class="note" id="n1"></p>
    <div class="key"><span><i style="background:${INK2}"></i>arm now</span><span><i style="background:rgba(36,87,214,.4)"></i>earlier steps</span><span><i style="background:${GREEN}"></i>target, linear prediction</span></div>`;
  segmented(panel.querySelector("#arm1"), ["2 links", "3 links"], t1.n - 2, (i) => {
    t1.n = i + 2;
    resetTo(t1.n === 2 ? [deg(-40), deg(60)] : [deg(-30), deg(50), deg(40)]);
    buildTab1();
  });
  segmented(panel.querySelector("#m1"), [`<b style="color:${BLUE}">Newton (J<sup>+</sup>)</b>`, `<b style="color:${ORANGE}">transpose (J<sup>T</sup>)</b>`], t1.method, (i) => {
    t1.method = i;
    resetTo(t1.hist[0]);
    buildTab1();
  });
  const a1 = panel.querySelector("#a1");
  if (t1.method === 1) slider(a1, { label: "α", min: 0.2, max: 4, step: 0.1, value: t1.alpha, decimals: 1, onInput: (v) => { t1.alpha = v; refresh1(); } });
  const b1 = panel.querySelector("#b1");
  button(b1, "Step", () => takeStep(true), { primary: true });
  button(b1, "Run 50", () => { cancelAnim(); for (let i = 0; i < 50 && t1.errs[t1.errs.length - 1] >= 1e-10; i++) takeStep(false); });
  button(b1, "Restart", () => { resetTo(t1.hist[0]); refresh1(); });
  const p1 = panel.querySelector("#p1");
  for (const name of Object.keys(PRESETS)) button(p1, name, () => { loadPreset(name); buildTab1(); });
  stage.handles = [];
  stage.addHandle({ get: () => t1.target, set: (p) => { t1.target = p; resetTo(t1.q); refresh1(); }, color: GREEN });
  // knobs at each joint after the first and at the tip set the starting configuration
  for (let i = 0; i < t1.n; i++) {
    stage.addHandle({
      get: () => chain(t1.q, ARMS[t1.n])[i + 1],
      set: (p) => {
        const P = chain(t1.q, ARMS[t1.n]);
        const before = t1.q.slice(0, i).reduce((a, b) => a + b, 0);
        const q = [...t1.q];
        q[i] = wrap(Math.atan2(p[1] - P[i][1], p[0] - P[i][0]) - before);
        resetTo(q);
        refresh1();
      },
      color: BLUE, radius: 7, ring: true,
    });
  }
  caption.innerHTML = "<b>Newton steps</b>: linearise, solve J Δq = e, step, repeat. Drag the green target; drag the blue rings to set the starting arm.";
  hint.textContent = "Drag the target or the arm · scroll to zoom";
  refresh1();
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.75, 0.95, -0.75, 0.85);
  }
  const L = ARMS[t1.n];
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L);
  baseGlyph(s, [0, 0]);
  const H = t1.hist;
  H.slice(Math.max(0, H.length - 12), -1).forEach((q, i, arr) => drawArm(s, chain(q, L), BLUE, { alpha: 0.12 + (0.25 * (i + 1)) / arr.length, w: 3 }));
  const st = step1(t1.q);
  const tip = fk(t1.q, L);
  const err = t1.errs[t1.errs.length - 1];
  if (err >= 1e-10) {
    // where the tip really goes during the step, and where the linear model says it lands
    const m = Math.min(6000, Math.round(240 + 80 * Math.hypot(...st.dq)));
    const curve = Array.from({ length: m + 1 }, (_, k) => fk(t1.q.map((v, i) => v + (k / m) * st.dq[i]), L));
    s.poly(curve, { stroke: BLUE, width: 1.4, closed: false, dash: [5, 4], alpha: m > 600 ? 0.35 : 0.75 });
    s.line(tip, st.pred, { color: GREEN, width: 1.2, dash: [2, 4] });
    s.dot(st.pred, { r: 7, color: "rgba(255,255,255,.6)", stroke: GREEN });
    s.dot(curve[m], { r: 3.5, color: BLUE });
  }
  const qNow = t1.q.map((v, i) => v + t1.s * st.dq[i]);
  drawArm(s, chain(qNow, L));
  s.text(t1.target, "target", { color: GREEN, offset: [12, -14], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
  if (err >= 1e-10) s.text(st.pred, "linear prediction", { color: GREEN, offset: [10, 12], font: "11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 2: basins of attraction (2R)

const LB = ARMS[2];
const t2 = { target: [0.42, -0.18], N: 150, lab: null, frac: [0, 0, 0, 0], path: null, k: 0, fit: true };
const BASIN_RGB = [[169, 195, 240], [243, 201, 155], [229, 138, 143], [40, 44, 52]];

function newtonStep2(q, tg) {
  const J = jac(q, LB);
  const e = sub(tg, fk(q, LB));
  const dq = mulMV(pinv2(J).P, e);
  return [q[0] + dq[0], q[1] + dq[1]];
}

function solutions2(tg) {
  const [l1, l2] = LB;
  const c2 = (tg[0] ** 2 + tg[1] ** 2 - l1 * l1 - l2 * l2) / (2 * l1 * l2);
  if (Math.abs(c2) > 1) return [];
  return [1, -1].map((sg) => {
    const s2 = sg * Math.sqrt(1 - c2 * c2);
    return [wrap(Math.atan2(tg[1], tg[0]) - Math.atan2(l2 * s2, l1 + l2 * c2)), Math.atan2(s2, c2)];
  });
}

function classify(q0, tg, iters = 60) {
  let q = q0;
  for (let i = 0; i < iters; i++) q = newtonStep2(q, tg);
  if (norm(sub(tg, fk(q, LB))) < 1e-9) return wrap(q[1]) > 0 ? 0 : 1;
  const a = newtonStep2(q, tg), b = newtonStep2(a, tg);
  return norm(sub(b, q)) < 1e-9 && norm(sub(a, q)) > 1e-3 ? 2 : 3;
}

function computeBasins(N) {
  t2.N = N;
  t2.lab = new Uint8Array(N * N);
  const cnt = [0, 0, 0, 0];
  for (let i = 0; i < N; i++) {
    const th2 = -Math.PI + ((i + 0.5) / N) * 2 * Math.PI;
    for (let j = 0; j < N; j++) {
      const th1 = -Math.PI + ((j + 0.5) / N) * 2 * Math.PI;
      const c = classify([th1, th2], t2.target);
      t2.lab[i * N + j] = c;
      cnt[c]++;
    }
  }
  t2.frac = cnt.map((c) => c / (N * N));
}

function drawBasins() {
  const cv = panel.querySelector("#bs");
  if (!cv || !t2.lab) return;
  const { ctx, w, h } = sizeCanvas(cv);
  const N = t2.N;
  const img = new ImageData(N, N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const c = BASIN_RGB[t2.lab[i * N + j]];
      const o = ((N - 1 - i) * N + j) * 4; // θ2 up
      img.data.set([c[0], c[1], c[2], 255], o);
    }
  }
  const off = document.createElement("canvas");
  off.width = off.height = N;
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, w, h);
  const X = (a) => ((wrap(a) + Math.PI) / (2 * Math.PI)) * w, Y = (a) => h - ((wrap(a) + Math.PI) / (2 * Math.PI)) * h;
  // axes labels
  ctx.fillStyle = "rgba(255,255,255,.85)";
  ctx.fillRect(0, h - 15, 112, 15);
  ctx.fillRect(w - 112, 0, 112, 15);
  ctx.fillStyle = INK2;
  ctx.font = "10px system-ui";
  ctx.fillText("θ₁: −180° → 180°", 3, h - 4);
  ctx.textAlign = "right";
  ctx.fillText("θ₂: 180° at top", w - 4, 11);
  ctx.textAlign = "left";
  for (const [q, c] of solutions2(t2.target).map((q, i) => [q, [BLUE, ORANGE][i]])) {
    ctx.fillStyle = c; ctx.strokeStyle = "white"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(X(q[0]), Y(q[1]), 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  }
  if (t2.path) {
    ctx.strokeStyle = INK2; ctx.fillStyle = INK2; ctx.lineWidth = 1.5;
    const P = t2.path.slice(0, t2.k + 1);
    P.forEach((q, i) => {
      ctx.beginPath(); ctx.arc(X(q[0]), Y(q[1]), i === 0 ? 4.5 : 2.5, 0, 2 * Math.PI); ctx.fill();
      if (i) {
        const a = P[i - 1];
        if (Math.abs(wrap(a[0]) - wrap(q[0])) < Math.PI && Math.abs(wrap(a[1]) - wrap(q[1])) < Math.PI) {
          ctx.beginPath(); ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(q[0]), Y(q[1])); ctx.stroke();
        }
      }
    });
  }
}

function refresh2(recompute = 0) {
  if (recompute) computeBasins(recompute);
  const f = t2.frac;
  const pct = (x) => `${num(100 * x, 1)} %`;
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd" style="color:${BLUE}">elbow down</span><span>${pct(f[0])}</span><span></span>
      <span class="hd" style="color:${ORANGE}">elbow up</span><span>${pct(f[1])}</span><span></span>
      <span class="hd" style="color:${RED}">2-cycle</span><span>${pct(f[2])}</span><span></span>
      <span class="hd">other / none</span><span>${pct(f[3])}</span><span></span>
    </div>`;
  const n = panel.querySelector("#n2");
  if (!solutions2(t2.target).length) {
    n.className = "note warn";
    n.innerHTML = "<b>Out of reach:</b> no solution, so every start fails.";
  } else if (t2.path) {
    const last = t2.path[t2.path.length - 1];
    const c = classify(t2.path[0], t2.target);
    n.className = "note";
    n.innerHTML = `From (${degs(t2.path[0], 0)}): ${["reaches <b>elbow down</b>", "reaches <b>elbow up</b>", "falls into a <b>2-cycle</b>", "<b>fails</b>"][c]} after ${t2.path.length - 1} steps${c < 2 ? `, at (${degs(last.map(wrap), 1)})` : ""}.`;
  } else {
    n.className = "note";
    n.innerHTML = "Each pixel is a starting configuration (θ<sub>1</sub>, θ<sub>2</sub>), coloured by where Newton ends up. <b>Click the map</b> to watch one run.";
  }
  drawBasins();
  stage.draw();
}

function runFrom(q0) {
  cancelAnim();
  const P = [q0];
  let q = q0;
  for (let i = 0; i < 40; i++) {
    q = newtonStep2(q, t2.target);
    P.push(q);
    if (norm(sub(t2.target, fk(q, LB))) < 1e-12) break;
  }
  t2.path = P;
  t2.k = 0;
  const steps = P.length - 1;
  cancelAnim = animate(Math.min(6000, 450 * steps + 300), (k) => {
    const kk = Math.min(steps, Math.floor(k * (steps + 0.999)));
    if (kk !== t2.k) { t2.k = kk; drawBasins(); stage.draw(); }
  }, () => { t2.k = steps; refresh2(); });
  refresh2();
}

function buildTab2() {
  panel.innerHTML = `
    <h2>Basins of attraction</h2>
    <canvas class="basin" id="bs" title="Click to start Newton here"></canvas>
    <div class="key"><span><i style="background:rgb(169,195,240)"></i>→ elbow down</span><span><i style="background:rgb(243,201,155)"></i>→ elbow up</span><span><i style="background:rgb(229,138,143)"></i>2-cycle</span><span><i style="background:rgb(40,44,52)"></i>other</span></div>
    <div id="st2"></div>
    <p class="note" id="n2"></p>
    <p class="small">The ragged bands follow θ<sub>2</sub> = 0 and ±180°, the singular configurations: starting near them, the first step is huge and lands almost anywhere.</p>`;
  panel.querySelector("#bs").addEventListener("click", (ev) => {
    const r = ev.target.getBoundingClientRect();
    const th1 = -Math.PI + ((ev.clientX - r.left) / r.width) * 2 * Math.PI;
    const th2 = Math.PI - ((ev.clientY - r.top) / r.height) * 2 * Math.PI;
    runFrom([th1, th2]);
  });
  stage.handles = [];
  stage.addHandle({
    get: () => t2.target,
    set: (p) => { t2.target = p; t2.path = null; refresh2(50); },
    onEnd: () => refresh2(150),
    color: GREEN,
  });
  caption.innerHTML = "<b>Basins</b>: Newton finds <i>a</i> solution, and which one depends on where it starts. Drag the target; click the map to run from a start.";
  hint.textContent = "Drag the target · click the map";
  refresh2(t2.lab ? 0 : 150);
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.75, 0.75, -0.75, 0.85);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, LB);
  baseGlyph(s, [0, 0]);
  solutions2(t2.target).forEach((q, i) => drawArm(s, chain(q, LB), [BLUE, ORANGE][i], { alpha: 0.35, w: 5 }));
  if (t2.path) {
    t2.path.slice(0, t2.k).forEach((q) => drawArm(s, chain(q, LB), INK2, { alpha: 0.15, w: 3 }));
    drawArm(s, chain(t2.path[t2.k], LB));
  }
  s.text(t2.target, "target", { color: GREEN, offset: [12, -14], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================
// Tab 3: the pseudo-inverse on a redundant arm

const L3 = ARMS[3];
const t3 = { q: [20, 40, -30].map(deg), target: null, lam: 0, fit: true };

function analyse3() {
  const J = jac(t3.q, L3);
  const tip = fk(t3.q, L3);
  const e = sub(t3.target, tip);
  const { P, s } = pinv2(J);
  const dq = mulMV(P, e);
  // null space of a 2 × 3 matrix: the cross product of its rows
  const r1 = J[0], r2 = J[1];
  let nv = [r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]];
  const nn = Math.hypot(...nv) || 1;
  nv = nv.map((x) => x / nn);
  const dql = dq.map((v, i) => v + t3.lam * nv[i]);
  const after = fk(t3.q.map((v, i) => v + dql[i]), L3);
  return { J, e, s, dq, nv, dql, after, pred: add(tip, mulJV(J, dql)) };
}

function refresh3(syncLam = false) {
  const r = analyse3();
  if (syncLam) t3.lamS.set(t3.lam);
  const nrm = (v) => Math.hypot(...v);
  panel.querySelector("#j3").innerHTML =
    `<div class="eq"><span>J =</span>${matrix(r.J, { decimals: 3 })}</div>` +
    eq(`σ = ${num(r.s[0], 3)}, ${num(r.s[1], 3)};  null space n = (${r.nv.map((x) => num(x, 2)).join(", ")})`);
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd"></span><span class="hd">Δq</span><span class="hd">|Δq|</span>
      <span class="hd" style="color:${PURPLE}">J<sup>+</sup>e</span><span>${degs(r.dq)}</span><span>${num(toDeg(nrm(r.dq)), 2)}°</span>
      <span class="hd" style="color:${BLUE}">+ λn</span><span>${degs(r.dql)}</span><span class="${Math.abs(t3.lam) > 1e-9 ? "bad" : "ok"}">${num(toDeg(nrm(r.dql)), 2)}°</span>
      <span class="hd">tip error after</span><span>${num(1000 * norm(sub(t3.target, r.after)), 2)} mm</span><span></span>
    </div>`;
  panel.querySelector("#n3").innerHTML = Math.abs(t3.lam) < 1e-9
    ? "λ = 0: the pseudo-inverse step. It solves J Δq = e with the <b>smallest</b> joint motion: it has no part along the null space n."
    : `λ ≠ 0 adds a self-motion along n. The linear prediction is the <b>same point</b> (J n = 0), but |Δq| is larger: ${num(toDeg(Math.hypot(...r.dql)), 1)}° = √(${num(toDeg(Math.hypot(...r.dq)), 1)}² + ${num(Math.abs(toDeg(t3.lam)), 1)}²)°, because n ⊥ J<sup>+</sup>e.`;
  stage.draw();
}

function buildTab3() {
  if (!t3.target) t3.target = add(fk(t3.q, L3), [-0.08, 0.1]);
  panel.innerHTML = `
    <h2>Redundant arm: 3 joints, 2 coordinates</h2>
    <div id="j3"></div>
    <div id="lam3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note" id="n3"></p>
    <div class="key"><span><i style="background:${PURPLE}"></i>after the J<sup>+</sup> step</span><span><i style="background:${BLUE}"></i>with λ n added</span><span><i style="background:${GREEN}"></i>target, linear prediction</span></div>`;
  t3.lamS = slider(panel.querySelector("#lam3"), { label: "λ", min: -1.5, max: 1.5, step: 0.01, value: t3.lam, unit: " rad", decimals: 2, onInput: (v) => { t3.lam = v; refresh3(); } });
  const b3 = panel.querySelector("#b3");
  button(b3, "Take the step", () => {
    const r = analyse3();
    t3.q = t3.q.map((v, i) => wrap(v + r.dql[i]));
    t3.lam = 0;
    refresh3(true);
  }, { primary: true });
  button(b3, "λ = 0", () => { t3.lam = 0; refresh3(true); });
  stage.handles = [];
  stage.addHandle({ get: () => t3.target, set: (p) => { t3.target = p; refresh3(); }, color: GREEN });
  for (let i = 0; i < 3; i++) {
    stage.addHandle({
      get: () => chain(t3.q, L3)[i + 1],
      set: (p) => {
        const P = chain(t3.q, L3);
        const before = t3.q.slice(0, i).reduce((a, b) => a + b, 0);
        t3.q[i] = wrap(Math.atan2(p[1] - P[i][1], p[0] - P[i][0]) - before);
        refresh3();
      },
      color: BLUE, radius: 7, ring: true,
    });
  }
  caption.innerHTML = "<b>Pseudo-inverse</b>: three joints, two coordinates, infinitely many steps. J<sup>+</sup> picks the smallest; slide λ to add motion that the tip doesn't feel.";
  hint.textContent = "Drag the target or the arm · slide λ";
  refresh3();
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.95, 0.95, -0.95, 1.05);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  reach(s, L3);
  baseGlyph(s, [0, 0]);
  const r = analyse3();
  drawArm(s, chain(t3.q.map((v, i) => v + r.dq[i]), L3), PURPLE, { alpha: 0.55, w: 4 });
  if (Math.abs(t3.lam) > 1e-9) drawArm(s, chain(t3.q.map((v, i) => v + r.dql[i]), L3), BLUE, { alpha: 0.6, w: 4 });
  drawArm(s, chain(t3.q, L3));
  s.dot(r.pred, { r: 7, color: "rgba(255,255,255,.6)", stroke: GREEN });
  s.text(t3.target, "target", { color: GREEN, offset: [12, -14], font: "600 11px system-ui, sans-serif", bg: "rgba(255,255,255,.8)" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Newton steps", "Basins", "Pseudo-inverse"], (i) => {
  cancelAnim();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
});

selectTab({ "#basins": 1, "#pinv": 2 }[location.hash] ?? 0);
reportHeight();
