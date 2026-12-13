// Inertia Lab: Lesson 5.1
//   Tab 1  "Inertia"      drag point masses of a flat body: centre of mass, spread ellipse and principal axes;
//                          drag the pivot and swing it: I_pivot = I_c + m d², period against pivot distance
//   Tab 2  "Tumbling"     a box spun about each principal axis: the intermediate one flips, L stays fixed
//   Tab 3  "Arm torques"  a two-link arm's move at any speed: gravity, inertia and velocity torques (RNE)

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { deg, toDeg } from "../../../assets/js/lib/se2.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 400, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const G = 9.81;
let tab = 0;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => Math.hypot(...v);
const dir = (t) => [Math.cos(t), Math.sin(t)];
const rot2 = (v, t) => [Math.cos(t) * v[0] - Math.sin(t) * v[1], Math.sin(t) * v[0] + Math.cos(t) * v[1]];
const sum = (v) => v.reduce((a, b) => a + b, 0);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// ------------------------------------------------------------------ animation loop
let loopId = null;
function startLoop(fn) {
  stopLoop();
  let last = performance.now();
  const tick = (now) => { const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now; fn(dt); loopId = requestAnimationFrame(tick); };
  loopId = requestAnimationFrame(tick);
}
function stopLoop() {
  if (loopId !== null) cancelAnimationFrame(loopId);
  loopId = null;
}

// ------------------------------------------------------------------ drawing helpers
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

/** A small line chart. series: [{xs, ys, color, width, dash}]. */
function chart(cv, { xmin, xmax, ymin, ymax, series, marker = null, title = "", yticks = [], xlabel = "", dots = [] }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 36, B = xlabel ? 16 : 8, T = 16;
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(y, ymin, ymax) - ymin) / (ymax - ymin)) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  for (const [v, lab] of yticks) {
    ctx.strokeStyle = v === 0 ? "#c4c9d0" : "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(lab, Lm - 3, Y(v) + 3);
  }
  for (const { xs, ys, color, width = 1.6, dash = null } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
    xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]))));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const { x, y, color, label } of dots) {
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(X(x), Y(y), 3.5, 0, 2 * Math.PI); ctx.fill();
    if (label) { ctx.textAlign = "left"; ctx.fillText(label, X(x) + 5, Y(y) - 5); }
  }
  if (marker !== null) {
    ctx.strokeStyle = INK2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(marker), T); ctx.lineTo(X(marker), h - B); ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

function niceTicks(lo, hi, n = 4) {
  const step0 = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map((k) => k * p).find((s) => s >= step0);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push([v, num(v, step < 1 ? (step < 0.1 ? 2 : 1) : 0)]);
  return out;
}

function hull(pts) {
  // gift wrapping, fine for a handful of points
  const P = pts.map((p, i) => ({ p, i }));
  let start = P.reduce((a, b) => (b.p[0] < a.p[0] ? b : a));
  const out = [];
  let cur = start;
  do {
    out.push(cur.p);
    let next = P[0] === cur ? P[1] : P[0];
    for (const c of P) {
      const cr = (next.p[0] - cur.p[0]) * (c.p[1] - cur.p[1]) - (next.p[1] - cur.p[1]) * (c.p[0] - cur.p[0]);
      if (c !== cur && cr < 0) next = c;
    }
    cur = next;
  } while (cur !== start && out.length <= P.length);
  return out;
}

// ==========================================================================
// Tab 1: inertia and the parallel-axis theorem

const t1 = {
  pts: [[-0.16, 0.06], [0.14, 0.09], [0.1, -0.1], [-0.06, -0.13]],
  m: [1.0, 0.6, 0.8, 0.4],
  pivot: [-0.16, 0.06],
  swing: null, // {base, th, thd}
  fit: true,
};

function props1(pts = t1.pts) {
  const M = sum(t1.m);
  const c = pts.reduce((a, p, i) => add(a, p, t1.m[i] / M), [0, 0]);
  let sxx = 0, sxy = 0, syy = 0;
  pts.forEach((p, i) => { const r = sub(p, c); sxx += t1.m[i] * r[0] * r[0]; sxy += t1.m[i] * r[0] * r[1]; syy += t1.m[i] * r[1] * r[1]; });
  const Ic = sxx + syy; // about the z axis through the centre of mass
  // the spread (second-moment) ellipse and its principal axes
  const mid = (sxx + syy) / 2, rr = Math.hypot((sxx - syy) / 2, sxy);
  const phi = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  return { M, c, Ic, k: Math.sqrt(Ic / M), spread: [Math.sqrt((mid + rr) / M), Math.sqrt(Math.max(0, mid - rr) / M)], phi };
}

const period = (Ic, M, d) => (d > 1e-6 ? 2 * Math.PI * Math.sqrt((Ic + M * d * d) / (M * G * d)) : Infinity);

function currentPts() {
  if (!t1.swing) return t1.pts;
  return t1.swing.base.map((p) => add(t1.pivot, rot2(sub(p, t1.pivot), t1.swing.th)));
}

function refresh1() {
  const pr = props1(currentPts());
  const d = norm(sub(pr.c, t1.pivot));
  const Ip = pr.Ic + pr.M * d * d;
  const T = period(pr.Ic, pr.M, d);
  panel.querySelector("#st1").innerHTML = `
    <div class="stats">
      <span class="hd">mass m</span><span>${num(pr.M, 2)} kg</span><span></span>
      <span class="hd">I about the centre</span><span>${num(pr.Ic, 4)} kg·m²</span><span>k = ${num(100 * pr.k, 1)} cm</span>
      <span class="hd">pivot distance d</span><span>${num(100 * d, 1)} cm</span><span>m d² = ${num(pr.M * d * d, 4)}</span>
      <span class="hd">I about the pivot</span><span>${num(Ip, 4)} kg·m²</span><span>${num(Ip / pr.Ic, 1)}× I<sub>c</sub></span>
      <span class="hd">swing period</span><span>${Number.isFinite(T) ? `${num(T, 3)} s` : "–"}</span><span>${d > 1e-6 ? `like a ${num(100 * Ip / (pr.M * d), 1)} cm pendulum` : ""}</span>
    </div>`;
  const ds = [], Ts = [];
  const dmax = 0.45;
  for (let k = 1; k <= 120; k++) { const x = (dmax * k) / 120; ds.push(100 * x); Ts.push(period(pr.Ic, pr.M, x)); }
  const tmin = period(pr.Ic, pr.M, pr.k);
  chart(panel.querySelector("#ch1"), {
    xmin: 0, xmax: 100 * dmax, ymin: 0, ymax: 2.5, series: [{ xs: ds, ys: Ts, color: BLUE }],
    yticks: [[0, "0"], [1, "1 s"], [2, "2 s"]], marker: 100 * d,
    dots: [{ x: 100 * pr.k, y: tmin, color: GREEN, label: `fastest swing at d = k` }],
    title: "swing period against pivot distance d", xlabel: "d (cm)",
  });
  const n = panel.querySelector("#n1");
  n.className = "note";
  n.innerHTML = d < 0.01
    ? "The pivot is at the centre of mass: the body balances in any position and doesn't swing at all (infinite period)."
    : `<b>Parallel axis:</b> about the pivot, I = I<sub>c</sub> + m d² = ${num(pr.Ic, 4)} + ${num(pr.M * d * d, 4)} kg·m². The purple ellipse shows how the mass is spread about the centre of mass; its axes are the principal axes. Swinging is fastest with the pivot one radius of gyration k from the centre.`;
  stage.draw();
}

function buildTab1() {
  stopLoop();
  t1.swing = null;
  panel.innerHTML = `
    <h2>A flat body</h2>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1"></canvas>
    <p class="note" id="n1"></p>
    <div class="key"><span>masses ${t1.m.map((m) => num(m, 1)).join(", ")} kg</span><span><i style="background:${GREEN}"></i>centre of mass</span><span><i style="background:${PURPLE}"></i>mass spread, principal axes</span></div>`;
  const b1 = panel.querySelector("#b1");
  const sw = button(b1, "Swing", () => {
    if (t1.swing) { stopSwing(); sw.textContent = "Swing"; return; }
    sw.textContent = "Stop";
    startSwing();
  }, { primary: true });
  button(b1, "Pivot at the centre", () => { stopSwing(); sw.textContent = "Swing"; t1.pivot = [...props1().c]; refresh1(); });
  button(b1, "Pivot at d = k", () => {
    stopSwing(); sw.textContent = "Swing";
    const pr = props1();
    t1.pivot = add(pr.c, [0, pr.k]);
    refresh1();
  });
  stage.handles = [];
  t1.pts.forEach((_, i) => stage.addHandle({
    get: () => currentPts()[i],
    set: (p) => { if (t1.swing) { stopSwing(); sw.textContent = "Swing"; } t1.pts[i] = p; refresh1(); },
    color: BLUE, radius: 6 + 9 * Math.sqrt(t1.m[i]), ring: true,
  }));
  stage.addHandle({ get: () => t1.pivot, set: (p) => { if (t1.swing) { stopSwing(); sw.textContent = "Swing"; } t1.pivot = p; refresh1(); }, color: RED, radius: 8 });
  caption.innerHTML = "<b>Inertia</b>: four point masses on a light, rigid plate. Drag the masses and the red pivot, then let it swing under gravity.";
  hint.textContent = "Drag the masses or the pivot · Swing";
  refresh1();
}

function startSwing() {
  const pr = props1();
  let base = t1.pts.map((p) => [...p]);
  // released from rest; if it hangs straight down, lift it 30° first
  const r = sub(pr.c, t1.pivot);
  if (norm(r) > 1e-3 && Math.abs(Math.atan2(r[0], -r[1])) < deg(10)) base = base.map((p) => add(t1.pivot, rot2(sub(p, t1.pivot), deg(30))));
  t1.swing = { base, th: 0, thd: 0 };
  let f = 0;
  startLoop((dt) => {
    const s = t1.swing;
    const prb = props1(s.base);
    const r0 = sub(prb.c, t1.pivot), d = norm(r0);
    if (d < 1e-4) return;
    const Ip = prb.Ic + prb.M * d * d, phi0 = Math.atan2(r0[0], -r0[1]);
    const acc = (th) => (-prb.M * G * d * Math.sin(phi0 + th)) / Ip;
    const n = 20, h = dt / n;
    for (let k = 0; k < n; k++) {
      // RK4 on (θ, θ̇)
      const a1 = acc(s.th), v1 = s.thd;
      const a2 = acc(s.th + (h / 2) * v1), v2 = s.thd + (h / 2) * a1;
      const a3 = acc(s.th + (h / 2) * v2), v3 = s.thd + (h / 2) * a2;
      const a4 = acc(s.th + h * v3), v4 = s.thd + h * a3;
      s.th += (h / 6) * (v1 + 2 * v2 + 2 * v3 + v4);
      s.thd += (h / 6) * (a1 + 2 * a2 + 2 * a3 + a4);
    }
    if (f++ % 4 === 0) refresh1(); else stage.draw();
  });
}

function stopSwing() {
  stopLoop();
  t1.swing = null;
  refresh1();
}

function draw1(s) {
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -0.45, 0.45, -0.4, 0.35);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  const pts = currentPts();
  const pr = props1(pts);
  const H = hull(pts);
  s.poly(H, { stroke: null, fill: "#c9d3e3", alpha: 0.55 });
  s.poly(H, { stroke: GREY, width: 1.5 });
  // the spread ellipse and principal axes
  const u = dir(pr.phi), v = dir(pr.phi + Math.PI / 2);
  const E = Array.from({ length: 72 }, (_, k) => { const t = (2 * Math.PI * k) / 72; return add(add(pr.c, u, pr.spread[0] * Math.cos(t)), v, pr.spread[1] * Math.sin(t)); });
  s.poly(E, { stroke: PURPLE, width: 1.5, dash: [5, 4] });
  s.line(add(pr.c, u, -0.3), add(pr.c, u, 0.3), { color: PURPLE, width: 1, alpha: 0.5 });
  s.line(add(pr.c, v, -0.3), add(pr.c, v, 0.3), { color: PURPLE, width: 1, alpha: 0.5 });
  pts.forEach((p, i) => s.dot(p, { r: 6 + 9 * Math.sqrt(t1.m[i]), color: INK2 }));
  pts.forEach((p, i) => s.text(p, `${num(t1.m[i], 1)} kg`, { color: "white", align: "center", font: "600 10px system-ui, sans-serif" }));
  // centre of mass and pivot
  s.line(t1.pivot, pr.c, { color: RED, width: 1.5, dash: [3, 3] });
  s.text([(t1.pivot[0] + pr.c[0]) / 2, (t1.pivot[1] + pr.c[1]) / 2], "d", { color: RED, offset: [6, -6], font: "600 12px system-ui, sans-serif" });
  s.dot(pr.c, { r: 6, color: "white", stroke: GREEN });
  s.dot(pr.c, { r: 2.5, color: GREEN });
  s.dot(t1.pivot, { r: 5, color: RED });
  s.arrow([0.36, 0.25], [0.36, 0.13], { color: GREY, width: 2, head: 8 });
  s.text([0.36, 0.1], "g", { color: GREY, align: "center", font: "12px system-ui, sans-serif" });
}

// ==========================================================================
// Tab 2: tumbling

const SIZE = [0.075, 0.15, 0.01], MASS = 0.2;
const IB = [MASS * (SIZE[1] ** 2 + SIZE[2] ** 2) / 12, MASS * (SIZE[0] ** 2 + SIZE[2] ** 2) / 12, MASS * (SIZE[0] ** 2 + SIZE[1] ** 2) / 12];
const AXES = [{ k: 1, name: "the long side (smallest I)" }, { k: 0, name: "across (intermediate I)" }, { k: 2, name: "through the screen (largest I)" }];
const t2 = { choice: 1, wobble: 0.01, slow: true, play: true, state: null, t: 0, hist: [], E0: 0, L0: 0, flips: 0, fit: true };
const CAM = { az: deg(-55), el: deg(22) };
const SPIN = 2 * 2 * Math.PI;

const qmul = (a, b) => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];
function qmat([w, x, y, z]) {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}
const mv = (R, v) => R.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function reset2() {
  const w = [0, 0, 0].map(() => t2.wobble * SPIN);
  w[AXES[t2.choice].k] = SPIN;
  t2.state = [1, 0, 0, 0, ...w];
  t2.t = 0;
  t2.hist = [];
  t2.flips = 0;
  const Iw = w.map((x, i) => IB[i] * x);
  t2.E0 = 0.5 * dot3(w, Iw);
  t2.L0 = Math.hypot(...Iw);
}

function deriv2(s) {
  const q = s.slice(0, 4), w = s.slice(4);
  const Iw = w.map((x, i) => IB[i] * x), c = cross3(w, Iw);
  const dq = qmul(q, [0, ...w]).map((x) => 0.5 * x);
  return [...dq, ...c.map((x, i) => -x / IB[i])];
}

function step2(h) {
  const s = t2.state;
  const k1 = deriv2(s);
  const k2 = deriv2(s.map((x, i) => x + (h / 2) * k1[i]));
  const k3 = deriv2(s.map((x, i) => x + (h / 2) * k2[i]));
  const k4 = deriv2(s.map((x, i) => x + h * k3[i]));
  const n = s.map((x, i) => x + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  const qn = Math.hypot(n[0], n[1], n[2], n[3]);
  for (let i = 0; i < 4; i++) n[i] /= qn;
  const k = AXES[t2.choice].k;
  if (Math.sign(n[4 + k]) !== Math.sign(s[4 + k])) t2.flips++;
  t2.state = n;
  t2.t += h;
}

function project([x, y, z]) {
  const r = [-Math.sin(CAM.az), Math.cos(CAM.az), 0];
  const d = [Math.cos(CAM.el) * Math.cos(CAM.az), Math.cos(CAM.el) * Math.sin(CAM.az), Math.sin(CAM.el)];
  const u = cross3(d, r);
  return [x * r[0] + y * r[1] + z * r[2], x * u[0] + y * u[1] + z * u[2]];
}
const camDir = () => [Math.cos(CAM.el) * Math.cos(CAM.az), Math.cos(CAM.el) * Math.sin(CAM.az), Math.sin(CAM.el)];

function refresh2() {
  const w = t2.state.slice(4), R = qmat(t2.state.slice(0, 4));
  const Iw = w.map((x, i) => IB[i] * x);
  const E = 0.5 * dot3(w, Iw), L = Math.hypot(...Iw);
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd">time</span><span>${num(t2.t, 2)} s</span><span>${t2.flips} reversals</span>
      <span class="hd">body ω (rev/s)</span><span style="grid-column: span 2">${w.map((x) => num(x / (2 * Math.PI), 2)).join(", ")}</span>
      <span class="hd">energy, |L| drift</span><span>${(Math.abs(E - t2.E0) / t2.E0).toExponential(1)}</span><span>${(Math.abs(L - t2.L0) / t2.L0).toExponential(1)}</span>
    </div>`;
  const span = 8, t0 = Math.max(0, t2.t - span);
  const H = t2.hist;
  chart(panel.querySelector("#ch2"), {
    xmin: t0, xmax: t0 + span, ymin: -2.2, ymax: 2.2,
    series: [0, 1, 2].map((j) => ({ xs: H.map((h) => h[0]), ys: H.map((h) => h[1 + j]), color: [BLUE, ORANGE, GREEN][j] })),
    yticks: [[-2, "−2"], [0, "0"], [2, "2"]], title: "body angular velocity (rev/s)", xlabel: "time (s)",
  });
  const n = panel.querySelector("#n2");
  if (t2.choice === 1) {
    n.className = "note warn";
    n.innerHTML = `<b>Intermediate axis: unstable.</b> The tiny wobble grows until the box turns over, and the spin (blue) reverses, again and again, with no torque at all. The angular momentum L (purple) never moves; ω (red) does. ${t2.flips ? `${t2.flips} reversals so far.` : ""}`;
  } else {
    n.className = "note good";
    n.innerHTML = `<b>${t2.choice === 0 ? "Smallest" : "Largest"} axis: stable.</b> The wobble stays a wobble: ω (red) circles close to L (purple). Euler's equations I ω̇ + ω × I ω = 0 keep it there.`;
  }
}

function buildTab2() {
  stopLoop();
  reset2();
  panel.innerHTML = `
    <h2>Spin it</h2>
    <div id="ax2"></div>
    <div id="sl2"></div>
    <div id="sp2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="ch2"></canvas>
    <div class="key"><span><i style="background:${BLUE}"></i>across</span><span><i style="background:${ORANGE}"></i>long side</span><span><i style="background:${GREEN}"></i>through the screen</span><span><i style="background:${PURPLE}"></i>L</span><span><i style="background:${RED}"></i>ω</span></div>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#ax2"), AXES.map((a) => a.name.split(" (")[0]), t2.choice, (i) => { t2.choice = i; reset2(); refresh2(); });
  slider(panel.querySelector("#sl2"), { label: "wobble", min: 0.1, max: 10, step: 0.1, value: 100 * t2.wobble, unit: " %", decimals: 1, onInput: (v) => { t2.wobble = v / 100; reset2(); refresh2(); } });
  segmented(panel.querySelector("#sp2"), ["slow motion ×¼", "real time"], t2.slow ? 0 : 1, (i) => { t2.slow = i === 0; });
  const b2 = panel.querySelector("#b2");
  const pb = button(b2, t2.play ? "Pause" : "Play", () => { t2.play = !t2.play; pb.textContent = t2.play ? "Pause" : "Play"; }, { primary: true });
  button(b2, "Restart", () => { reset2(); refresh2(); });
  stage.handles = [];
  caption.innerHTML = `<b>Tumbling</b>: a ${SIZE.map((x) => 1000 * x).join(" × ")} mm phone thrown spinning at 2 rev/s about one principal axis, with a small wobble. No torque acts.`;
  hint.textContent = "Pick the spin axis · Play";
  refresh2();
  let f = 0;
  startLoop((dt) => {
    if (t2.play) {
      const adv = dt * (t2.slow ? 0.25 : 1), n = Math.max(1, Math.ceil(adv / 0.001));
      for (let k = 0; k < n; k++) step2(adv / n);
      const w = t2.state.slice(4);
      t2.hist.push([t2.t, ...w.map((x) => x / (2 * Math.PI))]);
      while (t2.hist.length && t2.hist[0][0] < t2.t - 8) t2.hist.shift();
    }
    if (f++ % 4 === 0) refresh2();
    stage.draw();
  });
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -0.75, 0.75, -0.6, 0.6);
  }
  const R = qmat(t2.state.slice(0, 4));
  const K = 4; // draw 4× life size
  const hs = SIZE.map((x) => (K * x) / 2);
  const P = (v) => project(mv(R, v));
  const cam = camDir();
  // the base axes, faint
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((a) => s.line(project(a.map((x) => -0.5 * x)), project(a.map((x) => 0.5 * x)), { color: "#e2e5ea", width: 1 }));
  // faces: [normal axis, sign]
  const faces = [];
  for (let ax = 0; ax < 3; ax++) for (const sg of [-1, 1]) {
    const n = [0, 0, 0]; n[ax] = sg;
    const a = (ax + 1) % 3, b = (ax + 2) % 3;
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => { const c = [0, 0, 0]; c[ax] = sg * hs[ax]; c[a] = u * hs[a]; c[b] = v * hs[b]; return c; });
    const nw = mv(R, n);
    faces.push({ corners, nw, depth: dot3(mv(R, n.map((x, i) => x * hs[i])), cam), screen: ax === 2 && sg === 1 });
  }
  faces.sort((p, q) => p.depth - q.depth);
  for (const f of faces) {
    if (dot3(f.nw, cam) <= 0) continue;
    const light = 0.55 + 0.45 * Math.max(0, dot3(f.nw, [0.3, -0.4, 0.86]));
    const base = f.screen ? [30, 50, 90] : [200, 205, 212];
    const col = `rgb(${base.map((c) => Math.round(c * light + (f.screen ? 20 : 30))).join(",")})`;
    const pts = f.corners.map(P);
    s.poly(pts, { stroke: INK2, fill: col, width: 1 });
  }
  // L (fixed in space) and ω, as directions
  const w = t2.state.slice(4), Lw = mv(R, w.map((x, i) => IB[i] * x)), ww = mv(R, w);
  const unit = (v, k) => v.map((x) => (k * x) / Math.hypot(...v));
  s.arrow([0, 0], project(unit(Lw, 0.55)), { color: PURPLE, width: 3, head: 11 });
  s.text(project(unit(Lw, 0.6)), "L", { color: PURPLE, font: "600 13px system-ui, sans-serif", align: "center" });
  s.arrow([0, 0], project(unit(ww, 0.45)), { color: RED, width: 2.5, head: 10 });
  s.text(project(unit(ww, 0.5)), "ω", { color: RED, font: "600 13px system-ui, sans-serif", align: "center" });
}

// ==========================================================================
// Tab 3: the torques of a two-link arm

const L3 = [0.4, 0.3], M3 = [3.0, 2.0], LC3 = [0.18, 0.14], IC3 = [0.05, 0.02];
const Q0 = [-60, 90].map(deg), Q1 = [60, -30].map(deg);
const t3 = { T: 1.0, joint: 0, play: true, t: 0, fit: true, curves: null };

function rne(q, qd, qdd, g = G) {
  const n = q.length;
  let th = 0, w = 0, al = 0, aj = [0, 0];
  const ac = [], rc = [], rn = [], als = [];
  for (let i = 0; i < n; i++) {
    th += q[i]; w += qd[i]; al += qdd[i];
    const u = dir(th), r_c = u.map((x) => x * LC3[i]), r_n = u.map((x) => x * L3[i]);
    ac.push([aj[0] - al * r_c[1] - w * w * r_c[0], aj[1] + al * r_c[0] - w * w * r_c[1]]);
    aj = [aj[0] - al * r_n[1] - w * w * r_n[0], aj[1] + al * r_n[0] - w * w * r_n[1]];
    rc.push(r_c); rn.push(r_n); als.push(al);
  }
  const cr = (a, b) => a[0] * b[1] - a[1] * b[0];
  const tau = new Array(n).fill(0);
  let fN = [0, 0], nN = 0;
  for (let i = n - 1; i >= 0; i--) {
    const F = [M3[i] * ac[i][0], M3[i] * (ac[i][1] + g)];
    const ni = IC3[i] * als[i] + cr(rc[i], F) + nN + cr(rn[i], fN);
    fN = add(F, fN); nN = ni; tau[i] = ni;
  }
  return tau;
}

function quintic(s, T) {
  return { p: 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, dp: (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T, ddp: (60 * s - 180 * s ** 2 + 120 * s ** 3) / (T * T) };
}

function stateAt(s, T, back = false) {
  const { p, dp, ddp } = quintic(s, T);
  const [a, b] = back ? [Q1, Q0] : [Q0, Q1];
  const dq = [b[0] - a[0], b[1] - a[1]];
  return { q: [a[0] + p * dq[0], a[1] + p * dq[1]], qd: dq.map((x) => x * dp), qdd: dq.map((x) => x * ddp) };
}

function parts3(st) {
  const z = [0, 0];
  const grav = rne(st.q, z, z), iner = rne(st.q, z, st.qdd, 0), vel = rne(st.q, st.qd, z, 0);
  return { grav, iner, vel, total: [0, 1].map((j) => grav[j] + iner[j] + vel[j]) };
}

function computeCurves() {
  const N = 200, out = { s: [], grav: [[], []], iner: [[], []], vel: [[], []], total: [[], []] };
  for (let k = 0; k <= N; k++) {
    const s = k / N, p = parts3(stateAt(s, t3.T));
    out.s.push(s);
    for (const key of ["grav", "iner", "vel", "total"]) for (let j = 0; j < 2; j++) out[key][j].push(p[key][j]);
  }
  t3.curves = out;
}

/** Where we are in the loop: forward move, pause, back, pause. */
function phase3() {
  const T = t3.T, cyc = 2 * T + 1.0, t = t3.t % cyc;
  if (t < T) return { s: t / T, back: false };
  if (t < T + 0.5) return { s: 1, back: false };
  if (t < 2 * T + 0.5) return { s: (t - T - 0.5) / T, back: true };
  return { s: 1, back: true };
}

function refresh3() {
  const c = t3.curves, j = t3.joint;
  const peak = (a) => Math.max(...a.map(Math.abs));
  const pk = { total: peak(c.total[j]), grav: peak(c.grav[j]), iner: peak(c.iner[j]), vel: peak(c.vel[j]) };
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd">move time</span><span>${num(t3.T, 2)} s</span><span></span>
      <span class="hd">peak total</span><span>${num(pk.total, 1)} N·m</span><span></span>
      <span class="hd">peak gravity</span><span>${num(pk.grav, 1)} N·m</span><span>fixed</span>
      <span class="hd">peak inertia</span><span class="${pk.iner > pk.grav ? "bad" : ""}">${num(pk.iner, 1)} N·m</span><span>∝ 1/T²</span>
      <span class="hd">peak velocity</span><span>${num(pk.vel, 1)} N·m</span><span>∝ 1/T²</span>
    </div>`;
  const ymax = Math.max(20, 1.15 * Math.max(pk.total, pk.grav, pk.iner));
  const ph = phase3();
  chart(panel.querySelector("#ch3"), {
    xmin: 0, xmax: 1, ymin: -ymax, ymax,
    series: [
      { xs: c.s, ys: c.grav[j], color: PURPLE }, { xs: c.s, ys: c.iner[j], color: RED }, { xs: c.s, ys: c.vel[j], color: ORANGE },
      { xs: c.s, ys: c.total[j], color: INK2, width: 2.4 },
    ],
    yticks: niceTicks(-ymax, ymax, 3), marker: ph.back ? null : ph.s,
    title: `${j === 0 ? "shoulder τ₁" : "elbow τ₂"} over the forward move (N·m)`, xlabel: "fraction of the move",
  });
  const n = panel.querySelector("#n3");
  if (pk.iner > pk.grav) {
    n.className = "note warn";
    n.innerHTML = `<b>Dynamics dominate.</b> At ${num(t3.T, 2)} s, accelerating the links takes more torque than holding them up. Halve the time and the inertia and velocity torques grow 4×; gravity stays at ${num(pk.grav, 1)} N·m.`;
  } else {
    n.className = "note";
    n.innerHTML = "Recursive Newton–Euler, called three ways: with only gravity (purple), with only the accelerations (red: M(q) q̈), with only the velocities (orange: Coriolis and centripetal). They add up to the total (black). Shorten the move.";
  }
}

function buildTab3() {
  stopLoop();
  computeCurves();
  panel.innerHTML = `
    <h2>The move</h2>
    <div id="sl3"></div>
    <div id="jt3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3"></canvas>
    <div class="key"><span><i style="background:${INK2}"></i>total</span><span><i style="background:${PURPLE}"></i>gravity</span><span><i style="background:${RED}"></i>inertia</span><span><i style="background:${ORANGE}"></i>velocity</span></div>
    <p class="note" id="n3"></p>`;
  slider(panel.querySelector("#sl3"), { label: "time", min: 0.3, max: 3, step: 0.05, value: t3.T, unit: " s", decimals: 2, onInput: (v) => { t3.T = v; t3.t = 0; computeCurves(); refresh3(); } });
  segmented(panel.querySelector("#jt3"), ["shoulder τ₁", "elbow τ₂"], t3.joint, (i) => { t3.joint = i; refresh3(); });
  const b3 = panel.querySelector("#b3");
  const pb = button(b3, t3.play ? "Pause" : "Play", () => { t3.play = !t3.play; pb.textContent = t3.play ? "Pause" : "Play"; }, { primary: true });
  stage.handles = [];
  caption.innerHTML = "<b>Arm torques</b>: a two-link arm (0.4 m, 3 kg and 0.3 m, 2 kg) swings 120° and back in a vertical plane. Same path, any speed.";
  hint.textContent = "Change the move time · Play";
  refresh3();
  let f = 0;
  startLoop((dt) => {
    if (t3.play) t3.t += dt;
    if (f++ % 4 === 0) refresh3();
    stage.draw();
  });
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.75, 0.75, -0.75, 0.75);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  const ph = phase3(), st = stateAt(ph.s, t3.T, ph.back), p = parts3(st);
  // the path of the tip
  const path = [];
  for (let k = 0; k <= 60; k++) {
    const q = stateAt(k / 60, t3.T).q;
    path.push(add(dir(q[0]).map((x) => x * L3[0]), dir(q[0] + q[1]), L3[1]));
  }
  s.poly(path, { stroke: GREEN, width: 1.2, closed: false, dash: [4, 4] });
  const P1 = dir(st.q[0]).map((x) => x * L3[0]), P2 = add(P1, dir(st.q[0] + st.q[1]), L3[1]);
  const ctx = s.ctx;
  for (const [a, b] of [[[0, 0], P1], [P1, P2]]) {
    const [ax, ay] = s.toScreen(a), [bx, by] = s.toScreen(b);
    ctx.save(); ctx.strokeStyle = INK2; ctx.lineWidth = 8; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); ctx.restore();
  }
  [[0, 0], P1].forEach((q) => s.dot(q, { r: 5, color: "white", stroke: INK2 }));
  s.dot(P2, { r: 4, color: INK2 });
  // weights at the centres of mass
  [[0, 0], P1].forEach((base, i) => {
    const c = add(base, dir(i === 0 ? st.q[0] : st.q[0] + st.q[1]), LC3[i]);
    s.dot(c, { r: 3, color: PURPLE });
  });
  s.text([0, -0.62], `τ₁ = ${num(p.total[0], 1)} N·m   τ₂ = ${num(p.total[1], 1)} N·m`, { color: INK2, align: "center", font: "600 12px system-ui, sans-serif", bg: "rgba(255,255,255,.85)" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Inertia", "Tumbling", "Arm torques"], (i) => {
  stopLoop();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#tumble": 1, "#arm": 2 }[location.hash] ?? 0);
reportHeight();
