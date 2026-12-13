// Integrator Lab: Lesson 5.3
//   Tab 1  "Phase portrait"  a spring or a pendulum integrated by up to six methods at any step: who spirals out,
//                             who spirals in, who stays on the orbit, and the energy of each over time
//   Tab 2  "Stability"       drag z = hλ over the complex plane and each method's stability region
//   Tab 3  "Convergence"     error against step size on log–log axes (the slope is the order), and against cost

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 100, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad";
const G = 9.81;
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const wrapPi = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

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

function fitView(s, x0, x1, y0, y1, frac = 0.9) {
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

/** A small line chart. With log: true, y values are plotted as log10 (ymin, ymax are exponents). */
function chart(cv, { xmin, xmax, ymin, ymax, series, marker = null, title = "", yticks = [], xticks = null, xlabel = "", log = false, logx = false }) {
  const { ctx, w, h } = sizeCanvas(cv);
  const Lm = 38, B = xlabel || xticks ? 16 : 8, T = 16;
  const ty = (y) => (log ? Math.log10(Math.max(y, 1e-30)) : y);
  const tx = (x) => (logx ? Math.log10(x) : x);
  const X = (x) => Lm + ((tx(x) - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(ty(y), ymin, ymax) - ymin) / (ymax - ymin)) * (h - B - T);
  ctx.font = "10px system-ui";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const [v, lab] of yticks) {
    const yy = T + (1 - (v - ymin) / (ymax - ymin)) * (h - B - T);
    ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, yy); ctx.lineTo(w - 8, yy); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(lab, Lm - 3, yy + 3);
  }
  if (xticks) {
    ctx.textAlign = "center";
    for (const [v, lab] of xticks) { const xx = Lm + ((v - xmin) / (xmax - xmin)) * (w - Lm - 8); ctx.fillStyle = "#6e7781"; ctx.fillText(lab, xx, h - B + 11); }
  }
  for (const { xs, ys, color, width = 1.6, dash = null, dots = false } of series) {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
    let pen = false;
    xs.forEach((x, i) => {
      const ok = Number.isFinite(ys[i]);
      if (!ok) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
    if (dots) xs.forEach((x, i) => { if (Number.isFinite(ys[i])) { ctx.beginPath(); ctx.arc(X(x), Y(ys[i]), 2.5, 0, 2 * Math.PI); ctx.fill(); } });
  }
  ctx.setLineDash([]);
  if (marker !== null) {
    ctx.strokeStyle = INK2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(marker), T); ctx.lineTo(X(marker), h - B); ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 11);
  if (xlabel && !xticks) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}

// ------------------------------------------------------------------ the integrators, on x = [q, v]
const METHODS = [
  { id: "euler", name: "explicit Euler", color: "#d1242f", evals: 1 },
  { id: "semi", name: "semi-implicit Euler", color: "#2e9d4a", evals: 1 },
  { id: "mid", name: "midpoint (RK2)", color: "#d9822b", evals: 2 },
  { id: "verlet", name: "velocity Verlet", color: "#8b3fd1", evals: 1 },
  { id: "rk4", name: "RK4", color: "#2457d6", evals: 4 },
  { id: "impl", name: "implicit Euler", color: "#6e7781", evals: 3 },
];

/** sys: {acc(q) → acceleration, dacc(q) → its derivative}. One step of method id from x = [q, v]. */
function step(id, sys, x, h) {
  const f = (s) => [s[1], sys.acc(s[0])];
  const [q, v] = x;
  switch (id) {
    case "euler": { const d = f(x); return [q + h * d[0], v + h * d[1]]; }
    case "semi": { const vn = v + h * sys.acc(q); return [q + h * vn, vn]; }
    case "mid": { const k1 = f(x), k2 = f([q + (h / 2) * k1[0], v + (h / 2) * k1[1]]); return [q + h * k2[0], v + h * k2[1]]; }
    case "verlet": { const a = sys.acc(q), qn = q + h * v + 0.5 * h * h * a; return [qn, v + 0.5 * h * (a + sys.acc(qn))]; }
    case "rk4": {
      const k1 = f(x), k2 = f([q + (h / 2) * k1[0], v + (h / 2) * k1[1]]);
      const k3 = f([q + (h / 2) * k2[0], v + (h / 2) * k2[1]]), k4 = f([q + h * k3[0], v + h * k3[1]]);
      return [q + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), v + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])];
    }
    case "impl": {
      // Newton on y = x + h f(y):  r = [yq − q − h yv, yv − v − h a(yq)],  J = [[1, −h], [−h a'(yq), 1]]
      let yq = q, yv = v;
      for (let i = 0; i < 30; i++) {
        const r0 = yq - q - h * yv, r1 = yv - v - h * sys.acc(yq);
        const j10 = -h * sys.dacc(yq); // J = [[1, −h], [j10, 1]], det = 1 + h j10
        const D = 1 + h * j10;
        const dq = (r0 + h * r1) / D, dv = (r1 - j10 * r0) / D;
        yq -= dq; yv -= dv;
        if (Math.abs(dq) + Math.abs(dv) < 1e-13) break;
      }
      return [yq, yv];
    }
  }
}

// ==========================================================================
// Tab 1: phase portraits and energy

const SYSTEMS = [
  { name: "spring", w: 2 * Math.PI, x0: [1, 0], acc: (q) => -4 * Math.PI ** 2 * q, dacc: () => -4 * Math.PI ** 2, E: (x) => 0.5 * x[1] ** 2 + 2 * Math.PI ** 2 * x[0] ** 2, period: 1 },
  { name: "pendulum", w: Math.sqrt(G), x0: [Math.PI / 2, 0], acc: (q) => -G * Math.sin(q), dacc: (q) => -G * Math.cos(q), E: (x) => 0.5 * x[1] ** 2 + G * (1 - Math.cos(x[0])), period: 2.36784 },
];
const t1 = { sys: 0, h: 0.05, on: { euler: true, semi: true, mid: false, verlet: false, rk4: true, impl: true }, T: 12, t: 0, play: true, traj: null, fit: true };

function compute1() {
  const sys = SYSTEMS[t1.sys], n = Math.round(t1.T / t1.h);
  t1.traj = {};
  for (const m of METHODS) {
    const xs = [sys.x0.slice()];
    let x = sys.x0.slice();
    for (let k = 0; k < n; k++) {
      x = step(m.id, sys, x, t1.h);
      if (!Number.isFinite(x[0]) || Math.abs(x[1]) > 1e6) x = [NaN, NaN];
      xs.push(x);
    }
    t1.traj[m.id] = xs;
  }
}

function refresh1() {
  const sys = SYSTEMS[t1.sys], E0 = sys.E(sys.x0);
  const k = Math.min(Math.round(t1.t / t1.h), Math.round(t1.T / t1.h));
  const rows = METHODS.filter((m) => t1.on[m.id]).map((m) => {
    const x = t1.traj[m.id][k], E = sys.E(x);
    const r = Number.isFinite(E) ? E / E0 : NaN;
    const cls = !Number.isFinite(r) || Math.abs(r - 1) > 0.1 ? "bad" : Math.abs(r - 1) > 0.01 ? "" : "ok";
    return `<span class="hd" style="color:${m.color}">${m.name}</span><span class="${cls}">${!Number.isFinite(r) ? "blew up" : r < 10 ? `${r >= 1 ? "+" : "−"}${num(Math.abs(100 * (r - 1)), 1)}%` : `×${r.toExponential(0).replace("e+", "×10^")}`}</span><span>${m.evals === 3 ? "~3" : m.evals} f / step</span>`;
  }).join("");
  panel.querySelector("#st1").innerHTML = `<div class="stats"><span class="hd">t = ${num(t1.t, 2)} s</span><span class="hd">energy change</span><span class="hd">cost</span>${rows}</div>`;
  const n = Math.round(t1.T / t1.h), ts = Array.from({ length: n + 1 }, (_, i) => i * t1.h);
  const series = METHODS.filter((m) => t1.on[m.id]).map((m) => ({ xs: ts, ys: t1.traj[m.id].map((x) => sys.E(x) / E0), color: m.color, width: 1.4 }));
  series.unshift({ xs: [0, t1.T], ys: [1, 1], color: "#c4c9d0", width: 1, dash: [4, 3] });
  chart(panel.querySelector("#ch1"), {
    xmin: 0, xmax: t1.T, ymin: 0, ymax: 2, series, marker: t1.t,
    yticks: [[0, "0"], [1, "1"], [2, "2"]], title: "energy ÷ starting energy", xlabel: "time (s)",
  });
  const z = t1.h * sys.w, steps = sys.period / t1.h;
  const nt = panel.querySelector("#n1");
  nt.className = z >= 2 && t1.on.semi ? "note warn" : "note";
  nt.innerHTML = `h ω = ${num(z, 2)} (${num(steps, 0)} steps per period). ` + (z >= 2
    ? "Above h ω = 2 even semi-implicit Euler and Verlet go unstable."
    : "Explicit Euler spirals out (it gains energy every step), implicit Euler spirals in, the symplectic methods wobble around the true orbit, and RK4 sits on it.");
}

function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Six integrators</h2>
    <div id="sy1"></div>
    <div id="sl1"></div>
    <div id="tg1" style="display:grid;grid-template-columns:1fr 1fr;gap:0 .6rem;margin:.3rem 0"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="ch1" style="height:120px"></canvas>
    <p class="note" id="n1"></p>`;
  const recompute = () => { compute1(); t1.t = 0; t1.fit = true; refresh1(); stage.draw(); };
  segmented(panel.querySelector("#sy1"), ["spring", "pendulum from 90°"], t1.sys, (i) => { t1.sys = i; recompute(); });
  slider(panel.querySelector("#sl1"), { label: "step h", min: 0.005, max: 0.3, step: 0.005, value: t1.h, unit: " s", decimals: 3, onInput: (v) => { t1.h = v; recompute(); } });
  const tg = panel.querySelector("#tg1");
  for (const m of METHODS) {
    toggle(tg, `<span style="color:${m.color}">●</span> ${m.name}`, t1.on[m.id], (v) => { t1.on[m.id] = v; refresh1(); stage.draw(); });
  }
  const b1 = panel.querySelector("#b1");
  const pb = button(b1, t1.play ? "Pause" : "Play", () => { t1.play = !t1.play; pb.textContent = t1.play ? "Pause" : "Play"; }, { primary: true });
  button(b1, "Restart", () => { t1.t = 0; refresh1(); });
  button(b1, "Jump to end", () => { t1.t = t1.T; refresh1(); stage.draw(); });
  stage.handles = [];
  caption.innerHTML = "<b>Phase portrait</b>: position against velocity ÷ ω. The true motion stays on the grey orbit forever, because energy is conserved.";
  hint.textContent = "Pick methods · change the step";
  compute1();
  refresh1();
  let f = 0;
  startLoop((dt) => {
    if (t1.play && t1.t < t1.T) t1.t = Math.min(t1.T, t1.t + dt);
    if (f++ % 4 === 0) refresh1();
    stage.draw();
  });
}

function draw1(s) {
  const sys = SYSTEMS[t1.sys];
  const R = sys.name === "spring" ? 2.2 : Math.PI * 1.1;
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, -R, R, -R * 0.8, R * 0.8);
  }
  s.grid({ minor: 0.25, major: 1 });
  const P = (x) => (sys.name === "spring" ? [x[0], x[1] / sys.w] : [wrapPi(x[0]), x[1] / sys.w]);
  // the true orbit
  const orbit = [];
  for (let k = 0; k <= 200; k++) {
    const th = -Math.PI + (2 * Math.PI * k) / 200;
    if (sys.name === "spring") orbit.push([Math.cos(th), Math.sin(th)]);
  }
  if (sys.name === "spring") s.poly(orbit, { stroke: "#c4c9d0", width: 5 });
  else {
    const E0 = sys.E(sys.x0), top = [], bot = [];
    for (let k = 0; k <= 200; k++) {
      const q = -Math.PI / 2 + (Math.PI * k) / 200, v = Math.sqrt(Math.max(0, 2 * (E0 - G * (1 - Math.cos(q)))));
      top.push([q, v / sys.w]); bot.push([q, -v / sys.w]);
    }
    s.poly([...top, ...bot.reverse()], { stroke: "#c4c9d0", width: 5 });
    // the separatrix
    const sep = [], sep2 = [];
    for (let k = 0; k <= 200; k++) { const q = -Math.PI + (2 * Math.PI * k) / 200; sep.push([q, (2 * Math.cos(q / 2) * Math.sqrt(G)) / sys.w]); sep2.push([q, (-2 * Math.cos(q / 2) * Math.sqrt(G)) / sys.w]); }
    s.poly(sep, { stroke: "#d5c3ea", width: 1, dash: [4, 4], closed: false });
    s.poly(sep2, { stroke: "#d5c3ea", width: 1, dash: [4, 4], closed: false });
  }
  const k = Math.min(Math.round(t1.t / t1.h), t1.traj[METHODS[0].id].length - 1);
  for (const m of METHODS) {
    if (!t1.on[m.id]) continue;
    const xs = t1.traj[m.id];
    let seg = [];
    const flush = () => { if (seg.length > 1) s.poly(seg, { stroke: m.color, width: 1.6, closed: false }); seg = []; };
    for (let i = 0; i <= k; i++) {
      if (!Number.isFinite(xs[i][0])) { flush(); break; }
      const p = P(xs[i]);
      if (seg.length && Math.abs(p[0] - seg[seg.length - 1][0]) > Math.PI) flush();
      seg.push([clamp(p[0], -50, 50), clamp(p[1], -50, 50)]);
    }
    flush();
    if (Number.isFinite(xs[k][0])) s.dot(P(xs[k]).map((v) => clamp(v, -50, 50)), { r: 5, color: m.color });
  }
  const [sx, sy] = s.toScreen([R * 0.98, -R * 0.78]);
  const ctx = s.ctx;
  ctx.save(); ctx.font = "11px system-ui"; ctx.fillStyle = GREY; ctx.textAlign = "right";
  ctx.fillText(sys.name === "spring" ? "horizontal: position · vertical: velocity ÷ ω" : "horizontal: angle (rad) · vertical: rate ÷ √(g/ℓ)", sx, sy);
  ctx.restore();
}

// ==========================================================================
// Tab 2: stability regions

const cmul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
const cabs = (a) => Math.hypot(a[0], a[1]);
const AMP = {
  euler: (z) => [1 + z[0], z[1]],
  mid: (z) => { const z2 = cmul(z, z); return [1 + z[0] + z2[0] / 2, z[1] + z2[1] / 2]; },
  rk4: (z) => { const z2 = cmul(z, z), z3 = cmul(z2, z), z4 = cmul(z3, z); return [1 + z[0] + z2[0] / 2 + z3[0] / 6 + z4[0] / 24, z[1] + z2[1] / 2 + z3[1] / 6 + z4[1] / 24]; },
  impl: (z) => { const d = (1 - z[0]) ** 2 + z[1] ** 2; return [(1 - z[0]) / d, z[1] / d]; },
};
const STAB = METHODS.filter((m) => AMP[m.id]);
const t2 = { show: 2, z: [-0.2, 1.5], fit: true, img: null, imgKey: "" };

function refresh2() {
  const rows = STAB.map((m) => {
    const r = cabs(AMP[m.id](t2.z));
    return `<span class="hd" style="color:${m.color}">${m.name}</span><span class="${r > 1 + 1e-9 ? "bad" : "ok"}">${num(r, 3)}</span><span>${r > 1 + 1e-9 ? "grows" : r > 0.999 ? "neutral" : "decays"}</span>`;
  }).join("");
  panel.querySelector("#st2").innerHTML = `<div class="stats"><span class="hd">z = h λ</span><span>${num(t2.z[0], 2)} ${t2.z[1] < 0 ? "−" : "+"} ${num(Math.abs(t2.z[1]), 2)} i</span><span></span><span class="hd">method</span><span class="hd">|R(z)|</span><span class="hd"></span>${rows}</div>`;
  const K = 30, ks = Array.from({ length: K + 1 }, (_, i) => i);
  const series = STAB.map((m) => { const r = cabs(AMP[m.id](t2.z)); return { xs: ks, ys: ks.map((k) => r ** k), color: m.color, width: 1.5 }; });
  const ex = Math.exp(t2.z[0]);
  series.push({ xs: ks, ys: ks.map((k) => ex ** k), color: INK2, width: 1, dash: [4, 3] });
  chart(panel.querySelector("#ch2"), {
    xmin: 0, xmax: K, ymin: -6, ymax: 6, series, log: true,
    yticks: [[-6, "10⁻⁶"], [-3, "10⁻³"], [0, "1"], [3, "10³"], [6, "10⁶"]], title: "|x| after k steps of ẋ = λx (dashed: exact)", xlabel: "steps k",
  });
  const n = panel.querySelector("#n2");
  const onAxis = Math.abs(t2.z[0]) < 0.03;
  n.className = "note";
  n.innerHTML = onAxis
    ? "<b>On the imaginary axis:</b> an undamped oscillator, λ = ±iω. Explicit Euler and the midpoint method grow, implicit Euler decays, and RK4 is almost neutral up to |z| = 2.83."
    : t2.z[0] < -2.5
      ? "<b>A stiff, fast-decaying mode.</b> The exact solution dies away, but explicit methods are outside their regions here and blow up. Implicit Euler is stable anywhere in the left half-plane."
      : "Shaded: where the selected method is stable, |R(z)| ≤ 1. Outlines: the other methods' boundaries. A smaller step h pulls z towards 0, into every region.";
}

function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Stability regions</h2>
    <div id="m2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="ch2" style="height:140px"></canvas>
    <p class="note" id="n2"></p>`;
  segmented(panel.querySelector("#m2"), STAB.map((m) => m.name.replace(" (RK2)", "")), t2.show, (i) => { t2.show = i; refresh2(); stage.draw(); });
  const b2 = panel.querySelector("#b2");
  const preset = (z) => () => { t2.z = z; refresh2(); stage.draw(); };
  button(b2, "oscillator", preset([0, 1]));
  button(b2, "decay", preset([-1.5, 0]));
  button(b2, "stiff", preset([-3.5, 0]));
  stage.handles = [];
  stage.addHandle({ get: () => t2.z, set: (p) => { t2.z = [clamp(p[0], -5, 3), clamp(p[1], -3.5, 3.5)]; refresh2(); }, color: "#d1242f", radius: 8 });
  caption.innerHTML = "<b>Stability</b>: each method turns ẋ = λx into x<sub>k+1</sub> = R(z) x<sub>k</sub> with z = h λ. Drag z; the method is stable where |R(z)| ≤ 1.";
  hint.textContent = "Drag z = hλ";
  refresh2();
  stage.draw();
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, -4.6, 2.4, -3.4, 3.4);
  }
  const ctx = s.ctx, m = STAB[t2.show];
  // shade the stability region of the selected method, at a coarse resolution
  const step = 3, W = Math.ceil(s.w / step), H = Math.ceil(s.h / step);
  const key = `${m.id}|${s.w}|${s.h}|${s.scale}|${s.center}`;
  if (t2.imgKey !== key) {
    const off = document.createElement("canvas");
    off.width = W; off.height = H;
    const octx = off.getContext("2d"), img = octx.createImageData(W, H);
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const z = s.toWorld([i * step + step / 2, j * step + step / 2]), r = cabs(AMP[m.id](z));
      const k = 4 * (j * W + i);
      if (r <= 1) { img.data[k] = 205; img.data[k + 1] = 222; img.data[k + 2] = 245; img.data[k + 3] = 255; }
      else { img.data[k] = 255; img.data[k + 1] = 255; img.data[k + 2] = 255; img.data[k + 3] = 0; }
    }
    octx.putImageData(img, 0, 0);
    t2.img = off; t2.imgKey = key;
  }
  ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(t2.img, 0, 0, W * step, H * step); ctx.restore();
  s.grid({ minor: 0.5, major: 1 });
  // boundaries |R| = 1 of every method: cells whose neighbour is on the other side, cached per view
  const bkey = `${s.w}|${s.h}|${s.scale}|${s.center}`;
  if (t2.bKey !== bkey) {
    const off = document.createElement("canvas");
    off.width = W; off.height = H;
    const octx = off.getContext("2d"), img = octx.createImageData(W, H);
    for (const mm of STAB) {
      const rgb = [1, 3, 5].map((o) => parseInt(mm.color.slice(o, o + 2), 16));
      const ins = new Uint8Array(W * H);
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) ins[j * W + i] = cabs(AMP[mm.id](s.toWorld([i * step + step / 2, j * step + step / 2]))) <= 1 ? 1 : 0;
      for (let j = 0; j < H - 1; j++) for (let i = 0; i < W - 1; i++) {
        const a = ins[j * W + i];
        if (a !== ins[j * W + i + 1] || a !== ins[(j + 1) * W + i]) {
          const k = 4 * (j * W + i);
          img.data[k] = rgb[0]; img.data[k + 1] = rgb[1]; img.data[k + 2] = rgb[2]; img.data[k + 3] = 255;
        }
      }
    }
    octx.putImageData(img, 0, 0);
    t2.bImg = off; t2.bKey = bkey;
  }
  ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(t2.bImg, 0, 0, W * step, H * step); ctx.restore();  s.line([-5, 0], [3, 0], { color: INK2, width: 1 });
  s.line([0, -3.6], [0, 3.6], { color: INK2, width: 1 });
  s.text([2.2, -0.15], "Re(hλ)", { color: INK2, align: "right", font: "11px system-ui" });
  s.text([0.08, 3.3], "Im(hλ)", { color: INK2, font: "11px system-ui" });
  s.text([0.1, 2.83], "2.83i", { color: "#2457d6", font: "10px system-ui" });
  s.dot([0, 2.83], { r: 2.5, color: "#2457d6" });
  s.dot([t2.z[0], -t2.z[1]], { r: 5, color: "#d1242f", alpha: 0.35 });
  s.text(t2.z, "z = hλ", { color: "#d1242f", offset: [10, -10], font: "600 12px system-ui" });
}

// ==========================================================================
// Tab 3: order and cost

const HS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001];
const t3 = { hi: 3, data: null };

function compute3() {
  const sys = SYSTEMS[1], T = 2;
  // reference: RK4 with 0.1 ms steps
  let x = sys.x0.slice();
  for (let k = 0; k < 20000; k++) x = step("rk4", sys, x, 1e-4);
  const ref = x;
  t3.data = METHODS.map((m) => {
    const errs = HS.map((h) => {
      let y = sys.x0.slice();
      const n = Math.round(T / h);
      for (let k = 0; k < n; k++) y = step(m.id, sys, y, h);
      return Math.hypot(y[0] - ref[0], (y[1] - ref[1]) / Math.sqrt(G)) + 1e-16;
    });
    const evals = HS.map((h) => (m.evals * T) / h);
    // fitted order from the smaller steps
    const idx = HS.map((h, i) => i).filter((i) => HS[i] <= 0.02 && errs[i] > 1e-13);
    const lx = idx.map((i) => Math.log(HS[i])), ly = idx.map((i) => Math.log(errs[i]));
    const mx = lx.reduce((a, b) => a + b, 0) / lx.length, my = ly.reduce((a, b) => a + b, 0) / ly.length;
    const p = lx.reduce((a, v, i) => a + (v - mx) * (ly[i] - my), 0) / lx.reduce((a, v) => a + (v - mx) ** 2, 0);
    return { m, errs, evals, p };
  });
}

function refresh3() {
  const h = HS[t3.hi];
  const rows = t3.data.map(({ m, errs, p }) => `<span class="hd" style="color:${m.color}">${m.name}</span><span>${num(p, 2)}</span><span>${errs[t3.hi].toExponential(1)}</span>`).join("");
  panel.querySelector("#st3").innerHTML = `<div class="stats"><span class="hd">method</span><span class="hd">order</span><span class="hd">error at ${h * 1000} ms</span>${rows}</div>`;
  chart(panel.querySelector("#ch3"), {
    xmin: 1, xmax: 7, ymin: -12, ymax: 1, log: true,
    series: t3.data.map(({ m, errs, evals }) => ({ xs: evals.map((e) => Math.log10(e)), ys: errs, color: m.color, width: 1.4, dots: true })),
    yticks: [[-12, "10⁻¹²"], [-8, "10⁻⁸"], [-4, "10⁻⁴"], [0, "1"]], xticks: [[1, "10"], [3, "10³"], [5, "10⁵"], [7, "10⁷"]],
    title: "error against cost (evaluations of f)",
  });
  const n = panel.querySelector("#n3");
  n.className = "note";
  n.innerHTML = "Halve h and a first-order method's error halves; RK4's falls 16×. On the cost chart the steepest line wins: for any error below about 10⁻³, RK4 is cheapest, even at four evaluations per step.";
}

function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Order</h2>
    <div id="hs3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3" style="height:150px"></canvas>
    <p class="note" id="n3"></p>`;
  segmented(panel.querySelector("#hs3"), HS.map((h) => `${h * 1000}`), t3.hi, (i) => { t3.hi = i; refresh3(); stage.draw(); });
  panel.querySelector("#hs3").insertAdjacentHTML("beforeend", `<span style="font-size:.8rem;color:var(--ink-2);margin-left:.4rem">ms</span>`);
  stage.handles = [];
  caption.innerHTML = "<b>Convergence</b>: the pendulum released at 90°, integrated to t = 2 s with steps from 100 ms to 1 ms. Error against step on log–log axes: the slope is the order.";
  hint.textContent = "Pick a step size";
  if (!t3.data) compute3();
  refresh3();
  stage.draw();
}

function draw3(s) {
  const ctx = s.ctx, w = s.w, h = s.h;
  const L = 70, R = 190, T = 70, B = 50;
  const xmin = -3.15, xmax = -0.95, ymin = -13, ymax = 1;
  const X = (lh) => L + ((lh - xmin) / (xmax - xmin)) * (w - L - R);
  const Y = (le) => T + (1 - (clamp(le, ymin, ymax) - ymin) / (ymax - ymin)) * (h - T - B);
  ctx.save();
  ctx.font = "11px system-ui";
  ctx.strokeStyle = "#e2e5ea"; ctx.fillStyle = "#6e7781"; ctx.lineWidth = 1;
  for (let e = ymin; e <= ymax; e += 2) {
    ctx.beginPath(); ctx.moveTo(L, Y(e)); ctx.lineTo(w - R, Y(e)); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(`10${sup(e)}`, L - 6, Y(e) + 4);
  }
  for (const hh of [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]) {
    const x = X(Math.log10(hh));
    ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, h - B); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(`${hh * 1000} ms`, x, h - B + 16);
  }
  ctx.fillText("step h", (L + w - R) / 2, h - B + 34);
  ctx.save(); ctx.translate(18, (T + h - B) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("error at t = 2 s (rad)", 0, 0); ctx.restore();
  // the chosen step
  const xs = X(Math.log10(HS[t3.hi]));
  ctx.strokeStyle = INK2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(xs, T); ctx.lineTo(xs, h - B); ctx.stroke(); ctx.setLineDash([]);
  for (const { m, errs, p } of t3.data) {
    ctx.strokeStyle = m.color; ctx.fillStyle = m.color; ctx.lineWidth = 2;
    ctx.beginPath();
    HS.forEach((hh, i) => { const px = X(Math.log10(hh)), py = Y(Math.log10(errs[i])); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    ctx.stroke();
    HS.forEach((hh, i) => { ctx.beginPath(); ctx.arc(X(Math.log10(hh)), Y(Math.log10(errs[i])), i === t3.hi ? 5 : 3, 0, 2 * Math.PI); ctx.fill(); });
    ctx.textAlign = "left"; ctx.font = "600 11px system-ui";
    ctx.fillText(`${m.name}: slope ${num(p, 1)}`, X(Math.log10(0.1)) + 10, Y(Math.log10(errs[0])) + 4);
  }
  ctx.restore();
}

function sup(n) {
  const map = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  return String(n).split("").map((c) => map[c] ?? c).join("");
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Phase portrait", "Stability", "Convergence"], (i) => {
  stopLoop();
  tab = i;
  if (i === 0) t1.fit = true;
  if (i === 1) t2.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#stability": 1, "#order": 2 }[location.hash] ?? 0);
reportHeight();
