// Planar Arm Lab: Lesson 2.2
//   Tab 1  "Forward kinematics"  build an arm from R and P joints; each link transform and their product, live
//   Tab 2  "Workspace"           reachable and dexterous regions of a 3R arm, with joint limits
//   Tab 3  "Joint-space moves"   a straight line in joint space is a curve in the world (and vice versa)

import { Stage, COLORS } from "../../../assets/js/lib/stage2d.js";
import { se2, mul, angle, trans, deg, toDeg, wrap } from "../../../assets/js/lib/se2.js";
import { matrix, num, slider, tabs, button, segmented, toggle, reportHeight, animate, seCls, sym } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 120, center: [0.8, 0.5] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const eq = (...parts) => `<div class="eq">${parts.join("")}</div>`;
let cancelAnim = () => {};
let tab = 0;

const sub2 = (a, b) => [a[0] - b[0], a[1] - b[1]];
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const dir = (t) => [Math.cos(t), Math.sin(t)];

// ------------------------------------------------------------------ drawing helpers
function bar(s, a, b, color = INK2, w = 7, alpha = 1, dash = null) {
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
  ctx.beginPath();
  for (let i = -14; i <= 10; i += 5) {
    ctx.moveTo(x + i, y + 23);
    ctx.lineTo(x + i + 5, y + 18);
  }
  ctx.stroke();
  ctx.restore();
}

function circle(s, c, r, { fill = null, stroke = null, width = 1, dash = null, alpha = 1 } = {}) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(c);
  ctx.save();
  ctx.globalAlpha = alpha;
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0, r * s.scale), 0, 2 * Math.PI);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  ctx.restore();
}

function fitView(s, x0, x1, y0, y1, frac = 0.86) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}

function drawChart(cv, { series, xmax = 1, ymin = 0, ymax, cursor = null, ylabel = "", xlabel = "" }) {
  const ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr;
  cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const L = 8, B = 16, T = 14;
  const X = (x) => L + (x / xmax) * (w - L - 8), Y = (y) => h - B - ((y - ymin) / (ymax - ymin)) * (h - B - T);
  ctx.strokeStyle = "#c9ced6";
  ctx.beginPath();
  ctx.moveTo(L, Y(0));
  ctx.lineTo(w - 8, Y(0));
  ctx.stroke();
  ctx.fillStyle = "#9aa2ad";
  ctx.font = "10px system-ui";
  ctx.fillText(ylabel, L + 2, 10);
  ctx.textAlign = "right";
  ctx.fillText(xlabel, w - 8, h - 3);
  for (const sr of series) {
    ctx.strokeStyle = sr.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    sr.xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(sr.ys[i])) : ctx.moveTo(X(x), Y(sr.ys[i]))));
    ctx.stroke();
  }
  if (cursor) {
    ctx.fillStyle = cursor.color;
    ctx.beginPath();
    ctx.arc(X(cursor.x), Y(cursor.y), 4.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

// ==========================================================================
// Kinematics

/** One link: Rot(α) · J(q) · Trans(l, 0). */
function link(kind, q, l, a = 0) {
  const J = kind === "R" ? se2(q, 0, 0) : se2(0, q, 0);
  return mul(mul(se2(a, 0, 0), J), se2(0, l, 0));
}

/** All frames, base first. */
function frames(kinds, q, L, A) {
  let T = se2(0, 0, 0);
  const F = [T];
  for (let i = 0; i < q.length; i++) {
    T = mul(T, link(kinds[i], q[i], L[i], A[i]));
    F.push(T);
  }
  return F;
}

// ==========================================================================
// Tab 1: forward kinematics

const PRESETS = {
  "2R arm": { kinds: "RR", L: [1.0, 0.8], A: [0, 0], q: [deg(30), deg(45)] },
  "3R arm": { kinds: "RRR", L: [1.0, 0.8, 0.4], A: [0, 0, 0], q: [deg(20), deg(50), deg(-40)] },
  "Polar arm (RP)": { kinds: "RP", L: [0, 0.15], A: [0, 0], q: [deg(40), 1.1] },
  "Gantry (PP, α₂ = 90°)": { kinds: "PP", L: [0, 0], A: [0, deg(90)], q: [1.2, 0.7] },
  "RPR": { kinds: "RPR", L: [0, 0, 0.4], A: [0, 0, 0], q: [deg(30), 0.9, deg(-60)] },
  "5R snake": { kinds: "RRRRR", L: [0.6, 0.5, 0.4, 0.3, 0.2], A: [0, 0, 0, 0, 0], q: [10, 30, 30, 30, 30].map(deg) },
};
const PMAX = 2.0;
const t1 = { preset: "3R arm", frames: true, ghost: false, err: 0, noise: null, fit: true };

function loadPreset(name) {
  const p = PRESETS[name];
  Object.assign(t1, { preset: name, kinds: p.kinds, L: [...p.L], A: [...p.A], q: [...p.q], fit: true });
  t1.noise = Array.from({ length: 400 }, () => Array.from({ length: p.kinds.length }, () => 2 * Math.random() - 1));
}

/** Where a joint's knob sits: the end of its link, or a short way along it if the link has no length. */
function knob(F, i) {
  const k = t1.kinds[i];
  const p = trans(F[i]);
  if (k === "P" || t1.L[i] > 0.05) return trans(F[i + 1]);
  const phi = angle(F[i]) + t1.A[i] + t1.q[i];
  return [p[0] + 0.35 * Math.cos(phi), p[1] + 0.35 * Math.sin(phi)];
}

function setFromKnob(i, target) {
  const F = frames(t1.kinds, t1.q, t1.L, t1.A);
  const p = trans(F[i]);
  const base = angle(F[i]) + t1.A[i];
  if (t1.kinds[i] === "R") {
    const v = sub2(target, p);
    t1.q[i] = wrap(Math.atan2(v[1], v[0]) - base);
  } else {
    const u = dir(base);
    const along = (target[0] - p[0]) * u[0] + (target[1] - p[1]) * u[1];
    t1.q[i] = Math.max(0, Math.min(PMAX, along - t1.L[i]));
  }
  refresh1(true);
}

function refresh1(syncSliders = false) {
  const { kinds, q, L, A } = t1;
  const F = frames(kinds, q, L, A);
  const n = kinds.length;
  if (syncSliders) t1.qs.forEach((s, i) => s.set(kinds[i] === "R" ? toDeg(q[i]) : q[i]));
  const factors = q.map((qi, i) => matrix(link(kinds[i], qi, L[i], A[i]), { decimals: 2, cls: seCls }));
  const lhs = sym("0", "T", String(n));
  const names = q.map((_, i) => sym(String(i), "T", String(i + 1))).join(" ");
  panel.querySelector("#chain").innerHTML =
    eq(`${lhs} <span class="op">=</span> ${names}`) +
    `<div class="eq chainq">${factors.join("")}<span class="op">=</span>${matrix(F[n], { decimals: 3, cls: seCls })}</div>`;
  const tip = trans(F[n]);
  const allR = [...kinds].every((k) => k === "R");
  let abs = "";
  if (allR) {
    let acc = 0;
    abs = q.map((qi, i) => `φ<sub>${i + 1}</sub> = ${num(toDeg((acc += qi)), 0)}°`).join(" · ");
  }
  panel.querySelector("#pose").innerHTML = `
    <div class="stats">
      <span class="hd">tip x</span><span>${num(tip[0], 3)}</span><span></span>
      <span class="hd">tip y</span><span>${num(tip[1], 3)}</span><span></span>
      <span class="hd">tip φ</span><span>${num(toDeg(angle(F[n])), 1)}°</span><span></span>
    </div>
    ${allR ? `<p class="small">Link angles from the base (running sums): ${abs}</p>` : `<p class="small">Prismatic joints slide along their link's x axis; α is a fixed mounting angle.</p>`}`;
  // error bound: revolute joints only
  const d = deg(t1.err);
  const bound = kinds.split("").reduce((acc, k, i) => acc + (k === "R" ? dist(tip, trans(F[i])) * d : 0), 0);
  panel.querySelector("#errb").innerHTML = t1.err > 0
    ? `Every revolute joint is off by up to ±${num(t1.err, 2)}°. Bound: Σ |p − o<sub>i</sub>| δ = <b>${num(1000 * bound, 1)} mm</b> (dashed circle). The dots are 400 random cases.`
    : "Set a joint error to see where the tip could really be.";
  const gh = panel.querySelector("#ghostnote");
  gh.hidden = !t1.ghost;
  if (t1.ghost && allR) {
    let p = [0, 0];
    q.forEach((qi, i) => (p = [p[0] + L[i] * Math.cos(qi), p[1] + L[i] * Math.sin(qi)]));
    gh.innerHTML = `Red ghost: each θ<sub>i</sub> used as an angle from the base. Its tip is ${num(dist(p, tip), 2)} m from the real one.`;
  } else if (t1.ghost) gh.innerHTML = "The absolute-angle ghost needs an all-revolute arm.";
  stage.draw();
}

function buildTab1() {
  if (!t1.kinds) loadPreset(t1.preset);
  panel.innerHTML = `
    <h2>Arm</h2>
    <div class="pick"><select id="pre">${Object.keys(PRESETS).map((k) => `<option>${k}</option>`).join("")}</select></div>
    <div class="grp">joint values</div><div id="qs"></div>
    <div class="grp">link lengths</div><div id="ls"></div>
    <h2>The chain</h2>
    <div id="chain"></div>
    <div id="pose"></div>
    <div id="o1"></div>
    <p class="note warn" id="ghostnote" hidden></p>
    <h2>Small joint errors</h2>
    <div id="es"></div>
    <p class="note" id="errb"></p>
    <div class="key"><span><i style="background:${INK2}"></i>links</span><span><i style="background:#c9ced6"></i>prismatic rail</span><span><i style="background:${BLUE}"></i>drag a knob to move that joint</span></div>`;
  const sel = panel.querySelector("#pre");
  sel.value = t1.preset;
  sel.addEventListener("change", () => { loadPreset(sel.value); buildTab1(); });
  const qs = panel.querySelector("#qs"), ls = panel.querySelector("#ls");
  t1.qs = t1.kinds.split("").map((k, i) =>
    k === "R"
      ? slider(qs, { label: `θ<sub>${i + 1}</sub>`, min: -180, max: 180, step: 1, value: toDeg(t1.q[i]), unit: "°", decimals: 0, onInput: (v) => { t1.q[i] = deg(v); refresh1(); } })
      : slider(qs, { label: `d<sub>${i + 1}</sub>`, min: 0, max: PMAX, step: 0.01, value: t1.q[i], unit: " m", decimals: 2, onInput: (v) => { t1.q[i] = v; refresh1(); } }),
  );
  t1.kinds.split("").forEach((_, i) =>
    slider(ls, { label: `l<sub>${i + 1}</sub>`, min: 0, max: 1.5, step: 0.01, value: t1.L[i], unit: " m", decimals: 2, onInput: (v) => { t1.L[i] = v; refresh1(); } }),
  );
  const o1 = panel.querySelector("#o1");
  toggle(o1, "show every link frame", t1.frames, (v) => { t1.frames = v; stage.draw(); });
  toggle(o1, "show the absolute-angle mistake", t1.ghost, (v) => { t1.ghost = v; refresh1(); });
  slider(panel.querySelector("#es"), { label: "±δ", min: 0, max: 3, step: 0.05, value: t1.err, unit: "°", decimals: 2, onInput: (v) => { t1.err = v; refresh1(); } });

  stage.handles = [];
  t1.kinds.split("").forEach((k, i) => {
    stage.addHandle({
      get: () => knob(frames(t1.kinds, t1.q, t1.L, t1.A), i),
      set: (p) => setFromKnob(i, p),
      color: k === "R" ? BLUE : ORANGE,
      ring: !(k === "P" || t1.L[i] > 0.05),
    });
  });
  caption.innerHTML = "<b>Forward kinematics</b>: the tip's pose is the product of one transform per link, Rot(α)·J(q)·Trans(l). Drag a knob or use the sliders.";
  hint.textContent = "Drag knobs · drag background to pan · scroll to zoom";
  refresh1();
}

function draw1(s) {
  const { kinds, q, L, A } = t1;
  const reach = L.reduce((a, b) => a + b, 0) + [...kinds].filter((k) => k === "P").length * PMAX;
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    const r = Math.max(1, Math.min(reach, 3));
    fitView(s, -0.6 * r, 1.2 * r, -0.5 * r, 1.1 * r);
  }
  s.grid();
  const F = frames(kinds, q, L, A);
  const n = kinds.length;
  // error cloud
  if (t1.err > 0) {
    const d = deg(t1.err);
    const tip = trans(F[n]);
    const bound = [...kinds].reduce((acc, k, i) => acc + (k === "R" ? dist(tip, trans(F[i])) * d : 0), 0);
    circle(s, tip, bound, { stroke: RED, width: 1.2, dash: [5, 4] });
    for (const z of t1.noise) {
      const qq = q.map((qi, i) => (kinds[i] === "R" ? qi + d * z[i] : qi));
      s.dot(trans(frames(kinds, qq, L, A)[n]), { r: 1.6, color: RED, alpha: 0.45 });
    }
  }
  // absolute-angle ghost
  if (t1.ghost && [...kinds].every((k) => k === "R")) {
    let p = [0, 0];
    q.forEach((qi, i) => {
      const e = [p[0] + L[i] * Math.cos(qi), p[1] + L[i] * Math.sin(qi)];
      bar(s, p, e, RED, 4, 0.6, [8, 6]);
      p = e;
    });
    s.dot(p, { r: 5, color: "white", stroke: RED });
  }
  baseGlyph(s, [0, 0]);
  for (let i = 0; i < n; i++) {
    const p = trans(F[i]);
    const u = dir(angle(F[i]) + A[i]);
    if (kinds[i] === "P") {
      bar(s, p, [p[0] + u[0] * PMAX, p[1] + u[1] * PMAX], "#c9ced6", 12, 0.8);
      const m = [p[0] + u[0] * q[i], p[1] + u[1] * q[i]];
      bar(s, p, m, ORANGE, 5);
      const e = trans(F[i + 1]);
      if (L[i] > 0) bar(s, m, e);
    } else {
      bar(s, p, trans(F[i + 1]));
    }
  }
  for (let i = 0; i < n; i++) {
    const p = trans(F[i]);
    if (kinds[i] === "R") s.dot(p, { r: 6, color: "white", stroke: INK2 });
    else s.dot(p, { r: 4, color: ORANGE });
  }
  if (t1.frames) for (let i = 0; i < n; i++) s.frame(F[i], { size: 0.22, width: 2, axisLabels: false, label: String(i), alpha: 0.85 });
  s.frame(F[n], { size: 0.32, label: String(n) });
}

// ==========================================================================
// Tab 2: workspace

const N2 = 220, K2 = 48;
const t2 = { l: [1.0, 0.6, 0.25], lim: [180, 180], q: [deg(30), deg(60), deg(-30)], target: [1.1, 0.6], img: null, fit: true, dirty: true, stats: null };

function computeWorkspace() {
  const [l1, l2, l3] = t2.l;
  const R = l1 + l2 + l3 + 0.05;
  const cell = (2 * R) / N2;
  const W2 = new Uint8Array(N2 * N2);
  const idx = (x, y) => {
    const i = Math.floor((x + R) / cell), j = Math.floor((y + R) / cell);
    return i < 0 || j < 0 || i >= N2 || j >= N2 ? -1 : j * N2 + i;
  };
  const M = 520;
  const a1 = deg(t2.lim[0]), a2 = deg(t2.lim[1]);
  for (let i = 0; i < M; i++) {
    const t1v = -a1 + (2 * a1 * i) / (M - 1);
    const e = [l1 * Math.cos(t1v), l1 * Math.sin(t1v)];
    for (let j = 0; j < M; j++) {
      const t2v = t1v - a2 + (2 * a2 * j) / (M - 1);
      const k = idx(e[0] + l2 * Math.cos(t2v), e[1] + l2 * Math.sin(t2v));
      if (k >= 0) W2[k] = 1;
    }
  }
  // dilate by one cell, so thin slivers of the workspace survive the grid
  const W2d = new Uint8Array(N2 * N2);
  for (let j = 1; j < N2 - 1; j++) {
    for (let i = 1; i < N2 - 1; i++) {
      if (W2[j * N2 + i]) for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) W2d[(j + dj) * N2 + i + di] = 1;
    }
  }
  W2.set(W2d);
  const reach = new Uint8Array(N2 * N2), dex = new Uint8Array(N2 * N2);
  const circ = Array.from({ length: K2 }, (_, k) => dir((2 * Math.PI * k) / K2));
  let nReach = 0, nDex = 0;
  for (let j = 0; j < N2; j++) {
    for (let i = 0; i < N2; i++) {
      const p = [-R + (i + 0.5) * cell, -R + (j + 0.5) * cell];
      let hits = 0;
      for (const c of circ) {
        const k = idx(p[0] - l3 * c[0], p[1] - l3 * c[1]);
        if (k >= 0 && W2[k]) hits++;
      }
      const k = j * N2 + i;
      reach[k] = hits > 0;
      dex[k] = hits === K2;
      nReach += reach[k];
      nDex += dex[k];
    }
  }
  const img = document.createElement("canvas");
  img.width = img.height = N2;
  const ctx = img.getContext("2d");
  const data = ctx.createImageData(N2, N2);
  for (let j = 0; j < N2; j++) {
    for (let i = 0; i < N2; i++) {
      const k = j * N2 + i, o = ((N2 - 1 - j) * N2 + i) * 4;
      if (dex[k]) data.data.set([36, 87, 214, 120], o);
      else if (reach[k]) data.data.set([109, 143, 216, 60], o);
    }
  }
  ctx.putImageData(data, 0, 0);
  Object.assign(t2, { img, R, cell, reach, dex, idx, dirty: false, stats: { reach: nReach * cell * cell, dex: nDex * cell * cell } });
}

function clampPose() {
  t2.q[0] = Math.max(-deg(t2.lim[0]), Math.min(deg(t2.lim[0]), t2.q[0]));
  t2.q[1] = Math.max(-deg(t2.lim[1]), Math.min(deg(t2.lim[1]), t2.q[1]));
}

function refresh2() {
  if (t2.dirty) computeWorkspace();
  const [l1, l2, l3] = t2.l;
  const L = [l1, l2, l3];
  const sum = l1 + l2 + l3, mx = Math.max(...L);
  const rmin = Math.max(0, mx - (sum - mx));
  const din = Math.abs(l1 - l2) + l3, dout = l1 + l2 - l3;
  const free = t2.lim[0] >= 180 && t2.lim[1] >= 180;
  const k = t2.idx(...t2.target);
  const status = k < 0 || !t2.reach[k] ? ["out of reach", "warn"] : t2.dex[k] ? ["reachable in every orientation (dexterous)", "good"] : ["reachable, but only in some orientations", ""];
  panel.querySelector("#ws").innerHTML = `
    <p class="small">Formulas for no joint limits:</p>
    ${eq(`r<sub>max</sub> = Σ l<sub>i</sub> = ${num(sum, 2)}`, `<span class="op">·</span> r<sub>min</sub> = max(0, l<sub>max</sub> − rest) = ${num(rmin, 2)}`)}
    ${eq(`dexterous: |l<sub>1</sub> − l<sub>2</sub>| + l<sub>3</sub> ≤ r ≤ l<sub>1</sub> + l<sub>2</sub> − l<sub>3</sub> → ${din > dout ? "<b>empty</b>" : `${num(din, 2)} … ${num(dout, 2)}`}`)}
    <p class="small">${free
      ? `No joint limits: the regions are exact annuli (dashed circles). Areas: reachable ${num(Math.PI * (sum ** 2 - rmin ** 2), 2)} m², dexterous ${din > dout ? "0" : num(Math.PI * (dout ** 2 - din ** 2), 2)} m².`
      : `With joint limits there is no simple formula: these regions come from sampling the joints. Areas ≈ ${num(t2.stats.reach, 2)} m² reachable, ≈ ${num(t2.stats.dex, 2)} m² dexterous.`}</p>`;
  const st = panel.querySelector("#tst");
  st.className = `note ${status[1]}`;
  st.innerHTML = `Purple target at (${num(t2.target[0], 2)}, ${num(t2.target[1], 2)}): <b>${status[0]}</b>.`;
  stage.draw();
}

function buildTab2() {
  panel.innerHTML = `
    <h2>Links</h2><div id="ls2"></div>
    <h2>Joint limits (±)</h2><div id="lim2"></div>
    <p class="small">The wrist joint θ<sub>3</sub> turns freely. Shoulder and elbow are limited symmetrically.</p>
    <h2>Pose the arm</h2><div id="q2"></div>
    <h2>Workspace</h2>
    <div class="key"><span><i style="background:rgba(109,143,216,.45)"></i>reachable</span><span><i style="background:rgba(36,87,214,.75)"></i>dexterous (any orientation)</span></div>
    <div id="ws"></div>
    <p class="note" id="tst"></p>
    <div class="btn-row" id="b2"></div>`;
  const ls = panel.querySelector("#ls2"), lim = panel.querySelector("#lim2"), qd = panel.querySelector("#q2");
  t2.l.forEach((v, i) => slider(ls, { label: `l<sub>${i + 1}</sub>`, min: i === 2 ? 0 : 0.1, max: 1.5, step: 0.01, value: v, unit: " m", decimals: 2,
    onInput: (x) => { t2.l[i] = x; t2.dirty = true; t2.fit = true; refresh2(); } }));
  t2.lim.forEach((v, i) => slider(lim, { label: `θ<sub>${i + 1}</sub>`, min: 10, max: 180, step: 1, value: v, unit: "°", decimals: 0,
    onInput: (x) => { t2.lim[i] = x; t2.dirty = true; clampPose(); t2.qs.forEach((s, j) => s.set(toDeg(t2.q[j]))); refresh2(); } }));
  t2.qs = t2.q.map((v, i) => slider(qd, { label: `θ<sub>${i + 1}</sub>`, min: -180, max: 180, step: 1, value: toDeg(v), unit: "°", decimals: 0,
    onInput: (x) => { t2.q[i] = deg(x); clampPose(); if (i < 2) t2.qs[i].set(toDeg(t2.q[i])); stage.draw(); } }));
  const b2 = panel.querySelector("#b2");
  const preset = (l, lim) => () => {
    t2.l = l; t2.lim = lim; t2.dirty = true; t2.fit = true; clampPose(); buildTab2();
  };
  button(b2, "No limits", preset([1.0, 0.6, 0.25], [180, 180]));
  button(b2, "SCARA-like limits", preset([1.0, 0.85, 0.15], [130, 145]));
  button(b2, "Long tool", preset([0.8, 0.6, 0.7], [180, 180]));
  stage.handles = [];
  stage.addHandle({ get: () => t2.target, set: (p) => { t2.target = p; refresh2(); }, color: PURPLE, radius: 8 });
  caption.innerHTML = "<b>Workspace</b>: everywhere the tip can reach (light), and where it can reach in <i>every</i> orientation (dark). Drag the purple target.";
  hint.textContent = "Drag the target · scroll to zoom";
  refresh2();
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    const R = t2.l[0] + t2.l[1] + t2.l[2];
    fitView(s, -R - 0.15, R + 0.15, -R - 0.15, R + 0.15, 0.92);
  }
  s.grid({ labels: false });
  if (t2.img) {
    const ctx = s.ctx;
    const [x0, y0] = s.toScreen([-t2.R, t2.R]);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(t2.img, x0, y0, 2 * t2.R * s.scale, 2 * t2.R * s.scale);
    ctx.restore();
  }
  const [l1, l2, l3] = t2.l;
  if (t2.lim[0] >= 180 && t2.lim[1] >= 180) {
    const sum = l1 + l2 + l3, mx = Math.max(l1, l2, l3);
    circle(s, [0, 0], sum, { stroke: INK2, dash: [6, 5] });
    circle(s, [0, 0], Math.max(0, mx - (sum - mx)), { stroke: INK2, dash: [6, 5] });
    const din = Math.abs(l1 - l2) + l3, dout = l1 + l2 - l3;
    if (din <= dout) {
      circle(s, [0, 0], din, { stroke: BLUE, dash: [3, 4] });
      circle(s, [0, 0], dout, { stroke: BLUE, dash: [3, 4] });
    }
  }
  baseGlyph(s, [0, 0]);
  const F = frames("RRR", t2.q, t2.l, [0, 0, 0]);
  for (let i = 0; i < 3; i++) bar(s, trans(F[i]), trans(F[i + 1]));
  for (let i = 0; i < 3; i++) s.dot(trans(F[i]), { r: 5, color: "white", stroke: INK2 });
  s.frame(F[3], { size: 0.25, axisLabels: false });
  // the wrist circle around the target: dexterous iff it lies inside the 2R workspace
  circle(s, t2.target, l3, { stroke: PURPLE, width: 1.2, dash: [4, 4] });
}

// ==========================================================================
// Tab 3: joint-space moves (a 2R arm)

const LA = [0.35, 0.3];
const t3 = { qa: [deg(-70), deg(80)], qb: [deg(40), deg(60)], edit: 0, s: 0, post: null, pr: 0.05, fit: true };

const tip2 = (q) => {
  const e = [LA[0] * Math.cos(q[0]), LA[0] * Math.sin(q[0])];
  return [e, [e[0] + LA[1] * Math.cos(q[0] + q[1]), e[1] + LA[1] * Math.sin(q[0] + q[1])]];
};
const lerpQ = (s) => [t3.qa[0] + s * (t3.qb[0] - t3.qa[0]), t3.qa[1] + s * (t3.qb[1] - t3.qa[1])];

/** 2R inverse kinematics on a fixed elbow branch (a preview of Module 3). */
function ik2(p, elbow) {
  const r2 = p[0] * p[0] + p[1] * p[1];
  const c2 = (r2 - LA[0] ** 2 - LA[1] ** 2) / (2 * LA[0] * LA[1]);
  if (c2 < -1 - 1e-9 || c2 > 1 + 1e-9) return null;
  const t2v = elbow * Math.acos(Math.max(-1, Math.min(1, c2)));
  const t1v = Math.atan2(p[1], p[0]) - Math.atan2(LA[1] * Math.sin(t2v), LA[0] + LA[1] * Math.cos(t2v));
  return [wrap(t1v), t2v];
}

function segDist(p, a, b) {
  const ab = sub2(b, a), ap = sub2(p, a);
  const den = ab[0] * ab[0] + ab[1] * ab[1];
  const t = den === 0 ? 0 : Math.max(0, Math.min(1, (ap[0] * ab[0] + ap[1] * ab[1]) / den));
  return [Math.hypot(ap[0] - t * ab[0], ap[1] - t * ab[1]), [a[0] + t * ab[0], a[1] + t * ab[1]]];
}

function analyse3() {
  const A = tip2(t3.qa)[1], B = tip2(t3.qb)[1];
  t3.post ??= [0, 0];
  const S = 160;
  const path = [], devs = [];
  let worst = { d: 0, p: A, f: A, s: 0 };
  for (let i = 0; i <= S; i++) {
    const s = i / S;
    const p = tip2(lerpQ(s))[1];
    const [d, f] = segDist(p, A, B);
    path.push(p);
    devs.push(d);
    if (d > worst.d) worst = { d, p, f, s };
  }
  // the straight line in the world, mapped into joint space with the start's elbow branch
  const elbow = t3.qa[1] >= 0 ? 1 : -1;
  const line = [];
  let feasible = true;
  for (let i = 0; i <= S; i++) {
    const s = i / S;
    const q = ik2([A[0] + s * (B[0] - A[0]), A[1] + s * (B[1] - A[1])], elbow);
    if (!q) { feasible = false; line.push(null); } else line.push(q);
  }
  const sameBranch = (t3.qb[1] >= 0 ? 1 : -1) === elbow;
  const postMove = Math.min(...path.map((p) => dist(p, t3.post)));
  const postLine = segDist(t3.post, A, B)[0];
  return { A, B, path, devs, worst, line, feasible, sameBranch, postMove, postLine };
}

function refresh3(sync = false) {
  const r = (t3.r = analyse3());
  if (sync) {
    const q = t3.edit === 0 ? t3.qa : t3.qb;
    t3.qs[0].set(toDeg(q[0]));
    t3.qs[1].set(toDeg(q[1]));
  }
  const hitM = r.postMove < t3.pr, hitL = r.postLine < t3.pr;
  panel.querySelector("#st3").innerHTML = `
    <div class="stats">
      <span class="hd"></span><span class="hd">joint move</span><span class="hd">straight line</span>
      <span class="hd">furthest from chord</span><span>${num(1000 * r.worst.d, 0)} mm</span><span>0 mm</span>
      <span class="hd">camera post</span><span class="${hitM ? "bad" : "ok"}">${hitM ? "hit" : "clear"}</span><span class="${hitL ? "bad" : "ok"}">${hitL ? "hit" : "clear"}</span>
    </div>`;
  const n3 = panel.querySelector("#n3");
  if (!r.feasible) {
    n3.className = "note warn";
    n3.innerHTML = "The straight line passes through a region this arm can't reach, so a linear move is impossible here, though the joint move still works.";
  } else if (!r.sameBranch) {
    n3.className = "note warn";
    n3.innerHTML = "Start and goal are on opposite elbow branches (θ<sub>2</sub> changes sign). A straight-line move would have to straighten the elbow on the way, through a singularity. The dashed curve keeps the start's elbow, so it ends at the goal's mirror configuration.";
  } else {
    n3.className = "note";
    n3.innerHTML = "In joint space (below) the joint move is the straight one, and the straight-line move is the curve. Neither space makes both straight: FK is nonlinear.";
  }
  drawChart(panel.querySelector("#ch3"), {
    series: [{ xs: r.devs.map((_, i) => i / (r.devs.length - 1)), ys: r.devs.map((d) => 1000 * d), color: BLUE }],
    ymax: Math.max(10, 1000 * r.worst.d * 1.15),
    cursor: { x: t3.s, y: 1000 * r.devs[Math.round(t3.s * (r.devs.length - 1))], color: INK2 },
    ylabel: "tip's distance from the chord (mm)", xlabel: "s",
  });
  drawJointSquare();
  stage.draw();
}

function drawJointSquare() {
  const cv = panel.querySelector("#jsq");
  const ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr;
  cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const side = Math.min(w - 40, h - 30), x0 = (w - side) / 2 + 8, y0 = 8;
  const X = (a) => x0 + ((a + Math.PI) / (2 * Math.PI)) * side, Y = (b) => y0 + side - ((b + Math.PI) / (2 * Math.PI)) * side;
  ctx.fillStyle = "white";
  ctx.fillRect(x0, y0, side, side);
  ctx.strokeStyle = "#c9ced6";
  ctx.strokeRect(x0, y0, side, side);
  ctx.beginPath();
  ctx.moveTo(X(0), y0); ctx.lineTo(X(0), y0 + side); ctx.moveTo(x0, Y(0)); ctx.lineTo(x0 + side, Y(0));
  ctx.strokeStyle = "#eceef1";
  ctx.stroke();
  ctx.fillStyle = "#6e7781";
  ctx.font = "italic 11px system-ui";
  ctx.textAlign = "center";
  ctx.fillText("θ₁", x0 + side / 2, y0 + side + 14);
  ctx.save();
  ctx.translate(x0 - 10, y0 + side / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("θ₂", 0, 0);
  ctx.restore();
  const r = t3.r;
  // joint move: a straight segment
  ctx.strokeStyle = BLUE;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(X(t3.qa[0]), Y(t3.qa[1]));
  ctx.lineTo(X(t3.qb[0]), Y(t3.qb[1]));
  ctx.stroke();
  // straight-line move: a curve (with wrap breaks)
  ctx.strokeStyle = ORANGE;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  let prev = null;
  for (const q of r.line) {
    if (!q) { prev = null; continue; }
    if (!prev || Math.abs(q[0] - prev[0]) > Math.PI) ctx.moveTo(X(q[0]), Y(q[1]));
    else ctx.lineTo(X(q[0]), Y(q[1]));
    prev = q;
  }
  ctx.stroke();
  ctx.setLineDash([]);
  const dotAt = (q, c) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(X(q[0]), Y(q[1]), 5, 0, 2 * Math.PI); ctx.fill(); };
  dotAt(t3.qa, GREEN);
  dotAt(t3.qb, PURPLE);
  dotAt(lerpQ(t3.s), INK2);
}

function buildTab3() {
  panel.innerHTML = `
    <h2>Edit</h2><div id="seg3"></div><div id="q3"></div>
    <div class="btn-row" id="b3"></div>
    <h2>Two ways to move</h2>
    <div class="key"><span><i style="background:${BLUE}"></i>joint move (straight in θ)</span><span><i style="background:${ORANGE}"></i>linear move (straight in x, y)</span></div>
    <div id="st3"></div>
    <canvas class="chart" id="ch3"></canvas>
    <h2>The same two moves in joint space</h2>
    <canvas class="jsq" id="jsq"></canvas>
    <p class="note" id="n3"></p>`;
  segmented(panel.querySelector("#seg3"), [`<b style="color:${GREEN}">start</b> pose`, `<b style="color:${PURPLE}">goal</b> pose`], t3.edit, (i) => { t3.edit = i; refresh3(true); });
  const q3 = panel.querySelector("#q3");
  const cur = () => (t3.edit === 0 ? t3.qa : t3.qb);
  t3.qs = [0, 1].map((i) => slider(q3, { label: `θ<sub>${i + 1}</sub>`, min: -180, max: 180, step: 1, value: toDeg(cur()[i]), unit: "°", decimals: 0,
    onInput: (v) => { cur()[i] = deg(v); refresh3(); } }));
  const b3 = panel.querySelector("#b3");
  button(b3, "Play the joint move", () => {
    cancelAnim();
    cancelAnim = animate(2600, (k) => { t3.s = k < 0.5 ? 2 * k * k : 1 - 2 * (1 - k) * (1 - k); refresh3(); });
  }, { primary: true });
  button(b3, "Swap", () => { [t3.qa, t3.qb] = [t3.qb, t3.qa]; t3.s = 0; refresh3(true); });
  stage.handles = [];
  stage.addHandle({ get: () => tip2(cur())[0], set: (p) => { cur()[0] = Math.atan2(p[1], p[0]); refresh3(true); }, color: BLUE });
  stage.addHandle({ get: () => tip2(cur())[1], set: (p) => { const e = tip2(cur())[0]; cur()[1] = wrap(Math.atan2(p[1] - e[1], p[0] - e[0]) - cur()[0]); refresh3(true); }, color: BLUE });
  stage.addHandle({ get: () => t3.post, set: (p) => { t3.post = p; refresh3(); }, color: RED, radius: 8 });
  if (!t3.placed) {
    // first visit: put the camera post beside the straight line, where the joint move bulges
    t3.placed = true;
    t3.post = [0, 0];
    const w = analyse3().worst;
    t3.post = [w.p[0] + 0.2 * (w.f[0] - w.p[0]), w.p[1] + 0.2 * (w.f[1] - w.p[1])];
  }
  caption.innerHTML = "<b>Joint-space moves</b>: interpolate the joint angles and the tip follows a curve. Drag the start/goal arm and the red camera post.";
  hint.textContent = "Drag the arm or the post · scroll to zoom";
  refresh3();
}

function draw3(s) {
  if (t3.fit && s.w > 50) {
    t3.fit = false;
    fitView(s, -0.7, 0.7, -0.7, 0.7, 0.92);
  }
  s.grid({ minor: 0.05, major: 0.25 });
  const r = t3.r;
  circle(s, [0, 0], LA[0] + LA[1], { stroke: GREY, dash: [5, 5] });
  circle(s, [0, 0], Math.abs(LA[0] - LA[1]), { stroke: GREY, dash: [5, 5] });
  const hitM = r.postMove < t3.pr, hitL = r.postLine < t3.pr;
  circle(s, t3.post, t3.pr, { fill: "rgba(209,36,47,.22)", stroke: hitM || hitL ? RED : "#e8a5a8", width: 1.5 });
  s.text(t3.post, "post", { color: RED, align: "center", offset: [0, -t3.pr * s.scale - 10], font: "11px system-ui, sans-serif" });
  // ghost arms
  for (const [q, c] of [[t3.qa, GREEN], [t3.qb, PURPLE]]) {
    const [e, t] = tip2(q);
    bar(s, [0, 0], e, c, 4, 0.45);
    bar(s, e, t, c, 4, 0.45);
  }
  s.line(r.A, r.B, { color: ORANGE, width: 2, dash: [7, 5] });
  s.poly(r.path, { stroke: BLUE, width: 2.5, closed: false });
  s.line(r.worst.p, r.worst.f, { color: INK2, width: 1, dash: [2, 3] });
  s.text(r.worst.p, `${num(1000 * r.worst.d, 0)} mm`, { color: INK2, offset: [8, -8], font: "11px system-ui, sans-serif", bg: "rgba(255,255,255,.85)" });
  baseGlyph(s, [0, 0]);
  const [e, t] = tip2(lerpQ(t3.s));
  bar(s, [0, 0], e);
  bar(s, e, t);
  s.dot([0, 0], { r: 5, color: "white", stroke: INK2 });
  s.dot(e, { r: 5, color: "white", stroke: INK2 });
  s.dot(t, { r: 5, color: INK2 });
  s.text(r.A, "start", { color: GREEN, offset: [8, 12], font: "600 11px system-ui, sans-serif" });
  s.text(r.B, "goal", { color: PURPLE, offset: [8, -12], font: "600 11px system-ui, sans-serif" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Forward kinematics", "Workspace", "Joint-space moves"], (i) => {
  cancelAnim();
  tab = i;
  [t1, t2, t3][i].fit = true;
  builders[i]();
});

selectTab({ "#workspace": 1, "#moves": 2 }[location.hash] ?? 0);
reportHeight();
