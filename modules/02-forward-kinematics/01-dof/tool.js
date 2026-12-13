// Mechanism Lab: Lesson 2.1
//   Tab 1  "Count the DOF"        planar mechanisms you can drag; Grübler vs the rank of the constraint Jacobian
//   Tab 2  "Configuration space"  a 2R arm, its C-space square, and the torus that square really is
//   Tab 3  "Stewart platform"     a 6-UPS parallel robot: pose in, six leg lengths out

import { Stage, COLORS } from "../../../assets/js/lib/stage2d.js";
import { Stage3D } from "../../../assets/js/lib/stage3d.js";
import { deg, toDeg, add, sub, scale, norm, normalize, cross, apply, I3, yprToR } from "../../../assets/js/lib/so3.js";
import { num, slider, tabs, button, segmented, toggle, reportHeight, animate } from "../../../assets/js/lib/ui.js";

const cv2 = document.getElementById("stage2d");
const cv3 = document.getElementById("stage3d");
const stage = new Stage(cv2, { scale: 90, center: [1.5, 0.8] });
const stage3 = new Stage3D(cv3, { yaw: deg(-55), pitch: deg(22), dist: 4.4, target: [0, 0, 0.6] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const BLUE = "#2457d6", RED = "#d1242f", ORANGE = "#d9822b", GREEN = "#2e9d4a", PURPLE = "#8b3fd1", GREY = "#9aa2ad", INK2 = "#4a525c";
const eq = (...parts) => `<div class="eq"><span>${parts.join("")}</span></div>`;
let cancelAnim = () => {};
let tab = 0;

// ==========================================================================
// Small linear algebra: one-sided Jacobi SVD (fine for the ≤ 10 × 10 matrices here)

function svd(A, n) {
  const k = A.length;
  const U = A.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => +(i === j)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let a = 0, b = 0, g = 0;
        for (let i = 0; i < k; i++) {
          a += U[i][p] * U[i][p];
          b += U[i][q] * U[i][q];
          g += U[i][p] * U[i][q];
        }
        if (g === 0 || Math.abs(g) <= 1e-15 * Math.sqrt(a * b)) continue;
        off = Math.max(off, Math.abs(g) / Math.sqrt(a * b));
        const z = (b - a) / (2 * g);
        const t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.sqrt(1 + z * z));
        const c = 1 / Math.sqrt(1 + t * t), s = c * t;
        for (let i = 0; i < k; i++) {
          const up = U[i][p], uq = U[i][q];
          U[i][p] = c * up - s * uq;
          U[i][q] = s * up + c * uq;
        }
        for (let i = 0; i < n; i++) {
          const vp = V[i][p], vq = V[i][q];
          V[i][p] = c * vp - s * vq;
          V[i][q] = s * vp + c * vq;
        }
      }
    }
    if (off < 1e-15) break;
  }
  const s = Array.from({ length: n }, (_, j) => Math.sqrt(U.reduce((acc, r) => acc + r[j] * r[j], 0)));
  return { s, U, V };
}

/** Rank, null-space basis and a pseudo-inverse of a k × n Jacobian. */
function analyse(J, n) {
  const k = J.length;
  const { s, U, V } = svd(J, n);
  const smax = Math.max(1, ...s);
  const tol = 1e-9 * smax;
  const order = s.map((_, j) => j).sort((a, b) => s[b] - s[a]);
  const rank = s.filter((v) => v > tol).length;
  const nullB = order.slice(rank).map((j) => V.map((row) => row[j]));
  const sig = order.slice(0, Math.min(k, n)).map((j) => s[j]);
  const pinv = (c) => {
    const out = new Array(n).fill(0);
    for (const j of order.slice(0, rank)) {
      let a = 0;
      for (let i = 0; i < k; i++) a += U[i][j] * c[i];
      a /= s[j] * s[j];
      for (let i = 0; i < n; i++) out[i] += a * V[i][j];
    }
    return out;
  };
  return { sig, rank, nullB, tol, pinv };
}

const projNull = (B, d) => {
  const out = new Array(d.length).fill(0);
  for (const b of B) {
    const a = b.reduce((acc, v, i) => acc + v * d[i], 0);
    b.forEach((v, i) => (out[i] += a * v));
  }
  return out;
};
const hyp = (v) => Math.hypot(...v);

// ==========================================================================
// Tab 1: count the DOF

const JOINT_DOF = { R: 1, P: 1, H: 1, C: 2, U: 2, S: 3 };
const grubler = (m, N, joints) => m * (N - 1 - joints.length) + [...joints].reduce((a, j) => a + JOINT_DOF[j], 0);

const TH = deg(70);
const PA = [1.2 * Math.cos(TH), 1.2 * Math.sin(TH)];
const LIFT = [1.5, 0.5];
const p2 = (a, b) => [a[0] + b[0], a[1] + b[1]];
const PARALLEL = (nudge) => ({
  N: 5, joints: "RRRRRR",
  ground: { O2: [0, 0], O4: [3, 0], O6: [LIFT[0] + nudge, LIFT[1]] },
  free: { A: PA, B: p2(PA, [3, 0]), M: p2(PA, LIFT) },
  bars: [["O2", "A"], ["O4", "B"], ["O6", "M"], ["A", "B"], ["A", "M"], ["B", "M"]],
  plates: [["A", "B", "M"]],
});

const GALLERY = [
  {
    name: "Four-bar", N: 4, joints: "RRRR",
    ground: { O2: [0, 0], O4: [3, 0] },
    free: { A: [0.5, 0.866], B: [3 + 2 * Math.cos(deg(80)), 2 * Math.sin(deg(80))] },
    bars: [["O2", "A"], ["A", "B"], ["O4", "B"]],
    tip: "Drag A all the way round: the crank (the shortest link) turns fully while the rocker only swings. That makes it a Grashof crank-rocker. Four joint angles, but one loop costs 3 freedoms, so only 1 DOF is left.",
  },
  {
    name: "Slider-crank", N: 4, joints: "RRRP",
    ground: { O2: [0, 0] },
    free: { A: [0.6, 0.8], B: [3.2, 0] },
    bars: [["O2", "A"], ["A", "B"]], sliders: [["B", [0, 0], [1, 0]]],
    tip: "This is a piston engine: the crank turns and the piston (B) slides back and forth. The point model needs only one extra constraint for the slider: B stays on the line.",
  },
  {
    name: "Five-bar", N: 5, joints: "RRRRR",
    ground: { O1: [0, 0], O5: [2, 0] },
    free: { A: [0, 1], B: [1.1, 2], C: [2.2, 1] },
    bars: [["O1", "A"], ["A", "B"], ["B", "C"], ["O5", "C"]],
    tip: "It has 2 DOF, and two null-space directions appear. Drag B anywhere in a region (not just along a curve): both cranks follow. Five-bar robots use exactly this, with two motors at the ground pivots placing the point B.",
  },
  {
    name: "Watt six-bar", N: 6, joints: "RRRRRRR",
    ground: { O2: [0, 0], O4: [3, 0] },
    free: { A: [0.5, 0.866], B: [3.35, 1.97], E: [1.8, 2.6], C: [4.2, 1], F: [3.9, 3] },
    bars: [["O2", "A"], ["A", "B"], ["A", "E"], ["B", "E"], ["O4", "B"], ["O4", "C"], ["B", "C"], ["E", "F"], ["F", "C"]],
    plates: [["A", "B", "E"], ["O4", "B", "C"]],
    tip: "The two shaded triangles are ternary links (three joints each), and they share joint B. N = 6, J = 7, so 3(6 − 1 − 7) + 7 = 1. In the point model, each triangle is three bars: 10 coordinates and 9 constraints.",
  },
  {
    name: "Planar 3R arm", N: 4, joints: "RRR",
    ground: { O: [0, 0] },
    free: { P1: [0.8, 0.6], P2: [1.6, 1.3], P3: [2.6, 1.2] },
    bars: [["O", "P1"], ["P1", "P2"], ["P2", "P3"]],
    tip: "An open chain has J = N − 1, so Grübler reduces to Σf = 3. Drag the tip around while the elbow joints adjust: positioning a point needs only 2 DOF, so this arm is redundant by one.",
  },
  {
    name: "Triangle (a structure)", N: 3, joints: "RRR",
    ground: { O1: [0, 0], O2: [2, 0] },
    free: { A: [1, 1.5] },
    bars: [["O1", "A"], ["O2", "A"]],
    tip: "Two bars from fixed pivots meet at A, so A can't move: two equations fix two unknowns. Try dragging it. Then drag a grey pivot. The structure goes with it, but it never gains a freedom.",
  },
  {
    name: "Parallelogram + extra crank", ...PARALLEL(0),
    tip: "Grübler says 0, but drag it: the coupler translates. All three cranks are equal and parallel, so the third one's constraint is already satisfied, and one singular value is exactly zero. Now drag the grey pivot O6 a little, so its crank is rebuilt to fit and is no longer parallel: that singular value lifts off zero and the mechanism locks. Drag O6 back and it snaps home.",
  },
  {
    name: "Same, pivot O6 nudged 0.15", ...PARALLEL(0.15),
    tip: "The extra pivot has moved 0.15 sideways. All six constraints are now independent (no zero singular value), so n − rank = 0, which is what Grübler predicted. This is why a locomotive's side rods need precisely matched crank spacings.",
  },
  {
    name: "Change-point four-bar, folded flat", N: 4, joints: "RRRR",
    ground: { O2: [0, 0], O4: [2, 0] },
    free: { A: [1, 0], B: [3, 0] },
    bars: [["O2", "A"], ["A", "B"], ["O4", "B"]],
    tip: "Ground 2, crank 1, coupler 2, rocker 1, all on one line. Every bar is horizontal, so the Jacobian has no y-components, its rank drops to 2, and n − rank says 2. Drag A upwards and it drops back to 1. Which branch did you get: a parallelogram, or the folded kite? Bring it back flat and try the other.",
  },
];

function buildMech(def) {
  const copy = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, [...v]]));
  const m = { ...def, ground: copy(def.ground), home: copy(def.ground), sliders: def.sliders ?? [], plates: def.plates ?? [] };
  m.names = Object.keys(def.free);
  m.idx = Object.fromEntries(m.names.map((p, i) => [p, 2 * i]));
  m.x = m.names.flatMap((p) => def.free[p]);
  m.lengths = m.bars.map(([p, q]) => hyp(sub2(P(m, m.x, p), P(m, m.x, q))));
  return m;
}
const sub2 = (a, b) => [a[0] - b[0], a[1] - b[1]];
const P = (m, x, p) => (p in m.idx ? [x[m.idx[p]], x[m.idx[p] + 1]] : m.ground[p]);

function constraints(m, x) {
  const n = x.length, c = [], J = [];
  m.bars.forEach(([p, q], k) => {
    const d = sub2(P(m, x, p), P(m, x, q));
    c.push(d[0] * d[0] + d[1] * d[1] - m.lengths[k] ** 2);
    const r = new Array(n).fill(0);
    if (p in m.idx) { r[m.idx[p]] += 2 * d[0]; r[m.idx[p] + 1] += 2 * d[1]; }
    if (q in m.idx) { r[m.idx[q]] -= 2 * d[0]; r[m.idx[q] + 1] -= 2 * d[1]; }
    J.push(r);
  });
  for (const [p, a, u] of m.sliders) {
    const pp = P(m, x, p);
    c.push(u[0] * (pp[1] - a[1]) - u[1] * (pp[0] - a[0]));
    const r = new Array(n).fill(0);
    r[m.idx[p]] = -u[1];
    r[m.idx[p] + 1] = u[0];
    J.push(r);
  }
  return { c, J };
}

/** Gauss-Newton back onto c(x) = 0 (minimum-norm corrections). */
function project(m, x0) {
  let x = x0.slice();
  for (let it = 0; it < 30; it++) {
    const { c, J } = constraints(m, x);
    if (Math.max(0, ...c.map(Math.abs)) < 1e-12) return { x, ok: true };
    const d = analyse(J, x.length).pinv(c);
    x = x.map((v, i) => v - d[i]);
  }
  return { x, ok: Math.max(0, ...constraints(m, x).c.map(Math.abs)) < 1e-8 };
}

/** Pull moving point p towards target, using only motions the constraints allow. */
function dragFree(m, p, target) {
  for (let it = 0; it < 40; it++) {
    const cur = P(m, m.x, p);
    const e = sub2(target, cur);
    const dist = hyp(e);
    if (dist < 1e-4) break;
    const A = analyse(constraints(m, m.x).J, m.x.length);
    const d = new Array(m.x.length).fill(0);
    d[m.idx[p]] = e[0];
    d[m.idx[p] + 1] = e[1];
    const dn = projNull(A.nullB, d);
    const L = hyp(dn);
    if (L < 1e-9) break;
    const r = project(m, m.x.map((v, i) => v + (dn[i] * Math.min(L, 0.06)) / L));
    if (!r.ok) break;
    if (hyp(sub2(target, P(m, r.x, p))) > dist - 1e-6) break;
    m.x = r.x;
  }
}

/** Re-mount a ground pivot: the bars attached to it are rebuilt to fit, so the geometry
 *  changes but the mechanism stays assembled where it is. Snaps back to its home position. */
function dragGround(m, g, target) {
  if (hyp(sub2(target, m.home[g])) < 0.04) target = [...m.home[g]];
  m.ground[g] = target;
  m.bars.forEach(([p, q], k) => {
    if (p === g || q === g) m.lengths[k] = hyp(sub2(P(m, m.x, p), P(m, m.x, q)));
  });
}

const t1 = { i: 0, m: null, A: null, anim: false, arrows: true, raf: 0, fit: true };

function selectMech(i) {
  t1.i = i;
  t1.m = buildMech(GALLERY[i]);
  t1.fit = true;
  const n = t1.m.x.length;
  t1.w = Array.from({ length: n }, () => 0.4 + 0.8 * Math.random());
  t1.ph = Array.from({ length: n }, () => 2 * Math.PI * Math.random());
  t1.u = t1.ph.map(Math.sin);
  t1.k = 0;
  stage.handles = [];
  for (const p of t1.m.names) {
    stage.addHandle({ get: () => P(t1.m, t1.m.x, p), set: (q) => { dragFree(t1.m, p, q); refresh1(); }, color: BLUE });
  }
  for (const g of Object.keys(t1.m.ground)) {
    stage.addHandle({ get: () => t1.m.ground[g], set: (q) => { dragGround(t1.m, g, q); refresh1(); }, color: "#6e7781", radius: 8 });
  }
  panel.querySelector("#tip1").textContent = GALLERY[i].tip;
  refresh1();
}

function stepExplore() {
  const m = t1.m, n = m.x.length;
  const A = analyse(constraints(m, m.x).J, n);
  if (!A.nullB.length) return;
  t1.k++;
  const wish = t1.w.map((w, i) => Math.sin(w * t1.k * 0.04 + t1.ph[i]));
  const un = hyp(t1.u) || 1, wn = hyp(wish) || 1;
  let d = projNull(A.nullB, t1.u.map((v, i) => v / un + (0.3 * wish[i]) / wn));
  let L = hyp(d);
  if (L < 1e-9) { d = A.nullB[0]; L = 1; }
  const r = project(m, m.x.map((v, i) => v + (d[i] * 0.02) / L));
  if (!r.ok) { t1.u = t1.u.map((v) => -v); return; }
  t1.u = r.x.map((v, i) => v - m.x[i]);
  m.x = r.x;
}

function loop1() {
  if (!t1.anim || tab !== 0) return;
  stepExplore();
  stepExplore();
  refresh1();
  t1.raf = requestAnimationFrame(loop1);
}

function fmtSig(v) {
  return v >= 0.01 ? v.toFixed(2) : v.toExponential(0).replace("e", "e");
}

function refresh1() {
  const m = t1.m;
  const n = m.x.length;
  const { J } = constraints(m, m.x);
  const A = (t1.A = analyse(J, n));
  const k = J.length, g = grubler(3, m.N, m.joints), mob = n - A.rank;
  const sf = [...m.joints].reduce((a, j) => a + JOINT_DOF[j], 0);
  panel.querySelector("#g1").innerHTML = eq(`dof = 3(N − 1 − J) + Σ<i>f</i><sub>i</sub> = 3(${m.N} − 1 − ${m.joints.length}) + ${sf} = <b>${g}</b>`);
  panel.querySelector("#gN").textContent = `N = ${m.N} links (including the ground) · J = ${m.joints.length} joints (${m.joints})`;
  panel.querySelector("#model").textContent =
    `n = ${n} coordinates (${m.names.length} moving point${m.names.length > 1 ? "s" : ""} × 2) · k = ${k} constraints (${m.bars.length} bars${m.sliders.length ? ` + ${m.sliders.length} slider` : ""})`;
  panel.querySelector("#sv").innerHTML = A.sig
    .map((v, j) => {
      const zero = v <= A.tol;
      const w = zero ? 3 : Math.max(3, Math.min(100, ((Math.log10(v) + 10) / 11) * 100));
      return `<span>σ<sub>${j + 1}</sub></span><span class="bar"><i class="${zero ? "zero" : ""}" style="width:${w}%"></i></span><span class="v ${zero ? "zero" : ""}">${zero ? "≈ 0" : fmtSig(v)}</span>`;
    })
    .join("");
  panel.querySelector("#rk").innerHTML = eq(`n − rank <i>J</i><sub>c</sub> = ${n} − ${A.rank} = <b>${mob}</b>`);
  const red = k - A.rank;
  const v = panel.querySelector("#verdict");
  if (mob === g) {
    v.className = "note good";
    v.innerHTML = mob === 0
      ? `Both counts say <b>0</b>: it's locked. Every constraint is independent (no zero singular value).`
      : `Both counts agree: <b>${mob} DOF</b>. All ${k} constraints are independent here.`;
  } else {
    v.className = "note warn";
    v.innerHTML = `They disagree: the rank count is <b>${mob}</b>, Grübler says <b>${g}</b>. ${red} constraint${red > 1 ? "s are" : " is"} dependent at this pose (a zero singular value). ` +
      `Either the geometry is special (it stays that way as you move it), or this is a singular pose (it changes as soon as you move).`;
  }
  stage.draw();
}

function buildTab1() {
  panel.innerHTML = `
    <h2>Mechanism</h2>
    <div class="pick"><select id="mech">${GALLERY.map((d, i) => `<option value="${i}">${d.name}</option>`).join("")}</select></div>
    <p class="note" id="tip1"></p>
    <h2>Grübler's count (parts only)</h2>
    <div id="g1"></div>
    <p class="small" id="gN"></p>
    <h2>Constraint Jacobian at this pose</h2>
    <p class="small" id="model"></p>
    <div class="sv" id="sv"></div>
    <div id="rk"></div>
    <p class="note" id="verdict"></p>
    <div class="btn-row" id="b1"></div>
    <div id="o1"></div>
    <div class="key"><span><i style="background:${BLUE}"></i>moving joint (drag)</span><span><i style="background:${GREY}"></i>ground pivot (drag to re-mount it; its bars are rebuilt to fit)</span><span><i style="background:${ORANGE}"></i>allowed motion: a null-space vector</span></div>`;
  const sel = panel.querySelector("#mech");
  sel.value = t1.i;
  sel.addEventListener("change", () => selectMech(+sel.value));
  const b1 = panel.querySelector("#b1");
  const play = button(b1, t1.anim ? "Stop" : "Let it move", () => {
    t1.anim = !t1.anim;
    play.textContent = t1.anim ? "Stop" : "Let it move";
    if (t1.anim) loop1();
  }, { primary: true });
  button(b1, "Reset", () => selectMech(t1.i));
  toggle(panel.querySelector("#o1"), "show null-space motions (arrows)", t1.arrows, (v) => { t1.arrows = v; stage.draw(); });
  caption.innerHTML = "Drag the <b style='color:#2457d6'>blue</b> joints. Only motions in the null space of <i>J</i><sub>c</sub> are allowed.";
  hint.textContent = "Drag joints · drag background to pan · scroll to zoom";
  selectMech(t1.i);
  if (t1.anim) loop1();
}

function bar(s, a, b, color = INK2, w = 6) {
  const ctx = s.ctx;
  const [ax, ay] = s.toScreen(a), [bx, by] = s.toScreen(b);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = w;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.stroke();
  ctx.restore();
}

function groundGlyph(s, p) {
  const ctx = s.ctx;
  const [x, y] = s.toScreen(p);
  ctx.save();
  ctx.fillStyle = "#d6dae0";
  ctx.strokeStyle = GREY;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x - 10, y + 15);
  ctx.lineTo(x + 10, y + 15);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  for (let i = -12; i <= 8; i += 5) {
    ctx.moveTo(x + i, y + 21);
    ctx.lineTo(x + i + 5, y + 16);
  }
  ctx.moveTo(x - 13, y + 16);
  ctx.lineTo(x + 13, y + 16);
  ctx.stroke();
  ctx.restore();
}

function fitView(s, pts, pad, frac = 0.82) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2 + 0.25 * pad];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}

function draw1(s) {
  const m = t1.m;
  if (!m) return;
  if (t1.fit && s.w > 50) {
    t1.fit = false;
    fitView(s, [...m.names.map((p) => P(m, m.x, p)), ...Object.values(m.ground)], 1.0);
  }
  s.grid({ labels: false });
  const x = m.x;
  for (const [, a, u] of m.sliders) {
    s.line([a[0] - 1.5 * u[0], a[1] - 1.5 * u[1]], [a[0] + 5 * u[0], a[1] + 5 * u[1]], { color: GREY, dash: [7, 5], width: 1.5 });
  }
  for (const pl of m.plates) s.poly(pl.map((p) => P(m, x, p)), { fill: "rgba(36,87,214,.16)", stroke: BLUE, width: 1.5 });
  for (const [p, q] of m.bars) bar(s, P(m, x, p), P(m, x, q));
  for (const [p, , u] of m.sliders) {
    const c = P(m, x, p), w = 0.28, h = 0.18;
    const e = [u[0] * w, u[1] * w], f = [-u[1] * h, u[0] * h];
    s.poly([[c[0] - e[0] - f[0], c[1] - e[1] - f[1]], [c[0] + e[0] - f[0], c[1] + e[1] - f[1]], [c[0] + e[0] + f[0], c[1] + e[1] + f[1]], [c[0] - e[0] + f[0], c[1] - e[1] + f[1]]],
      { fill: "#e6e9ee", stroke: INK2, width: 1.5 });
  }
  for (const g of Object.keys(m.ground)) groundGlyph(s, m.ground[g]);
  if (t1.arrows && t1.A) {
    const cols = [ORANGE, PURPLE, GREEN];
    t1.A.nullB.slice(0, 3).forEach((v, j) => {
      let mx = 0;
      for (const p of m.names) mx = Math.max(mx, Math.hypot(v[m.idx[p]], v[m.idx[p] + 1]));
      if (mx < 1e-9) return;
      for (const p of m.names) {
        const a = P(m, x, p), d = [v[m.idx[p]] / mx * 0.6, v[m.idx[p] + 1] / mx * 0.6];
        if (Math.hypot(...d) > 0.04) s.arrow(a, [a[0] + d[0], a[1] + d[1]], { color: cols[j], width: 2.5, alpha: 0.85 });
      }
    });
  }
  for (const p of [...m.names, ...Object.keys(m.ground)]) {
    s.text(P(m, x, p), p, { color: INK2, font: "600 12px system-ui, sans-serif", offset: [12, -12] });
  }
}

// ==========================================================================
// Tab 2: configuration space of a 2R arm

const L1 = 1.0, L2 = 0.75;
const SQ = { cx: 3.75, cy: 0, h: 1.5 };
const G = 96;
const TAU = 2 * Math.PI;
const wrap = (a) => a - TAU * Math.floor((a + Math.PI) / TAU);
const toSq = ([a, b]) => [SQ.cx + (a / Math.PI) * SQ.h, SQ.cy + (b / Math.PI) * SQ.h];
const t2 = { q: [deg(150), deg(-120)], goal: [deg(-150), deg(120)], obs: [0.95, 0.85], r: 0.3, mode: 1, spin: true, grid: null, img: null, torus: null, raf: 0, fit: true };

function armPts([a, b]) {
  const e = [L1 * Math.cos(a), L1 * Math.sin(a)];
  return [[0, 0], e, [e[0] + L2 * Math.cos(a + b), e[1] + L2 * Math.sin(a + b)]];
}
function segDist(p, a, b) {
  const ab = sub2(b, a), ap = sub2(p, a);
  const t = Math.max(0, Math.min(1, (ap[0] * ab[0] + ap[1] * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1])));
  return Math.hypot(ap[0] - t * ab[0], ap[1] - t * ab[1]);
}
function collides(q) {
  const [o, e, t] = armPts(q);
  return segDist(t2.obs, o, e) < t2.r + 0.04 || segDist(t2.obs, e, t) < t2.r + 0.04;
}

function computeGrid() {
  t2.grid = new Uint8Array(G * G);
  const img = document.createElement("canvas");
  img.width = img.height = G;
  const ctx = img.getContext("2d");
  const data = ctx.createImageData(G, G);
  for (let j = 0; j < G; j++) {
    for (let i = 0; i < G; i++) {
      const q = [-Math.PI + ((i + 0.5) * TAU) / G, -Math.PI + ((j + 0.5) * TAU) / G];
      const hit = collides(q);
      t2.grid[j * G + i] = hit;
      const o = ((G - 1 - j) * G + i) * 4; // image rows go down; θ2 goes up
      data.data.set(hit ? [209, 36, 47, 120] : [255, 255, 255, 0], o);
    }
  }
  ctx.putImageData(data, 0, 0);
  t2.img = img;
}

/** Straight line in joint space: "naive" subtracts the angles, "torus" goes the short way round each joint. */
function jointPath(q0, q1, torus) {
  const d = [q1[0] - q0[0], q1[1] - q0[1]].map((v) => (torus ? wrap(v) : v));
  return Array.from({ length: 121 }, (_, i) => [wrap(q0[0] + (d[0] * i) / 120), wrap(q0[1] + (d[1] * i) / 120)]);
}
const pathLen = (q0, q1, torus) => Math.hypot(...[q1[0] - q0[0], q1[1] - q0[1]].map((v) => (torus ? wrap(v) : v)));

function refresh2() {
  const q = t2.q;
  t2.s1.set(toDeg(q[0]));
  t2.s2.set(toDeg(q[1]));
  const naive = jointPath(t2.q, t2.goal, false), short = jointPath(t2.q, t2.goal, true);
  const hits = (path) => path.some(collides);
  const hn = hits(naive), hs = hits(short);
  panel.querySelector("#st2").innerHTML = `
    <div class="stats">
      <span class="hd"></span><span class="hd">joint-space distance</span><span class="hd">collides?</span>
      <span class="hd" style="color:${ORANGE}">subtract angles</span><span>${num(toDeg(pathLen(t2.q, t2.goal, false)), 0)}°</span><span class="${hn ? "bad" : "ok"}">${hn ? "yes" : "no"}</span>
      <span class="hd" style="color:${BLUE}">wrap each joint</span><span>${num(toDeg(pathLen(t2.q, t2.goal, true)), 0)}°</span><span class="${hs ? "bad" : "ok"}">${hs ? "yes" : "no"}</span>
    </div>`;
  const now = collides(q);
  const n2 = panel.querySelector("#n2");
  n2.className = now ? "note warn" : "note";
  n2.innerHTML = now
    ? "The arm is touching the obstacle: this configuration is inside the red <b>C-space obstacle</b>."
    : "Each red cell is a pair of joint angles at which some part of the arm hits the round obstacle. Drag the obstacle and watch its C-space image change shape. It can wrap across the square's edges too.";
  stage.draw();
  t2.torus?.draw();
}

function buildTab2() {
  panel.innerHTML = `
    <h2>Joint angles</h2><div id="s2"></div>
    ${eq("<i>q</i> = (θ<sub>1</sub>, θ<sub>2</sub>) ∈ <i>S</i><sup>1</sup> × <i>S</i><sup>1</sup> = <i>T</i><sup>2</sup>")}
    <h2>The square is really a torus</h2>
    <canvas class="torus" id="torus"></canvas>
    <div id="o2"></div>
    <p class="small">Glue the <b style="color:${GREEN}">green</b> edges (θ<sub>1</sub> = ±180°) and the square rolls into a tube; glue the tube's <b style="color:${PURPLE}">purple</b> ends (θ<sub>2</sub> = ±180°) and you have a torus. Drag on it to turn it.</p>
    <h2>The short way round</h2>
    <div class="stats" id="st2"></div>
    <div class="btn-row" id="b2"></div>
    <p class="note" id="n2"></p>`;
  const s2 = panel.querySelector("#s2");
  t2.s1 = slider(s2, { label: "θ<sub>1</sub>", min: -180, max: 180, step: 1, value: toDeg(t2.q[0]), unit: "°", decimals: 0, onInput: (v) => { t2.q[0] = deg(v); refresh2(); } });
  t2.s2 = slider(s2, { label: "θ<sub>2</sub>", min: -180, max: 180, step: 1, value: toDeg(t2.q[1]), unit: "°", decimals: 0, onInput: (v) => { t2.q[1] = deg(v); refresh2(); } });
  const b2 = panel.querySelector("#b2");
  const go = (torus) => {
    cancelAnim();
    const q0 = [...t2.q], goal = [...t2.goal];
    const d = [goal[0] - q0[0], goal[1] - q0[1]].map((v) => (torus ? wrap(v) : v));
    t2.moving = torus ? "torus" : "naive";
    cancelAnim = animate(2600, (k) => {
      const e = k < 0.5 ? 2 * k * k : 1 - 2 * (1 - k) * (1 - k);
      t2.q = [wrap(q0[0] + d[0] * e), wrap(q0[1] + d[1] * e)];
      refresh2();
    }, () => { t2.moving = null; t2.goal = q0; refresh2(); });
  };
  button(b2, "Go: subtract angles", () => go(false));
  button(b2, "Go: wrap each joint", () => go(true), { primary: true });
  button(b2, "Swap start/goal", () => { [t2.q, t2.goal] = [t2.goal, t2.q]; refresh2(); });
  toggle(panel.querySelector("#o2"), "spin the torus", t2.spin, (v) => { t2.spin = v; if (v) spin(); });

  t2.torus = new Stage3D(panel.querySelector("#torus"), { yaw: deg(-70), pitch: deg(38), dist: 2.9 });
  t2.torus.onDraw = drawTorus;
  t2.torus.onDrag = () => { t2.spin = false; return false; };

  stage.handles = [];
  stage.addHandle({ get: () => armPts(t2.q)[1], set: (p) => { t2.q[0] = Math.atan2(p[1], p[0]); refresh2(); }, color: BLUE });
  stage.addHandle({
    get: () => armPts(t2.q)[2],
    set: (p) => { const e = armPts(t2.q)[1]; t2.q[1] = wrap(Math.atan2(p[1] - e[1], p[0] - e[0]) - t2.q[0]); refresh2(); },
    color: BLUE,
  });
  stage.addHandle({
    get: () => toSq(t2.q),
    set: (p) => { t2.q = [wrap(((p[0] - SQ.cx) / SQ.h) * Math.PI), wrap(((p[1] - SQ.cy) / SQ.h) * Math.PI)]; refresh2(); },
    color: BLUE, radius: 8,
  });
  stage.addHandle({ get: () => t2.obs, set: (p) => { t2.obs = p; computeGrid(); refresh2(); }, color: RED, radius: 8 });
  caption.innerHTML = "Left: the arm in its workspace. Right: the same arm as <b>one point</b> in its configuration space. Drag either, or the red obstacle.";
  hint.textContent = "Drag the arm, the C-space point or the obstacle · scroll to zoom";
  t2.fit = true;
  computeGrid();
  refresh2();
  spin();
}

function spin() {
  cancelAnimationFrame(t2.raf);
  const stepSpin = () => {
    if (!t2.spin || tab !== 1 || !t2.torus) return;
    t2.torus.yaw += 0.005;
    t2.torus.draw();
    t2.raf = requestAnimationFrame(stepSpin);
  };
  stepSpin();
}

function sqPath(s, path, opts) {
  let seg = [toSq(path[0])];
  for (let i = 1; i < path.length; i++) {
    if (Math.abs(path[i][0] - path[i - 1][0]) > Math.PI || Math.abs(path[i][1] - path[i - 1][1]) > Math.PI) {
      s.poly(seg, { ...opts, closed: false });
      seg = [];
    }
    seg.push(toSq(path[i]));
  }
  s.poly(seg, { ...opts, closed: false });
}

function draw2(s) {
  if (t2.fit && s.w > 50) {
    t2.fit = false;
    fitView(s, [[-1.8, -1.8], [1.8, 1.8], [SQ.cx + SQ.h, SQ.h]], 0.35, 0.92);
  }
  s.grid({ labels: false });
  const ctx = s.ctx;
  // workspace
  const circle = (c, r, style) => {
    const [x, y] = s.toScreen(c);
    ctx.save();
    Object.assign(ctx, style);
    if (style.dash) ctx.setLineDash(style.dash);
    ctx.beginPath();
    ctx.arc(x, y, r * s.scale, 0, TAU);
    style.fillStyle ? ctx.fill() : ctx.stroke();
    ctx.restore();
  };
  circle([0, 0], L1 + L2, { strokeStyle: GREY, lineWidth: 1, dash: [5, 5] });
  circle([0, 0], L1 - L2, { strokeStyle: GREY, lineWidth: 1, dash: [5, 5] });
  circle(t2.obs, t2.r, { fillStyle: "rgba(209,36,47,.25)" });
  circle(t2.obs, t2.r, { strokeStyle: RED, lineWidth: 1.5 });
  s.text([0, -(L1 + L2) - 0.15], "workspace", { color: GREY, align: "center", font: "12px system-ui, sans-serif" });
  // goal ghost and arm
  const ghost = armPts(t2.goal);
  s.poly(ghost, { stroke: GREY, width: 2, closed: false, dash: [5, 4] });
  s.dot(ghost[2], { r: 4, color: "white", stroke: GREY });
  s.text(ghost[2], "goal", { color: GREY, offset: [8, -10], font: "12px system-ui, sans-serif" });
  const pts = armPts(t2.q), hit = collides(t2.q);
  bar(s, pts[0], pts[1], hit ? RED : INK2, 7);
  bar(s, pts[1], pts[2], hit ? RED : INK2, 7);
  groundGlyph(s, [0, 0]);
  s.angleArc([0, 0], 0, t2.q[0], { r: 0.3, label: "θ₁" });
  s.angleArc(pts[1], t2.q[0], t2.q[0] + t2.q[1], { r: 0.25, label: "θ₂" });

  // C-space square
  const [x0, y0] = s.toScreen([SQ.cx - SQ.h, SQ.cy + SQ.h]);
  const side = 2 * SQ.h * s.scale;
  ctx.save();
  ctx.fillStyle = "white";
  ctx.fillRect(x0, y0, side, side);
  ctx.imageSmoothingEnabled = false;
  if (t2.img) ctx.drawImage(t2.img, x0, y0, side, side);
  ctx.restore();
  for (const v of [-90, 0, 90]) {
    s.line(toSq([deg(v), -Math.PI]), toSq([deg(v), Math.PI]), { color: "#e1e4e8", width: 1 });
    s.line(toSq([-Math.PI, deg(v)]), toSq([Math.PI, deg(v)]), { color: "#e1e4e8", width: 1 });
  }
  const c = [[-Math.PI, -Math.PI], [Math.PI, -Math.PI], [Math.PI, Math.PI], [-Math.PI, Math.PI]].map(toSq);
  s.line(c[1], c[2], { color: GREEN, width: 3 });
  s.line(c[3], c[0], { color: GREEN, width: 3 });
  s.line(c[0], c[1], { color: PURPLE, width: 3 });
  s.line(c[2], c[3], { color: PURPLE, width: 3 });
  // gluing marks: one arrow on the green edges, two on the purple ones
  const mid = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  for (const [a, b] of [[c[0], c[3]], [c[1], c[2]]]) s.arrow(mid(a, b, 0.42), mid(a, b, 0.58), { color: GREEN, width: 3, head: 11 });
  for (const [a, b] of [[c[0], c[1]], [c[3], c[2]]]) {
    s.arrow(mid(a, b, 0.36), mid(a, b, 0.5), { color: PURPLE, width: 3, head: 11 });
    s.arrow(mid(a, b, 0.5), mid(a, b, 0.64), { color: PURPLE, width: 3, head: 11 });
  }
  const lab = { color: INK2, font: "12px system-ui, sans-serif", align: "center" };
  s.text(toSq([0, -Math.PI]), "θ₁", { ...lab, offset: [0, 16], font: "italic 600 13px system-ui, sans-serif" });
  s.text(toSq([-Math.PI, 0]), "θ₂", { ...lab, offset: [-18, 0], font: "italic 600 13px system-ui, sans-serif" });
  s.text(toSq([-Math.PI, -Math.PI]), "−180°", { ...lab, offset: [0, 16] });
  s.text(toSq([Math.PI, -Math.PI]), "180°", { ...lab, offset: [0, 16] });
  s.text(toSq([-Math.PI, Math.PI]), "180°", { ...lab, align: "right", offset: [-6, 0] });
  s.text(toSq([0, Math.PI]), "configuration space", { color: GREY, align: "center", offset: [0, -14], font: "12px system-ui, sans-serif" });
  // the two straight-line paths to the goal
  sqPath(s, jointPath(t2.q, t2.goal, false), { stroke: ORANGE, width: t2.moving === "naive" ? 3 : 2, dash: [6, 4] });
  sqPath(s, jointPath(t2.q, t2.goal, true), { stroke: BLUE, width: t2.moving === "torus" ? 3 : 2, dash: [6, 4] });
  s.dot(toSq(t2.goal), { r: 6, color: "white", stroke: INK2 });
}

const TR = 1, Tr = 0.42;
const TP = ([a, b]) => [(TR + Tr * Math.cos(b)) * Math.cos(a), (TR + Tr * Math.cos(b)) * Math.sin(a), Tr * Math.sin(b)];

function drawTorus(s) {
  const ring = (f, n = 48) => Array.from({ length: n + 1 }, (_, i) => f((i / n) * TAU - Math.PI));
  for (let i = 0; i < 12; i++) {
    const a = -Math.PI + (i * TAU) / 12;
    if (i === 0) continue;
    s.path(ring((b) => TP([a, b]), 24), { color: "#c9ced6", width: 1 });
  }
  for (let j = 1; j < 8; j++) {
    const b = -Math.PI + (j * TAU) / 8;
    s.path(ring((a) => TP([a, b])), { color: "#c9ced6", width: 1 });
  }
  s.path(ring((b) => TP([Math.PI, b]), 32), { color: GREEN, width: 3 });
  s.path(ring((a) => TP([a, Math.PI])), { color: PURPLE, width: 3 });
  if (t2.grid) {
    for (let j = 0; j < G; j += 2) {
      for (let i = 0; i < G; i += 2) {
        if (!t2.grid[j * G + i]) continue;
        s.dot(TP([-Math.PI + ((i + 0.5) * TAU) / G, -Math.PI + ((j + 0.5) * TAU) / G]), { r: 2, color: "rgba(209,36,47,.55)" });
      }
    }
  }
  s.path(jointPath(t2.q, t2.goal, false).map(TP), { color: ORANGE, width: 2.2 });
  s.path(jointPath(t2.q, t2.goal, true).map(TP), { color: BLUE, width: 2.2 });
  s.dot(TP(t2.goal), { r: 5, color: "white", stroke: INK2 });
  s.dot(TP(t2.q), { r: 6, color: BLUE, stroke: "white" });
}

// ==========================================================================
// Tab 3: the Stewart platform

const RB = 1.0, RP = 0.55, Z0 = 1.0;
const BASE_ANG = [15, 105, 135, 225, 255, 345];
const PLAT_ANG = [40, 80, 160, 200, 280, 320];
const ANCH_A = BASE_ANG.map((a) => [RB * Math.cos(deg(a)), RB * Math.sin(deg(a)), 0]);
const ANCH_B = PLAT_ANG.map((a) => [RP * Math.cos(deg(a)), RP * Math.sin(deg(a)), 0]);
const L0 = norm(sub(add([0, 0, Z0], ANCH_B[0]), ANCH_A[0]));
const LMIN = L0 - 0.22, LMAX = L0 + 0.22;
const t3 = { x: 0, y: 0, z: 0, roll: 0, pitch: 0, yaw: 0, legs: 0, sl: {} };

function stewart() {
  const R = yprToR(deg(t3.yaw), deg(t3.pitch), deg(t3.roll));
  const p = [t3.x, t3.y, Z0 + t3.z];
  const tops = ANCH_B.map((b) => add(p, apply(R, b)));
  const lens = tops.map((t, i) => norm(sub(t, ANCH_A[i])));
  return { R, p, tops, lens };
}

function refresh3() {
  const { lens } = stewart();
  const lo = LMIN - 0.15, span = LMAX + 0.15 - lo;
  const pct = (v) => Math.max(0, Math.min(100, ((v - lo) / span) * 100));
  panel.querySelector("#legs").innerHTML = lens
    .map((l, i) => {
      const out = l < LMIN || l > LMAX;
      return `<span>leg ${i + 1}</span><span class="track"><b style="left:${pct(LMIN)}%;width:${pct(LMAX) - pct(LMIN)}%"></b><i class="${out ? "out" : ""}" style="left:${pct(l)}%"></i></span><span class="v ${out ? "out" : ""}">${l.toFixed(3)}</span>`;
    })
    .join("");
  const bad = lens.map((l, i) => (l < LMIN ? `leg ${i + 1} too short` : l > LMAX ? `leg ${i + 1} too long` : null)).filter(Boolean);
  const n3 = panel.querySelector("#n3");
  n3.className = bad.length ? "note warn" : "note good";
  n3.innerHTML = bad.length
    ? `<b>Unreachable:</b> ${bad.join(", ")}. The pose is outside the workspace, even though the platform has 6 DOF.`
    : `All six legs are within their stroke (${LMIN.toFixed(2)}–${LMAX.toFixed(2)} m). Each length came from one line of Lesson 1.5 maths.`;
  const ups = t3.legs === 0;
  panel.querySelector("#g3").innerHTML = eq(`dof = 6(14 − 1 − 18) + 6·(${ups ? 2 : 3} + 1 + 3) = −30 + ${ups ? 36 : 42} = <b>${ups ? 6 : 12}</b>`);
  panel.querySelector("#n3b").innerHTML = ups
    ? "N = 14: base, platform, and 6 legs of two links each. J = 18: per leg, a universal joint (2) at the base, the actuated prismatic joint (1), and a spherical joint (3) at the platform."
    : "With spherical joints at <b>both</b> ends, each leg can spin about its own axis (orange arrows) without moving anything. That gives 12 = 6 useful + 6 <b>idle</b> freedoms. They're harmless to the pose, but bad for bearings and cables, so real designs use a U joint at one end.";
  stage3.draw();
}

function buildTab3() {
  panel.innerHTML = `
    <h2>Platform pose</h2><div id="s3"></div>
    <div class="btn-row" id="b3"></div>
    <h2>Inverse kinematics: pose → leg lengths</h2>
    ${eq("ℓ<sub>i</sub> = ‖ <b>p</b> + <i>R</i> <b>b</b><sub>i</sub> − <b>a</b><sub>i</sub> ‖")}
    <p class="small"><b>a</b><sub>i</sub>: base anchor · <b>b</b><sub>i</sub>: platform anchor, in the platform frame · (<i>R</i>, <b>p</b>): the platform's pose</p>
    <div class="legs" id="legs"></div>
    <p class="note" id="n3"></p>
    <h2>Counting the DOF (spatial: 6 per body)</h2>
    <div id="seg3"></div>
    <div id="g3"></div>
    <p class="note" id="n3b"></p>
    <p class="small">Going the other way, from six leg lengths to the pose (forward kinematics), is hard: a polynomial system with up to 40 real solutions. For a serial arm it is the reverse: forward is easy and inverse is hard.</p>`;
  const s3 = panel.querySelector("#s3");
  const mk = (key, label, min, max, unit, d) =>
    (t3.sl[key] = slider(s3, { label, min, max, step: d ? 0.01 : 1, value: t3[key], unit, decimals: d ? 2 : 0, onInput: (v) => { t3[key] = v; refresh3(); } }));
  mk("x", "x", -0.4, 0.4, " m", true);
  mk("y", "y", -0.4, 0.4, " m", true);
  mk("z", "z", -0.3, 0.3, " m", true);
  mk("roll", "roll", -25, 25, "°");
  mk("pitch", "pitch", -25, 25, "°");
  mk("yaw", "yaw", -40, 40, "°");
  const b3 = panel.querySelector("#b3");
  const setAll = (o) => { Object.assign(t3, o); for (const k of Object.keys(t3.sl)) t3.sl[k].set(t3[k]); refresh3(); };
  button(b3, "Play a motion cue", () => {
    cancelAnim();
    cancelAnim = animate(8000, (k) => {
      const w = TAU * k;
      setAll({ x: 0.12 * Math.sin(w), y: 0, z: 0.1 * Math.sin(2 * w), roll: 12 * Math.sin(w + 1), pitch: 10 * Math.sin(2 * w + 0.5), yaw: 15 * Math.sin(w) });
    }, () => setAll({ x: 0, y: 0, z: 0, roll: 0, pitch: 0, yaw: 0 }));
  }, { primary: true });
  button(b3, "Home", () => { cancelAnim(); setAll({ x: 0, y: 0, z: 0, roll: 0, pitch: 0, yaw: 0 }); });
  button(b3, "Push it too far", () => { cancelAnim(); setAll({ x: 0.3, y: 0, z: 0.15, roll: 0, pitch: -20, yaw: 0 }); });
  segmented(panel.querySelector("#seg3"), ["UPS legs (real)", "SPS legs"], t3.legs, (i) => { t3.legs = i; refresh3(); });
  caption.innerHTML = "A Stewart platform: six legs, each <b>U</b>niversal joint · <b>P</b>rismatic actuator · <b>S</b>pherical joint. Set the platform's pose and read off the leg lengths.";
  hint.textContent = "Drag to orbit · scroll to zoom";
  refresh3();
}

function draw3(s) {
  s.grid({ size: 1.6, step: 0.4 });
  const { R, p, tops, lens } = stewart();
  s.poly(ANCH_A, { fill: "rgba(74,82,92,.2)", stroke: INK2, width: 1.5 });
  s.poly(tops, { fill: "rgba(36,87,214,.22)", stroke: BLUE, width: 2 });
  tops.forEach((t, i) => {
    const a = ANCH_A[i];
    const u = normalize(sub(t, a));
    const out = lens[i] < LMIN || lens[i] > LMAX;
    const barrel = add(a, scale(u, LMIN * 0.55));
    s.line(a, barrel, { color: INK2, width: 9 });
    s.line(add(a, scale(u, LMIN * 0.5)), t, { color: out ? RED : "#6d8fd8", width: 4 });
    s.dot(a, { r: 5, color: INK2 });
    s.dot(t, { r: 4.5, color: BLUE });
    s.text(add(a, scale(u, LMIN * 0.3)), `${i + 1}`, { color: "white", font: "600 10px system-ui, sans-serif" });
    if (t3.legs === 1) {
      const perp = normalize(cross(u, Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
      s.arc(add(a, scale(u, lens[i] * 0.75)), u, perp, deg(290), { r: 0.08, color: ORANGE, width: 2 });
    }
  });
  s.frame(I3(), [0, 0, 0], { size: 0.35, label: "B", width: 2.5 });
  s.frame(R, p, { size: 0.35, label: "P", width: 2.5 });
}

// ==========================================================================

stage.onDraw = (s) => (tab === 0 ? draw1(s) : tab === 1 ? draw2(s) : null);
stage3.onDraw = (s) => draw3(s);

const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Count the DOF", "Configuration space", "Stewart platform"], (i) => {
  cancelAnim();
  cancelAnimationFrame(t1.raf);
  cancelAnimationFrame(t2.raf);
  tab = i;
  cv2.hidden = i === 2;
  cv3.hidden = i !== 2;
  stage.handles = [];
  builders[i]();
  stage.draw();
  stage3.draw();
});

selectTab({ "#cspace": 1, "#stewart": 2 }[location.hash] ?? 0);
reportHeight();
