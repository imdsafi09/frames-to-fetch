// Car Lab: Lesson 8.2
//   Tab 1  "Steering"     the steering angle, each wheel's axle line, Ackermann versus parallel steering, and the circles
//                         of the rear axle, CG, front axle and outer corner; the speed limit on steering
//   Tab 2  "Turn around"  turning a car round between kerbs: U-turn, three-point turn, many-point turn
//   Tab 3  "Dubins"       draggable start and goal poses with all six Dubins paths and the shortest

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], minScale: 4 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const mod2pi = (a) => ((a % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
const DEG = Math.PI / 180;
const L = 2.7, TRACK = 1.6, LR = 1.5, DMAX = 35 * DEG, ALAT = 4;
const BODY = [-0.9, 3.6, 0.9]; // rear overhang, front of the car, half width (m), from the rear axle
const RMIN = L / Math.tan(DMAX);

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
function fitView(s, x0, x1, y0, y1, frac = 0.94) {
  s.center = [(x0 + x1) / 2, (y0 + y1) / 2];
  s.scale = Math.min((s.w * frac) / (x1 - x0), (s.h * frac) / (y1 - y0));
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
const circle = (c, r, n = 144) => Array.from({ length: n + 1 }, (_, i) => [c[0] + r * Math.cos((2 * Math.PI * i) / n), c[1] + r * Math.sin((2 * Math.PI * i) / n)]);

// ------------------------------------------------------------------ the car
function arc(p, v, om, dt) {
  const [x, y, th] = p;
  if (Math.abs(om) < 1e-12) return [x + v * dt * Math.cos(th), y + v * dt * Math.sin(th), th];
  const t2 = th + om * dt;
  return [x + (v / om) * (Math.sin(t2) - Math.sin(th)), y - (v / om) * (Math.cos(t2) - Math.cos(th)), t2];
}
const bicycle = (p, v, d, dt) => arc(p, v, (v * Math.tan(d)) / L, dt);
function ackermann(d) {
  const t = Math.tan(d);
  return [Math.atan2(L * t, L - (TRACK / 2) * t), Math.atan2(L * t, L + (TRACK / 2) * t)];
}
const local = (p, u, v) => [p[0] + u * Math.cos(p[2]) - v * Math.sin(p[2]), p[1] + u * Math.sin(p[2]) + v * Math.cos(p[2])];
const corners = (p) => [[BODY[0], -BODY[2]], [BODY[1], -BODY[2]], [BODY[1], BODY[2]], [BODY[0], BODY[2]]].map(([u, v]) => local(p, u, v));
/** The four wheels: [centre, heading] for rear-left, rear-right, front-left, front-right. */
function wheels(p, d, parallel = false) {
  const [dl, dr] = parallel ? [d, d] : ackermann(d);
  return [[0, TRACK / 2, 0], [0, -TRACK / 2, 0], [L, TRACK / 2, dl], [L, -TRACK / 2, dr]].map(([u, v, a]) => [local(p, u, v), p[2] + a]);
}
function drawCar(s, p, d, { color = BLUE, alpha = 1, parallel = false } = {}) {
  s.poly(corners(p), { fill: color, stroke: INK, width: 1, alpha: 0.3 * alpha });
  s.poly([local(p, 2.75, -0.75), local(p, 3.35, 0), local(p, 2.75, 0.75)], { stroke: INK, width: 1, alpha: 0.5 * alpha });
  for (const [c, h] of wheels(p, d, parallel)) {
    const ch = Math.cos(h), sh = Math.sin(h);
    const W = (u, v) => [c[0] + u * ch - v * sh, c[1] + u * sh + v * ch];
    s.poly([W(-0.33, -0.11), W(0.33, -0.11), W(0.33, 0.11), W(-0.33, 0.11)], { fill: INK, stroke: INK, width: 1, alpha });
  }
}

// ==========================================================================
// Tab 1: steering geometry

const t1 = { deg: 25, par: 0, v: 5, fit: true, sgn: 1 };
function refresh1() {
  const d = t1.deg * DEG, R = Math.abs(d) < 1e-9 ? Infinity : L / Math.tan(d), aR = Math.abs(R);
  const [dl, dr] = ackermann(d);
  const beta = Math.atan((LR * Math.tan(d)) / L);
  const fin = Number.isFinite(R);
  const rows = [
    ["turning radius R = L / tan δ", fin ? `${num(R, 2)} m` : "∞ (straight)", fin ? (R > 0 ? "centre on the left" : "centre on the right") : ""],
    t1.par
      ? ["parallel: both wheels at δ", `${num(t1.deg, 1)}°`, `tyre slip L ${num((d - dl) / DEG, 2)}°, R ${num((d - dr) / DEG, 2)}°`]
      : ["Ackermann: left, right wheel", `${num(dl / DEG, 2)}°, ${num(dr / DEG, 2)}°`, "the inner wheel steers more"],
    ["CG slip angle β", `${num(beta / DEG, 2)}°`, fin ? `CG circle ${num(Math.hypot(R, LR), 2)} m` : ""],
    ["off-tracking √(R² + L²) − R", fin ? `${num(Math.hypot(R, L) - aR, 2)} m` : "0", "rear wheels cut inside"],
    ["swept width", fin ? `${num(Math.hypot(aR + BODY[2], BODY[1]) - (aR - BODY[2]), 2)} m` : `${2 * BODY[2]} m`, `car is ${2 * BODY[2]} m wide`],
  ];
  const alat = (t1.v ** 2 * Math.abs(Math.tan(d))) / L, dm = t1.v > 0 ? Math.min(DMAX, Math.atan((L * ALAT) / t1.v ** 2)) : DMAX;
  rows.push([`at ${num(t1.v, 0)} m/s: v² tan δ / L`, `<span style="color:${alat > ALAT ? RED : GREEN}">${num(alat, 2)} m/s²</span>`, alat > ALAT ? `too much: limit δ to ${num(dm / DEG, 2)}°` : `fine (limit ${num(dm / DEG, 2)}°)`]);
  panel.querySelector("#st1").innerHTML = statRows(rows);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Steering geometry</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Wheelbase L = ${L} m, track ${TRACK} m, CG ${LR} m ahead of the rear axle, lock ±35° (R<sub>min</sub> = ${num(RMIN, 2)} m)</p>
    <div class="btn-row" id="seg1"></div>
    <div id="sl1"></div>
    <div id="st1"></div>
    <p class="note">Each dashed line is a wheel's axle. A wheel that can't slide sideways rolls about a point on its axle line, so all four lines must meet at one turning centre: that is Ackermann steering. With parallel steering the front lines miss, and the tyres must scrub.</p>`;
  segmented(panel.querySelector("#seg1"), ["Ackermann", "Parallel"], t1.par, (i) => { t1.par = i; refresh1(); stage.draw(); });
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "δ", min: -35, max: 35, step: 0.5, value: t1.deg, unit: "°", decimals: 1, onInput: (v) => { t1.deg = v; refresh1(); stage.draw(); } });
  slider(sl, { label: "speed", min: 0, max: 30, step: 1, value: t1.v, unit: " m/s", decimals: 0, onInput: (v) => { t1.v = v; refresh1(); } });
  stage.handles = [];
  caption.innerHTML = `<b>Steering</b>: wheel axle lines and the circles of the <span style="color:${BLUE}">rear axle</span>, <span style="color:${GREEN}">CG</span>, <span style="color:${ORANGE}">front axle</span>, <span style="color:${RED}">outer front corner</span> and <span style="color:${GREY}">inner side</span>.`;
  hint.textContent = "Turn the steering; try Parallel";
  refresh1();
}
function draw1(s) {
  const d = t1.deg * DEG, sg = d < 0 ? -1 : 1;
  if (sg !== t1.sgn) { t1.sgn = sg; t1.fit = true; }
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -8, 8.5, sg > 0 ? -3 : -12, sg > 0 ? 12 : 3); }
  s.grid({ minor: 0.5, major: 2 });
  const p = [0, 0, 0];
  const R = Math.abs(d) < 1e-9 ? Infinity : L / Math.tan(d);
  // axle lines
  const W = wheels(p, d, !!t1.par);
  for (const [c, h] of W) {
    const n = [-Math.sin(h), Math.cos(h)];
    s.line([c[0] - 40 * n[0], c[1] - 40 * n[1]], [c[0] + 40 * n[0], c[1] + 40 * n[1]], { color: GREY, width: 1, dash: [5, 4] });
  }
  if (Number.isFinite(R)) {
    const c = [0, R], aR = Math.abs(R);
    s.poly(circle(c, Math.abs(aR - BODY[2])), { stroke: GREY, width: 1.2, dash: [3, 3], closed: false });
    s.poly(circle(c, aR), { stroke: BLUE, width: 1.6, closed: false });
    s.poly(circle(c, Math.hypot(R, LR)), { stroke: GREEN, width: 1.2, closed: false });
    s.poly(circle(c, Math.hypot(R, L)), { stroke: ORANGE, width: 1.4, closed: false });
    s.poly(circle(c, Math.hypot(aR + BODY[2], BODY[1])), { stroke: RED, width: 1.4, closed: false });
    if (t1.par) {
      // where each front wheel's axle line crosses the rear axle line
      for (const v of [TRACK / 2, -TRACK / 2]) {
        const q = [0, v + L / Math.tan(d)];
        s.dot(q, { r: 4.5, color: RED });
      }
      s.dot(c, { r: 4, color: INK2 });
      s.text([0, sg * TRACK / 2 + L / Math.tan(d)], "front axle lines miss", { color: RED, font: "600 11px system-ui", offset: [8, -10 * sg] });
    } else {
      s.dot(c, { r: 5.5, color: INK2 });
      s.text(c, "turning centre", { color: INK2, font: "600 11px system-ui", offset: [8, -8] });
    }
    // the CG's velocity, at the slip angle
    const beta = Math.atan((LR * Math.tan(d)) / L), cg = [LR, 0];
    s.arrow(cg, [cg[0] + 1.6 * Math.cos(beta), cg[1] + 1.6 * Math.sin(beta)], { color: GREEN, width: 2 });
    s.text([cg[0] + 1.6 * Math.cos(beta), cg[1] + 1.6 * Math.sin(beta)], "β", { color: GREEN, font: "600 12px system-ui", offset: [4, -6] });
  }
  s.arrow([0, 0], [1.4, 0], { color: BLUE, width: 2 });
  drawCar(s, p, d, { parallel: !!t1.par });
  s.dot([LR, 0], { r: 3.5, color: GREEN });
}

// ==========================================================================
// Tab 2: turning around

const t2 = { width: 7, fit: true, res: null, play: 0, uturn: null };
function kPointTurn(width, margin = 0.1, gap = 0.3, ds = 0.01, maxMoves = 60) {
  let p = [0, gap + BODY[2], 0], sgn = 1;
  const P = [p], dirs = [1], moves = [];
  for (let m = 1; m <= maxMoves; m++) {
    let moved = 0;
    for (;;) {
      const q = bicycle(p, sgn, sgn * DMAX, ds);
      const ys = corners(q).map((c) => c[1]);
      if (Math.max(...ys) > width - margin || Math.min(...ys) < margin) break;
      p = q; moved += ds; P.push(p); dirs.push(sgn);
      if (p[2] >= Math.PI) { moves.push(moved); return { P, dirs, moves }; }
    }
    if (moved === 0) return null;
    moves.push(moved);
    sgn = -sgn;
  }
  return null;
}
function uTurnNeeds() {
  let p = [0, 0.3 + BODY[2], 0], top = -Infinity, bot = Infinity;
  while (p[2] < Math.PI) { p = bicycle(p, 1, DMAX, 0.005); for (const c of corners(p)) { top = Math.max(top, c[1]); bot = Math.min(bot, c[1]); } }
  return { width: top + 0.1, tail: bot };
}
function refresh2() {
  const r = t2.res, u = t2.uturn;
  const rows = r
    ? [["moves", `${r.moves.length}`, r.moves.length === 1 ? "a U-turn" : r.moves.length === 3 ? "a three-point turn" : ""],
       ["longest move", `${num(Math.max(...r.moves), 2)} m`, `shortest ${num(Math.min(...r.moves), 2)} m`],
       ["distance driven in all", `${num(r.moves.reduce((a, b) => a + b, 0), 2)} m`, `= π R<sub>min</sub>, whatever the width`]]
    : [["moves", "—", `<span style="color:${RED}">too narrow to turn round</span>`]];
  rows.push(["a U-turn needs", `${num(u.width, 2)} m`, `tail swings to ${num(u.tail, 2)} m from the kerb`]);
  panel.querySelector("#st2").innerHTML = statRows(rows);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Turning around</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The car (4.5 m × 1.8 m) starts 0.3 m from the near kerb and keeps 0.1 m from both. Forward on full left lock until a corner nears the far kerb, back on full right lock until one nears the near kerb, and repeat.</p>
    <div id="sl2"></div>
    <div id="st2"></div>
    <p class="note">On full lock each metre turns the car by 1/R<sub>min</sub>, forward or back, and it has to turn by π. So every manoeuvre drives the same 12.1 m in total: a narrow street only chops it into more pieces.</p>`;
  slider(panel.querySelector("#sl2"), { label: "street", min: 5, max: 12.5, step: 0.1, value: t2.width, unit: " m", decimals: 1, onInput: (v) => { t2.width = v; t2.res = kPointTurn(v); t2.play = 0; t2.fit = true; refresh2(); } });
  stage.handles = [];
  caption.innerHTML = `<b>Turn around</b>: <span style="color:${BLUE}">forward</span> on full left lock, <span style="color:${ORANGE}">reverse</span> on full right lock. Faint cars: where it stops to change direction.`;
  hint.textContent = "Make the street narrower";
  if (!t2.uturn) t2.uturn = uTurnNeeds();
  t2.res = kPointTurn(t2.width);
  refresh2();
  startLoop((dt) => {
    const n = t2.res ? t2.res.P.length : 1;
    t2.play += dt * 2.5;
    if (t2.play * 100 > n + 150) t2.play = 0;
    stage.draw();
  });
}
function draw2(s) {
  const W = t2.width;
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -5.5, 10, -1.3, Math.max(W, 6) + 1.6); }
  s.grid({ minor: 0.5, major: 1 });
  for (const y of [0, W]) s.line([-30, y], [30, y], { color: "#8a7a62", width: 4 });
  s.poly([[-30, 0], [30, 0], [30, -3], [-30, -3]], { fill: "#d8d2c6", stroke: "#d8d2c6", alpha: 0.5 });
  s.poly([[-30, W], [30, W], [30, W + 3], [-30, W + 3]], { fill: "#d8d2c6", stroke: "#d8d2c6", alpha: 0.5 });
  const r = t2.res;
  if (!r) {
    drawCar(s, [0, 0.3 + BODY[2], 0], 0, { color: GREY });
    s.text([-5, W / 2], "too narrow: the car can't turn round here", { color: RED, font: "600 13px system-ui" });
    return;
  }
  const k = Math.min(r.P.length - 1, Math.floor(t2.play * 100));
  // stops
  for (let i = 1; i < r.P.length - 1; i++) if (r.dirs[i + 1] !== r.dirs[i]) drawCar(s, r.P[i], r.dirs[i] * DMAX, { color: GREY, alpha: 0.35 });
  // the path so far, coloured by direction
  let seg = [r.P[0]], dir = r.dirs[1] ?? 1;
  for (let i = 1; i <= k; i++) {
    if (r.dirs[i] !== dir) { s.poly(seg.map((q) => [q[0], q[1]]), { stroke: dir > 0 ? BLUE : ORANGE, width: 2, closed: false }); seg = [r.P[i - 1]]; dir = r.dirs[i]; }
    seg.push(r.P[i]);
  }
  if (seg.length > 1) s.poly(seg.map((q) => [q[0], q[1]]), { stroke: dir > 0 ? BLUE : ORANGE, width: 2, closed: false });
  const dk = r.dirs[Math.max(1, k)];
  drawCar(s, r.P[k], dk * DMAX, { color: dk > 0 ? BLUE : ORANGE });
  let mv = 1;
  for (let i = 2; i <= k; i++) if (r.dirs[i] !== r.dirs[i - 1]) mv++;
  s.text([-5.3, -0.7], `move ${mv} of ${r.moves.length}: ${dk > 0 ? "forward, full left lock" : "reverse, full right lock"}   heading ${num((r.P[k][2] * 180) / Math.PI, 0)}°`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================
// Tab 3: Dubins paths

const t3 = { s: [0, 0, 0], g: [12, 6, 0], rho: RMIN, fit: true, play: 0, cands: null, best: null };
const WORDS = ["LSL", "RSR", "LSR", "RSL", "RLR", "LRL"];
const WCOL = { LSL: BLUE, RSR: ORANGE, LSR: GREEN, RSL: RED, RLR: PURPLE, LRL: "#8a6d3b" };
function dubins(st, g, rho) {
  const dx = g[0] - st[0], dy = g[1] - st[1], d = Math.hypot(dx, dy) / rho;
  const th = d > 0 ? Math.atan2(dy, dx) : 0, a = mod2pi(st[2] - th), b = mod2pi(g[2] - th);
  const sa = Math.sin(a), ca = Math.cos(a), sb = Math.sin(b), cb = Math.cos(b), cab = Math.cos(a - b);
  const out = {};
  let p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb);
  if (p2 >= 0) { const phi = Math.atan2(cb - ca, d + sa - sb); out.LSL = [mod2pi(phi - a), Math.sqrt(p2), mod2pi(b - phi)]; }
  p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa);
  if (p2 >= 0) { const phi = Math.atan2(ca - cb, d - sa + sb); out.RSR = [mod2pi(a - phi), Math.sqrt(p2), mod2pi(phi - b)]; }
  p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb);
  if (p2 >= 0) { const p = Math.sqrt(p2), phi = Math.atan2(-ca - cb, d + sa + sb) - Math.atan2(-2, p); out.LSR = [mod2pi(phi - a), p, mod2pi(phi - b)]; }
  p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb);
  if (p2 >= 0) { const p = Math.sqrt(p2), phi = Math.atan2(ca + cb, d - sa - sb) - Math.atan2(2, p); out.RSL = [mod2pi(a - phi), p, mod2pi(b - phi)]; }
  let c = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8;
  if (Math.abs(c) <= 1) { const phi = Math.atan2(ca - cb, d - sa + sb), p = mod2pi(2 * Math.PI - Math.acos(c)), t = mod2pi(a - phi + p / 2); out.RLR = [t, p, mod2pi(a - b - t + p)]; }
  c = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8;
  if (Math.abs(c) <= 1) { const phi = Math.atan2(ca - cb, d + sa - sb), p = mod2pi(2 * Math.PI - Math.acos(c)), t = mod2pi(-a - phi + p / 2); out.LRL = [t, p, mod2pi(b - a - t + p)]; }
  return out;
}
function dubinsSample(st, word, segs, rho, step = 0.1) {
  const P = [[...st]];
  [...word].forEach((ch, i) => {
    const om = ch === "L" ? 1 / rho : ch === "R" ? -1 / rho : 0, len = segs[i] * rho, n = Math.max(1, Math.ceil(len / step));
    for (let k = 0; k < n; k++) P.push(arc(P[P.length - 1], 1, om, len / n));
  });
  return P;
}
function solve3() {
  const c = dubins(t3.s, t3.g, t3.rho);
  t3.cands = Object.fromEntries(Object.entries(c).map(([w, segs]) => [w, { segs, len: t3.rho * (segs[0] + segs[1] + segs[2]), P: dubinsSample(t3.s, w, segs, t3.rho) }]));
  t3.best = Object.keys(t3.cands).reduce((a, w) => (a === null || t3.cands[w].len < t3.cands[a].len ? w : a), null);
}
function refresh3() {
  const rows = [["word", "length", "pieces (m)"]];
  for (const w of WORDS) {
    const c = t3.cands[w];
    const name = `<span style="color:${WCOL[w]};font-weight:${w === t3.best ? 700 : 400}">${w}${w === t3.best ? " ★" : ""}</span>`;
    rows.push(c ? [name, `${num(c.len, 2)} m`, c.segs.map((x) => num(x * t3.rho, 2)).join(", ")] : [name, "—", "no solution"]);
  }
  rows.push(["straight line", `${num(Math.hypot(t3.g[0] - t3.s[0], t3.g[1] - t3.s[1]), 2)} m`, "(not drivable)"]);
  panel.querySelector("#st3").innerHTML = statRows(rows);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Dubins paths</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The shortest path for a car that only drives forward is one of six words of left turns (L), right turns (R) and straights (S), all turns at the minimum radius.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">Far goals cost little more than the straight line. Put the goal close beside the car and the shortest path becomes a long loop: a car that can't reverse has to go round.</p>`;
  const upd = () => { solve3(); refresh3(); stage.draw(); };
  slider(panel.querySelector("#sl3"), { label: "radius", min: 1, max: 8, step: 0.01, value: t3.rho, unit: " m", decimals: 2, onInput: (v) => { t3.rho = v; upd(); } });
  const b3 = panel.querySelector("#b3");
  const set = (g) => { t3.s = [0, 0, 0]; t3.g = g; t3.play = 0; upd(); };
  button(b3, "Far", () => set([12, 6, 0]), { primary: true });
  button(b3, "Turn back", () => set([0, 7, Math.PI]));
  button(b3, "Beside", () => set([2, 3, 0]));
  button(b3, "Behind", () => set([-6, 0, 0]));
  stage.handles = [];
  const H = (key, color) => {
    stage.addHandle({ get: () => [t3[key][0], t3[key][1]], set: (q) => { t3[key] = [q[0], q[1], t3[key][2]]; t3.play = 0; solve3(); refresh3(); }, color });
    stage.addHandle({ get: () => [t3[key][0] + 2.5 * Math.cos(t3[key][2]), t3[key][1] + 2.5 * Math.sin(t3[key][2])], set: (q) => { t3[key] = [t3[key][0], t3[key][1], Math.atan2(q[1] - t3[key][1], q[0] - t3[key][0])]; t3.play = 0; solve3(); refresh3(); }, color, ring: true, radius: 7 });
  };
  H("s", BLUE);
  H("g", RED);
  caption.innerHTML = `<b>Dubins</b>: drag the <span style="color:${BLUE}">start</span> and <span style="color:${RED}">goal</span> (the dots), and their headings (the rings). All six words are drawn; the shortest is bold, and the car drives it.`;
  hint.textContent = "Drag the poses and headings";
  upd();
  startLoop((dt) => {
    const b = t3.best && t3.cands[t3.best];
    t3.play += dt * 4;
    if (!b || t3.play > b.len + 2) t3.play = 0;
    stage.draw();
  });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, -9, 19, -8.2, 14.5); }
  s.grid({ minor: 1, major: 5 });
  // the turning circles at both ends
  for (const p of [t3.s, t3.g]) for (const sg of [1, -1]) s.poly(circle([p[0] - sg * t3.rho * Math.sin(p[2]), p[1] + sg * t3.rho * Math.cos(p[2])], t3.rho, 72), { stroke: GREY, width: 1, dash: [3, 4], closed: false, alpha: 0.7 });
  for (const w of WORDS) {
    const c = t3.cands[w];
    if (!c || w === t3.best) continue;
    s.poly(c.P.map((q) => [q[0], q[1]]), { stroke: WCOL[w], width: 1.2, closed: false, alpha: 0.45 });
  }
  if (t3.best) {
    const b = t3.cands[t3.best];
    s.poly(b.P.map((q) => [q[0], q[1]]), { stroke: WCOL[t3.best], width: 3.2, closed: false });
    const k = Math.min(b.P.length - 1, Math.round((t3.play / b.len) * (b.P.length - 1)));
    const ch = t3.best[segIndex(b, t3.play)];
    drawCar(s, b.P[k], ch === "L" ? Math.atan(L / t3.rho) : ch === "R" ? -Math.atan(L / t3.rho) : 0, { color: WCOL[t3.best], alpha: 0.9 });
    s.text([-8.7, -7.4], `${t3.best}: ${num(b.len, 2)} m   (straight line ${num(Math.hypot(t3.g[0] - t3.s[0], t3.g[1] - t3.s[1]), 2)} m)`, { color: INK2, font: "12px system-ui" });
  }
  for (const [p, col, lab] of [[t3.s, BLUE, "start"], [t3.g, RED, "goal"]]) {
    s.arrow([p[0], p[1]], [p[0] + 2.5 * Math.cos(p[2]), p[1] + 2.5 * Math.sin(p[2])], { color: col, width: 2.5 });
    s.text([p[0], p[1]], lab, { color: col, font: "600 12px system-ui", offset: [-14, 16] });
  }
}
function segIndex(b, dist) {
  let acc = 0;
  for (let i = 0; i < 3; i++) { acc += b.segs[i] * t3.rho; if (dist < acc) return i; }
  return 2;
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Steering", "Turn around", "Dubins"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#turn": 1, "#dubins": 2 }[location.hash] ?? 0);
reportHeight();
