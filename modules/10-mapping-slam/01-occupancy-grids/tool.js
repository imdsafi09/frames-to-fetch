// Grid Mapper: Lesson 10.1
//   Tab 1  "Beam"      one beam through a grid: Bresenham's cells, free and hit; drag either end
//   Tab 2  "Mapping"   the robot maps the building: log-odds grid, update values, clamp, resolution, an obstacle
//                      to drop in or take away, and a pose error that ruins the map
//   Tab 3  "Log-odds"  one cell under hits and misses, with and without clamping

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 30, center: [7, 4.5], minScale: 2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lo = (p) => Math.log(p / (1 - p));
const pr = (l) => 0.5 * (1 + Math.tanh(l / 2));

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
function fitView(s, x0, x1, y0, y1, frac = 0.94) {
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
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };
function bresenham(i0, j0, i1, j1) {
  const cells = [], di = Math.abs(i1 - i0), dj = Math.abs(j1 - j0), si = i1 > i0 ? 1 : -1, sj = j1 > j0 ? 1 : -1;
  let err = dj - di, i = i0, j = j0;
  for (;;) {
    cells.push([i, j]);
    if (i === i1 && j === j1) return cells;
    const e2 = 2 * err;
    if (e2 > -di) { err -= di; j += sj; }
    if (e2 < dj) { err += dj; i += si; }
  }
}

// ==========================================================================
// Tab 1: one beam

const t1 = { a: [1.4, 1.6], b: [16.3, 9.2], hit: true, fit: true };
function cells1() {
  const c0 = [Math.floor(t1.a[1]), Math.floor(t1.a[0])], c1 = [Math.floor(t1.b[1]), Math.floor(t1.b[0])];
  return bresenham(c0[0], c0[1], c1[0], c1[1]);
}
function refresh1() {
  const line = cells1(), [ax, ay] = t1.a, [bx, by] = t1.b, L = Math.hypot(bx - ax, by - ay);
  let dev = 0;
  for (const [i, j] of line) { const cx = j + 0.5, cy = i + 0.5; dev = Math.max(dev, Math.abs((bx - ax) * (ay - cy) - (ax - cx) * (by - ay)) / Math.max(L, 1e-9)); }
  const di = Math.abs(line[line.length - 1][0] - line[0][0]), dj = Math.abs(line[line.length - 1][1] - line[0][1]);
  panel.querySelector("#st1").innerHTML = statRows([
    ["cells visited", `${line.length}`, `= 1 + max(|Δrow| = ${di}, |Δcol| = ${dj})`],
    ["free cells", `${t1.hit ? line.length - 1 : line.length}`, `each + l_free = ${num(lo(0.4), 3)}`],
    ["hit cell", t1.hit ? "1" : "none", t1.hit ? `+ l_occ = ${num(lo(0.7), 3)}` : "no return: the beam passed through"],
    ["farthest cell centre", `${num(dev, 2)} cells`, "from the true line"],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>One beam, one grid</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A beam from the robot (●) to where it stopped (■). Bresenham's algorithm finds the cells it crosses with integer steps only: one cell per step along the longer axis, stepping the other axis when the error term says the line has moved more than half a cell.</p>
    <div class="btn-row" id="m1"></div>
    <div id="st1"></div>
    <p class="note">Every cell before the endpoint is evidence of free space; the endpoint's cell is evidence of an obstacle. Cells beyond it and beside the beam learn nothing. Drag the ends to steep and shallow angles.</p>`;
  segmented(panel.querySelector("#m1"), ["Beam hit something", "No return (max range)"], t1.hit ? 0 : 1, (i) => { t1.hit = i === 0; refresh1(); stage.draw(); });
  stage.handles = [];
  stage.addHandle({ get: () => t1.a, set: (p) => { t1.a = [clamp(p[0], 0.01, 19.99), clamp(p[1], 0.01, 11.99)]; refresh1(); }, color: INK });
  stage.addHandle({ get: () => t1.b, set: (p) => { t1.b = [clamp(p[0], 0.01, 19.99), clamp(p[1], 0.01, 11.99)]; refresh1(); }, color: RED });
  caption.innerHTML = `<b>Bresenham</b>: <span style="color:${GREEN}">free cells</span>, the <span style="color:${RED}">hit cell</span>, and the true beam.`;
  hint.textContent = "Drag either end of the beam";
  refresh1();
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -0.3, 20.3, -0.3, 12.3); }
  const line = cells1();
  line.forEach(([i, j], k) => {
    const last = k === line.length - 1;
    const col = last && t1.hit ? RED : GREEN;
    s.poly([[j, i], [j + 1, i], [j + 1, i + 1], [j, i + 1]], { fill: col, stroke: col, alpha: last && t1.hit ? 0.55 : 0.3, width: 0.5 });
  });
  for (let x = 0; x <= 20; x++) s.line([x, 0], [x, 12], { color: GREY, width: x % 5 ? 0.5 : 1 });
  for (let y = 0; y <= 12; y++) s.line([0, y], [20, y], { color: GREY, width: y % 5 ? 0.5 : 1 });
  line.forEach(([i, j]) => s.dot([j + 0.5, i + 0.5], { r: 2.5, color: INK2 }));
  s.line(t1.a, t1.b, { color: INK, width: 2, dash: t1.hit ? null : [6, 4] });
  if (t1.hit) s.poly([[t1.b[0] - 0.18, t1.b[1] - 0.18], [t1.b[0] + 0.18, t1.b[1] - 0.18], [t1.b[0] + 0.18, t1.b[1] + 0.18], [t1.b[0] - 0.18, t1.b[1] + 0.18]], { fill: RED, stroke: RED });
}

// ==========================================================================
// Tab 2: mapping

const MW = 14, MH = 9, OX = -0.512, OY = -0.523, EXW = 15, EXH = 10, NB = 120, ZMAX = 8;
const BOXES = [[0, 0, MW, 0.2], [0, MH - 0.2, MW, MH], [0, 0, 0.2, MH], [MW - 0.2, 0, MW, MH], [6, 0, 6.2, 3.5], [6, 5.5, 6.2, MH], [9, 5, MW, 5.2],
  [1.5, 6, 3, 7.5], [3.5, 1, 4.2, 2.2], [10, 1.5, 11, 2.5], [12, 6.5, 13.2, 7], [8, 7, 8.4, 7.4], [9.6, 3.4, 9.7, 3.5]];
const EXTRA = [9.4, 6.5, 9.9, 7.0];
const WP = [[2, 3], [4.5, 4.5], [7.5, 4.5], [7.5, 8], [11.3, 8], [11.3, 6], [13.1, 5.9], [9, 6], [7.5, 6], [7.5, 3], [8.5, 1], [12.8, 1], [12.8, 3.8], [9, 3.8], [7.5, 4.5], [4.5, 4.5], [4.5, 8.2], [1, 8.2], [1, 4]];
const ANG = Array.from({ length: NB }, (_, i) => -Math.PI + (2 * Math.PI * i) / NB);
const CLAMPS = [[-1e9, 1e9], [-5, 10], [-2, 3.5]];
const t2 = { res: 0.1, pocc: 0.7, pfree: 0.4, clampI: 2, bias: 0, extra: false, play: 1, speed: 3, st: null, fit: true, seed: 1 };
function cast(x, y, a, boxes) {
  const dx = Math.cos(a), dy = Math.sin(a);
  let best = ZMAX;
  for (const [x0, y0, x1, y1] of boxes) {
    const tx1 = (x0 - x) / dx, tx2 = (x1 - x) / dx, ty1 = (y0 - y) / dy, ty2 = (y1 - y) / dy;
    const tmin = Math.max(Math.min(tx1, tx2), Math.min(ty1, ty2)), tmax = Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2));
    if (tmax >= tmin && tmin > 0 && tmin < best) best = tmin;
  }
  return best;
}
function truthFor(res, rows, cols) {
  const g = new Uint8Array(rows * cols);
  for (const [x0, y0, x1, y1] of BOXES) {
    const i0 = Math.floor((y0 - OY) / res + 1e-9), i1 = Math.ceil((y1 - OY) / res - 1e-9), j0 = Math.floor((x0 - OX) / res + 1e-9), j1 = Math.ceil((x1 - OX) / res - 1e-9);
    for (let i = Math.max(0, i0); i < Math.min(rows, i1); i++) for (let j = Math.max(0, j0); j < Math.min(cols, j1); j++) g[i * cols + j] = 1;
  }
  const inside = new Uint8Array(rows * cols);
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) { const y = OY + (i + 0.5) * res, x = OX + (j + 0.5) * res; inside[i * cols + j] = x > 0 && x < MW && y > 0 && y < MH ? 1 : 0; }
  return { g, inside };
}
function reset2() {
  const res = t2.res, rows = Math.round(EXH / res), cols = Math.round(EXW / res);
  const { g, inside } = truthFor(res, rows, cols);
  t2.st = {
    rnd: gauss(40 + t2.seed), rows, cols, L: new Float32Array(rows * cols), truth: g, inside, nin: inside.reduce((a, b) => a + b, 0),
    stampF: new Int32Array(rows * cols), stampH: new Int32Array(rows * cols), scanId: 0,
    x: [2, 3, Math.atan2(1.5, 2.5)], od: [2, 3, Math.atan2(1.5, 2.5)], wi: 1, k: 0, acc: 0, z: null, trail: [], otrail: [],
    img: null, imgCv: document.createElement("canvas"), dirty: true, cov: 0, accu: NaN, H: 0,
  };
  const S = t2.st;
  S.imgCv.width = cols; S.imgCv.height = rows;
}
function integrate2() {
  const S = t2.st, res = t2.res, [x, y, th] = S.od, cols = S.cols, rows = S.rows, touched = [], hits = [];
  const lf = lo(t2.pfree), lh = lo(t2.pocc), [cmin, cmax] = CLAMPS[t2.clampI];
  S.scanId++;
  const id = S.scanId, step = res / 3;
  for (let b = 0; b < NB; b++) {
    const r = S.z[b], a = th + ANG[b], c = Math.cos(a), s = Math.sin(a);
    for (let t = 0; t < r - 0.5 * res; t += step) {
      const i = Math.floor((y + t * s - OY) / res), j = Math.floor((x + t * c - OX) / res);
      if (i < 0 || j < 0 || i >= rows || j >= cols) break;
      const k = i * cols + j;
      if (S.stampF[k] !== id) { S.stampF[k] = id; touched.push(k); }
    }
    if (r < ZMAX) {
      const i = Math.floor((y + r * s - OY) / res), j = Math.floor((x + r * c - OX) / res);
      if (i >= 0 && j >= 0 && i < rows && j < cols) { const k = i * cols + j; if (S.stampH[k] !== id) { S.stampH[k] = id; hits.push(k); } }
    }
  }
  for (const k of touched) if (S.stampH[k] !== id) S.L[k] = clamp(S.L[k] + lf, cmin, cmax);
  for (const k of hits) S.L[k] = clamp(S.L[k] + lh, cmin, cmax);
  S.dirty = true;
}
function step2() {
  const S = t2.st, g = S.rnd, DT = 0.1;
  let tgt = WP[S.wi];
  if (Math.hypot(tgt[0] - S.x[0], tgt[1] - S.x[1]) < 0.3) { S.wi = (S.wi + 1) % WP.length; tgt = WP[S.wi]; }
  const he = wrap(Math.atan2(tgt[1] - S.x[1], tgt[0] - S.x[0]) - S.x[2]);
  const v = Math.abs(he) < 0.8 ? 0.5 : 0.1, w = clamp(2 * he, -1, 1);
  S.x = [S.x[0] + v * DT * Math.cos(S.x[2]), S.x[1] + v * DT * Math.sin(S.x[2]), wrap(S.x[2] + w * DT)];
  const wb = w + (t2.bias * Math.PI) / 180;
  S.od = [S.od[0] + v * DT * Math.cos(S.od[2]), S.od[1] + v * DT * Math.sin(S.od[2]), wrap(S.od[2] + wb * DT)];
  S.k++;
  if (S.k % 2 === 0) {
    const boxes = t2.extra ? [...BOXES, EXTRA] : BOXES;
    S.z = ANG.map((a) => { const r = cast(S.x[0], S.x[1], S.x[2] + a, boxes); return r < ZMAX ? Math.min(r + 0.02 * g(), ZMAX - 1e-6) : ZMAX; });
    integrate2();
  }
  S.trail.push([S.x[0], S.x[1]]); S.otrail.push([S.od[0], S.od[1]]);
  if (S.trail.length > 600) { S.trail.shift(); S.otrail.shift(); }
}
function scores2() {
  const S = t2.st;
  let known = 0, ok = 0, H = 0;
  for (let k = 0; k < S.L.length; k++) {
    if (!S.inside[k]) continue;
    const p = pr(S.L[k]);
    if (p > 0.001 && p < 0.999) H -= p * Math.log2(p) + (1 - p) * Math.log2(1 - p);
    if (p > 0.65) { known++; if (S.truth[k]) ok++; } else if (p < 0.35) { known++; if (!S.truth[k]) ok++; }
  }
  S.cov = known / S.nin; S.accu = known ? ok / known : NaN; S.H = H;
}
function refresh2() {
  const S = t2.st;
  scores2();
  panel.querySelector("#st2").innerHTML = statRows([
    ["t", `${num(S.k / 10, 0)} s`, `${S.rows} × ${S.cols} cells`],
    ["coverage", `${num(100 * S.cov, 1)} %`, "of the building's cells known"],
    ["accuracy", `<span style="color:${S.accu > 0.97 ? GREEN : S.accu > 0.9 ? ORANGE : RED}">${num(100 * S.accu, 2)} %</span>`, "of known cells, against the truth"],
    ["entropy", `${num(S.H / 1000, 2)} kbit`, `of ${num(S.nin / 1000, 2)} kbit at the start`],
    ["mapping pose error", `${num(Math.hypot(S.od[0] - S.x[0], S.od[1] - S.x[1]), 2)} m`, `${num((Math.abs(wrap(S.od[2] - S.x[2])) * 180) / Math.PI, 1)}° in heading`],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Mapping with (almost) known poses</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot drives through Lesson 9.5's building with a ${NB}-beam lidar (8 m), five scans a second, at 3× real time. Every scan updates each cell's log-odds at most once. Black = occupied, white = free, grey = unknown.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="r2"></div>
    <div class="btn-row" id="c2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Drop the box in, let the map show it, then take it away: with no clamp it lingers. Set a gyro bias of 0.5°/s: the robot's idea of its pose (the orange path) drifts, and the walls smear and double. That is why SLAM estimates the poses too.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "p hit", min: 0.55, max: 0.99, step: 0.01, value: t2.pocc, decimals: 2, color: RED, onInput: (v) => { t2.pocc = v; } });
  slider(sl, { label: "p free", min: 0.01, max: 0.45, step: 0.01, value: t2.pfree, decimals: 2, color: GREEN, onInput: (v) => { t2.pfree = v; } });
  slider(sl, { label: "bias", min: 0, max: 2, step: 0.1, value: t2.bias, unit: "°/s", decimals: 1, color: ORANGE, onInput: (v) => { t2.bias = v; } });
  segmented(panel.querySelector("#r2"), ["5 cm", "10 cm", "20 cm", "40 cm"], [0.05, 0.1, 0.2, 0.4].indexOf(t2.res), (i) => { t2.res = [0.05, 0.1, 0.2, 0.4][i]; reset2(); });
  segmented(panel.querySelector("#c2"), ["No clamp", "Clamp [−5, 10]", "Clamp [−2, 3.5]"], t2.clampI, (i) => { t2.clampI = i; });
  const b = panel.querySelector("#b2");
  const pb = button(b, t2.play ? "Pause" : "Play", () => { t2.play = 1 - t2.play; pb.textContent = t2.play ? "Pause" : "Play"; }, { primary: true });
  const xb = button(b, t2.extra ? "Remove the box" : "Drop a box in", () => { t2.extra = !t2.extra; xb.textContent = t2.extra ? "Remove the box" : "Drop a box in"; });
  button(b, "Clear the map", () => { t2.seed++; reset2(); });
  stage.handles = [];
  caption.innerHTML = `<b>Occupancy grid</b>: the robot ●, its <span style="color:${RED}">lidar</span>, the <span style="color:${BLUE}">true path</span> and the <span style="color:${ORANGE}">path the map is drawn from</span>; the dashed square is where the box goes.`;
  hint.textContent = "Change the clamp; drop a box in; add a gyro bias";
  reset2();
  let fr = 0;
  startLoop((dt) => {
    const S = t2.st;
    if (t2.play) { S.acc += dt * t2.speed; let n = 0; while (S.acc >= 0.1 && n++ < 8) { S.acc -= 0.1; step2(); } }
    if (fr++ % 10 === 0) refresh2();
    stage.draw();
  });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, OX, OX + EXW, OY, OY + EXH); }
  const S = t2.st, ctx = s.ctx;
  if (S.dirty) {
    const c2 = S.imgCv.getContext("2d"), im = c2.createImageData(S.cols, S.rows);
    for (let i = 0; i < S.rows; i++) for (let j = 0; j < S.cols; j++) {
      const v = Math.round(255 * (1 - pr(S.L[i * S.cols + j]))), o = ((S.rows - 1 - i) * S.cols + j) * 4;
      im.data[o] = im.data[o + 1] = im.data[o + 2] = v; im.data[o + 3] = 255;
    }
    c2.putImageData(im, 0, 0);
    S.dirty = false;
  }
  const [ax, ay] = s.toScreen([OX, OY + EXH]), [bx, by] = s.toScreen([OX + EXW, OY]);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(S.imgCv, ax, ay, bx - ax, by - ay);
  for (const [x0, y0, x1, y1] of BOXES) s.poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], { stroke: BLUE, width: 0.7, alpha: 0.35 });
  const [x0, y0, x1, y1] = EXTRA;
  s.poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], { stroke: t2.extra ? RED : GREY, width: 1.2, dash: [4, 3], fill: t2.extra ? RED : null, alpha: t2.extra ? 0.25 : 0.8 });
  if (S.z) for (let b = 0; b < NB; b += 2) if (S.z[b] < ZMAX) s.line([S.x[0], S.x[1]], [S.x[0] + S.z[b] * Math.cos(S.x[2] + ANG[b]), S.x[1] + S.z[b] * Math.sin(S.x[2] + ANG[b])], { color: RED, width: 0.6, alpha: 0.35 });
  if (S.trail.length > 1) { s.poly(S.trail, { stroke: BLUE, width: 1.3, closed: false }); s.poly(S.otrail, { stroke: ORANGE, width: 1.3, closed: false, dash: [5, 3] }); }
  s.dot([S.x[0], S.x[1]], { r: 6, color: INK });
  s.line([S.x[0], S.x[1]], [S.x[0] + 0.5 * Math.cos(S.x[2]), S.x[1] + 0.5 * Math.sin(S.x[2])], { color: INK, width: 2.5 });
}

// ==========================================================================
// Tab 3: one cell's log-odds

const t3 = { pocc: 0.7, pfree: 0.4, clampI: 2, hist: [0], run: null };
function applyReading(hit) {
  const [cmin, cmax] = CLAMPS[t3.clampI], l = t3.hist[t3.hist.length - 1];
  t3.hist.push(clamp(l + (hit ? lo(t3.pocc) : lo(t3.pfree)), cmin, cmax));
  if (t3.hist.length > 400) t3.hist.shift();
}
function refresh3() {
  const l = t3.hist[t3.hist.length - 1], p = pr(l);
  const H = p > 1e-12 && p < 1 - 1e-12 ? -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p)) : 0;
  const need = l > 0 ? Math.ceil(l / -lo(t3.pfree) + 1e-9) : Math.ceil(-l / lo(t3.pocc) + 1e-9);
  panel.querySelector("#st3").innerHTML = statRows([
    ["log-odds l", num(l, 2), `l_occ = ${num(lo(t3.pocc), 3)}, l_free = ${num(lo(t3.pfree), 3)}`],
    ["probability p", num(p, 4), p > 0.65 ? "occupied" : p < 0.35 ? "free" : "unknown"],
    ["entropy", `${num(H, 3)} bit`, ""],
    ["to change its mind", `${need} readings`, l > 0 ? "misses needed to get back to p < 0.5" : "hits needed to get back to p > 0.5"],
  ]);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>One cell's log-odds</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Each hit adds l_occ, each miss (a beam passing through) adds l_free. The order doesn't matter: it's a sum. Clamping limits how sure the cell can get, and so how long it takes to change its mind.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="c3"></div>
    <div class="btn-row" id="b3"></div>
    <div class="btn-row" id="b3b"></div>
    <div id="st3"></div>
    <p class="note">Play the scenario: free for 60 scans, an obstacle for 60, free again for 60. Without clamping, the cell needs dozens of readings to notice each change. With [−2, 3.5] it follows within a few.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "p hit", min: 0.55, max: 0.99, step: 0.01, value: t3.pocc, decimals: 2, color: RED, onInput: (v) => { t3.pocc = v; refresh3(); } });
  slider(sl, { label: "p free", min: 0.01, max: 0.45, step: 0.01, value: t3.pfree, decimals: 2, color: GREEN, onInput: (v) => { t3.pfree = v; refresh3(); } });
  segmented(panel.querySelector("#c3"), ["No clamp", "Clamp [−5, 10]", "Clamp [−2, 3.5]"], t3.clampI, (i) => { t3.clampI = i; });
  const up = () => { refresh3(); stage.draw(); };
  const b = panel.querySelector("#b3");
  button(b, "Hit", () => { applyReading(true); up(); }, { primary: true });
  button(b, "Miss", () => { applyReading(false); up(); });
  button(b, "10 hits", () => { for (let i = 0; i < 10; i++) applyReading(true); up(); });
  button(b, "10 misses", () => { for (let i = 0; i < 10; i++) applyReading(false); up(); });
  const b2 = panel.querySelector("#b3b");
  button(b2, "Play: free, obstacle, free", () => { t3.hist = [0]; t3.run = { k: 0, acc: 0 }; });
  button(b2, "Reset", () => { t3.hist = [0]; t3.run = null; up(); });
  stage.handles = [];
  caption.innerHTML = `<b>One cell</b>: its <span style="color:${BLUE}">log-odds</span> (top) and <span style="color:${ORANGE}">probability</span> (bottom) after each reading.`;
  hint.textContent = "Click hits and misses, or play the scenario";
  refresh3();
  startLoop((dt) => {
    if (t3.run) {
      t3.run.acc += dt;
      while (t3.run && t3.run.acc > 0.04) {
        t3.run.acc -= 0.04;
        const k = t3.run.k++;
        applyReading(k >= 60 && k < 120);
        if (t3.run.k >= 180) t3.run = null;
      }
      refresh3();
    }
    stage.draw();
  });
}
function draw3(s) {
  const { ctx, w: W, h: Hh } = s, h = t3.hist;
  const L = 56, R = W - 20, T1 = 70, B1 = T1 + (Hh - 120) * 0.55, T2 = B1 + 26, B2 = Hh - 24;
  const n = Math.max(60, h.length - 1), X = (i) => L + (i / n) * (R - L);
  const lmax = Math.max(4, ...h.map(Math.abs)) * 1.1, Y1 = (l) => (T1 + B1) / 2 - (l / lmax) * ((B1 - T1) / 2), Y2 = (p) => B2 - p * (B2 - T2);
  ctx.font = "11px system-ui"; ctx.lineWidth = 1;
  const grid = (y, label) => { ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(R, y); ctx.stroke(); ctx.fillStyle = "#6e7781"; ctx.textAlign = "right"; ctx.fillText(label, L - 5, y + 3); };
  const st = lmax > 40 ? 20 : lmax > 12 ? 5 : 1;
  for (let v = -Math.floor(lmax / st) * st; v <= lmax; v += st) grid(Y1(v), String(v));
  for (const p of [0, 0.35, 0.5, 0.65, 1]) grid(Y2(p), String(p));
  const [cmin, cmax] = CLAMPS[t3.clampI];
  ctx.setLineDash([5, 4]); ctx.strokeStyle = RED;
  for (const c of [cmin, cmax]) if (Math.abs(c) < lmax) { ctx.beginPath(); ctx.moveTo(L, Y1(c)); ctx.lineTo(R, Y1(c)); ctx.stroke(); }
  ctx.setLineDash([]);
  if (h.length > 1 && (t3.run || h.length >= 120)) {
    ctx.fillStyle = "rgba(209,36,47,.08)";
    const a = X(60), b2 = X(Math.min(120, h.length - 1));
    if (h.length > 61) ctx.fillRect(a, T1, b2 - a, B2 - T1);
  }
  ctx.lineWidth = 2; ctx.strokeStyle = BLUE; ctx.beginPath(); h.forEach((l, i) => (i ? ctx.lineTo(X(i), Y1(l)) : ctx.moveTo(X(i), Y1(l)))); ctx.stroke();
  ctx.strokeStyle = ORANGE; ctx.beginPath(); h.forEach((l, i) => (i ? ctx.lineTo(X(i), Y2(pr(l))) : ctx.moveTo(X(i), Y2(pr(l))))); ctx.stroke();
  ctx.fillStyle = "#6e7781"; ctx.textAlign = "left";
  ctx.fillText("log-odds l (red dashed: the clamp)", L, T1 - 8);
  ctx.fillText("probability p", L, T2 - 6);
  ctx.textAlign = "center"; ctx.fillText("readings", (L + R) / 2, Hh - 6);
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Beam", "Mapping", "Log-odds"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#mapping": 1, "#log-odds": 2 }[location.hash] ?? 0);
reportHeight();
