// ICP Lab: Lesson 10.2
//   Tab 1  "Step"      two scans; drag the starting guess, then run ICP one iteration at a time (pairs drawn),
//                      point-to-point or point-to-plane, with trimming and an optional person in the new scan
//   Tab 2  "Basin"     ICP from a grid of starting offsets: green where it converges, red where it doesn't
//   Tab 3  "Corridor"  a corridor, a corridor with a doorway, and a room: the error as the scan slides along x,
//                      the alignment Hessian's eigenvalues, and the motion ICP finds

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 50, center: [0, 0], minScale: 2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };
const DEG = Math.PI / 180;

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
  return g;
}
function rect(s, [x0, y0, x1, y1], opt) { s.poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], opt); }

// ------------------------------------------------------------------ SE(2), scans, ICP
const tf = (p, [x, y, th]) => { const c = Math.cos(th), s = Math.sin(th); return [c * p[0] - s * p[1] + x, s * p[0] + c * p[1] + y]; };
const tfAll = (P, T) => P.map((p) => tf(p, T));
function compose(a, b) { const c = Math.cos(a[2]), s = Math.sin(a[2]); return [a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])]; }
function inverse([x, y, th]) { const c = Math.cos(th), s = Math.sin(th); return [-(c * x + s * y), s * x - c * y, -th]; }
const poseErr = (a, b) => [Math.hypot(a[0] - b[0], a[1] - b[1]), Math.abs(wrap(a[2] - b[2]))];

const NB = 120, ZMAX = 8;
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
/** A scan in the robot's frame (no-return beams dropped). */
function scan(pose, boxes, g, sigma = 0.02) {
  const P = [];
  for (let b = 0; b < NB; b++) {
    const a = -Math.PI + (2 * Math.PI * b) / NB, r = cast(pose[0], pose[1], pose[2] + a, boxes);
    if (r < ZMAX) { const rr = r + sigma * g(); P.push([rr * Math.cos(a), rr * Math.sin(a)]); }
  }
  return P;
}
function nearest(p, Q) {
  let bi = 0, bd = Infinity;
  for (let j = 0; j < Q.length; j++) { const dx = p[0] - Q[j][0], dy = p[1] - Q[j][1], d = dx * dx + dy * dy; if (d < bd) { bd = d; bi = j; } }
  return [bi, Math.sqrt(bd)];
}
function normals(Q, k = 5) {
  return Q.map((q) => {
    const ds = Q.map((r, j) => [(r[0] - q[0]) ** 2 + (r[1] - q[1]) ** 2, j]).sort((a, b) => a[0] - b[0]).slice(0, k);
    let mx = 0, my = 0;
    for (const [, j] of ds) { mx += Q[j][0]; my += Q[j][1]; }
    mx /= k; my /= k;
    let a = 0, b = 0, c = 0;
    for (const [, j] of ds) { const dx = Q[j][0] - mx, dy = Q[j][1] - my; a += dx * dx; b += dx * dy; c += dy * dy; }
    const phi = 0.5 * Math.atan2(2 * b, a - c);
    return [-Math.sin(phi), Math.cos(phi)];
  });
}
function solve3(A, b) {
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 3; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k]; }
  }
  return [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
}
/** One ICP iteration. Returns { pose, pairs: [[p, q, kept]], rms, inc }. */
function icpStep(src, dst, Nd, pose, method, keep) {
  const P = tfAll(src, pose);
  const nn = P.map((p) => nearest(p, dst));
  const order = nn.map((x, i) => [x[1], i]).sort((a, b) => a[0] - b[0]);
  const nk = Math.max(6, Math.floor(keep * P.length));
  const kept = new Uint8Array(P.length);
  for (let i = 0; i < Math.min(nk, P.length); i++) kept[order[i][1]] = 1;
  let inc, rms = 0, n = 0;
  if (method === 0) {
    let ax = 0, ay = 0, bx = 0, by = 0;
    for (let i = 0; i < P.length; i++) if (kept[i]) { const q = dst[nn[i][0]]; ax += P[i][0]; ay += P[i][1]; bx += q[0]; by += q[1]; n++; }
    ax /= n; ay /= n; bx /= n; by /= n;
    let sc = 0, ss = 0;
    for (let i = 0; i < P.length; i++) if (kept[i]) {
      const q = dst[nn[i][0]], u = P[i][0] - ax, v = P[i][1] - ay, w = q[0] - bx, z = q[1] - by;
      sc += u * w + v * z; ss += u * z - v * w; rms += nn[i][1] ** 2;
    }
    const th = Math.atan2(ss, sc), c = Math.cos(th), s = Math.sin(th);
    inc = [bx - (c * ax - s * ay), by - (s * ax + c * ay), th];
  } else {
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], g = [0, 0, 0];
    for (let i = 0; i < P.length; i++) if (kept[i]) {
      const j = nn[i][0], q = dst[j], nv = Nd[j], p = P[i];
      const r = nv[0] * (p[0] - q[0]) + nv[1] * (p[1] - q[1]);
      const J = [nv[0], nv[1], -nv[0] * p[1] + nv[1] * p[0]];
      for (let a = 0; a < 3; a++) { g[a] -= J[a] * r; for (let b = 0; b < 3; b++) A[a][b] += J[a] * J[b]; }
      rms += r * r; n++;
    }
    for (let a = 0; a < 3; a++) A[a][a] += 1e-9;
    inc = solve3(A, g);
  }
  return { pose: compose(inc, pose), pairs: P.map((p, i) => [p, dst[nn[i][0]], kept[i]]), rms: Math.sqrt(rms / Math.max(n, 1)), inc };
}
function runIcp(src, dst, Nd, init, method, keep, maxIt = 60) {
  let pose = init.slice(), prev2 = null, prev = pose, it = 0;
  for (; it < maxIt; it++) {
    const r = icpStep(src, dst, Nd, pose, method, keep);
    prev2 = prev; prev = pose; pose = r.pose;
    if (Math.hypot(r.inc[0], r.inc[1]) < 1e-4 && Math.abs(r.inc[2]) < 1e-4) break;
    if (it > 1) { const [a, b] = poseErr(pose, prev2); if (a < 1e-4 && b < 1e-4) break; }
  }
  return [pose, it + 1];
}

// ------------------------------------------------------------------ the building from Lesson 10.1
const MW = 14, MH = 9;
const BOXES = [[0, 0, MW, 0.2], [0, MH - 0.2, MW, MH], [0, 0, 0.2, MH], [MW - 0.2, 0, MW, MH], [6, 0, 6.2, 3.5], [6, 5.5, 6.2, MH], [9, 5, MW, 5.2],
  [1.5, 6, 3, 7.5], [3.5, 1, 4.2, 2.2], [10, 1.5, 11, 2.5], [12, 6.5, 13.2, 7], [8, 7, 8.4, 7.4], [9.6, 3.4, 9.7, 3.5]];
const POSE_A = [2.6, 3.6, 0.35];
const POSE_B = compose(POSE_A, [0.55, 0.1, 25 * DEG]);
const REL = compose(inverse(POSE_A), POSE_B);
const PERSON_AT = compose(POSE_B, [1.1, -0.2, 0]);
const BOXES_A = BOXES.map(([x0, y0, x1, y1]) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map((p) => tf(p, inverse(POSE_A))));
function makePair(person, seed) {
  const g = gauss(seed);
  const dst = scan(POSE_A, BOXES, g);
  const boxesB = person ? [...BOXES, [PERSON_AT[0] - 0.2, PERSON_AT[1] - 0.2, PERSON_AT[0] + 0.2, PERSON_AT[1] + 0.2]] : BOXES;
  const src = scan(POSE_B, boxesB, g);
  return { dst, src, Nd: normals(dst) };
}
function drawFrameA(s) {
  for (const poly of BOXES_A) s.poly(poly, { fill: "#e4e7eb", stroke: "#e4e7eb", width: 0.5 });
}
function drawRobot(s, pose, color, r = 7) {
  s.dot([pose[0], pose[1]], { r, color });
  s.line([pose[0], pose[1]], [pose[0] + 0.45 * Math.cos(pose[2]), pose[1] + 0.45 * Math.sin(pose[2])], { color, width: 2.5 });
}

// ==========================================================================
// Tab 1: step through ICP

const t1 = { method: 1, keep: 0.9, person: false, seed: 3, pair: null, pose: [0, 0, 0], it: 0, rms: NaN, pairs: null, run: false, acc: 0, fit: true };
function reset1(keepPose = false) {
  t1.pair = makePair(t1.person, t1.seed);
  if (!keepPose) t1.pose = [0, 0, 0];
  t1.it = 0; t1.rms = NaN; t1.pairs = null; t1.run = false;
}
function step1() {
  const r = icpStep(t1.pair.src, t1.pair.dst, t1.pair.Nd, t1.pose, t1.method, t1.keep);
  t1.pose = r.pose; t1.pairs = r.pairs; t1.rms = r.rms; t1.it++;
  if (Math.hypot(r.inc[0], r.inc[1]) < 1e-4 && Math.abs(r.inc[2]) < 1e-4) t1.run = false;
  if (t1.it >= 80) t1.run = false;
}
function refresh1() {
  const [et, er] = poseErr(t1.pose, REL);
  const good = et < 0.05 && er < DEG;
  panel.querySelector("#st1").innerHTML = statRows([
    ["iteration", `${t1.it}`, t1.run ? "running" : ""],
    ["translation error", `<span style="color:${good ? GREEN : RED}">${num(100 * et, 1)} cm</span>`, `the robot moved ${num(Math.hypot(REL[0], REL[1]), 2)} m`],
    ["rotation error", `<span style="color:${good ? GREEN : RED}">${num(er / DEG, 2)}°</span>`, `and turned ${num(REL[2] / DEG, 0)}°`],
    ["rms of kept pairs", Number.isFinite(t1.rms) ? `${num(100 * t1.rms, 1)} cm` : "–", t1.method ? "distance along the normal" : "point-to-point distance"],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>ICP, one iteration at a time</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Black: the previous scan, in its robot's frame. Red: the new scan, moved by the current estimate (drag the red robot, or its rotation knob). Each step pairs every red point with its nearest black point, drops the worst pairs, and solves for the motion.</p>
    <div class="btn-row" id="m1"></div>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div class="btn-row" id="b1b"></div>
    <div id="st1"></div>
    <p class="note">From "no motion", point-to-plane lands in about 10 steps; point-to-point crawls along the walls. Add the person and set keep to 100 %: its pairs drag the answer off. Drag the guess far away to find where ICP locks onto the wrong walls.</p>`;
  segmented(panel.querySelector("#m1"), ["Point-to-point", "Point-to-plane"], t1.method, (i) => { t1.method = i; });
  slider(panel.querySelector("#sl1"), { label: "keep", min: 0.5, max: 1, step: 0.05, value: t1.keep, decimals: 2, color: RED, onInput: (v) => { t1.keep = v; } });
  const b = panel.querySelector("#b1");
  button(b, "One iteration", () => { t1.run = false; step1(); refresh1(); stage.draw(); }, { primary: true });
  const rb = button(b, "Run", () => { t1.run = !t1.run; });
  button(b, "Reset to no motion", () => { t1.pose = [0, 0, 0]; t1.it = 0; t1.pairs = null; t1.rms = NaN; t1.run = false; refresh1(); stage.draw(); });
  const b2 = panel.querySelector("#b1b");
  const pb = button(b2, t1.person ? "Remove the person" : "Add a person", () => { t1.person = !t1.person; pb.textContent = t1.person ? "Remove the person" : "Add a person"; reset1(true); refresh1(); stage.draw(); });
  button(b2, "New noise", () => { t1.seed++; reset1(true); refresh1(); stage.draw(); });
  stage.handles = [];
  stage.addHandle({ get: () => [t1.pose[0], t1.pose[1]], set: (p) => { t1.pose = [p[0], p[1], t1.pose[2]]; t1.it = 0; t1.pairs = null; refresh1(); }, color: RED, radius: 9 });
  stage.addHandle({ get: () => [t1.pose[0] + 1.2 * Math.cos(t1.pose[2]), t1.pose[1] + 1.2 * Math.sin(t1.pose[2])], set: (p) => { t1.pose = [t1.pose[0], t1.pose[1], Math.atan2(p[1] - t1.pose[1], p[0] - t1.pose[0])]; t1.it = 0; t1.pairs = null; refresh1(); }, color: ORANGE, radius: 7 });
  caption.innerHTML = `<b>Scan matching</b>: the <b>previous scan</b>, the <span style="color:${RED}">new scan moved by the estimate</span>, its pairs (grey, <span style="color:${ORANGE}">dropped</span>) and the <span style="color:${GREEN}">true motion</span>.`;
  hint.textContent = "Drag the red robot or its orange knob; then One iteration, or Run";
  if (!t1.pair) reset1();
  refresh1();
  startLoop((dt) => {
    if (t1.run) { t1.acc += dt; if (t1.acc > 0.18) { t1.acc = 0; step1(); refresh1(); } }
    rb.textContent = t1.run ? "Pause" : "Run";
    stage.draw();
  });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -3.6, 6.2, -4.8, 5.2); }
  drawFrameA(s);
  if (t1.person) {
    const c = tf([PERSON_AT[0], PERSON_AT[1]], inverse(POSE_A));
    s.dot(c, { r: 0.2 * s.scale, color: ORANGE, alpha: 0.25 });
  }
  if (t1.pairs) for (const [p, q, k] of t1.pairs) s.line(p, q, { color: k ? GREY : ORANGE, width: k ? 0.8 : 1.2 });
  for (const q of t1.pair.dst) s.dot(q, { r: 2.4, color: INK });
  for (const p of tfAll(t1.pair.src, t1.pose)) s.dot(p, { r: 2.4, color: RED });
  drawRobot(s, [0, 0, 0], INK, 6);
  const tr = REL;
  s.dot([tr[0], tr[1]], { r: 9, color: GREEN, alpha: 0.35 });
  s.line([tr[0], tr[1]], [tr[0] + 1.2 * Math.cos(tr[2]), tr[1] + 1.2 * Math.sin(tr[2])], { color: GREEN, width: 1.5, dash: [4, 3] });
  drawRobot(s, t1.pose, RED, 5);
  s.line([t1.pose[0], t1.pose[1]], [t1.pose[0] + 1.2 * Math.cos(t1.pose[2]), t1.pose[1] + 1.2 * Math.sin(t1.pose[2])], { color: ORANGE, width: 1, dash: [3, 3] });
}

// ==========================================================================
// Tab 2: the basin of convergence

const G2 = 25, SPAN2 = 2.4;
const t2 = { method: 1, th0: 15, pair: null, cells: null, next: 0, fit: true };
function reset2() {
  t2.pair = t2.pair || makePair(false, 3);
  t2.cells = new Array(G2 * G2).fill(null);
  t2.next = 0;
}
function refresh2() {
  const done = t2.cells.filter((c) => c).length, ok = t2.cells.filter((c) => c && c.ok).length;
  const its = t2.cells.filter((c) => c && c.ok).map((c) => c.it).sort((a, b) => a - b);
  panel.querySelector("#st2").innerHTML = statRows([
    ["starts tried", `${done} / ${G2 * G2}`, `offsets up to ±${SPAN2} m, rotation ${t2.th0 > 0 ? "+" : ""}${t2.th0}°`],
    ["converged", done ? `<b>${num((100 * ok) / done, 0)} %</b>` : "–", "within 5 cm and 1° of the truth"],
    ["median iterations", its.length ? `${its[its.length >> 1]}` : "–", "of the successful runs"],
  ]);
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>How wrong can the starting guess be?</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">ICP is started from every point of a grid of translation offsets around the true motion (the green robot), all with the same rotation error. A square turns green if ICP ends within 5 cm and 1° of the truth, red if not; darker green took more iterations.</p>
    <div class="btn-row" id="m2"></div>
    <div id="sl2"></div>
    <div id="st2"></div>
    <p class="note">The basin is wide in this room: corners and boxes pin the scan down. It is not round: in some directions a wrong wall is close by. Raise the rotation error: point-to-plane's basin collapses sooner than point-to-point's (its step assumes a small rotation), though when it converges it needs a quarter of the iterations.</p>`;
  segmented(panel.querySelector("#m2"), ["Point-to-point", "Point-to-plane"], t2.method, (i) => { t2.method = i; reset2(); });
  slider(panel.querySelector("#sl2"), { label: "rotation", min: -45, max: 45, step: 5, value: t2.th0, unit: "°", decimals: 0, color: ORANGE, onInput: (v) => { t2.th0 = v; reset2(); } });
  stage.handles = [];
  caption.innerHTML = `<b>Basin of convergence</b>: each square is a starting guess; <span style="color:${GREEN}">converged</span> or <span style="color:${RED}">stuck</span>. The <span style="color:${GREEN}">green robot</span> is the true motion.`;
  hint.textContent = "Change the rotation error or the method";
  reset2();
  refresh2();
  let fr = 0;
  startLoop(() => {
    const t0 = performance.now();
    while (t2.next < G2 * G2 && performance.now() - t0 < 25) {
      const k = t2.next++, i = Math.floor(k / G2), j = k % G2;
      const dx = -SPAN2 + (2 * SPAN2 * j) / (G2 - 1), dy = -SPAN2 + (2 * SPAN2 * i) / (G2 - 1);
      const init = [REL[0] + dx, REL[1] + dy, REL[2] + t2.th0 * DEG];
      const [pose, it] = runIcp(t2.pair.src, t2.pair.dst, t2.pair.Nd, init, t2.method, 0.9, 60);
      const [et, er] = poseErr(pose, REL);
      t2.cells[k] = { ok: et < 0.05 && er < DEG, it };
    }
    if (fr++ % 6 === 0) refresh2();
    stage.draw();
  });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -3.6, 6.2, -4.8, 5.2); }
  drawFrameA(s);
  const h = SPAN2 / (G2 - 1);
  t2.cells.forEach((c, k) => {
    if (!c) return;
    const i = Math.floor(k / G2), j = k % G2, x = REL[0] - SPAN2 + 2 * h * j, y = REL[1] - SPAN2 + 2 * h * i;
    const a = c.ok ? clamp(0.25 + c.it / 60, 0.25, 0.85) : 0.45;
    rect(s, [x - h, y - h, x + h, y + h], { fill: c.ok ? GREEN : RED, stroke: c.ok ? GREEN : RED, alpha: a, width: 0.3 });
  });
  for (const q of t2.pair.dst) s.dot(q, { r: 2.2, color: INK });
  drawRobot(s, [0, 0, 0], INK, 6);
  drawRobot(s, REL, GREEN, 6);
  s.line([REL[0], REL[1]], [REL[0] + 0.8 * Math.cos(REL[2] + t2.th0 * DEG), REL[1] + 0.8 * Math.sin(REL[2] + t2.th0 * DEG)], { color: ORANGE, width: 2, dash: [4, 3] });
}

// ==========================================================================
// Tab 3: degeneracy

const CORR = [[-15, -1.2, 15, -1.0], [-15, 1.0, 15, 1.2]];
const SCENES = [
  { name: "Corridor", boxes: CORR, p0: [0, 0, 0], view: [-4, 5, -2.6, 3.0] },
  { name: "Corridor + doorway", boxes: [CORR[0], [-15, 1.0, 0.5, 1.2], [1.5, 1.0, 15, 1.2], [0.5, 1.0, 0.6, 2.0], [1.4, 1.0, 1.5, 2.0], [0.5, 2.0, 1.5, 2.1]], p0: [0, 0, 0], view: [-4, 5, -2.6, 3.0] },
  { name: "Room", boxes: BOXES, p0: [3, 4, 0], view: [-0.5, 6.7, 0, 9] },
];
const t3 = { scene: 0, move: 0.5, res: null, fit: true };
function compute3() {
  const sc = SCENES[t3.scene], g = gauss(11 + t3.scene);
  const p1 = [sc.p0[0] + t3.move, sc.p0[1], sc.p0[2]];
  const dst = scan(sc.p0, sc.boxes, g), src = scan(p1, sc.boxes, g), Nd = normals(dst);
  // alignment Hessian
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  dst.forEach((p, i) => { const n = Nd[i], J = [n[0], n[1], -n[0] * p[1] + n[1] * p[0]]; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) A[a][b] += J[a] * J[b]; });
  const eig = jacobiEig(A);
  // error along x: point-to-plane rms (trimmed 90 %) with the new scan placed at a slide s
  const curve = [];
  for (let k = 0; k <= 60; k++) {
    const sx = -0.5 + (2 * k) / 60;
    const P = tfAll(src, [sx, 0, 0]);
    const r = P.map((p) => { const [j] = nearest(p, dst), q = dst[j], n = Nd[j]; return Math.abs(n[0] * (p[0] - q[0]) + n[1] * (p[1] - q[1])); }).sort((a, b) => a - b);
    const m = Math.floor(0.9 * r.length);
    curve.push([sx, Math.sqrt(r.slice(0, m).reduce((a, b) => a + b * b, 0) / m)]);
  }
  const found = [0, 1].map((m) => runIcp(src, dst, Nd, [0, 0, 0], m, 0.9, 80)[0]);
  t3.res = { dst, src, Nd, eig, curve, found, p1 };
}
function jacobiEig(S) {
  const A = S.map((r) => r.slice()), V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 30; sweep++) for (let p = 0; p < 2; p++) for (let q = p + 1; q < 3; q++) {
    if (Math.abs(A[p][q]) < 1e-12) continue;
    const th = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]), c = Math.cos(th), s = Math.sin(th);
    for (let k = 0; k < 3; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
    for (let k = 0; k < 3; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
    for (let k = 0; k < 3; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
  }
  return [0, 1, 2].map((i) => ({ w: A[i][i], v: [V[0][i], V[1][i], V[2][i]] })).sort((a, b) => a.w - b.w);
}
function refresh3() {
  const r = t3.res, w = r.eig, v = w[0].v;
  const dir = Math.abs(v[2]) > 0.7 ? "mostly rotation" : `mostly ${Math.abs(v[0]) > Math.abs(v[1]) ? "x (along the corridor)" : "y"}`;
  const ok = (f) => Math.abs(f[0] - t3.move) < 0.05 && Math.abs(f[1]) < 0.05;
  panel.querySelector("#st3").innerHTML = statRows([
    ["eigenvalues of JᵀJ", `${num(w[0].w, 1)}, ${num(w[1].w, 0)}, ${num(w[2].w, 0)}`, `smallest / largest = ${w[0].w / w[2].w < 0.01 ? (w[0].w / w[2].w).toExponential(1) : num(w[0].w / w[2].w, 3)}`],
    ["weakest direction", dir, `(${v.map((x) => num(Math.abs(x), 2)).join(", ")})`],
    ["point-to-point finds", `<span style="color:${ok(r.found[0]) ? GREEN : RED}">x = ${num(r.found[0][0], 2)} m</span>`, `true motion ${num(t3.move, 2)} m`],
    ["point-to-plane finds", `<span style="color:${ok(r.found[1]) ? GREEN : RED}">x = ${num(r.found[1][0], 2)} m</span>`, "both start from \"no motion\""],
  ]);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>When the scan can't tell</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot moves along x between two scans. The inset plots the matching error as the new scan slides along x: a sharp dip means the scans pin that motion down; a flat floor means they can't. The alignment Hessian JᵀJ says the same thing with one number.</p>
    <div class="btn-row" id="m3"></div>
    <div id="sl3"></div>
    <div id="st3"></div>
    <p class="note">In the bare corridor the curve is flat and ICP reports no motion, confidently. One doorway gives point-to-plane a dip to find; point-to-point is still outvoted by the walls. A real robot checks the smallest eigenvalue and trusts its wheels along that direction.</p>`;
  segmented(panel.querySelector("#m3"), SCENES.map((s) => s.name), t3.scene, (i) => { t3.scene = i; t3.fit = true; compute3(); refresh3(); stage.draw(); });
  slider(panel.querySelector("#sl3"), { label: "motion", min: 0, max: 1, step: 0.05, value: t3.move, unit: " m", decimals: 2, color: BLUE, onInput: (v) => { t3.move = v; compute3(); refresh3(); stage.draw(); } });
  stage.handles = [];
  caption.innerHTML = `<b>Degeneracy</b>: the first pose ● and its scan, the second pose and its scan (<span style="color:${RED}">red</span>), and where <span style="color:${BLUE}">point-to-plane ICP</span> puts it.`;
  hint.textContent = "Switch the scene; change the motion";
  compute3();
  refresh3();
}
function draw3(s) {
  const sc = SCENES[t3.scene], r = t3.res;
  if (t3.fit && s.w > 50) { t3.fit = false; const [a, b, c, d] = sc.view; fitView(s, a, b, c - (d - c) * 0.55, d, 0.95); }
  for (const bx of sc.boxes) rect(s, bx, { fill: "#e4e7eb", stroke: "#cfd4da", width: 0.5 });
  const p0 = sc.p0;
  for (const q of tfAll(r.dst, p0)) s.dot(q, { r: 2.2, color: INK });
  for (const q of tfAll(r.src, r.p1)) s.dot(q, { r: 2.2, color: RED, alpha: 0.7 });
  drawRobot(s, p0, INK, 6);
  drawRobot(s, r.p1, RED, 5);
  const est = compose(p0, r.found[1]);
  s.dot([est[0], est[1]], { r: 10, color: BLUE, alpha: 0.3 });
  // inset: error vs slide
  const { ctx, w: W, h: Hh } = s;
  const L = 60, R = W - 24, B = Hh - 30, T = B - Math.min(170, Hh * 0.3);
  ctx.fillStyle = "rgba(255,255,255,.92)"; ctx.fillRect(L - 50, T - 22, R - L + 64, B - T + 48);
  const ymax = Math.max(0.05, ...r.curve.map((c) => c[1])) * 1.1;
  const X = (x) => L + ((x + 0.5) / 2) * (R - L), Y = (y) => B - (y / ymax) * (B - T);
  ctx.strokeStyle = "#e2e5ea"; ctx.lineWidth = 1; ctx.font = "11px system-ui"; ctx.fillStyle = "#6e7781";
  for (let x = -0.5; x <= 1.5001; x += 0.5) { ctx.beginPath(); ctx.moveTo(X(x), T); ctx.lineTo(X(x), B); ctx.stroke(); ctx.textAlign = "center"; ctx.fillText(`${num(x, 1)}`, X(x), B + 13); }
  ctx.textAlign = "right"; ctx.fillText(`${num(100 * ymax, 0)} cm`, L - 5, T + 4); ctx.fillText("0", L - 5, B + 3);
  ctx.strokeStyle = GREEN; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(X(t3.move), T); ctx.lineTo(X(t3.move), B); ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.beginPath(); r.curve.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)))); ctx.stroke();
  ctx.fillStyle = "#6e7781"; ctx.textAlign = "left"; ctx.fillText("matching error (rms along the normals) vs the motion assumed along x (m); dashed: the truth", L - 44, T - 8);
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Step", "Basin", "Corridor"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#basin": 1, "#corridor": 2 }[location.hash] ?? 0);
reportHeight();
