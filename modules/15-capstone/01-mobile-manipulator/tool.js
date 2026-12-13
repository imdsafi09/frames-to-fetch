// Mission Lab: Lesson 15.1 (the capstone)
//   Tab 1  "Mission"  the whole mission live: explore and map, spot the object, dock, fetch, look again, reach
//   Tab 2  "Reach"    where the base stands, the arm's inverse kinematics, and the error budget
//   Tab 3  "Tree"     the transform tree: pick two frames, see the chain and the transform it multiplies out to

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#8250df", INK = "#1b1f24", GREY = "#9aa2ad";
let tab = 0;
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}
const stats = (rows) => `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
let gen = 0;
function startLoop(fn) { const my = ++gen; let last = performance.now(); const frame = (t) => { if (my !== gen) return; const dt = Math.max(0, Math.min(0.1, (t - last) / 1000)); last = t; if (fn(dt) === false) { gen++; stage.draw(); return; } stage.draw(); requestAnimationFrame(frame); }; requestAnimationFrame(frame); }
function stopLoop() { gen++; }
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const deg = (r) => (r * 180) / Math.PI, rad = (d) => (d * Math.PI) / 180;

// ==========================================================================
// 4 x 4 transforms

function poseM(x, y, z, roll, pitch, yaw) {
  const cr = Math.cos(roll), sr = Math.sin(roll), cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
  return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, x], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, y], [-sp, cp * sr, cp * cr, z], [0, 0, 0, 1]];
}
const mul = (A, B) => A.map((r) => [0, 1, 2, 3].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j] + r[3] * B[3][j]));
function inv(T) { const R = [[T[0][0], T[1][0], T[2][0]], [T[0][1], T[1][1], T[2][1]], [T[0][2], T[1][2], T[2][2]]]; const t = R.map((r) => -(r[0] * T[0][3] + r[1] * T[1][3] + r[2] * T[2][3])); return [[...R[0], t[0]], [...R[1], t[1]], [...R[2], t[2]], [0, 0, 0, 1]]; }
const apply = (T, p) => [0, 1, 2].map((i) => T[i][0] * p[0] + T[i][1] * p[1] + T[i][2] * p[2] + T[i][3]);
const baseM = (p) => poseM(p[0], p[1], 0, 0, 0, p[2]);
const R_LINK_OPT = [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]];
const CAM_PITCH = rad(25), K = { f: 500, cx: 320, cy: 240, w: 640, h: 480 };
const Tbc = (pitch = CAM_PITCH) => mul(poseM(-0.05, 0, 1.0, 0, pitch, 0), R_LINK_OPT);
const ARM = [0.15, 0, 0.4], L1 = 0.35, L2 = 0.35, Q_STOW = [0, 1.3, -2.4];
function armIK(p) {
  const q1 = Math.atan2(p[1], p[0]), r = Math.hypot(p[0], p[1]), z = p[2];
  const c3 = (r * r + z * z - L1 * L1 - L2 * L2) / (2 * L1 * L2);
  if (Math.abs(c3) > 1) return null;
  const q3 = -Math.acos(c3);
  return [q1, Math.atan2(z, r) - Math.atan2(L2 * Math.sin(q3), L1 + L2 * Math.cos(q3)), q3];
}
function armFK(q) { const r = L1 * Math.cos(q[1]) + L2 * Math.cos(q[1] + q[2]), z = L1 * Math.sin(q[1]) + L2 * Math.sin(q[1] + q[2]); return [r * Math.cos(q[0]), r * Math.sin(q[0]), z]; }
const quintic = (q0, q1, T, t) => { const s = Math.min(1, Math.max(0, t / T)), b = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5; return q0.map((a, i) => a + (q1[i] - a) * b); };

// ==========================================================================
// The flat

const W_M = 8, H_M = 6, RES = 0.05, GW = 160, GH = 120, PRES = 0.1, PW = 80, PH = 60, DT = 0.1;
const BOXES = [[0.6, 4.8, 2.0, 5.5], [0.4, 0.4, 1.6, 1.0], [2.6, 2.4, 3.1, 2.9], [6.0, 2.6, 6.7, 3.4], [6.9, 0.3, 7.7, 0.9], [5.0, 5.2, 6.5, 5.7]];
const TABLE_H = 0.6, OBJECT = [6.1, 3.05, 0.65], DOCK = [1.0, 3.0, 0.0], DOORS = { lower: [1.0, 2.0], upper: [4.0, 5.0] };
const R_ROBOT = 0.2, INFLATE = 0.35, STANDOFF = 0.55, TRUE_R = [0.0502, 0.05], TRUE_B = 0.303, WR = 0.05, WB = 0.3;
const boxSegs = (b) => [[b[0], b[1], b[2], b[1]], [b[2], b[1], b[2], b[3]], [b[2], b[3], b[0], b[3]], [b[0], b[3], b[0], b[1]]];
function makeWorld(extra = []) {
  const S = [[0, 0, W_M, 0], [W_M, 0, W_M, H_M], [W_M, H_M, 0, H_M], [0, H_M, 0, 0], [4, 0, 4, 1], [4, 2, 4, 4], [4, 5, 4, H_M]];
  BOXES.forEach((b) => S.push(...boxSegs(b)));
  const tableIdx = new Set([7 + 12, 7 + 13, 7 + 14, 7 + 15]);
  extra.forEach((b) => S.push(...boxSegs(b)));
  return { S, tableIdx, extra };
}
function raycast(w, ox, oy, a) {
  const dx = Math.cos(a), dy = Math.sin(a);
  let best = Infinity;
  for (const [x0, y0, x1, y1] of w.S) {
    const ex = x1 - x0, ey = y1 - y0, den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-12) continue;
    const ax = x0 - ox, ay = y0 - oy, t = (ax * ey - ay * ex) / den, u = (ax * dy - ay * dx) / den;
    if (t > 1e-9 && u >= 0 && u <= 1 && t < best) best = t;
  }
  return best;
}
function segDist(w, x, y) {
  let m = Infinity;
  for (const [x0, y0, x1, y1] of w.S) { const ex = x1 - x0, ey = y1 - y0, t = Math.min(1, Math.max(0, ((x - x0) * ex + (y - y0) * ey) / (ex * ex + ey * ey))); m = Math.min(m, Math.hypot(x0 + t * ex - x, y0 + t * ey - y)); }
  return m;
}
function lineOfSight(w, p, q, ignore) {
  const dx = q[0] - p[0], dy = q[1] - p[1];
  for (let k = 0; k < w.S.length; k++) {
    if (ignore.has(k)) continue;
    const [x0, y0, x1, y1] = w.S[k], ex = x1 - x0, ey = y1 - y0, den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-12) continue;
    const ax = x0 - p[0], ay = y0 - p[1], t = (ax * ey - ay * ex) / den, u = (ax * dy - ay * dx) / den;
    if (t > 0 && t < 1 && u >= 0 && u <= 1) return false;
  }
  return true;
}

// ==========================================================================
// Mapping and scan matching

const markFree = new Int32Array(GW * GH), markOcc = new Int32Array(GW * GH);
let scanId = 0;
function integrateScan(L, sx, sy, ends, hit) {
  scanId++;
  const occ = [], free = [];
  for (let b = 0; b < ends.length; b++) {
    const [ex, ey] = ends[b];
    const ei = Math.floor(ex / RES), ej = Math.floor(ey / RES);
    if (hit[b] && ei >= 0 && ei < GW && ej >= 0 && ej < GH) { const c = ej * GW + ei; if (markOcc[c] !== scanId) { markOcc[c] = scanId; occ.push(c); } }
    const len = Math.hypot(ex - sx, ey - sy), n = Math.ceil(len / (RES / 2));
    for (let k = 0; k < n; k++) {
      const f = (k * RES) / 2 / len, i = Math.floor((sx + (ex - sx) * f) / RES), j = Math.floor((sy + (ey - sy) * f) / RES);
      if (i === ei && j === ej) continue;
      if (i < 0 || i >= GW || j < 0 || j >= GH) continue;
      const c = j * GW + i;
      if (markFree[c] !== scanId) { markFree[c] = scanId; free.push(c); }
    }
  }
  for (const c of free) if (markOcc[c] !== scanId) L[c] = Math.max(-4, L[c] - 0.4);
  for (const c of occ) L[c] = Math.min(4, L[c] + 0.85);
}
const OFF1 = [], OFF2 = [];
for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) { const d = a * a + b * b; if (d > 0 && d <= 1) OFF1.push([a, b]); else if (d > 1 && d <= 4) OFF2.push([a, b]); }
const field = new Float32Array(GW * GH);
function likelihoodField(L) {
  field.fill(0);
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
    if (L[j * GW + i] <= 0.6) continue;
    field[j * GW + i] = 1;
    for (const [a, b] of OFF1) { const ii = i + a, jj = j + b; if (ii >= 0 && ii < GW && jj >= 0 && jj < GH && field[jj * GW + ii] < 0.6) field[jj * GW + ii] = 0.6; }
    for (const [a, b] of OFF2) { const ii = i + a, jj = j + b; if (ii >= 0 && ii < GW && jj >= 0 && jj < GH && field[jj * GW + ii] < 0.25) field[jj * GW + ii] = 0.25; }
  }
  return field;
}
function correlativeMatch(F, pose, pts) {
  let best = pose, bs = -1;
  for (let c = -4; c <= 4; c++) {
    const th = pose[2] + rad(0.5) * c, co = Math.cos(th), si = Math.sin(th);
    const rx = pts.map((p) => co * p[0] - si * p[1]), ry = pts.map((p) => si * p[0] + co * p[1]);
    for (let a = -4; a <= 4; a++) for (let b = -4; b <= 4; b++) {
      const x = pose[0] + a * 0.025, y = pose[1] + b * 0.025;
      let s = 0;
      for (let k = 0; k < pts.length; k++) { const i = Math.floor((x + rx[k]) / RES), j = Math.floor((y + ry[k]) / RES); if (i >= 0 && i < GW && j >= 0 && j < GH) s += F[j * GW + i]; }
      if (s > bs) { bs = s; best = [x, y, th]; }
    }
  }
  return best;
}

// ==========================================================================
// Planning

function diskOffsets(r) { const out = [], R = Math.ceil(r); for (let a = -R; a <= R; a++) for (let b = -R; b <= R; b++) if (a * a + b * b <= r * r) out.push([a, b]); return out; }
const INF_OFF = diskOffsets(INFLATE / PRES), HARD_OFF = diskOffsets((R_ROBOT + 0.05) / PRES);
function dilate(m, offs) {
  const out = new Uint8Array(PW * PH);
  for (let j = 0; j < PH; j++) for (let i = 0; i < PW; i++) if (m[j * PW + i]) for (const [a, b] of offs) { const ii = i + a, jj = j + b; if (ii >= 0 && ii < PW && jj >= 0 && jj < PH) out[jj * PW + ii] = 1; }
  return out;
}
function planner(L) {
  const occ = new Uint8Array(PW * PH), free = new Uint8Array(PW * PH), unk = new Uint8Array(PW * PH);
  for (let j = 0; j < PH; j++) for (let i = 0; i < PW; i++) {
    let o = 0, f = 1;
    for (const [a, b] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const v = L[(2 * j + b) * GW + 2 * i + a]; if (v > 0.6) o = 1; if (!(v < -0.3)) f = 0; }
    occ[j * PW + i] = o; free[j * PW + i] = f; unk[j * PW + i] = !o && !f ? 1 : 0;
  }
  const blocked = dilate(occ, INF_OFF), hard = dilate(occ, HARD_OFF), trav = new Uint8Array(PW * PH);
  for (let c = 0; c < PW * PH; c++) trav[c] = free[c] && !blocked[c] ? 1 : 0;
  return { occ, free, unk, blocked, hard, trav };
}
const cellOf = (x, y) => [Math.min(PW - 1, Math.max(0, Math.floor(x / PRES))), Math.min(PH - 1, Math.max(0, Math.floor(y / PRES)))];
const centre = (c) => [(c[0] + 0.5) * PRES, (c[1] + 0.5) * PRES];
function bfs(pl, start) {
  const trav = pl.trav.slice(), [sx, sy] = start;
  for (let j = Math.max(0, sy - 3); j <= Math.min(PH - 1, sy + 3); j++) for (let i = Math.max(0, sx - 3); i <= Math.min(PW - 1, sx + 3); i++) if (!pl.hard[j * PW + i] && !pl.unk[j * PW + i]) trav[j * PW + i] = 1;
  const s = sy * PW + sx; trav[s] = 1;
  const dist = new Int32Array(PW * PH).fill(-1), prev = new Int32Array(PW * PH).fill(-1), order = [s];
  dist[s] = 0;
  for (let h = 0; h < order.length; h++) {
    const u = order[h], ux = u % PW, uy = (u / PW) | 0;
    for (const [v, ok] of [[u + 1, ux + 1 < PW], [u - 1, ux > 0], [u + PW, uy + 1 < PH], [u - PW, uy > 0]]) if (ok && dist[v] < 0 && trav[v]) { dist[v] = dist[u] + 1; prev[v] = u; order.push(v); }
  }
  return { dist, prev, order };
}
function pathTo(prev, g) { const out = []; for (let u = g; u !== -1; u = prev[u]) out.push([u % PW, (u / PW) | 0]); return out.reverse(); }
function visible(pl, a, b) {
  const n = Math.floor(Math.max(Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1])) * 3) + 1;
  for (let k = 0; k <= n; k++) { const i = Math.round(a[0] + ((b[0] - a[0]) * k) / n), j = Math.round(a[1] + ((b[1] - a[1]) * k) / n); if (pl.blocked[j * PW + i] && !(Math.abs(i - a[0]) <= 1 && Math.abs(j - a[1]) <= 1)) return false; }
  return true;
}
function smooth(pl, cells) {
  if (cells.length <= 2) return cells.map(centre);
  const out = [cells[0]]; let i = 0;
  while (i < cells.length - 1) { let j = cells.length - 1; while (j > i + 1 && !visible(pl, cells[i], cells[j])) j--; out.push(cells[j]); i = j; }
  return out.map(centre);
}
function pursuit(pose, P, look = 0.35, vmax = 0.35) {
  const [x, y, th] = pose, dEnd = Math.hypot(P[P.length - 1][0] - x, P[P.length - 1][1] - y);
  const cum = [0]; for (let k = 1; k < P.length; k++) cum.push(cum[k - 1] + Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1]));
  let bs = 0, bd = Infinity;
  for (let k = 0; k + 1 < P.length; k++) {
    const sx = P[k + 1][0] - P[k][0], sy = P[k + 1][1] - P[k][1], l = Math.hypot(sx, sy); if (l < 1e-9) continue;
    const u = Math.min(1, Math.max(0, ((x - P[k][0]) * sx + (y - P[k][1]) * sy) / (l * l))), d = Math.hypot(P[k][0] + u * sx - x, P[k][1] + u * sy - y);
    if (d < bd) { bd = d; bs = cum[k] + u * l; }
  }
  const s = bs + look; let goal = P[P.length - 1];
  if (s < cum[cum.length - 1]) { let k = 0; while (cum[k + 1] <= s) k++; const u = (s - cum[k]) / (cum[k + 1] - cum[k]); goal = [P[k][0] + u * (P[k + 1][0] - P[k][0]), P[k][1] + u * (P[k + 1][1] - P[k][1])]; }
  const al = wrap(Math.atan2(goal[1] - y, goal[0] - x) - th);
  if (Math.abs(al) > rad(60)) return [0, 1.2 * Math.sign(al), dEnd];
  const Ld = Math.max(Math.hypot(goal[0] - x, goal[1] - y), 1e-6), v = Math.min(vmax, 0.8 * dEnd + 0.05);
  return [v, Math.max(-1.5, Math.min(1.5, (2 * v * Math.sin(al)) / Ld)), dEnd];
}
const compose = (a, d) => [a[0] + Math.cos(a[2]) * d[0] - Math.sin(a[2]) * d[1], a[1] + Math.sin(a[2]) * d[0] + Math.cos(a[2]) * d[1], a[2] + d[2]];
const between = (a, b) => { const c = Math.cos(a[2]), s = Math.sin(a[2]), dx = b[0] - a[0], dy = b[1] - a[1]; return [c * dx + s * dy, -s * dx + c * dy, b[2] - a[2]]; };

// ==========================================================================
// The mission, as a generator: every yield is one 0.1 s tick

const CONDS = ["Nominal", "No scan matching", "Camera 2° off", "Object moved", "Door closed"];
function newMission(seed, cond) {
  const M = {
    r: rng(seed * 7919 + 13), cond, w: makeWorld(), obj: OBJECT.slice(), truth: DOCK.slice(), odom: DOCK.slice(), est: DOCK.slice(),
    L: new Float32Array(GW * GH), t: 0, k: 0, matching: cond !== 1, camPitch: CAM_PITCH + (cond === 2 ? rad(2) : 0),
    detE: [], phase: "explore", path: null, q: Q_STOW.slice(), bumped: false, bumps: 0, replans: 0, logs: [], trailT: [], trailE: [],
    sightings: [], standoff: null, target: null, done: false, ok: false, grasp: null, door: null, lastScan: null,
  };
  M.gen = mission(M);
  return M;
}
function log(M, msg) { M.logs.push(`[${num(M.t, 1)} s] ${msg}`); }
function drive(M, v, om) {
  let wl = (v - (om * WB) / 2) / WR, wr = (v + (om * WB) / 2) / WR;
  wl *= 1 + 0.02 * M.r.n(); wr *= 1 + 0.02 * M.r.n();
  const vl = wl * TRUE_R[0], vr = wr * TRUE_R[1], tv = (vl + vr) / 2, tom = (vr - vl) / TRUE_B;
  const [x, y, th] = M.truth, nx = x + tv * DT * Math.cos(th + (tom * DT) / 2), ny = y + tv * DT * Math.sin(th + (tom * DT) / 2);
  const nd = segDist(M.w, nx, ny);
  if (nd < R_ROBOT && nd < segDist(M.w, x, y)) { M.bumped = true; wl = wr = 0; } else { M.bumped = false; M.truth = [nx, ny, th + tom * DT]; }
  const ov = ((wl + wr) / 2) * WR, oom = ((wr - wl) * WR) / WB, prev = M.odom;
  M.odom = compose(prev, [ov * DT * Math.cos((oom * DT) / 2), ov * DT * Math.sin((oom * DT) / 2), oom * DT]);
  M.est = compose(M.est, between(prev, M.odom));
  M.t += DT; M.k++;
  if (M.k % 2 === 0) scan(M);
  if (M.k % 5 === 0) look(M);
  if (M.k % 3 === 0) { M.trailT.push(M.truth.slice(0, 2)); M.trailE.push(M.est.slice(0, 2)); }
}
function scan(M) {
  const [x, y, th] = M.truth, sx = x + 0.1 * Math.cos(th), sy = y + 0.1 * Math.sin(th), pts = [], hit = [];
  for (let b = 0; b < 120; b++) {
    const a = -Math.PI + (2 * Math.PI * b) / 120;
    let r = raycast(M.w, sx, sy, th + a) + 0.01 * M.r.n();
    hit.push(r < 6); r = Math.min(r, 6);
    pts.push([0.1 + r * Math.cos(a), r * Math.sin(a)]);
  }
  let occN = 0; for (let c = 0; c < GW * GH; c++) if (M.L[c] > 0.6) occN++;
  if (M.matching && occN > 80) M.est = correlativeMatch(likelihoodField(M.L), M.est, pts.filter((_, k) => hit[k]));
  if (!M.matching) M.est = M.odom.slice();
  const e = M.est, c = Math.cos(e[2]), s = Math.sin(e[2]);
  const ends = pts.map((p) => [e[0] + c * p[0] - s * p[1], e[1] + s * p[0] + c * p[1]]);
  integrateScan(M.L, e[0] + 0.1 * c, e[1] + 0.1 * s, ends, hit);
  M.lastScan = ends.filter((_, k) => hit[k]);
}
function detect(M) {
  const T = mul(baseM(M.truth), Tbc(M.camPitch)), p = apply(inv(T), M.obj), z = p[2];
  if (!(z > 0.2 && z < 4)) return null;
  const u = (K.f * p[0]) / z + K.cx, v = (K.f * p[1]) / z + K.cy;
  if (u < 0 || u >= K.w || v < 0 || v >= K.h) return null;
  if (!lineOfSight(M.w, [T[0][3], T[1][3]], M.obj, M.w.tableIdx)) return null;
  return [u + M.r.n(), v + M.r.n(), z + (0.002 + 0.004 * z * z) * M.r.n()];
}
const backproject = (d) => [((d[0] - K.cx) / K.f) * d[2], ((d[1] - K.cy) / K.f) * d[2], d[2]];
function look(M) {
  const d = detect(M);
  if (!d || d[2] >= 2.5) return;
  const p = apply(mul(baseM(M.est), Tbc()), backproject(d));
  M.detE.push(p); M.sightings.push(p);
  if (M.detE.length === 1) log(M, `object first seen, ${num(d[2], 2)} m away`);
}
function* backOff(M) { M.bumps++; for (let i = 0; i < 8; i++) { drive(M, -0.1, 0); yield; } }
function* follow(M, path, timeout, check, heading) {
  M.path = path;
  const t0 = M.t; let lastCheck = M.t;
  for (;;) {
    if (M.t - t0 > timeout) return "timeout";
    const [v, om, dEnd] = pursuit(M.est, path);
    if (dEnd < 0.04) break;
    if (check && M.t - lastCheck > 0.5) {
      lastCheck = M.t;
      const pl = planner(M.L);
      for (let k = 0; k + 1 < path.length; k++) {
        const a = path[k], b = path[k + 1], n = Math.floor(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05) + 1;
        for (let s = 0; s <= n; s++) { const x = a[0] + ((b[0] - a[0]) * s) / n, y = a[1] + ((b[1] - a[1]) * s) / n, c = cellOf(x, y); if (pl.hard[c[1] * PW + c[0]] && Math.hypot(x - M.est[0], y - M.est[1]) > 0.4) return "blocked"; }
      }
    }
    drive(M, v, om); yield;
    if (M.bumped) { yield* backOff(M); return "blocked"; }
  }
  if (heading !== undefined) { const t1 = M.t; while (Math.abs(wrap(heading - M.est[2])) > rad(2) && M.t - t1 < 10) { drive(M, 0, Math.max(-0.8, Math.min(0.8, 1.5 * wrap(heading - M.est[2])))); yield; } }
  M.path = null;
  return "ok";
}
function* goto(M, goal, heading, timeout, blockDoor) {
  const tEnd = M.t + timeout; let first = true;
  while (M.t < tEnd) {
    const pl = planner(M.L), sc = cellOf(M.est[0], M.est[1]), { dist, prev } = bfs(pl, sc), g = cellOf(goal[0], goal[1]), gi = g[1] * PW + g[0];
    if (dist[gi] < 0) { log(M, "no path to the goal"); return false; }
    const path = smooth(pl, pathTo(prev, gi)); path[path.length - 1] = goal.slice(0, 2);
    if (first && blockDoor) {
      for (const [name, [y0, y1]] of Object.entries(DOORS)) {
        if (path.some((p, k) => k > 0 && y0 < p[1] && p[1] < y1 && Math.min(path[k - 1][0], p[0]) < 4 && 4 < Math.max(path[k - 1][0], p[0]))) {
          M.w = makeWorld([[3.9, y0, 4.1, y1]]); M.door = name; log(M, `someone closes the ${name} door`); break;
        }
      }
    }
    first = false;
    const res = yield* follow(M, path, tEnd - M.t, true, heading);
    if (res === "ok") return true;
    if (res === "blocked") { M.replans++; log(M, "path blocked: replanning"); continue; }
    return false;
  }
  return false;
}
function* mission(M) {
  for (let i = 0; i < 8; i++) { drive(M, 0, 0); yield; }
  // explore
  const black = [], stall = new Map();
  while (M.t < 420) {
    const pl = planner(M.L), sc = cellOf(M.est[0], M.est[1]), { dist, prev, order } = bfs(pl, sc);
    let target = -1;
    for (const u of order) {
      const cx = u % PW, cy = (u / PW) | 0;
      if (!pl.trav[u] || dist[u] < 4) continue;
      let fr = 0;
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
        const i = cx + a, j = cy + b; if (i < 0 || j < 0 || i >= PW || j >= PH) continue;
        const c = j * PW + i;
        if (pl.trav[c] && ((i + 1 < PW && pl.unk[c + 1]) || (i > 0 && pl.unk[c - 1]) || (j + 1 < PH && pl.unk[c + PW]) || (j > 0 && pl.unk[c - PW]))) fr++;
      }
      const isF = (cx + 1 < PW && pl.unk[u + 1]) || (cx > 0 && pl.unk[u - 1]) || (cy + 1 < PH && pl.unk[u + PW]) || (cy > 0 && pl.unk[u - PW]);
      if (isF && fr >= 3 && black.every((b) => Math.abs(cx - b[0]) > 3 || Math.abs(cy - b[1]) > 3)) { target = u; break; }
    }
    if (target < 0) break;
    M.target = centre([target % PW, (target / PW) | 0]);
    const path = smooth(pl, pathTo(prev, target)); M.path = path;
    const t0 = M.t;
    while (M.t - t0 < 2) {
      const [v, om, dEnd] = pursuit(M.est, path);
      if (dEnd < 0.15) break;
      drive(M, v, om); yield;
      if (M.bumped) { yield* backOff(M); break; }
    }
    if (M.t - t0 >= 2 && Math.hypot(M.est[0] - M.target[0], M.est[1] - M.target[1]) > 0.15) { stall.set(target, (stall.get(target) || 0) + 1); if (stall.get(target) > 12) black.push([target % PW, (target / PW) | 0]); }
  }
  M.target = null; M.path = null;
  log(M, "exploration finished: no frontiers left");
  if (!M.detE.length) { log(M, "object never seen"); return finish(M, false); }
  const avg = (P) => [0, 1, 2].map((i) => P.reduce((s, p) => s + p[i], 0) / P.length);
  M.objMap = avg(M.detE);
  M.phase = "dock";
  if (!(yield* goto(M, DOCK, DOCK[2], 150, false))) return finish(M, false);
  if (M.cond === 3) { M.obj = [M.obj[0], M.obj[1] + 0.2, M.obj[2]]; log(M, "someone moves the object 20 cm along the table"); }
  M.phase = "fetch";
  const pl = planner(M.L), { dist } = bfs(pl, cellOf(M.est[0], M.est[1]));
  let best = null;
  for (let k = 0; k < 24; k++) {
    const a = (2 * Math.PI * k) / 24, x = M.objMap[0] + STANDOFF * Math.cos(a), y = M.objMap[1] + STANDOFF * Math.sin(a), c = cellOf(x, y), ci = c[1] * PW + c[0];
    if (x > 0 && x < W_M && y > 0 && y < H_M && pl.trav[ci] && dist[ci] >= 0 && (!best || dist[ci] < best[0])) best = [dist[ci], [x, y, Math.atan2(M.objMap[1] - y, M.objMap[0] - x)]];
  }
  if (!best) { log(M, "no free place to stand"); return finish(M, false); }
  M.standoff = best[1];
  if (!(yield* goto(M, M.standoff, M.standoff[2], 150, M.cond === 4))) return finish(M, false);
  M.phase = "look";
  const dets = [];
  for (let i = 0; i < 5; i++) { const d = detect(M); drive(M, 0, 0); yield; if (d) dets.push(apply(Tbc(), backproject(d))); }
  if (!dets.length) { log(M, "can't see the object from the standoff"); return finish(M, false); }
  const pLook = avg(dets), trueBase = apply(inv(baseM(M.truth)), M.obj), pMap = apply(inv(baseM(M.est)), M.objMap);
  M.errMap = Math.hypot(pMap[0] - trueBase[0], pMap[1] - trueBase[1], pMap[2] - trueBase[2]);
  M.errLook = Math.hypot(pLook[0] - trueBase[0], pLook[1] - trueBase[1], pLook[2] - trueBase[2]);
  log(M, `second look: aiming through the map would miss by ${num(1000 * M.errMap, 0)} mm`);
  M.phase = "reach";
  const tgt = [pLook[0] - ARM[0], pLook[1] - ARM[1], pLook[2] - ARM[2]], qPre = armIK([tgt[0], tgt[1], tgt[2] + 0.08]), qG = armIK(tgt);
  if (!qPre || !qG) { log(M, "object out of reach"); return finish(M, false); }
  for (const [q0, q1, T] of [[Q_STOW, qPre, 2], [qPre, qG, 1]]) { const t0 = M.t; while (M.t - t0 < T - 1e-9) { M.q = quintic(q0, q1, T, M.t - t0 + DT); M.t += DT; yield; } }
  const g = apply(mul(baseM(M.truth), poseM(...ARM, 0, 0, 0)), armFK(M.q));
  M.grasp = Math.hypot(g[0] - M.obj[0], g[1] - M.obj[1], g[2] - M.obj[2]);
  log(M, `grasp: gripper ${num(1000 * M.grasp, 1)} mm from the object`);
  return finish(M, M.grasp < 0.02);
}
function finish(M, ok) { M.done = true; M.ok = ok; M.phase = ok ? "done: grasped" : "done: failed"; }

// ==========================================================================
// Tab 1: mission

const S1 = { cond: 0, speed: 4, seed: 1, M: null };
const off = document.createElement("canvas"); off.width = GW; off.height = GH;
const offCtx = off.getContext("2d"), img = offCtx.createImageData(GW, GH);
function reset1() {
  stopLoop(); S1.M = newMission(S1.seed, S1.cond); refresh1(); stage.draw();
  let acc = 0;
  startLoop((dt) => {
    const M = S1.M; acc += dt * S1.speed;
    let n = 0;
    while (acc >= DT && !M.done && n < 40) { M.gen.next(); acc -= DT; n++; }
    if (M.done) acc = 0;
    refresh1();
    return !M.done || n > 0;
  });
}
function refresh1() {
  const st = panel.querySelector("#st1"), M = S1.M;
  if (!st || !M) return;
  const pe = Math.hypot(M.est[0] - M.truth[0], M.est[1] - M.truth[1]);
  const oe = M.detE.length ? (() => { const p = M.detE.reduce((s, q) => s.map((v, i) => v + q[i]), [0, 0, 0]).map((v) => v / M.detE.length); return Math.hypot(p[0] - M.obj[0], p[1] - M.obj[1], p[2] - M.obj[2]); })() : null;
  st.innerHTML = stats([
    ["phase", M.phase, `${num(M.t, 1)} s`],
    ["pose error", `${num(100 * pe, 1)} cm`, `${num(Math.abs(deg(wrap(M.est[2] - M.truth[2]))), 2)}° heading`],
    ["object in map", M.detE.length ? `${M.detE.length} sightings` : "not seen yet", oe !== null ? `${num(1000 * oe, 0)} mm off` : ""],
    ["grasp", M.grasp !== null ? `${num(1000 * M.grasp, 1)} mm` : "–", M.grasp !== null ? (M.ok ? "grasped (< 20 mm)" : "missed") : `bumps ${M.bumps}, replans ${M.replans}`],
  ]);
  const lg = panel.querySelector("#lg1");
  if (lg) lg.innerHTML = M.logs.slice(-5).map((l) => `<div>${l}</div>`).join("");
}
function buildTab1() {
  panel.innerHTML = `
    <h2>The mission</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Explore and map the flat, spot the object on the table, return to the dock, then fetch it: plan to a spot 0.55 m from the object, drive there, look again and reach.</p>
    <div class="btn-row" id="k1"></div>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <div id="lg1" style="font:11px/1.35 ui-monospace,monospace;background:var(--paper-2);padding:.4rem;border-radius:6px;min-height:5.2rem"></div>
    <p class="note"><b>Camera 2° off</b>: the camera mount is pitched 2° more than its calibration says; every step still "works" and the grasp misses. <b>No scan matching</b>: the map is drawn from odometry. <b>Object moved</b>: 20 cm along the table while the robot docks. <b>Door closed</b>: on the door the plan goes through.</p>`;
  segmented(panel.querySelector("#k1"), CONDS, S1.cond, (i) => { S1.cond = i; reset1(); });
  slider(panel.querySelector("#sl1"), { label: "speed", min: 1, max: 16, step: 1, value: S1.speed, unit: "×", decimals: 0, onInput: (v) => { S1.speed = v; } });
  const b = panel.querySelector("#b1");
  button(b, "Run again", () => { S1.seed++; reset1(); }, { primary: true });
  caption.innerHTML = `<b>Mission</b>: the robot's map (white free, dark occupied, grey unknown), the true robot (black) and where it thinks it is (<span style="color:${BLUE}">blue</span>), its plan (<span style="color:${ORANGE}">orange</span>) and the object (<span style="color:${GREEN}">green star</span>) with its sightings.`;
  hint.textContent = "Pick a condition";
  ptr = { down() {} };
  reset1();
}
const L1v = {};
function draw1(s) {
  const M = S1.M; if (!M) return;
  const ctx = s.ctx, top = 100, k = Math.min((s.w * 0.7 - 30) / W_M, (s.h - top - 20) / H_M);
  Object.assign(L1v, { k, x: 20, y: top });
  const P = (x, y) => [L1v.x + x * k, L1v.y + (H_M - y) * k];
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
    const v = M.L[j * GW + i], p = 1 / (1 + Math.exp(v)), g = Math.round(35 + 220 * p), o = ((GH - 1 - j) * GW + i) * 4;
    img.data[o] = img.data[o + 1] = img.data[o + 2] = v === 0 ? 205 : g; img.data[o + 3] = 255;
  }
  offCtx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, L1v.x, L1v.y, W_M * k, H_M * k);
  ctx.strokeStyle = "rgba(209,36,47,.35)"; ctx.lineWidth = 1;
  for (const [x0, y0, x1, y1] of M.w.S) { ctx.beginPath(); ctx.moveTo(...P(x0, y0)); ctx.lineTo(...P(x1, y1)); ctx.stroke(); }
  if (M.door) { const [y0, y1] = DOORS[M.door]; ctx.strokeStyle = RED; ctx.lineWidth = 5; ctx.beginPath(); ctx.moveTo(...P(4, y0)); ctx.lineTo(...P(4, y1)); ctx.stroke(); }
  const line = (pts, col, w, dash) => { if (pts.length < 2) return; ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...P(...p)) : ctx.moveTo(...P(...p)))); ctx.stroke(); ctx.setLineDash([]); };
  line(M.trailT, INK, 1.2); line(M.trailE, BLUE, 1.2, [4, 3]);
  if (M.path) line(M.path, ORANGE, 2.2);
  if (M.target) { const c = P(...M.target); ctx.strokeStyle = PURPLE; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(c[0], c[1], 6, 0, 7); ctx.stroke(); }
  if (M.lastScan && M.phase === "explore") { ctx.fillStyle = "rgba(209,36,47,.7)"; for (const p of M.lastScan) { const c = P(...p); ctx.fillRect(c[0] - 1, c[1] - 1, 2, 2); } }
  ctx.fillStyle = "rgba(42,157,111,.45)"; for (const p of M.sightings) { const c = P(p[0], p[1]); ctx.beginPath(); ctx.arc(c[0], c[1], 2.5, 0, 7); ctx.fill(); }
  star(ctx, ...P(M.obj[0], M.obj[1]), 8, GREEN);
  if (M.standoff) { const c = P(...M.standoff); ctx.strokeStyle = ORANGE; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.arc(c[0], c[1], R_ROBOT * k, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
  for (const [pose, col] of [[M.est, BLUE], [M.truth, INK]]) { const c = P(pose[0], pose[1]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(c[0], c[1], R_ROBOT * k, 0, 7); ctx.stroke(); ctx.beginPath(); ctx.moveTo(...c); ctx.lineTo(c[0] + 0.3 * k * Math.cos(pose[2]), c[1] - 0.3 * k * Math.sin(pose[2])); ctx.stroke(); }
  // side view of the arm
  const sx = L1v.x + W_M * k + 30, sw = s.w - sx - 15, sk = Math.min(sw / 1.2, (s.h - top - 40) / 1.3), oy = top + 1.25 * sk;
  const S = (r, z) => [sx + (r + 0.25) * sk, oy - z * sk];
  ctx.fillStyle = INK; ctx.font = "12px system-ui"; ctx.fillText("side view along the arm", sx, top + 4);
  ctx.strokeStyle = GREY; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(...S(-0.25, 0)); ctx.lineTo(...S(0.95, 0)); ctx.stroke();
  ctx.fillStyle = "#c9cdd3"; const b0 = S(-R_ROBOT, 0.35), b1 = S(R_ROBOT, 0.05); ctx.fillRect(b0[0], b0[1], b1[0] - b0[0], b1[1] - b0[1]);
  const dObj = Math.hypot(M.obj[0] - M.truth[0], M.obj[1] - M.truth[1]);
  if (dObj < 0.9) { ctx.fillStyle = "#e3d5b8"; const t0 = S(dObj - 0.1, TABLE_H), t1 = S(dObj + 0.6, 0); ctx.fillRect(t0[0], t0[1], t1[0] - t0[0], t1[1] - t0[1]); star(ctx, ...S(dObj, M.obj[2]), 8, GREEN); }
  const q = M.q, p0 = S(ARM[0], ARM[2]), p1 = S(ARM[0] + L1 * Math.cos(q[1]), ARM[2] + L1 * Math.sin(q[1])), p2 = S(ARM[0] + L1 * Math.cos(q[1]) + L2 * Math.cos(q[1] + q[2]), ARM[2] + L1 * Math.sin(q[1]) + L2 * Math.sin(q[1] + q[2]));
  ctx.strokeStyle = BLUE; ctx.lineWidth = 5; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(...p0); ctx.lineTo(...p1); ctx.lineTo(...p2); ctx.stroke(); ctx.lineCap = "butt";
  // the camera's line of sight
  const c0 = S(-0.05, 1.0); ctx.strokeStyle = "rgba(130,80,223,.6)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(...c0); ctx.lineTo(c0[0] + 0.9 * sk * Math.cos(CAM_PITCH), c0[1] + 0.9 * sk * Math.sin(CAM_PITCH)); ctx.stroke();
  ctx.fillStyle = PURPLE; ctx.fillRect(c0[0] - 4, c0[1] - 3, 8, 6);
}
function star(ctx, x, y, r, col) { ctx.fillStyle = col; ctx.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); } ctx.closePath(); ctx.fill(); }

// ==========================================================================
// Tab 2: reach and the error budget

const S2 = { base: [5.55, 3.05], head: 0, seenFrom: 2.0, headErr: 0.3, poseErr: 2.0, camErr: 0 };
const W2 = makeWorld();
function budget() {
  const d = Math.hypot(OBJECT[0] - S2.base[0], OBJECT[1] - S2.base[1]);
  const zLook = Math.hypot(d + 0.05, 0.35), zFar = S2.seenFrom;
  const depth = (z) => 0.002 + 0.004 * z * z, pix = (z) => (1 * z) / 500;
  const camLook = zLook * rad(S2.camErr), camFar = zFar * rad(S2.camErr);
  const viaMap = Math.hypot(zFar * rad(S2.headErr), S2.poseErr / 100, depth(zFar), pix(zFar), camFar, d * rad(S2.headErr));
  const viaLook = Math.hypot(depth(zLook), pix(zLook), camLook);
  return { d, viaMap, viaLook, zLook };
}
function refresh2() {
  const st = panel.querySelector("#st2"); if (!st) return;
  const p = apply(inv(mul(baseM([...S2.base, S2.head]), poseM(...ARM, 0, 0, 0))), OBJECT), q = armIK(p), qp = armIK([p[0], p[1], p[2] + 0.08]);
  const clear = segDist(W2, ...S2.base), b = budget();
  st.innerHTML = stats([
    ["to the object", `${num(b.d, 2)} m`, `reach needed ${num(Math.hypot(...p), 2)} of ${L1 + L2} m`],
    ["arm", q && qp ? q.map((v) => `${num(deg(v), 0)}°`).join(", ") : "out of reach", q && qp ? "q1, q2, q3 (elbow up)" : "even the pre-grasp point"],
    ["base", clear > INFLATE ? "free" : clear > R_ROBOT ? "inside the margin" : "hits the table", `${num(clear, 2)} m from the nearest obstacle`],
    ["aim via the map", `${num(1000 * b.viaMap, 1)} mm`, b.viaMap < 0.02 ? "within 20 mm" : "misses"],
    ["aim via a 2nd look", `${num(1000 * b.viaLook, 1)} mm`, b.viaLook < 0.02 ? "within 20 mm" : "misses"],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Where to stand, and where to aim</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem"><b>Drag the base</b> around the table. The arm reaches for the object through its inverse kinematics, approaching from 8 cm above.</p>
    <div id="sl2"></div>
    <div id="st2"></div>
    <p class="note">The error bars are typical (one standard deviation) errors of the object's position in the arm's frame. Through the map: the heading error when the object was seen times the distance, the pose error now, the depth camera's error at that distance (growing like <i>z</i>²). From a second look: only the camera's own error, close up. <b>seen</b>: how far away the object was first seen; <b>δθ</b>: the heading error then; <b>δpose</b>: the position error now; <b>δcam</b>: the camera mount's pitch error. A camera mount error hurts both, and nothing else notices it.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "seen", min: 0.6, max: 3, step: 0.1, value: S2.seenFrom, unit: " m", decimals: 1, onInput: (v) => { S2.seenFrom = v; refresh2(); stage.draw(); } });
  slider(sl, { label: "δθ", min: 0, max: 1.5, step: 0.05, value: S2.headErr, unit: "°", decimals: 2, onInput: (v) => { S2.headErr = v; refresh2(); stage.draw(); } });
  slider(sl, { label: "δpose", min: 0, max: 5, step: 0.25, value: S2.poseErr, unit: " cm", decimals: 2, onInput: (v) => { S2.poseErr = v; refresh2(); stage.draw(); } });
  slider(sl, { label: "δcam", min: 0, max: 3, step: 0.1, value: S2.camErr, unit: "°", decimals: 1, onInput: (v) => { S2.camErr = v; refresh2(); stage.draw(); } });
  caption.innerHTML = `<b>Reach</b>: the table from above (left) with the margin the planner keeps (shaded) and the 0.55 m standoff circle; the arm from the side (right); the error budget below.`;
  hint.textContent = "Drag the base";
  let drag = false;
  ptr = {
    down(p) { if (!L2v.k) return; const c = L2v.P(...S2.base); if (Math.hypot(p[0] - c[0], p[1] - c[1]) < 0.3 * L2v.k) drag = true; },
    move(p) { if (!drag) return; const x = L2v.x0 + (p[0] - L2v.ox) / L2v.k, y = L2v.y0 + (L2v.oy - p[1]) / L2v.k; S2.base = [Math.min(7.8, Math.max(4.4, x)), Math.min(4.6, Math.max(1.4, y))]; S2.head = Math.atan2(OBJECT[1] - S2.base[1], OBJECT[0] - S2.base[0]); refresh2(); stage.draw(); },
    up() { drag = false; },
  };
  S2.head = Math.atan2(OBJECT[1] - S2.base[1], OBJECT[0] - S2.base[0]);
  refresh2();
}
const L2v = {};
function draw2(s) {
  const ctx = s.ctx, top = 100, x0 = 4.6, y0 = 1.6, wM = 2.8, hM = 3.0;
  const k = Math.min((s.w * 0.5 - 30) / wM, (s.h - top - 120) / hM), ox = 20, oy = top + hM * k;
  const P = (x, y) => [ox + (x - x0) * k, oy - (y - y0) * k];
  Object.assign(L2v, { k, ox, oy, x0, y0, P });
  ctx.save(); ctx.beginPath(); ctx.rect(ox, top, wM * k, hM * k); ctx.clip();
  // the planner's margin around the table
  const tb = BOXES[3];
  ctx.fillStyle = "rgba(209,36,47,.08)"; const m0 = P(tb[0] - INFLATE, tb[3] + INFLATE), m1 = P(tb[2] + INFLATE, tb[1] - INFLATE); ctx.fillRect(m0[0], m0[1], m1[0] - m0[0], m1[1] - m0[1]);
  ctx.fillStyle = "#e3d5b8"; const t0 = P(tb[0], tb[3]), t1 = P(tb[2], tb[1]); ctx.fillRect(t0[0], t0[1], t1[0] - t0[0], t1[1] - t0[1]);
  ctx.strokeStyle = ORANGE; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(...P(OBJECT[0], OBJECT[1]), STANDOFF * k, 0, 7); ctx.stroke(); ctx.setLineDash([]);
  star(ctx, ...P(OBJECT[0], OBJECT[1]), 8, GREEN);
  const p = apply(inv(mul(baseM([...S2.base, S2.head]), poseM(...ARM, 0, 0, 0))), OBJECT), q = armIK(p), qp = armIK([p[0], p[1], p[2] + 0.08]);
  const clear = segDist(W2, ...S2.base), c = P(...S2.base);
  ctx.strokeStyle = clear > R_ROBOT ? INK : RED; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(c[0], c[1], R_ROBOT * k, 0, 7); ctx.stroke();
  const ab = apply(baseM([...S2.base, S2.head]), ARM), a = P(ab[0], ab[1]);
  ctx.strokeStyle = "rgba(36,87,214,.35)"; ctx.beginPath(); ctx.arc(a[0], a[1], Math.sqrt(Math.max(0, 0.49 - 0.33 ** 2)) * k, 0, 7); ctx.stroke();
  if (q && qp) { const g = apply(baseM([...S2.base, S2.head]), [ARM[0] + armFK(q)[0], armFK(q)[1], 0]); ctx.strokeStyle = BLUE; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...P(g[0], g[1])); ctx.stroke(); }
  ctx.restore();
  ctx.strokeStyle = "rgba(0,0,0,.15)"; ctx.strokeRect(ox, top, wM * k, hM * k);
  // side view
  const sx = ox + wM * k + 30, sw = s.w - sx - 15, sk = Math.min(sw / 1.3, (hM * k) / 1.3), sy = top + 1.2 * sk;
  const S = (r, z) => [sx + (r + 0.25) * sk, sy - z * sk];
  ctx.fillStyle = INK; ctx.font = "12px system-ui"; ctx.fillText("side view along the arm", sx, top + 4);
  ctx.strokeStyle = GREY; ctx.beginPath(); ctx.moveTo(...S(-0.25, 0)); ctx.lineTo(...S(1.05, 0)); ctx.stroke();
  ctx.fillStyle = "#c9cdd3"; const b0 = S(-R_ROBOT, 0.35), b1 = S(R_ROBOT, 0.05); ctx.fillRect(b0[0], b0[1], b1[0] - b0[0], b1[1] - b0[1]);
  const rObj = Math.hypot(p[0], p[1]) + ARM[0];
  ctx.fillStyle = "#e3d5b8"; const tt0 = S(rObj - 0.1, TABLE_H), tt1 = S(rObj + 0.7, 0); ctx.fillRect(tt0[0], tt0[1], tt1[0] - tt0[0], tt1[1] - tt0[1]);
  star(ctx, ...S(rObj, OBJECT[2]), 8, GREEN);
  ctx.strokeStyle = "rgba(36,87,214,.3)"; ctx.beginPath(); ctx.arc(...S(ARM[0], ARM[2]), (L1 + L2) * sk, -Math.PI / 2, Math.PI / 2); ctx.stroke();
  const qq = q && qp ? q : Q_STOW, p0 = S(ARM[0], ARM[2]), p1 = S(ARM[0] + L1 * Math.cos(qq[1]), ARM[2] + L1 * Math.sin(qq[1])), p2 = S(ARM[0] + L1 * Math.cos(qq[1]) + L2 * Math.cos(qq[1] + qq[2]), ARM[2] + L1 * Math.sin(qq[1]) + L2 * Math.sin(qq[1] + qq[2]));
  ctx.strokeStyle = q && qp ? BLUE : GREY; ctx.lineWidth = 5; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(...p0); ctx.lineTo(...p1); ctx.lineTo(...p2); ctx.stroke(); ctx.lineCap = "butt";
  // the error budget bars
  const b = budget(), bx = ox, by = oy + 26, bw = s.w - 40, scale = bw / 60;
  ctx.font = "12px system-ui";
  for (const [i, lab, v, col] of [[0, "aim through the map", b.viaMap, ORANGE], [1, "aim from a second look", b.viaLook, GREEN]]) {
    const y = by + i * 30;
    ctx.fillStyle = INK; ctx.fillText(`${lab}: ${num(1000 * v, 1)} mm`, bx, y - 3);
    ctx.fillStyle = col; ctx.fillRect(bx, y, Math.min(bw, 1000 * v * scale), 10);
  }
  ctx.strokeStyle = RED; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(bx + 20 * scale, by - 14); ctx.lineTo(bx + 20 * scale, by + 42); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = RED; ctx.fillText("20 mm: the gripper's tolerance", bx + 20 * scale + 5, by + 52);
}

// ==========================================================================
// Tab 3: the transform tree

const FR = {
  map: { parent: null, x: 0.5, y: 0.06 },
  odom: { parent: "map", x: 0.3, y: 0.2, src: "scan matching" },
  object: { parent: "map", x: 0.78, y: 0.2, src: "detected" },
  base_link: { parent: "odom", x: 0.3, y: 0.34, src: "wheel odometry" },
  laser: { parent: "base_link", x: 0.07, y: 0.5, src: "static" },
  camera_link: { parent: "base_link", x: 0.3, y: 0.5, src: "static (calibration)" },
  camera_optical: { parent: "camera_link", x: 0.3, y: 0.66, src: "static (REP 103)" },
  arm_base: { parent: "base_link", x: 0.56, y: 0.5, src: "static" },
  shoulder: { parent: "arm_base", x: 0.56, y: 0.62, src: "joint q1" },
  upper_arm: { parent: "shoulder", x: 0.56, y: 0.74, src: "joint q2" },
  forearm: { parent: "upper_arm", x: 0.56, y: 0.86, src: "joint q3" },
  gripper: { parent: "forearm", x: 0.82, y: 0.86, src: "static" },
};
const S3 = { q: [-3.0, 78.1, -93.2], base: [5.652, 3.385, -31.9], a: "gripper", b: "object", pick: 0 };   // the simulation's seed 0 at the grasp
const OBJ_EST = [6.118, 3.075, 0.652];
function localT(name) {
  const q = S3.q.map(rad);
  const mapBase = baseM([S3.base[0], S3.base[1], rad(S3.base[2])]), mapOdom = poseM(-0.975, 1.452, 0, 0, 0, rad(-19.5));
  switch (name) {
    case "odom": return mapOdom;
    case "base_link": return mul(inv(mapOdom), mapBase);
    case "laser": return poseM(0.1, 0, 0.2, 0, 0, 0);
    case "camera_link": return poseM(-0.05, 0, 1, 0, CAM_PITCH, 0);
    case "camera_optical": return R_LINK_OPT;
    case "arm_base": return poseM(...ARM, 0, 0, 0);
    case "shoulder": return poseM(0, 0, 0, 0, 0, q[0]);
    case "upper_arm": return poseM(0, 0, 0, 0, -q[1], 0);
    case "forearm": return poseM(L1, 0, 0, 0, -q[2], 0);
    case "gripper": return poseM(L2, 0, 0, 0, 0, 0);
    case "object": return poseM(...OBJ_EST, 0, 0, 0);
    default: return poseM(0, 0, 0, 0, 0, 0);
  }
}
const up = (n) => { const out = [n]; while (FR[out[out.length - 1]].parent) out.push(FR[out[out.length - 1]].parent); return out; };
function inMap(n) { let T = poseM(0, 0, 0, 0, 0, 0); for (const f of up(n).reverse()) if (f !== "map") T = mul(T, localT(f)); return T; }
function chainInfo() {
  const ua = up(S3.a), ub = up(S3.b), lca = ua.find((f) => ub.includes(f));
  const pathA = ua.slice(0, ua.indexOf(lca)), pathB = ub.slice(0, ub.indexOf(lca));
  return { lca, pathA, pathB, T: mul(inv(inMap(S3.a)), inMap(S3.b)) };
}
function refresh3() {
  const st = panel.querySelector("#st3"); if (!st) return;
  const { lca, pathA, pathB, T } = chainInfo();
  const terms = [...pathA.map((f) => `T<sub>${FR[f].parent},${f}</sub><sup>−1</sup>`), ...pathB.reverse().map((f) => `T<sub>${FR[f].parent},${f}</sub>`)];
  const ordered = [...pathA.map((f) => `T<sub>${FR[f].parent},${f}</sub><sup>−1</sup>`)].concat([...up(S3.b).slice(0, up(S3.b).indexOf(lca))].reverse().map((f) => `T<sub>${FR[f].parent},${f}</sub>`));
  st.innerHTML = `<div style="font-size:.8rem;margin:.3rem 0">T<sub>${S3.a},${S3.b}</sub> = ${ordered.length ? ordered.join(" · ") : "I"}<br><span style="color:var(--ink-2)">${terms.length} transforms, through <b>${lca}</b></span></div>
    <table style="font:12px ui-monospace,monospace;border-collapse:collapse;margin:.2rem 0">${T.map((r) => `<tr>${r.map((v) => `<td style="padding:1px 7px;text-align:right">${num(v, 3)}</td>`).join("")}</tr>`).join("")}</table>` +
    stats([["position", `(${num(T[0][3], 3)}, ${num(T[1][3], 3)}, ${num(T[2][3], 3)}) m`, `of ${S3.b} in ${S3.a}`], ["distance", `${num(Math.hypot(T[0][3], T[1][3], T[2][3]), 3)} m`, ""]]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>The transform tree</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem"><b>Click two frames</b>: the first is where you look from, the second what you look at. The chain goes up from the first to their common ancestor and down to the second.</p>
    <div id="sl3"></div>
    <div id="st3"></div>
    <p class="note">Only map → odom and odom → base_link change as the robot drives (from scan matching and wheel odometry); the joints change as the arm moves; everything else is static, from the robot's design and calibration. gripper → object at the grasp goes up through map, which is why the arm aims from a second look through base_link instead.</p>`;
  const sl = panel.querySelector("#sl3");
  ["q1", "q2", "q3"].forEach((lab, i) => slider(sl, { label: lab, min: -180, max: 180, step: 1, value: S3.q[i], unit: "°", decimals: 0, onInput: (v) => { S3.q[i] = v; refresh3(); stage.draw(); } }));
  slider(sl, { label: "base yaw", min: -180, max: 180, step: 1, value: S3.base[2], unit: "°", decimals: 0, onInput: (v) => { S3.base[2] = v; refresh3(); stage.draw(); } });
  caption.innerHTML = `<b>Tree</b>: each arrow is a transform from parent to child, labelled with where it comes from. <span style="color:${ORANGE}">Orange</span>: the chain between the two frames you picked.`;
  hint.textContent = "Click two frames";
  ptr = { down(p) { for (const [n, f] of Object.entries(FR)) { const c = L3v.pos(f); if (Math.abs(p[0] - c[0]) < 62 && Math.abs(p[1] - c[1]) < 13) { if (S3.pick === 0) { S3.a = n; S3.pick = 1; } else { S3.b = n; S3.pick = 0; } refresh3(); stage.draw(); return; } } } };
  refresh3();
}
const L3v = {};
function draw3(s) {
  const ctx = s.ctx, top = 96, h = s.h - top - 20;
  L3v.pos = (f) => [20 + f.x * (s.w - 40), top + f.y * h * 1.05];
  const { pathA, pathB } = chainInfo(), onChain = new Set([...pathA, ...pathB]);
  ctx.font = "12px system-ui";
  for (const [n, f] of Object.entries(FR)) {
    if (!f.parent) continue;
    const a = L3v.pos(FR[f.parent]), b = L3v.pos(f), hot = onChain.has(n);
    ctx.strokeStyle = hot ? ORANGE : GREY; ctx.lineWidth = hot ? 3 : 1.3;
    ctx.beginPath(); ctx.moveTo(a[0], a[1] + 12); ctx.lineTo(b[0], b[1] - 12); ctx.stroke();
    ctx.fillStyle = hot ? ORANGE : "#6b7280"; ctx.fillText(f.src, (a[0] + b[0]) / 2 + 6, (a[1] + b[1]) / 2 + 4);
  }
  for (const [n, f] of Object.entries(FR)) {
    const c = L3v.pos(f), sel = n === S3.a || n === S3.b;
    ctx.fillStyle = sel ? (n === S3.a ? BLUE : GREEN) : "#fff"; ctx.strokeStyle = INK; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.roundRect(c[0] - 60, c[1] - 12, 120, 24, 6); ctx.fill(); ctx.stroke();
    ctx.fillStyle = sel ? "#fff" : INK; ctx.textAlign = "center"; ctx.fillText(n, c[0], c[1] + 4); ctx.textAlign = "left";
  }
  ctx.fillStyle = "#6b7280"; ctx.fillText(S3.pick ? "now click the frame to look at" : `from ${S3.a} (blue) to ${S3.b} (green)`, 20, top - 6);
}

// ==========================================================================
let ptr = { down() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => { ptr.down(pos(e)); if (ptr.move) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => ptr.move && ptr.move(pos(e)));
canvas.addEventListener("pointerup", (e) => ptr.up && ptr.up(pos(e)));

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Mission", "Reach", "Tree"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#reach": 1, "#tree": 2 }[location.hash] ?? 0);
reportHeight();
