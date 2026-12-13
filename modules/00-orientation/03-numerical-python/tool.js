// NumPy Lab: Lesson 0.3
//   Tab 1  "Broadcasting"    two shapes, stretched into the result, or the error
//   Tab 2  "Masks"           a live lidar scan as arrays: the range limits, the mask, the points and the map cells
//   Tab 3  "Loop vs array"   a trajectory by a loop of Euler steps and by two cumulative sums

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
const code = (s) => `<div style="margin:.35rem 0;font:12px/1.45 ui-monospace,monospace;background:var(--paper-2);padding:.45rem .55rem;border-radius:6px;white-space:pre-wrap">${s}</div>`;
let gen = 0;
function startLoop(fn) { const my = ++gen; let last = performance.now(); const frame = (t) => { if (my !== gen) return; const dt = Math.max(0, Math.min(0.1, (t - last) / 1000)); last = t; if (fn(dt) === false) { gen++; stage.draw(); return; } stage.draw(); requestAnimationFrame(frame); }; requestAnimationFrame(frame); }
function stopLoop() { gen++; }

// ==========================================================================
// Tab 1: broadcasting

const S1 = { ar: 4, ac: 3, br: 1, bc: 3 };      // br = 0 means b is 1-D with bc elements
const shapeTxt = (r, c) => (r === 0 ? `(${c},)` : `(${r}, ${c})`);
function broadcast() {
  // compare from the right: columns, then rows (a missing dimension counts as 1)
  const A = [S1.ar, S1.ac], B = [S1.br === 0 ? 1 : S1.br, S1.bc];
  const out = [], why = [];
  for (const k of [1, 0]) {
    const a = A[k], b = B[k], nm = k ? "last" : "first";
    if (a === b) { out[k] = a; why.push(`${nm} sizes ${a} and ${b}: equal`); }
    else if (a === 1 || b === 1) { out[k] = Math.max(a, b); why.push(`${nm} sizes ${a} and ${b}: the 1 is stretched to ${Math.max(a, b)}`); }
    else { why.push(`${nm} sizes ${a} and ${b}: neither is 1, so they can't be matched`); return { ok: false, why }; }
  }
  if (S1.br === 0) why.push("b has no first dimension: it counts as 1");
  return { ok: true, out, why };
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Broadcasting</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Set the shapes of <b>a</b> and <b>b</b> and compute <code>a − b</code>. Shapes are compared from the right: each pair of sizes must be equal, or one must be 1. A size of 1 (or a missing dimension) is stretched to match.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "a\u00a0rows", min: 1, max: 6, step: 1, value: S1.ar, decimals: 0, onInput: (v) => { S1.ar = v; refresh1(); stage.draw(); } });
  slider(sl, { label: "a\u00a0cols", min: 1, max: 5, step: 1, value: S1.ac, decimals: 0, onInput: (v) => { S1.ac = v; refresh1(); stage.draw(); } });
  slider(sl, { label: "b\u00a0rows", min: 0, max: 6, step: 1, value: S1.br, decimals: 0, onInput: (v) => { S1.br = v; refresh1(); stage.draw(); } });
  slider(sl, { label: "b\u00a0cols", min: 1, max: 5, step: 1, value: S1.bc, decimals: 0, onInput: (v) => { S1.bc = v; refresh1(); stage.draw(); } });
  const b = panel.querySelector("#b1");
  const preset = (lab, v) => button(b, lab, () => { Object.assign(S1, v); buildTab1(); stage.draw(); });
  preset("points − position", { ar: 6, ac: 2, br: 0, bc: 2 });
  preset("column × row", { ar: 5, ac: 1, br: 1, bc: 4 });
  preset("the classic mistake", { ar: 6, ac: 2, br: 0, bc: 6 });
  caption.innerHTML = `<b>Broadcasting</b>: solid cells are real data; pale cells are stretched copies NumPy pretends are there (it doesn't copy anything).`;
  hint.textContent = "Change the shapes";
  ptr = { down() {} };
  refresh1();
}
function refresh1() {
  const el = panel.querySelector("#st1"); if (!el) return;
  const r = broadcast();
  el.innerHTML = code(`a.shape = ${shapeTxt(S1.ar, S1.ac)}\nb.shape = ${shapeTxt(S1.br, S1.bc)}\n(a - b).shape = ${r.ok ? shapeTxt(r.out[0], r.out[1]) : "ValueError: operands could not be\n  broadcast together"}`) +
    `<ul style="font-size:.8rem;padding-left:1.1rem;margin:.3rem 0">${r.why.map((w) => `<li>${w}</li>`).join("")}</ul>`;
}
function grid(ctx, x, y, rows, cols, real, col, cell, label) {
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
    const isReal = i < real[0] && j < real[1];
    ctx.fillStyle = isReal ? col : col + "33"; ctx.fillRect(x + j * cell, y + i * cell, cell - 3, cell - 3);
    if (!isReal) { ctx.strokeStyle = col; ctx.setLineDash([3, 3]); ctx.strokeRect(x + j * cell + 0.5, y + i * cell + 0.5, cell - 4, cell - 4); ctx.setLineDash([]); }
  }
  ctx.fillStyle = INK; ctx.font = "bold 13px system-ui"; ctx.fillText(label, x, y - 10);
}
function draw1(s) {
  const ctx = s.ctx, top = 130, cell = Math.min(44, (s.w - 160) / 18), r = broadcast();
  const R = r.ok ? r.out : [Math.max(S1.ar, S1.br || 1), Math.max(S1.ac, S1.bc)];
  const x0 = 30, gap = cell * 2;
  grid(ctx, x0, top, r.ok ? R[0] : S1.ar, r.ok ? R[1] : S1.ac, [S1.ar, S1.ac], BLUE, cell, `a ${shapeTxt(S1.ar, S1.ac)}`);
  const xb = x0 + (r.ok ? R[1] : S1.ac) * cell + gap;
  ctx.fillStyle = INK; ctx.font = "bold 28px system-ui"; ctx.fillText("−", xb - gap * 0.7, top + cell * 1.3);
  grid(ctx, xb, top, r.ok ? R[0] : Math.max(1, S1.br), r.ok ? R[1] : S1.bc, [Math.max(1, S1.br), S1.bc], ORANGE, cell, `b ${shapeTxt(S1.br, S1.bc)}`);
  const xr = xb + (r.ok ? R[1] : S1.bc) * cell + gap;
  ctx.fillStyle = INK; ctx.font = "bold 28px system-ui"; ctx.fillText("=", xr - gap * 0.7, top + cell * 1.3);
  if (r.ok) grid(ctx, xr, top, R[0], R[1], R, GREEN, cell, `result ${shapeTxt(R[0], R[1])}`);
  else { ctx.fillStyle = RED; ctx.font = "bold 15px system-ui"; ctx.fillText("ValueError: shapes don't broadcast", xr, top + cell); ctx.font = "13px system-ui"; ctx.fillText(`${S1.ac} columns can't meet ${S1.bc}`, xr, top + cell + 22); }
  // the rule, drawn as right-aligned shapes
  const ry = top + Math.max(6, R[0]) * cell + 60;
  ctx.font = "15px ui-monospace, monospace"; ctx.fillStyle = INK;
  const pad = (t) => t.padStart(12);
  ctx.fillText(pad(`(${S1.ar}, ${S1.ac})`) + "   a", 30, ry);
  ctx.fillText(pad(S1.br === 0 ? `(${S1.bc})` : `(${S1.br}, ${S1.bc})`) + "   b, lined up on the right", 30, ry + 22);
  ctx.fillStyle = r.ok ? GREEN : RED; ctx.fillText(pad(r.ok ? `(${R[0]}, ${R[1]})` : "error") + "   a − b", 30, ry + 44);
}

// ==========================================================================
// Tab 2: masks

const WALLS = [[0, 0, 6, 0], [6, 0, 6, 4], [6, 4, 0, 4], [0, 4, 0, 0], [2, 1.2, 2.8, 1.2], [2.8, 1.2, 2.8, 2], [2.8, 2, 2, 2], [2, 2, 2, 1.2], [4.2, 2.6, 5.2, 3.2]];
const S2 = { rmin: 0.15, rmax: 5.0, drop: 0.08, mode: 1, pose: [1.0, 3.0, 0.5], t: 0, hits: new Int32Array(60 * 40), scan: null, r: rng(3) };
function raycast(ox, oy, a) {
  const dx = Math.cos(a), dy = Math.sin(a); let best = Infinity;
  for (const [x0, y0, x1, y1] of WALLS) { const ex = x1 - x0, ey = y1 - y0, den = dx * ey - dy * ex; if (Math.abs(den) < 1e-12) continue; const ax = x0 - ox, ay = y0 - oy, t = (ax * ey - ay * ex) / den, u = (ax * dy - ay * dx) / den; if (t > 1e-9 && u >= 0 && u <= 1 && t < best) best = t; }
  return best;
}
function takeScan() {
  const [x, y, th] = S2.pose, r = [], ang = [];
  for (let k = 0; k < 360; k++) { const a = -Math.PI + (k * Math.PI) / 180; ang.push(a); let v = raycast(x, y, th + a) + 0.01 * S2.r.n(); if (S2.r.u() < S2.drop) v = NaN; if (v > 7) v = Infinity; r.push(v); }
  const valid = r.map((v) => Number.isFinite(v) && v >= S2.rmin && v <= S2.rmax);
  const c = Math.cos(th), s = Math.sin(th), world = [];
  r.forEach((v, k) => { if (valid[k]) { const px = v * Math.cos(ang[k]), py = v * Math.sin(ang[k]); world.push([x + c * px - s * py, y + s * px + c * py]); } });
  const cells = world.map((p) => [Math.floor(p[0] / 0.1), Math.floor(p[1] / 0.1)]).filter(([i, j]) => i >= 0 && i < 60 && j >= 0 && j < 40);
  if (S2.mode === 1) for (const [i, j] of cells) S2.hits[j * 60 + i]++;
  else { const seen = new Set(cells.map(([i, j]) => j * 60 + i)); for (const c2 of seen) S2.hits[c2]++; }
  S2.scan = { r, valid, world, cells: cells.length };
}
function refresh2() {
  const el = panel.querySelector("#st2"); if (!el || !S2.scan) return;
  const sc = S2.scan, nv = sc.valid.filter(Boolean).length, ninf = sc.r.filter((v) => v === Infinity).length, nnan = sc.r.filter((v) => Number.isNaN(v)).length;
  let tot = 0, cellsHit = 0; for (const h of S2.hits) { tot += h; if (h) cellsHit++; }
  el.innerHTML = code(`ranges.shape          (360,)   ${nnan} nan, ${ninf} inf\nvalid = valid_mask(ranges, ${num(S2.rmin, 2)}, ${num(S2.rmax, 1)})\nvalid.sum()           ${nv}\npts = ranges_to_points(...)[valid]\npts.shape             (${nv}, 2)\nworld = transform_points(pose, pts)\nworld.shape           (${nv}, 2)\ni, j, inside = grid_cells(world, ...)\n${S2.mode ? "np.add.at(hits, (j[inside], i[inside]), 1)" : "hits[j[inside], i[inside]] += 1"}\nhits.sum()            ${tot}   in ${cellsHit} cells`);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>A scan as arrays</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The robot drives round the room, scanning 360 beams 5 times a second. The mask keeps finite ranges between the limits; the kept points are transformed into the room and counted into 10 cm cells.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="k2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <p class="note">Raise <b>r min</b> past 1 m and the robot goes blind near walls; lower <b>r max</b> and the far walls vanish. With <code>+=</code>, a cell hit by several beams in one scan counts once: walls seen head-on (many beams per cell) end up undercounted.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "r\u00a0min", min: 0, max: 2, step: 0.05, value: S2.rmin, unit: " m", decimals: 2, onInput: (v) => { S2.rmin = v; } });
  slider(sl, { label: "r\u00a0max", min: 0.5, max: 7, step: 0.1, value: S2.rmax, unit: " m", decimals: 1, onInput: (v) => { S2.rmax = v; } });
  slider(sl, { label: "dropout", min: 0, max: 0.6, step: 0.02, value: S2.drop, decimals: 2, onInput: (v) => { S2.drop = v; } });
  segmented(panel.querySelector("#k2"), ["hits[j, i] += 1", "np.add.at"], S2.mode, (i) => { S2.mode = i; S2.hits.fill(0); });
  button(panel.querySelector("#b2"), "Clear the map", () => { S2.hits.fill(0); }, { primary: true });
  caption.innerHTML = `<b>Masks</b>: <span style="color:${ORANGE}">kept</span> points and the beams the mask dropped (grey); right: hits per cell.`;
  hint.textContent = "Drag the range limits";
  ptr = { down() {} };
  let acc = 0;
  startLoop((dt) => {
    S2.t += dt; acc += dt;
    const u = S2.t * 0.25, x = 3 + 2.2 * Math.cos(u), y = 2 + 1.25 * Math.sin(2 * u) * 0.9 + 0.2 * Math.sin(u);
    const dx = -2.2 * Math.sin(u), dy = 2.25 * Math.cos(2 * u) + 0.2 * Math.cos(u);
    S2.pose = [x, Math.max(0.5, Math.min(3.5, y)), Math.atan2(dy, dx)];
    if (acc > 0.2) { acc = 0; takeScan(); refresh2(); }
    return true;
  });
}
function draw2(s) {
  const ctx = s.ctx, top = 100, k = Math.min((s.w / 2 - 30) / 6, (s.h - top - 30) / 4), ox = 15, oy = top + 4 * k, ox2 = ox + 6 * k + 25;
  const P = (x, y, o = ox) => [o + x * k, oy - y * k];
  // the hit map
  let mx = 1; for (const h of S2.hits) mx = Math.max(mx, h);
  for (let j = 0; j < 40; j++) for (let i = 0; i < 60; i++) { const h = S2.hits[j * 60 + i]; if (!h) continue; const g = Math.round(235 - 200 * Math.min(1, h / (0.6 * mx))); ctx.fillStyle = `rgb(${g},${g},${g})`; const c = P(i * 0.1, (j + 1) * 0.1, ox2); ctx.fillRect(c[0], c[1], 0.1 * k + 0.5, 0.1 * k + 0.5); }
  ctx.strokeStyle = GREY; ctx.strokeRect(ox2, top, 6 * k, 4 * k);
  ctx.fillStyle = INK; ctx.font = "12px system-ui"; ctx.fillText("hits per 10 cm cell", ox2, top - 8);
  // the room and the scan
  ctx.strokeStyle = INK; ctx.lineWidth = 2.5; for (const [x0, y0, x1, y1] of WALLS) { ctx.beginPath(); ctx.moveTo(...P(x0, y0)); ctx.lineTo(...P(x1, y1)); ctx.stroke(); }
  const sc = S2.scan; if (!sc) return;
  const [x, y, th] = S2.pose, c0 = P(x, y);
  ctx.lineWidth = 1;
  sc.r.forEach((v, kk) => { if (sc.valid[kk]) return; const a = th - Math.PI + (kk * Math.PI) / 180, L = Number.isFinite(v) ? Math.min(v, 7) : 0.6; ctx.strokeStyle = "rgba(154,162,173,.45)"; ctx.beginPath(); ctx.moveTo(...c0); ctx.lineTo(c0[0] + L * k * Math.cos(a), c0[1] - L * k * Math.sin(a)); ctx.stroke(); });
  ctx.fillStyle = ORANGE; for (const p of sc.world) { const c = P(...p); ctx.fillRect(c[0] - 1.5, c[1] - 1.5, 3, 3); }
  ctx.strokeStyle = "rgba(36,87,214,.35)"; ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.arc(c0[0], c0[1], S2.rmin * k, 0, 7); ctx.stroke(); ctx.beginPath(); ctx.arc(c0[0], c0[1], S2.rmax * k, 0, 7); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = BLUE; ctx.beginPath(); ctx.arc(c0[0], c0[1], 6, 0, 7); ctx.fill();
  ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...c0); ctx.lineTo(c0[0] + 14 * Math.cos(th), c0[1] - 14 * Math.sin(th)); ctx.stroke();
}

// ==========================================================================
// Tab 3: loop vs array

const S3 = { k: 60, dt: 0.1, variant: 0 };
const N3 = 120;
const V3 = Array.from({ length: N3 }, (_, i) => 0.5 + 0.2 * Math.sin(i / 9));
const W3 = Array.from({ length: N3 }, (_, i) => 0.9 * Math.sin(i / 14) + 0.2);
function loopTraj(dt, turnFirst) {
  const out = [[0, 0, 0]]; let p = [0, 0, 0];
  for (let i = 0; i < N3; i++) { if (turnFirst) { const th = p[2] + W3[i] * dt; p = [p[0] + V3[i] * dt * Math.cos(th), p[1] + V3[i] * dt * Math.sin(th), th]; } else p = [p[0] + V3[i] * dt * Math.cos(p[2]), p[1] + V3[i] * dt * Math.sin(p[2]), p[2] + W3[i] * dt]; out.push(p); }
  return out;
}
function cumsumTraj(dt) {
  const th = [0]; for (let i = 0; i < N3; i++) th.push(th[i] + W3[i] * dt);           // theta = cumsum(w dt)
  const x = [0], y = [0]; for (let i = 0; i < N3; i++) { x.push(x[i] + V3[i] * dt * Math.cos(th[i])); y.push(y[i] + V3[i] * dt * Math.sin(th[i])); } // cumsum(v dt cos th[:-1])
  return th.map((t, i) => [x[i], y[i], t]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>A trajectory without a loop</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">120 commands (v, ω) drive a robot. Blue: a loop of Euler steps. Orange: two cumulative sums. Drag <b>step</b> to compare them pose by pose.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="k3"></div>
    <div id="st3"></div>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "step", min: 0, max: N3, step: 1, value: S3.k, decimals: 0, onInput: (v) => { S3.k = v; refresh3(); stage.draw(); } });
  slider(sl, { label: "dt", min: 0.02, max: 0.5, step: 0.02, value: S3.dt, unit: " s", decimals: 2, onInput: (v) => { S3.dt = v; refresh3(); stage.draw(); } });
  segmented(panel.querySelector("#k3"), ["loop: move, then turn", "loop: turn, then move"], S3.variant, (i) => { S3.variant = i; refresh3(); stage.draw(); });
  caption.innerHTML = `<b>Loop vs array</b>: the same commands integrated two ways; bottom: the arrays v, ω and the cumulative heading.`;
  hint.textContent = "Drag the step";
  ptr = { down() {} };
  refresh3();
}
function refresh3() {
  const el = panel.querySelector("#st3"); if (!el) return;
  const L = loopTraj(S3.dt, S3.variant === 1), C = cumsumTraj(S3.dt), k = S3.k;
  let worst = 0; for (let i = 0; i <= N3; i++) worst = Math.max(worst, Math.hypot(L[i][0] - C[i][0], L[i][1] - C[i][1]));
  el.innerHTML = code(`th = th0 + concat([0], cumsum(w * dt))\nx  = x0 + concat([0], cumsum(v * dt * cos(th[:-1])))\ny  = y0 + concat([0], cumsum(v * dt * sin(th[:-1])))`) +
    `<p style="font-size:.82rem;margin:.3rem 0">pose ${k}: loop (${num(L[k][0], 3)}, ${num(L[k][1], 3)}), arrays (${num(C[k][0], 3)}, ${num(C[k][1], 3)})<br>
    largest difference over the whole path: <b style="color:${worst < 1e-9 ? GREEN : RED}">${worst < 1e-9 ? worst.toExponential(1) + " m: the same" : num(worst, 3) + " m"}</b></p>
    <p class="note">${S3.variant ? "Turning first moves along the <i>new</i> heading: a different Euler method. The arrays match it with cos(th[1:]) instead of cos(th[:-1]). The gap shrinks with dt: both converge to the same exact path." : "Moving first, then turning, is exactly what the cumulative sums compute: no difference beyond rounding, for any dt."}</p>`;
}
function draw3(s) {
  const ctx = s.ctx, top = 100, L = loopTraj(S3.dt, S3.variant === 1), C = cumsumTraj(S3.dt);
  const all = [...L, ...C]; const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const ph = s.h - top - 150, k = Math.min((s.w - 60) / Math.max(1e-6, x1 - x0), ph / Math.max(1e-6, y1 - y0)) * 0.95;
  const P = (x, y) => [30 + (x - x0) * k, top + ph - (y - y0) * k];
  const line = (tr, col, w, n) => { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath(); tr.slice(0, n + 1).forEach((p, i) => (i ? ctx.lineTo(...P(p[0], p[1])) : ctx.moveTo(...P(p[0], p[1])))); ctx.stroke(); };
  line(L, "rgba(36,87,214,.25)", 1, N3); line(C, "rgba(217,130,43,.25)", 1, N3);
  line(L, BLUE, 4, S3.k); line(C, ORANGE, 2, S3.k);
  for (const [tr, col] of [[L, BLUE], [C, ORANGE]]) { const p = tr[S3.k], c = P(p[0], p[1]); ctx.fillStyle = col; ctx.beginPath(); ctx.arc(c[0], c[1], 5, 0, 7); ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...c); ctx.lineTo(c[0] + 16 * Math.cos(p[2]), c[1] - 16 * Math.sin(p[2])); ctx.stroke(); }
  // the arrays as strips
  const sy = top + ph + 30, bw = (s.w - 90) / N3;
  const strip = (arr, y, lab, col, scale) => { ctx.fillStyle = INK; ctx.font = "11px ui-monospace, monospace"; ctx.fillText(lab, 4, y + 12); arr.forEach((v, i) => { ctx.fillStyle = i < S3.k ? col : col + "44"; const h = Math.max(-16, Math.min(16, v * scale)); ctx.fillRect(60 + i * bw, y + 16 - Math.max(0, h), Math.max(1, bw - 0.5), Math.abs(h)); }); };
  strip(V3, sy, "v", GREEN, 20); strip(W3, sy + 38, "w", PURPLE, 14);
  const th = C.map((p) => p[2]).slice(1);
  const m = Math.max(...th.map(Math.abs)) || 1; strip(th, sy + 76, "cumsum", ORANGE, 15 / m);
}

// ==========================================================================
let ptr = { down() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => ptr.down(pos(e)));

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Broadcasting", "Masks", "Loop vs array"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#masks": 1, "#loop": 2 }[location.hash] ?? 0);
reportHeight();
