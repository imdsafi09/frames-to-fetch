// MCL Lab: Lesson 9.5
//   Tab 1  "Corridor"      a 1D particle filter step by step: move, weigh, resample; the belief splits and merges
//   Tab 2  "Localisation"  Monte Carlo localisation in the lesson's two-room map, with tempering, augmented MCL,
//                          KLD-sampling, scatter and kidnap
//   Tab 3  "Resampling"    systematic comb against multinomial pointers, and the copies each particle gets

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 30, center: [10, 4], minScale: 2 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK = "#1b1f24", INK2 = "#4a525c", GREY = "#9aa2ad", RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", BROWN = "#8a5a2b";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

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
function systematic(w, u0, n) {
  const out = new Int32Array(n);
  let c = w[0], i = 0;
  for (let k = 0; k < n; k++) {
    const p = (u0 + k) / n;
    while (p >= c && i < w.length - 1) c += w[++i];
    out[k] = i;
  }
  return out;
}
function ess(w) { let s = 0; for (const v of w) s += v * v; return 1 / s; }
function normalizeLog(lw) {
  let m = -Infinity;
  for (const v of lw) if (v > m) m = v;
  let s = 0;
  const w = new Float64Array(lw.length);
  for (let i = 0; i < lw.length; i++) { w[i] = Math.exp(lw[i] - m); s += w[i]; }
  for (let i = 0; i < w.length; i++) w[i] /= s;
  return w;
}

// ==========================================================================
// Tab 1: corridor

const L1 = 20, DOORS = [2.5, 5, 11, 16.5], DW = 1.0;
const modL = (x) => ((x % L1) + L1) % L1;
const atDoor = (x) => DOORS.some((d) => Math.abs(modL(x) - d) < DW / 2);
const t1 = { N: 150, rel: 0.8, play: 1, seed: 4, st: null, fit: true };
function reset1() {
  const g = gauss(t1.seed), N = t1.N, P = new Float64Array(N);
  for (let i = 0; i < N; i++) P[i] = g.u() * L1;
  t1.st = { g, x: 7.7, P, w: new Float64Array(N).fill(1 / N), phase: 0, tA: 0, z: null, k: 0, resampled: false };
}
function step1() {
  const S = t1.st, g = S.g, N = S.P.length;
  if (S.phase === 0) {
    S.x = modL(S.x + 1 + 0.1 * g());
    for (let i = 0; i < N; i++) S.P[i] = modL(S.P[i] + 1 + 0.25 * g());
    S.z = null; S.resampled = false; S.phase = 1;
  } else if (S.phase === 1) {
    S.z = atDoor(S.x) ? g.u() < t1.rel : g.u() < 0.1;
    const lw = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const d = atDoor(S.P[i]), p = S.z ? (d ? t1.rel : 0.1) : (d ? 1 - t1.rel : 0.9);
      lw[i] = Math.log(Math.max(S.w[i], 1e-300)) + Math.log(p);
    }
    S.w = normalizeLog(lw);
    S.phase = 2;
  } else {
    if (ess(S.w) < N / 2) {
      const idx = systematic(S.w, g.u(), N);
      S.P = Float64Array.from(idx, (i) => S.P[i]);
      S.w = new Float64Array(N).fill(1 / N);
      S.resampled = true;
    }
    S.k++;
    S.phase = 0;
  }
  refresh1();
}
function refresh1() {
  const S = t1.st, N = S.P.length;
  let near = 0;
  for (let i = 0; i < N; i++) { const d = Math.abs(modL(S.P[i] - S.x + L1 / 2) - L1 / 2); if (d < 1) near += S.w[i]; }
  const ph = ["ready to move", "moved", `sensed: ${S.z ? "a door" : "wall"}`][S.phase];
  panel.querySelector("#st1").innerHTML = statRows([
    ["step", `${S.k}`, ph],
    ["N_eff", `${num(ess(S.w), 0)} of ${N}`, S.phase === 0 && S.resampled ? "resampled" : S.phase === 0 && S.k ? "not resampled (N_eff ≥ N/2)" : ""],
    ["weight within 1 m", num(near, 3), "of the true position"],
  ]);
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>A particle filter in a corridor</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A robot in a circular 20 m corridor with four doors moves about 1 m per step and senses "door" or "wall" (right with probability r at a door; a false "door" 10 % of the time at a wall). Every step: <b>move</b> each particle with its own noise, <b>weigh</b> it by the reading's likelihood, and <b>resample</b> when N_eff < N/2.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">The first "door" splits the cloud into four bumps, one per door. Moving and sensing again kills the bumps that don't fit the door spacing. Few particles (N = 20) can lose the right bump by chance; then the filter is confidently wrong.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "N", min: 20, max: 600, step: 10, value: t1.N, decimals: 0, onInput: (v) => { t1.N = v; reset1(); refresh1(); } });
  slider(sl, { label: "r", min: 0.5, max: 0.99, step: 0.01, value: t1.rel, decimals: 2, color: BROWN, onInput: (v) => { t1.rel = v; } });
  const b = panel.querySelector("#b1");
  const pb = button(b, t1.play ? "Pause" : "Play", () => { t1.play = 1 - t1.play; pb.textContent = t1.play ? "Pause" : "Play"; }, { primary: true });
  button(b, "Next phase", () => { step1(); stage.draw(); });
  button(b, "Restart", () => { t1.seed++; reset1(); refresh1(); });
  stage.handles = [];
  caption.innerHTML = `<b>Corridor</b>: the robot ▲, <span style="color:${BROWN}">doors</span>, <span style="color:${BLUE}">particles</span> (height = weight) and their histogram.`;
  hint.textContent = "Play, or step phase by phase";
  reset1(); refresh1();
  startLoop((dt) => { if (t1.play) { t1.st.tA += dt; if (t1.st.tA > 0.6) { t1.st.tA = 0; step1(); } } stage.draw(); });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -0.6, L1 + 0.6, -1.2, 8.5); }
  const S = t1.st, N = S.P.length;
  s.poly([[0, 0], [L1, 0], [L1, 0.5], [0, 0.5]], { fill: "#d7dbe0", stroke: INK2, width: 1 });
  for (const d of DOORS) s.poly([[d - DW / 2, 0], [d + DW / 2, 0], [d + DW / 2, 0.5], [d - DW / 2, 0.5]], { fill: BROWN, stroke: BROWN, alpha: 0.85 });
  for (let x = 0; x <= L1; x += 5) s.text([x, -0.6], `${x} m`, { color: "#6e7781", font: "11px system-ui", align: "center" });
  // particles: ticks with height ∝ weight
  for (let i = 0; i < N; i++) {
    const h = clamp(0.35 * S.w[i] * N, 0.04, 2.6);
    s.line([S.P[i], 1.1], [S.P[i], 1.1 + h], { color: BLUE, width: 1.2, alpha: 0.55 });
  }
  // weighted histogram of the belief
  const nb = 80, bw = L1 / nb, hist = new Float64Array(nb);
  for (let i = 0; i < N; i++) hist[Math.min(nb - 1, Math.floor(S.P[i] / bw))] += S.w[i];
  const hm = Math.max(0.06, ...hist), base = 4.3;
  s.line([0, base], [L1, base], { color: GREY, width: 1 });
  for (let b = 0; b < nb; b++) if (hist[b] > 0) s.poly([[b * bw, base], [(b + 1) * bw, base], [(b + 1) * bw, base + (3.6 * hist[b]) / hm], [b * bw, base + (3.6 * hist[b]) / hm]], { fill: BLUE, stroke: BLUE, alpha: 0.35, width: 0.5 });
  s.text([0, base + 3.95], "belief (weighted histogram)", { color: "#6e7781", font: "11px system-ui" });
  s.text([0, 3.85], "particles (height = weight)", { color: "#6e7781", font: "11px system-ui" });
  s.poly([[S.x, 1.0], [S.x - 0.25, 0.55], [S.x + 0.25, 0.55]], { fill: INK, stroke: INK });
  if (S.z !== null && S.phase >= 1) s.text([S.x, -1.15], S.z ? "“door!”" : "“wall”", { color: S.z ? BROWN : INK2, font: "bold 12px system-ui", align: "center" });
  s.line([S.x, base], [S.x, base + 3.7], { color: INK, width: 1, dash: [3, 4] });
}

// ==========================================================================
// Tab 2: localisation

const RES = 0.1, MW = 14, MH = 9, ROWS = 90, COLS = 140, ZMAX = 8, SIGH = 0.3, PR = 0.1, NB = 36;
const BOXES = [[0, 0, MW, 0.2], [0, MH - 0.2, MW, MH], [0, 0, 0.2, MH], [MW - 0.2, 0, MW, MH], [6, 0, 6.2, 3.5], [6, 5.5, 6.2, MH], [9, 5, MW, 5.2],
  [1.5, 6, 3, 7.5], [3.5, 1, 4.2, 2.2], [10, 1.5, 11, 2.5], [12, 6.5, 13.2, 7], [8, 7, 8.4, 7.4]];
const WP = [[2, 3], [4.5, 4.5], [7.5, 4.5], [7.5, 8], [11.3, 8], [11.3, 6], [13.1, 5.9], [9, 6], [7.5, 6], [7.5, 3], [8.5, 1], [12.8, 1], [12.8, 3.8], [9, 3.8], [7.5, 4.5], [4.5, 4.5], [4.5, 8.2], [1, 8.2], [1, 4]];
const ANG = Array.from({ length: NB }, (_, i) => -Math.PI + (2 * Math.PI * i) / NB);
let GRID = null, DF = null, FREE = null, DFMAX = 0;
function buildMap() {
  if (GRID) return;
  GRID = new Uint8Array(ROWS * COLS);
  for (const [x0, y0, x1, y1] of BOXES) for (let i = Math.round(y0 / RES); i < Math.round(y1 / RES); i++) for (let j = Math.round(x0 / RES); j < Math.round(x1 / RES); j++) GRID[i * COLS + j] = 1;
  const occ = [];
  for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) if (GRID[i * COLS + j]) occ.push(i, j);
  DF = new Float32Array(ROWS * COLS);
  for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) {
    let m = 1e9;
    for (let k = 0; k < occ.length; k += 2) { const a = occ[k] - i, b = occ[k + 1] - j, d = a * a + b * b; if (d < m) m = d; }
    DF[i * COLS + j] = Math.sqrt(m) * RES;
    if (DF[i * COLS + j] > DFMAX) DFMAX = DF[i * COLS + j];
  }
  FREE = [];
  for (let c = 0; c < ROWS * COLS; c++) if (DF[c] > 0.25) FREE.push(c);
}
function raycast(x, y, th) {
  const c = Math.cos(th), s = Math.sin(th);
  for (let r = 0; r < ZMAX; r += RES / 4) {
    const j = Math.floor((x + r * c) / RES), i = Math.floor((y + r * s) / RES);
    if (i < 0 || j < 0 || i >= ROWS || j >= COLS || GRID[i * COLS + j]) return r;
  }
  return ZMAX;
}
const t2 = { N: 2000, lg: -1, aug: true, kld: false, seed: 1, st: null, fit: true, speed: 2 };
function uniformInto(S, i) {
  const c = FREE[Math.floor(S.g.u() * FREE.length)];
  S.px[i] = ((c % COLS) + S.g.u()) * RES; S.py[i] = (Math.floor(c / COLS) + S.g.u()) * RES; S.pt[i] = (2 * S.g.u() - 1) * Math.PI;
}
function scatter2() {
  const S = t2.st, n = t2.kld ? 10000 : t2.N;
  S.px = new Float64Array(n); S.py = new Float64Array(n); S.pt = new Float64Array(n);
  S.w = new Float64Array(n).fill(1 / n); S.fresh = new Uint8Array(n);
  for (let i = 0; i < n; i++) uniformInto(S, i);
  S.ws = S.wf = null;
}
function reset2() {
  buildMap();
  const g = gauss(500 + t2.seed);
  t2.st = { g, x: [2, 3, 0.5], wi: 1, k: 0, acc: 0, z: null, est: [0, 0, 0], spread: 0, inj: 0, injAvg: 0, err: [] };
  scatter2();
}
function kidnap2() {
  const S = t2.st;
  let far = 0, fd = -1;
  WP.forEach((p, j) => { const d = Math.hypot(p[0] - S.x[0], p[1] - S.x[1]); if (d > fd) { fd = d; far = j; } });
  const nx = WP[(far + 1) % WP.length];
  S.x = [WP[far][0], WP[far][1], Math.atan2(nx[1] - WP[far][1], nx[0] - WP[far][0])];
  S.wi = (far + 1) % WP.length;
}
function step2() {
  const S = t2.st, g = S.g, DT = 0.1;
  // the truth
  let tgt = WP[S.wi];
  if (Math.hypot(tgt[0] - S.x[0], tgt[1] - S.x[1]) < 0.3) { S.wi = (S.wi + 1) % WP.length; tgt = WP[S.wi]; }
  const he = wrap(Math.atan2(tgt[1] - S.x[1], tgt[0] - S.x[0]) - S.x[2]);
  const u = [Math.abs(he) < 0.8 ? 0.5 : 0.1, clamp(2 * he, -1, 1)];
  const v = u[0] + 0.05 * g(), om = u[1] + 0.05 * g();
  S.x = [S.x[0] + v * DT * Math.cos(S.x[2]), S.x[1] + v * DT * Math.sin(S.x[2]), wrap(S.x[2] + om * DT)];
  // predict
  const n = S.px.length;
  for (let i = 0; i < n; i++) {
    const vi = u[0] + 0.2 * g(), wi = u[1] + 0.2 * g(), th = S.pt[i];
    S.px[i] += vi * DT * Math.cos(th); S.py[i] += vi * DT * Math.sin(th); S.pt[i] = wrap(th + wi * DT);
  }
  S.k++;
  if (S.k % 5 === 0) {
    // scan
    S.z = ANG.map((a) => { let r = raycast(S.x[0], S.x[1], S.x[2] + a); if (r < ZMAX) r += 0.03 * g(); if (g.u() < 0.05) r = g.u() * ZMAX; return clamp(r, 0, ZMAX); });
    const gam = Math.pow(10, t2.lg), lw = new Float64Array(n);
    const norm = Math.log(1 / (Math.sqrt(2 * Math.PI) * SIGH)), pr = PR / ZMAX;
    let wavg = 0;
    for (let i = 0; i < n; i++) {
      let ll = 0;
      const x = S.px[i], y = S.py[i], th = S.pt[i];
      for (let b = 0; b < NB; b++) {
        const r = S.z[b];
        if (r >= ZMAX) continue;
        const ex = x + r * Math.cos(th + ANG[b]), ey = y + r * Math.sin(th + ANG[b]);
        const jj = Math.floor(ex / RES), ii = Math.floor(ey / RES);
        const d = ii >= 0 && jj >= 0 && ii < ROWS && jj < COLS ? DF[ii * COLS + jj] : DFMAX;
        ll += Math.log((1 - PR) * Math.exp(norm - (0.5 * d * d) / (SIGH * SIGH)) + pr);
      }
      const jp = Math.floor(x / RES), ip = Math.floor(y / RES);
      if (ip < 0 || jp < 0 || ip >= ROWS || jp >= COLS || GRID[ip * COLS + jp]) ll -= 1000;
      wavg += S.w[i] * Math.exp(ll / NB);
      lw[i] = Math.log(Math.max(S.w[i], 1e-300)) + gam * ll;
    }
    S.ws = S.ws === null ? wavg : S.ws + 0.02 * (wavg - S.ws);
    S.wf = S.wf === null ? wavg : S.wf + 0.3 * (wavg - S.wf);
    S.w = normalizeLog(lw);
    S.fresh = new Uint8Array(n);
    const pNew = t2.aug ? Math.max(0, 1 - S.wf / S.ws) : 0;
    S.inj = pNew;
    S.injAvg = 0.95 * S.injAvg + 0.05 * pNew;
    const take = (idx, m) => {
      const px = new Float64Array(m), py = new Float64Array(m), pt = new Float64Array(m);
      for (let k = 0; k < m; k++) { px[k] = S.px[idx[k]]; py[k] = S.py[idx[k]]; pt[k] = S.pt[idx[k]]; }
      S.px = px; S.py = py; S.pt = pt; S.w = new Float64Array(m).fill(1 / m); S.fresh = new Uint8Array(m);
    };
    if (t2.kld) {
      const idx = systematic(S.w, g.u(), 10000);
      for (let k = idx.length - 1; k > 0; k--) { const j = Math.floor(g.u() * (k + 1)), t = idx[k]; idx[k] = idx[j]; idx[j] = t; }
      const bins = new Set();
      let c = 0, need = 300;
      while (c < idx.length) {
        const i = idx[c++];
        bins.add(`${Math.floor(S.px[i] / 0.5)},${Math.floor(S.py[i] / 0.5)},${Math.floor((S.pt[i] + Math.PI) / (Math.PI / 18))}`);
        const k = bins.size;
        if (k > 1) { const a = 2 / (9 * (k - 1)); need = Math.max(300, Math.ceil(((k - 1) / 0.1) * (1 - a + Math.sqrt(a) * 2.326) ** 3)); }
        if (c >= need) break;
      }
      take(idx, c);
    } else if (ess(S.w) < n / 2 || pNew > 0) {
      take(systematic(S.w, g.u(), n), n);
      const m = Math.round(pNew * n);
      for (let k = 0; k < m; k++) { const i = Math.floor(g.u() * n); uniformInto(S, i); S.fresh[i] = 1; }
    }
  }
  // estimate (fresh particles don't vote)
  let sw = 0, mx = 0, my = 0, sc = 0, ss = 0;
  const n2 = S.px.length;
  for (let i = 0; i < n2; i++) { if (S.fresh[i]) continue; const w = S.w[i]; sw += w; mx += w * S.px[i]; my += w * S.py[i]; sc += w * Math.cos(S.pt[i]); ss += w * Math.sin(S.pt[i]); }
  mx /= sw; my /= sw;
  let vv = 0;
  for (let i = 0; i < n2; i++) if (!S.fresh[i]) vv += S.w[i] * ((S.px[i] - mx) ** 2 + (S.py[i] - my) ** 2);
  S.est = [mx, my, Math.atan2(ss, sc)];
  S.spread = Math.sqrt(vv / sw);
  S.err.push(Math.hypot(mx - S.x[0], my - S.x[1]));
  if (S.err.length > 600) S.err.shift();
}
function refresh2() {
  const S = t2.st, e = S.err[S.err.length - 1] ?? 0;
  panel.querySelector("#st2").innerHTML = statRows([
    ["particles", `${S.px.length}`, t2.kld ? "KLD-sampling, 300 to 10 000" : `fixed N`],
    ["error", `<span style="color:${e < 0.5 ? GREEN : RED}">${num(e, 2)} m</span>`, `spread ${num(S.spread, 2)} m`],
    ["N_eff", num(ess(S.w), 0), `t = ${num(S.k / 10, 0)} s`],
    ["injected", t2.aug ? `${num(100 * S.inj, 1)} %` : "off", t2.aug ? `recent average ${num(100 * S.injAvg, 2)} %` : "augmented MCL off"],
  ]);
  if (S.err.length > 2) {
    const cv = panel.querySelector("#c2"), ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    cv.width = w * dpr; cv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const Lm = 34, T = 14, B = 16, Y = (v) => T + (1 - (Math.log10(clamp(v, 0.01, 20)) + 2) / 3.3) * (h - T - B), X = (i) => Lm + (i / 599) * (w - Lm - 8);
    ctx.font = "10px system-ui"; ctx.textAlign = "right";
    for (const v of [0.01, 0.1, 1, 10]) { ctx.strokeStyle = "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke(); ctx.fillStyle = "#6e7781"; ctx.fillText(String(v), Lm - 3, Y(v) + 3); }
    ctx.strokeStyle = RED; ctx.lineWidth = 1.4; ctx.beginPath();
    S.err.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.stroke();
    ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText("position error (m, log), last 60 s", Lm + 3, 10);
  }
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Monte Carlo localisation</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The lesson's map and robot: 36 lidar beams twice a second, odometry at 10 Hz. Particles start everywhere; the likelihood field (σ 0.3 m) is raised to the power γ. Running at 2× real time.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="tg2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="c2"></canvas>
    <p class="note">Set γ = 1 and scatter a few times: it localises fast but sometimes in the wrong place. Kidnap the robot with augmented MCL off: the cloud stays behind for good. Switch it on: random particles appear, and the cloud jumps to the robot. With KLD-sampling, watch the count fall from 10 000 to a few hundred.</p>`;
  const sl = panel.querySelector("#sl2");
  const nS = slider(sl, { label: "N", min: 100, max: 5000, step: 100, value: t2.N, decimals: 0, onInput: (v) => { t2.N = v; if (!t2.kld) scatter2(); } });
  slider(sl, { label: "log γ", min: -2, max: 0, step: 0.1, value: t2.lg, decimals: 1, color: ORANGE, onInput: (v) => { t2.lg = v; } });
  const tg = panel.querySelector("#tg2");
  segmented(tg, ["Plain MCL", "Augmented MCL"], t2.aug ? 1 : 0, (i) => { t2.aug = i === 1; });
  segmented(tg, ["Fixed N", "KLD-sampling"], t2.kld ? 1 : 0, (i) => { t2.kld = i === 1; nS.el.style.opacity = t2.kld ? 0.4 : 1; scatter2(); });
  const b = panel.querySelector("#b2");
  button(b, "Kidnap robot", () => kidnap2(), { primary: true });
  button(b, "Scatter particles", () => scatter2());
  button(b, "Restart", () => { t2.seed++; reset2(); });
  stage.handles = [];
  caption.innerHTML = `<b>MCL</b>: <span style="color:${BLUE}">particles</span>, the robot ●, its <span style="color:${RED}">lidar</span>, and the <span style="color:${ORANGE}">estimate ×</span>.`;
  hint.textContent = "Kidnap the robot; scatter the particles";
  reset2();
  let fr = 0;
  startLoop((dt) => { const S = t2.st; S.acc += dt * t2.speed; let n = 0; while (S.acc >= 0.1 && n++ < 4) { S.acc -= 0.1; step2(); } if (fr++ % 8 === 0) refresh2(); stage.draw(); });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -0.2, MW + 0.2, -0.2, MH + 0.2); }
  const S = t2.st, ctx = s.ctx;
  s.poly([[0, 0], [MW, 0], [MW, MH], [0, MH]], { fill: "#fbfbfc", stroke: GREY, width: 0.5 });
  for (const [x0, y0, x1, y1] of BOXES) s.poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], { fill: INK2, stroke: INK2, width: 0.5 });
  if (S.z) for (let b = 0; b < NB; b++) if (S.z[b] < ZMAX) s.line([S.x[0], S.x[1]], [S.x[0] + S.z[b] * Math.cos(S.x[2] + ANG[b]), S.x[1] + S.z[b] * Math.sin(S.x[2] + ANG[b])], { color: RED, width: 0.7, alpha: 0.45 });
  const n = S.px.length, stepD = Math.max(1, Math.floor(n / 3000));
  ctx.fillStyle = "rgba(36,87,214,.45)";
  for (let i = 0; i < n; i += stepD) {
    const [x, y] = s.toScreen([S.px[i], S.py[i]]);
    ctx.fillRect(x - 1.2, y - 1.2, 2.4, 2.4);
  }
  s.dot([S.x[0], S.x[1]], { r: 6, color: INK });
  s.line([S.x[0], S.x[1]], [S.x[0] + 0.5 * Math.cos(S.x[2]), S.x[1] + 0.5 * Math.sin(S.x[2])], { color: INK, width: 2.5 });
  const e = S.est, c = 7 / s.scale;
  s.line([e[0] - c, e[1] - c], [e[0] + c, e[1] + c], { color: ORANGE, width: 3 });
  s.line([e[0] - c, e[1] + c], [e[0] + c, e[1] - c], { color: ORANGE, width: 3 });
}

// ==========================================================================
// Tab 3: resampling

const t3 = { K: 12, M: 12, skew: 3, mode: 0, u0: 0.37, seed: 2, draws: null };
const pcol = (i) => `hsl(${(i * 360) / t3.K + 10}, 62%, 52%)`;
function weights3() {
  const g = gauss(700 + t3.seed);
  const w = Array.from({ length: t3.K }, () => Math.pow(g.u(), t3.skew) + 1e-3);
  const s = w.reduce((a, b) => a + b, 0);
  return w.map((v) => v / s);
}
function pointers3(w) {
  if (t3.mode === 0) return Array.from({ length: t3.M }, (_, k) => (t3.u0 + k) / t3.M);
  if (!t3.draws || t3.draws.length !== t3.M) { const g = gauss(900 + t3.seed * 31 + Date.now() % 997); t3.draws = Array.from({ length: t3.M }, () => g.u()).sort((a, b) => a - b); }
  return t3.draws;
}
function refresh3() {
  const w = weights3(), ptr = pointers3(w), c = new Array(t3.K).fill(0);
  for (const p of ptr) { let acc = 0, i = 0; while (i < t3.K - 1 && p >= acc + w[i]) acc += w[i++]; c[i]++; }
  t3.res = { w, ptr, c };
  const dev = Math.max(...c.map((v, i) => Math.abs(v - t3.M * w[i])));
  panel.querySelector("#st3").innerHTML = statRows([
    ["N_eff", `${num(ess(w), 2)} of ${t3.K}`, ""],
    ["particles lost", `${c.filter((v) => v === 0).length} of ${t3.K}`, `largest: ${Math.max(...c)} copies`],
    ["max |copies − M·w|", num(dev, 2), t3.mode === 0 ? "systematic: always < 1" : "multinomial: can be large"],
  ]);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Resampling</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The weights of ${t3.K} particles laid end to end on [0, 1). Each pointer picks the particle it lands on. <b>Systematic</b>: one random offset u₀ and a comb of M evenly spaced pointers. <b>Multinomial</b>: M independent random pointers.</p>
    <div class="btn-row" id="m3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">With the comb, every particle gets ⌊M·w⌋ or ⌈M·w⌉ copies, whatever u₀. Multinomial draws can skip a heavy particle or pile onto a light one: draw again a few times. Both are correct on average; the comb just adds less noise.</p>`;
  segmented(panel.querySelector("#m3"), ["Systematic", "Multinomial"], t3.mode, (i) => { t3.mode = i; t3.draws = null; u0s.el.style.opacity = i ? 0.4 : 1; refresh3(); stage.draw(); });
  const sl = panel.querySelector("#sl3"), up = () => { refresh3(); stage.draw(); };
  const u0s = slider(sl, { label: "u₀", min: 0, max: 0.99, step: 0.01, value: t3.u0, decimals: 2, color: RED, onInput: (v) => { t3.u0 = v; up(); } });
  slider(sl, { label: "M", min: 4, max: 40, step: 1, value: t3.M, decimals: 0, onInput: (v) => { t3.M = v; t3.draws = null; up(); } });
  slider(sl, { label: "skew", min: 0.5, max: 8, step: 0.5, value: t3.skew, decimals: 1, color: ORANGE, onInput: (v) => { t3.skew = v; t3.draws = null; up(); } });
  const b = panel.querySelector("#b3");
  button(b, "New weights", () => { t3.seed++; t3.draws = null; up(); }, { primary: true });
  button(b, "Draw again", () => { t3.draws = null; up(); });
  stage.handles = [];
  caption.innerHTML = `<b>Resampling</b>: weights (top), the cumulative strip with the <span style="color:${RED}">pointers</span>, and the copies each particle gets against M·w (dashed).`;
  hint.textContent = "Drag u₀; switch to multinomial and draw again";
  refresh3();
  stage.draw();
}
function draw3(s) {
  const { ctx, w: W, h: H } = s, R = t3.res;
  if (!R) return;
  const L = 50, Rr = W - 30, cw = (Rr - L) / t3.K;
  const sec = (H - 115) / 3, y1 = 92, y2 = y1 + sec + 10, y3 = y2 + sec * 0.7;
  ctx.font = "11px system-ui"; ctx.fillStyle = "#6e7781"; ctx.textAlign = "left";
  // weights
  const wm = Math.max(...R.w);
  ctx.fillText("weights", L, y1 - 8);
  R.w.forEach((v, i) => { const hh = ((sec - 20) * v) / wm; ctx.fillStyle = pcol(i); ctx.fillRect(L + i * cw + 4, y1 + sec - 20 - hh, cw - 8, hh); });
  // cumulative strip
  const sy = y2 + 26, sh = 26;
  ctx.fillStyle = "#6e7781"; ctx.fillText("cumulative weight, 0 to 1", L, y2 + 8);
  let acc = 0;
  R.w.forEach((v, i) => { ctx.fillStyle = pcol(i); ctx.fillRect(L + acc * (Rr - L), sy, v * (Rr - L), sh); ctx.strokeStyle = "#fff"; ctx.strokeRect(L + acc * (Rr - L), sy, v * (Rr - L), sh); acc += v; });
  ctx.strokeStyle = RED; ctx.fillStyle = RED; ctx.lineWidth = 1.6;
  for (const p of R.ptr) { const x = L + p * (Rr - L); ctx.beginPath(); ctx.moveTo(x, sy - 14); ctx.lineTo(x, sy + sh + 4); ctx.stroke(); ctx.beginPath(); ctx.moveTo(x, sy - 4); ctx.lineTo(x - 4, sy - 12); ctx.lineTo(x + 4, sy - 12); ctx.fill(); }
  // copies
  const cmax = Math.max(4, ...R.c, ...R.w.map((v) => t3.M * v)), by = y3 + sec + 20;
  ctx.fillStyle = "#6e7781"; ctx.fillText("copies after resampling (bars) and M·w (dashed)", L, y3 + 14);
  R.c.forEach((v, i) => {
    const hh = ((sec - 10) * v) / cmax;
    ctx.fillStyle = pcol(i); ctx.globalAlpha = 0.8; ctx.fillRect(L + i * cw + 6, by - hh, cw - 12, hh); ctx.globalAlpha = 1;
    const e = by - ((sec - 10) * t3.M * R.w[i]) / cmax;
    ctx.strokeStyle = INK; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(L + i * cw + 2, e); ctx.lineTo(L + (i + 1) * cw - 2, e); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = INK; ctx.textAlign = "center"; ctx.fillText(String(v), L + (i + 0.5) * cw, by + 14);
  });
  ctx.textAlign = "left";
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Corridor", "Localisation", "Resampling"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#localisation": 1, "#resampling": 2 }[location.hash] ?? 0);
reportHeight();
