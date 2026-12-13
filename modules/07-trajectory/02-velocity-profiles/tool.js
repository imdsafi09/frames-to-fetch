// Profile Lab: Lesson 7.2
//   Tab 1  "Profiles"  a trapezoid, an S-curve and a quintic within the same limits: position, velocity,
//                      acceleration and jerk linked to three moving carriages
//   Tab 2  "Shaping"   a springy payload carried 0.2 m by a trapezoid, an S-curve, and ZV / ZVD shaped trapezoids,
//                      with the design frequency and the payload's real frequency set apart
//   Tab 3  "Sync"      an XY gantry: each axis on its own fastest trapezoid, or both synchronised

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 200, center: [0, 0] });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const INK2 = "#4a525c", GREY = "#9aa2ad", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", PURPLE = "#7a4cc2", PINK = "#c94f7c";
let tab = 0;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// ------------------------------------------------------------------ loop, view, charts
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
function fitView(s, x0, x1, y0, y1, frac = 0.92) {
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
const niceTop = (v) => { if (!(v > 0)) return 1; const p = 10 ** Math.floor(Math.log10(v)), m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };
function chart(cv, { xmin, xmax, series, title = "", xlabel = "", cursor = null, sym = true, unit = "" }) {
  const { ctx, w, h } = sizeCanvas(cv);
  let top = 0;
  for (const s of series) for (const y of s.ys) if (Number.isFinite(y)) top = Math.max(top, Math.abs(y));
  top = niceTop(top * 1.05);
  const ymin = sym ? -top : 0, ymax = top;
  const Lm = 40, Bm = xlabel ? 16 : 6, T = 14;
  const X = (x) => Lm + ((x - xmin) / (xmax - xmin)) * (w - Lm - 8);
  const Y = (y) => T + (1 - (clamp(y, ymin, ymax) - ymin) / (ymax - ymin)) * (h - Bm - T);
  ctx.font = "10px system-ui";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const v of sym ? [-top, 0, top] : [0, top]) {
    ctx.strokeStyle = v === 0 ? "#c4c9d0" : "#e2e5ea"; ctx.beginPath(); ctx.moveTo(Lm, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke();
    ctx.fillStyle = "#6e7781"; ctx.fillText(`${num(v, Math.abs(top) < 10 ? 1 : 0)}${v ? unit : ""}`, Lm - 3, Y(v) + 3);
  }
  for (const { xs, ys, color, width = 1.5, dash = null } of series) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
    let pen = false;
    xs.forEach((x, i) => {
      if (!Number.isFinite(ys[i])) { pen = false; return; }
      pen ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]));
      pen = true;
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);
  if (cursor !== null) { ctx.strokeStyle = INK2; ctx.beginPath(); ctx.moveTo(X(cursor), T); ctx.lineTo(X(cursor), h - Bm); ctx.stroke(); }
  ctx.textAlign = "left"; ctx.fillStyle = "#6e7781"; ctx.fillText(title, Lm + 3, 10);
  if (xlabel) { ctx.textAlign = "center"; ctx.fillText(xlabel, (Lm + w) / 2, h - 3); }
}
function statRows(rows) {
  return `<div class="stats">${rows.map(([a, b, c]) => `<span class="hd">${a}</span><span>${b}</span><span>${c}</span>`).join("")}</div>`;
}
function logSlider(parent, label, lo, hi, value, unit, onValue) {
  const fmt = (v) => num(v, v < 10 ? 1 : 0) + unit;
  const s = slider(parent, { label, min: Math.log10(lo), max: Math.log10(hi), step: 0.02, value: Math.log10(value), onInput: (lv) => { out.textContent = fmt(10 ** lv); onValue(10 ** lv); } });
  const out = s.el.querySelector("output");
  out.textContent = fmt(value);
  return s;
}

// ------------------------------------------------------------------ profiles
function trapTimes(d, v, a) {
  d = Math.abs(d);
  if (d < (v * v) / a) { const ta = Math.sqrt(d / a); return { ta, tc: 0, T: 2 * ta, vp: a * ta }; }
  const ta = v / a, tc = d / v - ta;
  return { ta, tc, T: 2 * ta + tc, vp: v };
}
/** A trapezoid with given phase timing (ta, tc) and cruise speed vp: [q, q̇, q̈] at t. */
function trapAt(delta, ta, tc, vp, t) {
  const T = 2 * ta + tc, a = vp / ta, s = Math.sign(delta) || 1, d = Math.abs(delta);
  if (t <= 0) return [0, 0, 0];
  if (t >= T) return [delta, 0, 0];
  if (t < ta) return [s * 0.5 * a * t * t, s * a * t, s * a];
  if (t < ta + tc) return [s * (0.5 * a * ta * ta + vp * (t - ta)), s * vp, 0];
  return [s * (d - 0.5 * a * (T - t) ** 2), s * a * (T - t), -s * a];
}
function trapMake(delta, v, a) {
  const P = trapTimes(delta, v, a);
  return { ...P, at: (t) => trapAt(delta, P.ta, P.tc, P.vp, t) };
}
function scMake(delta, v, a, j) {
  const d = Math.abs(delta);
  let Tj, Ta, Tv, vp, ap;
  if (v * j >= a * a) { Tj = a / j; Ta = Tj + v / a; } else { Tj = Math.sqrt(v / j); Ta = 2 * Tj; }
  Tv = d / v - Ta;
  if (Tv >= 0) { vp = v; ap = j * Tj; } else {
    Tv = 0;
    vp = (-a * a / j + Math.sqrt(a ** 4 / j ** 2 + 4 * a * d)) / 2;
    if (vp * j >= a * a) { Tj = a / j; Ta = Tj + vp / a; ap = a; } else { Tj = Math.cbrt(d / (2 * j)); Ta = 2 * Tj; vp = j * Tj * Tj; ap = j * Tj; }
  }
  const T = 2 * Ta + Tv, jj = ap / Tj, sg = Math.sign(delta) || 1;
  const mid = Math.max(0, Ta - 2 * Tj);
  const durs = [Tj, mid, Tj, Tv, Tj, mid, Tj], jerks = [jj, 0, -jj, 0, -jj, 0, jj];
  const t0 = [0], st = [[0, 0, 0]];
  for (let k = 0; k < 7; k++) {
    const [q, qd, qdd] = st[k], u = durs[k], jk = jerks[k];
    st.push([q + qd * u + (qdd * u * u) / 2 + (jk * u ** 3) / 6, qd + qdd * u + (jk * u * u) / 2, qdd + jk * u]);
    t0.push(t0[k] + u);
  }
  const at = (t) => {
    if (t <= 0) return [0, 0, 0, 0];
    if (t >= T) return [delta, 0, 0, 0];
    let k = 0;
    while (k < 6 && t >= t0[k + 1]) k++;
    const [q, qd, qdd] = st[k], u = t - t0[k], jk = jerks[k];
    return [sg * (q + qd * u + (qdd * u * u) / 2 + (jk * u ** 3) / 6), sg * (qd + qdd * u + (jk * u * u) / 2), sg * (qdd + jk * u), sg * jk];
  };
  return { Tj, Ta, Tv, T, vp, ap, at };
}
function quinticMake(delta, v, a) {
  const d = Math.abs(delta), T = Math.max((1.875 * d) / v, Math.sqrt(((10 / Math.sqrt(3)) * d) / a)), sg = Math.sign(delta) || 1;
  const at = (t) => {
    if (t <= 0) return [0, 0, 0, 60 * d * sg / T ** 3];
    if (t >= T) return [delta, 0, 0, 0];
    const s = t / T;
    return [sg * d * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5), (sg * d / T) * (30 * s * s - 60 * s ** 3 + 30 * s ** 4),
      (sg * d / T ** 2) * (60 * s - 180 * s * s + 120 * s ** 3), (sg * d / T ** 3) * (60 - 360 * s + 360 * s * s)];
  };
  return { T, at };
}
function shaperZV(fn, z) {
  const wd = 2 * Math.PI * fn * Math.sqrt(1 - z * z), K = Math.exp((-z * Math.PI) / Math.sqrt(1 - z * z));
  return { A: [1 / (1 + K), K / (1 + K)], t: [0, Math.PI / wd] };
}
function shaperZVD(fn, z) {
  const wd = 2 * Math.PI * fn * Math.sqrt(1 - z * z), K = Math.exp((-z * Math.PI) / Math.sqrt(1 - z * z)), n = (1 + K) ** 2;
  return { A: [1 / n, (2 * K) / n, (K * K) / n], t: [0, Math.PI / wd, (2 * Math.PI) / wd] };
}
/** Convolve a command (a function of t returning an array) with a shaper. */
const shapeFn = (f, sh) => (t) => {
  const out = f(t).map(() => 0);
  sh.A.forEach((A, i) => { if (t >= sh.t[i]) f(t - sh.t[i]).forEach((v, k) => { out[k] += A * v; }); });
  return out;
};

// ==========================================================================
// Tab 1: profiles (world: carriage rails, x = 1.5 × fraction of the move)

const t1 = { D: 90, v: 180, a: 400, j: 4000, play: 0, fit: true, sim: null };
const P1 = [
  { name: "trapezoid", col: ORANGE },
  { name: "S-curve", col: GREEN },
  { name: "quintic", col: PURPLE },
];
function build1() {
  const tr = trapMake(t1.D, t1.v, t1.a), sc = scMake(t1.D, t1.v, t1.a, t1.j), qu = quinticMake(t1.D, t1.v, t1.a);
  const profs = [{ ...tr, at: (t) => [...tr.at(t), NaN] }, sc, qu];
  const Tmax = Math.max(...profs.map((p) => p.T));
  const N = 500, ts = [];
  for (let i = 0; i <= N; i++) ts.push((Tmax * i) / N);
  const curves = profs.map((p) => { const S = ts.map((t) => p.at(t)); return [0, 1, 2, 3].map((k) => S.map((r) => r[k])); });
  t1.sim = { tr, sc, qu, profs, Tmax, ts, curves };
}
function refresh1() {
  const S = t1.sim, cur = t1.play <= S.Tmax ? t1.play : null;
  const { tr, sc, qu } = S;
  const qT = qu.T, qj = (60 * t1.D) / qT ** 3;
  panel.querySelector("#st1").innerHTML = statRows([
    ["", "duration", "peak v · a · jerk"],
    [`<span style="color:${ORANGE}">trapezoid</span>`, `${num(tr.T, 3)} s`, `${num(tr.vp, 0)} · ${num(tr.vp / tr.ta, 0)} · ∞`],
    [`<span style="color:${GREEN}">S-curve</span>`, `${num(sc.T, 3)} s`, `${num(sc.vp, 0)} · ${num(sc.ap, 0)} · ${num(sc.ap / sc.Tj, 0)}`],
    [`<span style="color:${PURPLE}">quintic</span>`, `${num(qT, 3)} s`, `${num((1.875 * t1.D) / qT, 0)} · ${num(((10 / Math.sqrt(3)) * t1.D) / qT ** 2, 0)} · ${num(qj, 0)}`],
  ]);
  const n = panel.querySelector("#n1");
  const triangle = tr.tc <= 1e-12, reachA = sc.ap >= t1.a - 1e-9, cruise = sc.Tv > 1e-12;
  n.className = !reachA ? "note warn" : "note";
  n.innerHTML = `Trapezoid: ${triangle ? `<b>a triangle</b>, peak ${num(tr.vp, 0)} °/s (Δ &lt; v²/a = ${num((t1.v * t1.v) / t1.a, 0)}°)` : `${num(1000 * tr.ta, 0)} ms accelerating, ${num(1000 * tr.tc, 0)} ms cruising`}. `
    + `S-curve: jerk phases T<sub>j</sub> = ${num(1000 * sc.Tj, 0)} ms, T<sub>a</sub> = ${num(1000 * sc.Ta, 0)} ms, cruise ${num(1000 * sc.Tv, 0)} ms; `
    + `${reachA ? "" : "<b>never reaches a<sub>max</sub></b>; "}${num(100 * (sc.T / tr.T - 1), 1)} % slower than the trapezoid${reachA && cruise ? ` (exactly T<sub>j</sub> = a/j)` : ""}. `
    + `Quintic: ${num(100 * (qT / tr.T - 1), 0)} % slower. The trapezoid's jerk is infinite at its corners (not drawn).`;
  const titles = ["position (°)", "velocity (°/s)", "acceleration (°/s²)", "jerk (°/s³)"];
  ["#c1", "#c2", "#c3", "#c4"].forEach((id, k) => chart(panel.querySelector(id), {
    xmin: 0, xmax: S.Tmax, series: S.curves.map((c, i) => ({ xs: S.ts, ys: c[k], color: P1[i].col, width: 1.4 })),
    title: titles[k], cursor: cur, sym: k > 0, xlabel: k === 3 ? "time (s)" : "",
  }));
}
function buildTab1() {
  stopLoop();
  panel.innerHTML = `
    <h2>Profiles within the same limits</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Δ: move · v<sub>max</sub>, a<sub>max</sub>, j<sub>max</sub>: velocity, acceleration and jerk limits (the jerk limit applies to the S-curve)</p>
    <div id="sl1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <canvas class="chart" id="c1" style="height:58px"></canvas>
    <canvas class="chart" id="c2" style="height:58px"></canvas>
    <canvas class="chart" id="c3" style="height:58px"></canvas>
    <canvas class="chart" id="c4" style="height:70px"></canvas>
    <p class="note" id="n1"></p>`;
  const upd = () => { build1(); refresh1(); t1.play = 0; };
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "Δ", min: 5, max: 180, step: 5, value: t1.D, unit: "°", onInput: (v) => { t1.D = v; upd(); } });
  slider(sl, { label: "v<sub>max</sub>", min: 30, max: 360, step: 10, value: t1.v, unit: "°/s", onInput: (v) => { t1.v = v; upd(); } });
  slider(sl, { label: "a<sub>max</sub>", min: 50, max: 2000, step: 25, value: t1.a, unit: "°/s²", onInput: (v) => { t1.a = v; upd(); } });
  logSlider(sl, "j<sub>max</sub>", 200, 1e6, t1.j, "°/s³", (v) => { t1.j = v; upd(); });
  const b1 = panel.querySelector("#b1");
  button(b1, "Lesson's move", () => { Object.assign(t1, { D: 90, v: 180, a: 400, j: 4000 }); buildTab1(); }, { primary: true });
  button(b1, "Short move", () => { Object.assign(t1, { D: 15, v: 180, a: 400, j: 4000 }); buildTab1(); });
  button(b1, "Gentle jerk", () => { Object.assign(t1, { D: 90, v: 180, a: 400, j: 1000 }); buildTab1(); });
  stage.handles = [];
  caption.innerHTML = `<b>Profiles</b>: three carriages make the same move within the same limits: <span style="color:${ORANGE}">trapezoid</span>, <span style="color:${GREEN}">S-curve</span>, <span style="color:${PURPLE}">quintic</span>.`;
  hint.textContent = "Change the limits";
  upd();
  let fr = 0;
  startLoop((dt) => {
    t1.play += dt * 0.5;
    if (t1.play > t1.sim.Tmax + 0.4) t1.play = 0;
    if (fr++ % 3 === 0) refresh1();
    stage.draw();
  });
}
function draw1(s) {
  if (t1.fit && s.w > 50) { t1.fit = false; fitView(s, -0.7, 3.3, -1.0, 1.35); }
  s.grid({ minor: 0.1, major: 0.5 });
  const S = t1.sim, tp = Math.min(t1.play, S.Tmax), Lr = 3.0;
  S.profs.forEach((p, i) => {
    const y = 0.6 - 0.6 * i, q = p.at(tp)[0], x = (Lr * q) / t1.D;
    s.line([0, y - 0.1], [Lr, y - 0.1], { color: "#8a7a62", width: 2 });
    s.line([Lr, y - 0.22], [Lr, y + 0.22], { color: GREEN, width: 1.2, dash: [4, 4] });
    s.poly([[x - 0.12, y - 0.09], [x + 0.12, y - 0.09], [x + 0.12, y + 0.09], [x - 0.12, y + 0.09]], { fill: P1[i].col, stroke: "#1b1f24", width: 1 });
    s.text([-0.65, y], P1[i].name, { color: P1[i].col, font: "600 12px system-ui", baseline: "middle" });
    s.text([Lr + 0.08, y + 0.15], q >= t1.D - 1e-9 && tp > 0 ? `✓ ${num(p.T, 2)} s` : "", { color: P1[i].col, font: "12px system-ui" });
  });
  s.text([0, 1.05], `t = ${num(tp, 2)} s`, { color: INK2, font: "12px system-ui" });
}
// ==========================================================================
// Tab 2: shaping (world: x = 5 × stage position in m)

const DIST = 0.2, VL = 0.5, AL = 4, ZETA = 0.02;
const t2 = { fd: 5, fa: 5, j: 80, play: 0, fit: true, sim: null };
function tunedJerk(Tj) {
  let lo = 1e-3, hi = 1e7;
  for (let i = 0; i < 120; i++) { const m = Math.sqrt(lo * hi); if (scMake(DIST, VL, AL, m).Tj > Tj) lo = m; else hi = m; }
  return Math.sqrt(lo * hi);
}
function commands() {
  const tr = trapMake(DIST, VL, AL), sc = scMake(DIST, VL, AL, t2.j);
  const zv = shaperZV(t2.fd, ZETA), zvd = shaperZVD(t2.fd, ZETA);
  return [
    { name: "trapezoid", col: ORANGE, T: tr.T, f: tr.at },
    { name: "S-curve", col: GREEN, T: sc.T, f: sc.at, Tj: sc.Tj },
    { name: "ZV shaped", col: BLUE, T: tr.T + zv.t[1], f: shapeFn(tr.at, zv) },
    { name: "ZVD shaped", col: PURPLE, T: tr.T + zvd.t[2], f: shapeFn(tr.at, zvd) },
  ];
}
/** The payload ÿ + 2ζωn ẏ + ωn² y = −ẍ(t), RK4. Returns the residual after T, and samples every 2 ms. */
function payload(cmd, fa, tend, h, keep) {
  const wn = 2 * Math.PI * fa, acc = (t) => cmd.f(t)[2];
  let y = 0, v = 0, resid = 0;
  const ys = keep ? [0] : null;
  const F = (a, y_, v_) => -a - 2 * ZETA * wn * v_ - wn * wn * y_;
  const n = Math.round(tend / h);
  for (let i = 0; i < n; i++) {
    const t = i * h;
    if (t >= cmd.T - 1e-12) resid = Math.max(resid, Math.abs(y));
    const a0 = acc(t), am = acc(t + h / 2), a1 = acc(t + h);
    const k1y = v, k1v = F(a0, y, v);
    const k2y = v + (h / 2) * k1v, k2v = F(am, y + (h / 2) * k1y, v + (h / 2) * k1v);
    const k3y = v + (h / 2) * k2v, k3v = F(am, y + (h / 2) * k2y, v + (h / 2) * k2v);
    const k4y = v + h * k3v, k4v = F(a1, y + h * k3y, v + h * k3v);
    y += (h / 6) * (k1y + 2 * k2y + 2 * k3y + k4y);
    v += (h / 6) * (k1v + 2 * k2v + 2 * k3v + k4v);
    if (keep && (i + 1) % Math.round(2e-3 / h) === 0) ys.push(y);
  }
  return { resid: Math.max(resid, Math.abs(y)), ys };
}
function build2() {
  const cmds = commands();
  const tend = Math.max(...cmds.map((c) => c.T)) + 1.2, h = 2.5e-4;
  for (const c of cmds) Object.assign(c, payload(c, t2.fa, tend, h, true));
  const ts = cmds[0].ys.map((_, i) => i * 2e-3);
  // robustness: residual against the real frequency, 0.5 to 1.5 × the design frequency
  const fs = [];
  for (let k = 0; k <= 20; k++) fs.push(t2.fd * (0.5 + k * 0.05));
  const rob = cmds.map((c) => fs.map((f) => 1000 * payload(c, f, c.T + 0.8, 2e-3, false).resid));
  t2.sim = { cmds, tend, ts, fs, rob };
}
function refresh2() {
  const S = t2.sim, cur = Math.min(t2.play, S.tend);
  const rows = [["", "move time", "vibration left"]];
  for (const c of S.cmds) rows.push([`<span style="color:${c.col}">${c.name}</span>${c.Tj ? ` (T<sub>j</sub> ${num(1000 * c.Tj, 0)} ms)` : ""}`, `${num(c.T, 3)} s`, `${num(1000 * c.resid, 3)} mm`]);
  panel.querySelector("#st2").innerHTML = statRows(rows);
  chart(panel.querySelector("#d2"), { xmin: 0, xmax: S.tend, series: S.cmds.map((c) => ({ xs: S.ts, ys: c.ys.map((y) => 1000 * y), color: c.col, width: 1.2 })), title: "payload deflection (mm)", cursor: cur, xlabel: "time (s)" });
  chart(panel.querySelector("#r2"), { xmin: S.fs[0], xmax: S.fs[S.fs.length - 1], series: S.cmds.map((c, i) => ({ xs: S.fs, ys: S.rob[i], color: c.col, width: 1.4 })), title: `vibration left (mm) vs the payload's real frequency; designed for ${num(t2.fd, 1)} Hz`, cursor: t2.fa, sym: false, xlabel: "real frequency (Hz)" });
  const n = panel.querySelector("#n2");
  const err = 100 * (t2.fa / t2.fd - 1), tuned = Math.abs(S.cmds[1].Tj * t2.fd - 1) < 0.03;
  n.className = Math.abs(err) > 15 ? "note warn" : "note";
  n.innerHTML = `${Math.abs(err) < 0.5 ? "The shapers are designed for the real frequency" : `The payload rings ${num(Math.abs(err), 0)} % ${err > 0 ? "above" : "below"} the design frequency`}. `
    + `ZV adds half a period (${num(500 / t2.fd, 0)} ms), ZVD a whole one. `
    + (tuned ? "The S-curve's jerk phase lasts one design period, so it filters out that frequency too." : "An S-curve only cancels the mode when its jerk phase lasts one period: try “Tune the S-curve”.");
}
function buildTab2() {
  stopLoop();
  panel.innerHTML = `
    <h2>Shaping away vibration</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">0.2 m moves within 0.5 m/s and 4 m/s², ζ = 0.02 · f<sub>design</sub>: the frequency the shapers assume · f<sub>real</sub>: the payload's · j: the S-curve's jerk limit</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <canvas class="chart" id="d2" style="height:100px"></canvas>
    <canvas class="chart" id="r2" style="height:110px"></canvas>
    <p class="note" id="n2"></p>`;
  const upd = () => { build2(); refresh2(); t2.play = 0; };
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "f<sub>design</sub>", min: 2, max: 10, step: 0.25, value: t2.fd, unit: " Hz", decimals: 2, onInput: (v) => { t2.fd = v; upd(); } });
  slider(sl, { label: "f<sub>real</sub>", min: 1, max: 15, step: 0.25, value: t2.fa, unit: " Hz", decimals: 2, onInput: (v) => { t2.fa = v; upd(); } });
  logSlider(sl, "j", 5, 2000, t2.j, " m/s³", (v) => { t2.j = v; upd(); });
  const b2 = panel.querySelector("#b2");
  button(b2, "Tune the S-curve", () => { t2.j = tunedJerk(1 / t2.fd); buildTab2(); }, { primary: true });
  button(b2, "Real = design", () => { t2.fa = t2.fd; buildTab2(); });
  button(b2, "20 % off", () => { t2.fa = 1.2 * t2.fd; buildTab2(); });
  stage.handles = [];
  caption.innerHTML = `<b>Shaping</b>: four stages carry a payload on a spring (deflection ×20): <span style="color:${ORANGE}">trapezoid</span>, <span style="color:${GREEN}">S-curve</span>, <span style="color:${BLUE}">ZV-shaped</span> and <span style="color:${PURPLE}">ZVD-shaped</span> trapezoids.`;
  hint.textContent = "Change the frequencies";
  upd();
  let fr = 0;
  startLoop((dt) => {
    t2.play += dt * 0.4;
    if (t2.play > t2.sim.tend + 0.3) t2.play = 0;
    if (fr++ % 3 === 0) refresh2();
    stage.draw();
  });
}
function draw2(s) {
  if (t2.fit && s.w > 50) { t2.fit = false; fitView(s, -0.4, 1.3, -1.05, 1.45); }
  s.grid({ minor: 0.1, major: 0.5 });
  const S = t2.sim, tp = Math.min(t2.play, S.tend), k = Math.min(S.ts.length - 1, Math.round(tp / 2e-3));
  S.cmds.forEach((c, i) => {
    const y0 = 0.72 - 0.48 * i, xs = 5 * c.f(tp)[0], y = c.ys[k] || 0;
    const xm = xs + 5 * 20 * y;
    s.line([-0.15, y0 - 0.07], [1.25, y0 - 0.07], { color: "#8a7a62", width: 2 });
    s.line([1.0, y0 - 0.12], [1.0, y0 + 0.3], { color: GREY, width: 1, dash: [3, 4] });
    s.poly([[xs - 0.07, y0 - 0.06], [xs + 0.07, y0 - 0.06], [xs + 0.07, y0 + 0.06], [xs - 0.07, y0 + 0.06]], { fill: c.col, stroke: "#1b1f24", width: 1 });
    s.line([xs, y0 + 0.06], [xm, y0 + 0.24], { color: INK2, width: 1.8 });
    s.dot([xm, y0 + 0.24], { r: 7, color: c.col, stroke: "#1b1f24" });
    s.text([-0.15, y0 - 0.17], c.name, { color: c.col, font: "600 11px system-ui", baseline: "middle" });
  });
  s.text([0.9, 1.2], `t = ${num(tp, 2)} s`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================
// Tab 3: synchronising an XY gantry (world: metres)

const LIM = { vx: 0.5, ax: 1.5, vy: 0.25, ay: 1.0 };
const BOX = [-0.8, 0.8, -0.5, 0.5];
const t3 = { A: [-0.6, -0.35], B: [0.55, 0.35], play: 0, fit: true, sim: null };
function build3() {
  const dx = t3.B[0] - t3.A[0], dy = t3.B[1] - t3.A[1];
  const px = trapTimes(dx, LIM.vx, LIM.ax), py = trapTimes(dy, LIM.vy, LIM.ay);
  // one shared unit profile s(t) within V = min v/|Δ| and A = min a/|Δ|; axis i follows Δ_i s(t)
  const ax = Math.max(Math.abs(dx), 1e-9), ay = Math.max(Math.abs(dy), 1e-9);
  const u = trapTimes(1, Math.min(LIM.vx / ax, LIM.vy / ay), Math.min(LIM.ax / ax, LIM.ay / ay));
  const Tc = u.T;
  const vxs = Math.abs(dx) * u.vp, vys = Math.abs(dy) * u.vp;
  // the shortcut: copy the slower axis's own timing
  const slow = px.T >= py.T ? px : py;
  const naiveA = [Math.abs(dx) / (slow.T - slow.ta) / slow.ta / LIM.ax, Math.abs(dy) / (slow.T - slow.ta) / slow.ta / LIM.ay];
  const indep = (t) => [trapAt(dx, px.ta, px.tc, px.vp, t), trapAt(dy, py.ta, py.tc, py.vp, t)];
  const sync = (t) => [trapAt(dx, u.ta, u.tc, vxs, t), trapAt(dy, u.ta, u.tc, vys, t)];
  const Tmax = Math.max(px.T, py.T, Tc), N = 300, ts = [], Pi = [], Ps = [], Vi = [], Vs = [];
  for (let i = 0; i <= N; i++) {
    const t = (Tmax * i) / N, a = indep(t), b = sync(t);
    ts.push(t);
    Pi.push([t3.A[0] + a[0][0], t3.A[1] + a[1][0]]); Ps.push([t3.A[0] + b[0][0], t3.A[1] + b[1][0]]);
    Vi.push([a[0][1], a[1][1]]); Vs.push([b[0][1], b[1][1]]);
  }
  const L = Math.hypot(dx, dy) || 1, nrm = [-dy / L, dx / L];
  const dev = Math.max(...Pi.map((p) => Math.abs((p[0] - t3.A[0]) * nrm[0] + (p[1] - t3.A[1]) * nrm[1])));
  t3.sim = { px, py, Tc, vxs, vys, ta: u.ta, Tmax, ts, Pi, Ps, Vi, Vs, dev, xSlow: px.T >= py.T, naiveA };
}
function refresh3() {
  const S = t3.sim, cur = Math.min(t3.play, S.Tmax);
  panel.querySelector("#st3").innerHTML = statRows([
    ["", "X axis", "Y axis"],
    ["own fastest time", `${num(S.px.T, 3)} s`, `${num(S.py.T, 3)} s`],
    ["synchronised: cruise speed", `${num(S.vxs, 3)} m/s (${num((100 * S.vxs) / LIM.vx, 0)} %)`, `${num(S.vys, 3)} m/s (${num((100 * S.vys) / LIM.vy, 0)} %)`],
    ["synchronised: acceleration", `${num(S.vxs / S.ta, 2)} m/s² (${num((100 * S.vxs) / S.ta / LIM.ax, 0)} %)`, `${num(S.vys / S.ta, 2)} m/s² (${num((100 * S.vys) / S.ta / LIM.ay, 0)} %)`],
    ["independent path off the line", `${num(1000 * S.dev, 0)} mm`, `both finish at ${num(S.Tc, 3)} s`],
  ]);
  chart(panel.querySelector("#x3"), { xmin: 0, xmax: S.Tmax, series: [{ xs: S.ts, ys: S.Vi.map((v) => v[0]), color: ORANGE }, { xs: S.ts, ys: S.Vs.map((v) => v[0]), color: BLUE }], title: "X velocity (m/s)", cursor: cur });
  chart(panel.querySelector("#y3"), { xmin: 0, xmax: S.Tmax, series: [{ xs: S.ts, ys: S.Vi.map((v) => v[1]), color: ORANGE }, { xs: S.ts, ys: S.Vs.map((v) => v[1]), color: BLUE }], title: "Y velocity (m/s)", cursor: cur, xlabel: "time (s)" });
  const n = panel.querySelector("#n3"), over = Math.max(...S.naiveA);
  n.className = over > 1.005 ? "note warn" : "note";
  n.innerHTML = `Synchronised, both axes follow one shared profile scaled to their distances, so the head moves along the straight line. `
    + (over > 1.005
      ? `Copying the slower ${S.xSlow ? "X" : "Y"} axis's own timing instead would ask the other axis for <b>${num(100 * over, 0)} %</b> of its acceleration; the shared profile takes ${num(S.Tc, 3)} s instead of ${num(Math.max(S.px.T, S.py.T), 3)} s to stay within every limit.`
      : `Here it finishes in the slower ${S.xSlow ? "X" : "Y"} axis's own time, ${num(S.Tc, 3)} s.`);
}
function buildTab3() {
  stopLoop();
  panel.innerHTML = `
    <h2>Synchronising axes</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Limits: X ${LIM.vx} m/s, ${LIM.ax} m/s² · Y ${LIM.vy} m/s, ${LIM.ay} m/s²</p>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <canvas class="chart" id="x3" style="height:95px"></canvas>
    <canvas class="chart" id="y3" style="height:105px"></canvas>
    <p class="note" id="n3"></p>`;
  const upd = () => { build3(); refresh3(); t3.play = 0; };
  const b3 = panel.querySelector("#b3");
  button(b3, "Diagonal", () => { t3.A = [-0.6, -0.35]; t3.B = [0.55, 0.35]; upd(); }, { primary: true });
  button(b3, "Mostly X", () => { t3.A = [-0.7, -0.1]; t3.B = [0.7, 0.1]; upd(); });
  button(b3, "Mostly Y", () => { t3.A = [-0.1, -0.4]; t3.B = [0.15, 0.4]; upd(); });
  const inBox = (p) => [clamp(p[0], BOX[0], BOX[1]), clamp(p[1], BOX[2], BOX[3])];
  stage.handles = [];
  stage.addHandle({ get: () => t3.A, set: (p) => { t3.A = inBox(p); upd(); }, color: INK2, radius: 10 });
  stage.addHandle({ get: () => t3.B, set: (p) => { t3.B = inBox(p); upd(); }, color: INK2, radius: 10 });
  caption.innerHTML = `<b>Sync</b>: an XY gantry from A to B with <span style="color:${ORANGE}">each axis on its own fastest trapezoid</span> or <span style="color:${BLUE}">both synchronised</span>. Drag A and B.`;
  hint.textContent = "Drag A and B";
  upd();
  let fr = 0;
  startLoop((dt) => {
    t3.play += dt * 0.6;
    if (t3.play > t3.sim.Tmax + 0.5) t3.play = 0;
    if (fr++ % 3 === 0) refresh3();
    stage.draw();
  });
}
function draw3(s) {
  if (t3.fit && s.w > 50) { t3.fit = false; fitView(s, BOX[0] - 0.12, BOX[1] + 0.12, BOX[2] - 0.15, BOX[3] + 0.4); }
  s.grid({ minor: 0.1, major: 0.5 });
  const S = t3.sim, tp = Math.min(t3.play, S.Tmax), k = Math.round((tp / S.Tmax) * (S.ts.length - 1));
  s.poly([[BOX[0], BOX[2]], [BOX[1], BOX[2]], [BOX[1], BOX[3]], [BOX[0], BOX[3]]], { stroke: "#8a7a62", width: 2 });
  const hs = S.Ps[k], hi = S.Pi[k];
  s.line([hs[0], BOX[2]], [hs[0], BOX[3]], { color: GREY, width: 6, alpha: 0.35 });
  s.poly(S.Pi, { stroke: ORANGE, width: 1.6, closed: false });
  s.line(t3.A, t3.B, { color: BLUE, width: 1.6 });
  s.dot(hi, { r: 7, color: ORANGE, stroke: "#1b1f24" });
  s.dot(hs, { r: 7, color: BLUE, stroke: "#1b1f24" });
  s.text(t3.A, "A", { color: INK2, font: "600 13px system-ui", offset: [10, 10] });
  s.text(t3.B, "B", { color: INK2, font: "600 13px system-ui", offset: [10, -10] });
  s.text([BOX[0], BOX[3] + 0.08], `t = ${num(tp, 2)} s`, { color: INK2, font: "12px system-ui" });
}

// ==========================================================================

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Profiles", "Shaping", "Sync"], (i) => {
  stopLoop();
  tab = i;
  t1.fit = t2.fit = t3.fit = true;
  builders[i]();
  stage.draw();
});

selectTab({ "#shaping": 1, "#sync": 2 }[location.hash] ?? 0);
reportHeight();
