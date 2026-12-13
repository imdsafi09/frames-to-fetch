// ROS 2 Lab: Lesson 14.1
//   Tab 1  "Topics"    a publisher, a link and a subscriber: rates, history depth, reliability, loss, and data age
//   Tab 2  "Executor"  timer callbacks on one or two threads, as a timeline: who waits for whom
//   Tab 3  "TF"        map -> odom -> base_link -> laser on a moving robot: stamped lookups, drift and corrections

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, toggle, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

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
function startLoop(fn) {
  const my = ++gen; let last = performance.now();
  const frame = (t) => { if (my !== gen) return; const dt = Math.min(0.1, (t - last) / 1000); last = t; if (fn(dt) === false) { gen++; stage.draw(); return; } stage.draw(); requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
}
function stopLoop() { gen++; }
const median = (a) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };

// ==========================================================================
// Tab 1: a topic, its QoS and a slow subscriber, in simulated time

const S1 = { rate: 40, cbms: 60, depth: 1, reliable: false, loss: 0, latency: 5, speed: 1 };
function reset1() {
  Object.assign(S1, { t: 0, events: [], seq: 0, flying: [], queue: [], busy: null, sent: 0, received: 0, lost: 0, dropped: 0, processed: 0, ages: [], lats: [], nextPub: 0, r: rng(9) });
}
function at1(t, kind, data) { S1.events.push({ t, kind, data, seq: S1.seq++ }); S1.events.sort((a, b) => a.t - b.t || a.seq - b.seq); }
function step1(dtWall) {
  const tEnd = S1.t + dtWall * S1.speed;
  while (true) {
    const nextEv = S1.events.length ? S1.events[0].t : Infinity;
    const tn = Math.min(nextEv, S1.nextPub);
    if (tn > tEnd) break;
    S1.t = tn;
    if (tn === S1.nextPub) {                                   // publish a message
      const m = { id: S1.sent++, stamp: S1.t };
      sendMsg(m, 0);
      S1.nextPub += 1 / S1.rate;
      continue;
    }
    const ev = S1.events.shift();
    if (ev.kind === "arrive") {
      S1.flying = S1.flying.filter((f) => f.m !== ev.data);
      S1.received++; S1.lats.push(S1.t - ev.data.sent);
      S1.queue.push(ev.data);
      if (S1.queue.length > S1.depth) { S1.queue.shift(); S1.dropped++; }      // KEEP_LAST: the oldest goes
      tryStart();
    } else if (ev.kind === "done") { S1.busy = null; tryStart(); }
    else if (ev.kind === "resend") sendMsg(ev.data, 0);
  }
  S1.t = tEnd;
  S1.ages = S1.ages.slice(-300); S1.lats = S1.lats.slice(-300);
}
function sendMsg(m, _) {
  m.sent = m.sent ?? S1.t;
  const lat = S1.latency / 1000;
  if (S1.r.u() < S1.loss / 100) {
    S1.lost++;
    S1.flying.push({ m, t0: S1.t, t1: S1.t + lat * 0.6, lostAt: true });
    if (S1.reliable) at1(S1.t + 0.03, "resend", m);
    return;
  }
  S1.flying.push({ m, t0: S1.t, t1: S1.t + lat });
  at1(S1.t + lat, "arrive", m);
}
function tryStart() {
  if (S1.busy || !S1.queue.length) return;
  const m = S1.queue.shift();
  S1.busy = { m, t0: S1.t };
  S1.processed++; S1.ages.push(S1.t - m.stamp);
  at1(S1.t + S1.cbms / 1000, "done", null);
}
function refresh1() {
  const st = panel.querySelector("#st1");
  if (!st) return;
  st.innerHTML = stats([
    ["published", `${S1.sent}`, `${num(S1.t, 1)} s simulated`],
    ["lost on the link", `${S1.lost}`, S1.reliable ? "then resent" : "gone"],
    ["dropped (queue)", `${S1.dropped}`, `depth ${S1.depth}`],
    ["processed", `${S1.processed}`, `${num(S1.processed / Math.max(S1.t, 1e-9), 1)} per s`],
    ["data age", `${num(1000 * median(S1.ages), 0)} ms`, "median, when processed"],
  ]);
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Topics and QoS</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A sensor publishes; the messages cross a link; the subscriber keeps at most <b>depth</b> of them and processes one at a time. Time runs in real time.</p>
    <div id="sl1"></div>
    <div class="btn-row" id="t1"></div>
    <div class="btn-row" id="b1"></div>
    <div id="st1"></div>
    <p class="note">With a 60 ms callback the subscriber manages about 16 messages a second. Raise <b>depth</b> to 100: nothing more gets processed, but the <b>data age</b> climbs to seconds. Add <b>loss</b>: best effort loses messages; <b>reliable</b> resends them, late.</p>`;
  const sl = panel.querySelector("#sl1");
  slider(sl, { label: "rate", min: 1, max: 60, step: 1, value: S1.rate, unit: " Hz", decimals: 0, onInput: (v) => { S1.rate = v; } });
  slider(sl, { label: "callback", min: 1, max: 200, step: 1, value: S1.cbms, unit: " ms", decimals: 0, onInput: (v) => { S1.cbms = v; } });
  slider(sl, { label: "depth", min: 1, max: 100, step: 1, value: S1.depth, decimals: 0, onInput: (v) => { S1.depth = v; } });
  slider(sl, { label: "loss", min: 0, max: 50, step: 1, value: S1.loss, unit: " %", decimals: 0, color: RED, onInput: (v) => { S1.loss = v; } });
  slider(sl, { label: "latency", min: 1, max: 200, step: 1, value: S1.latency, unit: " ms", decimals: 0, onInput: (v) => { S1.latency = v; } });
  toggle(panel.querySelector("#t1"), "reliable", S1.reliable, (v) => { S1.reliable = v; });
  const b = panel.querySelector("#b1");
  button(b, "Run", () => startLoop((dt) => { step1(dt); refresh1(); return true; }), { primary: true });
  button(b, "Pause", stopLoop);
  button(b, "Reset", () => { stopLoop(); reset1(); refresh1(); stage.draw(); });
  caption.innerHTML = `<b>Topics</b>: messages in flight (<span style="color:${RED}">lost</span>), the subscription's queue, the callback at work, and the age of the data it is working on.`;
  hint.textContent = "Run, then change depth and loss";
  reset1(); refresh1();
}
function draw1(s) {
  if (!S1.flying) return;
  const { ctx } = s, top = 110, x0 = 60, x1 = s.w * 0.45, y = top + 60;
  ctx.font = "600 12px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillStyle = INK;
  ctx.fillRect(x0 - 26, y - 20, 52, 40); ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.fillText("sensor", x0, y);
  ctx.strokeStyle = "#c9ced6"; ctx.lineWidth = 2; ctx.setLineDash([6, 5]); ctx.beginPath(); ctx.moveTo(x0 + 26, y); ctx.lineTo(x1, y); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#59636e"; ctx.font = "11px system-ui"; ctx.textBaseline = "bottom"; ctx.fillText(`/scan, ${S1.reliable ? "reliable" : "best effort"}, ${S1.loss}% loss`, (x0 + x1) / 2, y - 26);
  for (const f of S1.flying) {
    const p = Math.min(1, (S1.t - f.t0) / (f.t1 - f.t0)), x = x0 + 26 + p * (x1 - x0 - 26);
    if (f.lostAt && p >= 1) continue;
    ctx.fillStyle = f.lostAt ? RED : BLUE; ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fill();
  }
  S1.flying = S1.flying.filter((f) => S1.t < f.t1 + 0.05);
  // the queue
  const qx = x1 + 20, slots = Math.min(S1.depth, 20), sw = Math.min(22, (s.w - qx - 140) / slots);
  ctx.strokeStyle = GREY; ctx.lineWidth = 1;
  for (let i = 0; i < slots; i++) ctx.strokeRect(qx + i * sw, y - 14, sw - 2, 28);
  const shown = S1.queue.slice(-slots);
  shown.forEach((m, i) => { const age = S1.t - m.stamp; ctx.fillStyle = age > 0.5 ? RED : age > 0.15 ? ORANGE : BLUE; ctx.fillRect(qx + i * sw + 2, y - 12, sw - 6, 24); });
  ctx.fillStyle = "#59636e"; ctx.textAlign = "left"; ctx.fillText(`queue: ${S1.queue.length} of ${S1.depth}`, qx, y - 20);
  // the callback
  const cx = qx + slots * sw + 30;
  ctx.fillStyle = S1.busy ? GREEN : "#e6e9ed"; ctx.fillRect(cx, y - 22, 90, 44);
  ctx.fillStyle = S1.busy ? "#fff" : "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = "600 11px system-ui";
  ctx.fillText(S1.busy ? `scan from ${num(1000 * (S1.busy.t0 - S1.busy.m.stamp), 0)} ms ago` : "idle", cx + 45, y);
  // the age of processed data over time
  const py = y + 80, ph = s.h - py - 40, pw = s.w - 120;
  ctx.fillStyle = "#f6f7f9"; ctx.fillRect(60, py, pw, ph); ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(60, py, pw, ph);
  ctx.font = "600 11px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText("age of each message when its callback starts (s)", 60, py - 4);
  const amax = Math.max(0.1, ...S1.ages) * 1.1, n = S1.ages.length;
  ctx.font = "10px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillStyle = "#59636e";
  for (const f of [0, 0.5, 1]) ctx.fillText(num(f * amax, 2), 56, py + ph - f * ph);
  ctx.strokeStyle = BLUE; ctx.lineWidth = 1.5; ctx.beginPath();
  S1.ages.forEach((a, i) => { const x = 60 + (i / Math.max(1, 299)) * pw, yy = py + ph - (a / amax) * ph; i ? ctx.lineTo(x, yy) : ctx.moveTo(x, yy); });
  ctx.stroke();
}

// ==========================================================================
// Tab 2: an executor timeline (exercise 7)

const S2 = { threads: 1, planMs: 600, ctrlMs: 2, lidarMs: 20, horizon: 2.5 };
function timeline2() {
  const timers = [["control", 0.05, S2.ctrlMs / 1000, BLUE], ["lidar", 0.1, S2.lidarMs / 1000, GREEN], ["planner", 1.0, S2.planMs / 1000, ORANGE]];
  const jobs = [];
  timers.forEach(([name, period, dur, col], order) => { for (let k = 0; k * period < S2.horizon - 1e-9; k++) jobs.push({ ready: k * period + (name === "planner" ? 0.25 : 0), order, name, dur, col }); });
  jobs.sort((a, b) => a.ready - b.ready || a.order - b.order);
  const free = Array(S2.threads).fill(0), out = [];
  for (const j of jobs) {
    let th = 0; for (let i = 1; i < free.length; i++) if (free[i] < free[th]) th = i;
    const start = Math.max(free[th], j.ready); free[th] = start + j.dur;
    out.push({ ...j, start, finish: start + j.dur, th });
  }
  return out;
}
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st) return;
  const tl = timeline2(), late = (n) => tl.filter((j) => j.name === n).map((j) => j.start - j.ready);
  const lc = late("control"), ll = late("lidar");
  st.innerHTML = stats([
    ["control late", `${num(1000 * median(lc), 0)} ms`, `worst ${num(1000 * Math.max(...lc), 0)} ms`],
    ["lidar late", `${num(1000 * median(ll), 0)} ms`, `worst ${num(1000 * Math.max(...ll), 0)} ms`],
    ["watchdog", Math.max(...lc) + 0.05 > 0.5 ? "<b style='color:#d1242f'>trips</b>" : "fine", "0.5 s without a command"],
  ]);
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Executors</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Three periodic callbacks: a 20 Hz control loop, a 10 Hz lidar handler and a 1 Hz planner. The executor starts whichever has waited longest on the first free thread, and each runs to the end.</p>
    <div class="btn-row" id="k2"></div>
    <div id="sl2"></div>
    <div id="st2"></div>
    <p class="note">With one thread, every control tick that falls inside the planner's bar waits until it ends. Shorten the planner, or give the executor a second thread, and the control loop runs on time again.</p>`;
  segmented(panel.querySelector("#k2"), ["1 thread", "2 threads"], S2.threads - 1, (i) => { S2.threads = i + 1; refresh2(); stage.draw(); });
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "planner", min: 10, max: 900, step: 10, value: S2.planMs, unit: " ms", decimals: 0, color: ORANGE, onInput: (v) => { S2.planMs = v; refresh2(); stage.draw(); } });
  slider(sl, { label: "lidar", min: 1, max: 90, step: 1, value: S2.lidarMs, unit: " ms", decimals: 0, color: GREEN, onInput: (v) => { S2.lidarMs = v; refresh2(); stage.draw(); } });
  slider(sl, { label: "control", min: 1, max: 40, step: 1, value: S2.ctrlMs, unit: " ms", decimals: 0, color: BLUE, onInput: (v) => { S2.ctrlMs = v; refresh2(); stage.draw(); } });
  caption.innerHTML = `<b>Executor</b>: each row is a thread; bars are callbacks (<span style="color:${BLUE}">control</span>, <span style="color:${GREEN}">lidar</span>, <span style="color:${ORANGE}">planner</span>). Below: how late each control tick started.`;
  hint.textContent = "Make the planner slow";
  stopLoop(); refresh2();
}
function draw2(s) {
  const { ctx } = s, top = 110, x0 = 60, W = s.w - x0 - 30, tl = timeline2(), X = (t) => x0 + (t / S2.horizon) * W, rowH = 34;
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let t = 0; t <= S2.horizon + 1e-9; t += 0.5) { ctx.strokeStyle = "#e6e9ed"; ctx.beginPath(); ctx.moveTo(X(t), top); ctx.lineTo(X(t), top + S2.threads * (rowH + 8) + 4); ctx.stroke(); ctx.fillText(`${t} s`, X(t), top + S2.threads * (rowH + 8) + 6); }
  for (let th = 0; th < S2.threads; th++) {
    const y = top + th * (rowH + 8);
    ctx.fillStyle = "#f6f7f9"; ctx.fillRect(x0, y, W, rowH);
    ctx.fillStyle = "#59636e"; ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(`thread ${th + 1}`, x0 - 6, y + rowH / 2);
    for (const j of tl.filter((q) => q.th === th)) { ctx.fillStyle = j.col; ctx.fillRect(X(j.start), y + 4, Math.max(1.5, X(j.finish) - X(j.start)), rowH - 8); }
  }
  // ready marks for control, and lateness
  const ly = top + S2.threads * (rowH + 8) + 50, lh = s.h - ly - 40;
  ctx.fillStyle = "#f6f7f9"; ctx.fillRect(x0, ly, W, lh); ctx.strokeStyle = "#c9ced6"; ctx.strokeRect(x0, ly, W, lh);
  ctx.font = "600 11px system-ui"; ctx.fillStyle = "#4a525c"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText("control tick: started late by (ms); dashed: the watchdog's 0.5 s", x0, ly - 4);
  const ctrl = tl.filter((j) => j.name === "control"), lmax = Math.max(0.1, ...ctrl.map((j) => j.start - j.ready)) * 1.15, Y = (v) => ly + lh - (v / Math.max(lmax, 0.55)) * lh;
  ctx.strokeStyle = RED; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(x0, Y(0.45)); ctx.lineTo(x0 + W, Y(0.45)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = BLUE;
  for (const j of ctrl) { const v = j.start - j.ready; ctx.fillRect(X(j.ready) - 2, Y(v), 4, ly + lh - Y(v)); }
  ctx.font = "10px system-ui"; ctx.fillStyle = "#59636e"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const v of [0, 0.25, 0.5]) ctx.fillText(num(1000 * v, 0), x0 - 4, Y(v));
}

// ==========================================================================
// Tab 3: TF on a moving robot

const ROOM = [[-4, -3], [4, -3], [4, 3], [-4, 3]];
const S3 = { latency: 100, useStamp: false, omega: 0.8, drift: true };
function rayRoom(x, y, a) {                                    // distance to the room's walls (an axis-aligned box)
  const dx = Math.cos(a), dy = Math.sin(a); let best = Infinity;
  if (dx > 1e-9) best = Math.min(best, (4 - x) / dx); if (dx < -1e-9) best = Math.min(best, (-4 - x) / dx);
  if (dy > 1e-9) best = Math.min(best, (3 - y) / dy); if (dy < -1e-9) best = Math.min(best, (-3 - y) / dy);
  return best;
}
function reset3() {
  Object.assign(S3, { t: 0, truth: [0, -1.5, 0], odom: [0, -1.5, 0], corr: [0, 0, 0], odomHist: [], pts: [], nextScan: 0.05, nextLoc: 1.0, pending: [], jumps: 0, r: rng(4) });
}
const compose = (a, b) => [a[0] + Math.cos(a[2]) * b[0] - Math.sin(a[2]) * b[1], a[1] + Math.sin(a[2]) * b[0] + Math.cos(a[2]) * b[1], a[2] + b[2]];
const invPose = (a) => [-(Math.cos(a[2]) * a[0] + Math.sin(a[2]) * a[1]), Math.sin(a[2]) * a[0] - Math.cos(a[2]) * a[1], -a[2]];
function odomAt(t) {                                           // exercise 4: interpolate the odom history
  const h = S3.odomHist;
  if (!h.length || t > h[h.length - 1][0]) return null;
  let i = h.length - 1; while (i > 0 && h[i - 1][0] > t) i--;
  if (i === 0) return h[0][1];
  const [t0, p0] = h[i - 1], [t1, p1] = h[i], s = (t - t0) / (t1 - t0);
  return [p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]), p0[2] + s * (p1[2] - p0[2])];
}
function step3(dt) {
  const n = Math.max(1, Math.round(dt / 0.005)), h = dt / n;
  for (let k = 0; k < n; k++) {
    const v = 0.5, om = S3.omega * Math.cos(0.4 * S3.t);
    const [x, y, th] = S3.truth;
    S3.truth = [x + h * v * Math.cos(th), y + h * v * Math.sin(th), th + h * om];
    // keep inside the room: turn back towards the centre near a wall
    if (Math.abs(S3.truth[0]) > 3 || Math.abs(S3.truth[1]) > 2.2) S3.truth[2] += h * 2.5;
    const omEff = (S3.truth[2] - th) / h;
    const [ox, oy, oth] = S3.odom, sc = S3.drift ? 1.04 : 1, bias = S3.drift ? 0.03 : 0;
    S3.odom = [ox + h * v * sc * Math.cos(oth), oy + h * v * sc * Math.sin(oth), oth + h * (omEff + bias)];
    S3.t += h;
    S3.odomHist.push([S3.t, S3.odom.slice()]); if (S3.odomHist.length > 2000) S3.odomHist.shift();
    if (S3.t >= S3.nextScan) {                                 // a scan measured now, arriving latency later
      S3.nextScan += 0.1;
      const ranges = []; for (let b = 0; b < 36; b++) { const a = -Math.PI + (b * 2 * Math.PI) / 36; ranges.push([a, rayRoom(S3.truth[0], S3.truth[1], S3.truth[2] + a)]); }
      S3.pending.push({ stamp: S3.t, arrive: S3.t + S3.latency / 1000, ranges });
    }
    while (S3.pending.length && S3.pending[0].arrive <= S3.t) {
      const sc0 = S3.pending.shift(), od = S3.useStamp ? odomAt(sc0.stamp) : S3.odom;
      if (!od) continue;
      const T = compose(S3.corr, od);                         // map -> base_link = map -> odom . odom -> base_link
      for (const [a, r] of sc0.ranges) S3.pts.push(compose(T, [r * Math.cos(a), r * Math.sin(a), 0]));
      if (S3.pts.length > 3000) S3.pts.splice(0, S3.pts.length - 3000);
    }
    if (S3.t >= S3.nextLoc) {                                  // localization: map -> odom so that map -> base = truth (+ noise)
      S3.nextLoc += 1.0;
      const est = [S3.truth[0] + 0.02 * S3.r.n(), S3.truth[1] + 0.02 * S3.r.n(), S3.truth[2] + 0.005 * S3.r.n()];
      S3.corr = compose(est, invPose(S3.odom)); S3.jumps++;
    }
  }
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st || !S3.truth) return;
  const mb = compose(S3.corr, S3.odom), eOdom = Math.hypot(S3.odom[0] - S3.truth[0], S3.odom[1] - S3.truth[1]), eMap = Math.hypot(mb[0] - S3.truth[0], mb[1] - S3.truth[1]);
  st.innerHTML = stats([
    ["time", `${num(S3.t, 1)} s`, `${S3.jumps} corrections`],
    ["odom error", `${num(100 * eOdom, 0)} cm`, "drifts"],
    ["map error", `${num(100 * eMap, 0)} cm`, "jumps at fixes"],
    ["scans placed", S3.useStamp ? "at their stamp" : "<b style='color:#d1242f'>with the latest TF</b>", `${S3.latency} ms late`],
  ]);
}
function buildTab3() {
  panel.innerHTML = `
    <h2>TF and time</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">A robot wanders an 8 m × 6 m room. Its lidar's points are placed in the map through map → odom → base_link. Scans arrive <b>latency</b> late; the localizer corrects map → odom once a second.</p>
    <div id="sl3"></div>
    <div class="btn-row" id="t3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <p class="note">With the latest transform, the walls smear wherever the robot turns. Switch on <b>scan stamp</b> and they come out sharp. The orange frame (odom's idea of base_link) drifts away; the blue one (map) stays with the robot by jumping.</p>`;
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "latency", min: 0, max: 300, step: 10, value: S3.latency, unit: " ms", decimals: 0, color: RED, onInput: (v) => { S3.latency = v; S3.pts = []; } });
  slider(sl, { label: "turning", min: 0, max: 2, step: 0.1, value: S3.omega, unit: " rad/s", decimals: 1, onInput: (v) => { S3.omega = v; S3.pts = []; } });
  const t = panel.querySelector("#t3");
  toggle(t, "scan stamp", S3.useStamp, (v) => { S3.useStamp = v; S3.pts = []; });
  toggle(t, "odometry drift", S3.drift, (v) => { S3.drift = v; });
  const b = panel.querySelector("#b3");
  button(b, "Run", () => startLoop((dt) => { step3(dt); refresh3(); return true; }), { primary: true });
  button(b, "Pause", stopLoop);
  button(b, "Reset", () => { stopLoop(); reset3(); refresh3(); stage.draw(); });
  caption.innerHTML = `<b>TF</b>: the room (grey), lidar points placed in the map (<span style="color:${PURPLE}">purple</span>), the true robot (black), base_link as odom has it (<span style="color:${ORANGE}">orange</span>) and as map has it (<span style="color:${BLUE}">blue</span>).`;
  hint.textContent = "Run, then switch on the scan stamp";
  reset3(); refresh3();
}
function draw3(s) {
  if (!S3.truth) return;
  const { ctx } = s, top = 100, k = Math.min((s.w - 40) / 9, (s.h - top - 30) / 7), cx = s.w / 2, cy = top + (s.h - top) / 2;
  const P = (x, y) => [cx + x * k, cy - y * k];
  ctx.strokeStyle = GREY; ctx.lineWidth = 2; ctx.beginPath(); ROOM.forEach((p, i) => (i ? ctx.lineTo(...P(...p)) : ctx.moveTo(...P(...p)))); ctx.closePath(); ctx.stroke();
  ctx.fillStyle = "rgba(130,80,223,.45)"; for (const p of S3.pts) { const q = P(p[0], p[1]); ctx.fillRect(q[0] - 1, q[1] - 1, 2.5, 2.5); }
  const axes = (pose, col, label) => {
    const o = P(pose[0], pose[1]), L = 0.45 * k;
    ctx.strokeStyle = col; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(...o); ctx.lineTo(o[0] + L * Math.cos(pose[2]), o[1] - L * Math.sin(pose[2])); ctx.stroke();
    ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(...o); ctx.lineTo(o[0] - 0.6 * L * Math.sin(pose[2]), o[1] - 0.6 * L * Math.cos(pose[2])); ctx.stroke();
    ctx.fillStyle = col; ctx.font = "10px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText(label, o[0] + 6, o[1] - 6);
  };
  axes([0, 0, 0], GREY, "map");
  axes(S3.corr, ORANGE, "odom");
  axes(S3.odom, ORANGE, "base_link (odom)");
  axes(compose(S3.corr, S3.odom), BLUE, "base_link (map)");
  const [x, y, th] = S3.truth, q = P(x, y);
  ctx.fillStyle = "rgba(27,31,36,.85)"; ctx.beginPath(); ctx.arc(q[0], q[1], 0.18 * k, 0, 7); ctx.fill();
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...q); ctx.lineTo(q[0] + 0.18 * k * Math.cos(th), q[1] - 0.18 * k * Math.sin(th)); ctx.stroke();
}

// ==========================================================================
stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Topics", "Executor", "TF"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#executor": 1, "#tf": 2 }[location.hash] ?? 0);
reportHeight();
