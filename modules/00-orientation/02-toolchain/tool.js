// Setup Lab: Lesson 0.2
//   Tab 1  "Commands"        the exact setup commands for your system and shell, what each does, and what to do if it fails
//   Tab 2  "Tests"           a test file run against five versions of wrap_angle, four with a typical bug
//   Tab 3  "Floats & seeds"  rounding errors building up, tolerances, and seeded random numbers

import { Stage } from "../../../assets/js/lib/stage2d.js";
import { num, slider, tabs, button, segmented, reportHeight } from "../../../assets/js/lib/ui.js";

const canvas = document.getElementById("stage");
const stage = new Stage(canvas, { scale: 40, center: [0, 0], pan: false, minScale: 40, maxScale: 40 });
const panel = document.getElementById("panel");
const caption = document.getElementById("caption");
const hint = document.getElementById("hint");

const RED = "#d1242f", BLUE = "#2457d6", GREEN = "#2a9d6f", ORANGE = "#d9822b", INK = "#1b1f24", GREY = "#9aa2ad";
const TERM_BG = "#1e2329", TERM_FG = "#d7dde4", TERM_DIM = "#8b96a3", TERM_GREEN = "#7ee2a8", TERM_RED = "#ff8a8a", TERM_YEL = "#f2cc60";
let tab = 0;
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-300)) * Math.cos(2 * Math.PI * u()) };
}

// A terminal drawn on the canvas: lines of [text, colour]
function terminal(s, lines, title, top = 96, sel = -1, rowsOut = null) {
  const ctx = s.ctx, x = 16, w = s.w - 32, h = s.h - top - 16;
  ctx.fillStyle = TERM_BG; ctx.beginPath(); ctx.roundRect(x, top, w, h, 8); ctx.fill();
  ctx.fillStyle = "#2c333b"; ctx.beginPath(); ctx.roundRect(x, top, w, 26, [8, 8, 0, 0]); ctx.fill();
  ["#ff5f56", "#ffbd2e", "#27c93f"].forEach((c, i) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x + 16 + i * 16, top + 13, 5, 0, 7); ctx.fill(); });
  ctx.fillStyle = TERM_DIM; ctx.font = "12px system-ui"; ctx.textAlign = "center"; ctx.fillText(title, x + w / 2, top + 17); ctx.textAlign = "left";
  const lh = 17, maxRows = Math.floor((h - 40) / lh), start = Math.max(0, lines.length - maxRows);
  ctx.font = "12.5px ui-monospace, SFMono-Regular, Consolas, monospace";
  lines.slice(start).forEach(([t, c, step], i) => {
    const y = top + 44 + i * lh;
    if (step !== undefined && step === sel) { ctx.fillStyle = "rgba(242,204,96,.12)"; ctx.fillRect(x + 4, y - 13, w - 8, lh); }
    ctx.fillStyle = c || TERM_FG; ctx.fillText(t, x + 14, y);
    if (rowsOut) rowsOut.push([y, step]);
  });
}

// ==========================================================================
// Tab 1: commands

const S1 = { os: 0, shell: 0, sel: 0, rows: [] };
function steps() {
  const win = S1.os === 0, ps = win && S1.shell === 0, cmd = win && S1.shell === 1;
  const prompt = win ? (ps ? "PS C:\\Users\\you>" : "C:\\Users\\you>") : "you@laptop ~ %";
  const py = win ? "py -3.12" : "python3";
  const act = ps ? ".venv\\Scripts\\Activate.ps1" : cmd ? ".venv\\Scripts\\activate.bat" : "source .venv/bin/activate";
  const sep = win ? "\\" : "/";
  return { prompt, list: [
    { cmd: `${py} --version`, out: ["Python 3.12.10"], what: "Checks that Python is installed, and which version. The course needs 3.10 or newer.",
      fail: win ? "\"py is not recognized\": install Python from python.org and tick \"Add python.exe to PATH\"." : "\"command not found\": install Python 3 (python.org on macOS; sudo apt install python3 python3-venv on Ubuntu)." },
    { cmd: "git clone https://github.com/imdsafi09/robotics-course.git", out: ["Cloning into 'robotics-course'...", "done."], what: "Downloads the course. Without Git, download the ZIP from GitHub and unzip it instead.", fail: "\"git is not recognized\": install Git, or use the ZIP." },
    { cmd: "cd robotics-course", out: [], what: "Every command in the course runs from this folder: the one with requirements.txt in it.", fail: "Check the folder name; if you unzipped, it may be robotics-course-main." },
    { cmd: `${py} -m venv .venv`, out: [], what: "Creates a virtual environment: a private Python in the .venv folder, so the course's packages don't touch anything else.", fail: win ? "Nothing to fix usually; if it fails, reinstall Python with the default options." : "On Ubuntu/Debian: sudo apt install python3-venv, then try again." },
    { cmd: act, out: [], what: "Activates it: from now on, python and pip in this terminal mean the environment's. The prompt gains (.venv). Needed in every new terminal.",
      fail: ps ? "\"running scripts is disabled\": run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once, or skip activating and use .venv\\Scripts\\python.exe instead of python." : "Make sure you are in the course folder and that .venv exists." },
    { cmd: "python -m pip install --upgrade pip", out: ["Successfully installed pip-25.1"], what: "Updates the installer itself; old versions of pip sometimes can't find packages for new Pythons.", fail: "Behind a proxy? pip needs internet access to pypi.org." },
    { cmd: "pip install -r requirements.txt", out: ["Collecting numpy>=1.24 ...", "Successfully installed matplotlib-3.11.2 mujoco-4.1.0 numpy-2.5.5 pytest-9.2.0 ..."], what: "Installs everything in requirements.txt: NumPy, Matplotlib, pytest, and MuJoCo (needed from Lesson 5.4).", fail: "\"No matching distribution\" for mujoco: it needs a common 64-bit platform; everything before Lesson 5.4 works without it." },
    { cmd: `python modules${sep}00-orientation${sep}02-toolchain${sep}sim${sep}setup_sim.py --headless`, out: ["1. Python and the packages in requirements.txt", "   numpy  >=1.24  2.5.5  OK  ...", "everything is ready", "headless checks passed"], what: "This lesson's check: Python, packages, the environment, plotting, floats, seeds, and one lesson's tests.", fail: "It prints what is wrong and how to fix it; the troubleshooting table in the lesson has more." },
    { cmd: `python modules${sep}00-orientation${sep}01-sense-plan-act${sep}sim${sep}loop_sim.py`, out: ["Lesson 0.1: the sense-plan-act loop", "1. open loop against closed loop (20 runs each) ...", "(a window opens with the animation)"], what: "Runs a lesson's simulation: tables first, then an animation window. --headless skips the window, --save loop.gif writes it to a file, --seed 2 changes the random numbers.", fail: "No window? On a server or WSL, use --save anim.gif." },
    { cmd: `pytest modules${sep}00-orientation${sep}01-sense-plan-act`, out: ["FFFFFFF", "7 failed in 0.21s"], what: "Checks your exercises.py. Before you start, every test fails with \"not implemented yet\": that is expected. Fill in a function, run again, watch an F turn into a dot.", fail: "\"No module named pytest\": the environment isn't active (step 5)." },
    { cmd: "python -m http.server 8000", out: ["Serving HTTP on :: port 8000 (http://[::]:8000/) ..."], what: "Serves the course website from your machine: open http://localhost:8000. Ctrl+C stops it.", fail: "\"Address already in use\": pick another port, such as 8001." },
  ] };
}
function buildTab1() {
  panel.innerHTML = `
    <h2>Set up, step by step</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Pick your system. <b>Click a command</b> in the terminal to see what it does and what to do if it fails.</p>
    <div class="btn-row" id="k1"></div>
    <div class="btn-row" id="k1b"></div>
    <div id="st1"></div>`;
  segmented(panel.querySelector("#k1"), ["Windows", "macOS", "Linux"], S1.os, (i) => { S1.os = i; buildTab1(); stage.draw(); });
  if (S1.os === 0) segmented(panel.querySelector("#k1b"), ["PowerShell", "Command Prompt"], S1.shell, (i) => { S1.shell = i; refresh1(); stage.draw(); });
  caption.innerHTML = `<b>Commands</b>: the whole setup as one terminal session. Lines after each command are what you should see.`;
  hint.textContent = "Click a command";
  ptr = { down(p) { for (const [y, st] of S1.rows) if (st !== undefined && p[1] > y - 13 && p[1] < y + 4) { S1.sel = st; refresh1(); stage.draw(); return; } } };
  refresh1();
}
function refresh1() {
  const el = panel.querySelector("#st1"); if (!el) return;
  const st = steps().list[S1.sel];
  el.innerHTML = `<div style="margin:.4rem 0;font:12px ui-monospace,monospace;background:var(--paper-2);padding:.5rem;border-radius:6px;word-break:break-all">${esc(st.cmd)}</div>
    <div class="btn-row" id="cp"></div>
    <p style="font-size:.85rem;margin:.4rem 0"><b>Step ${S1.sel + 1} of ${steps().list.length}.</b> ${esc(st.what)}</p>
    <p style="font-size:.82rem;margin:.4rem 0;color:${RED}"><b>If it fails:</b> <span style="color:var(--ink)">${esc(st.fail)}</span></p>`;
  button(el.querySelector("#cp"), "Copy command", () => { try { navigator.clipboard.writeText(st.cmd); } catch (e) { /* the page may not be allowed to */ } });
}
function draw1(s) {
  const { prompt, list } = steps(), lines = [];
  list.forEach((st, i) => {
    const pre = i >= 4 ? (S1.os === 0 ? "(.venv) " : "(.venv) ") : "";
    const pr = i >= 3 ? prompt.replace("\\Users\\you>", "\\Users\\you\\robotics-course>").replace("~ %", "robotics-course %") : prompt;
    lines.push([`${pre}${pr} ${st.cmd}`, TERM_GREEN, i]);
    st.out.forEach((o) => lines.push([o, /failed/.test(o) ? TERM_YEL : TERM_DIM]));
  });
  S1.rows = [];
  terminal(s, lines, ["PowerShell", "Command Prompt"][S1.shell] && S1.os === 0 ? ["Windows PowerShell", "Command Prompt"][S1.shell] : S1.os === 1 ? "Terminal (zsh)" : "Terminal (bash)", 96, S1.sel, S1.rows);
}

// ==========================================================================
// Tab 2: tests

const IMPLS = [
  ["Correct", "a = (a + pi) % (2 pi); if a <= 0: a += 2 pi; return a - pi", (a) => { let x = (a + Math.PI) % (2 * Math.PI); if (x <= 0) x += 2 * Math.PI; return x - Math.PI; }],
  ["Forgot to wrap", "return a", (a) => a],
  ["[0, 2π) instead", "return a % (2 pi)", (a) => ((a % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)],
  ["Degrees", "return (a + 180) % 360 - 180", (a) => ((((a + 180) % 360) + 360) % 360) - 180],
  ["−π instead of π", "return (a + pi) % (2 pi) - pi   (Python's %)", (a) => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI],
];
const TESTS = [
  ["test_zero", 0, 0], ["test_three_quarter_turn", (3 * Math.PI) / 2, -Math.PI / 2], ["test_negative", (-3 * Math.PI) / 2, Math.PI / 2],
  ["test_pi_stays_pi", Math.PI, Math.PI], ["test_seven", 7, 7 - 2 * Math.PI], ["test_two_turns_back", 0.1 + 4 * Math.PI, 0.1],
];
const S2 = { impl: 1, strict: 0, ran: false };
function runTests() {
  const f = IMPLS[S2.impl][2];
  return TESTS.map(([name, a, want]) => { const got = f(a); const ok = S2.strict ? got === want : Math.abs(got - want) <= Math.max(1e-9 * Math.max(Math.abs(got), Math.abs(want)), 1e-12); return { name, a, want, got, ok }; });
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Reading a test run</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Six tests for <code>wrap_angle</code> (Lesson 0.1, exercise 1), run against five versions of it. Pick one and read what pytest says.</p>
    <div class="btn-row" id="k2"></div>
    <div class="btn-row" id="k2b"></div>
    <div id="st2"></div>
    <p class="note">Each failure names the test, the input and both values: that is usually enough to see the bug. <b>==</b> compares floats exactly. Even the correct version then fails a test: 0.1 + 4π, wrapped back, comes out 3.6 × 10<sup>−16</sup> away from 0.1.</p>`;
  segmented(panel.querySelector("#k2"), IMPLS.map((x) => x[0]), S2.impl, (i) => { S2.impl = i; refresh2(); stage.draw(); });
  segmented(panel.querySelector("#k2b"), ["np.isclose", "=="], S2.strict, (i) => { S2.strict = i; refresh2(); stage.draw(); });
  caption.innerHTML = `<b>Tests</b>: <code>pytest -q</code> on the six tests, as it would print it.`;
  hint.textContent = "Pick a version of the function";
  ptr = { down() {} };
  refresh2();
}
function refresh2() {
  const el = panel.querySelector("#st2"); if (!el) return;
  const r = runTests(), nf = r.filter((x) => !x.ok).length;
  el.innerHTML = `<div style="margin:.4rem 0;font:12px ui-monospace,monospace;background:var(--paper-2);padding:.5rem;border-radius:6px">def wrap_angle(a):<br>&nbsp;&nbsp;&nbsp;&nbsp;${esc(IMPLS[S2.impl][1])}</div>
    <p style="font-size:.85rem">${nf ? `<b style="color:${RED}">${nf} of 6 tests fail.</b>` : `<b style="color:${GREEN}">All 6 tests pass.</b>`}</p>`;
}
function draw2(s) {
  const r = runTests(), lines = [], nf = r.filter((x) => !x.ok).length;
  lines.push(["$ pytest -q modules/00-orientation/01-sense-plan-act -k wrap", TERM_GREEN]);
  lines.push([r.map((x) => (x.ok ? "." : "F")).join("") + "                                                    [100%]", nf ? TERM_RED : TERM_GREEN]);
  if (nf) lines.push(["=================================== FAILURES ===================================", TERM_RED]);
  for (const x of r.filter((y) => !y.ok)) {
    lines.push([`_________________________________ ${x.name} _________________________________`, TERM_RED]);
    lines.push([`    a = ${num(x.a, 6)}`, TERM_FG]);
    lines.push([S2.strict ? `>   assert wrap_angle(a) == ${x.want}` : `>   assert np.isclose(wrap_angle(a), ${num(x.want, 6)})`, TERM_FG]);
    lines.push([S2.strict ? `E   assert ${x.got} == ${x.want}` : `E   assert False`, TERM_RED]);
    if (!S2.strict) lines.push([`E    +  where False = isclose(${num(x.got, 6)}, ${num(x.want, 6)})`, TERM_RED]);
  }
  const summary = nf ? `${nf} failed, ${6 - nf} passed in 0.04s` : "6 passed in 0.03s";
  lines.push([nf ? `============================ ${summary} ============================` : summary, nf ? TERM_RED : TERM_GREEN]);
  terminal(s, lines, "pytest", 96);
}

// ==========================================================================
// Tab 3: floats and seeds

const S3 = { n: 1000, f32: 0, tol: -9, seed: 42, unseeded: [] };
function accumulate(n, f32) { const out = []; let x = 0; const add = f32 ? (a, b) => Math.fround(Math.fround(a) + Math.fround(b)) : (a, b) => a + b; const tenth = f32 ? Math.fround(0.1) : 0.1; for (let k = 1; k <= n; k++) { x = add(x, tenth); out.push(Math.abs(x - k / 10)); } return out; }
function buildTab3() {
  panel.innerHTML = `
    <h2>Floats and seeds</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Left: adding 0.1 again and again, and how far the sum is from the exact value. Right: comparisons that pass or fail at the tolerance you choose, and random numbers with and without a seed.</p>
    <div class="btn-row" id="k3"></div>
    <div id="sl3"></div>
    <div class="btn-row" id="b3"></div>
    <p class="note"><b>float64</b> is what Python and NumPy use: about 16 significant digits. <b>float32</b> keeps about 7, and graphics cards and some sensors use it; its errors are a billion times larger. A good tolerance sits far above rounding errors and far below anything that matters to the robot.</p>`;
  segmented(panel.querySelector("#k3"), ["float64", "float32"], S3.f32, (i) => { S3.f32 = i; stage.draw(); });
  const sl = panel.querySelector("#sl3");
  slider(sl, { label: "additions", min: 10, max: 100000, step: 10, value: S3.n, decimals: 0, onInput: (v) => { S3.n = v; stage.draw(); } });
  slider(sl, { label: "log\u00a0tol", min: -16, max: -1, step: 1, value: S3.tol, decimals: 0, onInput: (v) => { S3.tol = v; stage.draw(); } });
  slider(sl, { label: "seed", min: 0, max: 100, step: 1, value: S3.seed, decimals: 0, onInput: (v) => { S3.seed = v; stage.draw(); } });
  button(panel.querySelector("#b3"), "Draw without a seed", () => { S3.unseeded = Array.from({ length: 4 }, () => Math.random()); stage.draw(); }, { primary: true });
  caption.innerHTML = `<b>Floats & seeds</b>: rounding errors are tiny, real, and grow with the number of operations.`;
  hint.textContent = "Move the sliders";
  ptr = { down() {} };
  S3.unseeded = Array.from({ length: 4 }, () => Math.random());
}
function draw3(s) {
  const ctx = s.ctx, top = 100, w = s.w * 0.55 - 30, h = s.h - top - 60, ox = 60, oy = top + h;
  const e = accumulate(S3.n, S3.f32), lo = -18, hi = S3.f32 ? 2 : -8;
  const X = (k) => ox + (Math.log10(k) / Math.log10(S3.n)) * (w - 20), Y = (v) => oy - ((Math.log10(Math.max(v, 1e-18)) - lo) / (hi - lo)) * h;
  ctx.strokeStyle = GREY; ctx.lineWidth = 1; ctx.strokeRect(ox, top, w - 20, h);
  ctx.font = "11px system-ui"; ctx.fillStyle = "#6b7280";
  for (let p = lo; p <= hi; p += 2) { const y = Y(10 ** p); ctx.fillText(`1e${p}`, ox - 40, y + 4); ctx.strokeStyle = "rgba(0,0,0,.06)"; ctx.beginPath(); ctx.moveTo(ox, y); ctx.lineTo(ox + w - 20, y); ctx.stroke(); }
  ctx.fillText("additions (log scale)", ox + w / 2 - 60, oy + 30);
  ctx.save(); ctx.translate(16, top + h / 2 + 50); ctx.rotate(-Math.PI / 2); ctx.fillText("|sum − exact|  (0 drawn at 1e-18)", 0, 0); ctx.restore();
  ctx.strokeStyle = S3.f32 ? ORANGE : BLUE; ctx.lineWidth = 1.5; ctx.beginPath();
  const stride = Math.max(1, Math.floor(e.length / 600));
  for (let k = 0; k < e.length; k += stride) { const x = X(k + 1), y = Y(e[k]); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  ctx.stroke();
  const eps = S3.f32 ? 2 ** -23 : 2 ** -52;
  ctx.setLineDash([4, 4]); ctx.strokeStyle = INK; ctx.beginPath(); ctx.moveTo(ox, Y(eps)); ctx.lineTo(ox + w - 20, Y(eps)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = INK; ctx.fillText(`machine epsilon ${S3.f32 ? "2^-23" : "2^-52"}`, ox + 6, Y(eps) - 5);
  ctx.font = "bold 12px system-ui"; ctx.fillText(`after ${S3.n} additions the sum is off by ${e[e.length - 1].toExponential(2)}`, ox, top - 10);
  // comparisons at a tolerance
  const rx = ox + w + 20, tol = 10 ** S3.tol;
  let th = 0; const c = Math.cos(Math.PI / 180), sn = Math.sin(Math.PI / 180); let vx = 1, vy = 0; for (let i = 0; i < 360 * 100; i++) { const nx = c * vx - sn * vy; vy = sn * vx + c * vy; vx = nx; } th = Math.hypot(vx - 1, vy);
  const comps = [["0.1 + 0.2 vs 0.3", 0.1 + 0.2, 0.3, 0], [`sum of ${S3.n} × 0.1 vs ${S3.n / 10}`, S3.n / 10 + e[e.length - 1], S3.n / 10, 0], ["unit vector after 100 turns of 1° steps", 1 + th, 1, 0], ["1e-20 vs 0 (relative only)", 1e-20, 0, 0], ["1e-20 vs 0 (abs_tol 1e-12)", 1e-20, 0, 1e-12], ["1.0 vs 1.001", 1.0, 1.001, 0]];
  ctx.font = "bold 13px system-ui"; ctx.fillStyle = INK; ctx.fillText(`isclose with rel_tol = 1e${S3.tol}`, rx, top + 4);
  ctx.font = "12px system-ui";
  comps.forEach(([lab, a, b, at], i) => { const ok = Math.abs(a - b) <= Math.max(tol * Math.max(Math.abs(a), Math.abs(b)), at); const y = top + 28 + i * 22; ctx.fillStyle = ok ? GREEN : RED; ctx.fillText(ok ? "✓ close" : "✗ not close", rx, y); ctx.fillStyle = INK; ctx.fillText(lab, rx + 82, y); });
  const sy = top + 28 + comps.length * 22 + 24;
  ctx.font = "bold 13px system-ui"; ctx.fillText(`random numbers, seed ${S3.seed}`, rx, sy);
  ctx.font = "12px ui-monospace, monospace";
  for (const run of [1, 2]) { const r = rng(S3.seed); ctx.fillStyle = INK; ctx.fillText(`run ${run}: ` + Array.from({ length: 4 }, () => r.n().toFixed(4).padStart(8)).join(""), rx, sy + 22 * run); }
  ctx.fillStyle = GREEN; ctx.font = "12px system-ui"; ctx.fillText("the same every time", rx, sy + 66);
  ctx.fillStyle = INK; ctx.font = "bold 13px system-ui"; ctx.fillText("without a seed", rx, sy + 96);
  ctx.font = "12px ui-monospace, monospace"; ctx.fillText(S3.unseeded.map((v) => v.toFixed(4).padStart(8)).join(""), rx, sy + 118);
  ctx.fillStyle = ORANGE; ctx.font = "12px system-ui"; ctx.fillText("different every click: a bug you can't repeat", rx, sy + 140);
}

// ==========================================================================
let ptr = { down() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => ptr.down(pos(e)));

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Commands", "Tests", "Floats & seeds"], (i) => {
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#tests": 1, "#floats": 2 }[location.hash] ?? 0);
reportHeight();
