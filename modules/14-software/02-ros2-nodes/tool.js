// Node Lab: Lesson 14.2
//   Tab 1  "Graph"     the robocourse package's nodes and topics; click a node for its code and parameters
//   Tab 2  "Run"       the whole system on the map: click to send goals; lookahead, speed, robot radius
//   Tab 3  "Break it"  one integration bug at a time, what the robot does and what the log says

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
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
let gen = 0;
function startLoop(fn) { const my = ++gen; let last = performance.now(); const frame = (t) => { if (my !== gen) return; const dt = Math.min(0.1, (t - last) / 1000); last = t; if (fn(dt) === false) { gen++; stage.draw(); return; } stage.draw(); requestAnimationFrame(frame); }; requestAnimationFrame(frame); }
function stopLoop() { gen++; }

// ==========================================================================
// Tab 1: the graph

const NODES = {
  sim: { x: 0.1, y: 0.88, sub: ["/cmd_vel"], pub: ["/joint_states", "/scan", "/ground_truth"], params: "wheel_base 0.30, wheel_radius 0.05, wheel_noise 0.02, start [1, 1, 0], cmd_timeout 0.5",
    code: `def step(self):                       # 50 Hz timer
    v, om = self.cmd                      # last /cmd_vel (zero after cmd_timeout)
    wl = (v - om * self.wb / 2) / self.wr # wheel rates for the command
    wr = (v + om * self.wb / 2) / self.wr
    ...                                   # move by the robot's TRUE geometry
    js = JointState()
    js.header.stamp = now.to_msg()
    js.name = ["left_wheel_joint", "right_wheel_joint"]
    js.velocity = [wl, wr]
    self.joint_pub.publish(js)` },
  map_server: { x: 0.1, y: 0.1, sub: [], pub: ["/map"], params: "map_file (maps/room.txt), resolution 0.1",
    code: `msg = OccupancyGrid()
msg.header.frame_id = "map"
msg.info.resolution = 0.1
msg.info.height, msg.info.width = grid.shape
msg.data = [int(v) for v in grid.ravel()]   # row-major from the origin
self.pub = self.create_publisher(OccupancyGrid, "map", MAP_QOS)  # transient local
self.pub.publish(msg)                        # once` },
  odometry: { x: 0.5, y: 0.88, sub: ["/joint_states"], pub: ["/odom", "/tf (odom -> base_link)"], params: "wheel_base 0.30, wheel_radius 0.05",
    code: `def on_joints(self, msg):
    t = core.stamp_to_sec(msg.header.stamp.sec, msg.header.stamp.nanosec)
    il = msg.name.index("left_wheel_joint")
    ir = msg.name.index("right_wheel_joint")
    vl, vr = msg.velocity[il] * self.wr, msg.velocity[ir] * self.wr
    self.pose = core.diff_drive_odometry(self.pose, vl, vr, self.wb, t - self.last)
    odom.header.stamp = msg.header.stamp     # the measurement's time
    self.tf.sendTransform(tf)` },
  planner: { x: 0.5, y: 0.1, sub: ["/map", "/goal_pose", "/tf"], pub: ["/plan"], params: "robot_radius 0.25",
    code: `def on_goal(self, msg):
    tf = self.tf_buffer.lookup_transform("map", "base_link", Time())
    start = core.world_to_grid(tf.transform.translation.x, ...)
    goal = core.world_to_grid(msg.pose.position.x, ...)
    cells = core.astar(self.blocked, start, goal)   # blocked = inflated map
    path = Path(); path.header.frame_id = "map"
    for i, j in cells: ... path.poses.append(ps)
    self.pub.publish(path)` },
  follower: { x: 0.88, y: 0.5, sub: ["/plan", "/tf"], pub: ["/cmd_vel"], params: "lookahead 0.4, speed 0.4, rate 20",
    code: `def tick(self):                      # 20 Hz timer
    tf = self.tf_buffer.lookup_transform("map", "base_link", Time())
    q = tf.transform.rotation
    yaw = core.quaternion_to_yaw(q.x, q.y, q.z, q.w)
    v, om, done = core.pure_pursuit_cmd(pose, self.path, lookahead, speed)
    cmd = Twist(); cmd.linear.x, cmd.angular.z = v, om
    self.pub.publish(cmd)` },
  rviz: { x: 0.88, y: 0.1, sub: ["/map", "/plan", "/scan", "/tf"], pub: ["/goal_pose"], params: "(a person clicks 2D Goal Pose)", code: `# RViz is a tool, not part of the package:
# its "2D Goal Pose" button publishes a
# geometry_msgs/PoseStamped on /goal_pose` },
  static_tf: { x: 0.12, y: 0.5, sub: [], pub: ["/tf_static (map -> odom, base_link -> laser)"], params: "(tf2_ros static_transform_publisher, from the launch file)", code: `Node(package="tf2_ros", executable="static_transform_publisher",
     arguments=["--frame-id", "map", "--child-frame-id", "odom"])` },
};
const EDGES = [["follower", "sim", "/cmd_vel"], ["sim", "odometry", "/joint_states"], ["odometry", "planner", "/tf"], ["odometry", "follower", "/tf"], ["map_server", "planner", "/map"], ["rviz", "planner", "/goal_pose"], ["planner", "follower", "/plan"], ["static_tf", "planner", "/tf_static"], ["static_tf", "follower", "/tf_static"], ["map_server", "rviz", "/map"], ["sim", "rviz", "/scan"]];
const S1 = { sel: "odometry" };
const L1 = {};
function refresh1() {
  const d = panel.querySelector("#d1");
  if (!d) return;
  const n = NODES[S1.sel];
  d.innerHTML = `<h3 style="margin:.4rem 0 .2rem;font-size:.9rem">${S1.sel}</h3>
    ${stats([["subscribes", n.sub.join(", ") || "–", ""], ["publishes", n.pub.join(", "), ""], ["parameters", n.params, ""]])}
    <pre style="font-size:.7rem;line-height:1.25;background:var(--paper-2);padding:.5rem;border-radius:6px;overflow-x:auto;white-space:pre">${esc(n.code)}</pre>`;
}
function buildTab1() {
  panel.innerHTML = `
    <h2>The package's graph</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Five nodes from the robocourse package, the static transform publisher from the launch file, and RViz. Arrows are topics. <b>Click a node</b> to see what it does.</p>
    <div id="d1"></div>
    <p class="note">Each node's callback unpacks messages, calls one function in <b>core.py</b>, and packs the answer. All the algorithms are in core, where they can be tested without ROS.</p>`;
  caption.innerHTML = `<b>Graph</b>: nodes (boxes) and the topics between them. What <code>rqt_graph</code> would draw.`;
  hint.textContent = "Click a node";
  stopLoop();
  ptr = { down(p) { for (const [k, b] of Object.entries(L1)) if (p[0] > b[0] && p[0] < b[0] + b[2] && p[1] > b[1] && p[1] < b[1] + b[3]) { S1.sel = k; refresh1(); stage.draw(); } } };
  refresh1();
}
function draw1(s) {
  const { ctx } = s, top = 100, pad = 40, W = s.w - 2 * pad, H = s.h - top - 40, bw = 120, bh = 42;
  const P = (n) => [pad + n.x * W, top + 10 + n.y * H];
  ctx.font = "10px system-ui";
  for (const [a, b, label] of EDGES) {
    const [x1, y1] = P(NODES[a]), [x2, y2] = P(NODES[b]), ang = Math.atan2(y2 - y1, x2 - x1);
    const ux = Math.cos(ang), uy = Math.sin(ang), cut = Math.min((bw / 2 + 4) / Math.max(Math.abs(ux), 1e-9), (bh / 2 + 4) / Math.max(Math.abs(uy), 1e-9));
    const ex = x2 - ux * cut, ey = y2 - uy * cut;
    const hl = a === S1.sel || b === S1.sel;
    ctx.strokeStyle = hl ? BLUE : "#c9ced6"; ctx.lineWidth = hl ? 2 : 1.3;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.fillStyle = hl ? BLUE : "#c9ced6"; ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex - 9 * Math.cos(ang - 0.4), ey - 9 * Math.sin(ang - 0.4)); ctx.lineTo(ex - 9 * Math.cos(ang + 0.4), ey - 9 * Math.sin(ang + 0.4)); ctx.fill();
    ctx.fillStyle = hl ? BLUE : "#59636e"; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText(label, (x1 + ex) / 2, (y1 + ey) / 2 - 2);
  }
  for (const [k, n] of Object.entries(NODES)) {
    const [x, y] = P(n), sel = k === S1.sel, tool = k === "rviz" || k === "static_tf";
    L1[k] = [x - bw / 2, y - bh / 2, bw, bh];
    ctx.fillStyle = sel ? BLUE : tool ? "#eef1f4" : "#fff"; ctx.strokeStyle = sel ? BLUE : tool ? GREY : INK; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.roundRect(x - bw / 2, y - bh / 2, bw, bh, 8); ctx.fill(); ctx.stroke();
    ctx.fillStyle = sel ? "#fff" : INK; ctx.font = "600 12px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(k, x, y - (tool ? 0 : 6));
    if (!tool) { ctx.font = "10px system-ui"; ctx.fillStyle = sel ? "#dbe5ff" : "#59636e"; ctx.fillText(`${k === "map_server" ? "map" : k}_node.py`, x, y + 9); }
  }
}

// ==========================================================================
// The system in JS: the same map, core functions and nodes, in one loop

const GW = 60, GH = 40, RES = 0.1;
const GRID = (() => {
  const g = Array.from({ length: GH }, () => new Uint8Array(GW));
  for (let i = 0; i < GW; i++) { g[0][i] = 1; g[GH - 1][i] = 1; }
  for (let j = 0; j < GH; j++) { g[j][0] = 1; g[j][GW - 1] = 1; }
  for (let j = 0; j < 27; j++) g[j][20] = 1;
  for (let j = 13; j < 40; j++) g[j][40] = 1;
  for (let j = 28; j < 32; j++) for (let i = 48; i < 53; i++) g[j][i] = 1;
  for (let j = 20; j < 24; j++) for (let i = 7; i < 12; i++) g[j][i] = 1;
  return g;
})();
function inflate(radius) {                                   // exercise 7
  const r = radius / RES, R = Math.ceil(r), out = GRID.map((row) => Uint8Array.from(row));
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) if (GRID[j][i])
    for (let dj = -R; dj <= R; dj++) for (let di = -R; di <= R; di++) if (di * di + dj * dj <= r * r) { const a = j + dj, b = i + di; if (a >= 0 && a < GH && b >= 0 && b < GW) out[a][b] = 1; }
  return out;
}
function astar(bl, s, g) {
  if (bl[s[1]]?.[s[0]] !== 0 || bl[g[1]]?.[g[0]] !== 0) return [];
  const key = (c) => c[1] * GW + c[0], h = (c) => { const dx = Math.abs(c[0] - g[0]), dy = Math.abs(c[1] - g[1]); return Math.max(dx, dy) + (Math.SQRT2 - 1) * Math.min(dx, dy); };
  const gs = new Map([[key(s), 0]]), came = new Map(), open = [[h(s), s]];
  while (open.length) {
    let bi = 0; for (let k = 1; k < open.length; k++) if (open[k][0] < open[bi][0]) bi = k;
    const [, c] = open.splice(bi, 1)[0];
    if (c[0] === g[0] && c[1] === g[1]) { const p = [c]; let k = key(c); while (came.has(k)) { const q = came.get(k); p.push(q); k = key(q); } return p.reverse(); }
    for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
      if (!di && !dj) continue;
      const n = [c[0] + di, c[1] + dj];
      if (n[0] < 0 || n[0] >= GW || n[1] < 0 || n[1] >= GH || bl[n[1]][n[0]]) continue;
      if (di && dj && (bl[c[1]][c[0] + di] || bl[c[1] + dj][c[0]])) continue;
      const ng = gs.get(key(c)) + (di && dj ? Math.SQRT2 : 1);
      if (ng < (gs.get(key(n)) ?? Infinity)) { gs.set(key(n), ng); came.set(key(n), c); open.push([ng + h(n), n]); }
    }
  }
  return [];
}
function pursuit(pose, path, L, vmax) {                     // pure pursuit, as core.pure_pursuit_cmd
  const [x, y, th] = pose, end = path[path.length - 1], dEnd = Math.hypot(end[0] - x, end[1] - y);
  if (dEnd < 0.1) return [0, 0, true];
  let i = 0, best = Infinity; path.forEach((p, k) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < best) { best = d; i = k; } });
  let j = i; while (j < path.length - 1 && Math.hypot(path[j][0] - x, path[j][1] - y) < L) j++;
  const [gx, gy] = path[j], ly = -Math.sin(th) * (gx - x) + Math.cos(th) * (gy - y), L2 = Math.max((gx - x) ** 2 + (gy - y) ** 2, 1e-9);
  const v = Math.max(0.1 * vmax, vmax * Math.min(1, dEnd / L));
  return [v, Math.max(-1.5, Math.min(1.5, (2 * v * ly) / L2)), false];
}
function arc(p, vl, vr, wb, dt) {                           // exercise 9
  const v = 0.5 * (vl + vr), om = (vr - vl) / wb;
  if (Math.abs(om) < 1e-9) return [p[0] + v * dt * Math.cos(p[2]), p[1] + v * dt * Math.sin(p[2]), p[2]];
  const R = v / om, th2 = p[2] + om * dt;
  return [p[0] + R * (Math.sin(th2) - Math.sin(p[2])), p[1] - R * (Math.cos(th2) - Math.cos(p[2])), th2];
}
const q2yaw = (x, y, z, w) => Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
function newSystem(opts) {
  return { t: 0, truth: [1, 1, 0], odom: [1, 1, 0], cmd: [0, 0], lastCmd: -1, path: null, plan: null, trailT: [[1, 1]], trailO: [[1, 1]], logs: [], r: rng(3), opts, nextCtrl: 0, mapAt: opts.lateMap ? 2.0 : 0, goal: null, reached: false, ...opts };
}
function log(sys, lvl, node, msg) { if (sys.logs.length && sys.logs[sys.logs.length - 1].msg === msg) return; sys.logs.push({ t: sys.t, lvl, node, msg }); if (sys.logs.length > 40) sys.logs.shift(); }
function sendGoal(sys, gx, gy) {                              // the planner node's on_goal
  sys.goal = [gx, gy]; sys.reached = false;
  if (sys.lateMap) { log(sys, "WARN", "planner", "no map yet"); sys.plan = null; return; }
  if (sys.noMapOdom) { log(sys, "WARN", "planner", `where am I? "map" passed to lookupTransform argument does not exist.`); return; }
  const bl = inflate(sys.radius), s = [Math.floor(sys.odom[0] / RES), Math.floor(sys.odom[1] / RES)], g = [Math.floor(gx / RES), Math.floor(gy / RES)];
  const cells = astar(bl, s, g);
  if (!cells.length) { log(sys, "WARN", "planner", `no path from (${num(sys.odom[0], 2)}, ${num(sys.odom[1], 2)}) to (${num(gx, 2)}, ${num(gy, 2)})`); return; }
  sys.plan = cells.map(([i, j]) => [(i + 0.5) * RES, (j + 0.5) * RES]); sys.plan[sys.plan.length - 1] = [gx, gy];
  log(sys, "INFO", "planner", `planned ${cells.length} cells to (${num(gx, 2)}, ${num(gy, 2)})`);
  log(sys, "INFO", "follower", `following a path of ${cells.length} points`);
}
function stepSystem(sys, dt) {
  const n = Math.max(1, Math.round(dt / 0.02));
  for (let k = 0; k < n; k++) {
    sys.t += 0.02;
    if (sys.plan && sys.t >= sys.nextCtrl) {                     // follower, 20 Hz
      sys.nextCtrl = sys.t + 0.05;
      const q = [0, 0, Math.sin(sys.odom[2] / 2), Math.cos(sys.odom[2] / 2)];
      const yaw = sys.quatBug ? q2yaw(q[3], q[0], q[1], q[2]) : q2yaw(...q);
      const [v, om, done] = pursuit([sys.odom[0], sys.odom[1], yaw], sys.plan, sys.lookahead, sys.speed);
      sys.cmd = [v, om]; sys.lastCmd = sys.t;
      if (done) { log(sys, "INFO", "follower", "goal reached"); sys.plan = null; sys.reached = true; sys.cmd = [0, 0]; }
    }
    let [v, om] = sys.cmd; if (sys.t - sys.lastCmd > 0.5) { v = 0; om = 0; }
    const wl = (v - om * 0.15) / 0.05 + 0.4 * sys.r.n(), wr = (v + om * 0.15) / 0.05 + 0.4 * sys.r.n();
    const nt = arc(sys.truth, wl * 0.0505, wr * 0.0505, 0.305, 0.02), ci = Math.floor(nt[0] / RES), cj = Math.floor(nt[1] / RES);
    if (GRID[cj]?.[ci] === 0) sys.truth = nt; else if (Math.abs(v) > 0) log(sys, "INFO", "sim", "(the robot is against a wall; its wheels still turn)");
    sys.odom = arc(sys.odom, wl * 0.05, wr * 0.05, 0.30, 0.02);  // odometry node: nominal geometry
    if (Math.round(sys.t / 0.02) % 5 === 0) { sys.trailT.push([sys.truth[0], sys.truth[1]]); sys.trailO.push([sys.odom[0], sys.odom[1]]); }
  }
}
const toMap = (p, M) => [(p[0] - M.x) / M.k, (M.y + GH * RES * M.k - p[1]) / M.k];
function drawSystem(ctx, sys, M) {
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) if (GRID[j][i]) { ctx.fillStyle = "#59636e"; ctx.fillRect(M.x + i * RES * M.k, M.y + (GH - 1 - j) * RES * M.k, RES * M.k + 0.5, RES * M.k + 0.5); }
  const P = (x, y) => [M.x + x * M.k, M.y + (GH * RES - y) * M.k];
  // inflated margin
  const bl = inflate(sys.radius); ctx.fillStyle = "rgba(209,36,47,.08)";
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) if (bl[j][i] && !GRID[j][i]) ctx.fillRect(M.x + i * RES * M.k, M.y + (GH - 1 - j) * RES * M.k, RES * M.k, RES * M.k);
  const line = (pts, col, w, dash) => { if (!pts || pts.length < 2) return; ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...P(...p)) : ctx.moveTo(...P(...p)))); ctx.stroke(); ctx.setLineDash([]); };
  line(sys.plan, ORANGE, 2);
  line(sys.trailO, BLUE, 1.5, [5, 4]);
  line(sys.trailT, INK, 2);
  if (sys.goal) { const g = P(...sys.goal); ctx.fillStyle = ORANGE; ctx.beginPath(); ctx.arc(g[0], g[1], 6, 0, 7); ctx.fill(); }
  for (const [pose, col] of [[sys.odom, BLUE], [sys.truth, INK]]) {
    const c = P(pose[0], pose[1]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(c[0], c[1], 0.15 * M.k, 0, 7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(...c); ctx.lineTo(c[0] + 0.25 * M.k * Math.cos(pose[2]), c[1] - 0.25 * M.k * Math.sin(pose[2])); ctx.stroke();
  }
}
function layoutMap(s, top, bottom = 20) { const k = Math.min((s.w - 40) / (GW * RES), (s.h - top - bottom) / (GH * RES)); return { k, x: (s.w - GW * RES * k) / 2, y: top }; }

// ==========================================================================
// Tab 2: run

const S2 = { lookahead: 0.4, speed: 0.4, radius: 0.25, sys: null };
function reset2() { stopLoop(); S2.sys = newSystem({ lookahead: S2.lookahead, speed: S2.speed, radius: S2.radius }); refresh2(); stage.draw(); startLoop((dt) => { stepSystem(S2.sys, dt); refresh2(); return true; }); }
function refresh2() {
  const st = panel.querySelector("#st2");
  if (!st || !S2.sys) return;
  const s = S2.sys, e = Math.hypot(s.odom[0] - s.truth[0], s.odom[1] - s.truth[1]);
  st.innerHTML = stats([
    ["time", `${num(s.t, 1)} s`, s.plan ? "following" : s.reached ? "goal reached" : "waiting for a goal"],
    ["/cmd_vel", `${num(s.cmd[0], 2)} m/s`, `${num(s.cmd[1], 2)} rad/s`],
    ["odometry drift", `${num(100 * e, 1)} cm`, "from the truth"],
  ]);
  const lg = panel.querySelector("#lg2");
  if (lg) lg.innerHTML = s.logs.slice(-6).map((l) => `<div style="color:${l.lvl === "WARN" ? RED : "inherit"}">[${l.lvl}] [${num(l.t, 2)}] [${l.node}]: ${esc(l.msg)}</div>`).join("");
}
function buildTab2() {
  panel.innerHTML = `
    <h2>Run the system</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">The planner, follower, odometry and simulator from the package, on its map. <b>Click the map</b> to send a goal, as RViz's 2D Goal Pose would.</p>
    <div id="sl2"></div>
    <div class="btn-row" id="b2"></div>
    <div id="st2"></div>
    <div id="lg2" style="font:11px/1.35 ui-monospace,monospace;background:var(--paper-2);padding:.4rem;border-radius:6px;min-height:5.5rem"></div>
    <p class="note">The robot stops within 10 cm of the goal <i>as odometry sees it</i>. Its true position drifts away goal after goal: its wheels are 1 % bigger and 1.7 % further apart than the nodes assume. A long lookahead (<b>ahead</b>) cuts corners into the shaded margin.</p>`;
  const sl = panel.querySelector("#sl2");
  slider(sl, { label: "ahead", min: 0.1, max: 1.2, step: 0.05, value: S2.lookahead, unit: " m", decimals: 2, onInput: (v) => { S2.lookahead = v; if (S2.sys) S2.sys.lookahead = v; } });
  slider(sl, { label: "speed", min: 0.1, max: 1.0, step: 0.05, value: S2.speed, unit: " m/s", decimals: 2, onInput: (v) => { S2.speed = v; if (S2.sys) S2.sys.speed = v; } });
  slider(sl, { label: "radius", min: 0.1, max: 0.6, step: 0.05, value: S2.radius, unit: " m", decimals: 2, onInput: (v) => { S2.radius = v; if (S2.sys) S2.sys.radius = v; stage.draw(); } });
  button(panel.querySelector("#b2"), "Reset", reset2);
  caption.innerHTML = `<b>Run</b>: /plan (<span style="color:${ORANGE}">orange</span>), the pose by odometry (<span style="color:${BLUE}">blue, dashed</span>) and the true robot (black). Shaded: the inflated margin.`;
  hint.textContent = "Click the map to send a goal";
  ptr = { down(p) { if (!L2.k) return; const [x, y] = toMap(p, L2); if (x > 0 && x < GW * RES && y > 0 && y < GH * RES) sendGoal(S2.sys, x, y); } };
  reset2();
}
const L2 = {};
function draw2(s) { if (!S2.sys) return; Object.assign(L2, layoutMap(s, 96)); drawSystem(s.ctx, S2.sys, L2); }

// ==========================================================================
// Tab 3: break it

const BUGS = [["None", {}], ["No map → odom", { noMapOdom: true }], ["Late, volatile /map", { lateMap: true }], ["Quaternion order", { quatBug: true }]];
const S3 = { bug: 0, sys: null };
function reset3() {
  stopLoop();
  S3.sys = newSystem({ lookahead: 0.4, speed: 0.4, radius: 0.25, ...BUGS[S3.bug][1] });
  log(S3.sys, "INFO", "map_server", "map 60 x 40 cells at 0.1 m");
  if (!S3.sys.lateMap) log(S3.sys, "INFO", "planner", "got the map: 60 x 40, inflated by 2.5 cells");
  S3.sys.t = 0.5; sendGoal(S3.sys, 5.0, 1.0);
  startLoop((dt) => { stepSystem(S3.sys, dt * 2); refresh3(); return S3.sys.t < 40; });
  refresh3(); stage.draw();
}
function refresh3() {
  const st = panel.querySelector("#st3");
  if (!st || !S3.sys) return;
  const s = S3.sys, off = Math.hypot(s.truth[0] - 5, s.truth[1] - 1);
  st.innerHTML = stats([
    ["follower says", s.reached ? "goal reached" : s.plan ? "following" : "–", `${num(s.t, 1)} s`],
    ["truth", `${num(off, 2)} m`, "from the goal"],
  ]);
  const lg = panel.querySelector("#lg3");
  if (lg) lg.innerHTML = s.logs.slice(-7).map((l) => `<div style="color:${l.lvl === "WARN" ? RED : "inherit"}">[${l.lvl}] [${num(l.t, 2)}] [${l.node}]: ${esc(l.msg)}</div>`).join("");
}
function buildTab3() {
  panel.innerHTML = `
    <h2>Integration bugs</h2>
    <p style="font-size:.78rem;color:var(--ink-2);margin:.1rem 0 .3rem">Every node passes its own tests. Pick a mistake in the wiring, and send the robot to (5.0, 1.0) at double speed.</p>
    <div class="btn-row" id="k3"></div>
    <div class="btn-row" id="b3"></div>
    <div id="st3"></div>
    <div id="lg3" style="font:11px/1.35 ui-monospace,monospace;background:var(--paper-2);padding:.4rem;border-radius:6px;min-height:6.5rem"></div>
    <p class="note"><b>No map → odom</b>: the launch file left out a static transform, and the planner can't find the robot. <b>Late, volatile /map</b>: the map was published before the planner subscribed. <b>Quaternion order</b>: the follower reads (w, x, y, z); it drives into a wall, the wheels keep turning, and odometry reports the goal reached.</p>`;
  segmented(panel.querySelector("#k3"), BUGS.map((b) => b[0]), S3.bug, (i) => { S3.bug = i; reset3(); });
  button(panel.querySelector("#b3"), "Run again", reset3, { primary: true });
  caption.innerHTML = `<b>Break it</b>: the same system with one mistake. Black: the true robot; blue: where odometry thinks it is.`;
  hint.textContent = "Pick a bug";
  ptr = { down() {} };
  reset3();
}
const L3 = {};
function draw3(s) { if (!S3.sys) return; Object.assign(L3, layoutMap(s, 96)); drawSystem(s.ctx, S3.sys, L3); }

// ==========================================================================
let ptr = { down() {} };
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => ptr.down(pos(e)));

stage.onDraw = (s) => [draw1, draw2, draw3][tab](s);
const builders = [buildTab1, buildTab2, buildTab3];
const selectTab = tabs(document.getElementById("tabs"), ["Graph", "Run", "Break it"], (i) => {
  stopLoop();
  tab = i;
  builders[i]();
  stage.draw();
});

selectTab({ "#run": 1, "#break": 2 }[location.hash] ?? 0);
reportHeight();
