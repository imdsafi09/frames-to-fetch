"""Lesson 14.1 simulation: the ideas behind ROS 2, in a small discrete-event simulator.

A mobile robot's software as ROS 2 would organize it: nodes that publish and subscribe to topics, timers, executors
that run callbacks, services, and a TF tree (map -> odom -> base_link -> laser). Everything runs in simulated time,
with network latency, message loss and the time each callback takes, so the timing problems of a real robot show up
and can be measured. ROS 2 itself is not needed. Six acts, printed as tables, then an animation.

  1. The graph: the nodes, the topics between them and what flows (like ros2 node list / topic info / topic hz).
  2. Quality of service: queue depth on a slow subscriber, reliable or best effort over a lossy link, late joiners.
  3. Executors: a slow callback sharing a thread with the controller, and what it does to the robot's driving.
  4. Services: a synchronous call from inside a callback deadlocks a single-threaded executor; async doesn't.
  5. TF and time: lidar points placed with the transform at the scan's time, or with the latest one.
  6. map, odom, base_link: odometry is smooth and drifts; localization is right and jumps.

Run:
    python ros_sim.py               # tables, then the animation
    python ros_sim.py --headless    # tables and checks only
    python ros_sim.py --save ros.gif
    python ros_sim.py --seed 2

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
import time

import numpy as np

# ==========================================================================
# The lesson's functions (the same as solutions.py)


def se2(x, y, theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def se2_inverse(T):
    out = np.eye(3)
    out[:2, :2] = T[:2, :2].T
    out[:2, 2] = -T[:2, :2].T @ T[:2, 2]
    return out


def xyt(T):
    return float(T[0, 2]), float(T[1, 2]), math.atan2(T[1, 0], T[0, 0])


def interpolate_se2(p0, p1, s):
    d = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
    return (p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]),
            (p0[2] + s * d + math.pi) % (2 * math.pi) - math.pi)


def buffer_lookup(stamps, poses, t, tolerance=1e-9):
    if t < stamps[0] - tolerance or t > stamps[-1] + tolerance:
        raise LookupError(f"extrapolation: {t:.3f} is outside [{stamps[0]:.3f}, {stamps[-1]:.3f}]")
    t = min(max(t, stamps[0]), stamps[-1])
    i = int(np.searchsorted(stamps, t, side="right")) - 1
    if i >= len(stamps) - 1:
        return tuple(poses[-1])
    return interpolate_se2(poses[i], poses[i + 1], (t - stamps[i]) / (stamps[i + 1] - stamps[i]))


def transform_points(T, pts):
    return np.atleast_2d(pts) @ T[:2, :2].T + T[:2, 2]


def keep_last_push(queue, msg, depth):
    dropped = queue.pop(0) if len(queue) >= depth else None
    queue.append(msg)
    return dropped


# ==========================================================================
# A miniature ROS 2: simulated time, links, QoS, nodes, executors, services, TF


class World:
    """Simulated time and an event queue."""

    def __init__(self, rng):
        self.t, self.q, self.seq, self.rng = 0.0, [], 0, rng

    def at(self, t, fn):
        heapq.heappush(self.q, (t, self.seq, fn))
        self.seq += 1

    def run(self, until):
        while self.q and self.q[0][0] <= until:
            t, _, fn = heapq.heappop(self.q)
            self.t = t
            fn()
        self.t = until


class QoS:
    """depth: KEEP_LAST history depth. reliable: retransmit lost messages (RELIABLE) or not (BEST_EFFORT).
    transient_local: the publisher keeps its last messages for subscribers that join later (TRANSIENT_LOCAL)."""

    def __init__(self, depth=10, reliable=True, transient_local=False):
        self.depth, self.reliable, self.transient_local = depth, reliable, transient_local


class Link:
    """The network between two processes: latency (s) with jitter, and a chance of losing each message. A reliable
    sender that hears nothing resends after rto."""

    def __init__(self, latency=0.0005, jitter=0.0002, loss=0.0, rto=0.03):
        self.latency, self.jitter, self.loss, self.rto = latency, jitter, loss, rto


LOCAL = Link()


class Executor:
    """Runs a node's callbacks on `threads` threads. A callback becomes ready (a timer fired, a message arrived, a
    response came back), waits for a free thread, and occupies it for its duration. Ready callbacks are served
    oldest first. What a callback publishes leaves when it finishes."""

    def __init__(self, world, threads=1, name="executor"):
        self.w, self.threads, self.free, self.ready, self.name = world, threads, threads, [], name
        self.blocked = 0

    def add(self, fn, duration, label):
        heapq.heappush(self.ready, (self.w.t, self.w.seq, fn, duration, label))
        self.w.seq += 1
        self.dispatch()

    def dispatch(self):
        while self.free > 0 and self.ready:
            ready_t, _, fn, dur, label = heapq.heappop(self.ready)
            self.free -= 1
            start = self.w.t
            outbox = []
            ctx = {"start": start, "ready": ready_t, "label": label, "outbox": outbox, "block": None}
            fn(ctx)
            if ctx["block"] is not None:                    # a synchronous call: the thread waits for the answer
                self.blocked += 1
                ctx["block"](lambda c=ctx, d=dur: self._finish(c, d))
                continue
            self.w.at(start + dur, lambda c=ctx: self._finish(c, 0.0))

    def _finish(self, ctx, extra):
        def done():
            for send in ctx["outbox"]:
                send()
            self.free += 1
            self.dispatch()
        if extra > 0:
            self.w.at(self.w.t + extra, done)
        else:
            done()


class Node:
    def __init__(self, world, name, executor, link=LOCAL):
        self.w, self.name, self.ex, self.link = world, name, executor, link
        self.stats = {}

    def create_timer(self, period, cb, duration, label=None, phase=0.0):
        label = label or f"{self.name}/timer"

        def tick():
            self.ex.add(lambda ctx: cb(ctx), duration, label)
            self.w.at(self.w.t + period, tick)
        self.w.at(phase, tick)


class Topic:
    def __init__(self, world, name):
        self.w, self.name, self.subs, self.history, self.published = world, name, [], [], 0


class Bus:
    """Topic registry: publishers send to every subscription over the link between their processes."""

    def __init__(self, world):
        self.w, self.topics = world, {}

    def topic(self, name):
        return self.topics.setdefault(name, Topic(self.w, name))


class Subscription:
    def __init__(self, node, topic, cb, qos, duration, link):
        self.node, self.topic, self.cb, self.qos, self.duration, self.link = node, topic, cb, qos, duration, link
        self.queue, self.received, self.dropped_queue, self.lost, self.processed = [], 0, 0, 0, 0
        self.ages, self.latencies = [], []

    def deliver(self, msg):
        self.received += 1
        self.latencies.append(self.node.w.t - msg["sent"])
        if keep_last_push(self.queue, msg, self.qos.depth) is not None:
            self.dropped_queue += 1
        self.node.ex.add(self._run, self.duration, f"{self.node.name}<{self.topic.name}")

    def _run(self, ctx):
        if not self.queue:
            ctx["outbox"].clear()
            return
        msg = self.queue.pop(0)
        self.processed += 1
        self.ages.append(self.node.w.t - msg["stamp"])
        self.cb(msg, ctx)


def subscribe(bus, node, name, cb, qos, duration, link=None):
    tp = bus.topic(name)
    sub = Subscription(node, tp, cb, qos, duration, link or node.link)
    tp.subs.append(sub)
    if qos.transient_local:
        for msg, pub_tl in tp.history:
            if pub_tl:
                _send(node.w, sub, dict(msg))
    return sub


def _send(world, sub, msg):
    """Deliver one message over the subscription's link: lost messages are resent if reliable."""
    link = sub.link

    def attempt(delay):
        if world.rng.random() < link.loss:
            sub.lost += 1
            if sub.qos.reliable:
                world.at(world.t + delay + link.rto, lambda: attempt(0.0))
            return
        world.at(world.t + delay + link.latency + abs(world.rng.normal(0, link.jitter)), lambda: sub.deliver(msg))
    attempt(0.0)


def publish(bus, node, name, data, stamp, ctx=None, transient_local=False):
    """Publish now (outside a callback) or when the callback in ctx finishes."""
    tp = bus.topic(name)

    def send():
        msg = {"data": data, "stamp": stamp, "sent": node.w.t, "from": node.name}
        tp.published += 1
        tp.history = (tp.history + [(msg, transient_local)])[-1:]
        for sub in tp.subs:
            _send(node.w, sub, dict(msg))
    if ctx is None:
        send()
    else:
        ctx["outbox"].append(send)


class TFBuffer:
    """A tf2-style buffer: for each frame its parent, and a history of stamped poses (parent <- child)."""

    def __init__(self, keep=10.0):
        self.parent, self.hist, self.keep = {}, {}, keep

    def set(self, parent, child, stamp, pose, static=False):
        self.parent[child] = parent
        if static:
            self.hist[child] = ([-1e9, 1e9], [pose, pose])
            return
        st, ps = self.hist.setdefault(child, ([], []))
        if st and stamp <= st[-1]:
            return
        st.append(stamp)
        ps.append(pose)
        while len(st) > 2 and st[0] < stamp - self.keep:
            st.pop(0)
            ps.pop(0)

    def chain(self, frame):
        out = [frame]
        while out[-1] in self.parent:
            out.append(self.parent[out[-1]])
        return out

    def latest_common_time(self, target, source):
        cs, ct = self.chain(source), self.chain(target)
        common = next((f for f in cs if f in ct), None)
        frames = set(cs[:cs.index(common)]) | set(ct[:ct.index(common)]) if common else set()
        return min(self.hist[f][0][-1] for f in frames) if frames else 1e9

    def lookup(self, target, source, t=None):
        """T_target_source at time t; t=None means the latest time at which every transform on the path is known
        (what tf2 does with rclpy.time.Time()). Raises LookupError on extrapolation."""
        if t is None:
            t = self.latest_common_time(target, source)

        cs, ct = self.chain(source), self.chain(target)
        common = next((f for f in cs if f in ct), None)       # the closest common ancestor (exercise 1)
        if common is None:
            raise LookupError("not connected")

        def up_to(path):
            T = np.eye(3)
            for child in path[:path.index(common)]:
                st, ps = self.hist[child]
                T = se2(*buffer_lookup(st, ps, t)) @ T
            return T
        return se2_inverse(up_to(ct)) @ up_to(cs), t


# ==========================================================================
# The robot and its world


PATH_PTS = None


def make_path():
    """A 6 m x 4 m loop with rounded corners, densely sampled."""
    pts = []
    W, H, r = 6.0, 4.0, 1.0
    corners = [(W - r, r, -math.pi / 2), (W - r, H - r, 0.0), (r, H - r, math.pi / 2), (r, r, math.pi)]
    segs = [((r, 0), (W - r, 0)), ((W, r), (W, H - r)), ((W - r, H), (r, H)), ((0, H - r), (0, r))]
    for (a, b), (cx, cy, a0) in zip(segs, corners):
        for s in np.linspace(0, 1, 60, endpoint=False):
            pts.append((a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])))
        for s in np.linspace(0, 1, 30, endpoint=False):
            ang = a0 + s * math.pi / 2
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return np.array(pts)


PATH = make_path()


def path_error(p):
    return float(np.min(np.hypot(PATH[:, 0] - p[0], PATH[:, 1] - p[1])))


class Robot:
    """The true unicycle. Commands take effect when the driver receives them; between commands it moves on arcs."""

    def __init__(self, world, pose=(1.0, 0.0, 0.0)):
        self.w, self.pose, self.v, self.om, self.t = world, list(pose), 0.0, 0.0, 0.0
        self.log = []

    def advance(self):
        dt = self.w.t - self.t
        steps = max(1, int(dt / 0.002))
        h = dt / steps
        x, y, th = self.pose
        for _ in range(steps):
            x += h * self.v * math.cos(th)
            y += h * self.v * math.sin(th)
            th += h * self.om
        self.pose, self.t = [x, y, th], self.w.t

    def command(self, v, om):
        self.advance()
        self.v, self.om = v, om


TOLERANCE = 0.15
SPEED = 0.6
CMD_TIMEOUT = 0.5


def build_robot_system(rng, planner_shares_controller=True, multithread=False, planner_time=0.3, scan_latency=0.0,
                       control_rate=20.0):
    """The robot's software, as ROS 2 nodes:
         driver     publishes /odom (50 Hz) and the odom->base_link transform; subscribes to /cmd_vel
         lidar      publishes /scan (10 Hz), stamped with the time of the measurement
         localizer  subscribes to /scan; publishes the map->odom correction (30 ms of work each)
         controller timer (20 Hz): looks up map->base_link, pure pursuit along the loop, publishes /cmd_vel
         planner    timer (1 Hz): re-plans (planner_time of work), publishes /plan
    planner_shares_controller puts planner and controller in one process with one executor (threads = 2 if
    multithread)."""
    w = World(rng)
    bus = Bus(w)
    robot = Robot(w)
    tf = TFBuffer()
    tf.set("base_link", "laser", 0.0, (0.2, 0.0, 0.0), static=True)
    ex_driver, ex_lidar, ex_loc = Executor(w, 1, "driver"), Executor(w, 1, "lidar"), Executor(w, 1, "localizer")
    ex_ctrl = Executor(w, 2 if multithread else 1, "controller")
    ex_plan = ex_ctrl if planner_shares_controller else Executor(w, 1, "planner")
    driver, lidar = Node(w, "driver", ex_driver), Node(w, "lidar", ex_lidar)
    loc, ctrl, plan = Node(w, "localizer", ex_loc), Node(w, "controller", ex_ctrl), Node(w, "planner", ex_plan)
    state = {"odom": [1.0, 0.0, 0.0], "odom_t": 0.0, "corr": [], "ctrl_late": [], "track": [], "cmds": 0, "waits": 0, "stops": 0, "last_cmd": 0.0,
             "map_base": [], "odom_base": [], "true": []}
    tf.set("map", "odom", 0.0, (0.0, 0.0, 0.0))
    tf.set("odom", "base_link", 0.0, (1.0, 0.0, 0.0))
    SCALE, BIAS = 1.03, 0.02                                 # wheel odometry: 3 % scale error, 0.02 rad/s heading bias

    # driver: integrates wheel odometry from the true motion (with its errors) and broadcasts odom->base_link
    def odom_tick(ctx):
        # the base's watchdog: no command for CMD_TIMEOUT and it stops (diff_drive_controller's cmd_vel_timeout)
        if w.t - state["last_cmd"] > CMD_TIMEOUT and (robot.v != 0 or robot.om != 0):
            robot.command(0.0, 0.0)
            state["stops"] += 1
        robot.advance()
        dt = w.t - state["odom_t"]
        x, y, th = state["odom"]
        v, om = robot.v * SCALE, robot.om + BIAS
        state["odom"] = [x + dt * v * math.cos(th), y + dt * v * math.sin(th), th + dt * om]
        state["odom_t"] = w.t
        tf.set("odom", "base_link", w.t, tuple(state["odom"]))
        publish(bus, driver, "/odom", tuple(state["odom"]), w.t, ctx)
        state["true"].append((w.t, *robot.pose))
        state["odom_base"].append((w.t, *state["odom"]))
    driver.create_timer(0.02, odom_tick, 0.0005, "driver/odom")

    def on_cmd(msg, ctx):
        robot.command(*msg["data"])
        state["cmds"] += 1
        state["last_cmd"] = w.t
    subscribe(bus, driver, "/cmd_vel", on_cmd, QoS(1), 0.0002)

    # lidar: a scan stamped when measured, published after scan_latency
    def scan_tick(ctx):
        robot.advance()
        stamp = w.t
        true_pose = tuple(robot.pose)
        w.at(w.t + scan_latency, lambda: publish(bus, lidar, "/scan", true_pose, stamp))
    lidar.create_timer(0.1, scan_tick, 0.001, "lidar/scan", phase=0.05)

    # localizer: finds the robot in the map from the scan (here: the true pose at the scan, plus 2 cm noise), and
    # publishes map->odom so that map->odom->base_link equals that estimate at the scan's time
    def on_scan(msg, ctx):
        t_scan = msg["stamp"]
        try:
            T_odom_base, _ = tf.lookup("odom", "base_link", t_scan)
        except LookupError:
            # odometry for the scan's time hasn't arrived yet: wait for it and try again (what tf2's MessageFilter
            # does for you)
            state["waits"] += 1
            w.at(w.t + 0.01, lambda: loc.ex.add(lambda c: on_scan(msg, c), 0.0005, "localizer<retry"))
            return
        x, y, th = msg["data"]
        est = se2(x + rng.normal(0, 0.02), y + rng.normal(0, 0.02), th + rng.normal(0, 0.005))
        T_map_odom = est @ se2_inverse(T_odom_base)

        def send():
            # stamped a little into the future (AMCL's transform_tolerance), so that a lookup of the latest
            # map -> base_link isn't held back to the time of the last scan
            tf.set("map", "odom", t_scan + TOLERANCE, xyt(T_map_odom))
            state["corr"].append((w.t, xyt(T_map_odom)))
        ctx["outbox"].append(send)
    subscribe(bus, loc, "/scan", on_scan, QoS(5), 0.03)

    # controller: pure pursuit on the pose in the map
    def control_tick(ctx):
        state["ctrl_late"].append(ctx["start"] - ctx["ready"])
        try:
            T, tt = tf.lookup("map", "base_link")
        except LookupError:
            return
        x, y, th = xyt(T)
        state["map_base"].append((w.t, x, y, th))
        d = np.hypot(PATH[:, 0] - x, PATH[:, 1] - y)
        i = int(np.argmin(d))
        L = 0.6
        j = i
        while np.hypot(PATH[j, 0] - x, PATH[j, 1] - y) < L:
            j = (j + 1) % len(PATH)
        gx, gy = PATH[j]
        ly = -math.sin(th) * (gx - x) + math.cos(th) * (gy - y)
        v = SPEED
        om = float(np.clip(2 * v * ly / L ** 2, -2.0, 2.0))
        publish(bus, ctrl, "/cmd_vel", (v, om), w.t, ctx)
    ctrl.create_timer(1.0 / control_rate, control_tick, 0.002, "controller/control", phase=0.003)

    def plan_tick(ctx):
        publish(bus, plan, "/plan", "path", w.t, ctx)
    plan.create_timer(1.0, plan_tick, planner_time, "planner/plan", phase=0.5)

    # sample the truth for the tracking error
    def sample():
        robot.advance()
        state["track"].append(path_error(robot.pose))
        w.at(w.t + 0.05, sample)
    w.at(1.0, sample)
    return w, bus, robot, tf, state, {"driver": ex_driver, "lidar": ex_lidar, "localizer": ex_loc,
                                      "controller": ex_ctrl, "planner": ex_plan}


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 14.1: the ideas behind ROS 2, simulated")

    # ---------------------------------------------------------------- act 1
    print("\n1. the graph: a robot driving a 6 m x 4 m loop for 40 s, its software split into five nodes")
    w, bus, robot, tf, st, exs = build_robot_system(rng, planner_shares_controller=False)
    w.run(40.0)
    print("   topic         publisher    subscribers          messages   rate      latency (median)")
    a1 = {}
    for name in ("/odom", "/scan", "/cmd_vel", "/plan"):
        tp = bus.topics[name]
        subs = ", ".join(s.node.name for s in tp.subs) or "-"
        lat = np.median(np.concatenate([s.latencies for s in tp.subs])) if tp.subs and any(s.latencies for s in tp.subs) else float("nan")
        a1[name] = (tp.published, tp.published / 40.0)
        pub = {"/odom": "driver", "/scan": "lidar", "/cmd_vel": "controller", "/plan": "planner"}[name]
        print(f"   {name:12s}  {pub:11s}  {subs:19s}  {tp.published:6d}    {tp.published / 40:5.1f} Hz   "
              + (f"{1000 * lat:5.2f} ms" if np.isfinite(lat) else "   -"))
    print("   transforms:  map -> odom (localizer, 10 Hz)   odom -> base_link (driver, 50 Hz)   base_link -> laser (static)")
    trk = np.array(st["track"])
    a1["track"] = (float(np.sqrt(np.mean(trk ** 2))), float(trk.max()))
    tb = np.array(st["true"])
    print(f"   the robot drove {np.sum(np.hypot(np.diff(tb[:, 1]), np.diff(tb[:, 2]))):.1f} m round the loop, tracking it to"
          f" {100 * a1['track'][0]:.1f} cm RMS ({100 * a1['track'][1]:.1f} cm at worst)")
    print("   each node does one job and talks only through topics and transforms: any of them can be restarted, moved to")
    print("   another computer, replaced by a simulator or recorded and played back, and the others don't notice")
    out["act1"] = a1
    out["drive"] = st

    # ---------------------------------------------------------------- act 2
    print("\n2. quality of service. (a) a 40 Hz lidar feeding a subscriber that needs 60 ms per scan (it can do 16 a second)")
    print("   history depth   scans processed   dropped from the queue   age of the scan being processed (median, worst)")
    a2 = {}
    for depth in (1, 10, 100):
        w = World(np.random.default_rng(args.seed))
        bus = Bus(w)
        src, dst = Node(w, "lidar", Executor(w)), Node(w, "slam", Executor(w))
        sub = subscribe(bus, dst, "/scan", lambda m, c: None, QoS(depth), 0.06)
        src.create_timer(0.025, lambda ctx: publish(bus, src, "/scan", 0, w.t, ctx), 0.0005)
        w.run(10.0)
        ages = np.array(sub.ages)
        a2[depth] = (sub.processed, sub.dropped_queue, float(np.median(ages)), float(ages.max()))
        print(f"   {depth:5d}             {sub.processed:5d}             {sub.dropped_queue:5d}                  "
              f"{1000 * a2[depth][2]:7.0f} ms, {1000 * a2[depth][3]:6.0f} ms")
    print("   a deep queue keeps every scan, and the subscriber falls further and further behind, working on data seconds")
    print("   old. For sensor data the freshest message is what matters: depth 1 (or a few) and accept the drops")

    print("   (b) the same 10 Hz topic over a Wi-Fi link that loses 10 % of messages (5 ms latency, resend after 30 ms)")
    print("   reliability     delivered   latency median   99th percentile")
    for rel in (False, True):
        w = World(np.random.default_rng(args.seed))
        bus = Bus(w)
        src, dst = Node(w, "robot", Executor(w)), Node(w, "laptop", Executor(w))
        sub = subscribe(bus, dst, "/scan", lambda m, c: None, QoS(10, reliable=rel), 0.001, Link(0.005, 0.002, 0.10, 0.03))
        src.create_timer(0.1, lambda ctx: publish(bus, src, "/scan", 0, w.t, ctx), 0.0005)
        w.run(60.0)
        lat = np.array(sub.latencies)
        sent = bus.topics["/scan"].published
        a2["rel" if rel else "be"] = (sub.received / sent, float(np.median(lat)), float(np.percentile(lat, 99)))
        print(f"   {'reliable' if rel else 'best effort':12s}    {100 * sub.received / sent:5.1f} %      {1000 * np.median(lat):6.1f} ms"
              f"        {1000 * np.percentile(lat, 99):6.1f} ms")
    print("   best effort drops what the network drops; reliable delivers everything, and the resent messages arrive")
    print("   late. Sensor streams usually use best effort (the next scan is coming anyway); commands, maps and anything")
    print("   sent once use reliable")

    print("   (c) a map published once at startup; a visualizer starts 5 s later")
    for tl in (False, True):
        w = World(np.random.default_rng(args.seed))
        bus = Bus(w)
        src, dst = Node(w, "map_server", Executor(w)), Node(w, "rviz", Executor(w))
        publish(bus, src, "/map", "grid", 0.0, transient_local=tl)
        got = {}
        w.at(5.0, lambda: got.setdefault("sub", subscribe(bus, dst, "/map", lambda m, c: None, QoS(1, transient_local=tl), 0.001)))
        w.run(10.0)
        a2["tl" if tl else "vol"] = got["sub"].received
        print(f"   durability {'transient local' if tl else 'volatile':16s}  the late subscriber received {got['sub'].received} map"
              f"{'' if got['sub'].received == 1 else 's'}")
    print("   with volatile durability a late joiner never sees a message sent before it existed; transient local keeps")
    print("   the last one for it (what ROS 1 called a latched topic)")
    out["act2"] = a2

    # ---------------------------------------------------------------- act 3
    print("\n3. executors: the 20 Hz controller (2 ms per tick) and a 1 Hz planner that thinks for 0.6 s. The base stops if")
    print(f"   no command arrives for {CMD_TIMEOUT:g} s (a watchdog, like diff_drive_controller's cmd_vel_timeout)")
    print("   setup                                        control tick late: median  worst   watchdog stops   distance in 40 s")
    a3 = {}
    for name, kw in (("separate processes (own executors)", dict(planner_shares_controller=False)),
                     ("one single-threaded executor", dict(planner_shares_controller=True)),
                     ("one multi-threaded executor (2 threads)", dict(planner_shares_controller=True, multithread=True))):
        w, bus, robot, tf, st, exs = build_robot_system(np.random.default_rng(args.seed), planner_time=0.6, **kw)
        w.run(40.0)
        late = np.array(st["ctrl_late"])
        tb = np.array(st["true"])
        dist = float(np.sum(np.hypot(np.diff(tb[:, 1]), np.diff(tb[:, 2]))))
        a3[name] = (float(np.median(late)), float(late.max()), st["stops"], dist, st)
        print(f"   {name:44s}   {1000 * a3[name][0]:6.1f} ms        {1000 * a3[name][1]:5.0f} ms      {st['stops']:4d}"
              f"             {dist:5.1f} m")
    print("   a single-threaded executor runs one callback at a time: while the planner thinks, twelve control ticks")
    print("   wait, no command reaches the base, and its watchdog stops the robot once a second. Keep slow work out of")
    print("   the control loop's thread: another process, another executor, or more threads (with callback groups that")
    print("   allow it)")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    print("\n4. services: a node's timer callback asks a server for something (20 ms of work, 2 ms each way)")
    print("   call                                                       answered   round trip")
    a4 = {}
    for name, sync, threads in (("asynchronous (call_async, answer in a callback)", False, 1),
                                ("synchronous, inside a callback, single-threaded", True, 1),
                                ("synchronous, inside a callback, two threads", True, 2)):
        w = World(np.random.default_rng(args.seed))
        ex_c, ex_s = Executor(w, threads, "client"), Executor(w, 1, "server")
        res = {"rt": [], "asked": 0}
        link = Link(0.002, 0.0, 0.0)

        def request(ctx, ex_c=ex_c, ex_s=ex_s, res=res, sync=sync, w=w, link=link):
            res["asked"] += 1
            t_ask = w.t

            def server_cb(c2):
                def reply():
                    w.at(w.t + link.latency, lambda: ex_c.add(lambda c3: res["rt"].append(w.t - t_ask), 0.0, "response"))
                c2["outbox"].append(reply)
            if not sync:
                ctx["outbox"].append(lambda: w.at(w.t + link.latency, lambda: ex_s.add(server_cb, 0.02, "server")))
            else:
                # the calling thread blocks until the response has been processed by this same executor
                def block(resume):
                    done = {"n": len(res["rt"])}

                    def check():
                        if len(res["rt"]) > done["n"]:
                            resume()
                        else:
                            w.at(w.t + 0.001, check)
                    w.at(w.t + link.latency, lambda: ex_s.add(server_cb, 0.02, "server"))
                    w.at(w.t + 0.001, check)
                ctx["block"] = block
        Node(w, "client", ex_c).create_timer(0.5, request, 0.001)
        w.run(5.2)
        rt = np.array(res["rt"])
        a4[name] = (len(rt), res["asked"], float(np.median(rt)) if len(rt) else float("nan"))
        print(f"   {name:58s} {len(rt):2d} of {res['asked']:2d}   " + (f"{1000 * np.median(rt):5.1f} ms" if len(rt) else "  -- (deadlock)"))
    print("   the synchronous call waits for its response, but the response is itself a callback for the same executor,")
    print("   whose only thread is the one waiting: neither can proceed. Call services asynchronously from callbacks,")
    print("   or give the response its own thread (a multi-threaded executor and a reentrant callback group)")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print("\n5. TF and time: the robot turns on the spot at 1 rad/s; a lidar point 5 m ahead is placed in the map using")
    print("   the transform at the scan's own time, or the latest transform when the scan arrives")
    print("   scan delay     latest transform: error at 5 m     transform at the scan's stamp")
    a5 = {}
    for delay in (0.01, 0.05, 0.1, 0.2):
        tfb = TFBuffer()
        for k in range(0, 301):
            t = k * 0.01
            tfb.set("odom", "base_link", t, (0.0, 0.0, 1.0 * t))
        tfb.set("map", "odom", 0.0, (0.0, 0.0, 0.0), static=True)
        t_scan, t_now = 2.0, 2.0 + delay
        p_laser = np.array([[5.0, 0.0]])
        truth = transform_points(se2(0, 0, 1.0 * t_scan), p_laser)[0]
        T_latest, _ = tfb.lookup("map", "base_link", t_now)
        T_stamp, _ = tfb.lookup("map", "base_link", t_scan)
        e_latest = float(np.linalg.norm(transform_points(T_latest, p_laser)[0] - truth))
        e_stamp = float(np.linalg.norm(transform_points(T_stamp, p_laser)[0] - truth))
        a5[delay] = (e_latest, e_stamp)
        print(f"   {1000 * delay:5.0f} ms           {100 * e_latest:6.1f} cm                          {100 * e_stamp:5.2f} cm")
    try:
        tfb.lookup("map", "base_link", 3.5)
        a5["extrap"] = False
    except LookupError as e:
        a5["extrap"] = True
        print(f"   asking for t = 3.5 s when the newest transform is from 3.0 s: LookupError ({e})")
    print("   every sensor message carries the time it was measured. Look up the transform for that time, not the newest")
    print("   one; at 1 rad/s even 50 ms of delay puts a point 5 m away 25 cm from where it belongs")
    out["act5"] = a5

    # ---------------------------------------------------------------- act 6
    st = out["drive"]
    tb = np.array(st["true"])
    ob = np.array(st["odom_base"])
    mb = np.array(st["map_base"])
    print("\n6. map -> odom -> base_link (REP 105): the same 40 s drive, the robot's pose in each frame")
    drift = float(np.hypot(ob[-1, 1] - tb[-1, 1], ob[-1, 2] - tb[-1, 2]))
    step_odom = float(np.max(np.hypot(np.diff(ob[:, 1]), np.diff(ob[:, 2])) - 0.6 * np.diff(ob[:, 0])))
    tt = np.interp(mb[:, 0], tb[:, 0], np.arange(len(tb)))
    tr_at = tb[np.clip(np.round(tt).astype(int), 0, len(tb) - 1)]
    err_map = np.hypot(mb[:, 1] - tr_at[:, 1], mb[:, 2] - tr_at[:, 2])
    jumps = np.hypot(np.diff(mb[:, 1]), np.diff(mb[:, 2])) - 0.6 * np.diff(mb[:, 0])
    a6 = dict(drift=drift, odom_step=step_odom, map_err=float(np.median(err_map)), map_jump=float(np.max(np.abs(jumps))))
    print(f"   odom -> base_link (wheel odometry)   smooth: biggest step beyond the motion {1000 * max(step_odom, 0):.1f} mm;"
          f" but {drift:.2f} m off after 40 s")
    print(f"   map -> base_link (with localization) right to {100 * a6['map_err']:.1f} cm (median); but it jumps by up to"
          f" {100 * a6['map_jump']:.1f} cm at corrections")
    print("   odometry is continuous and drifts; the map frame is accurate and discontinuous. Hence the two frames: the")
    print("   localizer publishes map -> odom (the correction), not map -> base_link, so the driver's smooth odom ->")
    print("   base_link stays unbroken. Control a joint or a short motion in odom; reach a goal on the map in map")
    out["act6"] = a6
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1 = out["act1"]
        assert abs(a1["/odom"][1] - 50) < 1 and abs(a1["/scan"][1] - 10) < 0.5 and a1["track"][0] < 0.1
        a2 = out["act2"]
        assert a2[100][2] > 5 * a2[1][2] and a2[1][1] > 0
        assert 0.85 < a2["be"][0] < 0.95 and a2["rel"][0] == 1.0 and a2["rel"][2] > 2 * a2["be"][2]
        assert a2["vol"] == 0 and a2["tl"] == 1
        a3 = out["act3"]
        sep, one, multi = (a3[k] for k in a3)
        assert one[1] > 0.5 and sep[1] < 0.01 and multi[1] < 0.01
        assert one[2] > 20 and sep[2] == 0 and multi[2] == 0 and one[3] < 0.95 * sep[3]
        a4 = out["act4"]
        asy, s1, s2 = (a4[k] for k in a4)
        assert asy[0] == asy[1] and s1[0] == 0 and s2[0] >= s2[1] - 1
        a5 = out["act5"]
        assert a5[0.05][0] > 0.2 and all(a5[d][1] < 0.005 for d in (0.01, 0.05, 0.1, 0.2)) and a5["extrap"]
        a6 = out["act6"]
        assert a6["drift"] > 0.3 and a6["map_err"] < 0.08
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    st = out["drive"]
    tb, ob, mb = np.array(st["true"]), np.array(st["odom_base"]), np.array(st["map_base"])
    a3 = out["act3"]
    keys = list(a3)
    fig = plt.figure(figsize=(15, 5.4))
    fig.suptitle("Lesson 14.1: ROS 2 concepts, simulated", fontweight="bold")
    ax = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)
    ax.plot(PATH[:, 0], PATH[:, 1], color="#c9ced6", ls="--")
    ax.set_aspect("equal")
    ax.set_xlim(-1, 7.5)
    ax.set_ylim(-1.5, 5.5)
    ax.set_title("the robot (black), its odometry (orange)\nand the localized pose (blue)", fontsize=9)
    lt, = ax.plot([], [], color="#1b1f24", lw=2)
    lo, = ax.plot([], [], color="#d9822b", lw=1.2)
    lm, = ax.plot([], [], color="#2457d6", lw=1, marker=".", ms=2, ls="none")

    for k, col in zip(keys[:2], ("#2a9d6f", "#d1242f")):
        s = a3[k][4]
        p = np.array(s["true"])
        sp = np.hypot(np.diff(p[:, 1]), np.diff(p[:, 2])) / np.diff(p[:, 0])
        ax2.plot(p[1:, 0], sp, color=col, lw=1.2, label=k)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(-0.05, 0.8)
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("speed (m/s)")
    ax2.legend(fontsize=7, loc="lower right")
    ax2.set_title("the planner in the controller's thread:\nthe watchdog stops the robot every second", fontsize=9)

    late = np.array(a3[keys[1]][4]["ctrl_late"]) * 1000
    ax3.plot(np.arange(len(late)) / 20.0, late, color="#d1242f", lw=1, label="one single-threaded executor")
    late0 = np.array(a3[keys[0]][4]["ctrl_late"]) * 1000
    ax3.plot(np.arange(len(late0)) / 20.0, late0, color="#2a9d6f", lw=1, label="separate processes")
    ax3.set_xlabel("time (s)")
    ax3.set_ylabel("control tick started late by (ms)")
    ax3.set_xlim(0, 10)
    ax3.legend(fontsize=7)
    cur = ax3.axvline(0, color="#1b1f24", lw=1)

    n = len(tb)

    def update(k):
        i = min(n - 1, k * 10)
        lt.set_data(tb[:i, 1], tb[:i, 2])
        lo.set_data(ob[:i, 1], ob[:i, 2])
        j = np.searchsorted(mb[:, 0], tb[i, 0])
        lm.set_data(mb[:j, 1], mb[:j, 2])
        cur.set_xdata([min(10, tb[i, 0])] * 2)
        return []

    anim = FuncAnimation(fig, update, frames=n // 10 + 10, interval=40, blit=False, repeat=not args.save)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, writer="pillow", fps=25)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. ros.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
