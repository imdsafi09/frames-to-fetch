"""Lesson 14.2 simulation: the robocourse package's nodes, run unchanged without ROS.

The package in ../ros2_ws/src/robocourse is a real ROS 2 package: five nodes, a launch file, a map. This script
loads those very node files, with fake_ros.py standing in for rclpy, the message packages and tf2_ros, and runs
them in simulated time, so the whole system can be exercised and measured here. Five acts, printed as tables,
then an animation.

  1. Launch: the five nodes and their topics, three goals sent the way RViz's "2D Goal Pose" tool sends them.
  2. Where the code is: the algorithms in core.py against the ROS glue in each node.
  3. Parameters: the same nodes with other lookahead and speed settings, as `ros2 launch ... lookahead:=0.8` would.
  4. Integration bugs: a missing static transform, a map subscriber with the wrong durability, a quaternion read
     in the wrong order. What each one looks like from outside.
  5. Record and replay: a bag of /joint_states played back into a fresh odometry node, to test it, and to show
     what a miscalibrated wheel does.

Run:
    python nodes_sim.py               # tables, then the animation
    python nodes_sim.py --headless    # tables and checks only
    python nodes_sim.py --save nodes.gif
    python nodes_sim.py --seed 2

This file uses no ROS. With ROS 2 installed, run the real thing instead: see the README.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "ros2_ws", "src", "robocourse")
sys.path.insert(0, HERE)
sys.path.insert(0, PKG)

import fake_ros as F  # noqa: E402

F.install(F.World())
from robocourse import core, sim_node, map_node, odometry_node, planner_node, follower_node  # noqa: E402

GOALS = [(5.0, 1.0), (5.6, 2.2), (1.0, 3.4)]


# ==========================================================================
# What the launch file does, plus a goal sender and a recorder (ros2 bag)


def static_tf(world, with_map_odom=True):
    n = F.Node("static_transform_publisher")
    br = F.StaticTransformBroadcaster(n)
    tfs = [("base_link", "laser", 0.1)] + ([("map", "odom", 0.0)] if with_map_odom else [])
    for parent, child, x in tfs:
        t = F.TransformStamped()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x = x
        br.sendTransform(t)
    return n


class Recorder:
    """Subscribes to topics and keeps every message with its arrival time, like `ros2 bag record`."""

    def __init__(self, world, topics):
        self.node = F.Node("recorder")
        self.data = {name: [] for name, _ in topics}
        for name, typ in topics:
            self.node.create_subscription(typ, name, lambda m, n=name: self.data[n].append((world.t, m)), 1000)


def launch(world, params=None, with_map_odom=True, planner_delay=0.0, planner_qos=None, follower_patch=None):
    """Start the system the way robot.launch.py does. The keyword arguments break things on purpose."""
    world.params = params or {}
    static_tf(world, with_map_odom)
    nodes = {"sim": sim_node.SimNode(), "map_server": map_node.MapNode(), "odometry": odometry_node.OdometryNode()}

    def start_planner():
        if planner_qos is not None:
            planner_node.MAP_QOS = planner_qos
        try:
            nodes["planner"] = planner_node.PlannerNode()
        finally:
            planner_node.MAP_QOS = map_node.MAP_QOS
    if planner_delay > 0:
        world.at(planner_delay, start_planner)
    else:
        start_planner()
    if follower_patch is not None:
        follower_node.core = follower_patch
    try:
        nodes["follower"] = follower_node.FollowerNode()
    finally:
        pass
    rec = Recorder(world, [("/ground_truth", F.Odometry), ("/odom", F.Odometry), ("/plan", F.Path),
                           ("/cmd_vel", F.Twist), ("/joint_states", F.JointState)])
    sender = F.Node("rviz")
    pub = sender.create_publisher(F.PoseStamped, "goal_pose", 10)

    def send_goal(x, y):
        p = F.PoseStamped()
        p.header.frame_id = "map"
        p.header.stamp = sender.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = x, y
        pub.publish(p)
    return nodes, rec, send_goal


def drive_goals(world, send_goal, goals, timeout=60.0):
    """Send the goals one after another: each when the follower reports the last one reached (or gives up)."""
    results = []
    t0 = 1.0
    for g in goals:
        world.run(t0)
        n_logs = len(world.logs)
        send_goal(*g)
        t_end = t0 + timeout
        reached = None
        while world.t < t_end:
            world.run(world.t + 0.5)
            for t, lvl, name, msg in world.logs[n_logs:]:
                if name == "follower" and msg == "goal reached":
                    reached = t
            if reached is not None:
                break
            if any(lvl == "WARN" and name == "planner" for _, lvl, name, _ in world.logs[n_logs:]) and world.t > t0 + 3:
                break
        results.append((g, t0, reached))
        t0 = (reached if reached is not None else world.t) + 1.0
    world.run(t0)
    return results


def truth_at(rec, t):
    gt = rec.data["/ground_truth"]
    i = min(range(len(gt)), key=lambda k: abs(gt[k][0] - t))
    m = gt[i][1]
    return m.pose.pose.position.x, m.pose.pose.position.y


def odom_at(rec, t):
    od = rec.data["/odom"]
    i = min(range(len(od)), key=lambda k: abs(od[k][0] - t))
    m = od[i][1]
    return m.pose.pose.position.x, m.pose.pose.position.y


def plan_deviation(rec, t_from, t_to):
    """The largest distance of the true path from the planned path between two times."""
    plans = [(t, [(p.pose.position.x, p.pose.position.y) for p in m.poses]) for t, m in rec.data["/plan"]]
    worst = 0.0
    for t, m in rec.data["/ground_truth"]:
        if not (t_from <= t <= t_to):
            continue
        cur = [p for tp, p in plans if tp <= t]
        if not cur:
            continue
        P = np.array(cur[-1])
        x, y = m.pose.pose.position.x, m.pose.pose.position.y
        worst = max(worst, float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - y))))
    return worst


def count_code(path):
    """Lines of code (not blank, not comments or docstrings) in a Python file."""
    n, in_doc = 0, False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith('"""') or s.startswith("'''"):
                if not (s.count('"""') == 2 or s.count("'''") == 2):
                    in_doc = not in_doc
                continue
            if in_doc or not s or s.startswith("#"):
                continue
            n += 1
    return n


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    os.environ["ROBOCOURSE_SEED"] = str(args.seed)
    out = {}
    print("Lesson 14.2: the course's algorithms as ROS 2 nodes, run without ROS")

    # ---------------------------------------------------------------- act 1
    print("\n1. ros2 launch robocourse robot.launch.py, then three goals from RViz's '2D Goal Pose' tool")
    w = F.World()
    F.install(w)
    nodes, rec, send_goal = launch(w)
    res = drive_goals(w, send_goal, GOALS)
    print("   node                 subscribes to                         publishes")
    pubs, subs = {}, {}
    for topic, lst in w.publishers.items():
        for name, typ in lst:
            pubs.setdefault(name, set()).add(topic)
    for topic, lst in w.topics.items():
        for s_ in lst:
            subs.setdefault(s_.node.get_name(), set()).add(topic)
    for name in ("sim", "map_server", "odometry", "planner", "follower"):
        print(f"   {name:18s}   {', '.join(sorted(subs.get(name, set()) - {'/tf_static'})) or '-':37s} "
              f"{', '.join(sorted(pubs.get(name, set()))) or '-'}")
    print("   messages: " + ", ".join(f"{k} {v}" for k, v in sorted(w.counts.items())))
    print("   goal            planned path   time to reach   off the goal: per odometry   in truth")
    a1 = []
    for (g, t_sent, t_got) in res:
        plan_msgs = [m for t, m in rec.data["/plan"] if t >= t_sent]
        L = 0.0
        if plan_msgs:
            P = np.array([(p.pose.position.x, p.pose.position.y) for p in plan_msgs[0].poses])
            L = float(np.sum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))))
        if t_got is not None:
            ox, oy = odom_at(rec, t_got)
            tx, ty = truth_at(rec, t_got)
            a1.append((g, L, t_got - t_sent, math.hypot(ox - g[0], oy - g[1]), math.hypot(tx - g[0], ty - g[1])))
            print(f"   ({g[0]:.1f}, {g[1]:.1f})      {L:5.2f} m         {t_got - t_sent:5.1f} s"
                  f"            {100 * a1[-1][3]:5.1f} cm               {100 * a1[-1][4]:5.1f} cm")
        else:
            a1.append((g, L, None, None, None))
            print(f"   ({g[0]:.1f}, {g[1]:.1f})      {L:5.2f} m         not reached")
    print("   the robot stops within the follower's 10 cm tolerance as odometry sees it. In truth the error grows from goal")
    print("   to goal: with map -> odom a fixed transform there is no localization, and the wheels are not quite the size")
    print("   the software assumes (act 5). A localizer (Lessons 9-10) would publish map -> odom and correct it")
    print("   the log, as `ros2 launch` prints it:")
    for t, lvl, name, msg in w.logs[:8]:
        print(f"     [{lvl}] [{t:7.3f}] [{name}]: {msg}")
    out["act1"] = a1
    out["run1"] = rec
    out["counts"] = dict(w.counts)

    # ---------------------------------------------------------------- act 2
    print("\n2. where the code is: lines of code (not counting blanks, comments and docstrings)")
    files = ["core.py", "sim_node.py", "map_node.py", "odometry_node.py", "planner_node.py", "follower_node.py"]
    a2 = {f: count_code(os.path.join(PKG, "robocourse", f)) for f in files}
    for f in files:
        print(f"   {f:18s} {a2[f]:4d}   " + ("the algorithms: no ROS, tested with plain pytest" if f == "core.py" else
                                           "parameters, subscriptions, message conversion, calls into core"))
    glue = sum(v for k, v in a2.items() if k != "core.py")
    print(f"   the nodes hold {glue} lines between them, the core {a2['core.py']}. Everything that can be wrong about the robot")
    print("   is in the core, where a unit test can reach it; the nodes only translate messages and wire things up")
    out["act2"] = a2

    # ---------------------------------------------------------------- act 3
    print("\n3. parameters: the first goal again, with the follower's lookahead and speed set at launch")
    print("   lookahead   speed      time to reach   furthest from the planned path")
    a3 = {}
    for la, sp in ((0.2, 0.4), (0.4, 0.4), (0.8, 0.4), (0.4, 0.2), (0.4, 0.8)):
        w = F.World()
        F.install(w)
        _, rec3, sg = launch(w, params={"follower": {"lookahead": la, "speed": sp}})
        r = drive_goals(w, sg, GOALS[:1])
        (g, ts, tg) = r[0]
        dev = plan_deviation(rec3, ts, tg if tg else w.t)
        a3[(la, sp)] = (None if tg is None else tg - ts, dev)
        print(f"   {la:5.1f} m    {sp:4.1f} m/s     " + (f"{tg - ts:5.1f} s" if tg else "  -- ") + f"          {100 * dev:5.1f} cm")
    print("   a short lookahead hugs the path; a long one cuts corners (and here, at 0.8 m, cuts into the inflated")
    print("   margin round the wall). Parameters let one build serve many robots: ros2 launch robocourse")
    print("   robot.launch.py lookahead:=0.8, or ros2 param set /follower lookahead 0.8 while it runs")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    print("\n4. integration bugs: each node passes its own tests, and the robot still doesn't get there")
    print("   bug                                                      follower says   truth: off the goal   first warning")
    a4 = {}

    def wrong_order_core():
        m = types.SimpleNamespace(**{k: getattr(core, k) for k in dir(core) if not k.startswith("_")})
        m.quaternion_to_yaw = lambda x, y, z, w: core.quaternion_to_yaw(w, x, y, z)   # (w, x, y, z) order mix-up
        return m
    cases = (("none (the system as written)", {}),
             ("launch file forgets the map -> odom static transform", {"with_map_odom": False}),
             ("planner starts 2 s late, subscribes to /map as volatile", {"planner_delay": 2.0,
                                                                         "planner_qos": F.QoSProfile(depth=1)}),
             ("follower reads the quaternion as (w, x, y, z)", {"follower_patch": wrong_order_core()}))
    for name, kw in cases:
        w = F.World()
        F.install(w)
        try:
            _, rec4, sg = launch(w, **kw)
            w.run(3.0)
            r = drive_goals(w, sg, GOALS[:1], timeout=40.0)
        finally:
            follower_node.core = core
        reached = r[0][2] is not None
        warn = next((f"[{n}] {m}" for t, l, n, m in w.logs if l == "WARN"), "none")
        tx, ty = truth_at(rec4, w.t)
        off = math.hypot(tx - GOALS[0][0], ty - GOALS[0][1])
        a4[name] = (reached, warn, off)
        print(f"   {name:55s}  {'goal reached' if reached else '-':12s}    {off:5.2f} m             {warn[:52]}")
    print("   the first two stop the robot and say why. The third is worse: with its heading wrong, the follower steers")
    print("   into a wall; the wheels keep turning, odometry keeps counting, and the follower reports the goal reached")
    print("   while the robot sits pressed against the wall. None of these is in an algorithm. They live in the wiring:")
    print("   which transforms exist, which QoS two nodes agreed on, which order a message's fields are in. Tools find")
    print("   them: ros2 run tf2_tools view_frames, ros2 topic info /map --verbose, and RViz, where a robot driving into")
    print("   a wall while its odometry glides on is obvious at a glance")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print("\n5. record and replay: /joint_states from act 1 played back into a fresh odometry node (ros2 bag play)")
    bag = [(t, m) for t, m in out["run1"].data["/joint_states"]]
    truth = out["run1"].data["/ground_truth"]
    ref = out["run1"].data["/odom"]
    print("   the simulated robot's wheels are really 0.0505 m and 0.305 m apart; the nodes assume 0.05 m and 0.30 m")
    print("   odometry node                                 /odom at the end       vs the original run   vs truth")
    a5 = {}
    for name, params in (("same parameters (nominal geometry)", {}),
                         ("calibrated: radius 0.0505 m, track 0.305 m", {"wheel_radius": 0.0505, "wheel_base": 0.305}),
                         ("wheel base 0.33 m (a worse guess)", {"wheel_base": 0.33})):
        w = F.World()
        F.install(w)
        w.params = {"odometry": {k: v for k, v in params.items() if not k.startswith("_")}}
        odo = odometry_node.OdometryNode()
        got = []
        sink = F.Node("sink")
        sink.create_subscription(F.Odometry, "odom", lambda m: got.append(m), 1000)
        player = F.Node("player")
        pub = player.create_publisher(F.JointState, "joint_states", 10)
        for t, m in bag:
            w.at(t, lambda m=m: pub.publish(m))
        w.run(bag[-1][0] + 0.1)
        end = got[-1].pose.pose.position
        r_end = ref[-1][1].pose.pose.position
        t_end = truth[-1][1].pose.pose.position
        d_ref = math.hypot(end.x - r_end.x, end.y - r_end.y)
        d_true = math.hypot(end.x - t_end.x, end.y - t_end.y)
        a5[name] = (len(got), d_ref, d_true)
        print(f"   {name:44s}  ({end.x:6.3f}, {end.y:6.3f})     {1000 * d_ref:7.2f} mm          {100 * d_true:5.1f} cm")
    print(f"   ({len(bag)} messages over {bag[-1][0]:.0f} s.) Replayed with the same parameters, the node reproduces the original")
    kc = list(a5)[1]
    print("   run exactly: a recorded bag is a regression test. Replayed with the true geometry, the same data gives")
    print(f"   odometry within {100 * a5[kc][2]:.1f} cm of the truth (what is left is the wheels' random slip): a bag lets you")
    print("   calibrate, and compare guesses, without driving the robot again")
    out["act5"] = a5
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1 = out["act1"]
        assert all(r[2] is not None for r in a1) and all(r[3] < 0.15 for r in a1) and a1[-1][4] > a1[0][4]
        a3 = out["act3"]
        assert a3[(0.2, 0.4)][1] < a3[(0.8, 0.4)][1] and a3[(0.4, 0.8)][0] < a3[(0.4, 0.2)][0]
        a4 = out["act4"]
        names = list(a4)
        assert a4[names[0]][0] and a4[names[0]][2] < 0.2
        assert not a4[names[1]][0] and "where am I" in a4[names[1]][1] and a4[names[1]][2] > 3
        assert not a4[names[2]][0] and "no map yet" in a4[names[2]][1] and a4[names[2]][2] > 3
        assert a4[names[3]][0] and a4[names[3]][2] > 1.0
        a5 = out["act5"]
        k = list(a5)
        assert a5[k[0]][1] < 1e-9 and a5[k[0]][2] > 0.05 and a5[k[1]][2] < 0.02 and a5[k[2]][2] > a5[k[0]][2]
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    rec = out["run1"]
    with open(os.path.join(PKG, "maps", "room.txt")) as f:
        grid = core.load_ascii_map(f.read())
    gt = np.array([(t, m.pose.pose.position.x, m.pose.pose.position.y) for t, m in rec.data["/ground_truth"]])
    od = np.array([(t, m.pose.pose.position.x, m.pose.pose.position.y) for t, m in rec.data["/odom"]])
    plans = [(t, np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses])) for t, m in rec.data["/plan"]]
    cmd = np.array([(t, m.linear.x, m.angular.z) for t, m in rec.data["/cmd_vel"]])

    fig = plt.figure(figsize=(14, 5.4))
    fig.suptitle("Lesson 14.2: the robocourse nodes driving three goals", fontweight="bold")
    ax = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 4)
    ax.imshow(grid >= 50, origin="lower", extent=[0, 6, 0, 4], cmap="Greys", alpha=0.6)
    for g in GOALS:
        ax.plot(*g, "*", color="#d9822b", ms=12)
    ax.set_title("/plan (orange), /odom (blue) and the truth (black)", fontsize=9)
    lt, = ax.plot([], [], color="#1b1f24", lw=2)
    lo, = ax.plot([], [], color="#2457d6", lw=1.2, ls="--")
    lp, = ax.plot([], [], color="#d9822b", lw=1.5)
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax2.plot(cmd[:, 0], cmd[:, 1], color="#2a9d6f", lw=1)
    ax2.set_ylabel("/cmd_vel linear.x (m/s)")
    ax3.plot(cmd[:, 0], cmd[:, 2], color="#8250df", lw=1)
    ax3.set_ylabel("angular.z (rad/s)")
    ax3.set_xlabel("time (s)")
    c2 = ax2.axvline(0, color="#1b1f24", lw=1)
    c3 = ax3.axvline(0, color="#1b1f24", lw=1)
    n = len(gt)

    def update(k):
        i = min(n - 1, k * 10)
        t = gt[i, 0]
        lt.set_data(gt[:i, 1], gt[:i, 2])
        j = np.searchsorted(od[:, 0], t)
        lo.set_data(od[:j, 1], od[:j, 2])
        cur = [p for tp, p in plans if tp <= t]
        if cur:
            lp.set_data(cur[-1][:, 0], cur[-1][:, 1])
        c2.set_xdata([t, t])
        c3.set_xdata([t, t])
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
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. nodes.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
