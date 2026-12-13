"""Lesson 3.1 simulation: the SCARA of Lesson 2.2 learns to move in straight lines.

In Lesson 2.2 the SCARA replayed a taught program by interpolating JOINT angles, and
its suction cup swept a curve that hit a camera post beside the straight path. The fix
is a linear move (MoveL): pick points ON the straight line, and solve inverse kinematics
for every one of them. Seen from above the arm is a planar 3R chain (0.35 m, 0.30 m, and
a 0.06 m cup offset), so its IK is closed form:

    wrist  w = p − l3 (cos φ, sin φ)                       (φ = the cup's heading)
    cos θ2 = (|w|² − l1² − l2²) / (2 l1 l2),  θ2 = ±atan2(√(1 − c2²), c2)
    θ1 = atan2(w_y, w_x) − atan2(l2 sin θ2, l1 + l2 cos θ2),   θ3 = φ − θ1 − θ2

This sim does four things with it:

  1. recovers the taught joint angles of every station from the cup pose alone, and finds
     the OTHER elbow solution of each, which the joint limits sometimes forbid;
  2. replays pick 1 -> bin A as a MoveL: the cup stays on the line and misses the post;
  3. tracks a part on a conveyor at a steady 0.5 m/s towards the edge of reach: the elbow
     speeds up like 1/√(distance to full reach) and overruns its motor's limit, which
     tells you where the pick must be finished;
  4. runs a MoveL that passes close to the base: the elbow would have to fold past its
     ±145° limit, so part of the line is unreachable and the move must be refused.

Usage
-----
    python scara_linear_move_sim.py
    python scara_linear_move_sim.py --speed 0.25 --margin 10
    python scara_linear_move_sim.py --save movel.gif
    python scara_linear_move_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
L = np.array([0.35, 0.30, 0.06])
LIMITS = D(np.array([[-130, 130], [-145, 145], [-360, 360]]))
SPEED_LIMIT = D(np.array([300.0, 400.0, 600.0]))  # this arm's motors, rad/s

PROGRAM = [  # from Lesson 2.2: (name, θ1, θ2, θ3) in degrees
    ("pick 1", -70, 80, 0),
    ("bin A", 40, 60, -20),
    ("pick 2", -55, 55, 10),
    ("bin B", 75, 45, 0),
    ("pick 3", -85, 100, -15),
    ("bin C", 110, 30, 20),
]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fk(q):
    """Joint positions of the chain (base, elbow, wrist, cup) and the cup heading."""
    a, p, pts = 0.0, np.zeros(2), [np.zeros(2)]
    for qi, li in zip(q, L):
        a += qi
        p = p + li * np.array([np.cos(a), np.sin(a)])
        pts.append(p)
    return np.array(pts), a


def cup_pose(q):
    P, phi = fk(q)
    return np.array([P[-1, 0], P[-1, 1], phi])


def ik(x, y, phi, sign):
    """Closed-form IK of the planar 3R chain; None if the wrist point is out of reach."""
    l1, l2, l3 = L
    wx, wy = x - l3 * np.cos(phi), y - l3 * np.sin(phi)
    c2 = (wx * wx + wy * wy - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c2) > 1 + 1e-9:
        return None
    c2 = np.clip(c2, -1, 1)
    s2 = sign * np.sqrt(1 - c2 * c2)
    t2 = np.arctan2(s2, c2)
    t1 = wrap(np.arctan2(wy, wx) - np.arctan2(l2 * s2, l1 + l2 * c2))
    return np.array([t1, t2, wrap(phi - t1 - t2)])


def within(q):
    return bool(np.all(q >= LIMITS[:, 0] - 1e-9) and np.all(q <= LIMITS[:, 1] + 1e-9))


def unwrap_to(q, ref):
    return q + 2 * np.pi * np.round((ref - q) / (2 * np.pi))


def move_l(pa, pb, sign, n, q_start=None):
    """Joint angles along a straight cup line from pose pa to pose pb (heading interpolated).
    Rows that are out of reach or outside the joint limits are NaN (and flagged)."""
    Q = np.full((n, 3), np.nan)
    ok = np.zeros(n, bool)
    prev = q_start
    for k, s in enumerate(np.linspace(0, 1, n)):
        x, y, phi = pa + s * (pb - pa)
        q = ik(x, y, phi, sign)
        if q is None:
            prev = None
            continue
        if prev is not None:
            q = unwrap_to(q, prev)
        Q[k] = q
        ok[k] = within(q)
        prev = q
    return Q, ok


def move_j(qa, qb, n):
    s = np.linspace(0, 1, n)
    return qa + s[:, None] * (qb - qa)


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def make_post(qa, qb):
    """The camera post of Lesson 2.2: beside the straight line, where the joint move bulges."""
    path = np.array([fk(q)[0][-1] for q in move_j(qa, qb, 400)])
    a, b = path[0], path[-1]
    dev = np.array([seg_dist(p, a, b) for p in path])
    k = int(np.argmax(dev))
    ab = b - a
    foot = a + np.clip((path[k] - a) @ ab / (ab @ ab), 0, 1) * ab
    return path[k] + 0.3 * (foot - path[k]), 0.4 * dev[k]


def joint_rates(Q, length, speed):
    """Joint speeds (rad/s) for a cup moving along a line of this length at constant speed."""
    dt = length / speed / (len(Q) - 1)
    return np.gradient(Q, dt, axis=0)


# ----------------------------------------------------------------------------


def run(args):
    qs = D(np.array([w[1:] for w in PROGRAM], float))
    poses = np.array([cup_pose(q) for q in qs])
    print(f"SCARA top view: l1 = {L[0]} m, l2 = {L[1]} m, cup offset l3 = {L[2]} m")
    print(f"joint limits ±130°, ±145°, ±360°; speed limits {np.degrees(SPEED_LIMIT).round().astype(int)} °/s\n")

    # 1. stations ------------------------------------------------------------
    print("1. Every taught station from its cup pose alone (IK on both elbow branches):")
    print(f"   {'station':8s} {'taught (°)':>22s} {'IK, θ2 > 0 (°)':>22s} {'other elbow (°)':>22s}  other legal?")
    recovered, other_ok, fk_err = [], [], 0.0
    for (name, *taught), pose, q in zip(PROGRAM, poses, qs):
        a, b = ik(*pose, +1), ik(*pose, -1)
        recovered.append(np.max(np.abs(wrap(a - q))))
        other_ok.append(within(b))
        fk_err = max(fk_err, np.max(np.abs(cup_pose(a) - pose)), np.max(np.abs(cup_pose(b)[:2] - pose[:2])))
        fmt = lambda v: "(" + ", ".join(f"{x:6.1f}" for x in np.degrees(v)) + ")"
        print(f"   {name:8s} {fmt(q):>22s} {fmt(a):>22s} {fmt(b):>22s}  {'yes' if other_ok[-1] else 'NO'}")
    print(f"   worst angle error {max(recovered):.1e} rad; worst FK(IK(p)) error {fk_err:.1e}")

    # 2. MoveL vs MoveJ past the post -----------------------------------------
    n = 400
    post_c, post_r = make_post(qs[0], qs[1])
    QL, okL = move_l(poses[0], poses[1], +1, n, qs[0])
    pathL = np.array([fk(q)[0][-1] for q in QL])
    pathJ = np.array([fk(q)[0][-1] for q in move_j(qs[0], qs[1], n)])
    line_err = max(seg_dist(p, poses[0, :2], poses[1, :2]) for p in pathL)
    clearL = np.min(np.linalg.norm(pathL - post_c, axis=1))
    clearJ = np.min(np.linalg.norm(pathJ - post_c, axis=1))
    chord = np.linalg.norm(poses[1, :2] - poses[0, :2])
    ratesL = joint_rates(QL, chord, args.speed)
    print(f"\n2. pick 1 -> bin A, {chord:.3f} m apart; camera post radius {1000 * post_r:.0f} mm")
    print(f"   MoveJ (joint interpolation) passes {1000 * clearJ:5.1f} mm from the post centre -> {'HIT' if clearJ < post_r else 'clear'}")
    print(f"   MoveL (IK every step)       passes {1000 * clearL:5.1f} mm from the post centre -> {'HIT' if clearL < post_r else 'clear'}")
    print(f"   MoveL strays {line_err:.1e} m from the line; ends at the taught angles: "
          f"{np.allclose(QL[-1], qs[1], atol=1e-9)}; all within limits: {bool(okL.all())}")
    print(f"   at {args.speed} m/s its peak joint speeds are {np.degrees(np.abs(ratesL).max(axis=0)).round().astype(int)} °/s")

    # 3. conveyor tracking towards full reach ----------------------------------
    R = L[0] + L[1]
    xb = args.belt
    xw = xb - L[2]  # the wrist rides on a parallel line (cup heading fixed at 0°)

    def y_at(margin_mm):
        return np.sqrt((R - margin_mm / 1000) ** 2 - xw ** 2)

    y0 = -0.25
    pa, pb = np.array([xb, y0, 0.0]), np.array([xb, y_at(args.margin), 0.0])
    QR, okR = move_l(pa, pb, +1, 3001)
    reach_ok = bool(np.all(np.isfinite(QR)))
    ratesR = joint_rates(QR, pb[1] - y0, args.speed)
    end = np.abs(ratesR[-1])
    print(f"\n3. conveyor tracking: the cup rides a part on a belt along x = {xb:.2f} m at {args.speed} m/s,"
          f" heading fixed at 0°,\n   until the wrist is {args.margin:g} mm inside full reach ({R:.2f} m)")
    print(f"   joint speeds there: {np.degrees(end).round().astype(int)} °/s = {(end / SPEED_LIMIT).round(2)} × the limits")
    # a dense run to 0.5 mm from full reach: elbow speed against the wrist's margin
    Qd, _ = move_l(pa, np.array([xb, y_at(0.5), 0.0]), +1, 40001)
    rd = np.abs(joint_rates(Qd, y_at(0.5) - y0, args.speed))
    yd = np.linspace(y0, y_at(0.5), len(Qd))
    out = yd > 0.01  # past the point nearest the base, the wrist only moves outwards
    yd, rd = yd[out], rd[out]
    mrg = 1000 * (R - np.hypot(xw, yd))  # mm, decreasing along the belt
    margins = [80, 40, 20, 10, 5, 2, 1]
    elbow_at = [float(np.interp(-m, -mrg, rd[:, 1])) for m in margins]
    print("   wrist margin to full reach (mm): " + "  ".join(f"{m:5g}" for m in margins))
    print("   elbow speed (°/s):               " + "  ".join(f"{v:5.0f}" for v in np.degrees(elbow_at)))
    k = int(np.argmax(rd[:, 1] > SPEED_LIMIT[1]))
    cross, y_cross = mrg[k], yd[k]
    print(f"   the elbow hits its {np.degrees(SPEED_LIMIT[1]):.0f} °/s limit {cross:.1f} mm from full reach, "
          f"{1000 * (y_at(0) - y_cross):.0f} mm of belt before the edge:\n   the pick must be finished by then")

    # 4. near the base ---------------------------------------------------------
    rfold = np.sqrt(L[0] ** 2 + L[1] ** 2 + 2 * L[0] * L[1] * np.cos(LIMITS[1, 1]))
    pa4, pb4 = np.array([0.30, -0.30, D(90)]), np.array([0.05, 0.30, D(90)])
    QB, okB = move_l(pa4, pb4, +1, 601)
    QB2, okB2 = move_l(pa4, pb4, -1, 601)
    s4 = np.linspace(0, 1, 601)
    print(f"\n4. a MoveL from ({pa4[0]:.2f}, {pa4[1]:.2f}) to ({pb4[0]:.2f}, {pb4[1]:.2f}) m, cup heading 90°")
    print(f"   the elbow limit (±145°) forbids wrist points closer than {1000 * rfold:.0f} mm to the base")
    for lab, ok in (("θ2 > 0", okB), ("θ2 < 0", okB2)):
        bad = ~ok
        print(f"   branch {lab}: {100 * bad.mean():4.1f} % of the line is illegal"
              + (f" (from s = {s4[bad].min():.2f} to {s4[bad].max():.2f})" if bad.any() else ""))
    both_bad = ~okB & ~okB2
    print(f"   no branch can do {100 * both_bad.mean():.1f} % of the line: the controller must refuse the MoveL")

    worst = 0.0
    for Q, (a, b) in ((QL, (poses[0], poses[1])), (QR, (pa, pb)), (QB, (pa4, pb4))):
        ss = np.linspace(0, 1, len(Q))
        for s, q in zip(ss, Q):
            if np.isfinite(q[0]):
                worst = max(worst, np.max(np.abs(cup_pose(q)[:2] - (a + s * (b - a))[:2])))
    print(f"\nFK(IK(p)) along every line: worst error {worst:.1e} m")

    if args.headless:
        assert max(recovered) < 1e-12, "IK must give back the taught angles"
        assert fk_err < 1e-12
        assert not all(other_ok), "some other-elbow solutions should break the joint limits"
        assert clearJ < post_r < clearL, "MoveJ hits the post, MoveL clears it"
        assert line_err < 1e-12 and okL.all()
        assert reach_ok and okR.all()
        assert end[1] > SPEED_LIMIT[1], "at the default margin the elbow must be past its speed limit"
        assert np.all(np.diff(elbow_at) > 0), "the elbow must speed up as the wrist nears full reach"
        assert args.margin < cross < 80
        # the elbow speed matches  |θ2'| = r |r'| / (l1 l2 |sin θ2|)  (the lesson's formula)
        w = np.array([xw, pb[1]])
        r = np.linalg.norm(w)
        c2 = (r * r - L[0] ** 2 - L[1] ** 2) / (2 * L[0] * L[1])
        formula = r * (args.speed * w[1] / r) / (L[0] * L[1] * np.sqrt(1 - c2 * c2))
        assert abs(end[1] - formula) < 0.01 * formula
        assert (~okB).any() and both_bad.any() and not both_bad.all()
        assert worst < 1e-12
        return 0

    animate(dict(qs=qs, poses=poses, post=(post_c, post_r), QL=QL, pathJ=pathJ, QR=QR, ratesR=ratesR,
                 line_r=(pa, pb), QB=QB, okB=okB, line_b=(pa4, pb4), rfold=rfold, mrg=mrg, rd=rd, cross=cross), args)
    return 0


# ----------------------------------------------------------------------------


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], hspace=0.45, wspace=0.18, left=0.04, right=0.97, top=0.9, bottom=0.08)
    ax = fig.add_subplot(gs[:, 0])
    axS = fig.add_subplot(gs[0, 1])
    axB = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 3.1: straight-line moves by inverse kinematics", fontsize=12, fontweight="bold")

    R = L[0] + L[1]
    ax.set_aspect("equal")
    ax.set_xlim(-0.45, 0.85); ax.set_ylim(-0.75, 0.75)
    ax.add_patch(Circle((0, 0), R, fill=False, ls="--", color="#9aa2ad", lw=0.8))
    ax.add_patch(Circle((0, 0), d["rfold"], color="#d1242f", alpha=0.10))
    ax.text(0, -d["rfold"] - 0.03, "elbow limit:\nwrist can't enter", ha="center", va="top", fontsize=7, color="#d1242f")
    c, r = d["post"]
    ax.add_patch(Circle(c, r, color="#d1242f", alpha=0.25))
    ax.text(*c, "post", ha="center", va="center", fontsize=7.5, color="#d1242f")
    ax.plot(*d["pathJ"].T, color="#6d8fd8", lw=1, ls="--", alpha=0.8, label="MoveJ (Lesson 2.2)")
    ax.plot(*d["poses"][[0, 1], :2].T, color="#1f883d", lw=1.2, label="MoveL")
    pa, pb = d["line_r"]
    ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#bf8700", lw=1.2, label="conveyor tracking")
    pa4, pb4 = d["line_b"]
    s4 = np.linspace(0, 1, len(d["okB"]))
    P4 = pa4[None, :2] + s4[:, None] * (pb4 - pa4)[None, :2]
    ax.plot(*P4.T, color="#8b3fd1", lw=1.2, label="near the base")
    ax.plot(*P4[~d["okB"]].T, ".", color="#d1242f", ms=3)
    label_off = {"pick 1": (-2, -14), "pick 2": (10, -14), "pick 3": (2, -14)}
    for (nm, *_), p in zip(PROGRAM, d["poses"]):
        ax.plot(*p[:2], "s", color="#1b1f24", ms=6, mfc="none")
        ax.annotate(nm, p[:2], xytext=label_off.get(nm, (7, -10)), textcoords="offset points", fontsize=7.5,
                    ha="center" if nm in label_off else "left")
    ax.plot(0, 0, "^", ms=12, color="#9aa2ad")
    ax.legend(loc="lower left", fontsize=7.5)
    arm, = ax.plot([], [], "-o", color="#4a525c", lw=5, ms=6, mfc="white", solid_capstyle="round")
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace", fontsize=8.5)
    ax.set_title("top view")

    t = np.linspace(0, np.linalg.norm(pb[:2] - pa[:2]) / args.speed, len(d["ratesR"]))
    for j, col in enumerate(["#2457d6", "#d9822b", "#8b3fd1"]):
        axS.plot(t, np.degrees(np.abs(d["ratesR"][:, j])), color=col, lw=1.3, label=f"joint {j + 1}")
        axS.axhline(np.degrees(SPEED_LIMIT[j]), color=col, ls=":", lw=0.9)
    cursor = axS.axvline(0, color="#1b1f24", lw=0.8)
    axS.set_xlabel("time (s)"); axS.set_ylabel("|joint speed| (°/s)")
    axS.set_title(f"conveyor tracking at {args.speed} m/s: joint speeds vs limits (dotted)")
    axS.legend(fontsize=7.5, loc="upper left")
    axS.grid(alpha=0.3)

    m = (d["mrg"] > 0.6) & (d["mrg"] < 120)
    axB.loglog(d["mrg"][m], np.degrees(d["rd"][m, 1]), color="#d9822b", lw=1.5)
    k0 = np.argmin(np.abs(d["mrg"] - 100))
    ref = np.degrees(d["rd"][k0, 1]) * np.sqrt(d["mrg"][k0] / d["mrg"][m])
    axB.loglog(d["mrg"][m], ref, color="#9aa2ad", ls="--", lw=0.9, label="∝ 1/√distance")
    axB.legend(fontsize=7.5, loc="upper left")
    axB.axhline(np.degrees(SPEED_LIMIT[1]), color="#d9822b", ls=":", lw=0.9)
    axB.axvline(d["cross"], color="#d1242f", lw=0.8)
    axB.text(d["cross"], np.degrees(SPEED_LIMIT[1]) * 1.15, f"  limit at {d['cross']:.0f} mm", color="#d1242f", fontsize=8)
    axB.set_xlim(120, 0.5)
    axB.set_xlabel("wrist distance from full reach (mm)")
    axB.set_ylabel("elbow speed (°/s)")
    axB.set_title("elbow speed grows like 1/√(distance to full reach)")
    axB.grid(alpha=0.3, which="both")

    steps = 60
    QL = d["QL"]
    idx = np.linspace(0, len(QL) - 1, steps).astype(int)
    QRi = np.linspace(0, len(d["QR"]) - 1, steps).astype(int)
    seq = [("MoveL pick 1 -> bin A", QL[i], None) for i in idx]
    seq += [("conveyor tracking", d["QR"][i], t[i]) for i in QRi]
    QB = d["QB"]
    seq += [("MoveL near the base" + ("" if d["okB"][i] else "  ILLEGAL"), QB[i], None)
            for i in np.linspace(0, len(QB) - 1, steps).astype(int) if np.isfinite(QB[i, 0])]

    def update(k):
        label, q, tt = seq[k]
        P, _ = fk(q)
        arm.set_data(P[:, 0], P[:, 1])
        arm.set_color("#d1242f" if "ILLEGAL" in label else "#4a525c")
        if tt is not None:
            cursor.set_xdata([tt, tt])
        info.set_text(f"{label}\nθ = ({', '.join(f'{v:6.1f}' for v in np.degrees(q))})°")
        return []

    anim = FuncAnimation(fig, update, frames=len(seq), interval=50, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=20))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speed", type=float, default=0.5, help="cup speed along each line, m/s")
    p.add_argument("--belt", type=float, default=0.56, help="x of the conveyor line the cup tracks, m")
    p.add_argument("--margin", type=float, default=5, help="where tracking stops: wrist distance from full reach (mm)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
