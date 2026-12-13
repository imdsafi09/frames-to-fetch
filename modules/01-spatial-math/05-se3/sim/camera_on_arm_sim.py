"""Lesson 1.5 simulation: locating an object with a camera on a robot arm.

A mobile manipulator parks next to a table. A camera on its wrist looks at a
fiducial tag (an AprilTag-style marker) from many arm poses. Each view gives the
tag's pose in the camera's optical frame, and the robot chains transforms to find
the tag in the world:

    T_W_tag = T_W_B · T_B_E(q) · T_E_C · T_C_O · T_O_tag
              base   arm (joints)  mount   optical  detection

If the chain is right, every view agrees on where the tag is, to within the
sensor noise. Each common mistake makes the views disagree in its own way:

  correct          the chain above
  inverted-mount   uses T_C_E where T_E_C belongs (calibration file read backwards)
  wrong-order      multiplies the same transforms in reverse order
  no-optical       forgets the optical-frame rotation (z forward vs x forward)
  calib-1deg       the camera mount is calibrated 1° wrong: small, realistic, and
                   the error grows with distance (the lever-arm effect)

Usage
-----
    python camera_on_arm_sim.py
    python camera_on_arm_sim.py --variants correct,calib-1deg
    python camera_on_arm_sim.py --mount-error 0.3      # degrees, for calib-1deg
    python camera_on_arm_sim.py --save arm.gif
    python camera_on_arm_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

# ----------------------------------------------------------------------------
# SE(3) helpers (the same maths as exercises.py)


def rot(axis, t):
    c, s = np.cos(t), np.sin(t)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def make_T(R=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def Rt(axis, angle):
    return make_T(rot(axis, angle))


def Tr(x, y, z):
    return make_T(np.eye(3), (x, y, z))


def T_inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def exp_R(phi):
    th = np.linalg.norm(phi)
    if th < 1e-12:
        return np.eye(3)
    k = phi / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def angle_of(R):
    return np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))


D = np.radians

# ----------------------------------------------------------------------------
# The robot and the scene

T_W_B = make_T(rot("z", D(20)), (1.0, 0.5, 0.0))        # mobile base parked in the world
T_B_A = Tr(0.10, 0.0, 0.35)                              # arm mounted on the base
LINKS = (0.45, 0.40, 0.08)                               # upper arm, forearm, wrist
T_E_C = Tr(0.02, 0.0, 0.07) @ Rt("y", D(8))             # camera body frame on the wrist (calibrated)
T_C_O = make_T(np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]]))  # body (x fwd) → optical (z fwd)
T_W_TAG = make_T(rot("z", D(30)), (2.0, 1.1, 0.75))      # tag lying flat on a table, z up
TAG_SIZE = 0.16
HALF_FOV = D(30)


def arm_frames(q):
    """Origins of every joint, and T_B_E. (Module 2 formalises chains like this as forward kinematics.)"""
    T = T_B_A @ Rt("z", q[0])
    Ts = [T_B_A, T]
    T = T @ Tr(0, 0, 0.10) @ Rt("y", q[1]); Ts.append(T)
    T = T @ Tr(LINKS[0], 0, 0) @ Rt("y", q[2]); Ts.append(T)
    T = T @ Tr(LINKS[1], 0, 0) @ Rt("y", q[3]); Ts.append(T)
    T = T @ Tr(LINKS[2], 0, 0) @ Rt("x", q[4]); Ts.append(T)
    return Ts, T


def T_B_E(q):
    return arm_frames(q)[1]


def find_views(n, rng):
    """Sample arm poses until n of them see the tag (in the field of view, facing it), spread evenly
    over camera-to-tag distances from 0.25 m to 1 m."""
    p_tag = (T_inv(T_B_A) @ T_inv(T_W_B) @ T_W_TAG)[:3, 3]  # tag in the arm's base frame
    yaw0 = np.arctan2(p_tag[1], p_tag[0])
    r_tag, z_tag = np.hypot(p_tag[0], p_tag[1]), p_tag[2] - 0.10  # in the arm's vertical plane, from the shoulder
    edges = np.linspace(0.25, 1.0, 6)
    per_bin = [n // 5 + (1 if b < n % 5 else 0) for b in range(5)]
    views = []
    for _ in range(200000):
        if len(views) == n:
            break
        # Turn towards the tag (plus a little jitter), pick shoulder and elbow at random, then pitch the wrist
        # so the camera aims at the tag. (Positive pitch tips a link downwards: z is up.)
        q1, q2 = rng.uniform(D(-75), D(20)), rng.uniform(D(0), D(130))
        r_w = LINKS[0] * np.cos(q1) + LINKS[1] * np.cos(q1 + q2)
        z_w = -LINKS[0] * np.sin(q1) - LINKS[1] * np.sin(q1 + q2)
        aim = np.arctan2(z_w - z_tag, r_tag - r_w)  # downward pitch from the wrist to the tag
        q = np.array([yaw0 + rng.uniform(-0.12, 0.12), q1, q2, aim - D(8) - q1 - q2, rng.uniform(D(-80), D(80))])
        T_W_O = T_W_B @ T_B_E(q) @ T_E_C @ T_C_O
        T_O_tag = T_inv(T_W_O) @ T_W_TAG
        p = T_O_tag[:3, 3]
        dist = np.linalg.norm(p)
        in_view = p[2] > 0 and np.arccos(p[2] / dist) < HALF_FOV * 0.8
        facing = (T_W_TAG[:3, 2] @ (T_W_O[:3, 3] - T_W_TAG[:3, 3])) / dist > 0.4
        if in_view and facing and 0.25 < dist < 1.0 and T_W_O[2, 3] > 0.85:
            b = min(int(np.searchsorted(edges, dist)) - 1, 4)
            if per_bin[b] > 0:
                per_bin[b] -= 1
                views.append(q)
    else:
        raise RuntimeError("could not find enough arm poses that see the tag")
    order = np.argsort([np.linalg.norm((T_inv(T_W_B @ T_B_E(q) @ T_E_C) @ T_W_TAG)[:3, 3]) for q in views])
    return np.array(views)[order]  # near to far, so the animation shows the lever arm build up


def detect(q, rng, sigma_t=0.002, sigma_depth=0.005, sigma_r=D(0.5)):
    """Noisy tag pose in the optical frame: a few mm, more along the depth, and half a degree."""
    T_O_tag = T_inv(T_W_B @ T_B_E(q) @ T_E_C @ T_C_O) @ T_W_TAG
    d = np.linalg.norm(T_O_tag[:3, 3])
    noise_t = rng.normal(0, sigma_t, 3) + np.array([0, 0, rng.normal(0, sigma_depth * d)])
    return make_T(exp_R(rng.normal(0, sigma_r, 3)), noise_t) @ T_O_tag


# ----------------------------------------------------------------------------
# Five ways to chain the same transforms


def make_variants(mount_error_deg):
    T_E_C_bad = T_E_C @ make_T(exp_R(D(mount_error_deg) * np.array([0.6, 0.8, 0.0])))  # 1° about a skew axis
    return {
        "correct": lambda q, z: T_W_B @ T_B_E(q) @ T_E_C @ T_C_O @ z,
        "inverted-mount": lambda q, z: T_W_B @ T_B_E(q) @ T_inv(T_E_C) @ T_C_O @ z,
        "wrong-order": lambda q, z: z @ T_C_O @ T_E_C @ T_B_E(q) @ T_W_B,
        "no-optical": lambda q, z: T_W_B @ T_B_E(q) @ T_E_C @ z,
        "calib-1deg": lambda q, z: T_W_B @ T_B_E(q) @ T_E_C_bad @ T_C_O @ z,
    }


COLORS = {"correct": "#2e9d4a", "inverted-mount": "#d9822b", "wrong-order": "#b3261e", "no-optical": "#8b3fd1",
          "calib-1deg": "#2457d6"}


def run(args):
    rng = np.random.default_rng(args.seed)
    views = find_views(args.views, rng)
    noise_rng = np.random.default_rng(args.seed + 1)
    meas = [detect(q, noise_rng) for q in views]
    dists = np.array([np.linalg.norm(z[:3, 3]) for z in meas])
    variants = make_variants(args.mount_error)
    names = [v.strip() for v in args.variants.split(",")]

    results = {}
    for n in names:
        est = np.array([variants[n](q, z) for q, z in zip(views, meas)])
        pos_err = np.linalg.norm(est[:, :3, 3] - T_W_TAG[:3, 3], axis=1)
        rot_err = np.degrees([angle_of(T_W_TAG[:3, :3].T @ E[:3, :3]) for E in est])
        centre = est[:, :3, 3].mean(axis=0)
        spread = np.sqrt(np.mean(np.sum((est[:, :3, 3] - centre) ** 2, axis=1)))
        results[n] = dict(est=est, pos=pos_err, rot=rot_err, spread=spread,
                          avg_miss=np.linalg.norm(centre - T_W_TAG[:3, 3]))

    print(f"{len(views)} views of the tag, camera 0.25–1.0 m away (mean {dists.mean():.2f} m).")
    print("Detection noise: 2 mm sideways, 0.5% of distance in depth, 0.5° in rotation.\n")
    print(f"  {'':<16}{'position error (mm)':>22}{'disagreement':>15}{'rotation':>11}{'average of':>13}")
    print(f"  {'':<16}{'mean':>11}{'worst':>11}{'between views':>15}{'error':>11}{'all views':>13}")
    for n, r in results.items():
        print(f"  {n:<16}{1000 * r['pos'].mean():>11.1f}{1000 * r['pos'].max():>11.1f}{1000 * r['spread']:>13.1f} mm"
              f"{r['rot'].mean():>10.1f}°{1000 * r['avg_miss']:>10.1f} mm")
    if "calib-1deg" in results and "correct" in results:
        # same detections, so the difference between the two chains is exactly the mount error's effect
        extra = np.linalg.norm(results["calib-1deg"]["est"][:, :3, 3] - results["correct"]["est"][:, :3, 3], axis=1)
        results["calib-1deg"]["extra"] = extra
        slope = np.sum(extra * dists) / np.sum(dists ** 2)
        print(f"\nLever arm: the {args.mount_error:g}° mount error alone moves the estimate by {1000 * extra.min():.1f} mm "
              f"at {dists[np.argmin(extra)]:.2f} m and {1000 * extra.max():.1f} mm at {dists[np.argmax(extra)]:.2f} m: "
              f"{1000 * slope:.1f} mm per metre.\nAn angle of {args.mount_error:g}° predicts up to "
              f"{1000 * np.tan(D(args.mount_error)):.1f} mm per metre; less when part of the rotation is about the line of sight.")

    if args.headless:
        r = results.get("correct")
        if r is not None:
            assert r["pos"].mean() < 0.01, "the correct chain should agree with the truth to within the noise"
        for bug in ("inverted-mount", "wrong-order", "no-optical"):
            if bug in results:
                assert results[bug]["pos"].mean() > 0.03, f"{bug} should be clearly wrong"
        if "extra" in results.get("calib-1deg", {}):
            extra = results["calib-1deg"]["extra"]
            # the lesson text relies on this: the mount error's effect is proportional to distance
            assert np.corrcoef(dists, extra)[0, 1] > 0.9, "the mount error should grow with distance"
            assert np.all(extra <= dists * np.tan(D(args.mount_error)) * 1.05 + 1e-4), "bounded by distance × angle"
        return 0

    animate(views, results, dists, args)
    return 0


# ----------------------------------------------------------------------------


def animate(views, results, dists, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    names = list(results)
    fig = plt.figure(figsize=(13.5, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], hspace=0.45)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1])
    axL = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 1.5: where is the tag? One chain of transforms, five ways", fontsize=12, fontweight="bold")

    # --- static scene
    tag = T_W_TAG
    h = TAG_SIZE / 2
    corners = np.array([tag[:3, :3] @ [sx * h, sy * h, 0] + tag[:3, 3] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
    ax3.plot(*corners.T, color="#1b1f24", lw=2)
    ax3.plot([1.75, 2.25, 2.25, 1.75, 1.75], [0.85, 0.85, 1.35, 1.35, 0.85], [0.74] * 5, color="#9aa2ad", lw=1)
    base = np.array([T_W_B[:3, :3] @ [sx * 0.3, sy * 0.25, 0.3] + T_W_B[:3, 3] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
    ax3.plot(*base.T, color="#4a525c", lw=1.5)
    arm_line, = ax3.plot([], [], [], color="#4a525c", lw=4, marker="o", ms=4)
    cam_lines = [ax3.plot([], [], [], color="#1b1f24", lw=1)[0] for _ in range(8)]
    ray, = ax3.plot([], [], [], color="#1b1f24", lw=0.8, ls=":")
    dots = {n: ax3.plot([], [], [], "o", color=COLORS[n], ms=4, alpha=0.8, label=n)[0] for n in names}
    ax3.set_xlim(0.6, 2.6); ax3.set_ylim(0.0, 2.0); ax3.set_zlim(0, 1.6)
    ax3.set_box_aspect((2, 2, 1.6))
    ax3.view_init(elev=22, azim=-120)
    ax3.legend(loc="upper left", fontsize=8, title="each view's estimate of the tag")
    ax3.set_title("the robot looks at the tag (black square) from many poses")
    caption = ax3.text2D(0.02, 0.02, "", transform=ax3.transAxes, family="monospace")

    # --- bar chart of errors
    means = [1000 * results[n]["pos"].mean() for n in names]
    axB.barh(names, means, color=[COLORS[n] for n in names])
    axB.set_xscale("log")
    axB.invert_yaxis()
    for i, m in enumerate(means):
        axB.text(m * 1.1, i, f"{m:.0f} mm" if m >= 10 else f"{m:.1f} mm", va="center", fontsize=8)
    axB.set_xlim(0.5, max(means) * 8)
    axB.set_title("mean distance from the true tag position (log scale)")
    axB.grid(alpha=0.3, axis="x", which="both")

    # --- lever arm: the mount error's effect alone (calib-1deg minus correct, on the same detections)
    if "correct" in results:
        axL.plot(dists, 1000 * results["correct"]["pos"], "o", color="#c9ced6", ms=4, label="correct chain: sensor noise")
    if "extra" in results.get("calib-1deg", {}):
        axL.plot(dists, 1000 * results["calib-1deg"]["extra"], "o", color=COLORS["calib-1deg"], ms=5,
                 label=f"shift caused by the {args.mount_error:g}° mount error")
    dd = np.linspace(0, 1.05, 50)
    axL.plot(dd, 1000 * dd * np.tan(D(args.mount_error)), color="#2457d6", ls="--", lw=1,
             label=f"upper bound: distance × tan({args.mount_error:g}°)")
    axL.set_xlim(0, 1.05)
    axL.set_xlabel("camera-to-tag distance (m)")
    axL.set_ylabel("position error (mm)")
    axL.set_title("the lever arm: a small mount error grows with distance")
    axL.legend(fontsize=8, loc="upper left")
    axL.grid(alpha=0.3)

    clip = lambda p: np.all((p > [0.6, 0.0, 0.0]) & (p < [2.6, 2.0, 1.6]))
    steps = 12  # frames per move between views
    total = len(views) * steps

    def update(k):
        i, f = divmod(k, steps)
        q_prev = views[i - 1] if i > 0 else views[0]
        q = q_prev + (views[i] - q_prev) * min(1.0, f / (steps * 0.7))
        Ts, T_BE = arm_frames(q)
        pts = np.array([(T_W_B @ T)[:3, 3] for T in Ts])
        arm_line.set_data_3d(*pts.T)
        T_W_Cam = T_W_B @ T_BE @ T_E_C
        o = T_W_Cam[:3, 3]
        R = T_W_Cam[:3, :3]
        cs = [o + R @ (np.array([1, a * np.tan(HALF_FOV), b * np.tan(HALF_FOV) * 0.75]) * 0.18)
              for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        for j in range(4):
            cam_lines[j].set_data_3d(*np.array([o, cs[j]]).T)
            cam_lines[4 + j].set_data_3d(*np.array([cs[j], cs[(j + 1) % 4]]).T)
        arrived = f >= steps * 0.7
        ray.set_data_3d(*(np.array([o, T_W_TAG[:3, 3]]).T if arrived else np.zeros((3, 0))))
        shown = i + 1 if arrived else i
        for n in names:
            P = results[n]["est"][:shown, :3, 3]
            P = np.array([p for p in P if clip(p)]).reshape(-1, 3)
            dots[n].set_data_3d(*P.T)
        caption.set_text(f"view {i + 1}/{len(views)}   camera {dists[i]:.2f} m from the tag")
        return []

    anim = FuncAnimation(fig, update, frames=total, interval=50, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=20))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", default="correct,inverted-mount,wrong-order,no-optical,calib-1deg")
    p.add_argument("--views", type=int, default=20, help="number of arm poses that see the tag")
    p.add_argument("--mount-error", type=float, default=1.0, help="camera mount calibration error in degrees (calib-1deg)")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
