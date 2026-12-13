"""Lesson 12.1 simulation: the pinhole camera model and projection.

A robot's camera (640 x 480 pixels, focal length 500 px, 0.5 m above the floor, pitched 10 degrees down) looks
down a corridor with a box in it. In seven acts:

  1. projecting one point by hand, with similar triangles, and with the 3 x 4 matrix P = K [R | t];
  2. what a picture loses: every point on a ray lands on the same pixel, and a box twice as big, twice as far,
     looks exactly the same;
  3. getting depth back from the floor: range from the pixel row, and how its error grows with distance;
  4. vanishing points and the horizon, and reading the camera's pitch off them;
  5. focal length against position: zooming only scales the image; walking back changes it (the dolly zoom);
  6. lens distortion: straight lines that bend, and undoing it by iteration;
  7. pixel footprint: how far away an object can be and still cover enough pixels.

Usage
-----
    python camera_sim.py
    python camera_sim.py --seed 2
    python camera_sim.py --save camera.gif
    python camera_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

W, H = 640, 480
F = 500.0
K = np.array([[F, 0.0, (W - 1) / 2], [0.0, F, (H - 1) / 2], [0.0, 0.0, 1.0]])
CAM_H = 0.5                       # camera height (m)
PITCH = math.radians(10.0)        # pitched down

# the corridor: x from -6 to 12 m, y from -1.5 to 1.5 m, 2.4 m high; a 0.5 m box; a door on the left wall
CW, CHT, CX0, CX1 = 1.5, 2.4, -6.0, 12.0
BOX_C, BOX_S = np.array([5.0, 0.4, 0.25]), 0.5
DOOR_X = (7.0, 7.9)


# ---------------------------------------------------------------------------- the camera
def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ eye


def robot_camera(x=0.0, y=0.0, yaw=0.0, pitch=PITCH, h=CAM_H):
    """The camera on a robot at (x, y) heading `yaw`, pitched down by `pitch`."""
    eye = np.array([x, y, h])
    fwd = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
    return look_at(eye, eye + fwd)


def project(K, R, t, X):
    Xc = np.atleast_2d(X) @ R.T + t
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (Xc @ K.T)[:, :2] / Xc[:, 2:]
    uv[Xc[:, 2] <= 0] = np.nan
    return uv, Xc[:, 2]


def P_of(K, R, t):
    return K @ np.hstack([R, t.reshape(3, 1)])


def ground_hit(K, R, t, uv, z0=0.0):
    C = -R.T @ t
    d = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z0 - C[2]) / d[:, 2]
    out = C + s[:, None] * d
    out[~(s > 0)] = np.nan
    return out


def distort(xn, k1, k2=0.0):
    r2 = (xn ** 2).sum(1, keepdims=True)
    return xn * (1 + k1 * r2 + k2 * r2 * r2)


def undistort(xd, k1, k2=0.0, iters=20):
    x = xd.copy()
    for _ in range(iters):
        r2 = (x ** 2).sum(1, keepdims=True)
        x = xd / (1 + k1 * r2 + k2 * r2 * r2)
    return x


def to_norm(uv):
    return (uv - K[:2, 2]) / F


def to_pix(xn):
    return xn * F + K[:2, 2]


# ---------------------------------------------------------------------------- the scene, as 3D segments
def box_corners(c=BOX_C, s=BOX_S):
    h = s / 2
    return np.array([[c[0] + a * h, c[1] + b * h, c[2] + e * h] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)])


def box_edges(c=BOX_C, s=BOX_S):
    P = box_corners(c, s)
    E = []
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                E.append((P[i], P[j]))
    return E


def scene_segments():
    """(kind, a, b) for every line of the corridor: floor tiles, the walls' edges, the door, the box."""
    S = []
    for x in np.arange(CX0, CX1 + 1e-9, 0.5):
        S.append(("tile", np.array([x, -CW, 0]), np.array([x, CW, 0])))
    for y in np.arange(-CW, CW + 1e-9, 0.5):
        S.append(("edge" if abs(abs(y) - CW) < 1e-9 else "tile", np.array([CX0, y, 0]), np.array([CX1, y, 0])))
    for y in (-CW, CW):
        S.append(("edge", np.array([CX0, y, CHT]), np.array([CX1, y, CHT])))
        S.append(("edge", np.array([CX1, y, 0]), np.array([CX1, y, CHT])))
    S.append(("edge", np.array([CX1, -CW, CHT]), np.array([CX1, CW, CHT])))
    for x in DOOR_X:
        S.append(("door", np.array([x, CW, 0]), np.array([x, CW, 2.0])))
    S.append(("door", np.array([DOOR_X[0], CW, 2.0]), np.array([DOOR_X[1], CW, 2.0])))
    for a, b in box_edges():
        S.append(("box", a, b))
    return S


def image_segments(R, t, segs, near=0.05, k1=0.0, k2=0.0, n=1):
    """Clip each segment to the part in front of the camera (z_c >= near), project it; with distortion, split it
    into n pieces so its curvature shows. Returns a list of (kind, (m, 2) pixel polyline)."""
    out = []
    for kind, a, b in segs:
        za, zb = R @ a + t, R @ b + t
        if za[2] < near and zb[2] < near:
            continue
        if za[2] < near:
            a = a + (b - a) * (near - za[2]) / (zb[2] - za[2])
        elif zb[2] < near:
            b = a + (b - a) * (near - za[2]) / (zb[2] - za[2])
        pts = a + np.linspace(0, 1, n + 1)[:, None] * (b - a)
        uv, _ = project(K, R, t, pts)
        if k1 or k2:
            uv = to_pix(distort(to_norm(uv), k1, k2))
        out.append((kind, uv))
    return out


def line_through(uv):
    """Homogeneous line through the first and last of some pixels."""
    a, b = np.append(uv[0], 1.0), np.append(uv[-1], 1.0)
    return np.cross(a, b)


def intersect_lines(Ls):
    """Least-squares common point of homogeneous lines (each normalised): the smallest singular vector."""
    A = np.array([L / np.linalg.norm(L[:2]) for L in Ls])
    _, _, Vt = np.linalg.svd(A)
    p = Vt[-1]
    return p[:2] / p[2]


# ---------------------------------------------------------------------------- the acts
def run_all(args):
    T0 = time.perf_counter()
    head = args.headless
    out = {}
    R0, t0 = robot_camera()
    print("Lesson 12.1: the pinhole camera model and projection")
    hf = 2 * math.atan(W / 2 / F)
    print(f"camera: {W} x {H} pixels, f = {F:.0f} px (horizontal field of view {math.degrees(hf):.1f} deg),"
          f" {CAM_H} m above the floor, pitched {math.degrees(PITCH):.0f} deg down")

    # ---------------------------------------------------------------- act 1
    print("\n1. one point, three ways: the box's top front left corner")
    Xw = BOX_C + np.array([-BOX_S / 2, BOX_S / 2, BOX_S / 2])
    Xc = R0 @ Xw + t0
    by_hand = np.array([F * Xc[0] / Xc[2] + K[0, 2], F * Xc[1] / Xc[2] + K[1, 2]])
    P = P_of(K, R0, t0)
    ph = P @ np.append(Xw, 1.0)
    by_P = ph[:2] / ph[2]
    _, _, Vt = np.linalg.svd(P)
    C = Vt[-1][:3] / Vt[-1][3]
    print(f"   world ({Xw[0]:.2f}, {Xw[1]:.2f}, {Xw[2]:.2f}) m -> camera frame ({Xc[0]:.3f}, {Xc[1]:.3f}, {Xc[2]:.3f}) m"
          "  (x right, y down, z ahead)")
    print(f"   similar triangles: u = f X/Z + cx = {by_hand[0]:.2f}, v = f Y/Z + cy = {by_hand[1]:.2f}")
    print(f"   P = K [R | t]:     lambda = {ph[2]:.3f} (the depth), (u, v) = ({by_P[0]:.2f}, {by_P[1]:.2f});"
          f" difference {np.abs(by_hand - by_P).max():.1e} px")
    print("   P =", np.array2string(P, precision=1, suppress_small=True, max_line_width=200).replace("\n", "\n       "))
    print(f"   the camera centre, from P's null space: ({C[0]:.3f}, {C[1]:.3f}, {C[2]:.3f}) m")
    out.update(act1=(by_hand, by_P, C))

    # ---------------------------------------------------------------- act 2
    print("\n2. what a picture loses")
    C0 = -R0.T @ t0
    ray = Xw - C0
    pts = C0 + np.array([0.25, 0.5, 1, 2, 4, 8])[:, None] * ray
    uv_ray, z_ray = project(K, R0, t0, pts)
    spread = np.abs(uv_ray - uv_ray[0]).max()
    print(f"   six points along the ray through that corner, {z_ray[0]:.2f} to {z_ray[-1]:.1f} m away:"
          f" all at ({uv_ray[0][0]:.2f}, {uv_ray[0][1]:.2f}), spread {spread:.1e} px")
    print("   the box, and copies scaled about the camera centre (twice as big, twice as far, and so on):")
    base, _ = project(K, R0, t0, box_corners())
    a2 = []
    for s in (0.5, 2.0, 4.0):
        Cs = C0 + s * (box_corners() - C0)
        uv_s, z_s = project(K, R0, t0, Cs)
        a2.append(np.abs(uv_s - base).max())
        print(f"      x{s:<4} {BOX_S * s:4.2f} m box, {np.min(z_s):5.2f} m away: corners move by {a2[-1]:.1e} px")
    print("   size and distance trade exactly: one image can't tell them apart. Depth needs something else:")
    print("   a known size, a known ground plane (act 3), a second view (Lesson 12.3) or a depth sensor (12.4)")
    out.update(act2=(spread, a2))

    # ---------------------------------------------------------------- act 3
    print("\n3. range from the floor: an object's base on the floor, straight ahead; from its pixel row")
    print("   true       row v     +-0.5 px row       pitch off by 0.5 deg      height off by 2 cm")
    a3 = []
    for Z in (1.0, 2.0, 4.0, 8.0, 16.0, 30.0):
        uv, _ = project(K, R0, t0, np.array([[Z, 0.0, 0.0]]))
        v = uv[0, 1]
        rng = lambda R_, t_, vv: ground_hit(K, R_, t_, np.array([[K[0, 2], vv]]))[0, 0]
        lo, hi = rng(R0, t0, v + 0.5), rng(R0, t0, v - 0.5)
        Rp, tp = robot_camera(pitch=PITCH + math.radians(0.5))
        Rm, tm = robot_camera(pitch=PITCH - math.radians(0.5))
        p_lo, p_hi = rng(Rp, tp, v), rng(Rm, tm, v)
        Rh, th = robot_camera(h=CAM_H + 0.02)
        h_hi = rng(Rh, th, v)
        f = lambda r: "beyond the horizon" if not np.isfinite(r) else f"{r:6.2f}"
        print(f"   {Z:5.1f} m   {v:7.2f}    {lo:6.2f} to {hi:6.2f} m    {f(p_lo)} to {f(p_hi)} m      {h_hi:6.2f} m")
        a3.append((Z, v, hi - lo, p_lo, p_hi, h_hi))
    print("   the row says how far below the horizon the base is: an angle of atan(h / Z). Far away that angle is")
    print("   tiny, so a fixed error in the row, or in the pitch, is a large error in Z: it grows like Z^2 / (f h)")
    print("   and Z^2 / h. A robot that tilts 0.5 deg as it drives over a bump can't tell 16 m from 12 or 22 m")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    print("\n4. vanishing points and the horizon")
    segs = [s for s in scene_segments() if s[0] in ("edge", "tile") and abs(s[2][0] - s[1][0]) > 1]
    Ls = [line_through(uv) for _, uv in image_segments(R0, t0, segs)]
    vp_meas = intersect_lines(Ls)
    pd = K @ R0 @ np.array([1.0, 0.0, 0.0])
    vp_pred = pd[:2] / pd[2]
    print(f"   {len(Ls)} lines along the corridor meet in the image at ({vp_meas[0]:.3f}, {vp_meas[1]:.3f});"
          f" K R d with d = (1, 0, 0) gives ({vp_pred[0]:.3f}, {vp_pred[1]:.3f})")
    diag = [("tile", np.array([x, -CW, 0]), np.array([x + 3, -CW + 3, 0])) for x in (0.0, 1.0, 2.0)]
    vp_d = intersect_lines([line_through(uv) for _, uv in image_segments(R0, t0, diag)])
    horizon = K[1, 2] - F * math.tan(PITCH)
    print(f"   diagonal floor lines (direction (1, 1, 0)) meet at ({vp_d[0]:.1f}, {vp_d[1]:.2f}): also on the horizon,"
          f" row cy - f tan(pitch) = {horizon:.2f}")
    pitch_est = math.degrees(math.atan((K[1, 2] - vp_meas[1]) / F))
    dp = math.degrees(math.atan((K[1, 2] - vp_meas[1] + 1) / F)) - pitch_est
    print(f"   so the pitch can be read off the image: atan((cy - v_vp) / f) = {pitch_est:.4f} deg;"
          f" 1 px of error in v_vp is {dp:.3f} deg")
    out["act4"] = (vp_meas, vp_pred, vp_d, horizon, pitch_est)

    # ---------------------------------------------------------------- act 5
    print("\n5. focal length against position")
    K2 = K.copy(); K2[0, 0] = K2[1, 1] = 2 * F
    X = np.array([b for _, a, b in scene_segments()])
    u1, _ = project(K, R0, t0, X); u2, _ = project(K2, R0, t0, X)
    ok = np.isfinite(u1[:, 0])
    zoom_err = np.abs((u2[ok] - K[:2, 2]) - 2 * (u1[ok] - K[:2, 2])).max()
    print(f"   doubling f from the same place: every pixel moves exactly twice as far from the principal point"
          f" (error {zoom_err:.1e} px). Zooming is cropping and enlarging; nothing changes shape")
    print("   the dolly zoom: walk back while zooming in, so the box's front face stays 125 px wide:")
    print("   f (px)   field of view   camera to box   end wall's height   end wall / box face")
    a5 = []
    face_x = BOX_C[0] - BOX_S / 2
    for f in (250.0, 500.0, 1000.0, 2000.0):
        Kf = K.copy(); Kf[0, 0] = Kf[1, 1] = f
        dist = f * BOX_S / 125.0
        R_, t_ = look_at([face_x - dist, BOX_C[1], BOX_C[2]], [face_x, BOX_C[1], BOX_C[2]])
        wall, _ = project(Kf, R_, t_, np.array([[CX1, 0.0, 0.0], [CX1, 0.0, CHT]]))
        face, _ = project(Kf, R_, t_, np.array([[face_x, BOX_C[1], 0.0], [face_x, BOX_C[1], BOX_S]]))
        hw, hb = abs(wall[1, 1] - wall[0, 1]), abs(face[1, 1] - face[0, 1])
        a5.append((f, dist, hw / hb))
        print(f"   {f:6.0f}     {math.degrees(2 * math.atan(W / 2 / f)):6.1f} deg       {dist:5.2f} m         {hw:6.1f} px"
              f"            {hw / hb:5.2f}")
    print("   perspective depends only on where the camera is: from far away, near and far objects shrink by similar")
    print("   factors, so a long lens seems to flatten depth; close up with a wide lens, near things loom")
    out["act5"] = (zoom_err, a5)

    # ---------------------------------------------------------------- act 6
    print("\n6. lens distortion: k1 = -0.28, k2 = 0.07 (a wide-angle lens: barrel distortion)")
    k1, k2 = -0.28, 0.07
    corner = to_norm(np.array([[0.0, 0.0]]))
    shift = np.linalg.norm(to_pix(distort(corner, k1, k2)) - to_pix(corner))
    print(f"   the image corner (r = {np.linalg.norm(corner):.3f}) moves {shift:.1f} px towards the centre;"
          " the centre doesn't move")
    def bow(a, b):
        """How far the distorted image of the world segment a-b strays from a straight line (px), within the image."""
        pts = a + np.linspace(0, 1, 400)[:, None] * (b - a)
        uv, _ = project(K, R0, t0, pts)
        ud = to_pix(distort(to_norm(uv), k1, k2))
        ud = ud[np.isfinite(ud[:, 0]) & (ud[:, 0] >= 0) & (ud[:, 0] <= W - 1) & (ud[:, 1] >= 0) & (ud[:, 1] <= H - 1)]
        L = line_through(ud); L = L / np.linalg.norm(L[:2])
        return np.abs(np.column_stack([ud, np.ones(len(ud))]) @ L).max()
    tile_bow = bow(np.array([1.0, -CW, 0.0]), np.array([1.0, CW, 0.0]))
    tile4_bow = bow(np.array([4.0, -CW, 0.0]), np.array([4.0, CW, 0.0]))
    mid_bow = bow(np.array([0.8, 0.0, 0.0]), np.array([CX1, 0.0, 0.0]))
    print(f"   the floor line 1 m ahead, across the bottom of the image, bows by {tile_bow:.1f} px; the one 4 m ahead,"
          f" nearer the middle, by {tile4_bow:.1f} px;")
    print(f"   the floor's centre line, which runs through the principal point, stays straight ({mid_bow:.1e} px):"
          " radial distortion only moves points along lines through the centre")
    bend, wall_bend = mid_bow, tile_bow
    print("   undoing it: x <- x_d / (1 + k1 r^2 + k2 r^4), starting from x = x_d. Error at the image corner:")
    xd = distort(corner, k1, k2)
    res = []
    for it in (1, 2, 3, 5, 10, 20):
        e = np.linalg.norm(to_pix(undistort(xd, k1, k2, it)) - to_pix(corner))
        res.append(e)
        print(f"      after {it:2d} iterations: {e:.2e} px")
    out["act6"] = (shift, wall_bend, bend, res)

    # ---------------------------------------------------------------- act 7
    print("\n7. pixel footprint: a person, 0.45 m wide, straight ahead")
    print("   distance   one pixel covers   640 px wide (f = 500)   1920 px wide (f = 1500)")
    a7 = []
    for Z in (1, 2, 5, 10, 20, 50):
        a7.append((Z, 0.45 * 500 / Z, 0.45 * 1500 / Z))
        print(f"   {Z:4d} m      {Z / F * 100:5.1f} cm           {0.45 * 500 / Z:6.1f} px               {0.45 * 1500 / Z:6.1f} px")
    print(f"   a detector that needs 20 px across reaches {0.45 * 500 / 20:.1f} m with the 640 px camera and"
          f" {0.45 * 1500 / 20:.1f} m with the 1920 px one, at the same field of view")
    out["act7"] = a7

    # an animation: the robot drives down the corridor, swaying a little
    if not head:
        frames = []
        for k in range(120):
            s = k / 119
            x = 3.6 * s
            yaw = math.radians(8.0) * math.sin(2 * math.pi * s)
            frames.append((x, 0.3 * math.sin(math.pi * s) * 0.5, yaw))
        out["frames"] = frames
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if head:
        by_hand, by_P, C = out["act1"]
        assert np.allclose(by_hand, by_P) and np.allclose(C, [0, 0, CAM_H])
        spread, a2 = out["act2"]
        assert spread < 1e-9 and max(a2) < 1e-9
        a3 = out["act3"]
        widths = [w for _, _, w, *_ in a3]
        assert all(b > a for a, b in zip(widths, widths[1:])), "row error grows with distance"
        assert widths[4] / widths[0] > 100, "roughly quadratically"
        assert not np.isfinite(a3[-1][4]) or a3[-1][4] > 2 * a3[-1][0], "0.5 deg pitch error at 30 m: no usable range"
        vp_meas, vp_pred, vp_d, horizon, pitch_est = out["act4"]
        assert np.allclose(vp_meas, vp_pred, atol=1e-6) and abs(vp_d[1] - horizon) < 1e-6
        assert abs(pitch_est - math.degrees(PITCH)) < 1e-6
        zoom_err, a5 = out["act5"]
        assert zoom_err < 1e-9 and all(b[2] > a[2] for a, b in zip(a5, a5[1:]))
        shift, wbend, bend, res = out["act6"]
        assert shift > 30 and wbend > 3 and bend < 1e-6 and res[-1] < 1e-6 and all(b < a for a, b in zip(res, res[1:]))
        print("\nheadless checks passed")
        return 0
    animate(out, args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 4.9))
    fig.suptitle("Lesson 12.1: the pinhole camera", fontsize=12, fontweight="bold")
    ax3 = fig.add_axes([0.0, 0.04, 0.36, 0.8], projection="3d")
    axi = fig.add_axes([0.38, 0.1, 0.32, 0.72])
    axr = fig.add_axes([0.76, 0.14, 0.22, 0.66])
    segs = scene_segments()
    col = {"tile": "#d4d8de", "edge": "#6e7781", "door": "#8a5a2b", "box": "#2457d6"}
    lw = {"tile": 0.6, "edge": 1.2, "door": 1.4, "box": 1.6}

    # panel 1: the world, the camera, its frustum and the rays through the box's corners
    ax3.set_title("the world: the camera's frustum, and rays\nfrom the box's corners to the camera centre")
    for kind, a, b in segs:
        a, b = a.copy(), b.copy()
        if max(a[0], b[0]) < -0.5 or min(a[0], b[0]) > 8.5:
            continue
        a[0], b[0] = np.clip(a[0], -0.5, 8.5), np.clip(b[0], -0.5, 8.5)
        ax3.plot(*np.column_stack([a, b]), color=col[kind], lw=lw[kind] * 0.8)
    ax3.set_xlim(-0.5, 8.5); ax3.set_ylim(-3.5, 3.5); ax3.set_zlim(-1.5, 3.0)
    ax3.set_box_aspect((9, 7, 4.5)); ax3.set_axis_off(); ax3.view_init(elev=28, azim=-140)
    fr_lines = [ax3.plot([], [], [], color="#d1242f", lw=1)[0] for _ in range(8)]
    rays = [ax3.plot([], [], [], color="#2a9d6f", lw=0.7, alpha=0.8)[0] for _ in range(8)]

    # panel 2: the image
    axi.set_xlim(0, W); axi.set_ylim(H, 0); axi.set_aspect("equal"); axi.set_xticks([]); axi.set_yticks([])
    ti = axi.set_title("")
    lines = {i: axi.plot([], [], color=col[k], lw=lw[k])[0] for i, (k, _, _) in enumerate(segs)}
    hor, = axi.plot([], [], "--", color="#d9822b", lw=1)
    vpm, = axi.plot([], [], "o", color="#d9822b", ms=5)

    # panel 3: range to the box from its base's pixel row, with 0.5 deg of pitch uncertainty
    axr.set_title("range to the box from its base's row:\ntrue (black); band: pitch off by 0.5 deg")
    axr.set_xlabel("time step"); axr.set_ylabel("distance (m)")
    fr = d["frames"]
    truth, lo, hi = [], [], []
    base = np.array([[BOX_C[0] - BOX_S / 2, BOX_C[1], 0.0]])
    for x, y, yaw in fr:
        R_, t_ = robot_camera(x, y, yaw)
        uv, _ = project(K, R_, t_, base)
        truth.append(np.hypot(base[0, 0] - x, base[0, 1] - y))
        est = []
        for dp in (-0.5, 0.5):
            Rp, tp = robot_camera(x, y, yaw, pitch=PITCH + math.radians(dp))
            g = ground_hit(K, Rp, tp, uv)[0]
            est.append(np.hypot(g[0] - x, g[1] - y))
        lo.append(min(est)); hi.append(max(est))
    axr.fill_between(range(len(fr)), lo, hi, color="#9fb7e8", alpha=0.6, lw=0)
    axr.plot(truth, color="#1b1f24", lw=1.5)
    mark = axr.axvline(0, color="#d1242f", lw=1)
    axr.set_xlim(0, len(fr) - 1)

    def frustum(R_, t_, depth=1.2):
        C = -R_.T @ t_
        cs = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
        dirs = np.column_stack([cs, np.ones(4)]) @ np.linalg.inv(K).T @ R_
        ends = C + depth * dirs
        return C, ends

    def update(k):
        x, y, yaw = fr[k]
        R_, t_ = robot_camera(x, y, yaw)
        C, ends = frustum(R_, t_)
        for i in range(4):
            fr_lines[i].set_data_3d(*np.column_stack([C, ends[i]]))
            fr_lines[4 + i].set_data_3d(*np.column_stack([ends[i], ends[(i + 1) % 4]]))
        for r, p in zip(rays, box_corners()):
            r.set_data_3d(*np.column_stack([C, p]))
        imgs = image_segments(R_, t_, segs)
        idx = 0
        for i, (kind, a, b) in enumerate(segs):
            za, zb = (R_ @ a + t_)[2], (R_ @ b + t_)[2]
            if za < 0.05 and zb < 0.05:
                lines[i].set_data([], [])
                continue
            lines[i].set_data(imgs[idx][1][:, 0], imgs[idx][1][:, 1])
            idx += 1
        vp = K @ R_ @ np.array([1.0, 0.0, 0.0])
        vp = vp[:2] / vp[2]
        h1 = K @ R_ @ np.array([math.cos(yaw + 1.3), math.sin(yaw + 1.3), 0.0])
        h2 = K @ R_ @ np.array([math.cos(yaw - 1.3), math.sin(yaw - 1.3), 0.0])
        h1, h2 = h1[:2] / h1[2], h2[:2] / h2[2]
        hor.set_data([h1[0], h2[0]], [h1[1], h2[1]])
        vpm.set_data([vp[0]], [vp[1]])
        ti.set_text(f"the camera's image ({W} x {H}, f = {F:.0f} px): the corridor's\nlines meet at a vanishing point on the horizon (dashed)")
        mark.set_xdata([k, k])
        return []

    anim = FuncAnimation(fig, update, frames=len(fr), interval=70, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=14))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="kept for symmetry with the other sims: nothing here is random")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
