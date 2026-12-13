"""Lesson 12.2 simulation: camera calibration.

A camera (640 x 480, fx = 520, fy = 515 px, principal point (325, 242), barrel distortion k1 = -0.25, k2 = 0.08) is
calibrated from views of a 9 x 6 checkerboard with 30 mm squares, its corners detected with 0.3 px of noise. In
seven acts:

  1. the DLT on a 3D rig: P from points, K from P; why the points must be normalized, and what distortion does to it;
  2. Zhang's method: homographies, K in closed form, then Levenberg-Marquardt on everything, distortion included;
  3. how many views;
  4. why the board must be tilted: face-on views can't tell focal length from distance;
  5. the distortion model, and covering the corners of the image;
  6. noise, and what the reprojection error does and doesn't tell you;
  7. what calibration buys: measuring the board's position with and without it.

Every result is also measured as a map error: how far the calibrated model puts each pixel's ray from where the
true camera puts it, over the whole image.

Usage
-----
    python calib_sim.py
    python calib_sim.py --seed 2
    python calib_sim.py --save calib.gif
    python calib_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

W, H = 640, 480
K_TRUE = np.array([[520.0, 0.0, 325.0], [0.0, 515.0, 242.0], [0.0, 0.0, 1.0]])
DIST_TRUE = (-0.25, 0.08)
SIGMA = 0.3


# ---------------------------------------------------------------------------- geometry
def rodrigues(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rodrigues_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-12:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * v / (2 * np.sin(th))


def make_board(cols=9, rows=6, square=0.03):
    x, y = np.meshgrid((np.arange(cols) - (cols - 1) / 2) * square, (np.arange(rows) - (rows - 1) / 2) * square)
    return np.column_stack([x.ravel(), y.ravel()])


BOARD = make_board()


def distort(x, dist):
    r2 = (x ** 2).sum(1, keepdims=True)
    f = np.ones_like(r2)
    for i, k in enumerate(dist):
        f = f + k * r2 ** (i + 1)
    return x * f


def undistort(xd, dist, iters=30):
    x = xd.copy()
    for _ in range(iters):
        r2 = (x ** 2).sum(1, keepdims=True)
        f = np.ones_like(r2)
        for i, k in enumerate(dist):
            f = f + k * r2 ** (i + 1)
        x = xd / f
    return x


def project_pts(K, dist, R, t, X):
    Xc = X @ R.T + t
    return distort(Xc[:, :2] / Xc[:, 2:], dist) @ K[:2, :2].T + K[:2, 2]


def project_board(K, dist, R, t, board=BOARD):
    return project_pts(K, dist, R, t, np.column_stack([board, np.zeros(len(board))]))


def normalize_points(x):
    d = x.shape[1]
    c = x.mean(0)
    s = np.sqrt(d) / np.linalg.norm(x - c, axis=1).mean()
    T = np.eye(d + 1); T[:d, :d] *= s; T[:d, d] = -s * c
    return (x - c) * s, T


def dlt_projection(X, uv, normalize=True):
    T3, T2 = np.eye(4), np.eye(3)
    if normalize:
        X, T3 = normalize_points(X)
        uv, T2 = normalize_points(uv)
    Xh = np.hstack([X, np.ones((len(X), 1))])
    A = np.zeros((2 * len(X), 12))
    A[0::2, 0:4] = Xh; A[0::2, 8:12] = -uv[:, :1] * Xh
    A[1::2, 4:8] = Xh; A[1::2, 8:12] = -uv[:, 1:] * Xh
    s = np.linalg.svd(A, compute_uv=False)
    P = np.linalg.svd(A)[2][-1].reshape(3, 4)
    return np.linalg.inv(T2) @ P @ T3, s[0] / s[-2]


def decompose(P):
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    E = np.eye(3)[::-1]
    Q, R = np.linalg.qr((E @ P[:, :3]).T)
    K = E @ R.T @ E
    Rot = E @ Q.T
    D = np.diag(np.sign(np.diag(K)))
    K, Rot = K @ D, D @ Rot
    t = np.linalg.solve(K, P[:, 3])
    return K / K[2, 2], Rot, t


def homography_dlt(xy, uv):
    xy, T1 = normalize_points(xy)
    uv, T2 = normalize_points(uv)
    xh = np.hstack([xy, np.ones((len(xy), 1))])
    A = np.zeros((2 * len(xy), 9))
    A[0::2, 0:3] = xh; A[0::2, 6:9] = -uv[:, :1] * xh
    A[1::2, 3:6] = xh; A[1::2, 6:9] = -uv[:, 1:] * xh
    Hm = np.linalg.inv(T2) @ np.linalg.svd(A)[2][-1].reshape(3, 3) @ T1
    return Hm / Hm[2, 2]


def zv(Hm, i, j):
    a, b = Hm[:, i], Hm[:, j]
    return np.array([a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1], a[2] * b[0] + a[0] * b[2], a[2] * b[1] + a[1] * b[2], a[2] * b[2]])


def zhang_K(Hs):
    """Closed-form K, zero skew; None if the geometry is degenerate (no real solution)."""
    V = [r for Hm in Hs for r in (zv(Hm, 0, 1), zv(Hm, 0, 0) - zv(Hm, 1, 1))] + [np.array([0, 10.0, 0, 0, 0, 0])]
    b = np.linalg.svd(np.array(V))[2][-1]
    if b[0] < 0:
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    den = B11 * B22 - B12 ** 2
    if den <= 0:
        return None
    v0 = (B12 * B13 - B11 * B23) / den
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    if lam / B11 <= 0:
        return None
    a = math.sqrt(lam / B11)
    be = math.sqrt(lam * B11 / den)
    g = -B12 * a * a * be / lam
    u0 = g * v0 / be - B13 * a * a / lam
    return np.array([[a, g, u0], [0, be, v0], [0, 0, 1.0]])


def pose_from_H(K, Hm):
    A = np.linalg.solve(K, Hm)
    lam = 1.0 / np.linalg.norm(A[:, 0])
    if A[2, 2] * lam < 0:
        lam = -lam
    R = np.column_stack([lam * A[:, 0], lam * A[:, 1], np.cross(lam * A[:, 0], lam * A[:, 1])])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return R, lam * A[:, 2]


def rms(K, dist, poses, obs):
    e = np.vstack([project_board(K, dist, R, t) - o for (R, t), o in zip(poses, obs)])
    return float(np.sqrt((e ** 2).sum(1).mean()))


def refine(K, dist, poses, obs, iters=40, record=None, fix_intrinsics=False):
    """Levenberg-Marquardt on fx, fy, cx, cy, the distortion and every pose. The Jacobian is numerical, but built
    block by block: a view's residuals depend only on its own pose and on the shared intrinsics."""
    nd, nv, m = len(dist), len(poses), 2 * len(BOARD)
    ni = 0 if fix_intrinsics else 4 + nd
    K = K.copy()

    def unpack(p):
        Kp, d = K, tuple(dist)
        if not fix_intrinsics:
            Kp = np.array([[p[0], 0.0, p[2]], [0.0, p[1], p[3]], [0.0, 0.0, 1.0]]); d = tuple(p[4:4 + nd])
        ps = [(rodrigues(p[ni + 6 * i: ni + 6 * i + 3]), p[ni + 6 * i + 3: ni + 6 * i + 6]) for i in range(nv)]
        return Kp, d, ps

    def view_res(Kp, d, R, t, o):
        return (project_board(Kp, d, R, t) - o).ravel()

    p0 = [] if fix_intrinsics else [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist]
    for R, t in poses:
        p0 += [*rodrigues_log(R), *t]
    p = np.array(p0, float)

    def resid(p):
        Kp, d, ps = unpack(p)
        return np.concatenate([view_res(Kp, d, R, t, o) for (R, t), o in zip(ps, obs)])

    r = resid(p); cost = r @ r; lam = 1e-3
    hist = [math.sqrt(cost / (len(r) / 2))]
    if record is not None:
        record.append(unpack(p))
    for _ in range(iters):
        J = np.zeros((len(r), len(p)))
        Kp, d, ps = unpack(p)
        for j in range(ni):
            h = 1e-7 * max(1.0, abs(p[j])); q = p.copy(); q[j] += h
            J[:, j] = (resid(q) - r) / h
        for i, ((R, t), o) in enumerate(zip(ps, obs)):
            ri = r[i * m:(i + 1) * m]
            for j in range(6):
                c = ni + 6 * i + j
                h = 1e-7 * max(1.0, abs(p[c])); q = p.copy(); q[c] += h
                Kq, dq, pq = unpack(q)
                J[i * m:(i + 1) * m, c] = (view_res(Kq, dq, *pq[i], o) - ri) / h
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-12 * np.eye(len(p)), -g)
            r2 = resid(p + step)
            if r2 @ r2 < cost:
                p, r, cost = p + step, r2, r2 @ r2
                lam = max(lam / 10, 1e-12)
                break
            lam *= 10
            if lam > 1e12:
                break
        hist.append(math.sqrt(cost / (len(r) / 2)))
        if record is not None:
            record.append(unpack(p))
        if lam > 1e12 or hist[-2] - hist[-1] < 1e-9:
            break
    Kp, d, ps = unpack(p)
    return Kp, d, ps, hist


# a grid of pixels over the whole image: the "map error" compares where two models send the same ray
GU, GV = np.meshgrid(np.linspace(0, W - 1, 33), np.linspace(0, H - 1, 25))
GRID = np.column_stack([GU.ravel(), GV.ravel()])
RAYS = undistort((GRID - K_TRUE[:2, 2]) / np.diag(K_TRUE)[:2], DIST_TRUE)


RAYS3 = np.column_stack([RAYS, np.ones(len(RAYS))])


def map_error(K, dist):
    """RMS and max (px), over the image, of the distance between the true pixel of each ray and the model's.

    The two camera frames are first aligned by the rotation that fits best: a slightly rotated camera with a shifted
    principal point makes almost the same image, and calibration can't (and needn't) tell them apart: the views'
    poses absorb the rotation."""
    def px(w):
        X = RAYS3 @ rodrigues(w).T
        return distort(X[:, :2] / X[:, 2:], dist) @ K[:2, :2].T + K[:2, 2]
    w = np.zeros(3)
    for _ in range(6):
        r = (px(w) - GRID).ravel()
        J = np.column_stack([((px(w + 1e-6 * np.eye(3)[j]) - GRID).ravel() - r) / 1e-6 for j in range(3)])
        w = w - np.linalg.lstsq(J, r, rcond=None)[0]
    e = np.linalg.norm(px(w) - GRID, axis=1)
    return float(np.sqrt((e ** 2).mean())), float(e.max())


def make_views(rng, n, tilt_deg=40.0, region=(0.0, 1.0), z=(0.35, 0.65), tries=2000):
    """n board poses with every corner inside the image: tilted by up to tilt_deg about a random in-plane axis,
    rolled freely, centred on a random pixel in the given fraction of the image (region = (lo, hi) of each axis)."""
    out = []
    Kinv = np.linalg.inv(K_TRUE)
    for _ in range(tries):
        if len(out) == n:
            break
        ax = rng.uniform(0, 2 * math.pi)
        tilt = math.radians(tilt_deg) * math.sqrt(rng.uniform(0.2, 1.0)) if tilt_deg > 0 else 0.0
        R = rodrigues([tilt * math.cos(ax), tilt * math.sin(ax), 0.0]) @ rodrigues([0, 0, rng.uniform(-0.5, 0.5)])
        R = np.diag([1.0, 1.0, 1.0]) @ R
        lo, hi = region
        uv = np.array([W * rng.uniform(lo, hi), H * rng.uniform(lo, hi), 1.0])
        t = rng.uniform(*z) * (Kinv @ uv)
        px = project_board(K_TRUE, DIST_TRUE, R, t)
        if px.min() > 5 and px[:, 0].max() < W - 6 and px[:, 1].max() < H - 6:
            out.append((R, t))
    return out


def observe(rng, views, sigma=SIGMA):
    return [project_board(K_TRUE, DIST_TRUE, R, t) + rng.normal(0, sigma, (len(BOARD), 2)) for R, t in views]


def calibrate(obs, nd=2):
    """Zhang's closed form, then LM with nd radial coefficients. Returns K0, K, dist, poses, hist (or None)."""
    Hs = [homography_dlt(BOARD, o) for o in obs]
    K0 = zhang_K(Hs)
    if K0 is None or not np.all(np.isfinite(K0)):
        return None
    K0[0, 1] = 0.0
    P0 = [pose_from_H(K0, Hm) for Hm in Hs]
    K, d, ps, hist = refine(K0, (0.0,) * nd, P0, obs)
    return K0, K, d, ps, hist


# ---------------------------------------------------------------------------- the acts
def run_all(args):
    T0 = time.perf_counter()
    head = args.headless
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 12.2: camera calibration")
    print(f"true camera: {W} x {H}, fx = {K_TRUE[0, 0]:.0f}, fy = {K_TRUE[1, 1]:.0f}, c = ({K_TRUE[0, 2]:.0f}, {K_TRUE[1, 2]:.0f}) px,"
          f" k1 = {DIST_TRUE[0]}, k2 = {DIST_TRUE[1]}; a 9 x 6 board, 30 mm squares; corners detected with {SIGMA} px noise")

    # ---------------------------------------------------------------- act 1
    print("\n1. the DLT on a 3D rig: three faces of a 0.25 m cube corner, 6 x 6 points each, about 0.9 m away")
    g = np.linspace(0.0, 0.25, 6)
    rig = np.array([[a, b, 0] for a in g for b in g] + [[a, 0, c] for a in g for c in g[1:]] + [[0, b, c] for b in g[1:] for c in g[1:]])
    Rr, tr = rodrigues([2.2, 0.35, -0.55]), np.array([-0.08, 0.04, 0.9])
    Kpin = K_TRUE
    uv_clean = project_pts(Kpin, (), Rr, tr, rig)
    P, _ = dlt_projection(rig, uv_clean)
    Kc, _, _ = decompose(P)
    print(f"   {len(rig)} points, no noise, no distortion: K recovered to {np.abs(Kc - K_TRUE).max():.1e} px")
    print("   with 0.3 px noise, 200 trials:                     median |fx error|   median |cx error|   condition number of A")
    a1 = {}
    for name, nrm, dist, unit in (("normalized, pinhole lens", True, (), 1.0), ("not normalized, pinhole lens", False, (), 1.0),
                                  ("not normalized, the rig measured in mm", False, (), 1000.0),
                                  ("normalized, the real (distorting) lens", True, DIST_TRUE, 1.0)):
        ef, ec, cond = [], [], []
        for _ in range(200):
            uv = project_pts(Kpin, dist, Rr, tr, rig) + rng.normal(0, SIGMA, (len(rig), 2))
            P, c = dlt_projection(rig * unit, uv, nrm)
            Kc, _, _ = decompose(P)
            ef.append(abs(Kc[0, 0] - K_TRUE[0, 0])); ec.append(abs(Kc[0, 2] - K_TRUE[0, 2])); cond.append(c)
        a1[name] = (np.median(ef), np.median(ec), np.median(cond))
        print(f"   {name:46s}      {a1[name][0]:7.2f} px         {a1[name][1]:7.2f} px          {a1[name][2]:9.3g}")
    print("   without normalizing, A's columns differ in size by the scale of the coordinates, and its condition number")
    print("   grows with the units chosen. Here, in double precision with an SVD, the answer barely changes: normalizing")
    print("   buys a well-conditioned system and a result independent of units, which matters with bigger images, single")
    print("   precision or less careful solvers. The lens matters far more: a linear model can't absorb a lens that bends")
    print("   rays, it fits the best pinhole to them, and the principal point comes out 10 px wrong")
    out["act1"] = a1

    # ---------------------------------------------------------------- act 2
    print("\n2. Zhang's method: 12 views of the board, tilted up to 40 deg, all over the image")
    views = make_views(rng, 12)
    obs = observe(rng, views)
    Hs = [homography_dlt(BOARD, o) for o in obs]
    K0 = zhang_K(Hs); K0[0, 1] = 0.0
    P0 = [pose_from_H(K0, Hm) for Hm in Hs]
    rec = []
    K, d, ps, hist = refine(K0, (0.0, 0.0), P0, obs, record=rec)
    me0, mx0 = map_error(K0, ())
    me, mx = map_error(K, d)
    fmt = lambda K_: f"fx {K_[0, 0]:7.2f}  fy {K_[1, 1]:7.2f}  cx {K_[0, 2]:6.2f}  cy {K_[1, 2]:6.2f}"
    print(f"   true                    {fmt(K_TRUE)}   k1 {DIST_TRUE[0]:+.3f}  k2 {DIST_TRUE[1]:+.3f}")
    print(f"   closed form (pinhole)   {fmt(K0)}   reprojection {rms(K0, (), P0, obs):5.2f} px   map error {me0:5.2f} px RMS, {mx0:5.1f} max")
    print(f"   refined with k1, k2     {fmt(K)}   k1 {d[0]:+.3f}  k2 {d[1]:+.3f}")
    print(f"                           reprojection {hist[-1]:.3f} px after {len(hist) - 1} iterations   map error {me:.3f} px RMS, {mx:.3f} max")
    print(f"   reprojection RMS by iteration: {' '.join(f'{h:.3g}' for h in hist[:8])} ...")
    print(f"   noise of {SIGMA} px on each axis is a distance of {SIGMA * math.sqrt(2):.3f} px: the fit leaves exactly the noise")
    out.update(act2=(K0, K, d, hist, me0, me, mx), anim=(views, obs, rec, hist))

    # ---------------------------------------------------------------- act 3
    print("\n3. how many views (25 trials each; tilted up to 40 deg, all over the image)")
    print("   views   failed   median |fx error|   median |cx error|   median map error (RMS over the image)")
    a3 = []
    for n in (2, 3, 5, 10, 20):
        ef, ec, em, fail = [], [], [], 0
        for _ in range(25):
            ob = observe(rng, make_views(rng, n))
            c = calibrate(ob)
            if c is None:
                fail += 1
                continue
            _, Kc, dc, _, _ = c
            ef.append(abs(Kc[0, 0] - K_TRUE[0, 0])); ec.append(abs(Kc[0, 2] - K_TRUE[0, 2])); em.append(map_error(Kc, dc)[0])
        a3.append((n, fail, np.median(ef), np.median(ec), np.median(em)))
        print(f"   {n:4d}     {fail:3d}        {np.median(ef):7.2f} px          {np.median(ec):7.2f} px           {np.median(em):7.3f} px")
    print("   each view gives two constraints on K; two views (with zero skew) is the bare minimum, and fragile")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    print("\n4. tilt: 10 views each, the boards tilted by at most ... (25 trials)")
    print("   tilt    closed form failed   median |fx error| closed form   after refinement   map error")
    a4 = []
    for tilt in (0.0, 5.0, 15.0, 30.0, 45.0):
        f0, ef0, ef, em = 0, [], [], []
        for _ in range(25):
            ob = observe(rng, make_views(rng, 10, tilt_deg=tilt))
            c = calibrate(ob)
            if c is None:
                f0 += 1
                continue
            K0c, Kc, dc, _, _ = c
            ef0.append(abs(K0c[0, 0] - K_TRUE[0, 0])); ef.append(abs(Kc[0, 0] - K_TRUE[0, 0])); em.append(map_error(Kc, dc)[0])
        med = lambda v: np.median(v) if v else float("nan")
        a4.append((tilt, f0, med(ef0), med(ef), med(em)))
        print(f"   {tilt:4.0f}°         {f0:3d}                 {med(ef0):9.1f} px             {med(ef):9.2f} px      {med(em):7.3f} px")
    print("   a board facing the camera squarely, moved closer, looks exactly like the same board seen through a longer")
    print("   lens: only foreshortening, the tilt, separates focal length from distance")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print("\n5. the distortion model, and where the board was (12 views; error over the whole image, 25 trials)")
    print("   views                      model            reprojection   map error RMS   map error max (corners)")
    a5 = {}
    for where, region, z in (("all over the image", (0.0, 1.0), (0.35, 0.65)), ("only near the centre", (0.38, 0.62), (0.55, 0.8))):
        for nd, mname in ((0, "pinhole"), (1, "k1"), (2, "k1, k2"), (3, "k1, k2, k3")):
            rr, em, emx = [], [], []
            rs = np.random.default_rng(1000 + args.seed)
            for _ in range(25):
                ob = observe(rs, make_views(rs, 12, region=region, z=z))
                c = calibrate(ob, nd)
                if c is None:
                    continue
                _, Kc, dc, _, h = c
                rr.append(h[-1]); e = map_error(Kc, dc); em.append(e[0]); emx.append(e[1])
            a5[(where, mname)] = (np.median(rr), np.median(em), np.median(emx))
            print(f"   {where:24s}   {mname:12s}     {np.median(rr):6.3f} px      {np.median(em):7.3f} px       {np.median(emx):7.2f} px")
    print("   too simple a model leaves a pattern in the residuals that the reprojection error shows. Views only near the")
    print("   centre fit just as well, but say nothing about the corners: the model is extrapolated there, and k3 makes it")
    print("   worse. The reprojection error can't warn you: it is measured where the board was")
    out["act5"] = a5

    # ---------------------------------------------------------------- act 6
    print("\n6. corner noise (12 views, 25 trials)")
    print("   noise per axis   reprojection RMS   ratio to noise   median |fx error|   map error")
    a6 = []
    for s in (0.1, 0.3, 1.0):
        rr, ef, em = [], [], []
        for _ in range(25):
            ob = observe(rng, make_views(rng, 12), sigma=s)
            c = calibrate(ob)
            _, Kc, dc, _, h = c
            rr.append(h[-1]); ef.append(abs(Kc[0, 0] - K_TRUE[0, 0])); em.append(map_error(Kc, dc)[0])
        a6.append((s, np.median(rr), np.median(rr) / s, np.median(ef), np.median(em)))
        print(f"      {s:4.1f} px          {np.median(rr):6.3f} px           {np.median(rr) / s:5.2f}          {np.median(ef):6.2f} px       {np.median(em):6.3f} px")
    print("   the reprojection error measures the noise (about sqrt(2) x sigma, a little less because the fit absorbs some):")
    print("   a good calibration has it near the detector's noise. It is not the error of the calibration itself")
    out["act6"] = a6

    # ---------------------------------------------------------------- act 7
    print("\n7. what calibration buys: measuring between two boards, one in the centre of the image, one near a corner")
    boards7 = [(rodrigues([0.1, 0.0, 0.0]), np.array([0.0, 0.0, 0.6])), (rodrigues([-0.25, 0.35, 0.1]), np.array([0.19, 0.13, 0.58]))]
    o7 = observe(rng, boards7)
    sep_true = np.linalg.norm(boards7[1][1] - boards7[0][1])
    ang_true = math.degrees(np.linalg.norm(rodrigues_log(boards7[0][0].T @ boards7[1][0])))
    print(f"   true: centres {sep_true * 1000:.1f} mm apart, the boards turned {ang_true:.2f} deg from each other")
    nominal = (np.array([[500.0, 0, (W - 1) / 2], [0, 500.0, (H - 1) / 2], [0, 0, 1]]), ())
    a7 = []
    for name, (Kc, dc) in (("nominal: f from the datasheet, centred, no distortion", nominal),
                           ("closed form only (act 2)", (out["act2"][0], ())), ("fully calibrated (act 2)", (out["act2"][1], out["act2"][2]))):
        est = []
        for ob in o7:
            und = undistort((ob - Kc[:2, 2]) @ np.linalg.inv(Kc[:2, :2]).T, dc) @ Kc[:2, :2].T + Kc[:2, 2]
            Rh, th = pose_from_H(Kc, homography_dlt(BOARD, und))
            est.append(refine(Kc, dc, [(Rh, th)], [ob], fix_intrinsics=True)[2][0])
        sep = np.linalg.norm(est[1][1] - est[0][1])
        ang = math.degrees(np.linalg.norm(rodrigues_log(est[0][0].T @ est[1][0])))
        a7.append((name, abs(sep - sep_true) * 1000, abs(ang - ang_true)))
        print(f"   {name:56s} separation off by {abs(sep - sep_true) * 1000:5.1f} mm; relative angle by {abs(ang - ang_true):4.2f} deg")
    print("   (both are independent of how the camera frame is oriented, which the views'"
          " poses absorb)")
    out["act7"] = a7
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if head:
        a1 = out["act1"]
        assert a1["not normalized, the rig measured in mm"][2] > 100 * a1["normalized, pinhole lens"][2]
        assert a1["normalized, the real (distorting) lens"][1] > 4 * a1["normalized, pinhole lens"][1]
        K0, K, d, hist, me0, me, mx = out["act2"]
        assert all(b <= a + 1e-12 for a, b in zip(hist, hist[1:])) and hist[0] > 1
        assert 1.2 * SIGMA < hist[-1] < 1.5 * SIGMA and abs(K[0, 0] - 520) < 2.5 and me < 1.0 < 5 < me0
        a3 = out["act3"]
        assert a3[-1][4] < a3[1][4] and a3[-1][2] < a3[1][2]
        a4 = out["act4"]
        assert (a4[0][1] > 0 or a4[0][2] > 20) and a4[3][3] < 3
        a5 = out["act5"]
        assert a5[("all over the image", "pinhole")][0] > 3 * a5[("all over the image", "k1, k2")][0]
        assert a5[("only near the centre", "k1, k2, k3")][2] > 3 * a5[("all over the image", "k1, k2, k3")][2]
        assert all(1.15 < r < 1.5 for _, _, r, _, _ in out["act6"])
        a7 = out["act7"]
        assert a7[2][1] < 0.3 * a7[0][1] and a7[2][1] < a7[1][1] and a7[2][2] < a7[0][2]
        print("\nheadless checks passed")
        return 0
    animate(out, args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    views, obs, rec, hist = d["anim"]
    fig = plt.figure(figsize=(13.5, 4.9))
    fig.suptitle("Lesson 12.2: camera calibration", fontsize=12, fontweight="bold")
    ax3 = fig.add_axes([0.0, 0.04, 0.3, 0.8], projection="3d")
    axi = fig.add_axes([0.33, 0.1, 0.36, 0.72])
    axh = fig.add_axes([0.76, 0.14, 0.22, 0.66])
    cols = plt.cm.tab20(np.linspace(0, 1, len(views)))

    # panel 1: the views in the camera's frame
    ax3.set_title("the 12 board poses, seen from beside\nthe camera (at the origin, looking along z)")
    for (R, t), c in zip(views, cols):
        corners = np.array([[-0.135, -0.09], [0.135, -0.09], [0.135, 0.09], [-0.135, 0.09], [-0.135, -0.09]])
        P = np.column_stack([corners, np.zeros(5)]) @ R.T + t
        ax3.plot(P[:, 0], P[:, 2], -P[:, 1], color=c, lw=1.5)
    ax3.plot([0], [0], [0], "o", color="#d1242f")
    ax3.set_xlim(-0.3, 0.3); ax3.set_ylim(0, 0.7); ax3.set_zlim(-0.25, 0.25)
    ax3.set_box_aspect((6, 7, 5)); ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])

    # panel 2: every view's residuals, magnified
    axi.set_xlim(0, W); axi.set_ylim(H, 0); axi.set_aspect("equal"); axi.set_xticks([]); axi.set_yticks([])
    for o, c in zip(obs, cols):
        axi.plot(o[:, 0], o[:, 1], ".", color=c, ms=2)
    quiv = axi.quiver(np.vstack(obs)[:, 0], np.vstack(obs)[:, 1], np.zeros(len(BOARD) * len(obs)), np.zeros(len(BOARD) * len(obs)),
                      angles="xy", scale_units="xy", scale=1, width=0.0025, color="#d1242f")
    ti = axi.set_title("")

    # panel 3: the reprojection error by iteration
    axh.semilogy(range(len(hist)), hist, "-o", color="#2457d6", ms=3)
    axh.axhline(SIGMA * math.sqrt(2), ls="--", color="#9aa2ad", lw=1)
    axh.text(len(hist) - 1, SIGMA * math.sqrt(2) * 1.15, "noise", ha="right", color="#6e7781")
    mark, = axh.plot([], [], "o", color="#d1242f", ms=8)
    axh.set_xlabel("Levenberg-Marquardt iteration"); axh.set_ylabel("reprojection RMS (px)")
    axh.set_yticks([0.3, 0.5, 1, 2, 3]); axh.set_yticklabels(["0.3", "0.5", "1", "2", "3"]); axh.minorticks_off()
    axh.set_title("reprojection error")

    n = len(rec)
    frames = n * 12

    def update(f):
        k = min(n - 1, f // 12)
        Kc, dc, ps = rec[k]
        pred = np.vstack([project_board(Kc, dc, R, t) for R, t in ps])
        mag = 2 if hist[k] > 2.5 else 5 if hist[k] > 1 else 10
        e = (pred - np.vstack(obs)) * mag
        quiv.set_UVC(e[:, 0], e[:, 1])
        ti.set_text(f"every view's corners, and the residuals x{mag} (red)\niteration {k}: reprojection RMS {hist[k]:.3f} px")
        mark.set_data([k], [hist[k]])
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=80, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=12))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the views and the noise")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
