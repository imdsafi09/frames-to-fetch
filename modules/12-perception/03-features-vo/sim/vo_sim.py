"""Lesson 12.3 simulation: features, matching and visual odometry.

Six acts, printed as tables, then an animation of a robot's camera tracking its own motion around a room.

  1. Harris corners on a rendered image: corners, edges and flat regions by the structure tensor's eigenvalues;
     how repeatable the detections are under a shift, a rotation, noise and a change of scale.
  2. Matching image patches between two views: nearest neighbour, Lowe's ratio test, mutual consistency.
  3. Two views of a room: the eight-point algorithm on all the matches, against RANSAC, as the outliers grow.
  4. The four poses hidden in E, and which one puts the points in front; how the baseline limits the translation.
  5. Scale: the same images from a world twice as big.
  6. Visual odometry around a room: chaining frame-to-frame poses, with the scale from the true step length, from
     wheel odometry, or from the images alone.

Run:
    python vo_sim.py               # tables, then the animation
    python vo_sim.py --headless    # tables and checks only
    python vo_sim.py --save vo.gif
    python vo_sim.py --seed 2

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

# ==========================================================================
# The lesson's functions (the same as solutions.py)


def rodrigues(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def correlate_separable(img, kx, ky):
    rx, ry = len(kx) // 2, len(ky) // 2
    p = np.pad(img, ((ry, ry), (0, 0)), mode="edge")
    out = sum(ky[i] * p[i:i + img.shape[0], :] for i in range(len(ky)))
    p = np.pad(out, ((0, 0), (rx, rx)), mode="edge")
    return sum(kx[j] * p[:, j:j + img.shape[1]] for j in range(len(kx)))


def gaussian_kernel(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    return g / g.sum()


def image_gradients(img):
    d = np.array([-1.0, 0.0, 1.0]) / 2
    s = np.array([1.0, 2.0, 1.0]) / 4
    return correlate_separable(img, d, s), correlate_separable(img, s, d)


def structure_tensor(Ix, Iy, sigma=1.5):
    g = gaussian_kernel(sigma)
    return correlate_separable(Ix * Ix, g, g), correlate_separable(Ix * Iy, g, g), correlate_separable(Iy * Iy, g, g)


def harris_response(img, sigma=1.5, k=0.05):
    Sxx, Sxy, Syy = structure_tensor(*image_gradients(img), sigma)
    return Sxx * Syy - Sxy ** 2 - k * (Sxx + Syy) ** 2


def detect_corners(R, n_max=200, radius=3, rel_threshold=0.01):
    h, w = R.shape
    thr = rel_threshold * R.max()
    p = np.pad(R, radius, mode="constant", constant_values=-np.inf)
    mx = np.full_like(R, -np.inf)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            mx = np.maximum(mx, p[dy:dy + h, dx:dx + w])
    ok = (R >= mx) & (R > thr)
    ok[:radius, :] = ok[-radius:, :] = False
    ok[:, :radius] = ok[:, -radius:] = False
    ys, xs = np.nonzero(ok)
    order = np.argsort(-R[ys, xs])[:n_max]
    return np.column_stack([xs[order], ys[order]])


def match_descriptors(D1, D2, ratio=0.8, mutual=True):
    d = np.sqrt(np.maximum((D1 ** 2).sum(1)[:, None] + (D2 ** 2).sum(1)[None, :] - 2 * D1 @ D2.T, 0))
    nn = np.argmin(d, 1)
    out = []
    for i, j in enumerate(nn):
        if ratio < 1 and d.shape[1] > 1 and d[i, j] >= ratio * np.partition(d[i], 1)[1]:
            continue
        if mutual and np.argmin(d[:, j]) != i:
            continue
        out.append((i, j))
    return np.array(out, int).reshape(-1, 2)


def eight_point(x1, x2):
    def norm(x):
        c = x.mean(0)
        s = np.sqrt(2) / np.linalg.norm(x - c, axis=1).mean()
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    T1, T2 = norm(x1), norm(x2)
    h1 = np.column_stack([x1, np.ones(len(x1))]) @ T1.T
    h2 = np.column_stack([x2, np.ones(len(x2))]) @ T2.T
    A = np.einsum("ni,nj->nij", h2, h1).reshape(len(x1), 9)
    E = T2.T @ np.linalg.svd(A)[2][-1].reshape(3, 3) @ T1
    U, S, Vt = np.linalg.svd(E)
    E = U @ np.diag([S[0], S[1], 0.0]) @ Vt
    return E * np.sqrt(2) / np.linalg.norm(E)


def sampson_distance(E, x1, x2):
    h1 = np.column_stack([x1, np.ones(len(x1))])
    h2 = np.column_stack([x2, np.ones(len(x2))])
    Ex1, Etx2 = h1 @ E.T, h2 @ E
    num = (h2 * Ex1).sum(1)
    return np.abs(num) / np.sqrt(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2)


def ransac_iterations(w, s, confidence=0.99):
    p = w ** s
    if p >= 1:
        return 1
    if p <= 0:
        return 10 ** 9
    return max(1, int(np.ceil(np.log(1 - confidence) / np.log(1 - p))))


def ransac_essential(x1, x2, threshold, iters, rng):
    n = len(x1)
    best = np.zeros(n, bool)
    for _ in range(iters):
        idx = rng.choice(n, 8, replace=False)
        inl = sampson_distance(eight_point(x1[idx], x2[idx]), x1, x2) < threshold
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 8:
        return None, best
    for _ in range(3):                                   # refit to the inliers and recount, a few times
        E = eight_point(x1[best], x2[best])
        best = sampson_distance(E, x1, x2) < threshold
    return E, best


def decompose_essential(E):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    t = U[:, 2]
    return [(U @ W @ Vt, t), (U @ W @ Vt, -t), (U @ W.T @ Vt, t), (U @ W.T @ Vt, -t)]


def triangulate(R, t, x1, x2):
    """Vectorized linear triangulation: points in camera 1's frame."""
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, np.reshape(t, (3, 1))])
    A = np.stack([x1[:, :1] * P1[2] - P1[0], x1[:, 1:] * P1[2] - P1[1],
                  x2[:, :1] * P2[2] - P2[0], x2[:, 1:] * P2[2] - P2[1]], axis=1)
    X = np.linalg.svd(A)[2][:, -1]
    return X[:, :3] / X[:, 3:]


def recover_pose(E, x1, x2):
    best = None
    for R, t in decompose_essential(E):
        X1 = triangulate(R, t, x1, x2)
        X2 = X1 @ R.T + t
        n = int(((X1[:, 2] > 0) & (X2[:, 2] > 0)).sum())
        if best is None or n > best[2]:
            best = (R, t, n)
    return best


def sampson_signed(E, x1, x2):
    h1 = np.column_stack([x1, np.ones(len(x1))])
    h2 = np.column_stack([x2, np.ones(len(x2))])
    Ex1, Etx2 = h1 @ E.T, h2 @ E
    return (h2 * Ex1).sum(1) / np.sqrt(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2)


def refine_pose(R, t, x1, x2, iters=30, robust=0.5 / 400):
    """Gauss-Newton on the inliers' Sampson distances over the 5 degrees of freedom of (R, unit t): a small rotation
    vector applied to R, and a step in the plane perpendicular to t. The linear eight-point estimate minimizes an
    algebraic error; this minimizes (to first order) the distances in the image, as calibration did in Lesson 12.2.

    robust: the scale c of a Cauchy loss, log(1 + (r / c)^2), in normalized units (None for plain least squares).
    It is applied by reweighting (each residual scaled by sqrt(w), w = 1 / (1 + (r / c)^2), from the start of each
    iteration): a wrong match that slipped past RANSAC's threshold then pulls far less than a good one."""
    t = t / np.linalg.norm(t)
    lam = 1e-3
    for _ in range(iters):
        B = np.linalg.svd(t.reshape(1, 3))[2][1:].T

        def res(p):
            tn = t + B @ p[3:]
            return sampson_signed(skew(tn / np.linalg.norm(tn)) @ rodrigues(p[:3]) @ R, x1, x2)
        r = res(np.zeros(5))
        sw = np.ones_like(r) if robust is None else 1 / np.sqrt(1 + (r / robust) ** 2)
        r = r * sw
        J = np.column_stack([(res(1e-7 * np.eye(5)[j]) * sw - r) / 1e-7 for j in range(5)])
        A, g, c0 = J.T @ J, J.T @ r, r @ r
        while lam < 1e8:                                   # Levenberg-Marquardt, as in Lesson 12.2
            d = np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-18 * np.eye(5), -g)
            if ((res(d) * sw) ** 2).sum() < c0:
                lam = max(lam / 10, 1e-9)
                break
            lam *= 10
        else:
            break
        R = rodrigues(d[:3]) @ R
        t = t + B @ d[3:]
        t = t / np.linalg.norm(t)
        if np.linalg.norm(d) < 1e-10:
            break
    return R, t


def chain_poses(rel, scales):
    Rw, c = np.eye(3), np.zeros(3)
    out = [(Rw, c)]
    for (R, t), s in zip(rel, scales):
        c = c + Rw @ (-R.T @ (np.asarray(t) * s))
        Rw = Rw @ R.T
        out.append((Rw, c))
    return out


def angle_deg(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def vec_angle_deg(a, b):
    return math.degrees(math.acos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))


# ==========================================================================
# A rendered scene (acts 1-2): shapes in a 320 x 240 plane, rendered under a similarity transform

IMW, IMH = 320, 240


def _convex(px, py, verts):
    v = np.asarray(verts, float)
    inside = np.ones_like(px, bool)
    for i in range(len(v)):
        a, b = v[i], v[(i + 1) % len(v)]
        inside &= (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0
    return inside


def _square(cx, cy, side, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    h = side / 2
    return [(cx + c * x - s * y, cy + s * x + c * y) for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))]


_rs = np.random.default_rng(7)
CLUTTER = [(_square(_rs.uniform(10, IMW - 10), _rs.uniform(10, IMH - 10), _rs.uniform(7, 18), _rs.uniform(0, 90)),
            _rs.uniform(0.05, 0.95)) for _ in range(40)]


def scene_intensity(px, py):
    """The scene, as a function of continuous plane coordinates (arrays)."""
    v = 0.25 + 0.1 * px / IMW
    for sq, val in CLUTTER:
        v = np.where(_convex(px, py, sq), val, v)
    v = np.where(_convex(px, py, [(20, 20), (90, 20), (90, 80), (20, 80)]), 0.9, v)
    v = np.where(_convex(px, py, _square(160, 58, 50, 20)), 0.6, v)
    v = np.where(_convex(px, py, [(230, 28), (300, 92), (222, 104)]), 0.8, v)
    v = np.where((px - 60) ** 2 + (py - 170) ** 2 < 35 ** 2, 0.75, v)
    chk = (px >= 120) & (px < 200) & (py >= 128) & (py < 192)
    v = np.where(chk, np.where(((np.floor((px - 120) / 16) + np.floor((py - 128) / 16)) % 2) == 0, 0.1, 0.9), v)
    v = np.where(_convex(px, py, [(240, 136), (306, 136), (306, 218), (240, 218)]), 0.4, v)
    v = np.where(_convex(px, py, [(256, 158), (292, 158), (292, 198), (256, 198)]), 0.95, v)
    return v


def similarity(deg=0.0, scale=1.0, shift=(0.0, 0.0)):
    """A 2 x 3 map from scene coordinates to pixels: rotation and scale about the image centre, then a shift."""
    a = math.radians(deg)
    A = scale * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.array([IMW / 2, IMH / 2])
    return np.column_stack([A, c - A @ c + np.asarray(shift)])


def render(M, rng=None, noise=0.0, ss=3):
    """The image (IMH, IMW) of the scene through the similarity M, supersampled ss x ss, plus Gaussian noise."""
    A, b = M[:, :2], M[:, 2]
    Ai = np.linalg.inv(A)
    off = (np.arange(ss) + 0.5) / ss - 0.5
    ys, xs = np.mgrid[0:IMH, 0:IMW].astype(float)
    acc = np.zeros((IMH, IMW))
    for oy in off:
        for ox in off:
            q = np.stack([xs + ox - b[0], ys + oy - b[1]])
            p = np.tensordot(Ai, q, 1)
            acc += scene_intensity(p[0], p[1])
    img = acc / ss ** 2
    if noise > 0:
        img = img + rng.normal(0, noise, img.shape)
    return img


def apply(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


def patches(img, pts, r=5):
    """Normalized (zero mean, unit norm) (2r+1)^2 patches around integer pixels: Euclidean distance ~ NCC."""
    p = np.pad(img, r, mode="edge")
    D = np.array([p[y:y + 2 * r + 1, x:x + 2 * r + 1].ravel() for x, y in pts])
    D = D - D.mean(1, keepdims=True)
    return D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)


# ==========================================================================
# The room (acts 3-6): textured walls, a robot with a forward camera

F_PX, CX, CY, W_IMG, H_IMG = 400.0, 319.5, 239.5, 640, 480
CAM_H = 0.4
ROOM = (-9.0, 9.0, -6.0, 6.0)          # x0, x1, y0, y1 (m)


def make_landmarks(rng, n=2600, n_furniture=900):
    """Points on the four walls (0-2.5 m high), some on the floor, and furniture: points scattered through boxes
    inside the loop the robot drives and between it and the walls. Without the furniture, nearly everything the
    camera sees lies on one wall: a plane, for which the essential matrix is degenerate."""
    x0, x1, y0, y1 = ROOM
    per = 2 * (x1 - x0) + 2 * (y1 - y0)
    s = rng.uniform(0, per, int(n * 0.85))
    z = rng.uniform(0.0, 2.5, len(s))
    P = []
    for si, zi in zip(s, z):
        if si < x1 - x0:
            P.append((x0 + si, y0, zi))
        elif si < (x1 - x0) + (y1 - y0):
            P.append((x1, y0 + si - (x1 - x0), zi))
        elif si < 2 * (x1 - x0) + (y1 - y0):
            P.append((x1 - (si - (x1 - x0) - (y1 - y0)), y1, zi))
        else:
            P.append((x0, y1 - (si - 2 * (x1 - x0) - (y1 - y0)), zi))
    nf = n - len(P)
    P += [(rng.uniform(x0, x1), rng.uniform(y0, y1), 0.0) for _ in range(nf)]
    boxes = [(-3.0, 3.0, -1.2, 1.2, 1.5), (-8.5, -6.8, -5.5, 5.5, 2.0), (6.8, 8.5, -5.5, 5.5, 2.0),
             (-6.5, 6.5, 4.6, 5.6, 1.8), (-6.5, 6.5, -5.6, -4.6, 1.8)]
    vol = np.array([(b[1] - b[0]) * (b[3] - b[2]) for b in boxes])
    pick = rng.choice(len(boxes), n_furniture, p=vol / vol.sum())
    for i in pick:
        bx0, bx1, by0, by1, h = boxes[i]
        P.append((rng.uniform(bx0, bx1), rng.uniform(by0, by1), rng.uniform(0.05, h)))
    return np.array(P)


def cam_pose(x, y, th):
    """Camera orientation R_wc (columns: its x right, y down, z forward in the world) and centre."""
    z = np.array([math.cos(th), math.sin(th), 0.0])
    xr = np.array([math.sin(th), -math.cos(th), 0.0])
    return np.column_stack([xr, [0.0, 0.0, -1.0], z]), np.array([x, y, CAM_H])


def view(L, pose, rng, noise_px=0.5, max_range=12.0):
    """Normalized coordinates (with pixel noise) of the visible landmarks, and their indices."""
    Rwc, C = pose
    Xc = (L - C) @ Rwc
    ok = (Xc[:, 2] > 0.3) & (np.linalg.norm(Xc, axis=1) < max_range)
    x = Xc[:, :2] / np.where(ok, Xc[:, 2], 1)[:, None]
    u = x * F_PX + [CX, CY]
    ok &= (u[:, 0] >= 0) & (u[:, 0] < W_IMG) & (u[:, 1] >= 0) & (u[:, 1] < H_IMG)
    idx = np.nonzero(ok)[0]
    xn = x[idx] + rng.normal(0, noise_px / F_PX, (len(idx), 2))
    return xn, idx


def correspond(L, pa, pb, rng, outlier_frac=0.0, noise_px=0.5):
    """Matched normalized coordinates between two poses: the landmarks seen in both, with a fraction of the
    matches replaced by wrong ones (a random point of the second image). Returns x1, x2, truth (bool), ids."""
    xa, ia = view(L, pa, rng, noise_px)
    xb, ib = view(L, pb, rng, noise_px)
    common, ja, jb = np.intersect1d(ia, ib, return_indices=True)
    x1, x2 = xa[ja], xb[jb].copy()
    good = np.ones(len(common), bool)
    nbad = int(round(outlier_frac * len(common)))
    if nbad:
        bad = rng.choice(len(common), nbad, replace=False)
        x2[bad] = (rng.uniform([0, 0], [W_IMG, H_IMG], (nbad, 2)) - [CX, CY]) / F_PX
        good[bad] = False
    return x1, x2, good, common


def relative(pa, pb):
    """(R, t) mapping camera a's frame to camera b's."""
    Ra, Ca = pa
    Rb, Cb = pb
    return Rb.T @ Ra, Rb.T @ (Ca - Cb)


def loop_path(step=0.25):
    """A rounded rectangle, 10 m x 6 m, radius 1.5 m, driven anticlockwise: (x, y, heading) every `step` m."""
    a, b, r = 5.0, 3.0, 1.5
    segs = []
    pts = []
    # straight and arc pieces, starting at the bottom middle heading +x
    pieces = [("L", 2 * (a - r) / 2, 0.0), ("A", r, 0.0), ("L", 2 * (b - r), math.pi / 2), ("A", r, math.pi / 2),
              ("L", 2 * (a - r), math.pi), ("A", r, math.pi), ("L", 2 * (b - r), 1.5 * math.pi), ("A", r, 1.5 * math.pi),
              ("L", (a - r), 0.0)]
    x, y, th = 0.0, -b, 0.0
    s_total = 0.0
    for kind, size, h0 in pieces:
        length = size if kind == "L" else r * math.pi / 2
        segs.append((kind, length, h0, x, y))
        if kind == "L":
            x += length * math.cos(h0)
            y += length * math.sin(h0)
        else:
            cx_, cy_ = x - r * math.sin(h0), y + r * math.cos(h0)
            x, y = cx_ + r * math.sin(h0 + math.pi / 2), cy_ - r * math.cos(h0 + math.pi / 2)
        s_total += length
    n = int(round(s_total / step))
    for k in range(n + 1):
        s = k * s_total / n
        for kind, length, h0, x0, y0 in segs:
            if s <= length + 1e-9:
                if kind == "L":
                    pts.append((x0 + s * math.cos(h0), y0 + s * math.sin(h0), h0))
                else:
                    cx_, cy_ = x0 - r * math.sin(h0), y0 + r * math.cos(h0)
                    ph = h0 + s / r
                    pts.append((cx_ + r * math.sin(ph), cy_ - r * math.cos(ph), ph))
                break
            s -= length
    return np.array(pts), s_total


def run_vo(L, path, rng, scale_mode, outlier_frac=0.2, noise_px=0.5, thr_px=1.5, iters=200, odo=(0.03, 0.01)):
    """Frame-to-frame monocular VO along `path`. scale_mode: 'true', 'wheel' or 'images'.

    Returns the estimated (x, y, heading) of each frame, per-step info, and the per-frame matches for the animation."""
    poses = [cam_pose(*p) for p in path]
    rel, scales, info, frames = [], [], [], []
    prev = None                                    # (ids, depths in frame k) from the previous pair, at the chosen scale
    motion = (np.eye(3), np.array([0.0, 0.0, -1.0]))  # the motion model: straight ahead to start with
    thr = thr_px / F_PX
    for k in range(len(poses) - 1):
        x1, x2, good, ids = correspond(L, poses[k], poses[k + 1], rng, outlier_frac, noise_px)
        E, inl = ransac_essential(x1, x2, thr, iters, rng)
        Rt, tt = relative(poses[k], poses[k + 1])
        if scale_mode == "true" and k == 0:
            pass
        true_len = np.linalg.norm(tt)
        R, t, _ = recover_pose(E, x1[inl], x2[inl])
        # refine from the eight-point estimate and from the previous step's motion (a constant-velocity motion
        # model; at the start, straight ahead), keep the better fit, then re-select the inliers and refine again
        def cauchy(Rc, tc):
            r = sampson_signed(skew(tc) @ Rc, x1[inl], x2[inl]) / (0.5 / F_PX)
            return float(np.log1p(r ** 2).sum())
        best = None
        for R0, t0 in ((R, t), motion):
            Rc, tc = refine_pose(R0, t0, x1[inl], x2[inl])
            c = cauchy(Rc, tc)
            if best is None or c < best[0]:
                best = (c, Rc, tc)
        _, R, t = best
        for _ in range(2):
            inl = sampson_distance(skew(t) @ R, x1, x2) < thr
            R, t = refine_pose(R, t, x1[inl], x2[inl])
        motion = (R, t)
        if scale_mode == "true":
            s = true_len
        elif scale_mode == "wheel":
            s = true_len * (1 + odo[1] + rng.normal(0, odo[0]))
        else:
            X1 = triangulate(R, t, x1[inl], x2[inl])        # unit-baseline depths in frame k
            if prev is None:
                s = true_len                                 # the first step's length is given
            else:
                pid, pdepth = prev
                common, ja, jb = np.intersect1d(ids[inl], pid, return_indices=True)
                d_now = np.linalg.norm(X1[ja], axis=1)
                ok = (d_now > 0) & (pdepth[jb] > 0)
                s = float(np.median(pdepth[jb][ok] / d_now[ok])) if ok.sum() >= 5 else scales[-1]
            X2 = (X1 @ R.T + t) * s                          # depths in frame k+1, at the chosen scale
            prev = (ids[inl], np.linalg.norm(X2, axis=1))
        rel.append((R, t))
        scales.append(s)
        info.append(dict(rot_err=angle_deg(R.T @ Rt), t_err=vec_angle_deg(t, tt), n=len(x1), inl=int(inl.sum()),
                         caught=int((~inl & ~good).sum()), missed=int((inl & ~good).sum()), scale_ratio=s / true_len))
        frames.append((x1, x2, inl, good))
    chain = chain_poses(rel, scales)
    R0, C0 = poses[0]
    est = []
    for Rc, c in chain:
        Rw = R0 @ Rc
        Cw = C0 + R0 @ c
        z = Rw[:, 2]
        est.append((Cw[0], Cw[1], math.atan2(z[1], z[0])))
    return np.array(est), info, frames


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 12.3: features, matching and visual odometry")

    # ---------------------------------------------------------------- act 1
    print("\n1. Harris corners on a 320 x 240 rendered image (shapes, 40 small squares, a disc, a 5 x 4 checkerboard)")
    M0 = similarity()
    img = render(M0, rng, 0.01)
    Rh = harris_response(img)
    pts = detect_corners(Rh, 400, 3, 0.01)
    print(f"   {len(pts)} corners above 1% of the strongest response, local maxima over 7 x 7 pixels")
    Ix, Iy = image_gradients(img)
    Sxx, Sxy, Syy = structure_tensor(Ix, Iy)
    print("   the structure tensor's eigenvalues at three pixels:     lambda1     lambda2      R = det - 0.05 tr^2")
    a1 = {}
    for name, (x, y) in (("a corner of the top-left rectangle", (20, 20)), ("the middle of its top edge", (55, 20)),
                         ("inside it (flat)", (55, 50))):
        S = np.array([[Sxx[y, x], Sxy[y, x]], [Sxy[y, x], Syy[y, x]]])
        l = np.linalg.eigvalsh(S)[::-1]
        a1[name] = (l[0], l[1], Rh[y, x])
        print(f"   {name:52s} {l[0]:9.5f}   {l[1]:9.5f}   {Rh[y, x]:+.2e}")
    print("   two large eigenvalues: the patch changes whichever way it moves. One: it slides along an edge unchanged")

    print("\n   repeatability: the share of corners found again, within 2 px, after transforming the image")
    print("   transform                         repeatability")
    rep = {}
    for name, M, nz in (("shifted by (7.3, 4.6) px", similarity(shift=(7.3, 4.6)), 0.01),
                        ("rotated by 30 deg", similarity(30), 0.01),
                        ("noise 0.01 -> 0.05", M0, 0.05),
                        ("out of focus (blur sigma 2 px)", M0, -2.0),
                        ("half the size (zoomed out 2x)", similarity(scale=0.5), 0.01)):
        if nz < 0:
            g = gaussian_kernel(-nz)
            img2 = correlate_separable(render(M, rng, 0.01), g, g)
        else:
            img2 = render(M, rng, nz)
        p2 = detect_corners(harris_response(img2), 400, 3, 0.01)
        mapped = apply(M, pts.astype(float))
        vis = (mapped[:, 0] > 8) & (mapped[:, 0] < IMW - 8) & (mapped[:, 1] > 8) & (mapped[:, 1] < IMH - 8)
        d = np.min(np.linalg.norm(mapped[vis][:, None, :] - p2[None, :, :], axis=2), axis=1)
        rep[name] = float((d <= 2).mean())
        print(f"   {name:32s}   {100 * rep[name]:5.1f} %  of {vis.sum()}")
    print("   the structure tensor doesn't care which way the image is turned, and its smoothing shrugs off noise. But its")
    print("   window has a fixed size: blurred, corners round off and close ones merge; zoomed out, small squares shrink")
    print("   into blobs. Scale-invariant detectors (SIFT, ORB's image pyramid) search over sizes as well as positions")
    out["act1"] = (a1, rep)

    # ---------------------------------------------------------------- act 2
    print("\n2. matching 11 x 11 patches between the image and a second view (rotated 5 deg, shifted, noisier)")
    M2 = similarity(5, 1.0, (6.0, -4.0))
    imgB = render(M2, rng, 0.02)
    pA = detect_corners(Rh, 200, 3, 0.01)
    pB = detect_corners(harris_response(imgB), 200, 3, 0.01)
    DA, DB = patches(img, pA), patches(imgB, pB)
    truthB = apply(M2, pA.astype(float))
    print("   strategy                                   matches   correct   wrong   precision")
    a2 = {}
    for name, ratio, mutual in (("nearest neighbour", 1.0, False), ("+ mutual (each other's nearest)", 1.0, True),
                                ("+ ratio test 0.8", 0.8, False), ("ratio 0.8 + mutual", 0.8, True), ("ratio 0.6 + mutual", 0.6, True)):
        m = match_descriptors(DA, DB, ratio, mutual)
        ok = np.linalg.norm(truthB[m[:, 0]] - pB[m[:, 1]], axis=1) <= 2.5
        a2[name] = (len(m), int(ok.sum()), int((~ok).sum()))
        print(f"   {name:40s} {len(m):7d}   {ok.sum():7d}   {(~ok).sum():5d}   {100 * ok.mean():6.1f} %")
        if name == "nearest neighbour":
            wrong = pA[m[~ok, 0]]
            on_chk = int(((wrong[:, 0] >= 116) & (wrong[:, 0] <= 204) & (wrong[:, 1] >= 124) & (wrong[:, 1] <= 196)).sum())
            nn_bad = (int((~ok).sum()), on_chk)
    print(f"   {nn_bad[1]} of the nearest neighbour's {nn_bad[0]} wrong matches are on the checkerboard: its corners all look")
    print("   alike, so the best match is barely better than the second, and the ratio test drops them. Others are corners")
    print("   that weren't detected in the second view at all, so their nearest neighbour is some other corner; mutual")
    print("   consistency drops most of those. A few wrong matches always survive: geometry must catch them")
    out["act2"] = a2

    # ---------------------------------------------------------------- act 3
    L = make_landmarks(rng)
    H0 = 0.3                                          # the first camera looks 17 deg left of +x, across the room
    pa = cam_pose(-3.5, -3.0, H0)

    def moved(base, fwd=0.1):
        """The second camera: moved `base` m to the left (sideways) and fwd m ahead, turned 4 deg left."""
        return cam_pose(-3.5 - base * math.sin(H0) + fwd * math.cos(H0), -3.0 + base * math.cos(H0) + fwd * math.sin(H0),
                        H0 + math.radians(4))
    pb = moved(0.5)
    Rt, tt = relative(pa, pb)
    tu = tt / np.linalg.norm(tt)
    print(f"\n3. two views across a furnished room, the second 0.5 m to the left and 0.1 m ahead, turned 4 deg; 0.5 px noise;"
          f"\n   f = {F_PX:.0f} px; RANSAC threshold 1.5 px")
    print("   outliers  matches   all matches, 8-point:      RANSAC (200 samples), 8-point:   then refined:              caught    samples needed")
    print("                       rotation err  t direction   rotation err  t direction      rotation err  t direction            (99%, 8-point)")
    a3 = []
    for of in (0.0, 0.1, 0.3, 0.5, 0.7):
        x1, x2, good, _ = correspond(L, pa, pb, rng, of)
        Ra, ta, _ = recover_pose(eight_point(x1, x2), x1, x2)
        E, inl = ransac_essential(x1, x2, 1.5 / F_PX, 200, rng)
        if E is None:
            rr = tr_ = rf = tf = float("nan")
            caught = 0.0
        else:
            Rr, trr, _ = recover_pose(E, x1[inl], x2[inl])
            rr, tr_ = angle_deg(Rr.T @ Rt), vec_angle_deg(trr, tu)
            Rf, tf_ = Rr, trr
            for _ in range(2):                             # refine, re-select the inliers, refine again
                Rf, tf_ = refine_pose(Rf, tf_, x1[inl], x2[inl])
                inl = sampson_distance(skew(tf_) @ Rf, x1, x2) < 1.5 / F_PX
            rf, tf = angle_deg(Rf.T @ Rt), vec_angle_deg(tf_, tu)
            caught = (~inl & ~good).sum() / max(1, (~good).sum())
        need = ransac_iterations(1 - of, 8)
        a3.append((of, angle_deg(Ra.T @ Rt), vec_angle_deg(ta, tu), rr, tr_, caught, need, rf, tf))
        print(f"   {100 * of:4.0f} %  {len(x1):6d}    {a3[-1][1]:7.2f} deg  {a3[-1][2]:6.2f} deg     {rr:7.3f} deg  {tr_:6.2f} deg"
              f"        {rf:7.3f} deg  {tf:6.2f} deg     {100 * caught:5.1f} %   {need:8d}")
    print("   least squares lets every wrong match pull. RANSAC fits 8 random matches, keeps the fit most matches agree")
    print("   with, and refits to those; a nonlinear refinement (distances in the image, not the eight-point's algebraic")
    print("   error) and a second look at which matches agree finish the job. With 0.5 px noise the rotation comes out")
    print("   to about 0.1 deg. The samples needed grow as w^-8: at 50 % outliers, 200 samples are not enough")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    print("\n4. the four (R, t) in E: which puts the points in front of both cameras?  (act 3, no outliers)")
    x1, x2, good, _ = correspond(L, pa, pb, rng, 0.0)
    E = eight_point(x1, x2)
    a4 = []
    for i, (R, t) in enumerate(decompose_essential(E)):
        X1 = triangulate(R, t, x1, x2)
        X2 = X1 @ R.T + t
        n = int(((X1[:, 2] > 0) & (X2[:, 2] > 0)).sum())
        a4.append((n, angle_deg(R.T @ Rt), math.degrees(math.acos(np.clip(t @ tu, -1, 1)))))
        print(f"   candidate {i + 1}: in front of both {n:4d} of {len(x1)};  rotation off by {a4[-1][1]:6.2f} deg, "
              f"t off by {a4[-1][2]:6.1f} deg")
    print("   the wrong ones are the true pose with the translation reversed, or the second camera turned 180 deg about")
    print("   the baseline: both put the points behind a camera")

    print("\n   the baseline: the same 4 deg turn, the second camera moved sideways by less and less (0.5 px noise, refined,"
          "\n   25 trials)")
    print("   baseline   median rotation error   median translation direction error")
    a4b = []
    for base in (0.5, 0.2, 0.05, 0.01, 0.0):
        er, et = [], []
        for _ in range(25):
            pbb = moved(base, 0.0)
            Rb, tb = relative(pa, pbb)
            x1, x2, _, _ = correspond(L, pa, pbb, rng, 0.0)
            R, t, _ = recover_pose(eight_point(x1, x2), x1, x2)
            R, t = refine_pose(R, t, x1, x2)
            er.append(angle_deg(R.T @ Rb))
            et.append(vec_angle_deg(t, tb) if base > 0 else float("nan"))
        a4b.append((base, float(np.median(er)), float(np.median(et)) if base > 0 else float("nan")))
        tt_s = f"{a4b[-1][2]:8.2f} deg" if base > 0 else "  undefined: no translation to find"
        print(f"   {base * 100:5.0f} cm      {a4b[-1][1]:8.3f} deg          {tt_s}")
    print("   a pure rotation has no epipolar geometry: every point's shift is explained by the turn alone, and the")
    print("   translation is noise. VO waits until the camera has moved far enough (a 'keyframe') before using a pair")
    out["act4"] = (a4, a4b)

    # ---------------------------------------------------------------- act 5
    print("\n5. scale: the same room, and the same camera motion, scaled up 2x")
    x1, x2, _, ids = correspond(L, pa, pb, np.random.default_rng(1), 0.0, 0.0)
    L2 = L * 2                                        # everything, cameras included, twice as far from the origin
    pa2 = (pa[0], pa[1] * 2)
    pb2 = (pb[0], pb[1] * 2)
    y1, y2, _, ids2 = correspond(L2, pa2, pb2, np.random.default_rng(1), 0.0, 0.0)
    common, ja, jb = np.intersect1d(ids, ids2, return_indices=True)
    diff = max(np.abs(x1[ja] - y1[jb]).max(), np.abs(x2[ja] - y2[jb]).max()) * F_PX
    print(f"   {len(common)} points seen in both worlds; their pixels differ by at most {diff:.1e} px")
    print("   images measure angles; a world twice as big, seen from twice as far, gives the same angles. So E gives")
    print("   t only as a direction. The length has to come from elsewhere: wheel odometry, an IMU, a known object or")
    print("   height above the floor, or a second camera a known distance away (stereo, Lesson 12.4)")
    out["act5"] = diff

    # ---------------------------------------------------------------- act 6
    path, length = loop_path(0.25)
    print(f"\n6. visual odometry around the room: a {length:.1f} m loop, a frame every 0.25 m ({len(path)} frames), "
          f"20 % wrong matches, 0.5 px noise")
    print("   scale from                          final position error   (of the distance)   heading error   step-length ratio at the end")
    a6 = {}
    runs = {}
    for name, mode in (("the true step length", "true"), ("wheel odometry (3 % noise, 1 % bias)", "wheel"),
                       ("the images alone", "images")):
        est, info, frames = run_vo(L, path, np.random.default_rng(args.seed + 100), mode)
        perr = float(np.hypot(*(est[-1, :2] - path[-1, :2])))
        herr = math.degrees(abs((est[-1, 2] - path[-1, 2] + math.pi) % (2 * math.pi) - math.pi))
        a6[name] = (perr, perr / length, herr, info[-1]["scale_ratio"], est, info)
        runs[mode] = (est, info, frames)
        print(f"   {name:36s} {perr:8.2f} m            {100 * perr / length:5.1f} %          {herr:6.2f} deg      "
              f"{info[-1]['scale_ratio']:6.3f}")
    inf = a6["the true step length"][5]
    print(f"   per step (true scale): rotation error {np.median([i['rot_err'] for i in inf]):.3f} deg median, "
          f"translation direction {np.median([i['t_err'] for i in inf]):.2f} deg; "
          f"{np.mean([i['inl'] for i in inf]):.0f} inliers of {np.mean([i['n'] for i in inf]):.0f} matches; "
          f"wrong matches kept: {sum(i['missed'] for i in inf)} in {len(inf)} steps")
    print("   each step's small error is chained into every later pose: VO drifts, like wheel odometry (Lesson 8.2).")
    print("   From images alone, the scale is handed from step to step through the triangulated points, and it drifts")
    print("   too. Closing the loop needs recognising the start again: SLAM (Lesson 10.4)")
    out["act6"] = a6
    out["runs"] = runs
    out["path"] = path
    out["L"] = L
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1, rep = out["act1"]
        c, e, f = (a1[k] for k in a1)
        assert c[1] > 10 * e[1] and c[2] > 0 > e[2] and abs(f[2]) < 1e-3 * c[2]
        assert rep["shifted by (7.3, 4.6) px"] > 0.85 and rep["rotated by 30 deg"] > 0.6
        assert max(rep["out of focus (blur sigma 2 px)"], rep["half the size (zoomed out 2x)"]) < 0.85 < rep["rotated by 30 deg"]
        a2 = out["act2"]
        prec = {k: v[1] / max(v[0], 1) for k, v in a2.items()}
        assert prec["ratio 0.8 + mutual"] > prec["nearest neighbour"] + 0.1
        assert a2["ratio 0.8 + mutual"][2] < a2["nearest neighbour"][2]
        a3 = out["act3"]
        assert a3[0][7] < 0.3 and a3[2][1] > 20 * a3[2][7] and a3[2][7] < 0.3 and a3[2][5] > 0.95
        assert a3[2][6] < 200 < a3[3][6]
        a4, a4b = out["act4"]
        best = max(a4, key=lambda r: r[0])
        assert best[1] < 0.5 and best[2] < 5 and sum(1 for r in a4 if r[0] > 0.9 * best[0]) == 1
        assert a4b[0][2] < a4b[2][2] < a4b[3][2] and a4b[3][2] > 10
        assert out["act5"] < 1e-6
        a6 = out["act6"]
        t_, w_, i_ = (a6[k] for k in a6)
        assert t_[1] < 0.06 and w_[1] < 0.12
        assert abs(i_[3] - 1) > 0.02 or i_[1] > t_[1]
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    path, L = out["path"], out["L"]
    est_t, _, frames = out["runs"]["true"]
    est_w = out["runs"]["wheel"][0]
    est_i = out["runs"]["images"][0]
    fig = plt.figure(figsize=(15, 5.4))
    fig.suptitle("Lesson 12.3: visual odometry", fontweight="bold")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 0.8])
    axm = fig.add_subplot(gs[0])
    axi = fig.add_subplot(gs[1])
    axe = fig.add_subplot(gs[2])

    x0, x1, y0, y1 = ROOM
    axm.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#4a525c", lw=1.5)
    wall = L[:, 2] > 0
    axm.plot(L[wall, 0], L[wall, 1], ".", color="#c9ced6", ms=1)
    axm.plot(path[:, 0], path[:, 1], "--", color="#9aa2ad", lw=1, label="true path")
    lt, = axm.plot([], [], "-", color="#2a9d6f", lw=1.8, label="VO, true step length")
    lw_, = axm.plot([], [], "-", color="#2457d6", lw=1.5, label="VO, wheel odometry scale")
    li, = axm.plot([], [], "-", color="#d9822b", lw=1.5, label="VO, images alone")
    rob, = axm.plot([], [], "o", color="#d1242f", ms=6)
    fov = axm.fill([0], [0], color="#d1242f", alpha=0.12)[0]
    axm.set_aspect("equal"); axm.set_xlim(x0 - 0.5, x1 + 0.5); axm.set_ylim(y0 - 0.5, y1 + 0.5)
    axm.set_title("the room from above"); axm.legend(loc="upper center", fontsize=7, ncol=2, bbox_to_anchor=(0.5, -0.04))
    axm.set_xticks([]); axm.set_yticks([])

    axi.set_xlim(0, W_IMG); axi.set_ylim(H_IMG, 0); axi.set_aspect("equal"); axi.set_xticks([]); axi.set_yticks([])
    seg_in = axi.plot([], [], "-", color="#2a9d6f", lw=1)[0]
    seg_out = axi.plot([], [], "x", color="#d1242f", ms=4, mew=1)[0]
    dots = axi.plot([], [], ".", color="#2a9d6f", ms=3)[0]
    ti = axi.set_title("")

    dist = np.arange(len(path)) * 0.25

    def err(e):
        return np.hypot(e[:, 0] - path[:, 0], e[:, 1] - path[:, 1])
    axe.plot(dist, err(est_t), color="#2a9d6f", lw=1, alpha=0.3)
    axe.plot(dist, err(est_w), color="#2457d6", lw=1, alpha=0.3)
    axe.plot(dist, err(est_i), color="#d9822b", lw=1, alpha=0.3)
    et, = axe.plot([], [], color="#2a9d6f", lw=2)
    ew, = axe.plot([], [], color="#2457d6", lw=2)
    ei, = axe.plot([], [], color="#d9822b", lw=2)
    axe.set_xlabel("distance driven (m)"); axe.set_ylabel("position error (m)"); axe.set_title("drift")
    axe.set_xlim(0, dist[-1])

    def segs(a, b):
        u, v = a * F_PX + [CX, CY], b * F_PX + [CX, CY]
        xs = np.column_stack([u[:, 0], v[:, 0], np.full(len(u), np.nan)]).ravel()
        ys = np.column_stack([u[:, 1], v[:, 1], np.full(len(u), np.nan)]).ravel()
        return xs, ys

    n = len(frames)

    def update(k):
        k = min(k, n - 1)
        lt.set_data(est_t[:k + 2, 0], est_t[:k + 2, 1])
        lw_.set_data(est_w[:k + 2, 0], est_w[:k + 2, 1])
        li.set_data(est_i[:k + 2, 0], est_i[:k + 2, 1])
        x, y, th = path[k + 1]
        rob.set_data([x], [y])
        h = math.atan(W_IMG / 2 / F_PX)
        fov.set_xy([[x, y], [x + 4 * math.cos(th + h), y + 4 * math.sin(th + h)], [x + 4 * math.cos(th - h), y + 4 * math.sin(th - h)]])
        x1_, x2_, inl, good = frames[k]
        seg_in.set_data(*segs(x1_[inl], x2_[inl]))
        uo = x2_[~inl] * F_PX + [CX, CY]
        seg_out.set_data(uo[:, 0], uo[:, 1])
        u = x2_[inl] * F_PX + [CX, CY]
        dots.set_data(u[:, 0], u[:, 1])
        ti.set_text(f"the camera's view, frame {k + 1}\n{inl.sum()} tracks kept (green), {(~inl).sum()} rejected (red x)")
        et.set_data(dist[:k + 2], err(est_t)[:k + 2])
        ew.set_data(dist[:k + 2], err(est_w)[:k + 2])
        ei.set_data(dist[:k + 2], err(est_i)[:k + 2])
        return []

    anim = FuncAnimation(fig, update, frames=n, interval=90, blit=False, repeat=not args.save)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, writer="pillow", fps=12)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. vo.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
