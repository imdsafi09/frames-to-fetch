"""Lesson 12.4 simulation: depth sensing and point clouds.

One room, ray-traced: a textured floor and back wall, a blank poster on the wall, two boxes and a ball. Seven
acts, printed as tables, then an animation.

  1. Stereo geometry: depth from disparity, and how its error grows with distance and shrinks with baseline.
  2. Block matching on a rendered stereo pair: window size, blank surfaces, depth edges, the left-right check.
  3. Time of flight: the phase of modulated light, the wrap-around, and two frequencies.
  4. A depth camera's image as a point cloud; voxel downsampling.
  5. Surface normals from neighbours: how many neighbours, and how much noise.
  6. Segmentation: RANSAC planes for the floor and the wall, then Euclidean clusters for the objects.
  7. Point-to-plane ICP in 3D between two depth images, and what a bare floor can't tell it.

Run:
    python depth_sim.py               # tables, then the animation
    python depth_sim.py --headless    # tables and checks only
    python depth_sim.py --save depth.gif
    python depth_sim.py --seed 2

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

C_LIGHT = 299_792_458.0

# ==========================================================================
# The lesson's functions (the same as solutions.py)


def box_filter(img, w):
    r = w // 2
    p = np.pad(img, ((r, r), (r, r)) + ((0, 0),) * (img.ndim - 2), mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)) + ((0, 0),) * (img.ndim - 2))
    H, W = img.shape[:2]
    return (c[w:w + H, w:w + W] - c[:H, w:w + W] - c[w:w + H, :W] + c[:H, :W]) / (w * w)


def pairwise_sq_dist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def knn(P, Q, k, chunk=800):
    """Indices (len(P), k) of the k nearest Q points to each P point, and their squared distances, in chunks of rows
    so the distance matrix never has to fit in memory at once (the exercises compute it whole)."""
    idx = np.empty((len(P), k), int)
    d2 = np.empty((len(P), k))
    for s in range(0, len(P), chunk):
        D = pairwise_sq_dist(P[s:s + chunk], Q)
        j = np.argpartition(D, k - 1, axis=1)[:, :k] if k < D.shape[1] else np.argsort(D, axis=1)
        dj = np.take_along_axis(D, j, 1)
        o = np.argsort(dj, 1)
        idx[s:s + chunk] = np.take_along_axis(j, o, 1)
        d2[s:s + chunk] = np.take_along_axis(dj, o, 1)
    return idx, d2


def rodrigues(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def disparity_to_depth(d, f, B):
    d = np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, f * B / np.where(d > 0, d, 1.0), np.nan)


def depth_std(Z, f, B, sigma_d):
    return np.asarray(Z, float) ** 2 * sigma_d / (f * B)


def block_match(left, right, max_disp, window=7):
    H, W = left.shape
    cost = np.empty((H, W, max_disp + 1))
    for d in range(max_disp + 1):
        shifted = np.empty_like(right)
        shifted[:, d:] = right[:, :W - d]
        shifted[:, :d] = right[:, :1]
        cost[:, :, d] = box_filter(np.abs(left - shifted), window)
    return np.argmin(cost, axis=2), cost


def subpixel_disparity(cost, disp):
    H, W, D = cost.shape
    d = np.asarray(disp, int)
    out = d.astype(float)
    ok = (d > 0) & (d < D - 1)
    v, u = np.nonzero(ok)
    cm, c0, cp = cost[v, u, d[ok] - 1], cost[v, u, d[ok]], cost[v, u, d[ok] + 1]
    den = cm - 2 * c0 + cp
    off = np.where(den > 1e-12, (cm - cp) / (2 * np.where(den > 1e-12, den, 1.0)), 0.0)
    out[v, u] += np.clip(off, -0.5, 0.5)
    return out


def left_right_check(disp_left, disp_right, tol=1.0):
    dl = np.asarray(disp_left, float)
    H, W = dl.shape
    u = np.arange(W)[None, :].repeat(H, 0)
    v = np.arange(H)[:, None].repeat(W, 1)
    x = np.round(u - dl).astype(int)
    inside = (x >= 0) & (x < W) & np.isfinite(dl)
    ok = np.zeros((H, W), bool)
    ok[inside] = np.abs(dl[inside] - np.asarray(disp_right, float)[v[inside], x[inside]]) <= tol
    return ok


def tof_distance(phase, f_mod):
    return C_LIGHT * np.asarray(phase, float) / (4 * np.pi * f_mod)


def tof_unwrap(d1, d2, f1, f2, max_range):
    d1, d2 = np.asarray(d1, float), np.asarray(d2, float)
    r1, r2 = C_LIGHT / (2 * f1), C_LIGHT / (2 * f2)
    best = np.full(np.broadcast(d1, d2).shape, np.nan)
    gap = np.full(best.shape, np.inf)
    for k1 in range(int(np.ceil(max_range / r1)) + 1):
        a = d1 + k1 * r1
        k2 = np.round((a - d2) / r2)
        b = d2 + k2 * r2
        g = np.abs(a - b)
        better = (g < gap) & (a <= max_range + 1e-9)
        best = np.where(better, (a + b) / 2, best)
        gap = np.where(better, g, gap)
    return best


def depth_to_points(depth, K):
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    Z = depth[v, u]
    x = (u - K[0, 2] - K[0, 1] * (v - K[1, 2]) / K[1, 1]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.column_stack([x * Z, y * Z, Z])


def voxel_downsample(P, size):
    keys = np.floor(P / size).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv, P)
    return out / counts[:, None]


def estimate_normals(P, k=10, viewpoint=(0.0, 0.0, 0.0)):
    idx = knn(P, P, k)[0]
    Q = P[idx]
    Q = Q - Q.mean(1, keepdims=True)
    _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    n = V[:, :, 0]
    flip = (n * (np.asarray(viewpoint) - P)).sum(1) < 0
    n[flip] *= -1
    return n


def ransac_plane(P, threshold, iters, rng):
    best = np.zeros(len(P), bool)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        inl = np.abs(P @ n - n @ a) < threshold
        if inl.sum() > best.sum():
            best = inl
    c = P[best].mean(0)
    n = np.linalg.svd(P[best] - c)[2][-1]
    d = -n @ c
    return n, d, np.abs(P @ n + d) < threshold


def euclidean_clusters(P, radius, min_size=10):
    near = []
    for s in range(0, len(P), 800):
        near.extend(np.nonzero(row)[0] for row in pairwise_sq_dist(P[s:s + 800], P) <= radius ** 2)
    label = np.full(len(P), -1)
    clusters = []
    for s in range(len(P)):
        if label[s] >= 0:
            continue
        label[s] = len(clusters)
        stack, members = [s], [s]
        while stack:
            i = stack.pop()
            for j in near[i][label[near[i]] < 0]:
                label[j] = label[s]
                stack.append(j)
                members.append(j)
        clusters.append(np.sort(np.array(members)))
    clusters = [c for c in clusters if len(c) >= min_size]
    return sorted(clusters, key=len, reverse=True)


def icp_point_to_plane(src, dst, nq_all, iters=30, max_dist=np.inf, R0=None, t0=None, tol=1e-7, record=None):
    R = np.eye(3) if R0 is None else R0
    t = np.zeros(3) if t0 is None else t0
    hist = []
    for _ in range(iters):
        if record is not None:
            record.append((R.copy(), t.copy()))
        p = src @ R.T + t
        jj, dd = knn(p, dst, 1)
        j = jj[:, 0]
        keep = dd[:, 0] <= max_dist ** 2
        p, q, n = p[keep], dst[j[keep]], nq_all[j[keep]]
        r = ((p - q) * n).sum(1)
        hist.append(float(np.sqrt((r ** 2).mean())))
        A = np.column_stack([np.cross(p, n), n])
        x = np.linalg.lstsq(A, -r, rcond=None)[0]
        dR = rodrigues(x[:3])
        R, t = dR @ R, dR @ t + x[3:]
        if np.linalg.norm(x) < tol:
            break
    if record is not None:
        record.append((R.copy(), t.copy()))
    return R, t, hist


def rot_deg(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


# ==========================================================================
# The room: world x right, y forward, z up (metres)

BOX1 = (np.array([-0.9, 2.0, 0.0]), np.array([-0.3, 2.5, 0.6]))
BOX2 = (np.array([0.4, 3.0, 0.0]), np.array([0.9, 3.4, 0.9]))
BALL = (np.array([0.1, 2.6, 0.25]), 0.25)
WALL_Y = 5.0
POSTER = (0.3, 1.3, 0.95, 1.55)                      # x0, x1, z0, z1 on the wall: blank, no texture
OBJECTS = {1: "floor", 2: "wall", 3: "box (0.6 m tall)", 4: "box (0.9 m tall)", 5: "ball (0.5 m)"}
TRUE_TOPS = {3: 0.6, 4: 0.9, 5: 0.5}
TRUE_XY = {3: (-0.6, 2.25), 4: (0.65, 3.2), 5: (0.1, 2.6)}

_rt = np.random.default_rng(12345)
_LATTICE = _rt.random(256)
_PERM = _rt.permutation(256)


def _hash(ix, iy, iz):
    return _LATTICE[_PERM[(_PERM[(_PERM[ix & 255] + iy) & 255] + iz) & 255]]


def value_noise(p, freq):
    q = p * freq
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
    return out


def texture(p):
    return 0.5 * value_noise(p, 9.0) + 0.3 * value_noise(p, 21.0) + 0.2 * value_noise(p, 47.0)


def _box_hit(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    return np.where((tmax >= tmin) & (tmin > 1e-6), tmin, np.inf)


def raycast(o, d):
    """Rays o + t d (d (N, 3)): the nearest hit's t (inf for none) and object id."""
    N = len(d)
    best = np.full(N, np.inf)
    oid = np.zeros(N, int)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = -o[2] / d[:, 2]
        hf = o + tf[:, None] * d
        ok = (tf > 1e-6) & (np.abs(hf[:, 0]) <= 3) & (hf[:, 1] >= -1) & (hf[:, 1] <= WALL_Y)
        tw = (WALL_Y - o[1]) / d[:, 1]
        hw = o + tw[:, None] * d
        okw = (tw > 1e-6) & (np.abs(hw[:, 0]) <= 3) & (hw[:, 2] >= 0) & (hw[:, 2] <= 3)
    for t, okk, k in ((tf, ok, 1), (tw, okw, 2)):
        m = okk & (t < best)
        best[m] = t[m]
        oid[m] = k
    for (lo, hi), k in ((BOX1, 3), (BOX2, 4)):
        t = _box_hit(o, d, lo, hi)
        m = t < best
        best[m] = t[m]
        oid[m] = k
    c, r = BALL
    oc = o - c
    a = (d * d).sum(1)
    b = 2 * (d @ oc)
    disc = b * b - 4 * a * (oc @ oc - r * r)
    with np.errstate(invalid="ignore"):
        t = (-b - np.sqrt(disc)) / (2 * a)
    m = (disc > 0) & (t > 1e-6) & (t < best)
    best[m] = t[m]
    oid[m] = 5
    return best, oid


def cam_pose(x, y, z, pitch_deg, yaw_deg=0.0):
    """Camera orientation (columns: its x right, y down, z forward, in the world) and centre."""
    p, w = math.radians(pitch_deg), math.radians(yaw_deg)
    zc = np.array([-math.sin(w) * math.cos(p), math.cos(w) * math.cos(p), -math.sin(p)])
    xc = np.array([math.cos(w), math.sin(w), 0.0])
    yc = np.cross(zc, xc)
    return np.column_stack([xc, yc, zc]), np.array([x, y, z], float)


def render(pose, K, W, H, rng=None, noise=0.0):
    """Intensity image, depth image (camera z, nan for no hit) and object ids seen by a camera."""
    Rwc, C = pose
    v, u = np.mgrid[0:H, 0:W]
    rays = np.column_stack([((u - K[0, 2]) / K[0, 0]).ravel(), ((v - K[1, 2]) / K[1, 1]).ravel(), np.ones(H * W)])
    d = rays @ Rwc.T                                     # camera z component 1: t is the depth
    t, oid = raycast(C, d)
    hit = np.isfinite(t)
    P = C + np.where(hit, t, 0)[:, None] * d
    albedo = {1: (0.25, 0.55), 2: (0.35, 0.5), 3: (0.15, 0.6), 4: (0.3, 0.6), 5: (0.2, 0.7)}
    img = np.full(H * W, 0.05)
    for k, (a, s) in albedo.items():
        m = oid == k
        img[m] = a + s * texture(P[m])
    on_poster = (oid == 2) & (P[:, 0] >= POSTER[0]) & (P[:, 0] <= POSTER[1]) & (P[:, 2] >= POSTER[2]) & (P[:, 2] <= POSTER[3])
    img[on_poster] = 0.62
    oid = np.where(on_poster, 6, oid)
    if noise > 0:
        img = img + rng.normal(0, noise, img.shape)
    depth = np.where(hit, t, np.nan)
    return img.reshape(H, W), depth.reshape(H, W), oid.reshape(H, W)


def to_world(P, pose):
    return P @ pose[0].T + pose[1]


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 12.4: depth sensing and point clouds")

    # ---------------------------------------------------------------- act 1
    f, B, sd = 400.0, 0.12, 0.25
    print(f"\n1. stereo geometry: f = {f:.0f} px, baseline B = {B * 100:.0f} cm, disparity error 0.25 px (sub-pixel matching)")
    print("   depth    disparity   depth error, f B / d model   measured (10 000 trials)   as a share of depth")
    a1 = []
    for Z in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        dtrue = f * B / Z
        dm = dtrue + rng.normal(0, sd, 10000)
        Zm = disparity_to_depth(dm, f, B)
        meas = float(np.nanstd(Zm))
        a1.append((Z, dtrue, float(depth_std(Z, f, B, sd)), meas))
        print(f"   {Z:5.1f} m   {dtrue:7.2f} px        {a1[-1][2] * 100:7.2f} cm                  {meas * 100:7.2f} cm"
              f"              {100 * a1[-1][2] / Z:5.2f} %")
    print("   Z = f B / d: depth is inversely proportional to disparity, so a fixed disparity error costs Z^2 / (f B):")
    print("   double the distance, four times the error. Far away, d is a few pixels and the model's linearization")
    print("   breaks down (the measured spread is larger, and skewed). A longer baseline or a longer lens buys range")
    out["act1"] = a1

    # ---------------------------------------------------------------- act 2
    W, H = 320, 240
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
    pl = cam_pose(0.0, 0.0, 1.0, 10.0)
    pr = (pl[0], pl[1] + B * pl[0][:, 0])
    L, Zl, idl = render(pl, K, W, H, rng, 0.01)
    Rimg, Zr, _ = render(pr, K, W, H, rng, 0.01)
    gt = f * B / Zl
    MAXD = 48
    valid = np.isfinite(gt) & (np.arange(W)[None, :] >= MAXD)
    # occluded: the right camera sees something nearer where this pixel's point should be
    uu = np.round(np.arange(W)[None, :] - np.nan_to_num(gt)).astype(int)
    vv = np.arange(H)[:, None].repeat(W, 1)
    ins = (uu >= 0) & (uu < W)
    occ = np.zeros_like(valid)
    occ[ins] = np.nan_to_num(Zr, nan=99.0)[vv[ins], uu[ins]] < Zl[ins] - 0.05
    occ &= valid
    # within 4 px of a depth jump of more than 15 cm
    edges = np.zeros_like(valid)
    Zf = np.where(np.isfinite(Zl), Zl, 50.0)
    jump = np.abs(np.diff(Zf, axis=1)) > 0.15
    edges[:, 1:] |= jump
    edges[:, :-1] |= jump
    jump = np.abs(np.diff(Zf, axis=0)) > 0.15
    edges[1:, :] |= jump
    edges[:-1, :] |= jump
    for _ in range(4):
        e2 = edges.copy()
        e2[1:, :] |= edges[:-1, :]
        e2[:-1, :] |= edges[1:, :]
        e2[:, 1:] |= edges[:, :-1]
        e2[:, :-1] |= edges[:, 1:]
        edges = e2
    blank = (idl == 6) & valid
    edges &= valid & ~occ & ~blank
    plain = valid & ~occ & ~blank & ~edges
    print(f"\n2. block matching a rendered {W} x {H} stereo pair (disparities {np.nanmin(gt):.1f}-{np.nanmax(gt):.1f} px, "
          f"{occ.sum()} pixels occluded in the right image); 'bad' means more than 1 px wrong")
    print("   window     bad overall   on the blank poster   within 4 px of a depth edge   textured: bad   RMS of the good")
    a2 = {}
    for w in (3, 7, 15):
        dl, cost = block_match(L, Rimg, MAXD, w)
        ds = subpixel_disparity(cost, dl)
        err = np.abs(ds - gt)
        bad = err > 1
        a2[w] = (bad[valid].mean(), bad[blank].mean(), bad[edges].mean(), bad[plain].mean(),
                 float(np.sqrt((err[plain & ~bad] ** 2).mean())))
        print(f"   {w:2d} x {w:<2d}      {100 * a2[w][0]:5.1f} %          {100 * a2[w][1]:5.1f} %               {100 * a2[w][2]:5.1f} %"
              f"                {100 * a2[w][3]:5.1f} %       {a2[w][4]:.3f} px")
        if w == 7:
            d7, s7 = dl, ds
    print("   a small window sees too little texture to be sure, and noise wins; a big one straddles depth edges and")
    print("   drags the near surface's disparity over the far one. On the blank poster every disparity matches equally well")

    # left-right check (window 7)
    dR, _ = block_match(Rimg[:, ::-1], L[:, ::-1], MAXD, 7)        # match right against left: mirror both images
    dR = dR[:, ::-1]
    lr = left_right_check(d7, dR, 1.0)
    bad7 = (np.abs(s7 - gt) > 1) & valid
    kept = valid & lr
    a2["lr"] = (1 - kept.sum() / valid.sum(), bad7[valid].mean(), bad7[kept].mean(),
                (bad7 & ~lr).sum() / max(1, bad7.sum()), (occ & ~lr).sum() / max(1, occ.sum()),
                (blank & lr).sum() / max(1, blank.sum()))
    print(f"   left-right check (7 x 7): rejects {100 * a2['lr'][0]:.1f} % of the pixels, {100 * a2['lr'][3]:.0f} % of the bad ones and "
          f"{100 * a2['lr'][4]:.0f} % of the occluded ones; bad pixels {100 * a2['lr'][1]:.1f} % -> {100 * a2['lr'][2]:.1f} %")
    print(f"   but {100 * a2['lr'][5]:.0f} % of the blank poster still passes: a blank patch matches anything, in both directions")
    out["act2"] = a2
    out["stereo"] = (L, gt, np.where(kept, s7, np.nan))

    # ---------------------------------------------------------------- act 3
    print("\n3. time of flight: light modulated at f_mod comes back phase-shifted by 4 pi f_mod d / c")
    print("   f_mod      unambiguous range   noise for a 0.01 rad phase error")
    a3 = []
    for fm in (10e6, 20e6, 80e6):
        a3.append((fm, C_LIGHT / (2 * fm), C_LIGHT * 0.01 / (4 * np.pi * fm)))
        print(f"   {fm / 1e6:4.0f} MHz        {a3[-1][1]:6.2f} m            {a3[-1][2] * 1000:5.1f} mm")
    true = np.array([2.0, 6.0, 9.0, 14.0, 30.0])
    f1, f2 = 20e6, 16e6
    r1, r2 = C_LIGHT / (2 * f1), C_LIGHT / (2 * f2)
    ph1 = (4 * np.pi * f1 * true / C_LIGHT + rng.normal(0, 0.01, len(true))) % (2 * np.pi)
    ph2 = (4 * np.pi * f2 * true / C_LIGHT + rng.normal(0, 0.01, len(true))) % (2 * np.pi)
    d1, d2 = tof_distance(ph1, f1), tof_distance(ph2, f2)
    un = tof_unwrap(d1, d2, f1, f2, 35.0)
    print(f"   true distance   20 MHz alone ({r1:.2f} m range)   16 MHz alone   both, unwrapped up to 35 m")
    for i in range(len(true)):
        print(f"   {true[i]:7.1f} m       {d1[i]:6.2f} m                     {d2[i]:6.2f} m      {un[i]:6.2f} m")
    print(f"   one frequency trades range for precision. Two frequencies wrap at different distances: together they are")
    print(f"   unambiguous out to c / (2 x 4 MHz) = {C_LIGHT / (2 * 4e6):.1f} m, their difference frequency, with the precision of the")
    print("   higher one")
    out["act3"] = (a3, true, d1, un)

    # ---------------------------------------------------------------- act 4
    Wd, Hd, fd = 320, 240, 280.0
    Kd = np.array([[fd, 0, (Wd - 1) / 2], [0, fd, (Hd - 1) / 2], [0, 0, 1]])
    p1 = cam_pose(0.0, 0.5, 1.2, 25.0)
    _, D1, id1 = render(p1, Kd, Wd, Hd)
    D1n = D1 + rng.normal(0, 1, D1.shape) * 0.0015 * D1 ** 2         # a structured-light camera's noise, ~1.5 mm Z^2
    D1n = np.where(D1 < 6.0, D1n, np.nan)                            # its range limit
    P1 = depth_to_points(D1n, Kd)
    ids1 = id1[np.isfinite(D1n) & (D1n > 0)]
    crop = np.abs(to_world(P1, p1)[:, 0]) <= 2.0                      # a region of interest: 2 m either side
    P1, ids1 = P1[crop], ids1[crop]
    print(f"\n4. a depth camera ({Wd} x {Hd}, f = {fd:.0f} px, 1.2 m up, pitched 25 deg down; noise 1.5 mm x Z^2, range 6 m)")
    print(f"   the depth image, cropped to 2 m either side, becomes {len(P1)} points. Voxel downsampling (one centroid per cube):")
    print("   voxel      points     time")
    a4 = []
    for vs in (0.01, 0.02, 0.04, 0.08):
        t0 = time.perf_counter()
        Q = voxel_downsample(P1, vs)
        a4.append((vs, len(Q)))
        print(f"   {vs * 100:3.0f} cm    {len(Q):7d}    {1000 * (time.perf_counter() - t0):5.0f} ms")
    print("   near the camera, many pixels land in one cube; far away, few. Downsampling evens the density out and")
    print("   makes everything after it cheaper")
    VS = 0.05
    Q1 = voxel_downsample(P1, VS)
    # the object each voxel came from: by its nearest original point
    keys = np.floor(P1 / VS).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    qid = ids1[first]
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    W1 = to_world(Q1, p1)
    floor = qid == 1
    true_n = p1[0].T @ np.array([0.0, 0.0, 1.0])                     # the floor's normal in the camera frame
    print(f"\n5. normals from the k nearest neighbours ({len(Q1)} points after 5 cm voxels): angle to the true floor normal")
    print("   k     noise as above        3x the noise         near object edges (within 8 cm)")
    a5 = {}
    Dn = D1 + rng.normal(0, 1, D1.shape) * 0.0045 * D1 ** 2
    okn = np.isfinite(D1) & (D1 < 6.0)
    Pn = depth_to_points(np.where(okn, Dn, np.nan), Kd)
    idn_all = id1[okn]
    cn = np.abs(to_world(Pn, p1)[:, 0]) <= 2.0
    Pn, idn_all = Pn[cn], idn_all[cn]
    Qn = voxel_downsample(Pn, VS)
    _, firstn = np.unique(np.floor(Pn / VS).astype(np.int64), axis=0, return_index=True)
    idn = idn_all[firstn]
    objs = W1[(qid >= 3) & (qid <= 5)]
    near_edge = floor & (knn(W1, objs, 1)[1][:, 0] < 0.08 ** 2)
    for k in (5, 10, 30):
        n1 = estimate_normals(Q1, k)
        e1 = np.degrees(np.arccos(np.clip(np.abs(n1[floor] @ true_n), -1, 1)))
        nn = estimate_normals(Qn, k)
        fl = idn == 1
        e2 = np.degrees(np.arccos(np.clip(np.abs(nn[fl] @ true_n), -1, 1)))
        e3 = np.degrees(np.arccos(np.clip(np.abs(n1[near_edge] @ true_n), -1, 1)))
        a5[k] = (float(np.median(e1)), float(np.median(e2)), float(np.median(e3)))
        print(f"   {k:2d}      {a5[k][0]:5.2f} deg            {a5[k][1]:5.2f} deg              {a5[k][2]:5.2f} deg")
    print("   more neighbours average the noise away, but reach further: next to an object they mix the floor with the")
    print("   object's side, and the normal tilts. The neighbourhood is a trade-off, like the stereo window")
    out["act5"] = a5

    # ---------------------------------------------------------------- act 6
    print("\n6. segmentation: RANSAC planes (5 cm threshold, 200 samples), then Euclidean clusters (6 cm) of what is left")
    print(f"   (5 cm, not 2: the camera's noise at the wall, 5 m away, is {1.5 * 25:.0f} mm; a 2 cm threshold leaves half the wall behind)")
    t0 = time.perf_counter()
    rest = np.arange(len(Q1))
    planes = []
    for name in ("first plane", "second plane"):
        n, d, inl = ransac_plane(Q1[rest], 0.05, 200, rng)
        if d < 0:                                                    # face the camera (the origin)
            n, d = -n, -d
        nw = p1[0] @ n
        lab = np.bincount(qid[rest][inl], minlength=7).argmax()
        planes.append((name, nw, inl.sum(), OBJECTS.get(lab, "?"), (qid[rest][inl] == lab).mean()))
        print(f"   {name}: {inl.sum():5d} points, normal in the world ({nw[0]:+.3f}, {nw[1]:+.3f}, {nw[2]:+.3f}): "
              f"the {OBJECTS.get(lab, '?')} ({100 * planes[-1][4]:.1f} % of its points are)")
        rest = rest[~inl]
    cl = euclidean_clusters(Q1[rest], 0.06, 20)
    print(f"   {len(rest)} points left; {len(cl)} clusters of 20 or more points:")
    print("   cluster   points   is mostly           centre (x, y) found   true           top found   true top")
    a6 = []
    for c in cl:
        idx = rest[c]
        lab = np.bincount(qid[idx], minlength=7).argmax()
        Wc = W1[idx]
        top = float(np.percentile(Wc[:, 2], 98))
        cx, cy = Wc[:, 0].mean(), Wc[:, 1].mean()
        a6.append((lab, len(idx), cx, cy, top))
        if lab in TRUE_XY:
            tx, ty = TRUE_XY[lab]
            truth = f"({tx:+.2f}, {ty:.2f})   {top:.2f} m      {TRUE_TOPS[lab]:.2f} m"
        else:
            truth = f"   -           {top:.2f} m        -"
        print(f"   {len(a6):4d}      {len(idx):5d}    {OBJECTS.get(lab, '?'):18s}  ({cx:+.2f}, {cy:.2f}) m       {truth}")
    nw = sum(1 for c in a6 if c[0] == 2)
    if nw:
        print(f"   ({nw} of them {'is a piece' if nw == 1 else 'are pieces'} of the far wall that the 5 cm band missed, where the noise is 3.8 cm.)")
    print(f"   ({1000 * (time.perf_counter() - t0):.0f} ms.) The centres are pulled towards the camera: it sees only the near"
          " faces. Heights")
    print("   come out right because the tops are seen")
    out["act6"] = (planes, a6)
    out["seg"] = (W1, rest, cl, planes)

    # ---------------------------------------------------------------- act 7
    print("\n7. point-to-plane ICP in 3D: the robot drives 0.25 m forward and turns 8 deg left between two depth images")
    p2 = cam_pose(0.0, 0.5 + 0.25, 1.2, 25.0, 8.0)
    _, D2, id2 = render(p2, Kd, Wd, Hd)
    D2n = D2 + rng.normal(0, 1, D2.shape) * 0.0015 * D2 ** 2
    D2n = np.where(D2 < 6.0, D2n, np.nan)
    P2 = depth_to_points(D2n, Kd)
    ids2 = id2[np.isfinite(D2n) & (D2n > 0)]
    crop2 = np.abs(to_world(P2, p2)[:, 0]) <= 2.0
    P2, ids2 = P2[crop2], ids2[crop2]
    VS2 = 0.10                                                       # the moving cloud can be sparser
    Q2 = voxel_downsample(P2, VS2)
    _, first2 = np.unique(np.floor(P2 / VS2).astype(np.int64), axis=0, return_index=True)
    qid2 = ids2[first2]
    print(f"   ({len(Q2)} points from the second image, 10 cm voxels, matched against the {len(Q1)} of the first)")
    R12 = p1[0].T @ p2[0]
    t12 = p1[0].T @ (p2[1] - p1[1])
    N1 = estimate_normals(Q1, 10)
    print("   start from                              iterations   rotation error   translation error   final RMS")
    a7 = []
    rec = []
    for name, R0, t0_ in (("no motion (identity)", np.eye(3), np.zeros(3)),
                          ("wheel odometry (2 cm, 1 deg off)", R12 @ rodrigues([0, math.radians(1), 0]), t12 + [0.02, 0, 0.01]),
                          ("a guess 35 deg off", R12 @ rodrigues([0, math.radians(35), 0]), t12)):
        r = [] if not rec else None
        Rh, th, hist = icp_point_to_plane(Q2, Q1, N1, 60, 0.15, R0, t0_, tol=1e-5, record=r)
        if r is not None:
            rec = r
        er, et = rot_deg(Rh.T @ R12), float(np.linalg.norm(th - t12))
        a7.append((name, len(hist), er, et, hist[-1]))
        print(f"   {name:38s}  {len(hist):4d}         {er:7.3f} deg       {et * 1000:7.1f} mm         {hist[-1] * 1000:5.1f} mm")
    # floor only
    fl1, fl2 = qid == 1, qid2 == 1
    Nf = estimate_normals(Q1[fl1], 10)
    Rh, th, hist = icp_point_to_plane(Q2[fl2], Q1[fl1], Nf, 60, 0.15, tol=1e-5)
    er, et = rot_deg(Rh.T @ R12), float(np.linalg.norm(th - t12))
    print(f"   {'the floor alone, from no motion':38s}  {len(hist):4d}         {er:7.3f} deg       {et * 1000:7.1f} mm         {hist[-1] * 1000:5.1f} mm")
    # split the error into what the floor can see (height, tilt) and what it can't (sliding, turning)
    Rw2 = p1[0] @ Rh
    c2 = p1[0] @ th + p1[1]
    dRw = Rw2 @ p2[0].T
    tilt = math.degrees(math.acos(np.clip(dRw[2, 2], -1, 1)))
    yaw = abs(math.degrees(math.atan2(dRw[1, 0], dRw[0, 0])))
    dc = c2 - p2[1]
    a7.append(("floor only", len(hist), er, et, hist[-1], tilt, abs(dc[2]), yaw, float(np.hypot(dc[0], dc[1]))))
    print(f"   the floor alone gets the height ({abs(dc[2]) * 1000:.1f} mm off) and the tilt ({tilt:.2f} deg off) right, but its "
          f"motion along the floor is")
    print(f"   {np.hypot(dc[0], dc[1]) * 1000:.0f} mm and its turn {yaw:.1f} deg wrong: sliding or turning over a flat floor changes no")
    print("   point-to-plane distance, so nothing pulls them right. A plane pins 3 of the 6 degrees of freedom (height, roll,")
    print("   pitch); the boxes, the ball and the wall pin the rest (Lesson 10.2's degeneracy, in 3D)")
    out["act7"] = a7
    out["icp"] = (Q1, Q2, rec, p1, qid != 1, qid2 != 1)
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1 = out["act1"]
        assert abs(a1[1][2] - a1[1][3]) < 0.05 * a1[1][2] and abs(a1[3][2] / a1[2][2] - 4) < 1e-9
        a2 = out["act2"]
        assert a2[3][3] > a2[7][3] and a2[15][2] > a2[7][2] and a2[7][1] > 5 * a2[7][0] and a2[3][0] > a2[7][0]
        assert a2["lr"][2] < a2["lr"][1] and a2["lr"][3] > 0.4 and a2["lr"][4] > 0.6 and a2["lr"][5] > 0.2
        a3, true, d1, un = out["act3"]
        assert np.all(np.abs(un - true) < 0.05) and abs(d1[2] - (9.0 - C_LIGHT / 40e6)) < 0.05
        a4 = out["act4"]
        assert a4[0][1] > a4[1][1] > a4[2][1] > a4[3][1]
        a5 = out["act5"]
        assert a5[30][0] < a5[5][0] and a5[30][1] < a5[5][1] and a5[30][2] > a5[10][2]
        planes, a6 = out["act6"]
        assert planes[0][3] == "floor" and planes[1][3] == "wall"
        labs = sorted(c[0] for c in a6[:3])
        assert labs == [3, 4, 5]
        for lab, n_, cx, cy, top in a6[:3]:
            assert abs(top - TRUE_TOPS[lab]) < 0.05
        a7 = out["act7"]
        assert a7[0][2] < 0.6 and a7[0][3] < 0.02 and a7[1][2] < 0.6 and a7[2][2] > 5
        assert a7[3][5] < 0.5 and a7[3][6] < 0.01 and a7[3][8] > 10 * a7[0][3] and a7[3][8] > 0.05
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    L, gt, dk = out["stereo"]
    W1, rest, cl, planes = out["seg"]
    Q1, Q2, rec, p1, m1, m2 = out["icp"]
    fig = plt.figure(figsize=(15, 5.4))
    fig.suptitle("Lesson 12.4: depth sensing and point clouds", fontweight="bold")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    a_img = fig.add_subplot(gs[0, 0])
    a_disp = fig.add_subplot(gs[1, 0])
    a_seg = fig.add_subplot(gs[:, 1])
    a_icp = fig.add_subplot(gs[:, 2])
    a_img.imshow(L, cmap="gray", vmin=0, vmax=1)
    a_img.set_title("the left image", fontsize=9)
    a_img.axis("off")
    a_disp.imshow(dk, cmap="viridis", vmin=np.nanmin(gt), vmax=np.nanmax(gt))
    a_disp.set_title("disparity, 7 x 7 blocks, after the left-right check", fontsize=9)
    a_disp.axis("off")

    colors = ["#2457d6", "#2a9d6f", "#d9822b", "#8250df", "#d1242f"]
    inrest = np.zeros(len(W1), bool)
    inrest[rest] = True
    a_seg.scatter(W1[~inrest, 0], W1[~inrest, 1], s=1, c="#c9ced6")
    for i, c in enumerate(cl):
        P = W1[rest[c]]
        a_seg.scatter(P[:, 0], P[:, 1], s=4, color=colors[i % len(colors)])
    a_seg.plot(*p1[1][:2], "k^", ms=9)
    a_seg.set_aspect("equal")
    a_seg.set_xlim(-2.5, 2.5)
    a_seg.set_ylim(0, 5.3)
    a_seg.set_title("the depth camera's cloud from above:\nplanes removed (grey), objects clustered", fontsize=9)

    a_icp.set_aspect("equal")
    a_icp.set_xlim(-2.5, 2.5)
    a_icp.set_ylim(0, 5.3)
    W1a = to_world(Q1, p1)
    a_icp.scatter(W1a[m1, 0], W1a[m1, 1], s=2, c="#9aa2ad", label="first image")
    sc = a_icp.scatter([], [], s=5, c="#d1242f", label="second image, moved by ICP")
    a_icp.plot(*p1[1][:2], "k^", ms=9)
    a_icp.legend(loc="lower right", fontsize=8)
    ti = a_icp.set_title("", fontsize=9)

    n = len(rec)

    def update(k):
        k = min(k // 4, n - 1)
        R, t = rec[k]
        P = to_world(Q2[m2] @ R.T + t, p1)
        sc.set_offsets(P[:, :2])
        ti.set_text(f"point-to-plane ICP from 'no motion', top view\n(floor hidden), iteration {k}")
        return []

    anim = FuncAnimation(fig, update, frames=n * 4 + 16, interval=80, blit=False, repeat=not args.save)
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
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. depth.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
