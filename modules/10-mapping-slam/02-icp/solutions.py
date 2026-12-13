"""Lesson 10.2 reference solutions: scan matching with ICP.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Point clouds are (N, 2) arrays. A pose or rigid transform is (x, y, θ): it maps a point p to
  R(θ) p + (x, y).
* ICP finds the transform T that moves the SOURCE cloud onto the DESTINATION cloud: T·src ≈ dst.
  For two scans taken at poses A (dst) and B (src), that transform is the relative pose A⁻¹ ∘ B.
"""

from __future__ import annotations

import math

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ==========================================================================
# 1. Moving a cloud
def transform_points(P, pose):
    """Apply the rigid transform pose = (x, y, θ) to every row of P: R(θ) p + (x, y)."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    P = np.asarray(P, float)
    return np.c_[c * P[:, 0] - s * P[:, 1] + x, s * P[:, 0] + c * P[:, 1] + y]


# --------------------------------------------------------------------------
# 2. Composing transforms
def compose(a, b):
    """a ∘ b: first b, then a. Its translation is a's translation plus R(a_θ) times b's; its angle is
    a_θ + b_θ, wrapped. Return a length-3 array."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], float(wrap(a[2] + b[2]))])


# --------------------------------------------------------------------------
# 3. Correspondences
def nearest_neighbors(A, B):
    """For every point of A, the index of the nearest point of B and the distance to it (brute force is
    fine). Return (idx, dist), both of length len(A)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    idx = d2.argmin(axis=1)
    return idx, np.sqrt(d2[np.arange(len(A)), idx])


# --------------------------------------------------------------------------
# 4. The best rigid transform for KNOWN correspondences
def best_fit_transform(A, B):
    """The rigid transform T minimising Σ |T·a_i − b_i|² for paired rows of A and B (Kabsch / SVD):
    subtract the centroids, H = Σ a'_i b'_iᵀ, H = U S Vᵀ, R = V Uᵀ (flip the last column of V if
    det R < 0), t = b̄ − R ā. Return (x, y, θ)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cb - R @ ca
    return np.array([t[0], t[1], math.atan2(R[1, 0], R[0, 0])])


# --------------------------------------------------------------------------
# 5. Point-to-point ICP
def icp_point_to_point(src, dst, init=(0.0, 0.0, 0.0), max_iter=50, tol=1e-6, max_dist=np.inf):
    """Iterate: move src by the current estimate; pair every moved point with its nearest dst point (3);
    drop pairs farther than max_dist; find the best transform for those pairs (4) and compose it onto the
    estimate (2). Stop after max_iter, or when the increment's translation and rotation are both below tol.
    Return (pose, errors) where errors[k] is the RMS distance of the pairs used at iteration k."""
    pose = np.array(init, float)
    errors = []
    for _ in range(max_iter):
        P = transform_points(src, pose)
        idx, d = nearest_neighbors(P, dst)
        m = d < max_dist
        if m.sum() < 3:
            break
        errors.append(float(np.sqrt(np.mean(d[m] ** 2))))
        inc = best_fit_transform(P[m], np.asarray(dst)[idx[m]])
        pose = compose(inc, pose)
        if math.hypot(inc[0], inc[1]) < tol and abs(inc[2]) < tol:
            break
    return pose, errors


# --------------------------------------------------------------------------
# 6. Surface normals
def estimate_normals(P, k=5):
    """The unit normal at every point: the eigenvector of the smallest eigenvalue of the covariance of its
    k nearest neighbours (itself included). Return (N, 2)."""
    P = np.asarray(P, float)
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
    nb = np.argsort(d2, axis=1)[:, :k]
    N = np.empty_like(P)
    for i in range(len(P)):
        Q = P[nb[i]] - P[nb[i]].mean(axis=0)
        w, V = np.linalg.eigh(Q.T @ Q)
        N[i] = V[:, 0]
    return N


# --------------------------------------------------------------------------
# 7. One point-to-plane (point-to-line) step
def point_to_plane_step(src, dst, dst_normals, pose, max_dist=np.inf):
    """One Gauss-Newton step of point-to-plane ICP. Move src by pose; pair each moved point p_i with its
    nearest dst point q_i and that point's normal n_i; drop pairs farther than max_dist. The residual is
    r_i = n_i · (p_i − q_i). For a small increment (δx, δy, δθ) applied as p → R(δθ) p + δ, the Jacobian row
    is [n_x, n_y, n_i · (−p_y, p_x)]. Solve (JᵀJ) δ = −Jᵀr, and return (compose(δ, pose), rms of r)."""
    P = transform_points(src, pose)
    idx, d = nearest_neighbors(P, dst)
    m = d < max_dist
    P, Q, Nn = P[m], np.asarray(dst)[idx[m]], np.asarray(dst_normals)[idx[m]]
    r = np.sum(Nn * (P - Q), axis=1)
    J = np.c_[Nn[:, 0], Nn[:, 1], Nn[:, 0] * -P[:, 1] + Nn[:, 1] * P[:, 0]]
    delta = np.linalg.solve(J.T @ J + 1e-9 * np.eye(3), -J.T @ r)
    return compose(delta, pose), float(np.sqrt(np.mean(r ** 2)))


# --------------------------------------------------------------------------
# 8. Point-to-plane ICP
def icp_point_to_plane(src, dst, init=(0.0, 0.0, 0.0), max_iter=50, tol=1e-6, max_dist=np.inf, k=5):
    """Estimate the dst normals once (6), then repeat the step (7) until the change in pose is below tol in
    both translation and rotation, or max_iter. Return (pose, errors) with the rms residual of each step."""
    Nn = estimate_normals(dst, k)
    pose = np.array(init, float)
    errors = []
    for _ in range(max_iter):
        new, e = point_to_plane_step(src, dst, Nn, pose, max_dist)
        errors.append(e)
        step = new - pose
        pose = new
        if math.hypot(step[0], step[1]) < tol and abs(wrap(step[2])) < tol:
            break
    return pose, errors


# --------------------------------------------------------------------------
# 9. Rejecting bad pairs
def trimmed_mask(dist, keep=0.8):
    """Trimmed ICP's rule: keep the fraction `keep` of pairs with the smallest distances (at least 3, at most
    all). Return a boolean mask."""
    dist = np.asarray(dist, float)
    n = int(min(len(dist), max(3, round(keep * len(dist)))))
    m = np.zeros(len(dist), bool)
    m[np.argsort(dist, kind="stable")[:n]] = True
    return m


# --------------------------------------------------------------------------
# 10. Is the match well constrained?
def alignment_hessian(P, normals):
    """JᵀJ of the point-to-plane problem (7) for points P (already moved) and their normals: 3×3. Its
    eigenvalues say how strongly the scans pin down each direction of (x, y, θ); one near zero means a
    direction the match cannot see, like sliding along a featureless corridor."""
    P, Nn = np.asarray(P, float), np.asarray(normals, float)
    J = np.c_[Nn[:, 0], Nn[:, 1], Nn[:, 0] * -P[:, 1] + Nn[:, 1] * P[:, 0]]
    return J.T @ J
