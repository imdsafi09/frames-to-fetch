"""Lesson 10.4 reference solutions: pose-graph SLAM.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A pose is (x, y, θ). poses is an (N, 3) array, one row per node.
* An edge is a tuple (i, j, z, Omega): node j as measured from node i, z = (x, y, θ) in i's frame
  (the relative pose i⁻¹ ∘ j), with a 3 × 3 information matrix Omega (the inverse of its covariance).
* The error of an edge is e = t2v(Z⁻¹ · Xi⁻¹ · Xj), zero when the poses agree with the measurement. The
  optimiser minimises Σ eᵀ Ω e over all edges.
"""

from __future__ import annotations

import math

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ==========================================================================
# 1. A pose as a homogeneous matrix
def v2t(p):
    """(x, y, θ) → the 3 × 3 homogeneous transform [[R, t], [0, 0, 1]]."""
    x, y, th = p
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------
# 2. And back
def t2v(T):
    """The 3 × 3 homogeneous transform → (x, y, θ), θ from atan2."""
    return np.array([T[0, 2], T[1, 2], math.atan2(T[1, 0], T[0, 0])])


# --------------------------------------------------------------------------
# 3. The measurement model
def relative_pose(a, b):
    """Pose b as seen from pose a: t2v(A⁻¹ B)."""
    return t2v(np.linalg.inv(v2t(a)) @ v2t(b))


# --------------------------------------------------------------------------
# 4. The error of one edge
def edge_error(xi, xj, z):
    """e = t2v(Z⁻¹ (Xi⁻¹ Xj)), with its angle in (−π, π]."""
    e = t2v(np.linalg.inv(v2t(z)) @ np.linalg.inv(v2t(xi)) @ v2t(xj))
    e[2] = wrap(e[2])
    return e


# --------------------------------------------------------------------------
# 5. Its Jacobians
def edge_jacobians(xi, xj, z):
    """A = ∂e/∂xi and B = ∂e/∂xj (3 × 3 each), for the error written as
        e = [ Rzᵀ (Riᵀ (tj − ti) − tz) ;  θj − θi − θz ]:
    A = [[−Rzᵀ Riᵀ,  Rzᵀ (dRiᵀ/dθi) (tj − ti)], [0, 0, −1]],   B = [[Rzᵀ Riᵀ, 0], [0, 0, 1]]."""
    ci, si = math.cos(xi[2]), math.sin(xi[2])
    cz, sz = math.cos(z[2]), math.sin(z[2])
    RiT = np.array([[ci, si], [-si, ci]])
    RzT = np.array([[cz, sz], [-sz, cz]])
    dRiT = np.array([[-si, ci], [-ci, -si]])
    dt = np.asarray(xj[:2], float) - np.asarray(xi[:2], float)
    A = np.zeros((3, 3))
    A[:2, :2] = -RzT @ RiT
    A[:2, 2] = RzT @ dRiT @ dt
    A[2, 2] = -1.0
    B = np.zeros((3, 3))
    B[:2, :2] = RzT @ RiT
    B[2, 2] = 1.0
    return A, B


# --------------------------------------------------------------------------
# 6. The linear system
def build_system(poses, edges, weights=None):
    """Accumulate H (3N × 3N) and b (3N) of the Gauss-Newton normal equations, and χ² = Σ w eᵀ Ω e.
    For each edge: H_ii += Aᵀ w Ω A, H_ij += Aᵀ w Ω B, H_ji += Bᵀ w Ω A, H_jj += Bᵀ w Ω B, b_i += Aᵀ w Ω e,
    b_j += Bᵀ w Ω e. weights is an optional per-edge scalar (default 1). Return (H, b, chi2)."""
    poses = np.asarray(poses, float)
    n = 3 * len(poses)
    H, b, chi2 = np.zeros((n, n)), np.zeros(n), 0.0
    for k, (i, j, z, Om) in enumerate(edges):
        w = 1.0 if weights is None else float(weights[k])
        e = edge_error(poses[i], poses[j], z)
        A, B = edge_jacobians(poses[i], poses[j], z)
        Ow = w * np.asarray(Om, float)
        si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        H[si, si] += A.T @ Ow @ A
        H[si, sj] += A.T @ Ow @ B
        H[sj, si] += B.T @ Ow @ A
        H[sj, sj] += B.T @ Ow @ B
        b[si] += A.T @ Ow @ e
        b[sj] += B.T @ Ow @ e
        chi2 += float(e @ Ow @ e)
    return H, b, chi2


# --------------------------------------------------------------------------
# 7. One Gauss-Newton step
def gauss_newton_step(poses, edges, fixed=0, weights=None):
    """Build the system, hold node `fixed` still (the graph only knows relative poses, so H is singular
    without an anchor: add the identity to its block), solve H Δx = −b, add Δx and wrap the angles.
    Return (new poses, χ² before the step)."""
    poses = np.asarray(poses, float)
    H, b, chi2 = build_system(poses, edges, weights)
    s = slice(3 * fixed, 3 * fixed + 3)
    H[s, s] += np.eye(3)
    dx = np.linalg.solve(H, -b)
    new = poses + dx.reshape(-1, 3)
    new[:, 2] = wrap(new[:, 2])
    new[fixed] = poses[fixed]
    return new, chi2


# --------------------------------------------------------------------------
# 8. The optimiser
def optimize(poses, edges, max_iter=20, tol=1e-6, fixed=0):
    """Repeat Gauss-Newton steps until χ² changes by less than tol (relative) or max_iter steps.
    Return (poses, [χ² of the initial poses, then after each step])."""
    poses = np.asarray(poses, float)
    hist = [build_system(poses, edges)[2]]
    for _ in range(max_iter):
        poses, _ = gauss_newton_step(poses, edges, fixed)
        hist.append(build_system(poses, edges)[2])
        if abs(hist[-2] - hist[-1]) <= tol * max(hist[-2], 1e-12):
            break
    return poses, hist


# --------------------------------------------------------------------------
# 9. The initial guess
def chain_odometry(start, odometry):
    """Compose relative motions onto a start pose: x_{k+1} = x_k ∘ u_k. Return an (len(odometry) + 1, 3)
    array starting with start."""
    out = [np.asarray(start, float)]
    for u in odometry:
        out.append(t2v(v2t(out[-1]) @ v2t(u)))
    return np.array(out)


# --------------------------------------------------------------------------
# 10. A robust kernel
def cauchy_weight(e, Omega, c=1.0):
    """The iteratively reweighted least-squares weight of the Cauchy kernel: w = 1 / (1 + eᵀΩe / c²).
    Close to 1 for an edge that fits, close to 0 for one that is far off."""
    e = np.asarray(e, float)
    return 1.0 / (1.0 + float(e @ np.asarray(Omega, float) @ e) / (c * c))


# --------------------------------------------------------------------------
# 11. How sure are we of a pose?
def marginal_covariance(H, i, fixed=0):
    """The 3 × 3 covariance of node i after optimisation: its block of H⁻¹. Anchor the fixed node firmly
    first (add 1e8 · I to its block): a weak anchor would leak its own uncertainty into every node."""
    H = np.array(H, float)
    s = slice(3 * fixed, 3 * fixed + 3)
    H[s, s] += 1e8 * np.eye(3)
    C = np.linalg.inv(H)
    return C[3 * i:3 * i + 3, 3 * i:3 * i + 3]
