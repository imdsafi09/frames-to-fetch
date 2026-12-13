"""Lesson 4.3 reference solutions: statics, mapping forces to joint torques.

Try exercises.py yourself first. These are here so you can check your work.

Conventions (the same as Lessons 4.1 and 4.2)
---------------------------------------------
* Twists are (ω; v), angular part first. Wrenches are (m; f), moment first, so that the
  power is the plain dot product  P = Vᵀ F = ω·m + v·f.
* "The wrench" of a robot is the wrench its tool APPLIES to the world. Joint torques τ are the
  torques the motors supply. With these signs, τ = Jᵀ F.
* Gravity is g = (0, 0, −9.81) m/s² unless a function is told otherwise.
"""

from __future__ import annotations

import numpy as np

G = np.array([0.0, 0.0, -9.81])


# ==========================================================================
# Given: tools from Lessons 2.3, 2.4 and 4.1 (the same in exercises.py)
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def dh_transform(theta, d, a, alpha):
    """Rot_z(θ) · Trans_z(d) · Trans_x(a) · Rot_x(α) (Lesson 2.3)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def dh_frames(q, dh):
    """(n + 1, 4, 4): frame 0 (the identity), then 0T1, …, 0Tn, for revolute joints."""
    out = [np.eye(4)]
    for (theta, d, a, alpha), qi in zip(np.asarray(dh, float), q):
        out.append(out[-1] @ dh_transform(theta + qi, d, a, alpha))
    return np.array(out)


def geometric_jacobian(q, dh):
    """6 × n, rows (ω; v), at the origin of frame n, in base coordinates (Lesson 4.1)."""
    F = dh_frames(q, dh)
    on = F[-1][:3, 3]
    return np.array([np.r_[F[i][:3, 2], np.cross(F[i][:3, 2], on - F[i][:3, 3])] for i in range(len(q))]).T


def adjoint(T):
    """[Ad_T] = [[R, 0], [[p] R, R]] (Lesson 2.4)."""
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


# ==========================================================================
# 1. From a tool wrench to joint torques
def joint_torques(J, wrench):
    """τ = Jᵀ F: the joint torques that make the tool apply the wrench F (statics, no motion).
    Works for any J whose rows match F, e.g. a 6 × n J with F = (m; f), or the 2 × n position
    Jacobian of a planar arm with a plain force (f_x, f_y)."""
    return np.asarray(J, float).T @ np.asarray(wrench, float)


# --------------------------------------------------------------------------
# 2. Moving the point a wrench is described about
def shift_wrench(wrench, r):
    """The same wrench described about point A instead of point B, where r = p_B − p_A (from A
    to B, base coordinates). The force is unchanged; the moment gains r × f:
        m_A = m_B + r × f.
    (It's the dual of Lesson 4.1's shift of a twist: the power Vᵀ F must not change.)"""
    F = np.asarray(wrench, float)
    return np.r_[F[:3] + np.cross(r, F[3:]), F[3:]]


# --------------------------------------------------------------------------
# 3. From the tool frame to the base frame
def wrench_to_space(T, wrench_body):
    """A wrench given in the tool frame {b} (coordinates of {b}, about its origin) as a wrench
    in the base frame about the base origin, where T = T_sb:  F_s = [Ad_{T⁻¹}]ᵀ F_b.
    (Twists go V_s = [Ad_T] V_b, and the power V_sᵀ F_s = V_bᵀ F_b fixes the rest.)"""
    R, p = T[:3, :3], T[:3, 3]
    Tinv = np.eye(4)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3] = -R.T @ p
    return adjoint(Tinv).T @ np.asarray(wrench_body, float)


# --------------------------------------------------------------------------
# 4. Holding the arm up against gravity
def gravity_torques(q, dh, masses, coms, g=G):
    """The joint torques the motors must supply to hold the arm still under gravity:
        τ = Σ_i J_{c_i}ᵀ (−m_i g),
    where J_{c_i} is the 3 × n Jacobian of link i's centre of mass c_i (rows v only): column j
    is z_{j−1} × (c_i − o_{j−1}) for the joints j ≤ i that move link i, and zero beyond.
    coms[i] is the centre of mass of link i in frame i's coordinates (link i moves with frame i).
    Equivalently τ = ∂U/∂q for the potential energy U = −Σ m_i g · c_i."""
    F = dh_frames(q, dh)
    g = np.asarray(g, float)
    n = len(q)
    tau = np.zeros(n)
    for i, (m, c) in enumerate(zip(masses, coms)):
        c0 = (F[i + 1] @ np.r_[c, 1.0])[:3]
        f = -m * g  # the force the arm must apply to hold link i up
        for j in range(i + 1):
            z, o = F[j][:3, 2], F[j][:3, 3]
            tau[j] += np.cross(z, c0 - o) @ f
    return tau


# --------------------------------------------------------------------------
# 5. How hard can the tool push?
def max_force(J, tau_max, direction):
    """The largest force f ≥ 0 the tool can apply along the unit vector d (normalise it first)
    without any joint exceeding its torque limit: |τ_i| = |(Jᵀ d)_i| · f ≤ τmax_i for all i, so
        f = min_i τmax_i / |(Jᵀ d)_i|.
    J holds the rows that match the force (the position Jacobian). np.inf when Jᵀ d = 0: at a
    singularity the structure carries a force along the lost direction with no torque at all."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    t = np.abs(np.asarray(J, float).T @ d)
    lim = np.broadcast_to(np.asarray(tau_max, float), t.shape)
    with np.errstate(divide="ignore"):
        ratios = np.where(t > 1e-12, lim / np.where(t > 1e-12, t, 1.0), np.inf)
    return float(ratios.min())


# --------------------------------------------------------------------------
# 6. Sensing force with the motors
def estimate_wrench(J, tau):
    """The tool wrench that best explains measured joint torques: least squares on Jᵀ F = τ,
    F = (Jᵀ)⁺ τ. Exact for a square, non-singular J; for a redundant arm (more joints than
    wrench components) it's the wrench whose torques are closest to the measurement."""
    return np.linalg.pinv(np.asarray(J, float).T) @ np.asarray(tau, float)


# --------------------------------------------------------------------------
# 7. Springy joints, springy tool
def cartesian_compliance(J, k):
    """The tool's compliance matrix C = J K⁻¹ Jᵀ (deflection per unit force) for joints with
    torsional stiffnesses k (N·m/rad, K = diag(k)): a tool force F twists joint i by
    Δq_i = (Jᵀ F)_i / k_i, and the tool moves by Δx = J Δq = C F."""
    J = np.asarray(J, float)
    return J @ np.diag(1.0 / np.asarray(k, float)) @ J.T


# --------------------------------------------------------------------------
# 8. Stiffness in one direction
def directional_stiffness(J, k, direction):
    """Push the tool with a force along the unit vector d (normalise it first): how much force
    per metre of deflection along d?  k_d = 1 / (dᵀ C d). np.inf when dᵀ C d = 0 (no joint
    feels that force, e.g. along a stretched arm)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    c = d @ cartesian_compliance(J, k) @ d
    return float(np.inf) if c <= 1e-15 else float(1.0 / c)


# --------------------------------------------------------------------------
# 9. Weighing a payload with the motors
def estimate_payload(samples, g=G):
    """(m, c): the mass and centre of mass (tool-frame coordinates, relative to the flange) of
    an unknown payload, from the extra holding torques Δτ it causes at several poses.
    samples: a list of (J, R, dtau), with J the 6 × n flange Jacobian (rows ω; v), R the flange
    orientation, and dtau the extra joint torques. To hold the payload the flange applies the
    force −m g at the point R c from its origin, i.e. the wrench
        W = (R c × (−m g); −m g) = ([g] R (m c); −m g),
    which is LINEAR in the unknowns θ = (m, m c). Stack Δτ = Jᵀ A θ for every pose, solve by
    least squares, and return m and c = (m c) / m. It needs poses with different
    orientations: one pose can't separate c from the direction of g."""
    g = np.asarray(g, float)
    rows, rhs = [], []
    for J, R, dtau in samples:
        A = np.zeros((6, 4))
        A[:3, 1:] = skew(g) @ R
        A[3:, 0] = -g
        rows.append(np.asarray(J, float).T @ A)
        rhs.append(np.asarray(dtau, float))
    theta = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    m = float(theta[0])
    return m, theta[1:] / m
