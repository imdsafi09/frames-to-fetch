"""Lesson 5.4 reference solutions: what a physics engine does inside, in a few lines of numpy.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* SI units. Planar problems use x horizontal and y up; gravity is g = (0, −9.81).
* Penetration depth d is positive when two bodies overlap (d = −gap), and ḋ is its rate.
* A contact force is split into a normal part f_n (pushing the bodies apart, never pulling) and a
  tangential (friction) part f_t.
* MuJoCo's contact parameters are solref = (timeconst, dampratio); see exercise 5.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. Penalty contact: a spring and a damper that only push
def penalty_contact_force(depth, depth_rate, k, c):
    """Normal contact force of a penalty (spring–damper) contact:
        f_n = max(0, k d + c ḋ)   while d > 0,   and 0 when the bodies are apart (d ≤ 0).
    The max(0, ·) stops the damper from pulling the bodies together as they separate."""
    if depth <= 0:
        return 0.0
    return max(0.0, k * depth + c * depth_rate)


# --------------------------------------------------------------------------
# 2. Coulomb friction, smoothed
def regularized_friction(v_t, f_n, mu, v_eps=1e-3):
    """Friction force opposing the sliding velocity v_t (a scalar or a vector), with magnitude
    μ f_n once sliding, smoothed near v_t = 0 so the force is continuous:
        f_t = −μ f_n v_t / sqrt(|v_t|² + v_eps²).
    Real Coulomb friction jumps from −μ f_n to +μ f_n at v_t = 0; the smoothing lets a little creep
    replace true sticking."""
    v = np.asarray(v_t, float)
    return -mu * f_n * v / np.sqrt(np.sum(v * v) + v_eps**2)


# --------------------------------------------------------------------------
# 3. One engine step for a particle over the ground
def particle_step(p, v, m, h, k, c, mu, g=9.81, v_eps=1e-3):
    """(p, v) after one semi-implicit Euler step of a planar particle (position p = (x, y),
    velocity v) above the ground y = 0: gravity, a penalty normal force (exercise 1, with depth
    d = −y and ḋ = −v_y) and smoothed friction on v_x (exercise 2), all from the state at the
    start of the step. Velocity first, then position with the new velocity."""
    p, v = np.asarray(p, float), np.asarray(v, float)
    fn = penalty_contact_force(-p[1], -v[1], k, c)
    ft = regularized_friction(v[0], fn, mu, v_eps) if fn > 0 else 0.0
    a = np.array([ft / m, fn / m - g])
    v_new = v + h * a
    return p + h * v_new, v_new


# --------------------------------------------------------------------------
# 4. An impulse-based collision
def impulse_collision(v, n, e, mu):
    """The velocity of a point mass just after it hits a fixed surface with unit normal n
    (pointing out of the surface), with restitution e and Coulomb friction μ, treated as an
    instantaneous impulse. Only if v_n = v·n < 0 (approaching): the normal velocity becomes
    −e v_n, which takes a normal impulse (per unit mass) j_n = −(1 + e) v_n; friction can then
    remove up to μ j_n of the tangential velocity v_t, but never reverse it:
        v_t' = v_t · max(0, 1 − μ j_n / |v_t|).
    Otherwise v is returned unchanged."""
    v, n = np.asarray(v, float), np.asarray(n, float)
    vn = v @ n
    if vn >= 0:
        return v.copy()
    vt = v - vn * n
    jn = -(1 + e) * vn
    s = np.linalg.norm(vt)
    vt_new = vt * max(0.0, 1 - mu * jn / s) if s > 0 else vt
    return vt_new - e * vn * n


# --------------------------------------------------------------------------
# 5. MuJoCo's solref as a spring and damper
def solref_to_spring(timeconst, dampratio, m):
    """(k, c): the stiffness and damping of the mass–spring–damper that MuJoCo's contact
    parameters solref = (timeconst, dampratio) describe, for an effective mass m (ignoring the
    impedance factor): natural frequency ω = 1 / (timeconst · dampratio), damping ratio ζ = dampratio,
        k = m ω²,   c = 2 ζ ω m = 2 m / timeconst."""
    w = 1.0 / (timeconst * dampratio)
    return m * w * w, 2.0 * dampratio * w * m


# --------------------------------------------------------------------------
# 6. Bounce and contact time of a spring–damper contact
def bounce_from_damping(zeta, omega):
    """(e, t_c): coefficient of restitution and contact duration of a linear spring–damper contact
    with damping ratio ζ and natural frequency ω, from the half-period of the damped oscillation:
        ω_d = ω √(1 − ζ²),   t_c = π / ω_d,   e = exp(−ζ π / √(1 − ζ²)).
    For ζ ≥ 1 the contact never springs back: return (0.0, inf)."""
    if zeta >= 1:
        return 0.0, np.inf
    s = np.sqrt(1 - zeta**2)
    return float(np.exp(-zeta * np.pi / s)), float(np.pi / (omega * s))


# --------------------------------------------------------------------------
# 7. A joint as a constraint: the force in a pendulum's rod
def rod_constraint_force(p, v, m, g=(0.0, -9.81)):
    """The force the rod exerts on a pendulum bob at p (relative to the pivot) moving at v, in
    MAXIMAL coordinates: the bob is a free particle and the rod is the constraint
    C = ½ (p·p − L²) = 0. Keeping C̈ = v·v + p·a = 0 with a = g + f/m and f = μ p (along the rod):
        μ = −m (v·v + p·g) / (p·p),   f = μ p.
    At rest hanging straight down this is just the weight, upwards."""
    p, v, gv = np.asarray(p, float), np.asarray(v, float), np.asarray(g, float)
    mu = -m * (v @ v + p @ gv) / (p @ p)
    return mu * p


# --------------------------------------------------------------------------
# 8. Keeping the constraint from drifting: Baumgarte stabilisation
def constrained_pendulum_step(p, v, m, L, h, beta, g=(0.0, -9.81)):
    """(p, v) after one semi-implicit Euler step of the maximal-coordinate pendulum, with a rod
    force chosen so that the constraint error obeys C̈ + 2β Ċ + β² C = 0 instead of C̈ = 0, where
    C = ½ (p·p − L²) and Ċ = p·v (β = 0 is exercise 7 exactly):
        μ = −m (v·v + p·g + 2β p·v + β² C) / (p·p),   a = g + μ p / m.
    Integration errors make the rod length drift; β pulls it back."""
    p, v, gv = np.asarray(p, float), np.asarray(v, float), np.asarray(g, float)
    C = 0.5 * (p @ p - L * L)
    mu = -m * (v @ v + p @ gv + 2 * beta * (p @ v) + beta**2 * C) / (p @ p)
    v_new = v + h * (gv + mu * p / m)
    return p + h * v_new, v_new


# --------------------------------------------------------------------------
# 9. The friction cone
def project_friction_cone(f, mu):
    """The point of the friction cone {|f_t| ≤ μ f_n} closest to the contact force f = (f_t1, f_t2, f_n)
    (normal component LAST). Engines' contact solvers apply this projection over and over:
      * inside the cone (|f_t| ≤ μ f_n): unchanged;
      * in the "polar" cone (μ |f_t| ≤ −f_n): the tip, f = 0;
      * otherwise onto the cone's surface:
            f_n' = (f_n + μ |f_t|) / (1 + μ²),   f_t' = μ f_n' f_t / |f_t|."""
    f = np.asarray(f, float)
    ft, fn = f[:2], f[2]
    s = np.linalg.norm(ft)
    if s <= mu * fn:
        return f.copy()
    if mu * s <= -fn:
        return np.zeros(3)
    fn2 = (fn + mu * s) / (1 + mu * mu)
    return np.concatenate([mu * fn2 * ft / s, [fn2]])
