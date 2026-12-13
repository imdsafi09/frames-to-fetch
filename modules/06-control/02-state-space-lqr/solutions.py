"""Lesson 6.2 reference solutions: state space, stability and LQR, on an inverted pendulum on a cart.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* The cart-pole: a cart of mass M on a straight track, pushed by a horizontal force u, carries a
  pole whose mass m sits at distance l from the pivot (a point mass on a light rod). b is the
  cart's viscous friction. The state is
      s = (x, ẋ, θ, θ̇):  cart position (m), cart velocity, pole angle from UPRIGHT (rad,
      positive when the pole leans towards +x), pole angular velocity.
* A linear system is ẋ = A x + B u (continuous time) or x_{k+1} = A_d x_k + B_d u_k (discrete
  time, a sample every dt with u held constant in between).
* State feedback is u = −K x. Gains K are row vectors (shape (1, n)) for a single input.
* numpy only; no scipy needed.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. The nonlinear cart-pole
def cartpole_dynamics(s, u, M=1.0, m=0.2, l=0.5, b=0.1, g=9.81):
    """The time derivative of s = (x, ẋ, θ, θ̇) for force u. From Lagrange's equations:
        (M + m) ẍ + m l cos θ θ̈ = u − b ẋ + m l θ̇² sin θ
        m l cos θ ẍ + m l² θ̈    = m g l sin θ
    Solve this 2 × 2 linear system for (ẍ, θ̈) and return (ẋ, ẍ, θ̇, θ̈)."""
    x, xd, th, thd = s
    c, sn = np.cos(th), np.sin(th)
    Mm = np.array([[M + m, m * l * c], [m * l * c, m * l * l]])
    rhs = np.array([u - b * xd + m * l * thd**2 * sn, m * g * l * sn])
    xdd, thdd = np.linalg.solve(Mm, rhs)
    return np.array([xd, xdd, thd, thdd])


# --------------------------------------------------------------------------
# 2. Linearising numerically
def linearize(f, x0, u0, eps=1e-6):
    """(A, B), the Jacobians of ẋ = f(x, u) at (x0, u0), by central differences:
        A[:, j] = (f(x0 + ε e_j, u0) − f(x0 − ε e_j, u0)) / (2ε),   and likewise B from u.
    u0 may be a scalar (then B has one column) or a vector. A is (n, n) and B is (n, m)."""
    x0 = np.asarray(x0, float)
    u0 = np.atleast_1d(np.asarray(u0, float))
    n, k = len(x0), len(u0)
    call = lambda x, u: np.asarray(f(x, u if k > 1 else u[0]), float)
    A, B = np.zeros((n, n)), np.zeros((n, k))
    for j in range(n):
        d = np.zeros(n); d[j] = eps
        A[:, j] = (call(x0 + d, u0) - call(x0 - d, u0)) / (2 * eps)
    for j in range(k):
        d = np.zeros(k); d[j] = eps
        B[:, j] = (call(x0, u0 + d) - call(x0, u0 - d)) / (2 * eps)
    return A, B


# --------------------------------------------------------------------------
# 3. The linearised cart-pole, by hand
def cartpole_AB(M=1.0, m=0.2, l=0.5, b=0.1, g=9.81):
    """(A, B) of the cart-pole linearised about upright (s = 0, u = 0). With sin θ ≈ θ,
    cos θ ≈ 1 and θ̇² ≈ 0 the equations of exercise 1 give
        ẍ = (u − b ẋ − m g θ) / M
        θ̈ = (−(u − b ẋ) + (M + m) g θ) / (M l)
    so A = [[0, 1, 0, 0], [0, −b/M, −m g/M, 0], [0, 0, 0, 1], [0, b/(M l), (M + m) g/(M l), 0]]
    and B = [[0], [1/M], [0], [−1/(M l)]]."""
    A = np.array([
        [0, 1, 0, 0],
        [0, -b / M, -m * g / M, 0],
        [0, 0, 0, 1],
        [0, b / (M * l), (M + m) * g / (M * l), 0],
    ], float)
    B = np.array([[0], [1 / M], [0], [-1 / (M * l)]], float)
    return A, B


# --------------------------------------------------------------------------
# 4. Stability from the eigenvalues
def is_stable(A, discrete=False):
    """True if ẋ = A x is asymptotically stable: every eigenvalue has a negative real part.
    For a discrete-time system x_{k+1} = A x_k (discrete=True): every eigenvalue lies strictly
    inside the unit circle, |λ| < 1."""
    lam = np.linalg.eigvals(np.asarray(A, float))
    if discrete:
        return bool(np.all(np.abs(lam) < 1))
    return bool(np.all(lam.real < 0))


# --------------------------------------------------------------------------
# 5. Controllability
def controllability_matrix(A, B):
    """The controllability matrix  C = [B, A B, A² B, …, A^(n−1) B]  (shape (n, n·m)).
    The system can be steered between any two states exactly when C has rank n."""
    A, B = np.asarray(A, float), np.asarray(B, float).reshape(len(A), -1)
    blocks, AkB = [], B
    for _ in range(len(A)):
        blocks.append(AkB)
        AkB = A @ AkB
    return np.hstack(blocks)


# --------------------------------------------------------------------------
# 6. Pole placement: Ackermann's formula
def place_poles(A, B, poles):
    """The gain K (shape (1, n)) that gives A − B K the desired closed-loop poles, for a single
    input, by Ackermann's formula:
        K = [0 … 0 1] C⁻¹ φ(A),    φ(A) = A^n + a₁ A^(n−1) + … + a_n I,
    where s^n + a₁ s^(n−1) + … + a_n = Π (s − p_i) is the desired characteristic polynomial
    (np.poly gives its coefficients; take the real part) and C is the controllability matrix."""
    A, B = np.asarray(A, float), np.asarray(B, float).reshape(len(A), 1)
    n = len(A)
    a = np.real(np.poly(poles))  # [1, a1, ..., an]
    phi = np.zeros((n, n))
    for c in a:
        phi = phi @ A + c * np.eye(n)  # Horner: ((A + a1 I) A + a2 I) A + ...
    C = controllability_matrix(A, B)
    e = np.zeros((1, n)); e[0, -1] = 1.0
    return e @ np.linalg.solve(C, phi)


# --------------------------------------------------------------------------
# 7. LQR in continuous time
def lqr(A, B, Q, R):
    """The infinite-horizon LQR gain: minimise ∫ (xᵀ Q x + uᵀ R u) dt with u = −K x.
    P solves the algebraic Riccati equation  Aᵀ P + P A − P B R⁻¹ Bᵀ P + Q = 0, and K = R⁻¹ Bᵀ P.
    Solve it with the Hamiltonian matrix
        H = [[A, −B R⁻¹ Bᵀ], [−Q, −Aᵀ]]   (2n × 2n):
    take the n eigenvectors of H whose eigenvalues have negative real parts, stack them as columns
    [X₁; X₂] (X₁ the top n rows), and P = Re(X₂ X₁⁻¹). Return (K, P), K of shape (m, n)."""
    A, B = np.asarray(A, float), np.asarray(B, float).reshape(len(A), -1)
    Q, R = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(R, float))
    n = len(A)
    Ri = np.linalg.inv(R)
    H = np.block([[A, -B @ Ri @ B.T], [-Q, -A.T]])
    lam, V = np.linalg.eig(H)
    Vs = V[:, lam.real < 0]
    X1, X2 = Vs[:n], Vs[n:]
    P = np.real(X2 @ np.linalg.inv(X1))
    P = 0.5 * (P + P.T)
    return Ri @ B.T @ P, P


# --------------------------------------------------------------------------
# 8. From continuous to discrete time
def discretize(A, B, dt):
    """(A_d, B_d) of the zero-order-hold discretisation: x_{k+1} = A_d x_k + B_d u_k when u is
    held constant over each sample of length dt:
        A_d = e^{A dt},   B_d = ∫₀^dt e^{A τ} dτ B,
    both read off one matrix exponential of the augmented matrix
        exp([[A, B], [0, 0]] dt) = [[A_d, B_d], [0, I]].
    Compute the exponential yourself by scaling and squaring: divide the matrix by 2^s so its norm
    is below 1/2, sum the Taylor series e^X ≈ Σ_{k=0}^{12} X^k / k!, then square the result s times."""
    A, B = np.asarray(A, float), np.asarray(B, float).reshape(len(A), -1)
    n, k = B.shape
    Maug = np.zeros((n + k, n + k))
    Maug[:n, :n], Maug[:n, n:] = A * dt, B * dt
    norm = np.linalg.norm(Maug, np.inf)
    s = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0 else 0
    X = Maug / 2**s
    E, term = np.eye(n + k), np.eye(n + k)
    for j in range(1, 13):
        term = term @ X / j
        E = E + term
    for _ in range(s):
        E = E @ E
    return E[:n, :n], E[:n, n:]


# --------------------------------------------------------------------------
# 9. LQR in discrete time: the Riccati recursion
def dlqr(Ad, Bd, Q, R, tol=1e-10, max_iter=100000):
    """The infinite-horizon discrete LQR gain: minimise Σ (x_kᵀ Q x_k + u_kᵀ R u_k) with
    u_k = −K x_k. Start from P = Q and iterate the Riccati recursion (dynamic programming,
    stepping backwards in time) until P stops changing (max |ΔP| < tol · max(1, max |P|)):
        K = (R + Bᵀ P B)⁻¹ Bᵀ P A
        P ← Q + Aᵀ P (A − B K)
    Return (K, P), K of shape (m, n)."""
    A, B = np.asarray(Ad, float), np.asarray(Bd, float).reshape(len(Ad), -1)
    Q, R = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(R, float))
    P = Q.copy()
    for _ in range(max_iter):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        Pn = 0.5 * (Pn + Pn.T)
        done = np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(Pn)))
        P = Pn
        if done:
            break
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P
