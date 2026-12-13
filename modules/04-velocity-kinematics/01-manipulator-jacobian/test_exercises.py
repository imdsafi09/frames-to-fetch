"""Tests for Lesson 4.1. Run:  pytest modules/04-velocity-kinematics/01-manipulator-jacobian

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_4_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(41)
D = np.deg2rad
# the six-axis arm of Lessons 2.3, 2.4 and 3.2
SIX = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])
# a SCARA with a prismatic third joint (q3 = how far the quill has moved along z2)
SCARA = np.array([[0, 0.4, 0.35, 0], [0, 0, 0.30, np.pi], [0, 0, 0, 0], [0, 0.06, 0, 0]])
SCARA_KINDS = "RRPR"


# ------------------------------------------------------------------ references, written independently
def frames_ref(q, dh, kinds=None):
    kinds = kinds or "R" * len(dh)
    T = np.eye(4)
    out = [T]
    for (th, d, a, al), k, qi in zip(dh, kinds, q):
        th, d = (th + qi, d) if k == "R" else (th, d + qi)
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])
        out.append(T)
    return out


def fk_ref(q, dh, kinds=None, tool=None):
    T = frames_ref(q, dh, kinds)[-1]
    return T if tool is None else T @ tool


def vee(K):
    return np.array([K[2, 1], K[0, 2], K[1, 0]])


def geometric_ref(q, dh, kinds=None, tool=None, h=1e-6):
    """(ω; v) per joint by central differences: ω from Ṙ Rᵀ, v from ṗ."""
    q = np.asarray(q, float)
    T = fk_ref(q, dh, kinds, tool)
    cols = []
    for e in np.eye(len(q)):
        Tp, Tm = fk_ref(q + h * e, dh, kinds, tool), fk_ref(q - h * e, dh, kinds, tool)
        Rdot = (Tp[:3, :3] - Tm[:3, :3]) / (2 * h)
        cols.append(np.r_[vee(Rdot @ T[:3, :3].T), (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)])
    return np.array(cols).T


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def screws_ref(dh, kinds=None):
    """Screw axes at q = 0 from the DH frames (Lesson 2.4), and M."""
    kinds = kinds or "R" * len(dh)
    F = frames_ref(np.zeros(len(dh)), dh, kinds)
    S = []
    for i, k in enumerate(kinds):
        z, o = F[i][:3, 2], F[i][:3, 3]
        S.append(np.r_[z, -np.cross(z, o)] if k == "R" else np.r_[np.zeros(3), z])
    return np.array(S), F[-1]


def adjoint_ref(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def space_jacobian_ref(q, dh, kinds=None):
    """Space Jacobian from the DH frames: column i = (z; −z × o) for revolute, (0; z) for prismatic."""
    kinds = kinds or "R" * len(dh)
    F = frames_ref(q, dh, kinds)
    cols = []
    for i, k in enumerate(kinds):
        z, o = F[i][:3, 2], F[i][:3, 3]
        cols.append(np.r_[z, -np.cross(z, o)] if k == "R" else np.r_[np.zeros(3), z])
    return np.array(cols).T


def euler_ref(R):
    return np.array([np.arctan2(R[1, 0], R[0, 0]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[2, 1], R[2, 2])])


def rot_zyx(psi, th, phi):
    cz, sz, cy, sy, cx, sx = np.cos(psi), np.sin(psi), np.cos(th), np.sin(th), np.cos(phi), np.sin(phi)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


def random_q(n=6):
    return rng.uniform(-np.pi, np.pi, n)


# ------------------------------------------------------------------ 1. point_velocity
def test_point_velocity_formula():
    w, v, r = rng.normal(size=(3, 3))
    assert np.allclose(call(ex.point_velocity, w, v, r), v + np.cross(w, r))


def test_point_velocity_is_rigid():
    # two points of one body: their velocity difference is perpendicular to the line joining them
    w, v0 = rng.normal(size=(2, 3))
    a, b = rng.normal(size=(2, 3))
    va, vb = (np.asarray(call(ex.point_velocity, w, v0, r)) for r in (a, b))
    assert abs((vb - va) @ (b - a)) < 1e-12
    assert np.allclose(call(ex.point_velocity, np.zeros(3), v0, a), v0)  # no rotation: all points move alike


# ------------------------------------------------------------------ 2. geometric_jacobian
@pytest.mark.parametrize("trial", range(4))
def test_geometric_jacobian_six_axis_arm(trial):
    q = random_q()
    J = np.asarray(call(ex.geometric_jacobian, q, SIX))
    assert J.shape == (6, 6)
    assert np.allclose(J, geometric_ref(q, SIX), atol=1e-7)


def test_geometric_jacobian_with_a_prismatic_joint():
    q = np.array([0.4, -1.1, 0.05, 0.7])
    J = np.asarray(call(ex.geometric_jacobian, q, SCARA, SCARA_KINDS))
    assert J.shape == (6, 4)
    assert np.allclose(J, geometric_ref(q, SCARA, SCARA_KINDS), atol=1e-7)
    assert np.allclose(J[:3, 2], 0)  # a sliding joint doesn't turn the tool
    assert np.allclose(J[3:, 2], [0, 0, -1])  # the quill moves straight down (z2 points down after α = π)


def test_geometric_jacobian_defaults_to_revolute():
    q = random_q()
    assert np.allclose(call(ex.geometric_jacobian, q, SIX), call(ex.geometric_jacobian, q, SIX, "RRRRRR"))


# ------------------------------------------------------------------ 3. shift_reference
def test_shift_reference_to_a_tool_tip():
    tool = np.eye(4)
    tool[:3, 3] = [0.02, -0.01, 0.15]  # a gripper tip 15 cm beyond the flange, a little off-centre
    q = random_q()
    J = np.asarray(call(ex.geometric_jacobian, q, SIX))
    R = fk_ref(q, SIX)[:3, :3]
    Jt = np.asarray(call(ex.shift_reference, J, R @ tool[:3, 3]))
    assert np.allclose(Jt, geometric_ref(q, SIX, tool=tool), atol=1e-7)
    assert np.allclose(Jt[:3], J[:3])


def test_shift_reference_turns_the_space_jacobian_into_the_geometric_one():
    q = random_q()
    Js = space_jacobian_ref(q, SIX)
    p = fk_ref(q, SIX)[:3, 3]
    assert np.allclose(call(ex.shift_reference, Js, p), geometric_ref(q, SIX), atol=1e-7)
    # and back again
    assert np.allclose(call(ex.shift_reference, geometric_ref(q, SIX), -p), Js, atol=1e-7)


# ------------------------------------------------------------------ 4. body_from_space
def test_body_from_space_matches_the_tool_frame_view():
    q = random_q()
    T = fk_ref(q, SIX)
    Jb = np.asarray(call(ex.body_from_space, space_jacobian_ref(q, SIX), T))
    Jg = geometric_ref(q, SIX)
    R = T[:3, :3]
    # body twist = (Rᵀ ω, Rᵀ v_origin): the geometric Jacobian at o_n, rotated into the tool frame
    assert np.allclose(Jb[:3], R.T @ Jg[:3], atol=1e-7)
    assert np.allclose(Jb[3:], R.T @ Jg[3:], atol=1e-7)


# ------------------------------------------------------------------ 5. numerical_body_jacobian
@pytest.mark.parametrize("dh,kinds", [(SIX, None), (SCARA, SCARA_KINDS)])
def test_numerical_body_jacobian(dh, kinds):
    q = random_q(len(dh)) if kinds is None else np.array([0.3, 1.2, 0.04, -0.5])
    fk = lambda qq: fk_ref(qq, dh, kinds)
    Jn = np.asarray(call(ex.numerical_body_jacobian, fk, q))
    T = fk(q)
    Jb = adjoint_ref(np.linalg.inv(T)) @ space_jacobian_ref(q, dh, kinds)
    assert Jn.shape == (6, len(q))
    assert np.allclose(Jn, Jb, atol=1e-6)


# ------------------------------------------------------------------ 6. speed_limit_scale
def test_speed_limit_scale_simple_cases():
    J = np.vstack([np.full((3, 2), 5.0), np.array([[1.0, 0], [0, 1.0], [0, 0]])])  # angular rows are irrelevant
    qd = [np.array([0.1, 0.0]), np.array([0.3, 0.4]), np.array([0.0, 0.2])]  # tool speeds 0.1, 0.5, 0.2
    assert np.isclose(call(ex.speed_limit_scale, [J] * 3, qd, 0.25), 0.5)
    assert call(ex.speed_limit_scale, [J] * 3, qd, 0.5) == pytest.approx(1.0)
    assert call(ex.speed_limit_scale, [J] * 3, qd, 2.0) == pytest.approx(1.0)


def test_speed_limit_scale_on_a_joint_move():
    q0, q1 = D(np.array([0, -90, 90, -90, -90, 0.0])), D(np.array([60, -60, 60, -120, -90, 30.0]))
    s_ = np.linspace(0, 1, 101)
    qs = q0 + np.outer(3 * s_ ** 2 - 2 * s_ ** 3, q1 - q0)  # cubic in time, 1 s long
    qds = np.outer(6 * s_ - 6 * s_ ** 2, q1 - q0)
    Js = [geometric_ref(q, SIX) for q in qs]
    s = call(ex.speed_limit_scale, Js, qds, 0.25)
    peak = max(np.linalg.norm(J[3:] @ qd) for J, qd in zip(Js, qds))
    assert 0 < s < 1 and np.isclose(s * peak, 0.25)


# ------------------------------------------------------------------ 7. jog_rates
def test_jog_rates_base_frame():
    q = D(np.array([10, -80, 100, -110, -90, 20.0]))
    J = geometric_ref(q, SIX)
    R = fk_ref(q, SIX)[:3, :3]
    v, w = np.array([0.05, 0, 0]), np.array([0, 0, 0.1])
    qd = np.asarray(call(ex.jog_rates, J, R, v, w))
    assert qd.shape == (6,)
    assert np.allclose(J @ qd, np.r_[w, v])


def test_jog_rates_tool_frame():
    q = D(np.array([10, -80, 100, -110, -90, 20.0]))
    J = geometric_ref(q, SIX)
    R = fk_ref(q, SIX)[:3, :3]
    qd = np.asarray(call(ex.jog_rates, J, R, [0, 0, 0.03], frame="tool"))  # straight out along the tool's z
    V = J @ qd
    assert np.allclose(V[:3], 0) and np.allclose(V[3:], 0.03 * R[:, 2])
    # a pure spin about the tool's own z: the tool point stays put
    qd = np.asarray(call(ex.jog_rates, J, R, [0, 0, 0], [0, 0, 0.5], frame="tool"))
    assert np.allclose((J @ qd)[3:], 0) and np.allclose((J @ qd)[:3], 0.5 * R[:, 2])


def test_jog_rates_damped_and_errors():
    J = rng.normal(size=(6, 7))
    R = np.eye(3)
    v, w = rng.normal(size=(2, 3))
    qd = np.asarray(call(ex.jog_rates, J, R, v, w, lam=0.2))
    alt = np.linalg.solve(J.T @ J + 0.04 * np.eye(7), J.T @ np.r_[w, v])
    assert np.allclose(qd, alt)
    with pytest.raises(ValueError):
        call(ex.jog_rates, J, R, v, w, frame="world")


# ------------------------------------------------------------------ 8. euler_zyx_rate_matrix
@pytest.mark.parametrize("trial", range(3))
def test_euler_rate_matrix_against_finite_differences(trial):
    eta = rng.uniform(-1.3, 1.3, 3)
    eta_dot = rng.normal(size=3)
    h = 1e-6
    R = rot_zyx(*eta)
    Rdot = (rot_zyx(*(eta + h * eta_dot)) - rot_zyx(*(eta - h * eta_dot))) / (2 * h)
    E = np.asarray(call(ex.euler_zyx_rate_matrix, eta))
    assert E.shape == (3, 3)
    assert np.allclose(E @ eta_dot, vee(Rdot @ R.T), atol=1e-8)


def test_euler_rate_matrix_singular_at_pitch_90():
    for th in (0.0, 0.7, 1.4, np.pi / 2):
        E = np.asarray(call(ex.euler_zyx_rate_matrix, [0.3, th, -0.2]))
        assert np.isclose(abs(np.linalg.det(E)), abs(np.cos(th)), atol=1e-12)


# ------------------------------------------------------------------ 9. analytic_jacobian
def test_analytic_jacobian_predicts_euler_rates():
    q = D(np.array([20, -70, 80, -40, 60, 10.0]))
    J = geometric_ref(q, SIX)
    T = fk_ref(q, SIX)
    eta = euler_ref(T[:3, :3])
    JA = np.asarray(call(ex.analytic_jacobian, J, eta))
    qd = rng.normal(size=6)
    h = 1e-6
    deta = (euler_ref(fk_ref(q + h * qd, SIX)[:3, :3]) - euler_ref(fk_ref(q - h * qd, SIX)[:3, :3])) / (2 * h)
    assert JA.shape == (6, 6)
    assert np.allclose(JA[:3] @ qd, deta, atol=1e-6)
    assert np.allclose(JA[3:], J[3:])


def test_analytic_jacobian_blows_up_near_pitch_90():
    J = geometric_ref(D(np.array([20, -70, 80, -40, 60, 10.0])), SIX)
    big = [np.abs(np.asarray(call(ex.analytic_jacobian, J, [0.2, th, 0.1]))).max() for th in (1.0, 1.5, 1.57, 1.5707)]
    assert all(b > a for a, b in zip(big, big[1:]))
    assert big[-1] > 1e3 * big[0]
