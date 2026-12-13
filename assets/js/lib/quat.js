// Unit quaternions as [w, x, y, z] (scalar first, Hamilton convention: ij = k).
//
// A unit quaternion q = [cos θ/2, sin θ/2 k] rotates by θ about the unit axis k:
//   v' = q ⊗ (0, v) ⊗ q*,   and q, −q are the same rotation.
// Composition follows matrices: q_AC = q_AB ⊗ q_BC  ⇔  R_AC = R_AB R_BC.

import { cross, dot, norm, normalize, scale } from "./so3.js";

export const qId = () => [1, 0, 0, 0];
export const qDot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
export const qNorm = (q) => Math.hypot(q[0], q[1], q[2], q[3]);
export const qScale = (q, k) => q.map((v) => v * k);
export const qAdd = (p, q) => p.map((v, i) => v + q[i]);
export const qNeg = (q) => q.map((v) => -v);
export const qConj = (q) => [q[0], -q[1], -q[2], -q[3]];
export const qNormalize = (q) => qScale(q, 1 / qNorm(q));

/** Hamilton product p ⊗ q = (ab − u·v, a v + b u + u × v). */
export function qMul(p, q) {
  const u = p.slice(1), v = q.slice(1);
  const c = cross(u, v);
  return [p[0] * q[0] - dot(u, v), p[0] * v[0] + q[0] * u[0] + c[0], p[0] * v[1] + q[0] * u[1] + c[1], p[0] * v[2] + q[0] * u[2] + c[2]];
}

export function qFromAxisAngle(axis, angle) {
  const k = normalize(axis), s = Math.sin(angle / 2);
  return [Math.cos(angle / 2), k[0] * s, k[1] * s, k[2] * s];
}

/** { axis, angle } with angle in [0, 2π): the angle a quaternion *says* (q and −q give θ and 2π − θ). */
export function qToAxisAngle(q) {
  const n = norm(q.slice(1));
  if (n < 1e-12) return { axis: [0, 0, 1], angle: q[0] >= 0 ? 0 : 2 * Math.PI };
  return { axis: scale(q.slice(1), 1 / n), angle: 2 * Math.atan2(n, q[0]) };
}

/** Rotate a 3-vector: q ⊗ (0, v) ⊗ q*. */
export const qRotate = (q, v) => qMul(qMul(q, [0, ...v]), qConj(q)).slice(1);

export function qToR([w, x, y, z]) {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}

/** Shepperd's method; returns the w ≥ 0 representative. */
export function qFromR(R) {
  const t = R[0][0] + R[1][1] + R[2][2];
  const cand = [1 + t, 1 + R[0][0] - R[1][1] - R[2][2], 1 - R[0][0] + R[1][1] - R[2][2], 1 - R[0][0] - R[1][1] + R[2][2]];
  const i = cand.indexOf(Math.max(...cand));
  const s = 2 * Math.sqrt(cand[i]);
  const q = [
    [s / 4, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s],
    [(R[2][1] - R[1][2]) / s, s / 4, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s],
    [(R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, s / 4, (R[1][2] + R[2][1]) / s],
    [(R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, s / 4],
  ][i];
  return q[0] < 0 ? qNeg(q) : q;
}

/** Angle (rad, [0, π]) of the rotation between two orientations. */
export const qAngle = (p, q) => 2 * Math.acos(Math.min(1, Math.abs(qDot(p, q))));

/** SLERP; with shortest = false it follows whatever sign q1 has (the classic bug). */
export function qSlerp(q0, q1, s, shortest = true) {
  let d = qDot(q0, q1);
  if (shortest && d < 0) {
    q1 = qNeg(q1);
    d = -d;
  }
  if (d > 0.9995) return qNlerp(q0, q1, s);
  const om = Math.acos(Math.max(-1, Math.min(1, d)));
  const a = Math.sin((1 - s) * om) / Math.sin(om), b = Math.sin(s * om) / Math.sin(om);
  return qAdd(qScale(q0, a), qScale(q1, b));
}

/** Normalised linear interpolation (no sign check: pass a continuous q1). */
export const qNlerp = (q0, q1, s) => qNormalize(qAdd(qScale(q0, 1 - s), qScale(q1, s)));

/** log of a unit quaternion: the 3-vector (θ/2) k, half the rotation vector. */
export function qLog(q) {
  const n = norm(q.slice(1));
  return n < 1e-12 ? [0, 0, 0] : scale(q.slice(1), Math.atan2(n, q[0]) / n);
}

/** exp of a 3-vector u: (cos |u|, sin |u| û). */
export function qExp(u) {
  const t = norm(u);
  return t < 1e-12 ? [1, ...u] : [Math.cos(t), ...scale(u, Math.sin(t) / t)];
}

/** Flip signs so that neighbours have a non-negative dot product. */
export function qContinuous(qs) {
  const out = [qs[0]];
  for (let i = 1; i < qs.length; i++) out.push(qDot(out[i - 1], qs[i]) < 0 ? qNeg(qs[i]) : qs[i]);
  return out;
}

/** SQUAD control points s_i for continuous keyframes Q (endpoints: s = q). */
export function squadControls(Q) {
  return Q.map((q, i) => {
    if (i === 0 || i === Q.length - 1) return q;
    const qi = qConj(q);
    const a = qLog(qMul(qi, Q[i + 1])), b = qLog(qMul(qi, Q[i - 1]));
    return qMul(q, qExp(scale([a[0] + b[0], a[1] + b[1], a[2] + b[2]], -0.25)));
  });
}

/** SQUAD on segment i (Q continuous, S from squadControls), h ∈ [0, 1]. */
export function squad(Q, S, i, h) {
  return qSlerp(qSlerp(Q[i], Q[i + 1], h, false), qSlerp(S[i], S[i + 1], h, false), 2 * h * (1 - h), false);
}

/** Body angular velocity (rad/s) taking q0 to q1 in time dt: q1 = q0 ⊗ exp(ω dt / 2). */
export function qBodyRate(q0, q1, dt) {
  let r = qMul(qConj(q0), q1);
  if (r[0] < 0) r = qNeg(r);
  return scale(qLog(r), 2 / dt);
}
