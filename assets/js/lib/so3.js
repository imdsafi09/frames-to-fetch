// SO(3): 3D rotations as 3x3 matrices (nested arrays), plus small vector helpers.
//
// A rotation matrix ᴬR_B has the axes of {B}, written in {A}, as its columns.

export const deg = (d) => (d * Math.PI) / 180;
export const toDeg = (r) => (r * 180) / Math.PI;

// ------------------------------------------------------------------ vectors
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a) => {
  const n = norm(a);
  return n < 1e-12 ? [1, 0, 0] : scale(a, 1 / n);
};

// ------------------------------------------------------------------ matrices
export const I3 = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

export function rotx(t) {
  const c = Math.cos(t), s = Math.sin(t);
  return [[1, 0, 0], [0, c, -s], [0, s, c]];
}
export function roty(t) {
  const c = Math.cos(t), s = Math.sin(t);
  return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
}
export function rotz(t) {
  const c = Math.cos(t), s = Math.sin(t);
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
}
export const rotAbout = (axis, t) => ({ x: rotx, y: roty, z: rotz })[axis](t);

export function mul(A, B) {
  return A.map((row) => B[0].map((_, j) => row.reduce((acc, a, k) => acc + a * B[k][j], 0)));
}
export const compose = (...Rs) => Rs.reduce((acc, R) => mul(acc, R), I3());
export const transpose = (A) => A[0].map((_, j) => A.map((row) => row[j]));
export const apply = (R, v) => R.map((row) => dot(row, v));
export const col = (R, j) => [R[0][j], R[1][j], R[2][j]];
export const fromCols = (a, b, c) => [[a[0], b[0], c[0]], [a[1], b[1], c[1]], [a[2], b[2], c[2]]];
export const addM = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
export const scaleM = (A, k) => A.map((r) => r.map((v) => v * k));

export function det(R) {
  return dot(col(R, 0), cross(col(R, 1), col(R, 2)));
}

/** Frobenius norm of RᵀR − I: zero for a true rotation. */
export function orthoError(R) {
  const E = addM(mul(transpose(R), R), scaleM(I3(), -1));
  return Math.sqrt(E.flat().reduce((a, v) => a + v * v, 0));
}

/** [w]× so that skew(w)·v = w × v. */
export const skew = ([x, y, z]) => [[0, -z, y], [z, 0, -x], [-y, x, 0]];

/** Rodrigues: rotation by angle t about unit axis k. */
export function axisAngle(k, t) {
  k = normalize(k);
  const K = skew(k);
  return addM(addM(I3(), scaleM(K, Math.sin(t))), scaleM(mul(K, K), 1 - Math.cos(t)));
}

/** Exponential map: rotation vector w (axis·angle) → R. */
export function expSO3(w) {
  const t = norm(w);
  return t < 1e-12 ? addM(I3(), skew(w)) : axisAngle(w, t);
}

/** Inverse of Rodrigues: R → { axis, angle } with angle in [0, π]. */
export function toAxisAngle(R) {
  const c = Math.min(1, Math.max(-1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2));
  const t = Math.acos(c);
  if (t < 1e-9) return { axis: [0, 0, 1], angle: 0 };
  if (Math.PI - t < 1e-6) {
    // Near π the skew part vanishes; use (R + I)/2 = k kᵀ instead.
    const B = scaleM(addM(R, I3()), 0.5);
    const i = [0, 1, 2].reduce((a, b) => (B[b][b] > B[a][a] ? b : a), 0);
    return { axis: normalize(col(B, i)), angle: t };
  }
  const axis = scale([R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]], 1 / (2 * Math.sin(t)));
  return { axis: normalize(axis), angle: t };
}

/** Gram–Schmidt re-orthonormalisation (keeps column 1's direction). */
export function orthonormalize(R) {
  const x = normalize(col(R, 0));
  const y = normalize(sub(col(R, 1), scale(x, dot(x, col(R, 1)))));
  return fromCols(x, y, cross(x, y));
}

/** Log map: R → rotation vector θk̂ (|θ| ≤ π). */
export function logSO3(R) {
  const { axis, angle } = toAxisAngle(R);
  return scale(axis, angle);
}

/** Angle (rad, [0, π]) of the rotation taking R1 to R2. */
export function angleBetween(R1, R2) {
  return toAxisAngle(mul(transpose(R1), R2)).angle;
}

// ------------------------------------------------------------------ Euler angles
/**
 * Euler angles for any 3-letter sequence, e.g. "ZYX", "XYZ", "ZXZ".
 * Intrinsic (rotating axes, read left to right): R = R_a1(q1) R_a2(q2) R_a3(q3).
 * Extrinsic (fixed axes, applied a1 then a2 then a3): R = R_a3(q3) R_a2(q2) R_a1(q1).
 */
export function eulerToR(seq, [q1, q2, q3], intrinsic = true) {
  const [a1, a2, a3] = seq.toLowerCase();
  const [A, B, C] = [rotAbout(a1, q1), rotAbout(a2, q2), rotAbout(a3, q3)];
  return intrinsic ? mul(A, mul(B, C)) : mul(C, mul(B, A));
}

/** Aerospace yaw–pitch–roll: R = Rz(ψ) Ry(θ) Rx(φ). */
export const yprToR = (yaw, pitch, roll) => eulerToR("ZYX", [yaw, pitch, roll]);

/**
 * R → (yaw, pitch, roll) for the ZYX sequence, pitch in [−π/2, π/2].
 * At gimbal lock (cos pitch ≈ 0) only yaw ∓ roll is defined: roll is set to 0.
 */
export function RtoYPR(R, eps = 1e-6) {
  const pitch = Math.atan2(-R[2][0], Math.hypot(R[0][0], R[1][0]));
  if (Math.abs(Math.cos(pitch)) < eps) {
    // Only φ − ψ (pitch = +90°) or φ + ψ (pitch = −90°) is defined. With roll = 0,
    // both cases reduce to R[0][1] = −sin ψ and R[1][1] = cos ψ.
    return { yaw: Math.atan2(-R[0][1], R[1][1]), pitch, roll: 0, locked: true };
  }
  return { yaw: Math.atan2(R[1][0], R[0][0]), pitch, roll: Math.atan2(R[2][1], R[2][2]), locked: false };
}

/**
 * Body-frame Euler-rate matrix J(q): ω_b = J(q) q̇ for an intrinsic sequence.
 * Columns: Rᵀ_a3 Rᵀ_a2 e_a1,  Rᵀ_a3 e_a2,  e_a3.  |det J| → 0 at gimbal lock.
 */
export function eulerRateMatrix(seq, [q1, q2, q3]) {
  const [a1, a2, a3] = seq.toLowerCase();
  const e = (a) => ({ x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1] })[a];
  const R2t = transpose(rotAbout(a2, q2)), R3t = transpose(rotAbout(a3, q3));
  return fromCols(apply(R3t, apply(R2t, e(a1))), apply(R3t, e(a2)), e(a3));
}

/** Spherical interpolation from R0 to R1 (used for smooth animation). */
export function slerpR(R0, R1, k) {
  const { axis, angle } = toAxisAngle(mul(transpose(R0), R1));
  return mul(R0, axisAngle(axis, angle * k));
}
