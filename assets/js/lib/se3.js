// SE(3): rigid transforms in 3D as 4x4 homogeneous matrices (nested arrays).
//
//   T_A_B = | R  t |   pose of {B} in {A}; maps B-coordinates to A-coordinates.
//           | 0  1 |
//
// Rotations come from so3.js. Chains cancel inner frames: T_A_C = T_A_B · T_B_C.

import { mul as mulM, transpose, apply as applyR, add, scale, norm, skew, addM, scaleM, I3, expSO3, logSO3 } from "./so3.js";

export const I4 = () => [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];

export function make(R = I3(), t = [0, 0, 0]) {
  return [[...R[0], t[0]], [...R[1], t[1]], [...R[2], t[2]], [0, 0, 0, 1]];
}
export const rotOf = (T) => [T[0].slice(0, 3), T[1].slice(0, 3), T[2].slice(0, 3)];
export const transOf = (T) => [T[0][3], T[1][3], T[2][3]];
export const trans = (x, y, z) => make(I3(), [x, y, z]);
export const fromR = (R) => make(R);

/** Product of any number of transforms, left to right. */
export const mul = (...Ts) => Ts.reduce((A, B) => mulM(A, B));

/** Closed-form inverse: [Rᵀ, −Rᵀt]. */
export function inv(T) {
  const Rt = transpose(rotOf(T));
  return make(Rt, scale(applyR(Rt, transOf(T)), -1));
}

/** Point (w = 1): rotated and translated. */
export const point = (T, p) => add(applyR(rotOf(T), p), transOf(T));
/** Direction (w = 0): rotated only. */
export const dir = (T, v) => applyR(rotOf(T), v);

/** The V matrix of the SE(3) exponential: t = V v. */
function Vmat(phi) {
  const th = norm(phi), K = skew(phi);
  if (th < 1e-9) return addM(I3(), scaleM(K, 0.5));
  return addM(addM(I3(), scaleM(K, (1 - Math.cos(th)) / th ** 2)), scaleM(mulM(K, K), (th - Math.sin(th)) / th ** 3));
}

/** Twist (φ, v) → T: rotation exp(φ), translation V(φ) v. */
export const expSE3 = ({ phi, v }) => make(expSO3(phi), applyR(Vmat(phi), v));

/** T → twist (φ, v) with T = expSE3. */
export function logSE3(T) {
  const phi = logSO3(rotOf(T));
  const th = norm(phi), K = skew(phi);
  const t = transOf(T);
  if (th < 1e-9) return { phi, v: t };
  const Vinv = addM(addM(I3(), scaleM(K, -0.5)), scaleM(mulM(K, K), (1 - (th * Math.sin(th)) / (2 * (1 - Math.cos(th)))) / th ** 2));
  return { phi, v: applyR(Vinv, t) };
}

/** Screw interpolation: T0 exp(s log(T0⁻¹ T1)). Every point moves along a helix about one fixed line. */
export function screwInterp(T0, T1, s) {
  const { phi, v } = logSE3(mul(inv(T0), T1));
  return mul(T0, expSE3({ phi: scale(phi, s), v: scale(v, s) }));
}

/** Decoupled interpolation: geodesic rotation, straight-line translation. */
export function decoupledInterp(T0, T1, s) {
  const R0 = rotOf(T0);
  const R = mulM(R0, expSO3(scale(logSO3(mulM(transpose(R0), rotOf(T1))), s)));
  const t0 = transOf(T0), t1 = transOf(T1);
  return make(R, add(scale(t0, 1 - s), scale(t1, s)));
}
