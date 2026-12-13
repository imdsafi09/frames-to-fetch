// SE(2): rigid transforms in the plane, as 3x3 homogeneous matrices.
//
//        | cos θ  -sin θ  x |
//   T =  | sin θ   cos θ  y |      T maps points from the child frame to the parent frame.
//        |   0       0    1 |
//
// Matrices are plain nested arrays so they're easy to print and to read in the console.

export const deg = (d) => (d * Math.PI) / 180;
export const toDeg = (r) => (r * 180) / Math.PI;

/** Wrap an angle to (-π, π]. */
export function wrap(a) {
  a = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  return a === -Math.PI ? Math.PI : a;
}

export function rot2(theta) {
  const c = Math.cos(theta), s = Math.sin(theta);
  return [[c, -s], [s, c]];
}

export function se2(theta = 0, x = 0, y = 0) {
  const c = Math.cos(theta), s = Math.sin(theta);
  return [[c, -s, x], [s, c, y], [0, 0, 1]];
}

export const identity = () => se2(0, 0, 0);

/** Matrix product A·B (any compatible sizes). */
export function mul(A, B) {
  return A.map((row) => B[0].map((_, j) => row.reduce((acc, a, k) => acc + a * B[k][j], 0)));
}

/** Chain several transforms left to right: compose(A, B, C) = A·B·C. */
export const compose = (...Ts) => Ts.reduce((acc, T) => mul(acc, T), identity());

/** Inverse of an SE(2) matrix, using Rᵀ (no general matrix inversion needed). */
export function inv(T) {
  const [[c, ms, x], [s]] = T; // ms = -sin θ
  // R^T = [[c, s], [-s, c]],  t' = -R^T t
  return [
    [c, s, -(c * x + s * T[1][2])],
    [ms, c, -(ms * x + c * T[1][2])],
    [0, 0, 1],
  ];
}

/** Apply T to a 2D point [x, y]. */
export function apply(T, [px, py]) {
  return [T[0][0] * px + T[0][1] * py + T[0][2], T[1][0] * px + T[1][1] * py + T[1][2]];
}

/** Rotate a direction vector (ignores translation). */
export function applyDir(T, [vx, vy]) {
  return [T[0][0] * vx + T[0][1] * vy, T[1][0] * vx + T[1][1] * vy];
}

export const angle = (T) => Math.atan2(T[1][0], T[0][0]);
export const trans = (T) => [T[0][2], T[1][2]];

/** {theta, x, y} → matrix, and back. */
export const fromPose = ({ theta, x, y }) => se2(theta, x, y);
export const toPose = (T) => ({ theta: angle(T), x: T[0][2], y: T[1][2] });

/** Interpolate two poses (shortest way round for the angle). */
export function lerpPose(a, b, t) {
  return {
    theta: a.theta + wrap(b.theta - a.theta) * t,
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
  };
}

export const easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
