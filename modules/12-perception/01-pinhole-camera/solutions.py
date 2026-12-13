"""Lesson 12.1 reference solutions: the pinhole camera model and projection.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* The world frame has z up, as everywhere in this course.
* The camera frame is the computer-vision one (OpenCV, ROS "optical" frames): x to the right of the image,
  y down the image, z forward along the optical axis.
* Extrinsics (R, t) map world points into the camera frame: X_c = R X_w + t. The camera centre in the world is
  C = -R^T t. (R, t) is the camera's pose inverted: the world as seen from the camera.
* K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]] holds the intrinsics, in pixels. Pixel (u, v) has u to the right
  and v down; (0, 0) is the centre of the top-left pixel, so the centre of a W x H image is ((W-1)/2, (H-1)/2).
* Points are arrays of rows: (N, 3) world points, (N, 2) pixels. Normalized image coordinates are
  (x, y) = (X_c / Z_c, Y_c / Z_c): where the point lands on an image plane at distance 1.
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# 1. Homogeneous coordinates
def to_homogeneous(x):
    """(N, d) points -> (N, d+1) with a 1 appended to each row."""
    x = np.atleast_2d(np.asarray(x, float))
    return np.hstack([x, np.ones((len(x), 1))])


# --------------------------------------------------------------------------
# 2. ... and back
def from_homogeneous(xh):
    """(N, d+1) homogeneous points -> (N, d): divide by the last coordinate."""
    xh = np.atleast_2d(np.asarray(xh, float))
    return xh[:, :-1] / xh[:, -1:]


# --------------------------------------------------------------------------
# 3. Focal length in pixels
def intrinsics_from_sensor(f_mm, pixel_um, width, height):
    """K for a lens of focal length f_mm on a sensor with square pixels pixel_um wide, W x H pixels.

    The principal point is the centre of the image, ((W-1)/2, (H-1)/2), and there is no skew.
    """
    f = f_mm * 1000.0 / pixel_um
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------
# 4. Pointing a camera
def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Extrinsics (R, t) of a camera at `eye` looking at `target`, with the world's `up` pointing up the image.

    The camera's z axis points at the target, its x axis to the right (z x up), its y axis down (z x x).
    The rows of R are those axes in world coordinates; t = -R eye.
    """
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ eye


# --------------------------------------------------------------------------
# 5. Projection
def project(K, R, t, X):
    """Project (N, 3) world points. Returns (uv, depth): (N, 2) pixels and the (N,) depths Z_c.

    Points with Z_c <= 0 are behind the camera (or in its plane): their pixels are nan.
    """
    Xc = np.atleast_2d(np.asarray(X, float)) @ np.asarray(R).T + np.asarray(t)
    z = Xc[:, 2]
    uvw = Xc @ np.asarray(K).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:]
    uv[z <= 0] = np.nan
    return uv, z


# --------------------------------------------------------------------------
# 6. The projection matrix
def projection_matrix(K, R, t):
    """P = K [R | t], the 3 x 4 matrix with lambda (u, v, 1) = P (X, Y, Z, 1)."""
    return np.asarray(K) @ np.hstack([np.asarray(R), np.asarray(t, float).reshape(3, 1)])


# --------------------------------------------------------------------------
# 7. Where the camera is
def camera_center(P):
    """The camera centre C (3,), the one point P sends to (0, 0, 0): the null space of P, found with the SVD."""
    _, _, Vt = np.linalg.svd(np.asarray(P, float))
    c = Vt[-1]
    return c[:3] / c[3]


# --------------------------------------------------------------------------
# 8. Back-projection
def back_project(K, R, t, uv):
    """The rays through pixels uv (N, 2). Returns (C, d): the camera centre (3,) and (N, 3) unit directions
    in the world frame. Every point C + s d (s > 0) projects to its pixel."""
    R = np.asarray(R)
    C = -R.T @ np.asarray(t, float)
    rays_c = to_homogeneous(uv) @ np.linalg.inv(K).T          # K^-1 (u, v, 1): direction in the camera frame
    d = rays_c @ R                                              # rotate into the world: R^T r, row by row
    return C, d / np.linalg.norm(d, axis=1, keepdims=True)


# --------------------------------------------------------------------------
# 9. Ranging off the ground plane
def ground_intersection(K, R, t, uv, z0=0.0):
    """Where the rays through pixels uv (N, 2) meet the horizontal plane z = z0. Returns (N, 3).

    Rays parallel to the plane or pointing away from it (above the horizon) have no intersection: nan.
    """
    C, d = back_project(K, R, t, uv)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z0 - C[2]) / d[:, 2]
    out = C + s[:, None] * d
    out[~(s > 0)] = np.nan
    return out


# --------------------------------------------------------------------------
# 10. Vanishing points
def vanishing_point(K, R, d):
    """The pixel where all lines with world direction d (3,) meet in the image: the projection of the point at
    infinity (d, 0), which is K R d. Returns (2,), or (inf, inf) if the lines are parallel to the image plane."""
    p = np.asarray(K) @ (np.asarray(R) @ np.asarray(d, float))
    if abs(p[2]) < 1e-12:
        return np.array([np.inf, np.inf])
    return p[:2] / p[2]


# --------------------------------------------------------------------------
# 11. Field of view
def field_of_view(K, width, height):
    """(horizontal, vertical) field of view in radians of a W x H image, measured edge to edge of the
    outer pixels (from u = -0.5 to W - 0.5), for any principal point."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    h = math.atan((cx + 0.5) / fx) + math.atan((width - 0.5 - cx) / fx)
    v = math.atan((cy + 0.5) / fy) + math.atan((height - 0.5 - cy) / fy)
    return h, v


# --------------------------------------------------------------------------
# 12. Lens distortion
def distort(xn, k1, k2=0.0, p1=0.0, p2=0.0):
    """Apply the Brown-Conrady model to (N, 2) normalized coordinates: radial terms k1, k2 and tangential
    terms p1, p2. Returns the distorted (N, 2) normalized coordinates; pixels are then K (x_d, y_d, 1)."""
    xn = np.atleast_2d(np.asarray(xn, float))
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.column_stack([xd, yd])


# --------------------------------------------------------------------------
# 13. ... and removing it
def undistort(xd, k1, k2=0.0, p1=0.0, p2=0.0, iters=20):
    """Invert distort() by fixed-point iteration: start with x = x_d, then repeat
    x <- (x_d - tangential(x)) / radial(x). Returns (N, 2) undistorted normalized coordinates."""
    xd = np.atleast_2d(np.asarray(xd, float))
    x = xd.copy()
    for _ in range(iters):
        u, v = x[:, 0], x[:, 1]
        r2 = u * u + v * v
        radial = 1 + k1 * r2 + k2 * r2 * r2
        tx = 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
        ty = p1 * (r2 + 2 * v * v) + 2 * p2 * u * v
        x = np.column_stack([(xd[:, 0] - tx) / radial, (xd[:, 1] - ty) / radial])
    return x
