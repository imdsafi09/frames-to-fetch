"""Lesson 12.1 exercises: the pinhole camera model and projection.

Fill in every function marked TODO, then run the tests:

    pytest modules/12-perception/01-pinhole-camera

8 uses 1; 9 uses 8; 13 undoes 12. The tests also use solutions.py to build cameras and scenes.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. ... and back
def from_homogeneous(xh):
    """(N, d+1) homogeneous points -> (N, d): divide by the last coordinate."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Focal length in pixels
def intrinsics_from_sensor(f_mm, pixel_um, width, height):
    """K for a lens of focal length f_mm on a sensor with square pixels pixel_um wide, W x H pixels.

    The principal point is the centre of the image, ((W-1)/2, (H-1)/2), and there is no skew.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Pointing a camera
def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Extrinsics (R, t) of a camera at `eye` looking at `target`, with the world's `up` pointing up the image.

    The camera's z axis points at the target, its x axis to the right (z x up), its y axis down (z x x).
    The rows of R are those axes in world coordinates; t = -R eye.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Projection
def project(K, R, t, X):
    """Project (N, 3) world points. Returns (uv, depth): (N, 2) pixels and the (N,) depths Z_c.

    Points with Z_c <= 0 are behind the camera (or in its plane): their pixels are nan.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The projection matrix
def projection_matrix(K, R, t):
    """P = K [R | t], the 3 x 4 matrix with lambda (u, v, 1) = P (X, Y, Z, 1)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Where the camera is
def camera_center(P):
    """The camera centre C (3,), the one point P sends to (0, 0, 0): the null space of P, found with the SVD."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Back-projection
def back_project(K, R, t, uv):
    """The rays through pixels uv (N, 2). Returns (C, d): the camera centre (3,) and (N, 3) unit directions
    in the world frame. Every point C + s d (s > 0) projects to its pixel."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Ranging off the ground plane
def ground_intersection(K, R, t, uv, z0=0.0):
    """Where the rays through pixels uv (N, 2) meet the horizontal plane z = z0. Returns (N, 3).

    Rays parallel to the plane or pointing away from it (above the horizon) have no intersection: nan.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Vanishing points
def vanishing_point(K, R, d):
    """The pixel where all lines with world direction d (3,) meet in the image: the projection of the point at
    infinity (d, 0), which is K R d. Returns (2,), or (inf, inf) if the lines are parallel to the image plane."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 11. Field of view
def field_of_view(K, width, height):
    """(horizontal, vertical) field of view in radians of a W x H image, measured edge to edge of the
    outer pixels (from u = -0.5 to W - 0.5), for any principal point."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 12. Lens distortion
def distort(xn, k1, k2=0.0, p1=0.0, p2=0.0):
    """Apply the Brown-Conrady model to (N, 2) normalized coordinates: radial terms k1, k2 and tangential
    terms p1, p2. Returns the distorted (N, 2) normalized coordinates; pixels are then K (x_d, y_d, 1)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 13. ... and removing it
def undistort(xd, k1, k2=0.0, p1=0.0, p2=0.0, iters=20):
    """Invert distort() by fixed-point iteration: start with x = x_d, then repeat
    x <- (x_d - tangential(x)) / radial(x). Returns (N, 2) undistorted normalized coordinates."""
    # TODO
    raise NotImplementedError
