"""Per-frame geometry: depth image -> 3D points in the camera frame, and which pixels to trust.

Camera frame is OpenCV optical (x right, y down, z forward), metres. Depth is Z along the
optical axis (not range along the ray), as written by multi_sg.depth.calibrate.
"""
from __future__ import annotations

import numpy as np


def backproject(depth, K):
    """HxW depth (m, NaN = invalid) -> HxWx3 camera-frame points (NaN where depth is NaN).

        X = (u - cx) Z / fx,   Y = (v - cy) Z / fy,   Z = Z
    """
    H, W = depth.shape
    u = np.arange(W, dtype=np.float32)[None, :]
    v = np.arange(H, dtype=np.float32)[:, None]
    Z = depth.astype(np.float32)
    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]
    return np.stack([X, Y, Z], -1)


def edge_mask(depth, max_inv_grad):
    """True where the surface is smooth enough to be real (not a 'flying pixel').

    Monocular depth blurs object boundaries, so pixels on an edge get depths between the
    foreground and the background and show up as streaks of points in mid-air.

    The test uses inverse depth 1/Z, because on any flat surface 1/Z changes linearly across
    the image, and the steepest such change comes from the surface nearest the camera. The
    nearest surface we can see is the floor, 7 cm below the lens, whose 1/Z changes by
    1/(h * fy) per pixel row (~0.026 /m per px). Anything much steeper than that is not a
    surface but a jump between two surfaces, so we drop it. Unlike a threshold on Z itself,
    this keeps the floor far away, where Z changes a lot from row to row.
    """
    inv = 1.0 / depth                                   # NaN stays NaN
    gy, gx = np.gradient(inv)                           # per pixel; NaN next to invalid pixels
    g = np.maximum(np.abs(gx), np.abs(gy))
    return np.isfinite(g) & (g <= max_inv_grad)


def trust_mask(depth, zmin, zmax, max_inv_grad):
    """Pixels to keep: valid depth, within [zmin, zmax], and not on a depth edge."""
    with np.errstate(invalid="ignore"):
        in_range = np.isfinite(depth) & (depth >= zmin) & (depth <= zmax)
    return in_range & edge_mask(depth, max_inv_grad)


def select_keyframes(xyyaw, allowed, min_dist, min_yaw):
    """Indices (positions into xyyaw) of keyframes: the first allowed frame, then each allowed
    frame that has moved >= min_dist metres or turned >= min_yaw radians since the last one."""
    keep, last = [], None
    for k in np.flatnonzero(allowed):
        x, y, yaw = xyyaw[k]
        if last is None:
            keep.append(k)
            last = (x, y, yaw)
            continue
        dyaw = abs((yaw - last[2] + np.pi) % (2 * np.pi) - np.pi)
        if np.hypot(x - last[0], y - last[1]) >= min_dist or dyaw >= min_yaw:
            keep.append(k)
            last = (x, y, yaw)
    return np.array(keep, dtype=int)
