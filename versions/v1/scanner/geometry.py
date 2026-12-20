"""Geometry helpers: stereo triangulation and turntable-axis estimation."""
from __future__ import annotations

import cv2
import numpy as np

from .calib_io import StereoCalib


def triangulate_rectified(calib: StereoCalib, pts_l: np.ndarray, pts_r: np.ndarray) -> np.ndarray:
    """Triangulate matching RAW pixel coordinates (Nx2) -> 3D in LEFT camera frame (mm)."""
    ul = cv2.undistortPoints(pts_l.reshape(-1, 1, 2), calib.K1, calib.D1, R=calib.R1, P=calib.P1)
    ur = cv2.undistortPoints(pts_r.reshape(-1, 1, 2), calib.K2, calib.D2, R=calib.R2, P=calib.P2)
    X = cv2.triangulatePoints(calib.P1, calib.P2, ul.reshape(-1, 2).T, ur.reshape(-1, 2).T)
    X = (X[:3] / X[3]).T                     # rectified-left frame
    return X @ calib.R1                      # = (R1^T X^T)^T -> original left frame


def fit_circle_2d(xy: np.ndarray, iters: int = 20):
    """Least-squares circle: Kasa algebraic init + Gauss-Newton geometric refinement."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = c[0] / 2, c[1] / 2
    r = np.sqrt(max(c[2] + cx ** 2 + cy ** 2, 1e-12))
    p = np.array([cx, cy, r])
    for _ in range(iters):
        dx, dy = x - p[0], y - p[1]
        d = np.sqrt(dx ** 2 + dy ** 2) + 1e-12
        res = d - p[2]
        J = np.column_stack([-dx / d, -dy / d, -np.ones_like(d)])
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        p += step
        if np.linalg.norm(step) < 1e-9:
            break
    rms = float(np.sqrt(np.mean((np.hypot(x - p[0], y - p[1]) - p[2]) ** 2)))
    return p[:2], float(p[2]), rms


def estimate_axis(tracks: np.ndarray):
    """Estimate the rotation axis from 3D trajectories of rigidly rotating points.

    tracks: (V views, M points, 3) - point m seen at view v (NaN where missing).
    Every point moves on a circle in a plane perpendicular to the axis:
      1. axis direction = common normal of all those planes (SVD of the per-point
         centred trajectories stacked together);
      2. each trajectory projected onto that plane -> 2D circle fit -> centre;
      3. the circle centres all lie on the axis -> axis point = their mean, projected.
    Returns dict with direction, point, per-view angles and quality numbers.
    """
    V, M, _ = tracks.shape
    centred, usable = [], []
    for m in range(M):
        ok = ~np.isnan(tracks[:, m, 0])
        if ok.sum() >= 3:
            p = tracks[ok, m]
            centred.append(p - p.mean(axis=0))
            usable.append(m)
    if len(usable) < 3:
        raise ValueError("not enough points tracked over >= 3 views")
    _, s, vt = np.linalg.svd(np.vstack(centred), full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2])
    # orthonormal basis of the rotation plane
    a = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    u = a / np.linalg.norm(a)
    w = np.cross(n, u)

    centres3d, radii, circ_rms = [], [], []
    for m in usable:
        ok = ~np.isnan(tracks[:, m, 0])
        p = tracks[ok, m]
        xy = np.column_stack([p @ u, p @ w])
        c2, r, rms = fit_circle_2d(xy)
        h = float(np.mean(p @ n))
        centres3d.append(c2[0] * u + c2[1] * w + h * n)
        radii.append(r)
        circ_rms.append(rms)
    centres3d = np.array(centres3d)
    point = centres3d.mean(axis=0)
    # distance of every circle centre from the fitted line = consistency check
    d = centres3d - point
    off_axis = np.linalg.norm(d - np.outer(d @ n, n), axis=1)

    # rotation angle of each view relative to the first view (median over points)
    angles = np.full(V, np.nan)
    ref = int(np.argmax(~np.isnan(tracks[:, :, 0]).all(axis=1)))   # first view with data
    for v in range(V):
        vals = []
        for i, m in enumerate(usable):
            if np.isnan(tracks[ref, m, 0]) or np.isnan(tracks[v, m, 0]):
                continue
            a0 = tracks[ref, m] - centres3d[i]
            av = tracks[v, m] - centres3d[i]
            ang = np.arctan2(np.dot(np.cross(a0, av), n), np.dot(a0, av))
            vals.append(ang)
        if vals:
            angles[v] = np.degrees(np.median(vals))
    return {
        "direction": n,
        "point": point,
        "angles_deg": angles,
        "circle_rms_mm": float(np.mean(circ_rms)),
        "centre_offaxis_mm": float(np.mean(off_axis)),
        "planarity_singular": s.tolist(),
        "radii": radii,
    }
