"""Geometry helpers: stereo triangulation, screw axes, rotations about an axis."""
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
    return X @ calib.R1                      # -> original left frame


def screw_axis(T: np.ndarray):
    """Decompose a rigid motion into rotation about an axis (+ slide along it).

    Returns (u unit direction, angle_deg about u, p point on axis, slide_mm).
    For a turntable the slide must be ~0 and the angle ~ the commanded step.
    """
    R, t = T[:3, :3], T[:3, 3]
    rv, _ = cv2.Rodrigues(R)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-6:
        return np.array([0, 0, 1.0]), 0.0, np.zeros(3), float(np.linalg.norm(t))
    u = rv.ravel() / theta
    slide = float(t @ u)
    # (I - R) p = t - slide*u  ; min-norm solution is the axis point closest to origin
    p, *_ = np.linalg.lstsq(np.eye(3) - R, t - slide * u, rcond=None)
    return u, float(np.degrees(theta)), p, slide


def rotation_about_axis(u: np.ndarray, p: np.ndarray, angle_deg: float) -> np.ndarray:
    """4x4 transform: rotate by angle_deg about the line through p with direction u."""
    R, _ = cv2.Rodrigues(np.asarray(u, float).reshape(3) * np.radians(angle_deg))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p - R @ p
    return T
