"""The WORKING VOLUME: where an object can be reconstructed with the current settings.

It is defined by the parameters you set:
  * reconstruction.depth_range_mm [near, far]   object distance from the cameras
  * reconstruction.hull.search_radius_mm / search_half_height_mm
  * scene.plate_center_px                       the plate top (the volume's floor)
and the turntable axis (cached auto_axis.json, else predicted from the plate position).

An object point can only be reconstructed if its distance from the cameras stays inside
[near, far] at every turntable angle, so the usable radius around the axis is
    r = min(search_radius, axis_distance - near, far - axis_distance)
The volume is a box of side 2r centred on the axis, from reconstruction.volume.bottom_mm to
top_mm above the plate top (your limits). It is drawn on the live camera preview and in the 3D viewer;
visible_height tells how high the cameras can actually see above the plate.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _axis_basis(u):
    a = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
    e1 = a / np.linalg.norm(a)
    return e1, np.cross(u, e1)


def load_axis(calib_dir: Path):
    """Cached axis (only if it belongs to the current calibration), or None."""
    f = Path(calib_dir) / "auto_axis.json"
    if not f.exists():
        return None
    try:
        ax = json.loads(f.read_text())
        from .registration import calib_fingerprint
        fp = ax.get("calib_fingerprint")
        if fp and fp != calib_fingerprint(calib_dir):
            return None
        return ax
    except Exception:  # noqa: BLE001
        return None


def compute(cfg, calib, axis=None):
    """dict with radius/height/near/far/axis_distance and 'corners' (8x3, rectified-left camera frame, mm),
    plus 'object_corners' (8x3, upright object frame: z up from the plate, x towards the cameras)."""
    rc, hc = cfg.reconstruction, cfg.reconstruction.hull
    near, far = [float(x) for x in rc.depth_range_mm]
    P1 = calib.P1
    f, cx, cy = P1[0, 0], P1[0, 2], P1[1, 2]
    px = cfg.scene.get("plate_center_px")
    if px:
        uv = cv2.undistortPoints(np.array([[px]], np.float32), calib.K1, calib.D1, R=calib.R1, P=P1).reshape(2)
    else:
        uv = np.array([cx, cy * 1.25])
    ray = np.array([(uv[0] - cx) / f, (uv[1] - cy) / f, 1.0])
    if axis is not None:
        u, p = np.asarray(axis["u"], float), np.asarray(axis["p"], float)
        d = ray / np.linalg.norm(ray)
        b = d @ u
        t = ((d @ p) * b - (u @ p)) / max(1e-9, 1 - b * b)          # plate point on the axis
        base = p + t * u
    else:
        base = ray / ray[2] * 0.5 * (near + far)
        u = np.array([0.0, -1.0, 0.0])
    if u[1] > 0:                                                    # make u point up (image y is down)
        u = -u
    axis_dist = float(np.linalg.norm(base - (base @ u) * u))       # camera -> turntable axis
    vc = rc.get("volume", {}) or {}
    rad_set = float(vc.get("radius_mm") if vc.get("radius_mm") is not None else hc.search_radius_mm)
    r = max(5.0, min(rad_set, axis_dist - near, far - axis_dist))
    bottom = float(vc.get("bottom_mm") if vc.get("bottom_mm") is not None else cfg.scene.get("base_offset_mm", 1.0))
    top_set = float(vc.get("top_mm") if vc.get("top_mm") is not None else 2 * float(hc.search_half_height_mm))
    # visible height: until the top of the picture (seen from the base point)
    H_img = top_set
    for h in np.linspace(5, max(top_set, 10), 160):
        X = base + h * u
        if X[2] <= 1 or (f * X[1] / X[2] + cy) < 0:
            H_img = float(h)
            break
    H = top_set
    x = -base - (-base @ u) * u
    x /= np.linalg.norm(x)
    y = np.cross(u, x)
    obj = np.array([[sx * r, sy * r, z] for z in (bottom, H) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    cam = base + obj[:, :1] * x + obj[:, 1:2] * y + obj[:, 2:3] * u
    return {"radius": round(r, 1), "height": round(H, 1), "bottom": round(bottom, 1),
            "visible_height": round(H_img, 1), "near": near, "far": far,
            "axis_distance": round(axis_dist, 1), "axis_source": "cache" if axis is not None else "predicted",
            "corners": cam, "object_corners": obj}


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def project_raw(calib, corners, right=False):
    """8 corners (rectified-left frame) -> pixels in the RAW left (or right) image."""
    X = corners @ calib.R1                                          # rectified-left -> raw-left
    if right:
        R, T = calib.R, calib.T.reshape(3)
        X = X @ R.T + T
        K, D = calib.K2, calib.D2
    else:
        K, D = calib.K1, calib.D1
    uv = cv2.projectPoints(X.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    return uv


def draw(img, uv, color=(255, 200, 60), label=None):
    """Wireframe box on an image (in place)."""
    pts = np.round(uv).astype(int)
    for a, b in EDGES:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 1, cv2.LINE_AA)
    if label:
        h = img.shape[0]
        x = int(np.clip(pts[:4, 0].min(), 4, img.shape[1] - 200))
        y = int(np.clip(pts[:4, 1].max() + 16, 16, h - 6))
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return img
