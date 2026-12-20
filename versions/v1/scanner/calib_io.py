"""Save / load calibration results as OpenCV FileStorage YAML (readable from C++ too)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

STEREO_FILE = "stereo_calib.yaml"
AXIS_FILE = "turntable_axis.yaml"


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            fs.write(k, v.astype(np.float64))
        elif isinstance(v, (int, float, np.floating, np.integer)):
            fs.write(k, float(v))
        elif isinstance(v, str):
            fs.write(k, v)
        elif isinstance(v, (list, tuple)):
            fs.write(k, np.asarray(v, np.float64))
    fs.release()


def _read(path: Path) -> cv2.FileStorage:
    if not path.exists():
        raise FileNotFoundError(f"calibration file not found: {path}")
    return cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)


# ===================================================================== stereo
@dataclass
class StereoCalib:
    image_size: tuple            # (w, h)
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray                # right <- left rotation
    T: np.ndarray                # right <- left translation (mm)
    R1: np.ndarray               # rectification rotations
    R2: np.ndarray
    P1: np.ndarray               # rectified projections
    P2: np.ndarray
    Q: np.ndarray                # disparity-to-depth
    rms: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.T))

    @property
    def f_rect(self) -> float:
        return float(self.P1[0, 0])

    @property
    def fB(self) -> float:
        """f * B in the rectified frame: disparity = fB / Z + d_offset."""
        return float(abs(self.P2[0, 3]))

    @property
    def d_offset(self) -> float:
        """disparity = fB / Z + d_offset  (non-zero when principal points differ)."""
        return float(self.P1[0, 2] - self.P2[0, 2])

    def rectify_maps(self):
        w, h = self.image_size
        m1 = cv2.initUndistortRectifyMap(self.K1, self.D1, self.R1, self.P1, (w, h), cv2.CV_16SC2)
        m2 = cv2.initUndistortRectifyMap(self.K2, self.D2, self.R2, self.P2, (w, h), cv2.CV_16SC2)
        return m1, m2

    def save(self, path: Path) -> None:
        data = dict(image_width=self.image_size[0], image_height=self.image_size[1],
                    K1=self.K1, D1=self.D1, K2=self.K2, D2=self.D2, R=self.R, T=self.T,
                    R1=self.R1, R2=self.R2, P1=self.P1, P2=self.P2, Q=self.Q, rms=self.rms)
        data.update(self.extra)
        _write(path, data)

    @classmethod
    def load(cls, path: Path) -> "StereoCalib":
        fs = _read(path)
        g = lambda k: fs.getNode(k).mat()
        size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
        obj = cls(size, g("K1"), g("D1"), g("K2"), g("D2"), g("R"), g("T").reshape(3, 1),
                  g("R1"), g("R2"), g("P1"), g("P2"), g("Q"), fs.getNode("rms").real())
        fs.release()
        return obj


# ===================================================================== axis
@dataclass
class TurntableAxis:
    """Rigid transform between the LEFT camera frame and the turntable frame.

    p_table = R_tc @ (p_cam - origin_cam)       (R_tc rows = table axes in camera frame)
    rotation_sign: +1 if a positive motor move rotates the plate counter-clockwise
                   seen from above (right-hand rule about table +Z), else -1.
    """
    origin_cam: np.ndarray       # (3,) mm
    R_tc: np.ndarray             # (3,3)
    rotation_sign: float = 1.0
    extra: dict = field(default_factory=dict)

    @property
    def axis_dir_cam(self) -> np.ndarray:
        return self.R_tc[2]

    def cam_to_table(self, pts_cam: np.ndarray) -> np.ndarray:
        return (pts_cam - self.origin_cam) @ self.R_tc.T

    def table_to_cam(self, pts_table: np.ndarray) -> np.ndarray:
        return pts_table @ self.R_tc + self.origin_cam

    def save(self, path: Path) -> None:
        data = dict(origin_cam=self.origin_cam.reshape(3, 1), R_tc=self.R_tc,
                    rotation_sign=self.rotation_sign)
        data.update(self.extra)
        _write(path, data)

    @classmethod
    def load(cls, path: Path) -> "TurntableAxis":
        fs = _read(path)
        obj = cls(fs.getNode("origin_cam").mat().reshape(3), fs.getNode("R_tc").mat(),
                  fs.getNode("rotation_sign").real())
        fs.release()
        return obj

    @classmethod
    def from_axis(cls, origin_cam, axis_dir_cam, rotation_sign=1.0, extra=None) -> "TurntableAxis":
        """Build the table frame: +Z = axis (forced to point 'up' = -Y_cam),
        +X = horizontal direction from the axis towards the camera."""
        z = np.asarray(axis_dir_cam, float)
        z /= np.linalg.norm(z)
        if z[1] > 0:                       # camera Y points down -> up has negative Y
            z = -z
        o = np.asarray(origin_cam, float).reshape(3)
        to_cam = -o
        x = to_cam - np.dot(to_cam, z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return cls(o, np.vstack([x, y, z]), float(rotation_sign), extra or {})


def rot_z(angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
