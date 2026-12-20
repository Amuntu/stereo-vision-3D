"""Save / load calibration results as OpenCV FileStorage YAML (readable from C++ too)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

STEREO_FILE = "stereo_calib.yaml"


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

    @property
    def rect_size(self) -> tuple:
        """Size of the rectified images (may be larger than the camera images)."""
        return tuple(self.extra.get("rect_size", self.image_size))

    def rectify_maps(self):
        size = self.rect_size
        m1 = cv2.initUndistortRectifyMap(self.K1, self.D1, self.R1, self.P1, size, cv2.CV_16SC2)
        m2 = cv2.initUndistortRectifyMap(self.K2, self.D2, self.R2, self.P2, size, cv2.CV_16SC2)
        return m1, m2

    def use_full_view_rectification(self, margin: int = 4) -> "StereoCalib":
        """Recompute rectification so that NO pixel of either camera image is lost.

        OpenCV's stereoRectify either crops (alpha=0: parts of the image, e.g. the base
        of the object, fall outside the rectified frame when the principal points are
        off-centre) or shrinks the image (alpha=1). Here the rotations R1/R2 are kept,
        the focal length is set to the weaker camera's (no up-sampling) and the
        rectified canvas is made exactly big enough to hold both full images."""
        w, h = self.image_size
        R1, R2, *_ = cv2.stereoRectify(self.K1, self.D1, self.K2, self.D2, (w, h), self.R, self.T,
                                       flags=0, alpha=0)
        f = float(min(self.K1[0, 0], self.K1[1, 1], self.K2[0, 0], self.K2[1, 1]))
        n = 60
        edge = np.concatenate([
            np.column_stack([np.linspace(0, w - 1, n), np.zeros(n)]),
            np.column_stack([np.linspace(0, w - 1, n), np.full(n, h - 1)]),
            np.column_stack([np.zeros(n), np.linspace(0, h - 1, n)]),
            np.column_stack([np.full(n, w - 1), np.linspace(0, h - 1, n)])]).astype(np.float32)
        pts = []
        for K, D, Rr in ((self.K1, self.D1, R1), (self.K2, self.D2, R2)):
            u = cv2.undistortPoints(edge.reshape(-1, 1, 2), K, D, R=Rr).reshape(-1, 2) * f
            pts.append(u)
        (x1, y1), (x2, y2) = (pts[0].T, pts[1].T)
        ymin, ymax = min(y1.min(), y2.min()), max(y1.max(), y2.max())
        cy = -ymin + margin
        cx1, cx2 = -x1.min() + margin, -x2.min() + margin
        W = int(np.ceil(max(x1.max() - x1.min(), x2.max() - x2.min()) + 2 * margin))
        H = int(np.ceil(ymax - ymin + 2 * margin))
        tx = float((R2 @ self.T.reshape(3, 1))[0, 0])          # signed baseline in rectified frame
        self.R1, self.R2 = R1, R2
        self.P1 = np.array([[f, 0, cx1, 0], [0, f, cy, 0], [0, 0, 1, 0]], float)
        self.P2 = np.array([[f, 0, cx2, f * tx], [0, f, cy, 0], [0, 0, 1, 0]], float)
        self.Q = np.array([[1, 0, 0, -cx1], [0, 1, 0, -cy], [0, 0, 0, f],
                           [0, 0, -1.0 / tx, (cx1 - cx2) / tx]], float)
        self.extra["rect_size"] = (W, H)
        return self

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


def load_stereo(calib_dir: Path, mode: str = "full") -> StereoCalib:
    """Load stereo_calib.yaml. mode 'full' = no-crop rectification (recommended),
    'opencv' = the rectification stored by calibrate.py solve."""
    calib = StereoCalib.load(Path(calib_dir) / STEREO_FILE)
    if str(mode).lower() == "full":
        calib.use_full_view_rectification()
    return calib
