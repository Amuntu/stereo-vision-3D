"""USB stereo camera rig built on cv2.VideoCapture.

Design notes
------------
* The scene is static while we capture (the plate is stopped), so two unsynchronised
  USB cameras are fine. We still call grab() on both before retrieve() so the two
  exposures are as close in time as the drivers allow.
* VideoCapture keeps an internal frame queue. After every motor move we "flush"
  a few frames so we never save an image that was exposed while the plate moved.
* Exposure, focus and white balance are locked: automatic modes change brightness
  between views and between the two cameras, which hurts stereo matching.
"""
from __future__ import annotations

import platform
import time
from dataclasses import dataclass

import cv2
import numpy as np

_BACKENDS = {
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
}


def _resolve_backend(name: str) -> int:
    name = (name or "auto").lower()
    if name != "auto":
        return _BACKENDS[name]
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_DSHOW          # exposes manual exposure reliably, opens fast
    if system == "Linux":
        return cv2.CAP_V4L2
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


@dataclass
class CameraInfo:
    name: str
    index: int
    width: int
    height: int
    fps: float
    exposure: float
    auto_exposure: float


class Camera:
    def __init__(self, index: int, cam_cfg, name: str):
        self.index = index
        self.name = name
        self.cfg = cam_cfg
        self.backend = _resolve_backend(cam_cfg.get("backend", "auto"))
        self.cap: cv2.VideoCapture | None = None

    # ------------------------------------------------------------------ setup
    def open(self) -> "Camera":
        cap = cv2.VideoCapture(self.index, self.backend)
        if not cap.isOpened():
            raise RuntimeError(f"[{self.name}] cannot open camera index {self.index}")
        c = self.cfg
        if c.get("fourcc"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*c["fourcc"]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
        cap.set(cv2.CAP_PROP_FPS, c["fps"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, c.get("buffer_size", 1))
        self.cap = cap
        self._apply_image_controls()
        for _ in range(int(c.get("warmup_frames", 20))):
            cap.read()
        return self

    def _apply_image_controls(self) -> None:
        c, cap = self.cfg, self.cap
        # Auto-exposure "manual" value differs per backend.
        if self.backend == cv2.CAP_V4L2:
            manual, auto = 1, 3
        else:                                   # DirectShow / MSMF convention
            manual, auto = 0.25, 0.75
        if c.get("auto_exposure", False):
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto)
        else:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
            if c.get("exposure") is not None:
                cap.set(cv2.CAP_PROP_EXPOSURE, float(c["exposure"]))
        if c.get("gain") is not None:
            cap.set(cv2.CAP_PROP_GAIN, float(c["gain"]))
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if c.get("auto_focus", False) else 0)
        if not c.get("auto_focus", False) and c.get("focus") is not None:
            cap.set(cv2.CAP_PROP_FOCUS, float(c["focus"]))
        cap.set(cv2.CAP_PROP_AUTO_WB, 1 if c.get("auto_white_balance", False) else 0)
        if not c.get("auto_white_balance", False) and c.get("white_balance"):
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(c["white_balance"]))

    def info(self) -> CameraInfo:
        cap = self.cap
        return CameraInfo(
            self.name, self.index,
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_EXPOSURE),
            cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
        )

    # ------------------------------------------------------------------ io
    def grab(self) -> bool:
        return self.cap.grab()

    def retrieve(self) -> np.ndarray:
        ok, frame = self.cap.retrieve()
        if not ok or frame is None:
            raise RuntimeError(f"[{self.name}] frame retrieve failed")
        return frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class StereoRig:
    """Two cameras opened and configured identically. Use as a context manager."""

    def __init__(self, cfg):
        cam_cfg = cfg.cameras
        li, ri = cam_cfg["left_index"], cam_cfg["right_index"]
        if cam_cfg.get("swap_lr", False):
            li, ri = ri, li
        self.left = Camera(li, cam_cfg, "left")
        self.right = Camera(ri, cam_cfg, "right")
        self.expected = (cam_cfg["width"], cam_cfg["height"])

    def __enter__(self) -> "StereoRig":
        self.left.open()
        self.right.open()
        for cam in (self.left, self.right):
            inf = cam.info()
            print(f"  camera {inf.name:5s} idx={inf.index} {inf.width}x{inf.height} "
                  f"@{inf.fps:.1f}fps exposure={inf.exposure} auto_exp={inf.auto_exposure}")
            if (inf.width, inf.height) != tuple(self.expected):
                print(f"  WARNING: {inf.name} delivers {inf.width}x{inf.height}, "
                      f"config asks {self.expected}. Calibration must use the same size!")
        return self

    def __exit__(self, *exc) -> None:
        self.left.release()
        self.right.release()

    def read_pair(self) -> tuple[np.ndarray, np.ndarray]:
        okl = self.left.grab()
        okr = self.right.grab()
        if not (okl and okr):
            raise RuntimeError("grab failed (camera unplugged / bandwidth?)")
        return self.left.retrieve(), self.right.retrieve()

    def flush(self, n: int) -> None:
        for _ in range(max(0, n)):
            self.read_pair()

    def wait_still(self, threshold: float = 1.5, max_s: float = 2.0, on_frame=None) -> dict:
        """Wait until the picture stops changing (turntable wobble, object rocking, auto-exposure
        settling) before a burst: two consecutive frame-to-frame differences below `threshold`
        grey levels (both cameras, small images). Returns {'still': bool, 'waited_s', 'motion'}."""
        t0, prev, calm, motion = time.perf_counter(), None, 0, float("nan")
        while time.perf_counter() - t0 < max_s:
            l, r = self.read_pair()
            small = np.hstack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (160, 120),
                                          interpolation=cv2.INTER_AREA) for x in (l, r)]).astype(np.float32)
            if prev is not None:
                motion = float(np.percentile(np.abs(small - prev), 99))
                calm = calm + 1 if motion < threshold * 4 else 0     # 99th pct of |diff| ~ 4x mean noise
                if calm >= 2:
                    return {"still": True, "waited_s": round(time.perf_counter() - t0, 3), "motion": motion}
            prev = small
            if on_frame is not None:
                try:
                    on_frame(l, r, 0, 0)
                except Exception:  # noqa: BLE001
                    pass
        return {"still": False, "waited_s": round(time.perf_counter() - t0, 3), "motion": motion}

    def burst(self, n_frames: int, duration_s: float, on_frame=None) -> tuple[list, list, list]:
        """Capture n frames spread evenly over duration_s.

        Spreading the burst in time samples many phases of the projector refresh,
        so temporal fusion (median/mean) removes flicker and dropped grid lines.
        """
        lefts, rights, stamps = [], [], []
        interval = duration_s / max(1, n_frames)
        t0 = time.perf_counter()
        for k in range(n_frames):
            target = t0 + k * interval
            while time.perf_counter() < target:
                self.left.grab()          # keep the queue fresh while waiting
                self.right.grab()
            l, r = self.read_pair()
            lefts.append(l)
            rights.append(r)
            stamps.append(time.perf_counter() - t0)
            if on_frame is not None:                    # live preview of what is being captured
                try:
                    on_frame(l, r, k + 1, n_frames)
                except Exception:  # noqa: BLE001
                    pass
        return lefts, rights, stamps
