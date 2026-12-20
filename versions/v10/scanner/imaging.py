"""Image utilities: temporal fusion, contrast normalisation, chessboard detection."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# ============================================================ temporal fusion
def reject_bad_frames(lefts, rights, max_drop: float = 0.4):
    """Drop frames of a burst that do not belong to the still scene (vibration, a passing hand or
    shadow, a projector/USB glitch, exposure jump): a frame pair is rejected when its difference to
    the burst median is far above the typical one. At most `max_drop` of the frames are dropped.
    Returns (lefts, rights, info)."""
    n = len(lefts)
    if n < 4:
        return lefts, rights, {"kept": n, "dropped": 0}
    small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 120),
                                 interpolation=cv2.INTER_AREA).astype(np.float32)
    sl = np.stack([np.hstack([small(a), small(b)]) for a, b in zip(lefts, rights)])
    med = np.median(sl, axis=0)
    dev = np.array([float(np.mean(np.abs(x - med))) for x in sl])
    m = float(np.median(dev))
    mad = float(np.median(np.abs(dev - m))) + 0.05
    bad = dev > m + 4.0 * 1.4826 * mad + 0.5
    order = np.argsort(-dev)
    limit = int(np.floor(max_drop * n))
    drop = [i for i in order if bad[i]][:limit]
    keep = [i for i in range(n) if i not in set(drop)]
    return ([lefts[i] for i in keep], [rights[i] for i in keep],
            {"kept": len(keep), "dropped": len(drop), "deviation": [round(float(d), 2) for d in dev]})


def median_u8(stack: np.ndarray) -> np.ndarray:
    """Per-pixel median of a uint8 stack (n, ...) - same result as np.median(...).astype(uint8),
    ~5x faster (partition in uint8 instead of float64)."""
    n = stack.shape[0]
    k = n // 2
    if n % 2:
        return np.partition(stack, k, axis=0)[k]
    part = np.partition(stack, (k - 1, k), axis=0)
    return ((part[k - 1].astype(np.uint16) + part[k]) // 2).astype(np.uint8)


def fuse_frames(frames: list[np.ndarray], method: str = "median",
                trimmed_fraction: float = 0.2) -> np.ndarray:
    """Combine a burst of frames of a static scene into one clean image.

    median        robust to a projector line that is missing in a minority of frames
                  and to sensor noise. Best default.
    mean          lowest noise (noise drops ~ 1/sqrt(N)), but a dropped grid line
                  leaves a faint ghost.
    trimmed_mean  sort per pixel, drop the extreme `trimmed_fraction` at both ends,
                  average the rest: noise of the mean + robustness of the median.
    max           keeps every line that appeared in ANY frame - use only when lines
                  disappear in most frames (strong flicker); amplifies hot noise.
    """
    if not frames:
        raise ValueError("no frames to fuse")
    if len(frames) == 1:
        return frames[0].copy()
    method = method.lower()
    if method == "mean":
        acc = np.zeros(frames[0].shape, np.float32)
        for f in frames:
            cv2.accumulate(f, acc)
        return np.clip(acc / len(frames) + 0.5, 0, 255).astype(np.uint8)
    stack = np.stack(frames, axis=0)
    if method == "median":
        return median_u8(stack)
    if method == "max":
        return stack.max(axis=0)
    if method == "trimmed_mean":
        n = stack.shape[0]
        k = int(np.floor(n * trimmed_fraction))
        if k == 0 or n - 2 * k < 1:
            return np.median(stack, axis=0).astype(np.uint8)
        s = np.sort(stack, axis=0)[k:n - k].astype(np.float32)
        return np.clip(s.mean(axis=0) + 0.5, 0, 255).astype(np.uint8)
    raise ValueError(f"unknown fusion method '{method}'")


# ============================================================ preprocessing
def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def preprocess_for_matching(img: np.ndarray, pp_cfg) -> np.ndarray:
    """Grayscale + optional CLAHE + optional blur, applied identically to L and R.

    CLAHE (local, clip-limited) is used instead of global histogram equalisation:
    global equalisation is computed per image, so L and R receive different tone
    curves which breaks photometric consistency; CLAHE with a clip limit is mild and
    local. Colour for the point cloud is always taken from the ORIGINAL image.
    """
    g = to_gray(img)
    if pp_cfg.get("clahe", True):
        tile = int(pp_cfg.get("clahe_tile", 8))
        clahe = cv2.createCLAHE(clipLimit=float(pp_cfg.get("clahe_clip", 2.0)),
                                tileGridSize=(tile, tile))
        g = clahe.apply(g)
    sigma = float(pp_cfg.get("gaussian_sigma", 0.0))
    if sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigma)
    return g


def exposure_stats(img: np.ndarray) -> dict:
    g = to_gray(img)
    return {
        "mean": float(g.mean()),
        "clipped_pct": float((g >= 254).mean() * 100.0),
        "dark_pct": float((g <= 2).mean() * 100.0),
    }


# ============================================================ chessboard
def board_object_points(inner_corners, square_size_mm: float) -> np.ndarray:
    cols, rows = inner_corners
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_mm
    return objp


def detect_chessboard(img: np.ndarray, inner_corners, use_sb: bool = True,
                      fast: bool = False):
    """Return (found, corners Nx1x2 float32). Sub-pixel accurate when fast=False."""
    gray = to_gray(img)
    size = tuple(int(v) for v in inner_corners)
    if fast:
        # quick preview detection on a downscaled image
        scale = 640.0 / max(gray.shape[1], 640)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, c = cv2.findChessboardCorners(
            small, size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK)
        return ok, (c / scale).astype(np.float32) if ok else None
    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        ok, c = cv2.findChessboardCornersSB(gray, size, flags)
        if ok:
            return True, c.astype(np.float32).reshape(-1, 1, 2)
    ok, c = cv2.findChessboardCorners(
        gray, size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return False, None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), crit)
    return True, c.astype(np.float32)


def align_corner_order(ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Chessboards are 180-degree symmetric: the detector may return the right
    image's corners in reversed order. Make `other` run in the same direction as `ref`."""
    a = ref.reshape(-1, 2)
    b = other.reshape(-1, 2)
    if np.dot(a[-1] - a[0], b[-1] - b[0]) < 0:
        return other[::-1].copy()
    return other


# ============================================================ visual helpers
def colorize_disparity(disp: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(disp.shape + (3,), np.uint8)
    if valid.any():
        d = disp[valid]
        lo, hi = np.percentile(d, 1), np.percentile(d, 99)
        norm = np.clip((disp - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        out = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        out[~valid] = 0
    return out


def side_by_side(a: np.ndarray, b: np.ndarray, max_width: int = 1600) -> np.ndarray:
    pair = np.hstack([a, b])
    scale = min(1.0, max_width / pair.shape[1])
    if scale < 1.0:
        pair = cv2.resize(pair, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return pair


def imwrite(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1] if path.suffix.lower() == ".png" else []
    if not cv2.imwrite(str(path), img, params):
        raise IOError(f"could not write {path}")


def imread(path: str | Path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise IOError(f"could not read {path}")
    return img


# ----------------------------------------------------------------------------- raw frames
def raw_frame_count(scan_cfg, n_frames: int) -> int:
    """How many individual frames of a burst are kept on disk for multi-frame reconstruction
    (scan.raw_frames; the old flag scan.save_raw_frames: true keeps all of them)."""
    n = scan_cfg.get("raw_frames", None)
    if n is None:
        n = n_frames if scan_cfg.get("save_raw_frames", False) else 0
    return max(0, min(int(n), int(n_frames)))


def save_raw_frames(folder: str | Path, lefts, rights, scan_cfg) -> int:
    """Keep evenly spaced frames of a burst in folder/raw/ (left_XX / right_XX).
    JPEG quality 95 by default: ~10x smaller than PNG, no visible effect on outlines."""
    n = raw_frame_count(scan_cfg, len(lefts))
    if n <= 0:
        return 0
    fmt = str(scan_cfg.get("raw_format", "jpg")).lstrip(".").lower()
    q = int(scan_cfg.get("raw_jpeg_quality", 95))
    params = [cv2.IMWRITE_JPEG_QUALITY, q] if fmt in ("jpg", "jpeg") else [cv2.IMWRITE_PNG_COMPRESSION, 1]
    out = Path(folder) / "raw"
    out.mkdir(parents=True, exist_ok=True)
    pick = np.unique(np.linspace(0, len(lefts) - 1, n).round().astype(int))
    for k, i in enumerate(pick):
        for side, frames in (("left", lefts), ("right", rights)):
            if not cv2.imwrite(str(out / f"{side}_{k:02d}.{fmt}"), frames[i], params):
                raise IOError(f"could not write {out}")
    return len(pick)


def load_raw_frames(folder: str | Path):
    """([left frames], [right frames]) from folder/raw/, or ([], []) if none were kept."""
    raw = Path(folder) / "raw"
    if not raw.is_dir():
        return [], []
    L = sorted(p for p in raw.iterdir() if p.name.startswith("left_"))
    R = sorted(p for p in raw.iterdir() if p.name.startswith("right_"))
    n = min(len(L), len(R))
    return [imread(p) for p in L[:n]], [imread(p) for p in R[:n]]
