"""Calibration pictures for the control center: list, corner overlay, rectified check, exclude,
and the offline 'camera check' on saved pictures (works without cameras)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import workspace as ws
from .config import load_config

_CORNERS = {}            # (file, mtime) -> corners (detection is slow: cached)


def _cfg():
    from pathlib import Path as _P
    return load_config(_P(__file__).resolve().parent.parent / "config.yaml")


def _dir(name):
    cfg = _cfg()
    d = ws.calibration_dir(cfg.paths, name or None)
    return cfg, d


def calib_images(name=None):
    """Pairs of a calibration with what the solve said about each one."""
    cfg, d = _dir(name)
    img = d / "stereo_images"
    rep = {}
    try:
        rep = json.loads((d / "stereo_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    used = set(str(x) for x in rep.get("pairs_used", []))
    rejected = {str(k): v for k, v in (rep.get("pairs_rejected") or {}).items()} \
        if isinstance(rep.get("pairs_rejected"), dict) else {str(x): "" for x in rep.get("pairs_rejected", [])}
    mism = (rep.get("pair_3d_mismatch_mm") or {}).get("per_pair", {})
    pairs = []
    for lp in sorted(img.glob("left_*.png")):
        k = lp.stem.split("_", 1)[1]
        rp = lp.with_name(f"right_{k}.png")
        pairs.append({"pair": k, "right": rp.exists(), "used": k in used if rep else None,
                      "rejected": rejected.get(k), "mismatch_mm": (mism.get(k) or [None])[0],
                      "distance_mm": (mism.get(k) or [None, None])[1]})
    excluded = sorted(p.stem.split("_", 1)[1] for p in (img / "excluded").glob("left_*.png")) \
        if (img / "excluded").exists() else []
    return {"calibration": d.name, "pairs": pairs, "excluded": excluded,
            "solved": (d / "stereo_calib.yaml").exists(), "report": {k: rep.get(k) for k in (
                "rms_stereo_px", "baseline_mm", "grade", "grade_notes", "board_distance_mm", "image_coverage_left")}}


def _corners(path, pattern, sb):
    from .imaging import detect_chessboard
    key = (str(path), path.stat().st_mtime)
    if key not in _CORNERS:
        im = cv2.imread(str(path))
        ok, c = detect_chessboard(im, tuple(pattern), sb) if im is not None else (False, None)
        _CORNERS[key] = c if ok else None
        if len(_CORNERS) > 400:
            _CORNERS.pop(next(iter(_CORNERS)))
    return _CORNERS[key]


def calib_pair_image(name, pair, mode="corners"):
    """mode corners: both pictures with the detected chessboard; rectified: both pictures rectified
    with horizontal lines - every point must lie on the same line in both (non-parallel cameras are
    corrected by this step); raw: the pictures as captured."""
    cfg, d = _dir(name)
    pair = Path(str(pair)).name
    img = d / "stereo_images"
    lp, rp = img / f"left_{pair}.png", img / f"right_{pair}.png"
    if not lp.exists():
        lp, rp = img / "excluded" / lp.name, img / "excluded" / rp.name
    L, R = cv2.imread(str(lp)), cv2.imread(str(rp))
    if L is None:
        return None
    if R is None:
        R = np.zeros_like(L)
    cb = cfg.chessboard
    if mode == "rectified":
        from .calib_io import load_stereo
        try:
            cal = load_stereo(d, cfg.calibration.get("rectification", "full"))
        except Exception:  # noqa: BLE001
            return _label(np.hstack([L, R]), "not solved yet - rectified view needs a solved calibration")
        (a, b), (c, e) = cal.rectify_maps()
        Lr = cv2.remap(L, a, b, cv2.INTER_LINEAR)
        Rr = cv2.remap(R, c, e, cv2.INTER_LINEAR)
        out = np.hstack([Lr, Rr])
        for y in range(20, out.shape[0], 30):
            cv2.line(out, (0, y), (out.shape[1], y), (0, 255, 0) if (y // 30) % 2 else (0, 200, 255), 1)
        return _label(out, "RECTIFIED: every point lies on the same horizontal line in both pictures")
    if mode == "corners":
        for im, p in ((L, lp), (R, rp)):
            if p.exists():
                c = _corners(p, cb.inner_corners, cb.use_sb_detector)
                if c is not None:
                    cv2.drawChessboardCorners(im, tuple(cb.inner_corners), c, True)
                else:
                    _label(im, "board not found", (0, 0, 255))
    return np.hstack([L, R])


def _label(img, text, col=(255, 255, 255)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return img


def calib_exclude(name, pair, restore=False):
    """Move a pair out of (or back into) the calibration: stereo_images/excluded/ - nothing is deleted."""
    cfg, d = _dir(name)
    pair = Path(str(pair)).name
    img = d / "stereo_images"
    src, dst = (img / "excluded", img) if restore else (img, img / "excluded")
    dst.mkdir(parents=True, exist_ok=True)
    moved = 0
    for side in ("left", "right"):
        f = src / f"{side}_{pair}.png"
        if f.exists():
            shutil.move(str(f), str(dst / f.name))
            moved += 1
    if not moved:
        raise ValueError(f"pair {pair} not found")
    return {"ok": True, "moved": moved}


def image_check(q):
    """Camera check on saved pictures (no cameras needed): sharpness, brightness and blur per camera."""
    cfg = _cfg()
    src = q.get("source", "calib")
    rows = []
    if src == "scan":
        sd = Path(cfg.paths["scans_dir"]) / Path(q.get("session", "")).name
        folders = sorted(sd.glob("view_*"))[:: max(1, len(list(sd.glob('view_*'))) // 8)]
        files = [(f / "left.png", f / "right.png") for f in folders]
        label = sd.name
    else:
        d = ws.calibration_dir(cfg.paths, q.get("calib") or None)
        ls = sorted((d / "stereo_images").glob("left_*.png"))
        ls = ls[:: max(1, len(ls) // 10)]
        files = [(f, f.with_name(f.name.replace("left_", "right_"))) for f in ls]
        label = d.name
    for lp, rp in files:
        r = {"name": lp.parent.name if src == "scan" else lp.stem.split("_", 1)[1]}
        for side, p in (("left", lp), ("right", rp)):
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            lap = cv2.Laplacian(im.astype(np.float32), cv2.CV_32F)
            r[side] = {"sharpness": round(float(lap.var()), 1), "brightness": round(float(im.mean()), 1),
                       "clipped_pct": round(100.0 * float((im >= 250).mean()), 2)}
        rows.append(r)
    out = {"source": label, "rows": rows}
    for side in ("left", "right"):
        v = [r[side]["sharpness"] for r in rows if side in r]
        out[f"median_sharpness_{side}"] = round(float(np.median(v)), 1) if v else None
    prof = ws.calibration_dir(cfg.paths, q.get("calib") or None) / "camera_profile.json"
    if prof.exists():
        try:
            out["blur_px"] = json.loads(prof.read_text()).get("blur")
        except (OSError, ValueError):
            pass
    sl, sr = out.get("median_sharpness_left"), out.get("median_sharpness_right")
    if sl and sr:
        soft = "left" if sl < sr else "right"
        ratio = max(sl, sr) / max(min(sl, sr), 1e-6)
        out["verdict"] = (f"{soft} camera is {ratio:.1f}x less sharp - camera matching deblurs it automatically"
                          if ratio > 1.5 else "both cameras are similarly sharp")
    return out
