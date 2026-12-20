#!/usr/bin/env python3
"""
STEP 1 - Calibration of the two cameras (lenses + their exact relative position).
The turntable needs NO calibration: reconstruct.py works out its axis by itself.

Sub-commands
------------
  capture   live preview; save chessboard image pairs (SPACE / auto mode)
  solve     compute intrinsics + stereo extrinsics + rectification, save YAML
  check     live rectified preview with epipolar lines (visual sanity check)

Typical session (the projector is switched to plain white automatically when
projector.control = window; otherwise turn it off or show white yourself):
  python calibrate.py capture
  python calibrate.py solve
  python calibrate.py check
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from scanner.calib_io import STEREO_FILE, StereoCalib, load_stereo
from scanner.config import PROJECT_ROOT, load_config, path_of
from scanner.geometry import triangulate_rectified
from scanner.imaging import (align_corner_order, board_object_points, detect_chessboard,
                             fuse_frames, imread, imwrite, side_by_side)


# =============================================================================
#  capture
# =============================================================================
def _subpix(img, corners):
    """Sub-pixel corners from the quick preview detection (cheap: small windows)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    c = corners.astype(np.float32).reshape(-1, 1, 2).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    return cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), crit).reshape(-1, 2)


def _board_sharpness(img, corners):
    """Focus measure inside the board (variance of the Laplacian) - 0 when unknown."""
    if corners is None:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(corners.reshape(-1, 2).astype(np.int32)), 255)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap[m > 0].var()) if (m > 0).any() else 0.0


def _pairs_on_disk(out):
    return sum(1 for lp in out.glob("left_*.png") if lp.with_name(lp.name.replace("left_", "right_")).exists())


class _Remote:
    """Commands from the control center (one per line on stdin): capture, auto, auto_on,
    auto_off, new_set, quit. Lets the browser buttons / keys drive the capture - the OpenCV
    window does not need keyboard focus."""

    def __init__(self, enabled):
        import queue
        import threading
        self.q = queue.Queue()
        if enabled:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd:
                self.q.put(cmd)

    def get(self):
        try:
            return self.q.get_nowait()
        except Exception:  # noqa: BLE001  (queue.Empty)
            return None


def cmd_capture(cfg, args) -> None:
    from scanner.cameras import StereoRig
    from scanner.projector import Projector

    out = path_of(cfg, "calib_images")
    out.mkdir(parents=True, exist_ok=True)
    calib_dir = path_of(cfg, "calib_dir")
    calib_dir.mkdir(parents=True, exist_ok=True)
    live_jpg, status_file = calib_dir / "capture_live.jpg", calib_dir / "capture_status.json"

    def next_index():
        existing = sorted(list(out.glob("left_*.png")) + list(out.glob("right_*.png")))
        nums = [int(p.stem.split("_")[1]) for p in existing if p.stem.split("_")[1].isdigit()]
        return max(nums) + 1 if nums else 0

    idx = next_index()
    cb, cc = cfg.chessboard, cfg.calibration
    # stillness on SUB-PIXEL corners, median over the board (a single noisy corner does not count)
    still_px = float(cc.get("still_max_motion_px", 0.5))
    burst_px = float(cc.get("burst_max_motion_px", 1.0))
    still_s = float(cc.get("still_time_s", 0.6))
    min_sharp = float(cc.get("min_board_sharpness", 40.0))
    auto = not args.manual
    remote = _Remote(args.remote)
    last_centroid, coverage = None, None
    prev, still_since = None, None
    msg, msg_col, msg_until = "", (255, 255, 255), 0.0
    t_status = 0.0
    sharp = (0.0, 0.0)
    gui = True

    def say(text, col=(255, 255, 255), secs=3.0):
        nonlocal msg, msg_col, msg_until
        msg, msg_col, msg_until = text, col, time.time() + secs
        print("  " + text, flush=True)

    print(__doc__)
    print("Keys (camera window or the control center): SPACE = save pair now | A = auto on/off | "
          "N = new set (old images archived) | Q/ESC = finish")
    print("TIP: rest the board on something (box, books, stand) for each pose - the two")
    print("     webcams are not synchronised, so a moving board gives bad pairs.")
    with StereoRig(cfg) as rig, Projector(cfg.projector, PROJECT_ROOT) as proj:
        proj.show_white()          # the pattern would confuse chessboard detection
        while True:
            l, r = rig.read_pair()
            okl, cl = detect_chessboard(l, cb.inner_corners, fast=True)
            okr, cr = detect_chessboard(r, cb.inner_corners, fast=True)
            if okl:
                cl = _subpix(l, cl).reshape(-1, 1, 2)
            if okr:
                cr = align_corner_order(cl, _subpix(r, cr).reshape(-1, 1, 2)) if okl else _subpix(r, cr).reshape(-1, 1, 2)
            if coverage is None:
                coverage = np.zeros(l.shape[:2], np.uint8)
            both = okl and okr
            # ---- stillness: median sub-pixel corner motion between consecutive frames, both cameras
            motion = None
            if both:
                cur = (cl.reshape(-1, 2), cr.reshape(-1, 2))
                if prev is not None and prev[0].shape == cur[0].shape:
                    motion = max(float(np.median(np.linalg.norm(cur[k] - prev[k], axis=1))) for k in (0, 1))
                prev = cur
                sharp = (_board_sharpness(l, cl), _board_sharpness(r, cr))
            else:
                prev = None
            if motion is not None and motion < still_px:
                still_since = still_since or time.time()
            elif motion is not None:
                still_since = None
            if not both:
                still_since = None
            still = still_since is not None and time.time() - still_since >= still_s

            # ---- requests: keyboard in the camera window, or the control center (stdin)
            key = -1
            vl, vr = l.copy(), r.copy()
            vl[coverage > 0] = (0.6 * vl[coverage > 0] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
            if okl:
                cv2.drawChessboardCorners(vl, tuple(cb.inner_corners), cl, okl)
            if okr:
                cv2.drawChessboardCorners(vr, tuple(cb.inner_corners), cr, okr)
            view = side_by_side(vl, vr)
            cov = 100.0 * (coverage > 0).mean()
            n_pairs = _pairs_on_disk(out)
            if not both:
                txt, col = (f"board not seen by the {'LEFT' if not okl else 'RIGHT'} camera"
                            if (okl or okr) else "board not seen - show the whole chessboard to both cameras"), (0, 0, 255)
            elif not still and still_since is not None:
                txt, col = "still - hold it a moment ...", (0, 220, 180)
            elif not still:
                txt, col = (f"HOLD STILL ... (moving {motion:.1f} px)" if motion is not None else "HOLD STILL ..."), (0, 165, 255)
            else:
                txt, col = "STILL - " + ("auto capture" if auto else "press SPACE / Capture"), (0, 255, 0)
            blur = None
            if both and min(sharp) < min_sharp:
                blur = "LEFT" if sharp[0] < sharp[1] else "RIGHT"
            cv2.rectangle(view, (0, 0), (view.shape[1], 80), (0, 0, 0), -1)
            cv2.putText(view, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            cv2.putText(view, f"pairs {n_pairs}/{cc.target_pairs}   coverage {cov:4.1f}%   auto {'ON' if auto else 'off'}"
                              f"   sharpness L {sharp[0]:.0f} / R {sharp[1]:.0f}",
                        (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if time.time() < msg_until:
                cv2.putText(view, msg, (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, msg_col, 2)
            elif blur:
                cv2.putText(view, f"{blur} camera blurry - refocus it (tools/camera_check.py) or add light",
                            (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            else:
                cv2.putText(view, "cover corners + edges, near and far, tilt the board up to ~40 deg",
                            (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            if gui:
                try:
                    cv2.imshow("calibration capture", view)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    gui = False             # no display: the control center shows the preview
            if time.time() - t_status > 0.25:  # preview + status for the control center
                t_status = time.time()
                try:
                    small = cv2.resize(view, (view.shape[1] // 2, view.shape[0] // 2), interpolation=cv2.INTER_AREA) \
                        if view.shape[1] > 1400 else view
                    ok_, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    tmp = live_jpg.with_suffix(".tmp")
                    tmp.write_bytes(buf.tobytes())
                    os.replace(tmp, live_jpg)
                    st = {"t": time.time(), "pairs": n_pairs, "target": int(cc.target_pairs), "auto": auto,
                          "both": bool(both), "still": bool(still), "text": txt,
                          "message": msg if time.time() < msg_until else "", "coverage": round(cov, 1),
                          "sharpness": [round(sharp[0]), round(sharp[1])], "blurry": blur}
                    tmp = status_file.with_suffix(".tmp")
                    tmp.write_text(json.dumps(st))
                    os.replace(tmp, status_file)
                except OSError:
                    pass
            cmd = remote.get()
            save = manual = False
            if key == ord(" ") or cmd == "capture":
                if both:
                    save = manual = True
                else:
                    say("not saved: " + txt, (0, 0, 255))
            elif key in (ord("a"), ord("A")) or cmd in ("auto", "auto_on", "auto_off"):
                auto = (not auto) if cmd in (None, "auto") else cmd == "auto_on"
                say(f"auto capture {'ON' if auto else 'off'}")
            elif key in (ord("n"), ord("N")) or cmd == "new_set":
                files = list(out.glob("left_*.png")) + list(out.glob("right_*.png"))
                if files:
                    arch = out / ("old_" + time.strftime("%Y%m%d-%H%M%S"))
                    arch.mkdir()
                    for f in files:
                        os.replace(f, arch / f.name)
                    say(f"new set: {len(files)} old images moved to {arch.name}", (0, 255, 255))
                idx, last_centroid = 0, None
                coverage[:] = 0
            elif key in (ord("q"), 27) or cmd == "quit":
                break
            if auto and both and still and not save:
                centroid = cl.reshape(-1, 2).mean(axis=0)
                diag = np.hypot(*l.shape[:2][::-1])
                if last_centroid is None or np.linalg.norm(centroid - last_centroid) > \
                        cc.auto_capture_min_motion * diag:
                    save = True
            if save:
                ls, rs, _ = rig.burst(5, 0.3)
                # the board must not move during the burst: first vs last frame, BOTH cameras,
                # median sub-pixel motion (unsynchronised webcams: motion = mismatched pairs)
                moved, reason = None, None
                for k_, frames in enumerate((ls, rs)):
                    ok_a, ca = detect_chessboard(frames[0], cb.inner_corners, fast=True)
                    ok_b, cb2 = detect_chessboard(frames[-1], cb.inner_corners, fast=True)
                    if not (ok_a and ok_b):
                        reason = f"board lost by the {'LEFT' if k_ == 0 else 'RIGHT'} camera during the shot"
                        break
                    ca, cb2 = _subpix(frames[0], ca), _subpix(frames[-1], cb2)
                    cb2 = align_corner_order(ca.reshape(-1, 1, 2), cb2.reshape(-1, 1, 2)).reshape(-1, 2)
                    mv = float(np.median(np.linalg.norm(ca - cb2, axis=1)))
                    moved = mv if moved is None else max(moved, mv)
                if reason is None and moved is not None and moved > burst_px * (2.0 if manual else 1.0):
                    reason = f"board moved {moved:.1f} px during the shot - rest it on something and hold still"
                Lf, Rf = fuse_frames(ls, "median"), fuse_frames(rs, "median")
                if reason is None:
                    okL, cL = detect_chessboard(Lf, cb.inner_corners, cb.use_sb_detector)
                    okR, _ = detect_chessboard(Rf, cb.inner_corners, cb.use_sb_detector)
                    if not (okL and okR):
                        reason = f"board not found precisely by the {'LEFT' if not okL else 'RIGHT'} camera (blur / glare?)"
                if reason is not None:
                    say("NOT saved: " + reason, (0, 0, 255), 4.0)
                    still_since = None
                    if not manual:
                        last_centroid = cl.reshape(-1, 2).mean(axis=0) if last_centroid is None else last_centroid
                    continue
                idx = max(idx, next_index())
                imwrite(out / f"left_{idx:03d}.png", Lf)
                imwrite(out / f"right_{idx:03d}.png", Rf)
                cv2.fillConvexPoly(coverage, cv2.convexHull(cl.reshape(-1, 2).astype(np.int32)), 255)
                last_centroid = cl.reshape(-1, 2).mean(axis=0)
                still_since = None
                n_pairs = _pairs_on_disk(out)
                say(f"SAVED pair {idx:03d}  ({n_pairs} pairs, coverage {100.0 * (coverage > 0).mean():.0f}%)"
                    + ("  - move the board to a new pose" if auto else ""), (0, 255, 0))
                idx += 1
                if n_pairs == int(cc.target_pairs):
                    say(f"reached {cc.target_pairs} pairs - finish (Q), then run 1.3 Calibration solve", (0, 255, 255), 6.0)
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass
    for f in (live_jpg, status_file):
        try:
            f.unlink()
        except OSError:
            pass
    print(f"capture finished: {_pairs_on_disk(out)} pairs in {out}")


# =============================================================================
#  solve
# =============================================================================
def _calib_flags(cc) -> int:
    flags = 0
    if cc.get("rational_model", False):
        flags |= cv2.CALIB_RATIONAL_MODEL
    if cc.get("fix_k3", True) and not cc.get("rational_model", False):
        flags |= cv2.CALIB_FIX_K3
    return flags


def _mono(obj, img, size, flags):
    res = cv2.calibrateCameraExtended(obj, img, size, None, None, flags=flags,
                                      criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9))
    rms, K, D = res[0], res[1], res[2]
    per_view = np.asarray(res[-1]).ravel()
    return rms, K, D, per_view


def _stereo(obj, il, ir, K1, D1, K2, D2, size, flags):
    res = cv2.stereoCalibrateExtended(
        obj, il, ir, K1, D1, K2, D2, size, np.eye(3), np.zeros((3, 1)), flags=flags,
        criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-10))
    rms, K1, D1, K2, D2, R, T = res[:7]
    per_view = np.asarray(res[-1]).reshape(len(obj), -1).max(axis=1)
    return rms, K1, D1, K2, D2, R, T.reshape(3, 1), per_view


def _outliers(err: np.ndarray, cc) -> np.ndarray:
    """A view is an outlier if its error exceeds the absolute limit, or if it is a
    statistical outlier AND noticeably bad (never drop views that are already good)."""
    floor = float(cc.get("min_drop_error_px", 0.25))
    stat = err > err.mean() + float(cc.outlier_sigma) * err.std()
    return (err > float(cc.max_view_error_px)) | (stat & (err > floor))


def _pair_consistency(o, a, b, K1, D1, K2, D2, R, T):
    """Per pair: how well the board seen by the LEFT camera, moved by the stereo pose (R, T),
    lands on the board seen by the RIGHT camera (mm, median over the corners), and the board
    distance (mm). Pairs shot while the board moved (unsynchronised webcams) or blurred disagree
    in 3D even when each picture alone fits well - the 2D error does not reveal them."""
    err, dist = [], []
    for obj, ca, cbb in zip(o, a, b):
        ok1, r1, t1 = cv2.solvePnP(obj, ca, K1, D1, flags=cv2.SOLVEPNP_ITERATIVE)
        ok2, r2, t2 = cv2.solvePnP(obj, cbb, K2, D2, flags=cv2.SOLVEPNP_ITERATIVE)
        if not (ok1 and ok2):
            err.append(np.inf)
            dist.append(np.nan)
            continue
        XL = obj.reshape(-1, 3) @ cv2.Rodrigues(r1)[0].T + t1.reshape(3)
        pred = XL @ R.T + T.reshape(3)
        XR = obj.reshape(-1, 3) @ cv2.Rodrigues(r2)[0].T + t2.reshape(3)
        err.append(float(np.median(np.linalg.norm(pred - XR, axis=1))))
        dist.append(float(np.median(XL[:, 2])))
    return np.asarray(err), np.asarray(dist)


def _inconsistent(err, dist, cc):
    """Pairs whose 3D disagreement is far above what their distance explains."""
    n = err / np.maximum(np.nan_to_num(dist, nan=1e9), 300.0) * 1000.0      # mm per metre of distance
    good = np.isfinite(n)
    if good.sum() < 6:
        return ~good
    med = float(np.median(n[good]))
    mad = float(np.median(np.abs(n[good] - med))) * 1.4826
    lim = max(float(cc.get("consistency_floor_mm_per_m", 1.5)), med + 4.0 * mad, 2.5 * med)
    return ~good | (n > lim)


def cmd_solve(cfg, args) -> None:
    cb, cc = cfg.chessboard, cfg.calibration
    src = Path(args.images) if args.images else path_of(cfg, "calib_images")
    lefts = sorted(src.glob("left_*.png"))
    if not lefts:
        sys.exit(f"no left_*.png images in {src}")
    objp = board_object_points(cb.inner_corners, cb.square_size_mm)

    names, obj, il, ir = [], [], [], []
    size = None
    # blur of each camera (ISO 12233 slanted edge on the chessboard edges) -> camera_profile.json;
    # the softer camera's corners of NEAR boards are found on a deblurred picture (held-out test on
    # real pictures: -11 % 3D error at scanning distance; far boards keep the plain picture)
    out_dir = path_of(cfg, "calib_dir")
    deb, soft = None, None
    try:
        from scanner.enhance import Deblur, load_profile, measure_blur, save_profile
        blur = measure_blur(src, cb.inner_corners, cb.use_sb_detector)
        if blur:
            prof = load_profile(out_dir) or {}
            prof["blur"] = blur
            save_profile(out_dir, prof)
            extra = float(np.sqrt(abs(blur["left"] ** 2 - blur["right"] ** 2)))
            if cc.get("deblur_soft_camera_corners", True) and extra >= 0.35:
                soft = 0 if blur["left"] > blur["right"] else 1
                deb = Deblur(extra, nsr=0.01)
                print(f"  {['left', 'right'][soft]} camera is softer: its corners on near boards are found on a "
                      f"deblurred picture ({extra:.2f} px)")
    except Exception as e:  # noqa: BLE001  (an improvement must never stop a calibration)
        print(f"  blur measurement skipped: {e}")
    near_px = float(cc.get("deblur_min_square_px", 22))
    print(f"Detecting chessboards in {len(lefts)} pairs ...")
    for lp in lefts:
        rp = lp.with_name(lp.name.replace("left_", "right_"))
        if not rp.exists():
            continue
        L, R = imread(lp), imread(rp)
        size = (L.shape[1], L.shape[0])
        okl, cl = detect_chessboard(L, cb.inner_corners, cb.use_sb_detector)
        okr, cr = detect_chessboard(R, cb.inner_corners, cb.use_sb_detector)
        if deb is not None and okl and okr:
            c = (cl, cr)[soft].reshape(int(cb.inner_corners[1]), int(cb.inner_corners[0]), 2)
            if float(np.median(np.linalg.norm(np.diff(c, axis=1), axis=2))) >= near_px:
                ok2, c2 = detect_chessboard(deb((L, R)[soft]), cb.inner_corners, cb.use_sb_detector)
                if ok2:
                    if soft == 0:
                        cl = c2
                    else:
                        cr = c2
        if okl and okr:
            names.append(lp.stem.split("_")[1])
            obj.append(objp.copy())
            il.append(cl)
            ir.append(align_corner_order(cl, cr))
        else:
            print(f"  {lp.stem}: board not found in {'left' if not okl else 'right'} - skipped")
    print(f"  usable pairs: {len(names)}")
    if len(names) < cc.min_pairs:
        sys.exit(f"need at least {cc.min_pairs} pairs (have {len(names)}). Capture more.")

    flags = _calib_flags(cc)
    keep = np.ones(len(names), bool)
    for it in range(4):
        sel = np.where(keep)[0]
        o = [obj[i] for i in sel]
        a = [il[i] for i in sel]
        b = [ir[i] for i in sel]
        rms_l, K1, D1, ev_l = _mono(o, a, size, flags)
        rms_r, K2, D2, ev_r = _mono(o, b, size, flags)
        rms_s, *_, ev_s = _stereo(o, a, b, K1, D1, K2, D2, size, flags | cv2.CALIB_FIX_INTRINSIC)
        bad = _outliers(ev_l, cc) | _outliers(ev_r, cc) | _outliers(ev_s, cc)
        print(f"  pass {it}: views={len(sel)} RMS left={rms_l:.3f} right={rms_r:.3f} "
              f"stereo={rms_s:.3f} px, outliers={int(bad.sum())}")
        if not bad.any() or len(sel) - bad.sum() < cc.min_pairs:
            break
        for i in sel[bad]:
            print(f"    dropping pair {names[i]}")
        keep[sel[bad]] = False

    sel = np.where(keep)[0]
    o = [obj[i] for i in sel]
    a = [il[i] for i in sel]
    b = [ir[i] for i in sel]
    rms_s, K1, D1, K2, D2, R, T, ev_s = _stereo(o, a, b, K1, D1, K2, D2, size,
                                                flags | cv2.CALIB_FIX_INTRINSIC)
    if cc.get("refine_intrinsics_in_stereo", True):
        rms2, K1r, D1r, K2r, D2r, Rr, Tr, ev2 = _stereo(
            o, a, b, K1, D1, K2, D2, size, flags | cv2.CALIB_USE_INTRINSIC_GUESS)
        if rms2 <= rms_s:
            rms_s, K1, D1, K2, D2, R, T, ev_s = rms2, K1r, D1r, K2r, D2r, Rr, Tr, ev2
            print(f"  joint refinement: stereo RMS {rms_s:.4f} px")

    # ---- 3D consistency: drop pairs that disagree in 3D (board moved / blurred), solve again
    err3, dist3 = _pair_consistency(o, a, b, K1, D1, K2, D2, R, T)
    if cc.get("reject_inconsistent_pairs", True):
        bad3 = _inconsistent(err3, dist3, cc)
        if bad3.any() and len(sel) - bad3.sum() >= cc.min_pairs and bad3.sum() <= 0.3 * len(sel):
            for i, e, d in zip(sel[bad3], err3[bad3], dist3[bad3]):
                print(f"    dropping pair {names[i]}: 3D mismatch {e:.1f} mm at {d:.0f} mm (board moved during the shot?)")
            keep[sel[bad3]] = False
            sel = np.where(keep)[0]
            o = [obj[i] for i in sel]
            a = [il[i] for i in sel]
            b = [ir[i] for i in sel]
            rms_l, K1, D1, _ = _mono(o, a, size, flags)
            rms_r, K2, D2, _ = _mono(o, b, size, flags)
            rms_s, K1, D1, K2, D2, R, T, ev_s = _stereo(o, a, b, K1, D1, K2, D2, size, flags | cv2.CALIB_FIX_INTRINSIC)
            if cc.get("refine_intrinsics_in_stereo", True):
                rms2, K1r, D1r, K2r, D2r, Rr, Tr, ev2 = _stereo(
                    o, a, b, K1, D1, K2, D2, size, flags | cv2.CALIB_USE_INTRINSIC_GUESS)
                if rms2 <= rms_s:
                    rms_s, K1, D1, K2, D2, R, T, ev_s = rms2, K1r, D1r, K2r, D2r, Rr, Tr, ev2
            print(f"  after the 3D check: {len(sel)} pairs, stereo RMS {rms_s:.4f} px")
            err3, dist3 = _pair_consistency(o, a, b, K1, D1, K2, D2, R, T)

    # Without CALIB_ZERO_DISPARITY the two rectified principal points may differ, which
    # keeps a close object (300 mm, 200 mm baseline) inside BOTH rectified images and
    # shrinks the disparity range. Q carries the offset, so depth stays exact.
    rect_flags = cv2.CALIB_ZERO_DISPARITY if cc.get("rectify_zero_disparity", False) else 0
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=rect_flags, alpha=float(cc.rectify_alpha))
    calib = StereoCalib(size, K1, D1, K2, D2, R, T, R1, R2, P1, P2, Q, float(rms_s),
                        extra={"roi1": list(roi1), "roi2": list(roi2)})

    # ---------------------------------------------------------- validation
    epi, sq_err = [], []
    cols, rows = cb.inner_corners
    for ca, cbb in zip(a, b):
        ul = cv2.undistortPoints(ca, K1, D1, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(cbb, K2, D2, R=R2, P=P2).reshape(-1, 2)
        epi.append(np.abs(ul[:, 1] - ur[:, 1]))
        X = triangulate_rectified(calib, ca.reshape(-1, 2), cbb.reshape(-1, 2)).reshape(rows, cols, 3)
        d = np.concatenate([np.linalg.norm(np.diff(X, axis=1), axis=2).ravel(),
                            np.linalg.norm(np.diff(X, axis=0), axis=2).ravel()])
        sq_err.append(d - cb.square_size_mm)
    epi = np.concatenate(epi)
    sq_err = np.concatenate(sq_err)
    baseline = calib.baseline_mm
    report = {
        "pairs_used": [names[i] for i in sel],
        "pairs_rejected": [names[i] for i in np.where(~keep)[0]],
        "image_size": size,
        "rms_stereo_px": float(rms_s),
        "per_view_error_px": {names[i]: float(e) for i, e in zip(sel, ev_s)},
        "baseline_mm": baseline,
        "focal_rectified_px": calib.f_rect,
        "epipolar_error_px": {"mean": float(epi.mean()), "p95": float(np.percentile(epi, 95)),
                              "max": float(epi.max())},
        "square_size_error_mm": {"mean": float(sq_err.mean()), "std": float(sq_err.std()),
                                 "abs_p95": float(np.percentile(np.abs(sq_err), 95))},
        "rotation_between_cameras_deg": float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))),
        "depth_resolution_at_300mm_mm": float(300.0 ** 2 / calib.fB * (1 / 16)),
        "disparity_offset_px": calib.d_offset,
    }
    # 3D accuracy where objects are scanned (boards within 700 mm), and how varied the poses were
    fin = np.isfinite(err3)
    near = fin & (dist3 <= float(cc.get("working_distance_mm", 700)))
    e_near = float(np.median(err3[near])) if near.sum() >= 3 else float(np.median(err3[fin]))
    tilts = []
    for obj_, ca in zip(o, a):
        okp, rv, _ = cv2.solvePnP(obj_, ca, K1, D1)
        if okp:
            nrm = cv2.Rodrigues(rv)[0][:, 2]
            tilts.append(float(np.degrees(np.arccos(min(1.0, abs(nrm[2]))))))
    cov = np.zeros((size[1] // 8, size[0] // 8), np.uint8)
    for ca in a:
        cv2.fillConvexPoly(cov, cv2.convexHull((ca.reshape(-1, 2) / 8).astype(np.int32)), 1)
    report.update({
        "pair_3d_mismatch_mm": {"median_near": round(e_near, 3), "median_all": round(float(np.median(err3[fin])), 3),
                                "per_pair": {names[i]: [round(float(e), 2), round(float(d))] for i, e, d in zip(sel, err3, dist3)}},
        "board_distance_mm": [round(float(np.nanmin(dist3))), round(float(np.nanmax(dist3)))],
        "board_tilt_deg": {"median": round(float(np.median(tilts)), 1) if tilts else None,
                           "max": round(float(np.max(tilts)), 1) if tilts else None},
        "image_coverage_left": round(float(cov.mean()), 3),
    })
    out_dir = path_of(cfg, "calib_dir")
    calib.save(out_dir / STEREO_FILE)
    with open(out_dir / "stereo_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # rectified preview with horizontal lines
    m1, m2 = calib.rectify_maps()
    L = imread(src / f"left_{names[sel[0]]}.png")
    Rimg = imread(src / f"right_{names[sel[0]]}.png")
    rl = cv2.remap(L, m1[0], m1[1], cv2.INTER_LINEAR)
    rr = cv2.remap(Rimg, m2[0], m2[1], cv2.INTER_LINEAR)
    pair = np.hstack([rl, rr])
    for y in range(0, pair.shape[0], 40):
        cv2.line(pair, (0, y), (pair.shape[1], y), (0, 255, 0), 1)
    imwrite(out_dir / "rectified_check.jpg", pair)

    print("\n================ STEREO CALIBRATION ================")
    print(f"  stereo RMS reprojection : {rms_s:.4f} px   (good: < 0.5)")
    print(f"  epipolar error          : mean {epi.mean():.3f}  p95 {np.percentile(epi, 95):.3f} px")
    print(f"  baseline                : {baseline:.2f} mm (nominal {cc.nominal_baseline_mm})")
    print(f"  square size error       : {sq_err.mean():+.3f} +- {sq_err.std():.3f} mm")
    print(f"  depth step @300mm       : {report['depth_resolution_at_300mm_mm']:.3f} mm per 1/16 px")
    if abs(baseline - cc.nominal_baseline_mm) > 0.05 * cc.nominal_baseline_mm:
        print(f"  NOTE: measured baseline {baseline:.1f} mm differs from nominal_baseline_mm "
              f"({cc.nominal_baseline_mm}). If you measured the camera spacing yourself, check "
              "square_size_mm; otherwise just update nominal_baseline_mm.")
    p95 = float(np.percentile(epi, 95))
    e3 = report["pair_3d_mismatch_mm"]["median_near"]
    cover = report["image_coverage_left"]
    print(f"  3D agreement of the pairs: {e3:.2f} mm (median, boards within "
          f"{cc.get('working_distance_mm', 700)} mm) | board distance {report['board_distance_mm']} mm | "
          f"image covered {100 * cover:.0f}% | tilt median {report['board_tilt_deg']['median']} deg")
    grade = "good" if rms_s < 0.4 and p95 < 0.5 else "ok" if rms_s < 0.8 and p95 < 1.0 else "poor"
    notes = []
    if e3 > 1.5:
        grade = "poor" if e3 > 3.0 else ("ok" if grade == "good" else grade)
        notes.append(f"pairs disagree in 3D by {e3:.1f} mm - the board moved or was blurry while shooting")
    if cover < 0.45:
        grade = "ok" if grade == "good" else grade
        notes.append(f"only {100 * cover:.0f}% of the picture covered - also hold the board near the corners and edges")
    near_n = int(np.sum(np.isfinite(dist3) & (dist3 <= float(cc.get("working_distance_mm", 700)))))
    if near_n < 8:
        notes.append(f"only {near_n} pairs at scanning distance - add some with the board where objects stand")
    report["grade"] = grade
    report["grade_notes"] = notes
    with open(out_dir / "stereo_report.json", "w") as f:
        json.dump(report, f, indent=2)
    if grade == "good":
        verdict = "GOOD - ready to scan"
    elif grade == "ok":
        verdict = "OK - usable; capture more still, well-spread pairs for better accuracy"
    else:
        verdict = ("POOR - recalibrate: 1) focus both cameras (tools/camera_check.py), 2) rest the "
                   "board on a stand for every pose, 3) cover the image corners, 4) tilt the board more")
    for n_ in notes:
        verdict += "\n  - " + n_
    rejected = int((~keep).sum())
    if rejected > 0.3 * len(keep):
        verdict += f"\n  {rejected} of {len(keep)} pairs were rejected -> board probably moved / was blurry"
    print(f"\n  VERDICT: {verdict}")
    print(f"  saved -> {out_dir / STEREO_FILE}")


# =============================================================================
#  check
# =============================================================================
def cmd_check(cfg, args) -> None:
    from scanner.cameras import StereoRig
    calib = load_stereo(path_of(cfg, "calib_dir"), cfg.calibration.get("rectification", "full"))
    m1, m2 = calib.rectify_maps()
    print("Rectified live view. Features must lie on the same green line. Q to quit.")
    with StereoRig(cfg) as rig:
        while True:
            l, r = rig.read_pair()
            rl = cv2.remap(l, m1[0], m1[1], cv2.INTER_LINEAR)
            rr = cv2.remap(r, m2[0], m2[1], cv2.INTER_LINEAR)
            view = side_by_side(rl, rr)
            for y in range(0, view.shape[0], 30):
                cv2.line(view, (0, y), (view.shape[1], y), (0, 255, 0), 1)
            cv2.imshow("rectified check", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["capture", "solve", "check"])
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--images", default=None, help="override the image folder (solve)")
    ap.add_argument("--remote", action="store_true", help="capture: also take commands from stdin (control center)")
    ap.add_argument("--manual", action="store_true", help="capture: start with auto capture off")
    args = ap.parse_args()
    cfg = load_config(args.config)
    {"capture": cmd_capture, "solve": cmd_solve, "check": cmd_check}[args.command](cfg, args)


if __name__ == "__main__":
    from scanner.errors import run_cli
    run_cli(main)
