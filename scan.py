#!/usr/bin/env python3
"""
STEP 2 - Automatic turntable scan.

The turntable only rotates: there is no axis calibration. The motor angle of every
view is recorded and used later as a ROUGH starting guess for aligning the views.

  python scan.py --name mug
  python scan.py --name mug --views 72 --frames 20
  python scan.py --name mug --no-background      # skip the empty-plate capture

Sequence
  1. BACKGROUND: the EMPTY plate is captured first. reconstruct.py compares every
     view against it to find the object's outline (silhouette) - no calibration.
  2. For every view: rotate -> settle -> flush -> burst -> fuse -> save.
     scan.lighting = white  : the projector is only a stable, even light source
                              (default - depth comes from the object's own texture)
     scan.lighting = pattern: the projector pattern is on during capture, plus an
                              extra white shot per view for clean colours

Output: data/scans/<name>_<timestamp>/
    session.json
    background/view_000/left.png ...         empty plate at every angle (background_mode per_view)
    background/left.png right.png            empty plate once        (background_mode single)
    view_000/left.png right.png              images used for reconstruction
    view_000/left_white.png right_white.png  (only with lighting = pattern) colour images
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from scanner.cameras import StereoRig
from scanner.config import PROJECT_ROOT, load_config, path_of, snapshot
from scanner.fsutil import atomic_write_text
from scanner.imaging import (exposure_stats, fuse_frames, imwrite, raw_frame_count, reject_bad_frames,
                             save_raw_frames, side_by_side)
from scanner.projector import Projector
from scanner.turntable import Turntable

_STOP = False


def _on_sigint(sig, frame):
    global _STOP
    _STOP = True
    print("\n  Ctrl+C - finishing the current view, then stopping safely ...")


class LivePreview:
    """The 'scan' window, kept LIVE for the whole scan: while the turntable moves and settles it
    shows the camera stream, during a burst it shows the frames being captured. Overlay: working
    volume (from the min/max settings), view, angle, phase, progress, exposure."""

    def __init__(self, rig, cfg):
        self.rig, self.cfg = rig, cfg
        self.enabled = bool(cfg.scan.get("preview", True))
        self.status, self.view, self.n_views, self.angle = "", 0, 0, 0.0
        self.t_last = 0.0
        self.box = None
        try:
            from scanner import volume
            from scanner.calib_io import load_stereo
            calib_dir = path_of(cfg, "calib_dir")
            cal = load_stereo(calib_dir, cfg.calibration.get("rectification", "full"))
            v = volume.compute(cfg, cal, volume.load_axis(calib_dir))
            self.box = (volume.project_raw(cal, v["corners"]), volume.project_raw(cal, v["corners"], right=True),
                        f"WORKING VOLUME  r {v['radius']:.0f} mm  h {v['height']:.0f} mm  "
                        f"depth {v['near']:.0f}-{v['far']:.0f} mm")
        except Exception:  # noqa: BLE001  (no calibration yet: no box)
            self.box = None

    def set(self, status=None, view=None, n_views=None, angle=None):
        if status is not None:
            self.status = status
        if view is not None:
            self.view = view
        if n_views is not None:
            self.n_views = n_views
        if angle is not None:
            self.angle = angle

    def draw(self, l, r, message=None):
        from scanner import volume
        l, r = l.copy(), r.copy()
        if self.box is not None:
            volume.draw(l, self.box[0], label=self.box[2])
            volume.draw(r, self.box[1])
        view = side_by_side(l, r)
        sl, sr = exposure_stats(l), exposure_stats(r)
        warn = max(sl["clipped_pct"], sr["clipped_pct"]) > self.cfg.scan.clip_warning_pct
        cv2.putText(view, f"L mean {sl['mean']:.0f} clip {sl['clipped_pct']:.1f}%  |  "
                          f"R mean {sr['mean']:.0f} clip {sr['clipped_pct']:.1f}%",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if warn else (0, 255, 0), 2)
        if message:
            cv2.putText(view, message, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if self.n_views:
            txt = f"VIEW {self.view + 1}/{self.n_views}   {self.angle:6.1f} deg   {self.status}"
            cv2.putText(view, txt, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(view, txt, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 220, 255), 2)
            w = view.shape[1]
            frac = (self.view + (1 if self.status.startswith("CAPTURED") else 0)) / self.n_views
            cv2.rectangle(view, (0, view.shape[0] - 6), (w, view.shape[0]), (40, 40, 40), -1)
            cv2.rectangle(view, (0, view.shape[0] - 6), (int(w * frac), view.shape[0]), (60, 220, 255), -1)
        return view

    def show(self, l, r, message=None):
        if not self.enabled:
            return None
        cv2.imshow("scan", self.draw(l, r, message))
        return cv2.waitKey(1) & 0xFF

    def pump(self):
        """Called by the turntable while it moves/settles: grab + show (~25 fps max)."""
        if not self.enabled or time.perf_counter() - self.t_last < 0.04:
            return
        self.t_last = time.perf_counter()
        l, r = self.rig.read_pair()
        self.show(l, r)

    def on_frame(self, l, r, k, n):
        """Called by the camera burst for every captured frame."""
        if self.n_views:
            self.status = f"CAPTURING {k}/{n}"
        self.show(l, r)


def preview_until_key(rig: StereoRig, cfg, message: str, live: "LivePreview | None" = None) -> bool:
    """Live preview with exposure info. SPACE -> True, Q -> False."""
    print(message)
    plate = cfg.scene.get("plate_center_px")
    roi = cfg.reconstruction.silhouette.get("roi")
    while True:
        l, r = rig.read_pair()
        l = l.copy()
        if plate:                                   # where the object must stand
            cv2.drawMarker(l, tuple(int(v) for v in plate), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
        if roi:                                     # the space that is analysed
            cv2.rectangle(l, tuple(roi[:2]), tuple(roi[2:]), (0, 255, 0), 1)
        if live is not None:
            view = live.draw(l, r, message)
        else:
            view = side_by_side(l, r)
            sl, sr = exposure_stats(l), exposure_stats(r)
            warn = max(sl["clipped_pct"], sr["clipped_pct"]) > cfg.scan.clip_warning_pct
            cv2.putText(view, f"L mean {sl['mean']:.0f} clip {sl['clipped_pct']:.1f}%  |  "
                              f"R mean {sr['mean']:.0f} clip {sr['clipped_pct']:.1f}%",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if warn else (0, 255, 0), 2)
            cv2.putText(view, message, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("scan", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            return True
        if k in (ord("q"), 27):
            return False


def capture_set(rig, proj, cfg, n_frames, folder: Path, ext: str, save_raw: bool, live=None) -> dict:
    """Pattern burst (+ white burst) -> fused images in `folder`. Returns stats."""
    sc = cfg.scan
    white_light = str(sc.lighting).lower() == "white"
    proj.show_white() if white_light else proj.show_pattern()
    rig.flush(int(sc.flush_frames))
    still = {"still": True, "waited_s": 0.0}
    if sc.get("wait_still", True) and hasattr(rig, "wait_still"):
        # do not start the burst while the plate / object still wobbles after the move
        still = rig.wait_still(float(sc.get("still_threshold", 1.5)), float(sc.get("still_max_s", 2.0)),
                               on_frame=live.on_frame if live is not None else None)
    ls, rs, stamps = rig.burst(n_frames, float(sc.capture_duration_s),
                               on_frame=live.on_frame if live is not None else None)
    rej = {"kept": len(ls), "dropped": 0}
    if sc.get("reject_bad_frames", True):
        ls, rs, rej = reject_bad_frames(ls, rs)
    tf = sc.get("trimmed_fraction", 0.2)
    L, R = fuse_frames(ls, sc.fusion, tf), fuse_frames(rs, sc.fusion, tf)
    imwrite(folder / f"left.{ext}", L)
    imwrite(folder / f"right.{ext}", R)
    if save_raw:                                  # individual frames for multi-frame reconstruction
        save_raw_frames(folder, ls, rs, sc)
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in ls]).astype(np.float32)
    stats = {"frame_times_s": stamps, "temporal_noise": float(np.median(g.std(axis=0))),
             "settle": still, "frames_kept": rej["kept"], "frames_dropped": rej["dropped"],
             "exposure_left": exposure_stats(L), "exposure_right": exposure_stats(R)}
    if proj.enabled and sc.capture_white and not white_light:
        proj.show_white()
        rig.flush(int(sc.flush_frames))
        lw, rw, _ = rig.burst(int(sc.white_frames), 0.3)
        imwrite(folder / f"left_white.{ext}", fuse_frames(lw, "median"))
        imwrite(folder / f"right_white.{ext}", fuse_frames(rw, "median"))
        proj.show_pattern()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default="object")
    ap.add_argument("--views", type=int, default=None, help="views per revolution (override)")
    ap.add_argument("--frames", type=int, default=None, help="pattern frames per view (override)")
    ap.add_argument("--no-background", action="store_true", help="skip the empty-plate capture")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sc = cfg.scan
    n_views = int(args.views or sc.views_per_rev)
    n_frames = int(args.frames or sc.frames_per_view)
    ext = sc.image_format.lstrip(".")
    session = path_of(cfg, "scans_dir") / f"{args.name}_{datetime.now():%Y%m%d-%H%M%S}"
    session.mkdir(parents=True)
    meta = {"name": args.name, "created": datetime.now().isoformat(timespec="seconds"),
            "calibration": cfg.get("_calibration"), "program_version": "v11",
            "views_per_rev": n_views, "frames_per_view": n_frames, "config": snapshot(cfg),
            "background": False, "views": []}
    signal.signal(signal.SIGINT, _on_sigint)

    def save_meta():
        # atomic write: the live 3D preview reads this file while the scan is running
        atomic_write_text(session / "session.json", json.dumps(meta, indent=2))   # Windows-safe

    print(f"Scan '{args.name}': {n_views} views x {n_frames} frames -> {session}")
    with StereoRig(cfg) as rig, Turntable(cfg.turntable) as tt, Projector(cfg.projector, PROJECT_ROOT) as proj:
        live = LivePreview(rig, cfg)
        tt.on_wait = live.pump                      # the window stays live while the plate turns
        keep_raw = raw_frame_count(sc, n_frames) > 0
        if keep_raw:
            print(f"  multi-frame: keeping {raw_frame_count(sc, n_frames)} raw frames per view")
        if not proj.enabled:
            print("  projector control: none -> no white images (colours will show the pattern)")
        if sc.capture_background and not args.no_background:
            if not preview_until_key(rig, cfg, "EMPTY plate (remove object) - SPACE capture, Q abort", live):
                return
            if str(sc.background_mode).lower() == "per_view":
                # empty plate at EVERY scan angle: the rotating plate, its screws/holes and
                # the hub under it then look identical in object and background images
                print(f"  capturing the empty plate at all {n_views} angles ...")
                for i in range(n_views):
                    if _STOP:
                        return
                    live.set(status="BACKGROUND - MOVING", view=i, n_views=n_views, angle=360.0 * i / n_views)
                    tt.goto_view(i, n_views)
                    capture_set(rig, proj, cfg, max(5, n_frames // 2), session / "background" / f"view_{i:03d}",
                                ext, False, live)
                    print(f"    background {i + 1}/{n_views}", end="\r")
                tt.finish_revolution()
                meta["background"] = "per_view"
            else:
                capture_set(rig, proj, cfg, n_frames, session / "background", ext, False, live)
                meta["background"] = "single"
            save_meta()
            print("\n  background captured")
        live.set(n_views=0)
        if not preview_until_key(rig, cfg, "Place the OBJECT - SPACE start, Q abort", live):
            return

        t0 = time.time()
        for i in range(n_views):
            if _STOP:
                break
            live.set(status="MOVING", view=i, n_views=n_views, angle=tt.angle_of_position())
            moved = tt.goto_view(i, n_views)
            live.set(status="CAPTURING", angle=tt.angle_of_position())
            stats = capture_set(rig, proj, cfg, n_frames, session / f"view_{i:03d}", ext, keep_raw, live)
            angle = tt.angle_of_position()
            live.set(status="CAPTURED")
            meta["views"].append({"index": i, "angle_deg": angle, "motor_position": tt.position,
                                  "steps_moved": moved, **stats})
            save_meta()
            clip = max(stats["exposure_left"]["clipped_pct"], stats["exposure_right"]["clipped_pct"])
            warn = "  [SATURATED]" if clip > sc.clip_warning_pct else ""
            print(f"  view {i + 1:3d}/{n_views}  {angle:7.2f} deg  "
                  f"temporal noise {stats['temporal_noise']:4.1f}{warn}")
            cv2.waitKey(1)

        live.set(status="RETURNING TO ZERO")
        if _STOP:
            tt.goto_angle(0.0)
        else:
            tt.finish_revolution()
        meta["duration_s"] = time.time() - t0
        meta["completed"] = not _STOP
        save_meta()
    cv2.destroyAllWindows()
    print(f"\nDone in {meta['duration_s']:.0f} s. Next:\n  python reconstruct.py \"{session}\"")


if __name__ == "__main__":
    from scanner.errors import run_cli
    run_cli(main)
