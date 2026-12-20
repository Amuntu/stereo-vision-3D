#!/usr/bin/env python3
"""
Live tuning of the silhouette and stereo settings on one view of a scan.

  python tools/tune.py data/scans/cup_20261216-150000 --view 0

Window "tune" shows:  left image + silhouette outline (green) | stereo depth (colour)
Move the sliders until the green outline hugs the object (no table, no shadow) and
the depth image covers the textured parts without speckles. Press:
  S  print the matching config.yaml lines (copy them into config.yaml)
  N / P  next / previous view
  Q  quit
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanner.calib_io import load_stereo          # noqa: E402
from scanner.config import Cfg, load_config, path_of            # noqa: E402
from scanner.imaging import colorize_disparity, imread, preprocess_for_matching  # noqa: E402
from scanner.silhouette import SilhouetteExtractor, bbox        # noqa: E402
from scanner.stereo import StereoMatcher, clean_disparity, raw_roi_to_rectified  # noqa: E402

SLIDERS = [  # (name, config section, key, min, max, scale)
    ("sil threshold", "silhouette", "threshold", 1, 80, 1),
    ("sil shadow ncc x100", "silhouette", "shadow_min_ncc", 0, 100, 0.01),
    ("sil close px", "silhouette", "close_px", 0, 25, 1),
    ("sgbm block (odd)", "sgbm", "block_size", 3, 15, 1),
    ("sgbm uniqueness", "sgbm", "uniqueness_ratio", 0, 30, 1),
    ("sgbm p2 factor", "sgbm", "p2_factor", 8, 96, 1),
    ("lr max diff x10", "lr_check", "max_diff_px", 1, 40, 0.1),
    ("edge jump x10", "disparity_filter", "edge_jump_px", 5, 80, 0.1),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rc = json.loads(json.dumps(cfg["reconstruction"]))          # editable plain dict
    calib = load_stereo(path_of(cfg, "calib_dir"), cfg.calibration.get("rectification", "full"))
    session = Path(a.session)
    meta = json.load(open(session / "session.json"))
    n = len(meta["views"])
    idx = a.view
    m0 = StereoMatcher(calib, Cfg(rc))
    bg_dir = session / "background"

    def background_for(index):
        d = bg_dir / f"view_{index:03d}" if (bg_dir / "view_000").exists() else bg_dir
        return m0.rectify_pair(imread(next(d.glob("left.*"))), imread(next(d.glob("right.*"))))

    cv2.namedWindow("tune", cv2.WINDOW_NORMAL)
    for name, sec, key, lo, hi, sc in SLIDERS:
        cv2.createTrackbar(name, "tune", int(round(rc[sec][key] / sc)), hi, lambda _v: None)
        cv2.setTrackbarMin(name, "tune", lo)
    last = None
    while True:
        vals = tuple(cv2.getTrackbarPos(s[0], "tune") for s in SLIDERS) + (idx,)
        if vals != last:
            last = vals
            for (name, sec, key, lo, hi, sc), v in zip(SLIDERS, vals):
                val = v * sc
                if key == "block_size":
                    val = int(v) | 1
                rc[sec][key] = val if sc != 1 else int(val)
            c = Cfg(rc)
            m = StereoMatcher(calib, c)
            vdir = session / f"view_{meta['views'][idx]['index']:03d}"
            Lr, Rr = m.rectify_pair(imread(next(vdir.glob("left.*"))), imread(next(vdir.glob("right.*"))))
            rois = raw_roi_to_rectified(calib, m, rc["silhouette"].get("roi"))
            sl = SilhouetteExtractor(*background_for(meta["views"][idx]["index"]), c.silhouette, rois)(Lr, 0)
            roi = bbox(sl, 8, sl.shape)
            ov = Lr.copy()
            disp_img = np.zeros_like(Lr)
            if roi is not None:
                gl, gr = preprocess_for_matching(Lr, c.preprocess), preprocess_for_matching(Rr, c.preprocess)
                d, v = m.disparity(gl, gr, roi)
                d, v = clean_disparity(d, v, c.disparity_filter)
                v &= sl
                disp_img = colorize_disparity(d, v)
                cs, _ = cv2.findContours(sl.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cs, -1, (0, 255, 0), 1)
                cov = 100.0 * v.sum() / max(1, sl.sum())
                cv2.putText(ov, f"view {idx}  stereo coverage {cov:.0f}%", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("tune", np.hstack([ov, disp_img]))
        k = cv2.waitKey(50) & 0xFF
        if k in (ord("q"), 27):
            break
        if k in (ord("n"), ord("N")):
            idx = (idx + 1) % n
        if k in (ord("p"), ord("P")):
            idx = (idx - 1) % n
        if k in (ord("s"), ord("S")):
            print("\n# --- paste into config.yaml (reconstruction section) ---")
            for name, sec, key, *_ in SLIDERS:
                print(f"#   {sec}.{key}: {rc[sec][key]}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
