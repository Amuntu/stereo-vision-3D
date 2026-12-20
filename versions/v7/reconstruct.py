#!/usr/bin/env python3
"""
STEP 3 - Reconstruct a scan (batch). The same engine powers the real-time mode.

  python reconstruct.py data/scans/cup01_20261216-155129
  python reconstruct.py <scan> --show              # open the 3D viewer afterwards
  python reconstruct.py <scan> --reestimate-axis   # ignore the cached turntable axis
  python reconstruct.py <scan> --step 2            # every 2nd view (quick look)

Outputs in data/output/<scan>/ : mesh.ply (main), mesh_hull.ply, cloud.ply,
report.json, debug/view_XXX.jpg (outline per camera).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from scanner.config import load_config, path_of
from scanner.engine import ScanEngine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--config", default=None)
    ap.add_argument("--refuse", default=None, help="re-fuse raw frames: median|mean|trimmed_mean|max")
    ap.add_argument("--step", type=int, default=1, help="use every N-th view")
    ap.add_argument("--reestimate-axis", action="store_true", help="estimate the axis from this scan")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    session = Path(args.session)
    meta = json.loads((session / "session.json").read_text())
    if not (session / "background").exists():
        sys.exit("This scan has no empty-plate background capture - rescan with scan.capture_background: true")
    eng = ScanEngine(cfg, session, log=print, refuse=args.refuse)
    print(f"Stereo: baseline {eng.calib.baseline_mm:.1f} mm, f {eng.m.f:.0f} px, rectified "
          f"{eng.calib.rect_size[0]}x{eng.calib.rect_size[1]}, background "
          f"{'per angle' if eng.bg_per_view else 'single'}")
    for vm in meta["views"][:: max(1, args.step)]:
        v = eng.add_view(vm, carve=False)
        print(f"  view {vm['index']:3d} {vm['angle_deg']:7.2f} deg  outline {int(v['sil'][0].sum()):6d} px")
    if args.reestimate_axis:
        eng.ensure_axis(force_estimate=True)
    out = path_of(cfg, "output_dir") / session.name
    try:
        rep = eng.finalize(out)
    except RuntimeError as e:
        sys.exit(str(e))
    s = rep["sharpness"]
    if min(s["left"], s["right"]) < 0.6 * max(s["left"], s["right"]):
        cam = "LEFT" if s["left"] < s["right"] else "RIGHT"
        print(f"  image sharpness left {s['left']:.0f} / right {s['right']:.0f}  <- {cam} camera is blurry: "
              "refocus it (then recalibrate)")
    sz = rep["size_mm"]
    print(f"Object {sz['x']:.1f} x {sz['y']:.1f} mm, height {sz['height']:.1f} mm -> {out / 'mesh.ply'}")
    print(f"Time: total {time.perf_counter() - t0:.2f} s  (views {rep['timings_s']['views']:.2f} s, "
          f"carving {rep['timings_s']['carve']:.2f} s, axis from {rep['axis_source']})")
    if args.show:
        import open3d as o3d
        o3d.visualization.draw_geometries([eng.mesh])


if __name__ == "__main__":
    from scanner.errors import run_cli
    run_cli(main)
