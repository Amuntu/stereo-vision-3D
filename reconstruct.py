#!/usr/bin/env python3
"""
STEP 3 - Reconstruct a scan (batch). The same engine powers the real-time mode.

  python reconstruct.py data/scans/cup01_20261216-155129
  python reconstruct.py <scan> --show              # open the 3D viewer afterwards
  python reconstruct.py <scan> --reestimate-axis   # ignore the cached turntable axis
  python reconstruct.py <scan> --step 2            # every 2nd view (quick look)
  python reconstruct.py <scan> --calib rig_dec19   # use another calibration than the active one

Every run gets its own folder (nothing is overwritten):
  data/output/<scan>/<date-time>_v11_<calibration>/ : mesh.ply (main), mesh_hull.ply, cloud.ply,
  report.json, run.json, log.txt, plate_fit.jpg, debug/view_XXX.jpg (outline per camera).
Older versions are run with run_version.py (or from the control center).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from scanner.config import load_config
from scanner.engine import ScanEngine

VERSION = "v11"


class _Tee:
    """Print AND keep the lines for the run's log.txt."""
    def __init__(self):
        self.lines = []

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        self.lines.append(line)
        print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--config", default=None)
    ap.add_argument("--refuse", default=None, help="re-fuse raw frames: median|mean|trimmed_mean|max")
    ap.add_argument("--step", type=int, default=1, help="use every N-th view")
    ap.add_argument("--reestimate-axis", action="store_true", help="estimate the axis from this scan")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--calib", default=None, help="calibration name (default: the active one)")
    ap.add_argument("--out", default=None, help="output folder (default: a new run folder)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a setting for this run only, e.g. --set reconstruction.hull.voxel_mm=0.8")
    ap.add_argument("--keep-axis-cache", action="store_true",
                    help="reuse the turntable axis saved by earlier scans (default: measure it for this scan)")
    args = ap.parse_args()
    import os
    if args.calib:
        os.environ["SCANNER_CALIB"] = args.calib

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    from scanner import workspace as ws
    session = Path(args.session)
    meta = json.loads((session / "session.json").read_text())
    if not (session / "background").exists():
        sys.exit("This scan has no empty-plate background capture - rescan with scan.capture_background: true")
    if not args.keep_axis_cache:
        # every run measures the turntable axis from its own pictures: reproducible results
        dict.__getitem__(dict.__getitem__(cfg, "reconstruction"), "axis")["mode"] = "estimate"
    import yaml
    for kv in args.set:
        k, v = kv.split("=", 1)
        node = cfg
        parts = k.split(".")
        for part in parts[:-1]:
            node = dict.__getitem__(node, part)
        node[parts[-1]] = yaml.safe_load(v)
    calib_name = cfg.get("_calibration") or Path(cfg.paths["calib_dir"]).name
    out = Path(args.out) if args.out else ws.new_run_dir(cfg.paths, session.name, VERSION, calib_name)
    out.mkdir(parents=True, exist_ok=True)
    run = {"version": VERSION, "calibration": calib_name, "scan": session.name, "ok": False, "status": "running",
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": str(cfg["_config_path"]), "overrides": args.set}
    (out / "run.json").write_text(json.dumps(run, indent=2))
    tee = _Tee()
    tee(f"Reconstruction {VERSION} | scan {session.name} | calibration '{calib_name}' -> {out}")
    try:
        eng = ScanEngine(cfg, session, log=tee, refuse=args.refuse)
        tee(f"Stereo: baseline {eng.calib.baseline_mm:.1f} mm, f {eng.m.f:.0f} px, rectified "
            f"{eng.calib.rect_size[0]}x{eng.calib.rect_size[1]}, background "
            f"{'per angle' if eng.bg_per_view else 'single'}")
        for vm in meta["views"][:: max(1, args.step)]:
            v = eng.add_view(vm, carve=False)
            tee(f"  view {vm['index']:3d} {vm['angle_deg']:7.2f} deg  outline {int(v['sil'][0].sum()):6d} px")
        if args.reestimate_axis:
            eng.ensure_axis(force_estimate=True)
        rep = eng.finalize(out)
    except Exception as e:  # noqa: BLE001  (recorded in run.json, then reported as usual)
        tee(f"ERROR: {e}")
        run.update(status="failed", error=str(e), seconds=round(time.perf_counter() - t0, 1))
        (out / "run.json").write_text(json.dumps(run, indent=2))
        (out / "log.txt").write_text("\n".join(tee.lines), encoding="utf-8")
        raise
    sz = rep["size_mm"]
    cm = (rep.get("registration") or {}).get("camera_matching") or {}
    if cm.get("deblur") in ("left", "right"):
        tee(f"  camera matching: {cm['deblur']} camera deblurred by {cm.get('extra_sigma_px')} px "
            f"(blur {cm.get('sigma_px')} px), both white-balanced")
    tee(f"Object {sz['x']:.1f} x {sz['y']:.1f} mm, height {sz['height']:.1f} mm -> {out / 'mesh.ply'}")
    tee(f"Time: total {time.perf_counter() - t0:.2f} s  (views {rep['timings_s']['views']:.2f} s, "
        f"carving {rep['timings_s']['carve']:.2f} s, axis from {rep['axis_source']})")
    run.update(ok=True, status="done", seconds=round(time.perf_counter() - t0, 1), size_mm=sz)
    (out / "run.json").write_text(json.dumps(run, indent=2))
    (out / "log.txt").write_text("\n".join(tee.lines), encoding="utf-8")
    if args.show:
        import open3d as o3d
        o3d.visualization.draw_geometries([eng.mesh])


if __name__ == "__main__":
    from scanner.errors import run_cli
    run_cli(main)
