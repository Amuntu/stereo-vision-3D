#!/usr/bin/env python3
"""
Reconstruct a scan with ANY bundled program version and ANY calibration - nothing is overwritten.

  python run_version.py --version v7  --scan data/scans/cup01_20261216-155129 --calib default
  python run_version.py --version v11 --scan <scan>            # the current version, active calibration
  python run_version.py --list                                  # versions you can choose

Each run gets its own folder data/output/<scan>/<date-time>_<version>_<calibration>/ with
run.json (version, calibration, time, result), log.txt and the version's usual outputs.
Older versions run exactly as they were delivered (their own default settings), on a private copy
of the calibration, so they can never change your calibration or each other's results.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from scanner import workspace as ws  # noqa: E402
from scanner.config import load_config  # noqa: E402

CURRENT = "v11"


def list_versions() -> list[dict]:
    notes = {}
    try:
        notes = json.loads((ROOT / "versions" / "versions.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    out = [{"id": CURRENT, "title": "current version", "notes": "camera matching, see-through openings, "
            "calibration sets, version comparison", "current": True}]
    vs = [p.name for p in (ROOT / "versions").iterdir() if p.is_dir() and (p / "reconstruct.py").exists()] \
        if (ROOT / "versions").exists() else []
    for v in sorted(vs, key=lambda s: -int(s[1:]) if s[1:].isdigit() else 0):
        out.append({"id": v, "current": False, **notes.get(v, {"title": "", "notes": ""})})
    return out


def _stream(cmd, cwd, env, log_lines, timeout):
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, encoding="utf-8", errors="replace")
    t0 = time.time()
    try:
        for line in p.stdout:
            line = line.rstrip("\n")
            log_lines.append(line)
            print(line, flush=True)
            if time.time() - t0 > timeout:
                p.kill()
                log_lines.append(f"ERROR: stopped after {timeout} s")
                break
        p.wait()
    except KeyboardInterrupt:
        p.terminate()
        raise
    return p.returncode


def run_old(version, scan, calib_name, paths, timeout=3600):
    vdir = ROOT / "versions" / version
    cdir = ws.calibration_dir(paths, calib_name)
    if not (cdir / "stereo_calib.yaml").exists():
        sys.exit(f"calibration '{calib_name}' is not solved yet (no stereo_calib.yaml)")
    run_dir = ws.new_run_dir(paths, scan.name, version, calib_name)
    work = run_dir / "_work"
    (work / "calib").mkdir(parents=True)
    for f in list(cdir.glob("*.yaml")) + [f for f in cdir.glob("*.json") if f.name != "auto_axis.json"]:
        shutil.copy2(f, work / "calib" / f.name)
    cfg = yaml.safe_load((vdir / "config.yaml").read_text(encoding="utf-8"))
    cfg.setdefault("paths", {}).update({"calib_dir": str(work / "calib"), "calib_images": str(cdir / "stereo_images"),
                                        "axis_images": str(work / "axis"),
                                        "scans_dir": str(scan.parent), "output_dir": str(work / "out")})
    (work / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    run = {"version": version, "calibration": calib_name, "scan": scan.name, "ok": False, "status": "running",
           "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (run_dir / "run.json").write_text(json.dumps(run, indent=2))
    print(f"Reconstruction {version} | scan {scan.name} | calibration '{calib_name}' -> {run_dir}", flush=True)
    lines, t0 = [], time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    env.pop("SCANNER_CALIB", None)
    code = _stream([sys.executable, "-u", str(vdir / "reconstruct.py"), str(scan), "--config", str(work / "config.yaml")],
                   vdir, env, lines, timeout)
    res = work / "out" / scan.name
    if res.exists():
        for f in res.iterdir():
            shutil.move(str(f), str(run_dir / f.name))
    ok = code == 0 and (run_dir / "mesh.ply").exists()
    (run_dir / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    run.update(ok=ok, status="done" if ok else "failed", seconds=round(time.time() - t0, 1))
    if not ok:
        run["error"] = next((ln for ln in reversed(lines) if ln.strip()), "failed")[:300]
    (run_dir / "run.json").write_text(json.dumps(run, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    print(f"[run {'finished' if ok else 'FAILED'}: {run_dir.name}]", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=CURRENT)
    ap.add_argument("--scan")
    ap.add_argument("--calib", default=None, help="calibration name (default: the one chosen for this scan)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for v in list_versions():
            print(f"{v['id']:5s} {v['title']} - {v['notes']}")
        return 0
    if not a.scan:
        sys.exit("--scan is required")
    cfg = load_config(a.config)
    scan = Path(a.scan).resolve()
    if not (scan / "session.json").exists():
        sys.exit(f"not a scan folder: {scan}")
    meta = json.loads((scan / "session.json").read_text(encoding="utf-8"))
    calib = a.calib or ws.scan_calibration(cfg.paths, scan.name, meta)
    if a.version == CURRENT:
        cmd = [sys.executable, "-u", str(ROOT / "reconstruct.py"), str(scan), "--calib", calib]
        if a.config:
            cmd += ["--config", a.config]
        return subprocess.call(cmd, cwd=ROOT)
    if not (ROOT / "versions" / a.version / "reconstruct.py").exists():
        sys.exit(f"unknown version '{a.version}' (python run_version.py --list)")
    return run_old(a.version, scan, calib, cfg.paths)


if __name__ == "__main__":
    sys.exit(main())
