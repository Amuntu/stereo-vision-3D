"""Workspace layout: many calibrations (one active), reconstruction runs that never overwrite
each other, and the bundled program versions.

data/
  scans/<scan>/                      captured scans - shared by every version
  calibrations/<name>/               one folder per calibration: stereo_images/, stereo_calib.yaml,
                                     stereo_report.json, camera_profile.json
  output/<scan>/<run id>/            one folder per reconstruction: run.json, log.txt, mesh.ply, ...
                                     run id = <date-time>_<version>_<calibration>
  workspace.json                     active calibration, calibration chosen per scan
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

STATE_FILE = "workspace.json"
CAL_DIR = "calibrations"
TRASH = "_trash"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,47}$")


# ----------------------------------------------------------------------------- basics
def data_root(paths: dict) -> Path:
    return Path(paths["scans_dir"]).parent


def calib_root(paths: dict) -> Path:
    return Path(paths.get("calibrations_dir") or data_root(paths) / CAL_DIR)


def load_state(paths: dict) -> dict:
    try:
        return json.loads((data_root(paths) / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(paths: dict, state: dict) -> None:
    root = data_root(paths)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, root / STATE_FILE)


def check_name(name: str) -> str:
    name = str(name or "").strip()
    if not NAME_RE.match(name) or name.startswith(TRASH):
        raise ValueError("use 1-48 letters, digits, spaces, '-', '_' or '.' for the name")
    return name


# ----------------------------------------------------------------------------- calibrations
def ensure_layout(paths: dict, log=None) -> None:
    """First start of v11 on an older data folder: data/calibration becomes the calibration
    'default' (moved, nothing is deleted)."""
    croot = calib_root(paths)
    legacy = data_root(paths) / "calibration"
    if croot.exists() and any(p.is_dir() and not p.name.startswith(TRASH) for p in croot.iterdir()):
        return
    if legacy.exists() and ((legacy / "stereo_calib.yaml").exists() or (legacy / "stereo_images").exists()):
        croot.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(legacy), str(croot / "default"))
            if log:
                log(f"[workspace] your calibration was moved to {croot / 'default'} (calibration 'default')")
        except OSError as e:
            if log:
                log(f"[workspace] could not move {legacy}: {e}")


def list_calibration_names(paths: dict) -> list[str]:
    croot = calib_root(paths)
    if not croot.exists():
        return []
    return sorted(p.name for p in croot.iterdir() if p.is_dir() and not p.name.startswith(TRASH))


def active_calibration(paths: dict) -> str:
    env = os.environ.get("SCANNER_CALIB")
    if env:
        return env
    names = list_calibration_names(paths)
    st = load_state(paths).get("active_calibration")
    if st and st in names:
        return st
    if "default" in names or not names:
        return "default"
    return names[0]


def set_active(paths: dict, name: str) -> None:
    if name not in list_calibration_names(paths):
        raise ValueError(f"unknown calibration '{name}'")
    st = load_state(paths)
    st["active_calibration"] = name
    save_state(paths, st)


def calibration_dir(paths: dict, name: str | None = None) -> Path:
    return calib_root(paths) / (name or active_calibration(paths))


def calibration_info(cdir: Path) -> dict:
    info = {"name": cdir.name, "ok": (cdir / "stereo_calib.yaml").exists(),
            "images": len(list((cdir / "stereo_images").glob("left_*.png"))) if (cdir / "stereo_images").exists() else 0}
    rep = cdir / "stereo_report.json"
    if rep.exists():
        try:
            r = json.loads(rep.read_text(encoding="utf-8"))
            rms = float(r.get("rms_stereo_px", 9.9))
            epi = float((r.get("epipolar_error_px") or {}).get("p95", 9.9))
            info.update(rms=rms, epi95=epi, baseline=r.get("baseline_mm"), pairs=len(r.get("pairs_used", [])),
                        grade=r.get("grade") or ("good" if rms < 0.4 and epi < 0.5 else "ok" if rms < 0.8 and epi < 1.0
                                                 else "poor"),
                        notes=r.get("grade_notes", []),
                        mismatch_3d=(r.get("pair_3d_mismatch_mm") or {}).get("median_near"),
                        solved=time.strftime("%Y-%m-%d %H:%M", time.localtime(rep.stat().st_mtime)))
        except (OSError, ValueError, TypeError, AttributeError) as e:
            info.update(grade="poor", error=f"unreadable calibration report: {e}")
    prof = cdir / "camera_profile.json"
    if prof.exists():
        try:
            info["blur"] = json.loads(prof.read_text()).get("blur")
        except (OSError, ValueError):
            pass
    return info


def list_calibrations(paths: dict) -> list[dict]:
    return [calibration_info(calib_root(paths) / n) for n in list_calibration_names(paths)]


def create_calibration(paths: dict, name: str, copy_from: str | None = None) -> Path:
    name = check_name(name)
    d = calib_root(paths) / name
    if d.exists():
        raise ValueError(f"a calibration named '{name}' already exists")
    if copy_from:
        shutil.copytree(calib_root(paths) / copy_from, d)
    else:
        (d / "stereo_images").mkdir(parents=True)
    return d


def rename_calibration(paths: dict, old: str, new: str) -> None:
    new = check_name(new)
    src, dst = calib_root(paths) / old, calib_root(paths) / new
    if not src.exists():
        raise ValueError(f"unknown calibration '{old}'")
    if dst.exists():
        raise ValueError(f"a calibration named '{new}' already exists")
    src.rename(dst)
    st = load_state(paths)
    if st.get("active_calibration") == old:
        st["active_calibration"] = new
    st["scan_calibration"] = {k: (new if v == old else v) for k, v in (st.get("scan_calibration") or {}).items()}
    save_state(paths, st)


def remove_calibration(paths: dict, name: str) -> Path:
    """Moves the calibration to calibrations/_trash (recoverable), never deletes."""
    src = calib_root(paths) / name
    if not src.exists():
        raise ValueError(f"unknown calibration '{name}'")
    dst = calib_root(paths) / TRASH / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return dst


def scan_calibration(paths: dict, scan: str, meta: dict | None = None) -> str:
    """Calibration used for a scan: chosen by the user > recorded at scan time > active."""
    names = list_calibration_names(paths)
    st = (load_state(paths).get("scan_calibration") or {}).get(scan)
    if st in names:
        return st
    rec = (meta or {}).get("calibration")
    if rec in names:
        return rec
    # older scans do not record it: the newest calibration solved before the scan was taken
    created = str((meta or {}).get("created") or "")
    if created and len(names) > 1:
        best, best_t = None, ""
        for n in names:
            f = calib_root(paths) / n / "stereo_calib.yaml"
            if f.exists():
                t = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(f.stat().st_mtime))
                if best_t < t <= created:
                    best, best_t = n, t
        if best:
            return best
    return active_calibration(paths)


def set_scan_calibration(paths: dict, scan: str, name: str) -> None:
    if name not in list_calibration_names(paths):
        raise ValueError(f"unknown calibration '{name}'")
    st = load_state(paths)
    st.setdefault("scan_calibration", {})[scan] = name
    save_state(paths, st)


# ----------------------------------------------------------------------------- runs
def safe_tag(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "-", str(s)).strip("-") or "x"


def new_run_dir(paths: dict, scan: str, version: str, calib: str) -> Path:
    base = Path(paths["output_dir"]) / scan
    rid = f"{time.strftime('%Y%m%d-%H%M%S')}_{safe_tag(version)}_{safe_tag(calib)}"
    d, k = base / rid, 1
    while d.exists():
        k += 1
        d = base / f"{rid}-{k}"
    d.mkdir(parents=True)
    return d


def run_info(d: Path, legacy=False) -> dict:
    info = {"id": "legacy" if legacy else d.name, "path": str(d), "version": "older version" if legacy else None,
            "calibration": None, "ok": (d / "mesh.ply").exists(), "created": None}
    try:
        info.update(json.loads((d / "run.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    if info.get("created") is None and (d / "mesh.ply").exists():
        info["created"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime((d / "mesh.ply").stat().st_mtime))
    rep = d / "report.json"
    if rep.exists():
        try:
            r = json.loads(rep.read_text(encoding="utf-8"))
            info.update(size_mm=r.get("size_mm"), triangles=r.get("triangles"), volume_cm3=r.get("volume_cm3"),
                        axis_source=r.get("axis_source"), views=r.get("views_used"),
                        openings=(r.get("registration") or {}).get("openings"),
                        total_s=(r.get("timings_s") or {}).get("total"))
        except (OSError, ValueError):
            pass
    return info


def list_runs(paths: dict, scan: str) -> list[dict]:
    base = Path(paths["output_dir"]) / scan
    if not base.exists():
        return []
    runs = [run_info(d) for d in base.iterdir() if d.is_dir() and (d / "run.json").exists()]
    if (base / "mesh.ply").exists():                     # result of a version before v11 (flat folder)
        runs.append(run_info(base, legacy=True))
    runs.sort(key=lambda r: r.get("created") or "", reverse=True)
    return runs


def run_path(paths: dict, scan: str, run_id: str | None) -> Path | None:
    """Folder of a run (newest finished run when run_id is empty)."""
    base = Path(paths["output_dir"]) / Path(scan).name
    if run_id == "legacy":
        return base
    if run_id:
        d = base / Path(run_id).name
        return d if d.is_dir() else None
    for r in list_runs(paths, Path(scan).name):
        if r["ok"]:
            return Path(r["path"])
    return None


def remove_run(paths: dict, scan: str, run_id: str) -> Path:
    if run_id == "legacy" or not run_id:
        raise ValueError("this result cannot be removed from here")
    src = Path(paths["output_dir"]) / Path(scan).name / Path(run_id).name
    if not src.is_dir():
        raise ValueError("unknown run")
    dst = Path(paths["output_dir"]) / TRASH / Path(scan).name / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return dst
