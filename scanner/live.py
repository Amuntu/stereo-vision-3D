"""Real-time reconstruction runner.

Follows a scan while scan.py is writing it (or replays a finished scan at scanning
pace) and calls on_update(mesh, stats) after every new view. Runs in a thread, so
the UI stays responsive. The engine is the same one used for batch reconstruction.
"""
from __future__ import annotations

import json

from .errors import report
from .fsutil import read_json
import threading
import time
import traceback
from pathlib import Path

from .config import path_of
from .engine import ScanEngine


def read_meta(session: Path):
    try:
        return read_json(Path(session) / "session.json", default=None) or {"views": []}
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def newest_session(scans_dir: Path, after: float = 0.0):
    cands = [p.parent for p in Path(scans_dir).glob("*/session.json") if p.stat().st_mtime >= after]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


class LiveRunner(threading.Thread):
    def __init__(self, cfg, session=None, replay_delay=None, on_update=None, on_log=None,
                 finalize=True, follow_newest_after=None):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.session = Path(session) if session else None
        self.replay_delay = replay_delay            # seconds between views (replay mode)
        self.on_update = on_update or (lambda mesh, stats: None)
        self.log = on_log or print
        self.finalize = finalize
        self.follow_after = follow_newest_after     # timestamp: follow a scan started after it
        self._stop = threading.Event()
        self.engine = None
        self._prev = None
        self.state = "starting"

    def stop(self):
        self._stop.set()

    def _wait_for_session(self):
        scans = path_of(self.cfg, "scans_dir")
        self.state = "waiting for scan"
        while not self._stop.is_set():
            s = newest_session(scans, self.follow_after or 0)
            if s is not None:
                return s
            time.sleep(0.3)
        return None

    def run(self):
        try:
            self._run()
        except Exception as e:  # noqa: BLE001
            self.state = "error"
            for line in report(e, "live reconstruction", out=lambda t: None).splitlines():
                self.log(f"[live] {line}")

    def _run(self):
        if self.session is None:
            self.session = self._wait_for_session()
            if self.session is None:
                return
        self.log(f"[live] following {self.session.name}"
                 + (f" (replay, {self.replay_delay:.1f} s per view)" if self.replay_delay else ""))
        self.state = "waiting for background"
        while not self._stop.is_set():                    # background must be complete first
            meta = read_meta(self.session)
            if meta and meta.get("background") and (self.session / "background").exists():
                break
            time.sleep(0.3)
        eng = self.engine = ScanEngine(self.cfg, self.session, log=lambda m: self.log(f"[live] {m}"))
        if eng.axis is None:
            self.log("[live] no saved turntable axis yet: starting with a PREDICTED axis (plate position); "
                     "it is measured from the object after ~60 deg and refined as the scan continues")
        done, t_start = 0, time.perf_counter()
        self.state = "scanning"
        while not self._stop.is_set():
            meta = read_meta(self.session) or {}
            views = meta.get("views", [])
            if done < len(views):
                vm = views[done]
                if self.replay_delay:
                    time.sleep(self.replay_delay)
                t0 = time.perf_counter()
                v = eng.add_view(vm)
                if eng.axis_source not in ("cache", "estimated"):
                    eng.provisional_axis()          # predicted -> measured from the object as it turns
                t1 = time.perf_counter()
                mesh = eng.live_mesh() if eng.axis is not None else None
                if mesh is not None and self._prev is not None and len(mesh.vertices) == 0:
                    mesh = self._prev
                self._prev = mesh if mesh is not None else self._prev
                t2 = time.perf_counter()
                done += 1
                total = int(meta.get("views_per_rev", len(views)))
                self.on_update(mesh, {"views": done, "total": total, "coverage": eng.coverage,
                                      "process_ms": round(1000 * (t1 - t0)), "mesh_ms": round(1000 * (t2 - t1)),
                                      "voxels": len((eng.live or eng.coarse).alive) if (eng.live or eng.coarse) else 0,
                                      "axis": eng.axis_source, "agreement": round(float(v.get("agree", 1.0)), 3),
                                      "frames": int(v.get("frames", 1)), "volume": eng.working_volume(),
                                      "camera": getattr(eng, "view_camera", None), "angle": float(vm.get("angle_deg", 0)),
                                      "final": False, "session": self.session.name})
                continue
            finished = "completed" in meta or (self.replay_delay and done >= len(views) and done > 0)
            if finished:
                break
            time.sleep(0.15)
        if self._stop.is_set():
            self.state = "stopped"
            return
        if self.finalize and done >= 4:
            self.state = "finalizing"
            self.log("[live] scan complete - building the full-quality model ...")
            import json as _json
            from . import workspace as ws
            calib = self.cfg.get("_calibration") or Path(self.cfg.paths["calib_dir"]).name
            out = ws.new_run_dir(self.cfg.paths, self.session.name, "v11-live", calib)
            run = {"version": "v11", "mode": "live", "calibration": calib, "scan": self.session.name,
                   "ok": False, "status": "running", "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            (out / "run.json").write_text(_json.dumps(run, indent=2))
            rep = eng.finalize(out)
            run.update(ok=True, status="done", size_mm=rep.get("size_mm"))
            (out / "run.json").write_text(_json.dumps(run, indent=2))
            sz = rep["size_mm"]
            self.log(f"[live] final model: {sz['x']:.1f} x {sz['y']:.1f} mm, height {sz['height']:.1f} mm "
                     f"({rep['timings_s']['finalize']:.1f} s) -> {out / 'mesh.ply'}")
            self.on_update(eng.mesh, {"views": done, "total": done, "coverage": eng.coverage,
                                      "final": True, "report": rep, "session": self.session.name,
                                      "axis": eng.axis_source, "volume": eng.working_volume(),
                                      "camera": rep.get("camera_mm"),
                                      "elapsed_s": round(time.perf_counter() - t_start, 1)})
        self.state = "done"
