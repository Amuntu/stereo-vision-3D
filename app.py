#!/usr/bin/env python3
"""
STEREO//SCAN control center - local web app.

  python app.py                 # opens http://127.0.0.1:8765 in your browser
  python app.py --port 9000 --no-browser

Pure Python standard library server (no Flask, no internet needed: three.js is bundled
in ui/vendor). Scanning, real-time 3D, reconstruction with any program version and any
calibration, version comparison, calibration capture / review and settings are controlled and
visualised in the browser. Without cameras everything that works on saved pictures stays available.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import signal
import queue
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent
UI = ROOT / "ui"
CONFIG = ROOT / "config.yaml"
sys.path.insert(0, str(ROOT))
from scanner.config import load_config, set_value  # noqa: E402

PYTHON = os.environ.get("SCANNER_PYTHON", sys.executable)

from scanner import workspace as ws  # noqa: E402
from scanner.calibview import calib_exclude, calib_images, calib_pair_image, image_check  # noqa: E402


def scan_args(body) -> list[str]:
    args = ["scan.py", "--name", str(body.get("name") or "object").replace(" ", "_")]
    if body.get("views"):
        args += ["--views", str(int(body["views"]))]
    return args

# settings exposed in the UI: key -> (group, label, type, hint)
SETTINGS = {
    "cameras.left_index": ("Cameras", "Left camera index", "int", "OpenCV index of the LEFT camera"),
    "cameras.right_index": ("Cameras", "Right camera index", "int", "OpenCV index of the RIGHT camera"),
    "cameras.width": ("Cameras", "Width", "int", "must match the calibration"),
    "cameras.height": ("Cameras", "Height", "int", "must match the calibration"),
    "cameras.exposure": ("Cameras", "Exposure", "num", "DSHOW: log2 s (-5 = 31 ms) | V4L2: 100 us units"),
    "chessboard.inner_corners": ("Calibration", "Inner corners [cols, rows]", "list", "inner corners, not squares"),
    "chessboard.square_size_mm": ("Calibration", "Square size (mm)", "num", "measure with a caliper - sets the scale"),
    "turntable.microsteps": ("Turntable", "Microsteps", "int", "must match the TB6600 DIP switches"),
    "turntable.settle_time_s": ("Turntable", "Settle time (s)", "range:0:3:0.1", "wait after each move"),
    "scan.views_per_rev": ("Scan", "Views per revolution", "range:8:120:1", "36 = 10 deg steps"),
    "scan.frames_per_view": ("Scan", "Frames per view", "range:1:30:1", "burst size for noise filtering"),
    "scan.background_mode": ("Scan", "Background mode", "choice:per_view,single", "per_view removes the plate perfectly"),
    "reconstruction.depth_range_mm": ("Reconstruction", "Object distance [near, far] mm", "list", "auto-setup proposes it"),
    "reconstruction.silhouette.threshold": ("Reconstruction", "Outline threshold", "range:6:50:1", "lower = more sensitive"),
    "reconstruction.silhouette.shadow_suppression": ("Reconstruction", "Shadow suppression", "bool", "ignore the object's shadow"),
    "reconstruction.silhouette.exposure_compensation": ("Reconstruction", "Light / exposure compensation", "bool",
                                                        "undo auto-exposure and room-light changes between background and object"),
    "reconstruction.camera_matching.enabled": ("Camera matching", "Match the soft camera to the sharp one", "bool",
                                               "Wiener deblur of the blurrier camera + white balance of both"),
    "reconstruction.camera_matching.strength": ("Camera matching", "Deblur strength", "range:0:1.5:0.05",
                                                "1 = remove all of the measured extra blur"),
    "reconstruction.camera_matching.nsr": ("Camera matching", "Deblur noise guard", "range:0.002:0.05:0.002",
                                           "higher = smoother, lower = sharper but noisier"),
    "reconstruction.camera_matching.colour": ("Camera matching", "White balance both cameras", "bool",
                                              "same colours in both cameras (no texture seams)"),
    "reconstruction.hull.keep_holes": ("Openings", "Keep see-through openings", "bool",
                                       "handles, slots, gaps: cut only where several views look through"),
    "reconstruction.hull.hole_min_votes": ("Openings", "Views needed per opening", "range:2:12:1",
                                           "more = safer, fewer = finds small openings"),
    "reconstruction.hull.hole_max_fraction": ("Openings", "Max object share removed", "range:0.05:0.6:0.05",
                                              "openings removing more than this are not trusted"),
    "reconstruction.axis.plate_circle": ("Reconstruction", "Plate rim axis check", "bool",
                                         "fit the plate rim in the empty-plate pictures (plate_fit.jpg)"),
    "reconstruction.hull.voxel_mm": ("Reconstruction", "Final voxel (mm)", "range:0.5:3:0.1", "0.7 fine, 1.0 normal, 1.5 fast"),
    "reconstruction.volume.bottom_mm": ("Volume limits", "Bottom limit (mm above plate)", "range:-10:60:1", "nothing lower is reconstructed"),
    "reconstruction.volume.top_mm": ("Volume limits", "Top limit (mm above plate)", "range:20:400:5", "raise it for tall objects"),
    "reconstruction.volume.radius_mm": ("Volume limits", "Radius (mm from the axis)", "range:20:220:5", "max object radius"),
    "reconstruction.hull.carving": ("Reconstruction", "Carving", "choice:strict,legacy", "strict = sharp boxes, no bulging faces"),
    "reconstruction.hull.hard_px": ("Reconstruction", "Hard outline limit (px)", "range:1:12:0.5", "clearly outside ANY camera = removed"),
    "reconstruction.hull.max_misses": ("Reconstruction", "Outline tolerance", "range:0:4:1", "cameras allowed to disagree softly"),
    "reconstruction.refine.mode": ("Reconstruction", "Flat-face correction", "choice:auto,full,off", "stereo fixes flat faces the outlines cannot"),
    "reconstruction.axis.bundle_adjust": ("Reconstruction", "Measure view angles", "bool", "true angle of every view from the images"),
    "reconstruction.axis.self_calibrate": ("Reconstruction", "Camera self-calibration", "bool", "make both cameras agree (cached)"),
    "reconstruction.multiframe.enabled": ("Multi-frame", "Per-view reliability from raw frames", "bool", "needs raw frames kept; slower"),
    "reconstruction.multiframe.min_agreement": ("Multi-frame", "Min frame agreement", "range:0.5:1:0.01", "less = view only votes softly"),
    "scan.raw_frames": ("Multi-frame", "Raw frames kept per view", "int", "0 = off (all frames are fused anyway)"),
    "scan.wait_still": ("Capture", "Wait until still before shooting", "bool", "removes wobble blur after each turn"),
    "scan.reject_bad_frames": ("Capture", "Reject bad frames", "bool", "drops shaken / flickering frames before fusing"),
    "reconstruction.live.voxel_mm": ("Live", "Live voxel (mm)", "range:1:6:0.5", "resolution of the real-time model"),
    "reconstruction.axis.mode": ("Live", "Axis mode", "choice:auto,cached,estimate", "auto = reuse + verify"),
}

STEPS = {
    "camera_check": ["tools/camera_check.py"],
    "calib_capture": ["calibrate.py", "capture", "--remote"],
    "calib_solve": ["calibrate.py", "solve"],
    "calib_check": ["calibrate.py", "check"],
    "scene": ["tools/setup_scene.py"],
}
STEP_TIMEOUTS = {}          # step -> max seconds (watchdog)
CAMERA_STEPS = ("camera_check", "calib_capture", "calib_check", "scan")


def get_nested(cfg, dotted):
    d = cfg
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


# =============================================================================
#  event bus (Server-Sent Events)
# =============================================================================
class Bus:
    def __init__(self):
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()
        self.history: list[str] = []

    def subscribe(self):
        q = queue.Queue(maxsize=2000)
        with self.lock:
            self.clients.append(q)
            for line in self.history[-300:]:
                q.put(("log", {"line": line}))
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def publish(self, event, data):
        if event == "log":
            self.history.append(data["line"])
            self.history = self.history[-1000:]
        with self.lock:
            for q in list(self.clients):
                try:
                    q.put_nowait((event, data))
                except queue.Full:
                    pass

    def log(self, line):
        for ln in str(line).rstrip("\n").splitlines() or [""]:
            self.publish("log", {"line": ln})


BUS = Bus()


# =============================================================================
#  application state
# =============================================================================
class State:
    def __init__(self):
        self.proc = None
        self.proc_step = None
        self.proc_started = 0.0
        self.stopping = False
        self.run_lock = threading.Lock()
        self.live = None
        self.live_stats = {}
        self.mesh_lock = threading.Lock()
        self.mesh_blob = None           # latest live mesh, encoded
        self.mesh_version = 0
        self.autosetup = {"status": "idle"}
        self.result_cache = {}

    # ---------------------------------------------------------------- processes
    def busy(self):
        return bool(self.proc and self.proc.poll() is None)

    def run(self, step, args, timeout_s=None):
        from scanner.errors import ScanError
        with self.run_lock:                               # two quick clicks never start two programs
            if self.busy():
                secs = int(time.time() - self.proc_started)
                raise ScanError("BUSY", f"'{self.proc_step}' is still running ({secs} s).",
                                "Wait until it finishes (progress in the log), or press STOP.")
            cmd = [PYTHON, "-u"] + args
            BUS.log(f"$ {' '.join(args)}")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            kw = {}
            if sys.platform.startswith("win"):
                # own process group: STOP can send CTRL_BREAK (a polite stop: the program cleans up)
                kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            if "--remote" in args:
                kw["stdin"] = subprocess.PIPE              # buttons in the browser -> commands on stdin
            self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, env=env, encoding="utf-8", errors="replace", **kw)
            self.proc_step, self.proc_started = step, time.time()
            self.stopping = False
        threading.Thread(target=self._reader, args=(self.proc, step), daemon=True).start()
        if timeout_s:
            threading.Thread(target=self._watchdog, args=(self.proc, step, float(timeout_s)), daemon=True).start()
        BUS.publish("state", {"reason": f"{step} started"})

    def _reader(self, proc, step):
        for line in proc.stdout:
            BUS.log(line)
        proc.wait()
        code = proc.returncode
        how = "stopped" if self.stopping else ("done" if code == 0 else f"failed, code {code}")
        BUS.log(f"[{step} {how} after {time.time() - self.proc_started:.1f} s]")
        BUS.publish("state", {"reason": f"{step} finished", "step": step, "code": code})
        if step == "reconstruct":
            BUS.publish("result", {"step": step, "code": code})
        if step in CAMERA_STEPS and code not in (0, None) and not self.stopping:
            CAMS.check_soon()

    def _watchdog(self, proc, step, timeout_s):
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            BUS.log(f"[{step} did not finish within {timeout_s:.0f} s - stopping it]")
            self._stop_proc(proc, step)

    def _stop_proc(self, proc, step, grace_s=12.0):
        """Polite stop first (the program releases cameras / motor), force only if needed."""
        self.stopping = True
        try:
            if sys.platform.startswith("win"):
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGTERM)
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            pass
        BUS.log(f"[{step} did not stop within {grace_s:.0f} s - terminating it]")
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()

    def send(self, step, line):
        """Send a command line to the running step (calibration capture buttons)."""
        from scanner.errors import ScanError
        if not self.busy() or self.proc_step != step or self.proc.stdin is None:
            raise ScanError("NOT_RUNNING", f"'{step}' is not running.", "Start it first (SETUP list).")
        try:
            self.proc.stdin.write(line.strip() + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise ScanError("NOT_RUNNING", f"'{step}' does not accept commands ({e}).", "Restart it.") from e

    def stop(self):
        stopped = []
        if self.busy():
            stopped.append(self.proc_step)
            threading.Thread(target=self._stop_proc, args=(self.proc, self.proc_step), daemon=True).start()
        if self.live and self.live.is_alive():
            self.live.stop()
            stopped.append("live")
        BUS.log(f"[stopping: {', '.join(stopped)} - it finishes the current step and releases everything]"
                if stopped else "[nothing is running]")
        BUS.publish("state", {"reason": "stopped"})

    # ---------------------------------------------------------------- live
    def start_live(self, session=None, replay_delay=None, follow_after=None):
        from scanner.live import LiveRunner
        if self.live and self.live.is_alive():
            self.live.stop()
            self.live.join(timeout=3)
        cfg = load_config(CONFIG)
        if session is not None:                 # a replay uses the calibration chosen for that scan
            try:
                meta = json.loads((Path(session) / "session.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            name = ws.scan_calibration(cfg.paths, Path(session).name, meta)
            d = ws.calibration_dir(cfg.paths, name)
            dict.__getitem__(cfg, "paths").update(calib_dir=str(d), calib_images=str(d / "stereo_images"))
            cfg["_calibration"] = name
            BUS.log(f"[live] replay of {Path(session).name} with calibration '{name}'")
        self.live_stats = {"views": 0, "total": 0, "coverage": 0}
        with self.mesh_lock:
            self.mesh_blob = None
        self.live = LiveRunner(cfg, session=session, replay_delay=replay_delay, on_update=self._on_mesh,
                               on_log=BUS.log, finalize=bool(cfg.reconstruction.live.finalize_when_done),
                               follow_newest_after=follow_after)
        self.live.start()
        BUS.publish("state", {"reason": "live started"})

    def _on_mesh(self, mesh, stats):
        st = {k: v for k, v in stats.items() if k != "report"}
        if "report" in stats:
            st["size_mm"] = stats["report"]["size_mm"]
        if mesh is not None and len(mesh.triangles):
            blob = encode_mesh(mesh)
            with self.mesh_lock:
                self.mesh_blob = blob
                self.mesh_version += 1
                st["version"] = self.mesh_version
            ext = mesh.get_axis_aligned_bounding_box().get_extent()
            st["size_mm"] = st.get("size_mm") or {"x": float(ext[0]), "y": float(ext[1]), "height": float(ext[2])}
            st["triangles"] = len(mesh.triangles)
        self.live_stats = st
        BUS.publish("mesh", st)

    # ---------------------------------------------------------------- auto-setup
    def run_autosetup(self, session):
        if self.autosetup.get("status") == "running":
            raise RuntimeError("auto-setup is already running")
        self.autosetup = {"status": "running", "session": Path(session).name, "started": time.time()}
        BUS.publish("autosetup", self.autosetup)

        def job():
            from scanner.autotune import auto_setup
            try:
                BUS.log(f"[auto-setup] analysing {Path(session).name} ...")
                res = auto_setup(load_config(CONFIG), session, log=lambda m: BUS.log(f"[auto-setup] {m}"))
                self.autosetup = {"status": "done", "session": Path(session).name, **res}
                BUS.log(f"[auto-setup] done in {res['diagnostics']['total_s']} s")
            except Exception as e:  # noqa: BLE001
                from scanner.errors import explain, report
                code, title, hint = explain(e)
                self.autosetup = {"status": "error", "error": title, "hint": hint, "code": code}
                for line in report(e, "auto-setup", out=lambda t: None).splitlines():
                    BUS.log(f"[auto-setup] {line}")
            BUS.publish("autosetup", {"status": self.autosetup["status"]})

        threading.Thread(target=job, daemon=True).start()


S = State()


class Cameras:
    """Are the two cameras connected? Checked in the background (never while a program uses them):
    at start, on request and after a camera program failed. Without cameras the app keeps every
    feature that works on saved pictures (calibration solve / review, reconstruction, replay)."""

    def __init__(self):
        self.status = {"connected": None, "checked": None, "detail": "not checked yet"}
        self._lock = threading.Lock()
        self._pending = False

    def check_soon(self, delay=0.5):
        if self._pending:
            return
        self._pending = True
        threading.Timer(delay, self._check).start()

    def _check(self):
        self._pending = False
        if S.busy() and S.proc_step in CAMERA_STEPS or (S.live and S.live.is_alive() and S.live.session is None):
            return                                          # the cameras are in use - they are there
        if not self._lock.acquire(blocking=False):
            return
        try:
            import cv2
            from scanner.cameras import _resolve_backend
            cfg = load_config(CONFIG)
            c = cfg.cameras
            be = _resolve_backend(str(c.get("backend", "auto")))
            found = []
            for idx in (int(c.left_index), int(c.right_index)):
                cap = cv2.VideoCapture(idx, be)
                ok = bool(cap.isOpened())
                if ok:
                    ok, _ = cap.read()
                cap.release()
                found.append(bool(ok))
            both = all(found)
            self.status = {"connected": both, "checked": time.strftime("%H:%M:%S"),
                           "detail": "both cameras answer" if both else
                           " and ".join(f"{n} camera (index {i})" for n, i, ok in
                                        (("left", c.left_index, found[0]), ("right", c.right_index, found[1])) if not ok)
                           + " not found - working on saved pictures"}
        except Exception as e:  # noqa: BLE001
            self.status = {"connected": False, "checked": time.strftime("%H:%M:%S"), "detail": f"camera check failed: {e}"}
        finally:
            self._lock.release()
        BUS.publish("state", {"reason": "cameras"})


CAMS = Cameras()


def scan_dir(cfg, name):
    p = (Path(cfg.paths["scans_dir"]) / Path(str(name)).name).resolve()
    if not (p / "session.json").exists():
        raise ValueError(f"unknown scan '{name}'")
    return p


def run_dir_of(cfg, q):
    """Folder of the run asked for (?run=<id>, default: newest finished run of the scan)."""
    name = Path(q.get("session", "")).name
    if not name:
        return None
    return ws.run_path(cfg.paths, name, q.get("run") or None)


def encode_mesh(mesh) -> bytes:
    """Binary mesh: b'MSH1' | uint32 nv | uint32 nf | f32 V[nv*3] | u8 C[nv*3] (pad 4) | u32 F[nf*3]."""
    from scanner.engine import mesh_to_arrays
    V, F, C = mesh_to_arrays(mesh)
    cb = C.tobytes()
    cb += b"\0" * ((4 - len(cb) % 4) % 4)
    return b"MSH1" + np.array([len(V), len(F)], np.uint32).tobytes() + V.tobytes() + cb + F.tobytes()


# =============================================================================
#  state snapshot for the UI
# =============================================================================
_VOLUME_CACHE = {"key": None, "value": None}


def working_volume(cfg):
    """Working volume box (object frame) from the min/max settings, cached on file timestamps."""
    calib_dir = Path(cfg.paths["calib_dir"])
    files = [Path(CONFIG), calib_dir / "stereo_calib.yaml", calib_dir / "auto_axis.json"]
    key = tuple(f.stat().st_mtime if f.exists() else 0 for f in files)
    if key == _VOLUME_CACHE["key"]:
        return _VOLUME_CACHE["value"]
    value = None
    if files[1].exists():
        try:
            from scanner import volume
            from scanner.calib_io import load_stereo
            cal = load_stereo(calib_dir, cfg.calibration.get("rectification", "full"))
            v = volume.compute(cfg, cal, volume.load_axis(calib_dir))
            value = {k: v[k] for k in ("radius", "height", "bottom", "visible_height", "near", "far",
                                       "axis_distance", "axis_source")}
            value["corners"] = np.round(v["object_corners"], 2).tolist()
        except Exception as e:  # noqa: BLE001
            value = {"error": str(e)}
    _VOLUME_CACHE.update(key=key, value=value)
    return value


def snapshot():
    cfg = load_config(CONFIG)
    calib_dir = Path(cfg.paths["calib_dir"])
    active = cfg.get("_calibration") or calib_dir.name
    calib = ws.calibration_info(calib_dir) if calib_dir.exists() else {"name": active, "ok": False, "images": 0}
    axis = {"cached": False}
    ax = calib_dir / "auto_axis.json"
    if ax.exists():
        try:
            a = json.loads(ax.read_text())
            axis = {"cached": True, "pairs": a.get("pairs_used"), "residual": a.get("residual_rms_mm"),
                    "coherence": a.get("coherence")}
        except (OSError, ValueError):
            pass
    scans = []
    sd = Path(cfg.paths["scans_dir"])
    for p in sorted(sd.glob("*/session.json"), key=os.path.getmtime, reverse=True)[:80]:
        try:
            m = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        runs = ws.list_runs(cfg.paths, p.parent.name)
        best = next((r for r in runs if r.get("ok")), None)
        scans.append({"name": p.parent.name, "views": len(m.get("views", [])),
                      "planned": m.get("views_per_rev"), "background": m.get("background"),
                      "created": m.get("created"), "completed": m.get("completed"),
                      "calibration": ws.scan_calibration(cfg.paths, p.parent.name, m),
                      "runs": len(runs), "result": best.get("size_mm") if best else None,
                      "result_run": best.get("id") if best else None})
    settings = {k: get_nested(cfg, k) for k in SETTINGS}
    running = None
    if S.proc and S.proc.poll() is None:
        running = {"step": S.proc_step, "seconds": round(time.time() - S.proc_started)}
        if S.proc_step == "calib_capture":
            try:
                st = json.loads((calib_dir / "capture_status.json").read_text())
                if st.get("t", 0) >= S.proc_started:
                    calib["capture"] = st
            except (OSError, ValueError):
                pass
    live = None
    if S.live is not None:
        live = {"state": S.live.state, "session": S.live.session.name if S.live.session else None,
                "alive": S.live.is_alive(), **S.live_stats}
    from run_version import list_versions
    return {"calib": calib, "calibrations": ws.list_calibrations(cfg.paths), "active_calibration": active,
            "axis": axis, "cameras": CAMS.status, "versions": list_versions(),
            "scene": {"plate": cfg.scene.get("plate_center_px"), "roi": cfg.reconstruction.silhouette.get("roi")},
            "scans": scans, "settings": settings, "volume": working_volume(cfg),
            "schema": {k: {"group": g, "label": lab, "type": t, "hint": h} for k, (g, lab, t, h) in SETTINGS.items()},
            "advice": settings_advice(cfg),
            "running": running, "live": live, "autosetup": {"status": S.autosetup.get("status")},
            "mesh_version": S.mesh_version}


def settings_advice(cfg):
    """Values in config.yaml that are known to spoil scans, with the recommended value and why."""
    rc = cfg.reconstruction
    out = []
    if not rc.silhouette.get("shadow_suppression", True):
        out.append({"key": "reconstruction.silhouette.shadow_suppression", "current": False, "recommended": True,
                    "why": "off: the object's shadow on the plate / wall becomes part of the model (the hole punch "
                           "came out 5 mm too wide)"})
    vol = rc.get("volume", {}) or {}
    if float(vol.get("radius_mm") or 0) > 250:
        out.append({"key": "reconstruction.volume.radius_mm", "current": vol.get("radius_mm"), "recommended": 150,
                    "why": "a very large volume makes every reconstruction ~2x slower and lets wall patches in"})
    if float(vol.get("top_mm") or 0) > 400:
        out.append({"key": "reconstruction.volume.top_mm", "current": vol.get("top_mm"), "recommended": 250,
                    "why": "a very tall volume makes every reconstruction slower (raise it only for tall objects)"})
    # the object distance measured on the latest reconstructions (v11 checks it on every scan)
    dr = [float(x) for x in (rc.get("depth_range_mm") or [0, 0])]
    try:
        reps = sorted(Path(cfg.paths["output_dir"]).glob("*/*/report.json"), key=os.path.getmtime, reverse=True)[:6]
        for rp in reps:
            r = json.loads(rp.read_text(encoding="utf-8"))
            corr = (r.get("registration") or {}).get("depth_range_corrected")
            if corr:
                out.append({"key": "reconstruction.depth_range_mm", "current": dr, "recommended": [round(float(x)) for x in corr],
                            "why": f"your object stood outside this distance range in scan {rp.parent.parent.name} "
                                   "(v11 corrected it for that scan; stereo works best with the right range)"})
                break
    except (OSError, ValueError):
        pass
    return out


def parse_setting(key, value):
    typ = SETTINGS[key][2]
    if typ == "int":
        return int(float(value))
    if typ == "num":
        return float(value)
    if typ.startswith("range:"):
        v = float(value)
        lo, hi, step = (float(x) for x in typ.split(":")[1:])
        return int(round(v)) if step.is_integer() and lo.is_integer() else round(v, 4)
    if typ == "bool":
        return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
    if typ == "list":
        if isinstance(value, list):
            return value
        return [float(x) if "." in x else int(x) for x in str(value).strip("[]").replace(",", " ").split()]
    return str(value)


# =============================================================================
#  HTTP handler
# =============================================================================
class Handler(BaseHTTPRequestHandler):
    server_version = "StereoScan/3"

    def log_message(self, fmt, *args):     # keep the terminal quiet
        pass

    # ------------------------------------------------------------ helpers
    def _json(self, obj, code=200):
        data = json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _empty(self):
        self.send_response(204)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _bytes(self, data, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _session_path(self, name):
        cfg = load_config(CONFIG)
        return scan_dir(cfg, name)                 # a folder NAME inside the scans folder, nothing else

    # ------------------------------------------------------------ GET
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._static(UI / "index.html")
            if url.path.startswith("/ui/"):
                return self._static(UI / url.path[4:])
            if url.path == "/api/state":
                return self._json(snapshot())
            if url.path == "/api/events":
                return self._events()
            if url.path == "/api/mesh":
                return self._mesh(q)
            if url.path == "/api/autosetup":
                return self._json(S.autosetup)
            if url.path == "/api/report":
                return self._report(q)
            if url.path == "/api/calib_live":
                cfg = load_config(CONFIG)
                f = Path(cfg.paths["calib_dir"]) / "capture_live.jpg"
                try:
                    return self._bytes(f.read_bytes(), "image/jpeg")
                except OSError:
                    return self._empty()
            if url.path == "/api/image":
                return self._image(q)
            if url.path == "/api/runs":
                cfg = load_config(CONFIG)
                return self._json(ws.list_runs(cfg.paths, Path(q.get("session", "")).name))
            if url.path == "/api/runlog":
                cfg = load_config(CONFIG)
                d = run_dir_of(cfg, q)
                f = d / "log.txt" if d else None
                return self._json({"log": f.read_text(encoding="utf-8", errors="replace")[-60000:]
                                   if f and f.exists() else ""})
            if url.path == "/api/calib_images":
                return self._json(calib_images(q.get("calib")))
            if url.path == "/api/calib_image":
                return self._calib_image(q)
            if url.path == "/api/image_check":
                return self._json(image_check(q))
            if url.path == "/api/export":
                return self._export(q)
            self.send_error(404)
        except BrokenPipeError:
            pass
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, 500)

    def _static(self, path: Path):
        path = path.resolve()
        if UI.resolve() not in path.parents and path != (UI / "index.html").resolve() or not path.is_file():
            return self.send_error(404)
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix == ".js":
            ctype = "text/javascript"
        self._bytes(path.read_bytes(), ctype)

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = BUS.subscribe()
        try:
            while True:
                try:
                    ev, data = q.get(timeout=15)
                    msg = f"event: {ev}\ndata: {json.dumps(data, default=str)}\n\n"
                except queue.Empty:
                    msg = ": ping\n\n"
                self.wfile.write(msg.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            BUS.unsubscribe(q)

    def _mesh(self, q):
        if q.get("which", "live") == "live":
            with S.mesh_lock:
                blob = S.mesh_blob
            if blob is None:
                return self._empty()                       # not an error: nothing built yet
            return self._bytes(blob, "application/octet-stream")
        import open3d as o3d
        cfg = load_config(CONFIG)
        d = run_dir_of(cfg, q)
        p = d / (Path(q.get("file", "mesh")).name + ".ply") if d else Path("/nonexistent")
        if not p.exists():
            return self._empty()                           # not reconstructed yet (not an error)
        key = (str(p), p.stat().st_mtime)
        blob = S.result_cache.get(key)
        if blob is None:
            m = o3d.io.read_triangle_mesh(str(p))
            blob = encode_mesh(m)
            if len(S.result_cache) > 6:
                S.result_cache.pop(next(iter(S.result_cache)))
            S.result_cache[key] = blob
        self._bytes(blob, "application/octet-stream")

    def _report(self, q):
        """report.json of a reconstruction (size, camera viewpoint, plate, timings), {} if none."""
        cfg = load_config(CONFIG)
        d = run_dir_of(cfg, q)
        p = d / "report.json" if d else None
        try:
            return self._json(json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else {})
        except (OSError, ValueError):
            return self._json({})

    def _export(self, q):
        from scanner.export import export
        cfg = load_config(CONFIG)
        name = Path(q["session"]).name
        d = run_dir_of(cfg, q)
        src = d / (Path(q.get("file", "mesh")).name + ".ply") if d else Path("/nonexistent")
        if not src.exists():
            return self._json({"error": "reconstruct this scan first"}, 404)
        if d.name != name:
            name = f"{name}_{d.name.split('_', 1)[-1]}"
        t0 = time.time()
        p = export(src, q.get("fmt", "glb"), src.parent / "export", name=name,
                   step_detail=q.get("detail", "standard"),
                   step_max_faces=int(q["step_faces"]) if q.get("step_faces") else None)
        BUS.log(f"[export] {p.name} ({p.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.1f} s) -> {p}")
        data = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{p.name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _image(self, q):
        import cv2
        cfg = load_config(CONFIG)
        name, view = Path(q["session"]).name, int(q.get("view", 0))
        kind = q.get("kind", "left")
        if kind == "debug":
            d = run_dir_of(cfg, q)
            p = (d / "debug" / f"view_{view:03d}.jpg") if d else Path("/nonexistent")
        elif kind == "plate":
            d = run_dir_of(cfg, q)
            p = (d / "plate_fit.jpg") if d else Path("/nonexistent")
        else:
            side = "right" if kind == "right" else "left"
            p = Path(cfg.paths["scans_dir"]) / name / f"view_{view:03d}" / f"{side}.png"
            if not p.exists():
                p = p.with_suffix(".jpg")
        img = cv2.imread(str(p))
        if img is None:
            return self.send_error(404)
        w = int(q.get("w", 360))
        img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        self._bytes(buf.tobytes(), "image/jpeg")

    # ------------------------------------------------------------ POST
    def do_POST(self):
        url = urlparse(self.path)
        try:
            body = self._body()
            if url.path == "/api/settings":
                for k, v in body.items():
                    if k not in SETTINGS:
                        raise ValueError(f"unknown setting {k}")
                    sec, key = k.rsplit(".", 1)
                    set_value(CONFIG, sec, key, parse_setting(k, v))
                BUS.log(f"[settings] saved {len(body)} values")
                BUS.publish("state", {"reason": "settings"})
                return self._json({"ok": True})
            if url.path == "/api/run":
                return self._run(body)
            if url.path == "/api/stop":
                S.stop()
                return self._json({"ok": True})
            if url.path == "/api/calib_cmd":
                cmd = str(body.get("cmd", ""))
                if cmd not in ("capture", "auto", "auto_on", "auto_off", "new_set", "quit"):
                    raise ValueError(f"unknown command {cmd}")
                S.send("calib_capture", cmd)
                return self._json({"ok": True})
            if url.path == "/api/live":
                if body.get("action") == "stop":
                    if S.live:
                        S.live.stop()
                    return self._json({"ok": True})
                sess = self._session_path(body["session"])
                S.start_live(session=sess, replay_delay=float(body.get("delay", 0.6)))
                return self._json({"ok": True})
            if url.path == "/api/autosetup":
                S.run_autosetup(self._session_path(body["session"]))
                return self._json({"ok": True})
            if url.path == "/api/autosetup/apply":
                from scanner.autotune import apply
                props = S.autosetup.get("proposals", [])
                n = apply(CONFIG, props, set(body.get("keys", [])))
                BUS.log(f"[auto-setup] applied {n} settings")
                BUS.publish("state", {"reason": "settings"})
                return self._json({"ok": True, "applied": n})
            if url.path == "/api/advice/apply":
                cfg = load_config(CONFIG)
                adv = {a["key"]: a for a in settings_advice(cfg)}
                keys = body.get("keys") or list(adv)
                for k in keys:
                    if k in adv:
                        sec, key = k.rsplit(".", 1)
                        set_value(CONFIG, sec, key, adv[k]["recommended"])
                        BUS.log(f"[settings] {k}: {adv[k]['current']} -> {adv[k]['recommended']}")
                BUS.publish("state", {"reason": "settings"})
                return self._json({"ok": True})
            if url.path == "/api/calibration":
                return self._calibration(body)
            if url.path == "/api/calib_exclude":
                return self._json(calib_exclude(body.get("calib"), body.get("pair"), bool(body.get("restore"))))
            if url.path == "/api/cameras/check":
                CAMS.check_soon(0.05)
                return self._json({"ok": True})
            if url.path == "/api/run_remove":
                cfg = load_config(CONFIG)
                dst = ws.remove_run(cfg.paths, body["session"], body["run"])
                BUS.log(f"[runs] moved {body['run']} to {dst.parent}")
                BUS.publish("state", {"reason": "runs"})
                return self._json({"ok": True})
            if url.path == "/api/open_output":
                cfg = load_config(CONFIG)
                p = Path(cfg.paths["output_dir"])
                p.mkdir(parents=True, exist_ok=True)
                if sys.platform.startswith("win"):
                    os.startfile(p)  # noqa: S606
                else:
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)])
                return self._json({"ok": True})
            self.send_error(404)
        except Exception as e:  # noqa: BLE001
            from scanner.errors import explain, report
            code, title, hint = explain(e)
            for line in report(e, "control center", out=lambda t: None).splitlines():
                BUS.log(f"[{'busy' if code == 'BUSY' else 'error'}] {line}")
            self._json({"error": f"{title} {hint}".strip(), "code": code}, 409 if code == "BUSY" else 400)

    def _calibration(self, body):
        cfg = load_config(CONFIG)
        act, name = body.get("action"), body.get("name")
        if S.busy() and act in ("select", "rename", "remove") and S.proc_step in ("calib_capture", "calib_solve", "scan"):
            raise RuntimeError(f"'{S.proc_step}' is running - wait or press STOP first")
        if act == "select":
            ws.set_active(cfg.paths, name)
            msg = f"active calibration: {name}"
        elif act == "create":
            ws.create_calibration(cfg.paths, name, body.get("copy_from") or None)
            ws.set_active(cfg.paths, ws.check_name(name))
            msg = f"new calibration '{name}' created and selected - capture pictures (1.2), then solve (1.3)"
        elif act == "rename":
            ws.rename_calibration(cfg.paths, name, body.get("new"))
            msg = f"calibration '{name}' renamed to '{body.get('new')}'"
        elif act == "remove":
            dst = ws.remove_calibration(cfg.paths, name)
            msg = f"calibration '{name}' moved to {dst} (recoverable)"
        elif act == "scan":
            ws.set_scan_calibration(cfg.paths, Path(body["session"]).name, name)
            msg = f"scan {body['session']}: calibration '{name}'"
        else:
            raise ValueError(f"unknown action {act}")
        BUS.log(f"[calibration] {msg}")
        BUS.publish("state", {"reason": "calibration"})
        return self._json({"ok": True})

    def _calib_image(self, q):
        import cv2
        img = calib_pair_image(q.get("calib"), q.get("pair", ""), q.get("mode", "corners"))
        if img is None:
            return self.send_error(404)
        w = int(q.get("w", 0) or 0)
        if w:
            img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self._bytes(buf.tobytes(), "image/jpeg")

    def _run(self, body):
        step = body.get("step")
        if step in CAMERA_STEPS and CAMS.status.get("connected") is False and not body.get("force"):
            raise RuntimeError(f"no cameras connected ({CAMS.status.get('detail')}) - press the CAMERAS chip to "
                               "check again; meanwhile the calibration pictures, scans and results stay available")
        if step in STEPS:
            S.run(step, STEPS[step], timeout_s=STEP_TIMEOUTS.get(step))
        elif step == "scan":
            args = scan_args(body)
            t_start = time.time()
            S.run("scan", args)
            if body.get("live", True):
                S.start_live(follow_after=t_start - 1)
        elif step == "reconstruct":
            cfg = load_config(CONFIG)
            sess = self._session_path(body["session"])
            meta = json.loads((sess / "session.json").read_text(encoding="utf-8"))
            calib = body.get("calib") or ws.scan_calibration(cfg.paths, sess.name, meta)
            if not (ws.calibration_dir(cfg.paths, calib) / "stereo_calib.yaml").exists():
                raise RuntimeError(f"calibration '{calib}' is not solved - choose another one for this scan")
            ver = str(body.get("version") or "v11")
            S.run("reconstruct", ["run_version.py", "--version", ver, "--scan", str(sess), "--calib", calib])
        elif step == "tune":
            S.run("tune", ["tools/tune.py", str(self._session_path(body["session"]))])
        elif step == "scene_from_scan":
            S.run("scene", ["tools/setup_scene.py", "--session", str(self._session_path(body["session"]))])
        else:
            raise ValueError(f"unknown step {step}")
        return self._json({"ok": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    url = f"http://{a.host}:{a.port}/"
    print(f"STEREO//SCAN control center running at {url}  (Ctrl+C to quit)")
    BUS.log("control center started")
    try:
        ws.ensure_layout(load_config(CONFIG).paths, log=BUS.log)
    except Exception as e:  # noqa: BLE001
        BUS.log(f"[workspace] {e}")
    CAMS.check_soon(1.0)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
        S.stop()


if __name__ == "__main__":
    from scanner.errors import run_cli
    run_cli(main)
