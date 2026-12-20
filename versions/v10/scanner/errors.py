"""Readable errors: every script and the control center explain a failure as
WHAT happened + WHAT TO DO, and keep the full technical traceback in logs/last_error.log.

    from scanner.errors import run_cli
    if __name__ == "__main__":
        run_cli(main)
"""
from __future__ import annotations

import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


class ScanError(RuntimeError):
    """An error with a known cause: code, message and a hint for the user."""

    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.hint = code, message, hint


# (pattern on 'Type: message', code, title, hint)
_RULES = [
    (r"PermissionError.*(WinError (5|32)|Access is denied|being used by another process)", "FILE_LOCKED",
     "A file is locked by another program.",
     "Windows does not allow replacing a file that another program has open (the live view, an editor, "
     "an antivirus scan or OneDrive syncing). The scanner retries automatically; if it keeps happening, "
     "move the project out of OneDrive/Downloads (e.g. C:\\scanner) and close programs that show the scan folder."),
    (r"SimTimeout|did not answer|does not advance", "SIM_NOT_ANSWERING",
     "CoppeliaSim stopped answering.",
     "Close any dialog open in CoppeliaSim and wait until it is idle, then press 'Release CoppeliaSim' "
     "(twin control center, step 1.0) or run: python sim_twin.py release - it stops the simulation, frees "
     "the remote API and shows objects an interrupted scan left hidden."),
    (r"SimConnectionError|CoppeliaSim.*(not reachable|not running)|zmq.*(timeout|Again)", "SIM_OFFLINE",
     "CoppeliaSim is not reachable.",
     "Start CoppeliaSim, open the scanner scene and leave the simulation stopped. Check sim.host / sim.port "
     "(default localhost:23000) in config_sim.yaml, or tick 'offline twin' in the launcher."),
    (r"KeyError.*(alias|object|left_camera|right_camera|rotating_plate|'q')|object .* not found", "SIM_OBJECT",
     "A scene object was not found.",
     "Check the aliases in config_sim.yaml > sim.objects (joint, left_camera, right_camera, object, plate) - "
     "they must match the object names in your CoppeliaSim scene."),
    (r"calibration file not found|stereo_calib\.yaml", "NO_CALIBRATION",
     "There is no stereo calibration yet.",
     "Run the calibration first (SETUP: calibration capture + solve; in the twin: Automatic calibration)."),
    (r"AXIS_NOT_FOUND|Could not find the turntable axis", "AXIS_NOT_FOUND",
     "The turntable axis could not be found.",
     "Make sure scene.plate_center_px marks the plate centre (SETUP > Scene / twin: Auto-configure), the "
     "calibration is GOOD and the object is fully inside the picture. Scanning a printed object once saves "
     "the axis for every later scan."),
    (r"visual hull is empty|silhouettes disagree", "HULL_EMPTY",
     "Nothing is left after combining the views: the silhouettes disagree.",
     "Usually a wrong calibration, a wrong plate position (scene.plate_center_px) or volume limits that cut "
     "the object (reconstruction.volume). Check the debug images in output/<scan>/debug."),
    (r"too few usable views", "FEW_VIEWS",
     "Too few usable views.",
     "Check that the object is visible and the background (empty plate) was captured without the object."),
    (r"image size .* != calibration", "SIZE_MISMATCH",
     "The images have a different size than the calibration.",
     "Set cameras.width/height to the calibration size, or recalibrate at the new resolution."),
    (r"SerialException|could not open port|No Arduino|turntable.*not found", "TURNTABLE",
     "The turntable (Arduino) is not reachable.",
     "Plug in the Arduino, close the Arduino IDE serial monitor and check turntable.port in config.yaml."),
    (r"could not open camera|camera .* (failed|not found)|VideoCapture", "CAMERA",
     "A camera could not be opened.",
     "Check the USB cables and cameras.left_index / right_index (tools/camera_check.py lists the cameras)."),
    (r"Address already in use|WinError 10048|only one usage of each socket address", "PORT_IN_USE",
     "The control center's port is already in use.",
     "Another copy of the app is probably still running - close its window, or start this one on another "
     "port: python app.py --port 8770 (twin: python sim_app.py --port 8771)."),
    (r"MemoryError|Unable to allocate", "MEMORY",
     "Not enough memory.",
     "Lower the volume limits (reconstruction.volume top/radius) or use a larger voxel (hull.voxel_mm)."),
]


def explain(exc: BaseException) -> tuple[str, str, str]:
    """(code, title, hint) for an exception."""
    if isinstance(exc, ScanError):
        return exc.code, exc.message, exc.hint
    text = f"{type(exc).__name__}: {exc}"
    for pat, code, title, hint in _RULES:
        if re.search(pat, text, re.IGNORECASE):
            return code, title, hint
    return "UNEXPECTED", str(exc) or type(exc).__name__, \
        "This was not expected. The full details are in logs/last_error.log - please include that file when asking for help."


def log_traceback(exc: BaseException, context: str = "") -> Path:
    LOG_DIR.mkdir(exist_ok=True)
    f = LOG_DIR / "last_error.log"
    with f.open("w", encoding="utf-8") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')}  {context}\n")
        fh.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    return f


QUIET_CODES = ("BUSY", "NOT_RUNNING")         # expected situations: no traceback file (keeps the last real error)


def report(exc: BaseException, context: str = "", out=None) -> str:
    """Readable multi-line report (also logs the traceback). Returns the text."""
    code, title, hint = explain(exc)
    if code in QUIET_CODES:
        text = f"{title}" + (f"  {hint}" if hint else "")
        (out or (lambda t: print(t, file=sys.stderr)))(text)
        return text
    f = log_traceback(exc, context)
    detail = str(exc)
    lines = [f"ERROR [{code}] {title}"]
    if detail and detail not in title and code != "UNEXPECTED":
        lines.append(f"  details: {detail.split(': ', 1)[-1] if detail.startswith(code) else detail}")
    if hint:
        lines.append(f"  what to do: {hint}")
    lines.append(f"  (technical details: {f})")
    text = "\n".join(lines)
    (out or (lambda t: print(t, file=sys.stderr)))(text)
    return text


STOP = {"requested": False, "deferred": False}


def check_stop():
    """Safe point: raise KeyboardInterrupt here if a stop was requested (deferred mode)."""
    if STOP["requested"]:
        STOP["requested"] = False
        raise KeyboardInterrupt


def install_stop_handlers(deferred=False):
    """Turn a polite stop request into KeyboardInterrupt, so every 'finally:' runs (camera / motor /
    CoppeliaSim released, files closed): SIGTERM, and on Windows SIGBREAK (CTRL_BREAK_EVENT, sent by
    the control center's STOP button).
    deferred=True (programs talking to CoppeliaSim): the first request only sets a flag and the
    program stops at the next safe point (check_stop(), called before every CoppeliaSim call), so a
    request/reply in flight is never cut in half; a second request stops immediately."""
    import signal
    STOP["deferred"] = bool(deferred)

    def _stop(signum, frame):  # noqa: ARG001
        if STOP["deferred"] and not STOP["requested"]:
            STOP["requested"] = True
            print("\n[stop requested - finishing the current step and releasing everything...]", flush=True)
            return
        raise KeyboardInterrupt

    names = ("SIGTERM", "SIGBREAK") + (("SIGINT",) if deferred else ())
    for name in names:
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, _stop)
            except (ValueError, OSError):        # not the main thread / not supported
                pass


def run_cli(main, context: str = "", deferred_stop=False):
    """Run a script's main(): readable errors, exit code 1, traceback in logs/last_error.log."""
    install_stop_handlers(deferred_stop)
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped on request", file=sys.stderr)
        sys.exit(130)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        report(e, context or Path(sys.argv[0]).name)
        sys.exit(1)
