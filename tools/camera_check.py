#!/usr/bin/env python3
"""
Camera check - do this BEFORE calibrating (and whenever results look soft).

  python tools/camera_check.py

Live view of both cameras with:
  * FOCUS bars (sharpness). Turn each lens ring slowly until its bar is at its maximum
    ("peak" mark). Both cameras should reach similar values.
  * EXPOSURE: mean brightness and % of saturated (pure white) pixels on the OBJECT area.
  * Aiming guides: the object should sit in the middle of the image, not at an edge.

Keys
  [ / ]   exposure down / up        g / G   gain down / up
  f / F   focus down / up (only cameras with motorised focus; ring-focus webcams: turn the ring)
  r       reset the peak-focus marks
  s       SAVE exposure / gain / focus to config.yaml
  q       quit
After changing focus or zoom you MUST recalibrate (calibrate.py capture + solve).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanner.cameras import StereoRig                      # noqa: E402
from scanner.config import load_config, set_value          # noqa: E402


def sharp(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    c = g[h // 4: 3 * h // 4, w // 4: 3 * w // 4]           # centre region (where the object is)
    return float(cv2.Laplacian(c, cv2.CV_32F).var())


def panel(img, name, s, peak, exp_info):
    v = img.copy()
    h, w = v.shape[:2]
    for x in (w // 3, 2 * w // 3):                          # rule-of-thirds aiming guides
        cv2.line(v, (x, 0), (x, h), (80, 80, 80), 1)
    for y in (h // 3, 2 * h // 3):
        cv2.line(v, (0, y), (w, y), (80, 80, 80), 1)
    cv2.drawMarker(v, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
    # focus bar
    full = max(peak * 1.15, 1.0)
    bw = int((w - 20) * min(1.0, s / full))
    pk = int((w - 20) * min(1.0, peak / full))
    cv2.rectangle(v, (10, h - 30), (w - 10, h - 12), (40, 40, 40), -1)
    col = (0, 220, 0) if s > 0.9 * peak else (0, 200, 255) if s > 0.7 * peak else (0, 0, 255)
    cv2.rectangle(v, (10, h - 30), (10 + bw, h - 12), col, -1)
    cv2.line(v, (10 + pk, h - 34), (10 + pk, h - 8), (255, 255, 255), 2)
    cv2.putText(v, f"{name}  focus {s:6.0f} (peak {peak:6.0f})", (10, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    mean, clip = exp_info
    ecol = (0, 0, 255) if clip > 2 else (0, 255, 0)
    cv2.putText(v, f"brightness {mean:5.1f}  saturated {clip:4.1f}%", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, ecol, 2)
    return v


def main():
    cfg = load_config()
    cfgp = cfg["_config_path"]
    exposure = cfg.cameras.get("exposure", -5)
    gain = cfg.cameras.get("gain")
    focus = cfg.cameras.get("focus")
    v4l2 = "v4l2" in str(cfg.cameras.get("backend", "auto")).lower() or sys.platform.startswith("linux")
    peaks = [0.0, 0.0]
    print(__doc__)
    with StereoRig(cfg) as rig:
        cams = (rig.left, rig.right)
        while True:
            l, r = rig.read_pair()
            out = []
            for k, (img, name) in enumerate(((l, "LEFT"), (r, "RIGHT"))):
                s = sharp(img)
                peaks[k] = max(peaks[k], s)
                h, w = img.shape[:2]
                c = cv2.cvtColor(img[h // 4: 3 * h // 4, w // 4: 3 * w // 4], cv2.COLOR_BGR2GRAY)
                out.append(panel(img, name, s, peaks[k], (c.mean(), (c >= 254).mean() * 100)))
            view = np.hstack(out)
            cv2.putText(view, f"exposure {exposure}  gain {gain}  focus {focus}   "
                              f"[ ] exposure  g G gain  f F focus  r reset  s save  q quit",
                        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            if peaks[0] and peaks[1] and min(peaks) < 0.6 * max(peaks):
                worse = "LEFT" if peaks[0] < peaks[1] else "RIGHT"
                cv2.putText(view, f"{worse} camera is much less sharp - adjust its focus ring",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("camera check", view)
            k = cv2.waitKey(1) & 0xFF
            changed = None
            if k == ord("q") or k == 27:
                break
            elif k in (ord("["), ord("]")):
                step = 1 if not v4l2 else max(1, int(abs(exposure) * 0.2))
                exposure = exposure + (step if k == ord("]") else -step)
                changed = (cv2.CAP_PROP_EXPOSURE, exposure)
            elif k in (ord("g"), ord("G")):
                gain = (gain or 0) + (5 if k == ord("G") else -5)
                changed = (cv2.CAP_PROP_GAIN, gain)
            elif k in (ord("f"), ord("F")):
                focus = (focus or 0) + (5 if k == ord("F") else -5)
                changed = (cv2.CAP_PROP_FOCUS, focus)
                peaks = [0.0, 0.0]
            elif k == ord("r"):
                peaks = [0.0, 0.0]
            elif k == ord("s"):
                set_value(cfgp, "cameras", "exposure", exposure)
                set_value(cfgp, "cameras", "gain", gain)
                set_value(cfgp, "cameras", "focus", focus)
                print(f"  saved to config.yaml: exposure={exposure} gain={gain} focus={focus}")
            if changed:
                for cam in cams:
                    cam.cap.set(*changed)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
