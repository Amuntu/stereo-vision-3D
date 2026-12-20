#!/usr/bin/env python3
"""
Scene setup - tell the scanner where the plate is and where the object can be.
Do it once after placing the cameras/turntable (and again if either moves).

  python tools/setup_scene.py                         # live left camera
  python tools/setup_scene.py --session data/scans/cup01_...   # use a scan's empty-plate image

Step 1  CLICK the centre of the plate's TOP surface (where the object will stand).
        -> everything below the plate surface is removed from the 3D model.
Step 2  DRAG a box around the space the object can occupy while turning (generous:
        include the full plate width and the tallest object you will scan).
        -> everything outside the box is ignored (people walking behind, lamps, ...).
        Press ENTER to skip the box.
Keys: SPACE freeze/unfreeze live image, U undo, ENTER save, Q quit without saving
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanner.config import load_config, set_value          # noqa: E402
from scanner.imaging import imread                          # noqa: E402

state = {"plate": None, "p0": None, "p1": None, "drag": False}


def on_mouse(ev, x, y, flags, _):
    if state["plate"] is None:
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["plate"] = (x, y)
        return
    if ev == cv2.EVENT_LBUTTONDOWN:
        state.update(p0=(x, y), p1=(x, y), drag=True)
    elif ev == cv2.EVENT_MOUSEMOVE and state["drag"]:
        state["p1"] = (x, y)
    elif ev == cv2.EVENT_LBUTTONUP:
        state.update(p1=(x, y), drag=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=None, help="use the empty-plate image of this scan")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfgp = cfg["_config_path"]
    frozen = None
    rig = None
    if a.session:
        bg = Path(a.session) / "background"
        src = next((bg / "view_000").glob("left.*"), None) if (bg / "view_000").exists() else next(bg.glob("left.*"))
        frozen = imread(src)
    else:
        from scanner.cameras import StereoRig
        rig = StereoRig(cfg).__enter__()
    # show the existing values
    if cfg.scene.get("plate_center_px"):
        state["plate"] = tuple(cfg.scene.plate_center_px)
    roi = cfg.reconstruction.silhouette.get("roi")
    if roi:
        state["p0"], state["p1"] = tuple(roi[:2]), tuple(roi[2:])
    print(__doc__)
    cv2.namedWindow("scene setup")
    cv2.setMouseCallback("scene setup", on_mouse)
    saved = False
    while True:
        img = frozen if frozen is not None else rig.read_pair()[0]
        v = img.copy()
        h, w = v.shape[:2]
        if state["plate"] is None:
            msg = "STEP 1: click the CENTRE of the plate's top surface"
        else:
            px, py = state["plate"]
            cv2.drawMarker(v, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
            cv2.line(v, (0, py), (w, py), (0, 0, 255), 1)
            cv2.putText(v, "plate surface", (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            msg = "STEP 2: drag a box around the object space, then ENTER (or ENTER to skip)"
        if state["p0"] and state["p1"]:
            cv2.rectangle(v, state["p0"], state["p1"], (0, 255, 0), 2)
            shade = np.zeros_like(v)
            x0, x1 = sorted((state["p0"][0], state["p1"][0]))
            y0, y1 = sorted((state["p0"][1], state["p1"][1]))
            mask = np.ones(v.shape[:2], bool)
            mask[y0:y1, x0:x1] = False
            v[mask] = (0.45 * v[mask]).astype(np.uint8)
        cv2.rectangle(v, (0, 0), (w, 26), (0, 0, 0), -1)
        cv2.putText(v, msg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(v, "SPACE freeze  U undo  ENTER save  Q quit", (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow("scene setup", v)
        k = cv2.waitKey(15) & 0xFF
        if k == ord(" ") and rig is not None:
            frozen = None if frozen is not None else img.copy()
        elif k in (ord("u"), ord("U")):
            if state["p0"]:
                state.update(p0=None, p1=None)
            else:
                state["plate"] = None
        elif k in (13, 10):
            if state["plate"] is None:
                print("  click the plate centre first")
                continue
            set_value(cfgp, "scene", "plate_center_px", [int(state["plate"][0]), int(state["plate"][1])])
            if state["p0"] and state["p1"] and state["p0"] != state["p1"]:
                x0, x1 = sorted((state["p0"][0], state["p1"][0]))
                y0, y1 = sorted((state["p0"][1], state["p1"][1]))
                set_value(cfgp, "reconstruction.silhouette", "roi", [int(x0), int(y0), int(x1), int(y1)])
            else:
                set_value(cfgp, "reconstruction.silhouette", "roi", None)
            print(f"  saved plate_center_px = {list(state['plate'])}")
            saved = True
            break
        elif k in (ord("q"), 27):
            break
    if rig is not None:
        rig.__exit__(None, None, None)
    cv2.destroyAllWindows()
    print("  config.yaml updated" if saved else "  nothing saved")


if __name__ == "__main__":
    main()
