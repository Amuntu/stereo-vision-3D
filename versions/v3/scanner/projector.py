"""Projector control: the projector is used as a second monitor (HDMI/VGA).

A borderless full-screen OpenCV window is placed on the projector's part of the
desktop and shows either the matching pattern or a plain white image.

  control: window -> this module drives the projector (pattern <-> white)
  control: none   -> the projector shows whatever you put on it; no white shots
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

WINDOW = "projector"


class Projector:
    def __init__(self, pj_cfg, project_root: Path):
        self.cfg = pj_cfg
        self.enabled = str(pj_cfg.get("control", "none")).lower() == "window"
        self.current = None
        self.pattern = None
        self.white = None
        if not self.enabled:
            return
        w, h = int(pj_cfg["width"]), int(pj_cfg["height"])
        p = Path(pj_cfg["pattern_image"])
        p = p if p.is_absolute() else project_root / p
        lvl = int(pj_cfg.get("white_level", 255))
        self.white = np.full((h, w, 3), lvl, np.uint8)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            # the pattern is optional (scan.lighting = white never shows it)
            print(f"  projector: no pattern image at {p} - using plain white")
            self.pattern = self.white
        else:
            self.pattern = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
        self.off = np.zeros((h, w, 3), np.uint8)

    def __enter__(self) -> "Projector":
        if self.enabled:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.moveWindow(WINDOW, int(self.cfg["screen_x"]), int(self.cfg["screen_y"]))
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            self.show_pattern()
        return self

    def __exit__(self, *exc) -> None:
        if self.enabled:
            cv2.destroyWindow(WINDOW)

    def _show(self, img, name: str) -> None:
        if not self.enabled or self.current == name:
            return
        cv2.imshow(WINDOW, img)
        # keep the GUI event loop alive while the projector + cameras catch up
        t_end = time.time() + float(self.cfg.get("switch_delay_s", 0.3))
        while time.time() < t_end:
            cv2.waitKey(10)
        self.current = name

    def show_pattern(self) -> None:
        self._show(self.pattern, "pattern")

    def show_white(self) -> None:
        self._show(self.white, "white")

    def show_off(self) -> None:
        self._show(self.off, "off")
