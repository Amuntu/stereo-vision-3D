#!/usr/bin/env python3
"""
Generate a projector pattern that is better for stereo matching than a regular grid.

A regular grid repeats every few pixels, so SGBM can match a line to the WRONG
neighbouring line (ambiguity). A band-limited pseudo-random speckle pattern is
locally unique - every patch looks different - which is what active stereo
sensors use. Show the PNG full-screen on the projector.

  python tools/make_pattern.py --width 1920 --height 1080 --dot 3 --out speckle.png
  python tools/make_pattern.py --mode grid+speckle      # keep your grid, add speckle
"""
import argparse

import cv2
import numpy as np


def speckle(w, h, dot, seed):
    rng = np.random.default_rng(seed)
    small = rng.random((h // dot + 1, w // dot + 1)).astype(np.float32)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    img = cv2.GaussianBlur(img, (0, 0), dot * 0.35)          # band-limit (anti-alias)
    img = (img - img.min()) / (img.max() - img.min())
    return (img > 0.5).astype(np.float32) * 0.85 + img * 0.15  # high contrast + grey levels


def grid(w, h, pitch, thick):
    img = np.zeros((h, w), np.float32)
    for x in range(0, w, pitch):
        img[:, x:x + thick] = 1
    for y in range(0, h, pitch):
        img[y:y + thick, :] = 1
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--dot", type=int, default=3, help="speckle size in projector pixels")
    ap.add_argument("--pitch", type=int, default=24, help="grid pitch (grid modes)")
    ap.add_argument("--mode", choices=["speckle", "grid", "grid+speckle"], default="speckle")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="pattern.png")
    a = ap.parse_args()
    if a.mode == "speckle":
        img = speckle(a.width, a.height, a.dot, a.seed)
    elif a.mode == "grid":
        img = grid(a.width, a.height, a.pitch, 2)
    else:
        img = np.clip(0.6 * speckle(a.width, a.height, a.dot, a.seed)
                      + 0.6 * grid(a.width, a.height, a.pitch, 2), 0, 1)
    cv2.imwrite(a.out, (img * 255).astype(np.uint8))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
