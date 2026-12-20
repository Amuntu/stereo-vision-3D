"""The rotating plate, found in the empty-plate pictures.

The plate's rim is a circle around the turntable axis. Every scan holds pictures of the empty
plate (one per angle, or one), from both cameras. Their average keeps the rim sharp while the
details that turn with the plate blur away. The 3D circle (centre, tilt, radius) whose projection
runs along the strongest edges in BOTH cameras gives, independently of the object:
  * the turntable axis direction  = the circle's normal
  * a point on the axis           = the circle's centre (on the plate top)
  * the plate top height          = where the object stands.
This works for any object - shiny, dark, plain, symmetric - because it never looks at the object.
An overlay picture (plate_fit.jpg) shows the fitted circle on both cameras.
"""
from __future__ import annotations

import glob
import time
from pathlib import Path

import cv2
import numpy as np

from .imaging import imread


def _basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


class PlateFinder:
    def __init__(self, matcher, bg_dir, per_view):
        self.m = matcher
        dirs = sorted(glob.glob(str(Path(bg_dir) / "view_*"))) if per_view else [str(bg_dir)]
        Ls, Rs = [], []
        for d in dirs[:40]:
            L, R = matcher.rectify_pair(imread(Path(d) / "left.png"), imread(Path(d) / "right.png"))
            Ls.append(L.astype(np.float32))
            Rs.append(R.astype(np.float32))
        self.imgs = [np.mean(Ls, 0).astype(np.uint8), np.mean(Rs, 0).astype(np.uint8)]
        self.grads = []
        for im in self.imgs:
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
            valid = cv2.erode((gray > 3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            self.grads.append((cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1), valid))
        self.ang = np.linspace(0, 2 * np.pi, 240, endpoint=False)

    def circle_points(self, c, n, r):
        e1, e2 = _basis(n)
        return c + r * (np.cos(self.ang)[:, None] * e1 + np.sin(self.ang)[:, None] * e2)

    def score(self, c, n, r):
        """Mean (over both cameras) of the median edge strength across the projected rim."""
        X = self.circle_points(c, n, r)
        tot = []
        for (gx, gy, valid), P in zip(self.grads, (self.m.P1, self.m.P2)):
            hp = np.c_[X, np.ones(len(X))] @ P.T
            z = hp[:, 2]
            if np.any(z <= 1):
                return 0.0
            uu, vv = hp[:, 0] / z, hp[:, 1] / z
            H, W = gx.shape
            ok = (uu > 2) & (uu < W - 3) & (vv > 2) & (vv < H - 3)
            ui, vi = np.clip(uu, 0, W - 1).astype(int), np.clip(vv, 0, H - 1).astype(int)
            ok &= valid[vi, ui]
            if ok.sum() < 0.35 * len(X):
                return 0.0
            tx, ty = np.gradient(uu), np.gradient(vv)
            nn = np.hypot(tx, ty) + 1e-9
            gn = np.abs(gx[vi, ui] * (-ty / nn) + gy[vi, ui] * (tx / nn))
            tot.append(float(np.median(gn[ok])))
        return float(np.mean(tot))

    def fit(self, u0, p0, up_sign=1.0, h_range=(-250.0, 120.0), r_range=(35.0, 170.0), log=print):
        """Search around an approximate axis (u0, p0). Returns dict or None."""
        t0 = time.perf_counter()
        u0 = np.asarray(u0, float) / np.linalg.norm(u0)
        p0 = np.asarray(p0, float)
        best = (0.0, None)
        for h in np.arange(h_range[0], h_range[1], 2.0):            # 1) along the approximate axis
            c = p0 + h * up_sign * u0
            for r in np.arange(r_range[0], r_range[1], 3.0):
                sc = self.score(c, u0, r)
                if sc > best[0]:
                    best = (sc, (h, r))
        if best[1] is None:
            return None
        h, r = best[1]
        e1, e2 = _basis(u0)

        def unpack(x):
            n = u0 + x[3] * e1 + x[4] * e2
            n /= np.linalg.norm(n)
            return p0 + h * up_sign * u0 + x[0] * e1 + x[1] * e2 + x[2] * u0, n, r + x[5]

        x = np.zeros(6)
        cur = self.score(*unpack(x))
        steps = np.array([6.0, 6.0, 2.0, 0.06, 0.06, 3.0])          # mm, mm, mm, rad, rad, mm
        for _ in range(7):                                           # 2) pattern search, all 6 parameters
            improved = True
            while improved:
                improved = False
                for i in range(6):
                    for s in (1, -1):
                        xt = x.copy()
                        xt[i] += s * steps[i]
                        sc = self.score(*unpack(xt))
                        if sc > cur + 1e-4:
                            x, cur, improved = xt, sc, True
            steps /= 2
        c, n, r = unpack(x)
        if n @ u0 < 0:
            n = -n
        # contrast: the rim must stand out against the edge strength of the background
        noise = float(np.median([self.score(c + d * n, n, r) for d in (-40, -25, 25, 40)]))
        out = {"centre": c, "normal": n, "radius_mm": float(r), "edge": float(cur), "contrast": cur / max(noise, 1e-6),
               "tilt_vs_start_deg": float(np.degrees(np.arccos(min(1.0, abs(float(n @ u0)))))),
               "seconds": round(time.perf_counter() - t0, 1)}
        log(f"  plate circle: radius {r:.0f} mm, rim contrast {out['contrast']:.1f}x, "
            f"{out['tilt_vs_start_deg']:.1f} deg from the start axis ({out['seconds']} s)")
        return out

    def overlay(self, fit, path):
        """Both cameras' average empty-plate picture with the fitted rim drawn in red."""
        rows = []
        X = self.circle_points(fit["centre"], fit["normal"], fit["radius_mm"])
        for im, P in zip(self.imgs, (self.m.P1, self.m.P2)):
            d = im.copy()
            hp = np.c_[X, np.ones(len(X))] @ P.T
            pts = np.stack([hp[:, 0] / hp[:, 2], hp[:, 1] / hp[:, 2]], 1).astype(np.int32)
            cv2.polylines(d, [pts], True, (0, 0, 255), 2, cv2.LINE_AA)
            cp = P @ np.r_[fit["centre"], 1.0]
            cv2.drawMarker(d, (int(cp[0] / cp[2]), int(cp[1] / cp[2])), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
            rows.append(d)
        cv2.imwrite(str(path), np.hstack(rows))
