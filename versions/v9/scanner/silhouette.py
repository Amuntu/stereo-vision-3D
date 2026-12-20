"""Object silhouettes by comparing each view with the empty-plate background.

The cameras, the room and the projector light do not move, so everything that
differs from the background image is the object (or its shadow). Shadows are
suppressed: a shadow makes a pixel darker but keeps its colour (chroma).
"""
from __future__ import annotations

import cv2
import numpy as np


def _lab(img):
    return cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)


def _local_stats(g, win):
    mu = cv2.boxFilter(g, -1, (win, win))
    var = np.maximum(cv2.boxFilter(g * g, -1, (win, win)) - mu * mu, 0)
    return mu, var


class SilhouetteExtractor:
    def __init__(self, bg_left, bg_right, sc, rois=None):
        """rois: optional (roi_left, roi_right) boxes (x0, y0, x1, y1) in RECTIFIED images."""
        self.sc = sc
        self.rois = rois
        self.bg = []
        for img in (bg_left, bg_right):
            lab = _lab(img)
            g = lab[..., 0]
            mu, var = _local_stats(g, int(sc.texture_window))
            self.bg.append((lab, g, mu, var))

    def difference(self, img, side: int) -> np.ndarray:
        """Raw colour difference to the background (no thresholds, no shadow logic)."""
        lab, bg = _lab(img), self.bg[side][0]
        dL = np.abs(lab[..., 0] - bg[..., 0])
        dC = np.abs(lab[..., 1] - bg[..., 1]) + np.abs(lab[..., 2] - bg[..., 2])
        return float(self.sc.luma_weight) * dL + dC

    def __call__(self, img, side: int) -> np.ndarray:
        """side 0 = left, 1 = right. Returns bool mask."""
        sc = self.sc
        lab = _lab(img)
        bg_lab, bg_g, bg_mu, bg_var = self.bg[side]
        dL = np.abs(lab[..., 0] - bg_lab[..., 0])
        dC = np.abs(lab[..., 1] - bg_lab[..., 1]) + np.abs(lab[..., 2] - bg_lab[..., 2])
        d = float(sc.luma_weight) * dL + dC
        m = d > float(sc.threshold)
        shadow = None
        if sc.shadow_suppression:
            # A shadow only DARKENS the background: same texture (high local correlation
            # with the background) or, on plain surfaces, same colour. An object replaces it.
            g = lab[..., 0]
            w = int(sc.texture_window)
            mu, var = _local_stats(g, w)
            cov = cv2.boxFilter(g * bg_g, -1, (w, w)) - mu * bg_mu
            ncc = cov / np.sqrt(var * bg_var + 1e-6)
            ratio = (g + 1) / (bg_lab[..., 0] + 1)
            darker = (ratio > float(sc.shadow_min_ratio)) & (ratio < 0.97)
            textured = bg_var > float(sc.texture_min_var)
            # plain background: a shadow on it stays plain (low variance) and keeps its colour
            plain_shadow = (dC < float(sc.shadow_max_chroma)) & (var < float(sc.texture_min_var))
            same = np.where(textured, ncc > float(sc.shadow_min_ncc), plain_shadow)
            shadow = darker & same
            m &= ~shadow
        if self.rois is not None and self.rois[side] is not None:
            x0, y0, x1, y1 = self.rois[side]
            keep = np.zeros_like(m)
            keep[max(0, y0):y1, max(0, x0):x1] = True
            m &= keep
        m = m.astype(np.uint8)
        k_open, k_close = int(sc.open_px), int(sc.close_px)
        if k_open:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
        if k_close:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
        # keep the big connected parts (the object), drop noise and people far away
        n, lab_img, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            return np.zeros(m.shape, bool)
        areas = st[1:, cv2.CC_STAT_AREA]
        keep_ids = 1 + np.nonzero(areas >= max(float(sc.min_area_px), float(sc.keep_fraction) * areas.max()))[0]
        m = np.isin(lab_img, keep_ids).astype(np.uint8)
        if sc.get("hysteresis", True):
            m = self._hysteresis(m, d, shadow)
        # fill interior holes (plain regions of the object that look like the background)
        pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        h, w = pad.shape
        cv2.floodFill(pad, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
        m = m | (1 - pad[1:-1, 1:-1])
        return m.astype(bool)

    def _hysteresis(self, m, d, shadow):
        """Parts of the object that look almost like the background behind them (a white side in front
        of a light floor) differ only a little: below the threshold, but clearly above the image
        noise. Such weak pixels are added when they touch the object and lie within its outline's
        convex hull (hysteresis, as in edge detection). Real see-through gaps show the background
        exactly (noise level) and stay open. The weak level adapts to the measured noise."""
        sc = self.sc
        if not m.any():
            return m
        far = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) == 0
        if far.sum() < 500:
            return m
        noise = float(np.percentile(d[far], 99.5))
        thr = float(sc.threshold)
        weak_thr = float(sc.get("weak_threshold") or np.clip(1.6 * noise, 5.0, 0.8 * thr))
        if weak_thr >= thr:
            return m
        pts = cv2.findNonZero(m)
        hull = np.zeros_like(m)
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
        weak = (d > weak_thr) & (hull > 0) & (m == 0)
        if shadow is not None:
            weak &= ~shadow
        weak = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        comb = (m | weak).astype(np.uint8)
        n, lab = cv2.connectedComponents(comb, connectivity=8)
        ids = np.unique(lab[m > 0])
        add = np.isin(lab, ids[ids > 0]) & (weak > 0)
        out = (m | add).astype(np.uint8)
        k = int(sc.close_px)
        if k:
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return out & hull


def bbox(mask, margin, shape):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = shape
    return (max(0, xs.min() - margin), max(0, ys.min() - margin),
            min(w, xs.max() + 1 + margin), min(h, ys.max() + 1 + margin))
