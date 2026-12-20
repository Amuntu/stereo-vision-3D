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


def _tone_curve(b, i, bin_w=8):
    """Monotone curve f with i ~= f(b), from the MODE of i in each band of b: the background (wall,
    plate) forms a tight cluster, an object a spread - so the curve follows the background even
    where the object covers most of it. Returns (lut 0..255 -> 0..255, confident bands)."""
    centers, modes, wts = [], [], []
    for lo in range(0, 256, bin_w):
        sel = (b >= lo) & (b < lo + bin_w)
        n = int(sel.sum())
        if n < 40:
            continue
        h = np.bincount(i[sel].astype(np.int32), minlength=256).astype(np.float32)
        h = cv2.GaussianBlur(h.reshape(1, -1), (0, 0), 2.5).ravel()
        k = int(np.argmax(h))
        lo_k, hi_k = max(0, k - 6), min(256, k + 7)            # sub-level mode: centroid of the peak
        m = float((h[lo_k:hi_k] * np.arange(lo_k, hi_k)).sum() / max(h[lo_k:hi_k].sum(), 1e-6))
        centers.append(float(b[sel].mean()))
        modes.append(m)
        wts.append(float(h[k]))
    if len(centers) < 2:
        return None, 0
    c, m, w = np.array(centers), np.array(modes), np.array(wts)
    # robust straight-line guide, then keep bands consistent with it (spurious modes from objects)
    A = np.vstack([c, np.ones_like(c)]).T
    sw = np.sqrt(w / w.max())
    coef = np.linalg.lstsq(A * sw[:, None], m * sw, rcond=None)[0]
    for _ in range(3):
        r = np.abs(m - A @ coef)
        ok = r < max(8.0, 2.5 * 1.4826 * np.median(r))
        if ok.sum() < 2:
            break
        coef = np.linalg.lstsq(A[ok] * sw[ok, None], m[ok] * sw[ok], rcond=None)[0]
    c, m = c[ok], m[ok]
    m = np.maximum.accumulate(m)                               # brighter background -> not darker
    x = np.arange(256, dtype=np.float32)
    lut = np.interp(x, c, m)
    lo, hi = x < c[0], x > c[-1]                               # outside the data: follow the line
    lut[lo] = m[0] + coef[0] * (x[lo] - c[0])
    lut[hi] = m[-1] + coef[0] * (x[hi] - c[-1])
    return np.clip(lut, 0, 255), int(len(c))


def _gain_field(img, bg, deg=2):
    """Smooth multiplicative brightness change picture/background over the image (a lamp, daylight,
    a person nearby, vignetting of a changed exposure): log(ratio) ~ 2-D polynomial, fitted
    robustly on background pixels (start at the histogram MODE, then iteratively re-weighted -
    a large dark object does not pull it). Returns the full-size gain field or None."""
    h, w = img.shape[:2]
    gs, gb = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)
              for x in (img, bg))
    clip = cv2.resize((img.max(2) >= 250).astype(np.float32), (80, 60), interpolation=cv2.INTER_AREA) > 0.05
    ok = (gb > 8) & (gs > 4) & ~clip
    if ok.sum() < 300:
        return None
    lr = np.log((gs + 2) / (gb + 2))
    yy, xx = np.mgrid[0:60, 0:80].astype(np.float32)
    xx, yy = xx / 40 - 1, yy / 30 - 1
    terms = [np.ones_like(xx), xx, yy] + ([xx * xx, xx * yy, yy * yy] if deg >= 2 else [])
    A = np.stack([t[ok] for t in terms], 1)
    y = lr[ok]
    hist, edges = np.histogram(y, bins=120, range=(-1.5, 1.5))
    mode = edges[int(np.argmax(cv2.GaussianBlur(hist.astype(np.float32).reshape(1, -1), (0, 0), 2).ravel()))] + 0.0125
    coef = np.zeros(len(terms), np.float32)
    coef[0] = mode
    wts = (np.abs(y - mode) < 0.15).astype(np.float32)
    for _ in range(8):
        if wts.sum() < 50:
            return None
        coef = np.linalg.lstsq(A * wts[:, None], y * wts, rcond=None)[0]
        r = np.abs(y - A @ coef)
        sig = 1.4826 * np.median(r[wts > 0]) + 0.01
        wts = (r < 3.0 * sig).astype(np.float32)
    field = sum(c * t for c, t in zip(coef, terms))
    g = np.exp(cv2.resize(field.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR))
    if float(np.abs(np.log(g)).max()) < 0.01:
        return None
    return g


def _tone_only(src, bg, step, g=None, img=None):
    """Per-channel tone curve correction of src towards bg (see _tone_curve)."""
    img = src if img is None else img
    I = src[::step, ::step].reshape(-1, 3)
    B = bg[::step, ::step].reshape(-1, 3)
    valid = (B.max(1) > 4)                                     # no rectification border
    out = src.copy()
    x = np.arange(256, dtype=np.float32)
    for ch in range(3):
        lut, n = _tone_curve(B[valid, ch], I[valid, ch])
        if lut is None or float(np.abs(lut - x)[16:240].max()) < 1.5:
            continue
        inv = np.interp(x, lut + np.arange(256) * 1e-4, x)     # picture level -> background level
        corr = cv2.LUT(src[..., ch], np.clip(inv + 0.5, 0, 255).astype(np.uint8))
        # saturated pixels carry no brightness information: where the background would ALSO be
        # saturated at this exposure, the pixel agrees with the background
        pred = cv2.LUT(bg[..., ch], np.clip(lut + 0.5, 0, 255).astype(np.uint8)).astype(np.float32)
        if g is not None:
            pred = pred * g
        sat = ((img[..., ch] >= 250) & (pred >= 240)) | ((img[..., ch] <= 4) & (pred <= 10))
        corr[sat] = bg[..., ch][sat]
        out[..., ch] = corr
    return out


def _agreement(a, bg, step=4, tol=10):
    """Fraction of pixels that look like the background (max channel difference <= tol)."""
    A, B = a[::step, ::step].astype(np.int16), bg[::step, ::step].astype(np.int16)
    valid = B.max(2) > 4
    return float((np.abs(A - B).max(2)[valid] <= tol).mean())


def match_exposure(img, bg, step=2, light_margin=0.0):
    """Undo an exposure / gain / white-balance / lighting change between the background picture
    and this picture. Webcams often keep adjusting by themselves even when told not to (a dark
    object makes them brighten everything), and room light changes between the empty-plate pass
    and the object pass; then every wall pixel 'differs' from the background.
    Candidates: no change | per-channel tone curve (exposure, gain, white balance; measured from
    the dominant cluster in every brightness band, so the object may be large) | smooth lighting
    field over the image + tone curve. The candidate that makes the MOST pixels agree with the
    background wins - so a good capture is never 'corrected' into a worse one.
    Returns (picture on the background's exposure, info)."""
    cands = [("none", img, None)]
    try:
        cands.append(("tone", _tone_only(img, bg, step), None))
        g = _gain_field(img, bg)
        if g is not None:
            src = np.clip(img.astype(np.float32) / g[..., None], 0, 255).astype(np.uint8)
            src[img >= 250] = 255
            cands.append(("light+tone", _tone_only(src, bg, step, g=g, img=img), g))
    except Exception:  # noqa: BLE001  (never let the compensation break a scan)
        pass
    scores = [_agreement(c[1], bg) for c in cands]
    if len(scores) == 3 and scores[2] < scores[1] + light_margin:
        scores[2] = -1.0                                       # the lighting field must earn its place
    k = int(np.argmax(scores))
    if k > 0 and scores[k] < scores[0] + 0.01:                 # not clearly better: leave the picture alone
        k = 0
    name, out, g = cands[k]
    info = {"method": name, "background_agreement": [round(v, 3) for v in scores],
            "light_change": None if g is None else [round(float(g.min()), 2), round(float(g.max()), 2)]}
    return out, info


class SilhouetteExtractor:
    def __init__(self, bg_left, bg_right, sc, rois=None):
        """rois: optional (roi_left, roi_right) boxes (x0, y0, x1, y1) in RECTIFIED images."""
        self.sc = sc
        self.rois = rois
        self.bg = []
        self.bg_bgr = (bg_left, bg_right)
        self.last_exposure = [None, None]
        self.last_holes = [None, None]
        for img in (bg_left, bg_right):
            lab = _lab(img)
            g = lab[..., 0]
            mu, var = _local_stats(g, int(sc.texture_window))
            self.bg.append((lab, g, mu, var))

    def _matched(self, img, side):
        if not self.sc.get("exposure_compensation", True):
            return img
        out, info = match_exposure(img, self.bg_bgr[side],
                                   light_margin=float(self.sc.get("lighting_field_margin", 0.0)))
        self.last_exposure[side] = info
        return out

    def difference(self, img, side: int) -> np.ndarray:
        """Raw colour difference to the background (no thresholds, no shadow logic)."""
        lab, bg = _lab(self._matched(img, side)), self.bg[side][0]
        dL = np.abs(lab[..., 0] - bg[..., 0])
        dC = np.abs(lab[..., 1] - bg[..., 1]) + np.abs(lab[..., 2] - bg[..., 2])
        return float(self.sc.luma_weight) * dL + dC

    def __call__(self, img, side: int) -> np.ndarray:
        """side 0 = left, 1 = right. Returns bool mask."""
        sc = self.sc
        lab = _lab(self._matched(img, side))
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
        # fill interior holes (plain regions of the object that look like the background). Real
        # see-through openings are kept aside as candidates (last_holes): the engine opens them only
        # where several views agree, so one plain patch that resembles the wall can never drill a
        # tunnel through the object.
        pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        h, w = pad.shape
        cv2.floodFill(pad, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
        filled = m | (1 - pad[1:-1, 1:-1])
        self.last_holes[side] = self._see_through(filled, d, shadow, lab[..., 0], side) \
            if sc.get("keep_holes", True) else None
        return filled.astype(bool)

    def _see_through(self, filled, d, shadow, g, side):
        """Pixels inside the outline that show the background at noise level (an opening).
        Through a real opening the camera sees the backdrop exactly as in the empty-plate picture:
        same colour AND the same (usually plain) texture. Something light behind a window (filament
        on a spool, a white label) may match the colour but brings its own texture -> rejected."""
        sc = self.sc
        bg_g, bg_var = self.bg[side][1], self.bg[side][3]
        far = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) == 0
        if far.sum() < 500 or not filled.any():
            return None
        noise = float(np.percentile(d[far], 99.0))
        thr = float(np.clip(1.25 * noise, 4.0, 0.6 * float(sc.threshold)))
        cand = (filled > 0) & (d < thr)
        if shadow is not None:
            # the backdrop seen through an opening is often in the object's own shadow: darker than in
            # the empty-plate picture, same colour and texture -> still the backdrop
            cand |= (filled > 0) & shadow
        # away from the outline itself (blur / halo) and from tiny specks
        inner = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cand = cv2.morphologyEx((cand & (inner > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand, 8)
        big = 1 + np.nonzero(st[1:, cv2.CC_STAT_AREA] >= int(sc.get("hole_min_px", 30)))[0]
        if not len(big):
            return None
        # texture: fine detail (3x3 local std) of the picture vs the empty-plate picture
        def detail(img):
            f = img.astype(np.float32)
            mu = cv2.blur(f, (3, 3))
            return np.sqrt(np.maximum(cv2.blur(f * f, (3, 3)) - mu * mu, 0))
        di, db = detail(g), detail(bg_g)
        keep = []
        for c in big:
            m = lab == c
            if np.median(di[m]) <= 1.3 * np.median(db[m]) + float(sc.get("hole_texture_tol", 0.8)):
                keep.append(c)
        if not keep:
            return None
        return np.isin(lab, keep)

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
