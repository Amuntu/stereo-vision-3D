"""Make the two cameras look alike: sharpness (deblur the blurrier one) and colour.

Why: one webcam is softer than the other and renders colours differently. The silhouettes are
then smeared on one side, small see-through gaps close up, stereo matching compares unlike
pictures and the texture shows a seam where the cameras meet.

Method (all linear, so edges stay where they are - important for measuring):
  1. Blur of each camera, measured on the chessboard edges of the calibration pictures with the
     slanted-edge method of ISO 12233: the profile across a black/white edge is the edge spread
     function; a fitted error function gives the Gaussian blur sigma in pixels.
     Without calibration pictures: from the scan itself, by the ratio of the two cameras' power
     spectra on the rectified pictures (a Gaussian blur difference multiplies the spectrum by
     exp(-(2 pi f)^2 dsigma^2), Pentland 1987 / spectral-ratio blur estimation).
  2. Deblur the softer camera by the EXTRA blur only, sqrt(s_soft^2 - s_sharp^2), with a Wiener
     filter (Gonzalez & Woods, Digital Image Processing, ch. 5): it divides by the blur's transfer
     function where the signal is stronger than the noise and stops where noise would win. The
     images are medians of many frames (frames_per_view), so their noise is low and the filter
     can restore more. The gain is capped and borders are mirrored, so no ringing.
     Morphological 'sharpening' (top-hat / toggle operators) was considered and rejected: it
     moves edges, which would change the measured size of the object.
  3. Colour: per-channel tone curves mapping the soft camera onto the sharp camera, from the
     two empty-plate pictures (histogram specification of the shared scene).

The SAME processing is applied to a camera's object pictures and its empty-plate pictures, so
the object/background comparison is unaffected by it.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import cv2
import numpy as np

PROFILE_FILE = "camera_profile.json"


# ----------------------------------------------------------------------------- blur measurement
def _edge_sigma(gray, p0, p1, n_samp=7, half=6.0):
    from scipy.optimize import least_squares
    from scipy.special import erf
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 6:
        return None
    t = d / L
    nrm = np.array([-t[1], t[0]])
    s = np.tile(np.arange(-half, half + 1e-6, 0.25), n_samp)
    cs = np.repeat([p0 + a * d for a in np.linspace(0.3, 0.7, n_samp)], len(s) // n_samp, axis=0)
    q = (cs + s[:, None] * nrm).astype(np.float32)
    v = cv2.remap(gray, q[:, 0].reshape(-1, 1), q[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
    lo, hi = np.percentile(v, 5), np.percentile(v, 95)
    if hi - lo < 40:
        return None
    sign = 1.0 if v[s > 2].mean() > v[s < -2].mean() else -1.0

    def f(x):
        return x[0] + x[1] * 0.5 * (1 + erf((s - x[2]) / (np.sqrt(2) * abs(x[3]) + 1e-6))) - v
    r = least_squares(f, [lo if sign > 0 else hi, sign * (hi - lo), 0.0, 1.0])
    if not r.success or abs(r.x[1]) < 30 or abs(r.x[2]) > 2 or not 0.2 < abs(r.x[3]) < 5:
        return None
    return float(abs(r.x[3]))


def board_sigma(gray, corners, pattern):
    """Median edge blur (px) of one chessboard picture."""
    cols, rows = int(pattern[0]), int(pattern[1])
    c = corners.reshape(rows, cols, 2).astype(np.float64)
    g = gray.astype(np.float32)
    out = []
    for r in range(rows):
        for k in range(cols - 1):
            out.append(_edge_sigma(g, c[r, k], c[r, k + 1]))
    for r in range(rows - 1):
        for k in range(cols):
            out.append(_edge_sigma(g, c[r, k], c[r + 1, k]))
    out = [x for x in out if x is not None]
    return float(np.median(out)) if len(out) >= 8 else None


def measure_blur(image_dir, pattern, use_sb=True, max_pairs=40, log=print):
    """Blur sigma (px, original pictures) of each camera from the calibration pictures."""
    from .imaging import detect_chessboard
    names = sorted(glob.glob(str(Path(image_dir) / "left_*.png")))
    if not names:
        return None
    step = max(1, len(names) // max_pairs)
    res = {"left": [], "right": []}
    for lp in names[::step]:
        for side in ("left", "right"):
            im = cv2.imread(lp.replace("left_", side + "_"), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            ok, c = detect_chessboard(im, tuple(pattern), use_sb)
            if not ok:
                continue
            s = board_sigma(im, c, pattern)
            if s is not None:
                res[side].append(s)
    if len(res["left"]) < 4 or len(res["right"]) < 4:
        return None
    out = {k: round(float(np.median(v)), 3) for k, v in res.items()}
    out["boards"] = [len(res["left"]), len(res["right"])]
    log(f"  camera blur (chessboard edges, ISO 12233 slanted edge): left {out['left']:.2f} px, "
        f"right {out['right']:.2f} px ({out['boards'][0]}/{out['boards'][1]} boards)")
    return out


def spectral_blur_difference(a, b, mask=None):
    """sigma_a^2 - sigma_b^2 (px^2) from the ratio of radially averaged power spectra of two
    pictures of the same scene at the same scale (rectified left / right)."""
    def spec(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
        g = g - cv2.GaussianBlur(g, (0, 0), 8)                 # remove slow shading
        h, w = g.shape
        win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        F = np.fft.fftshift(np.abs(np.fft.fft2(g * win)) ** 2)
        yy, xx = np.indices(F.shape)
        r = np.hypot((xx - w / 2) / w, (yy - h / 2) / h)       # cycles / px
        bins = np.linspace(0.04, 0.30, 14)
        idx = np.digitize(r.ravel(), bins)
        p = np.array([F.ravel()[idx == i].mean() for i in range(1, len(bins))])
        f = 0.5 * (bins[1:] + bins[:-1])
        return f, p
    f, pa = spec(a)
    _, pb = spec(b)
    y = np.log(pa / pb)
    x = (2 * np.pi * f) ** 2
    A = np.c_[x, np.ones_like(x)]
    k = np.linalg.lstsq(A, y, rcond=None)[0][0]
    return float(-k)            # log power ratio = -x * dsigma^2


# ----------------------------------------------------------------------------- deblur
def _gauss_otf(shape, sigma):
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    return np.exp(-2 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2)).astype(np.float32)


class Deblur:
    """Wiener deconvolution of a Gaussian blur of known sigma (px). nsr: noise-to-signal power
    ratio (regularisation); max_gain caps the amplification of any frequency."""

    def __init__(self, sigma, nsr=0.004, max_gain=4.0, pad=16):
        self.sigma, self.nsr, self.max_gain, self.pad = float(sigma), float(nsr), float(max_gain), int(pad)
        self._cache = {}

    def _filter(self, shape):
        if shape not in self._cache:
            H = _gauss_otf(shape, self.sigma)
            G = H / (H * H + self.nsr)
            self._cache[shape] = np.minimum(G, self.max_gain).astype(np.float32)
        return self._cache[shape]

    def __call__(self, img):
        if self.sigma < 0.15:
            return img
        p = self.pad
        src = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REFLECT_101).astype(np.float32)
        chans = [src] if src.ndim == 2 else cv2.split(src)
        G = self._filter(chans[0].shape)
        out = [np.fft.irfft2(np.fft.rfft2(c) * G, s=c.shape) for c in chans]
        res = out[0] if len(out) == 1 else cv2.merge(out)
        return np.clip(res[p:-p, p:-p] + 0.5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- colour
def colour_luts(src, ref, mask_src=None, mask_ref=None):
    """Per-channel tone curves mapping src's colours onto ref's (histogram specification)."""
    luts = []
    for ch in range(3):
        a = src[..., ch][mask_src] if mask_src is not None else src[..., ch].ravel()
        b = ref[..., ch][mask_ref] if mask_ref is not None else ref[..., ch].ravel()
        a, b = a[a > 3], b[b > 3]                               # no rectification border
        if len(a) < 1000 or len(b) < 1000:
            return None
        ha = np.cumsum(np.bincount(a, minlength=256)).astype(np.float64)
        hb = np.cumsum(np.bincount(b, minlength=256)).astype(np.float64)
        ha /= ha[-1]
        hb /= hb[-1]
        lut = np.interp(ha, hb, np.arange(256))
        # keep it smooth and monotone; never map far beyond the data
        lut = np.maximum.accumulate(cv2.GaussianBlur(lut.reshape(1, -1).astype(np.float32), (1, 9), 2).ravel())
        luts.append(np.clip(lut + 0.5, 0, 255).astype(np.uint8))
    return luts


def apply_luts(img, luts):
    if luts is None:
        return img
    return cv2.merge([cv2.LUT(img[..., c], luts[c]) for c in range(3)])


# ----------------------------------------------------------------------------- profile
def load_profile(calib_dir):
    f = Path(calib_dir) / PROFILE_FILE
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def save_profile(calib_dir, prof):
    (Path(calib_dir) / PROFILE_FILE).write_text(json.dumps(prof, indent=2))


class CameraMatcher:
    """Applies the per-camera processing to rectified pictures. Built once per scan."""

    def __init__(self, cfg_enh, profile, scale=(1.0, 1.0), log=print):
        self.cfg = cfg_enh
        self.deblur = [None, None]
        self.luts = None
        self.info = {}
        if not cfg_enh.get("enabled", True):
            return
        sig = None
        if profile and profile.get("blur"):
            b = profile["blur"]
            # rectification rescales the pictures: blur in rectified pixels
            sig = (b["left"] * scale[0], b["right"] * scale[1])
            self.info["blur_source"] = "calibration pictures"
        self.sig = sig
        self.log = log

    def set_blur_from_scan(self, Lr, Rr):
        """Fallback when the calibration has no pictures: spectral ratio on the rectified scan."""
        d = spectral_blur_difference(Lr, Rr)
        self.info["blur_source"] = "scan pictures (spectral ratio)"
        self.info["sigma2_difference"] = round(d, 3)
        base = 0.6
        sL = np.sqrt(max(0.0, base ** 2 + d)) if d > 0 else base
        sR = np.sqrt(max(0.0, base ** 2 - d)) if d < 0 else base
        self.sig = (float(sL), float(sR))

    def configure(self):
        if self.sig is None or not self.cfg.get("enabled", True):
            return
        sL, sR = self.sig
        extra = np.sqrt(max(0.0, abs(sL ** 2 - sR ** 2)))
        side = 0 if sL > sR else 1
        if extra < float(self.cfg.get("min_extra_sigma_px", 0.35)):
            self.info.update({"deblur": "not needed", "sigma_px": [round(sL, 2), round(sR, 2)]})
            return
        extra *= float(self.cfg.get("strength", 1.0))
        self.deblur[side] = Deblur(extra, float(self.cfg.get("nsr", 0.004)), float(self.cfg.get("max_gain", 4.0)))
        self.info.update({"deblur": ["left", "right"][side], "extra_sigma_px": round(float(extra), 3),
                          "sigma_px": [round(sL, 2), round(sR, 2)]})
        self.log(f"  camera matching: {['left', 'right'][side]} camera is softer (blur {sL:.2f} vs {sR:.2f} px, "
                 f"{self.info['blur_source']}) -> Wiener deblur of {extra:.2f} px")

    def set_colour(self, bgL, bgR):
        """White balance of BOTH cameras on the empty-plate background (von Kries diagonal gains):
        the wall / backdrop is the one thing both cameras see and that is known to be neutral, so
        after this a white object is white in both cameras and the texture has no colour seam.
        Brightness is brought to the same level too (the mean of the two cameras)."""
        if not self.cfg.get("colour", True):
            return
        meds = []
        for img in (bgL, bgR):
            v = img.reshape(-1, 3).astype(np.float32)
            v = v[(v.min(1) > 20) & (v.max(1) < 250)]           # no border, no clipped pixels
            if len(v) < 5000:
                return
            lum = v.mean(1)
            v = v[lum >= np.percentile(lum, 40)]                # the bright backdrop, not the plate
            meds.append(np.median(v, axis=0))
        target = float(np.mean([m.mean() for m in meds]))
        gains = [np.clip(target / np.maximum(m, 1.0), 0.6, 1.6) for m in meds]
        self.gains = gains
        self.luts = ([[np.clip(np.arange(256) * g[c] + 0.5, 0, 255).astype(np.uint8) for c in range(3)]
                      for g in gains], None)
        self.info["colour"] = {"white_balance_gains_bgr": [[round(float(x), 3) for x in g] for g in gains]}
        self.log("  camera matching: white balance on the backdrop, gains (B,G,R) left "
                 f"{'/'.join(f'{x:.2f}' for x in gains[0])}, right {'/'.join(f'{x:.2f}' for x in gains[1])}")

    def sharpen(self, img, side):
        d = self.deblur[side]
        return d(img) if d is not None else img

    @property
    def matching(self):
        """Full matching (sharpness AND colour) for outlines / stereo only when a sharpness difference
        was MEASURED on the calibration chessboards; otherwise the outlines get the untouched pictures
        (measured on scans of a rig without calibration pictures: white balance alone made a round cup
        0.08 mm less round) and the white balance is used for the colours only."""
        return any(d is not None for d in self.deblur)

    def __call__(self, img, side):
        """Pictures for outlines / stereo."""
        out = self.sharpen(img, side)
        if self.matching and self.luts is not None:
            out = apply_luts(out, self.luts[0][side])
        return out

    def colour(self, img, side):
        """Pictures for the colours / texture: always white-balanced (img comes from __call__)."""
        if self.luts is not None and not self.matching:
            return apply_luts(img, self.luts[0][side])
        return img
