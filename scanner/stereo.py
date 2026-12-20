"""Rectification, SGBM disparity, disparity clean-up and back-projection.

All 3D coordinates are in the RECTIFIED LEFT camera frame (mm):
X right, Y down, Z forward, origin = left camera centre.
"""
from __future__ import annotations

import cv2
import numpy as np

from .calib_io import StereoCalib

_SGBM_MODES = {
    "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
    "HH": cv2.STEREO_SGBM_MODE_HH,
    "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "HH4": getattr(cv2, "STEREO_SGBM_MODE_HH4", cv2.STEREO_SGBM_MODE_HH),
}


class StereoMatcher:
    def __init__(self, calib: StereoCalib, rc):
        self.c = calib
        self.rc = rc
        self.maps = calib.rectify_maps()
        self.size = tuple(calib.rect_size)          # rectified image size (w, h)
        # rectified intrinsics: left (f, cx, cy), right principal point cx2
        self.f = float(calib.P1[0, 0])
        self.cx, self.cy = float(calib.P1[0, 2]), float(calib.P1[1, 2])
        self.P1, self.P2 = calib.P1.copy(), calib.P2.copy()
        zmin, zmax = rc.depth_range_mm
        d_hi = calib.fB / zmin + calib.d_offset           # disparity = f*B/Z + offset
        d_lo = calib.fB / zmax + calib.d_offset
        self.min_d = int(np.floor(d_lo))
        self.num_d = max(16, int(np.ceil((d_hi - self.min_d) / 16.0)) * 16)
        s = rc.sgbm
        bs = int(s.block_size)
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=self.min_d, numDisparities=self.num_d, blockSize=bs,
            P1=int(s.p1_factor) * bs * bs, P2=int(s.p2_factor) * bs * bs,
            disp12MaxDiff=-1, preFilterCap=int(s.pre_filter_cap),
            uniquenessRatio=int(s.uniqueness_ratio), speckleWindowSize=int(s.speckle_window),
            speckleRange=int(s.speckle_range), mode=_SGBM_MODES[s.mode.upper()])

    # ------------------------------------------------------------------ images
    def rectify_pair(self, L, R):
        (a, b), (c, d) = self.maps
        return cv2.remap(L, a, b, cv2.INTER_LINEAR), cv2.remap(R, c, d, cv2.INTER_LINEAR)

    def rectify_left(self, img):
        a, b = self.maps[0]
        return cv2.remap(img, a, b, cv2.INTER_LINEAR)

    # ------------------------------------------------------------------ matching
    def disparity(self, gl, gr, roi=None):
        """SGBM inside roi=(x0,y0,x1,y1) + left/right check. Returns full-size (disp, valid)."""
        h, w = gl.shape
        x0, y0, x1, y1 = roi if roi is not None else (0, 0, w, h)
        max_d = self.min_d + self.num_d
        cx0 = max(0, x0 - max_d)                      # right image needs this margin
        cx1 = min(w, x1 - min(self.min_d, 0))
        if cx1 - cx0 <= max_d + int(self.rc.sgbm.block_size):
            raise ValueError(f"disparity range {self.min_d}..{max_d}px is too wide for the image; "
                             "narrow reconstruction.depth_range_mm")
        L = np.ascontiguousarray(gl[y0:y1, cx0:cx1])
        R = np.ascontiguousarray(gr[y0:y1, cx0:cx1])
        raw = self.sgbm.compute(L, R)
        disp = raw.astype(np.float32) / 16.0
        valid = raw > (self.min_d - 1) * 16
        if self.rc.lr_check.enabled:
            dr = cv2.flip(self.sgbm.compute(cv2.flip(R, 1), cv2.flip(L, 1)), 1).astype(np.float32) / 16.0
            ys, xs = np.nonzero(valid)
            xr = np.round(xs - disp[ys, xs]).astype(int)
            ok = (xr >= 0) & (xr < dr.shape[1])
            ok[ok] = np.abs(disp[ys[ok], xs[ok]] - dr[ys[ok], xr[ok]]) <= float(self.rc.lr_check.max_diff_px)
            valid[ys[~ok], xs[~ok]] = False
        valid[:, : max(0, x0 - cx0)] = False
        valid[:, x1 - cx0:] = False
        D = np.zeros((h, w), np.float32)
        V = np.zeros((h, w), bool)
        D[y0:y1, cx0:cx1] = disp
        V[y0:y1, cx0:cx1] = valid
        return D, V

    def depth(self, disp, valid):
        Z = np.zeros_like(disp)
        dd = disp - self.c.d_offset
        ok = valid & (dd > 0)
        Z[ok] = self.c.fB / dd[ok]
        zmin, zmax = self.rc.depth_range_mm
        ok &= (Z >= zmin) & (Z <= zmax)
        Z[~ok] = 0
        return Z, ok

    def backproject(self, u, v, z):
        return np.column_stack([(u - self.cx) * z / self.f, (v - self.cy) * z / self.f, z])

    def project(self, X, right=False):
        """3D (N,3) rectified-left coords -> pixel (u, v) and depth, left or right camera."""
        P = self.P2 if right else self.P1
        h = np.column_stack([X, np.ones(len(X))]) @ P.T
        z = h[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return h[:, 0] / z, h[:, 1] / z, z

    @property
    def right_centre(self) -> np.ndarray:
        """Right camera centre in the rectified-left frame."""
        return np.array([-self.P2[0, 3] / self.P2[0, 0], 0.0, 0.0])


def clean_disparity(disp, valid, fc):
    """Remove the classic stereo noise sources while keeping real detail."""
    d = np.where(valid, disp, 0).astype(np.float32)
    k = int(fc.median_ksize)
    if k in (3, 5):                                    # median: denoise without smearing
        med = cv2.medianBlur(d, k)
        good = valid & (np.abs(med - d) < 1.0)
        d = np.where(good, med, d)
    r = int(fc.edge_radius_px)
    if r > 0 and fc.edge_jump_px > 0:                 # flying pixels at depth edges
        ker = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        hi = cv2.dilate(np.where(valid, d, -1e6).astype(np.float32), ker)
        lo = cv2.erode(np.where(valid, d, 1e6).astype(np.float32), ker)
        valid = valid & ((hi - lo) <= float(fc.edge_jump_px))
    e = int(fc.erode_px)
    if e > 0:                                          # shave unreliable borders
        valid = cv2.erode(valid.astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)) > 0
    a = int(fc.min_blob_px)
    if a > 0:                                          # drop small isolated islands
        n, lab, st, _ = cv2.connectedComponentsWithStats(valid.astype(np.uint8), 8)
        small = np.nonzero(st[:, cv2.CC_STAT_AREA] < a)[0]
        valid = valid & ~np.isin(lab, small[small > 0])
    return d, valid


def raw_roi_to_rectified(calib, matcher, roi):
    """ROI drawn on the RAW left image -> (left_box, right_box) in rectified images.
    The right box is the left one shifted by the possible disparities."""
    if not roi:
        return None
    x0, y0, x1, y1 = roi
    corners = np.array([[[x0, y0]], [[x1, y0]], [[x0, y1]], [[x1, y1]]], np.float32)
    r = cv2.undistortPoints(corners, calib.K1, calib.D1, R=calib.R1, P=calib.P1).reshape(-1, 2)
    lx0, ly0 = np.floor(r.min(0)).astype(int)
    lx1, ly1 = np.ceil(r.max(0)).astype(int)
    max_d = matcher.min_d + matcher.num_d
    return ((lx0, ly0, lx1, ly1), (lx0 - max_d, ly0, lx1 - matcher.min_d, ly1))
