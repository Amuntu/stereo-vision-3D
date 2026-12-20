"""Fast multi-view carving and silhouette coherence.

Silhouette coherence = how well the carved shape, projected back into every camera,
matches that camera's silhouette (mean IoU). It is the core quality measure of the
system: it validates the turntable axis, drives the axis fine-tuning and lets the
auto-setup pick segmentation parameters - with no training data and no guessing.
"""
from __future__ import annotations

import cv2
import numpy as np


def view_matrices(poses, matcher, sides=(0, 1)):
    """One 3x4 matrix per camera: model point (homogeneous) -> rectified pixel."""
    mats = []
    for T in poses:
        Ti = np.linalg.inv(T)
        for s in sides:
            P = matcher.P2 if s == 1 else matcher.P1
            mats.append(P @ Ti)
    return mats


def project_all(X, M):
    h = X @ M[:, :3].T + M[:, 3]
    z = h[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[:, 0] / z, h[:, 1] / z, z


def carve_shrinking(X, mats, masks, max_misses, min_seen=0):
    """Carve points X with cameras (mats[i], masks[i]). Points are dropped as soon as
    they exceed max_misses, so later cameras test fewer and fewer points.
    Returns indices of surviving points into X."""
    h, w = masks[0].shape
    alive = np.arange(len(X))
    miss = np.zeros(len(X), np.int16)
    seen = np.zeros(len(X), np.int16)
    for M, m in zip(mats, masks):
        if len(alive) == 0:
            break
        u, v, z = project_all(X[alive], M)
        ui = np.round(u).astype(np.int32)
        vi = np.round(v).astype(np.int32)
        inside = (z > 1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        hit = np.zeros(len(alive), bool)
        hit[inside] = m[vi[inside], ui[inside]]
        seen[alive] += inside
        miss[alive] += ~hit                      # outside the image = not confirmed = miss
        alive = alive[miss[alive] <= max_misses]
    if min_seen > 0:
        alive = alive[seen[alive] >= min_seen]
    return alive


def reproject_mask(Xs, M, shape, radius_px):
    h, w = shape
    u, v, z = project_all(Xs, M)
    ui = np.round(u).astype(np.int32)
    vi = np.round(v).astype(np.int32)
    ok = (z > 1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    m = np.zeros(shape, np.uint8)
    m[vi[ok], ui[ok]] = 1
    if radius_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))
        m = cv2.dilate(m, k)
    return m > 0


def coherence(X, mats, masks, voxel_mm, f_px, depth_mm, max_misses=2):
    """Carve, re-project, compare. Returns (mean IoU, per-camera IoU, surviving indices)."""
    alive = carve_shrinking(X, mats, masks, max_misses)
    if len(alive) == 0:
        return 0.0, np.zeros(len(masks)), alive
    r = max(1, int(np.ceil(f_px * voxel_mm / depth_mm / 2)))
    ious = []
    for M, m in zip(mats, masks):
        rp = reproject_mask(X[alive], M, m.shape, r)
        inter = np.logical_and(rp, m).sum()
        union = np.logical_or(rp, m).sum()
        ious.append(inter / union if union else 0.0)
    ious = np.array(ious)
    return float(ious.mean()), ious, alive
