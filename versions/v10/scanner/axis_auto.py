"""Automatic turntable-axis estimation - no calibration target, no user step.

Idea: the object (and the plate) rotate rigidly about one fixed axis. Between two
neighbouring views, texture features on the object move by exactly that rotation.

  1. SIFT features in each view, restricted to the object silhouette
     (the room and the projector light are static -> they are excluded)
  2. 3D position of every feature from the stereo depth map
  3. match view i <-> i+1, RANSAC a rigid motion from the 3D-3D matches
  4. every motion is a rotation about the axis: read the axis out of it (screw axis)
  5. robust median over all pairs, then a global least-squares fit that uses the
     EXACT motor angles and all inlier matches at once

The result is cached in data/calibration/auto_axis.json. The turntable does not
move relative to the cameras, so plain objects with no texture reuse the cache.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import rotation_about_axis, screw_axis


def detect_features(gray, mask, Z, matcher, n_features, gray_r=None, mask_r=None, contrast=0.04):
    """SIFT features of the object with a 3D position each (rectified-left frame, mm).

    Depth comes from two sources: the dense depth map at the keypoint (robust median of a 5x5
    window) and - for dark, shiny or blurry objects where the dense map has gaps - matching the
    keypoint itself in the right image (same rectified row, disparity inside the depth range,
    ratio test). Returns (X, uv, descriptors)."""
    sift = cv2.SIFT_create(nfeatures=int(n_features), contrastThreshold=float(contrast))
    m = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    kps, des = sift.detectAndCompute(gray, m)
    empty = (np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    if des is None:
        return empty
    uv = np.array([k.pt for k in kps], np.float32)
    zk = np.zeros(len(uv), np.float32)
    h, w = Z.shape
    for k, (u, v) in enumerate(uv):
        x, y = int(round(u)), int(round(v))
        win = Z[max(0, y - 2):min(h, y + 3), max(0, x - 2):min(w, x + 3)]
        win = win[win > 0]
        if len(win) >= 5 and win.max() - win.min() < 5.0:
            zk[k] = float(np.median(win))
    if gray_r is not None:
        mr = cv2.dilate((mask_r if mask_r is not None else mask).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
        kr, dr = sift.detectAndCompute(gray_r, mr)
        if dr is not None and len(kr) >= 2:
            uvr = np.array([k.pt for k in kr], np.float32)
            d_lo = float(matcher.min_d)
            d_hi = d_lo + float(matcher.num_d)
            bf = cv2.BFMatcher(cv2.NORM_L2)
            for mm in bf.knnMatch(des, dr, k=2):
                if len(mm) < 2 or mm[0].distance >= 0.8 * mm[1].distance:
                    continue
                a, b = mm[0].queryIdx, mm[0].trainIdx
                if abs(uv[a, 1] - uvr[b, 1]) > 1.5:            # rectified: same row
                    continue
                d = float(uv[a, 0] - uvr[b, 0])
                if not (d_lo <= d <= d_hi):
                    continue
                dd = d - matcher.c.d_offset
                if dd <= 0:
                    continue
                z = matcher.c.fB / dd
                zmin, zmax = matcher.rc.depth_range_mm
                if not (zmin <= z <= zmax):
                    continue
                if zk[a] == 0 or abs(zk[a] - z) > 5.0:          # dense depth missing / disagrees
                    zk[a] = z if zk[a] == 0 else 0.0            # disagreement: trust neither
    keep = np.nonzero(zk > 0)[0]
    if not len(keep):
        return empty
    X = matcher.backproject(uv[keep, 0], uv[keep, 1], zk[keep])
    return X, uv[keep], des[keep]


def _kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cb - R @ ca
    return T


def _kabsch_batch(A, B):
    """Batched Kabsch: A, B (K, n, 3) -> rotations (K, 3, 3), translations (K, 3)."""
    ca, cb = A.mean(1, keepdims=True), B.mean(1, keepdims=True)
    H = np.einsum("kni,knj->kij", A - ca, B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("kji,klj->kil", Vt, U)))
    D = np.zeros((len(A), 3, 3))
    D[:, 0, 0] = 1
    D[:, 1, 1] = 1
    D[:, 2, 2] = d
    R = np.einsum("kji,kjl,kml->kim", Vt, D, U)
    t = cb[:, 0] - np.einsum("kij,kj->ki", R, ca[:, 0])
    return R, t


def rigid_ransac(A, B, thr, iters=512, seed=0):
    """Vectorised RANSAC: all hypotheses are scored in one batch (fast, deterministic)."""
    n = len(A)
    if n < 3:
        return None, np.zeros(n, bool)
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((iters, n)), axis=1)[:, :3]
    R, t = _kabsch_batch(A[idx], B[idx])
    err = np.linalg.norm(np.einsum("kij,nj->kni", R, A) + t[:, None, :] - B[None], axis=2)
    counts = (err < thr).sum(1)
    best = err[int(np.argmax(counts))] < thr
    if best.sum() < 3:
        return None, best
    T = _kabsch(A[best], B[best])
    inl = np.linalg.norm(A @ T[:3, :3].T + T[:3, 3] - B, axis=1) < thr     # re-score with refit
    if inl.sum() >= best.sum():
        best = inl
        T = _kabsch(A[best], B[best])
    return T, best


def match_pair(fa, fb, ratio, min_px_motion):
    Xa, uva, da = fa
    Xb, uvb, db = fb
    if len(da) < 8 or len(db) < 8:
        return np.zeros((0, 3)), np.zeros((0, 3))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    good = []
    for m in bf.knnMatch(da, db, k=2):
        if len(m) == 2 and m[0].distance < ratio * m[1].distance:
            if np.linalg.norm(uva[m[0].queryIdx] - uvb[m[0].trainIdx]) > min_px_motion:
                good.append((m[0].queryIdx, m[0].trainIdx))
    if not good:
        return np.zeros((0, 3)), np.zeros((0, 3))
    g = np.array(good)
    return Xa[g[:, 0]], Xb[g[:, 1]]


def estimate_axis(views, ac):
    """views: list of dicts with 'angle' and 'feat' (X, uv, des). Returns (axis|None, pairs)."""
    n = len(views)
    rows, pairs, corr = [], [], []
    # pairs 1, 2, 3 views apart: wider rotations pin down the axis DIRECTION much better
    todo = [(i, (i + g) % n) for g in ac.pair_gaps for i in range(n) if n > 2 * g]
    for i, j in todo:
        step = (views[j]["angle"] - views[i]["angle"]) % 360.0
        if step > 180.0 or step < 1e-3:
            continue
        A, B = match_pair(views[i]["feat"], views[j]["feat"], float(ac.ratio), 0.5)
        info = {"i": views[i]["index"], "j": views[j]["index"], "commanded": step,
                "matches": len(A), "inliers": 0, "measured": None, "used": False}
        if len(A) >= int(ac.min_inliers):
            T, inl = rigid_ransac(A, B, float(ac.ransac_mm))
            if T is not None and inl.sum() >= int(ac.min_inliers):
                u, ang, p, slide = screw_axis(T)
                info.update(inliers=int(inl.sum()), measured=ang, slide=slide)
                rows.append([info, u, ang, p, slide, step])
                corr.append((A[inl], B[inl], step))
        pairs.append(info)
    if len(rows) < 3:
        return None, pairs
    ref = max(rows, key=lambda r: r[0]["inliers"])[1]
    good = []
    for r in rows:
        info, u, ang, p, slide, step = r
        if u @ ref < 0:
            u, ang = -u, -ang
        ratio = abs(ang) / max(step, 1e-6)
        if 0.6 < ratio < 1.4 and abs(slide) < float(ac.max_slide_mm):
            info["used"] = True
            good.append((u, ang, p, step))
    if len(good) < 3:
        return None, pairs
    U = np.array([g[0] for g in good])
    u = np.median(U, axis=0)
    u /= np.linalg.norm(u)
    P = np.array([g[2] - (g[2] @ u) * u for g in good])
    p = np.median(P, axis=0)
    sign = float(np.sign(np.median([g[1] / g[3] for g in good])))
    axis = {"u": u, "p": p, "sign": sign}
    if ac.global_refine:
        axis = _global_refine(axis, [c for c, r in zip(corr, rows) if r[0]["used"]], float(ac.ransac_mm))
    res = _residuals(axis, [c for c, r in zip(corr, rows) if r[0]["used"]])
    out = {"u": axis["u"].tolist(), "p": axis["p"].tolist(), "sign": axis["sign"],
           "pairs_used": len(good), "residual_rms_mm": float(np.sqrt(np.mean(res ** 2))),
           "angle_err_mean_deg": float(np.mean([abs(abs(g[1]) - g[3]) for g in good]))}
    return out, pairs


def _group(corr):
    """Matches grouped by view step (the motor steps repeat): [(step, A, B)]."""
    groups = {}
    for A, B, step in corr:
        g = groups.setdefault(round(float(step), 6), ([], []))
        g[0].append(A)
        g[1].append(B)
    return [(st, np.vstack(a), np.vstack(b)) for st, (a, b) in groups.items()]


def _residuals_g(axis, groups):
    out = []
    for step, A, B in groups:
        T = rotation_about_axis(axis["u"], axis["p"], axis["sign"] * step)
        out.append(np.linalg.norm(A @ T[:3, :3].T + T[:3, 3] - B, axis=1))
    return np.concatenate(out) if out else np.zeros(1)


def _residuals(axis, corr):
    """Distances after rotating every match by its view step (one rotation per distinct step)."""
    return _residuals_g(axis, _group(corr)) if corr else np.zeros(1)


def _global_refine(axis, corr, scale):
    """Least squares over axis direction (2 dof) + axis point (2 dof), exact motor angles."""
    try:
        from scipy.optimize import least_squares
    except ImportError:
        return axis
    u0, p0, s = axis["u"], axis["p"], axis["sign"]
    a = np.cross(u0, [1.0, 0, 0]) if abs(u0[0]) < 0.9 else np.cross(u0, [0, 1.0, 0])
    e1 = a / np.linalg.norm(a)
    e2 = np.cross(u0, e1)

    def unpack(x):
        u = u0 + x[0] * e1 + x[1] * e2
        u /= np.linalg.norm(u)
        return u, p0 + x[2] * e1 + x[3] * e2

    groups = _group(corr)

    def fun(x):
        u, p = unpack(x)
        return _residuals_g({"u": u, "p": p, "sign": s}, groups)

    r = least_squares(fun, np.zeros(4), loss="soft_l1", f_scale=scale / 2)
    u, p = unpack(r.x)
    p = p - (p @ u) * u
    return {"u": u, "p": p, "sign": s}


def poses_from_axis(views, axis):
    """pose_i maps view-i coordinates into the model frame (= frame of the first view)."""
    u, p, s = np.asarray(axis["u"]), np.asarray(axis["p"]), float(axis["sign"])
    a0 = views[0]["angle"]
    return [rotation_about_axis(u, p, -s * (v["angle"] - a0)) for v in views]
