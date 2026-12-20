"""Registration refinements on top of the feature-based axis.

1. Turntable bundle adjustment  (refine_turntable)
   The motor angle is only a good guess: belts slip, couplings twist, microsteps are uneven.
   All feature matches between views 1-4 steps apart are used at once to solve for the
   axis AND the true angle of every view. Residuals are PIXEL reprojection errors (stereo
   depth is the noisy part, image positions are precise); the motor angle is a weak prior,
   so views without texture still follow the motor.

2. Silhouette self-calibration  (self_calibrate)
   Small calibration errors between the two cameras make their silhouettes disagree;
   the hull then shaves edges and corners. The axis and a small correction of the right
   camera (rotation, translation, focal scale) are tuned so that the silhouettes of ALL
   cameras agree (mean IoU of re-projected hull vs silhouettes, Hernandez et al. style).
   IoU penalises missing AND extra area, so a camera cannot "win" by becoming useless.
   It is a property of the rig: cached next to the axis, tied to the calibration file.

3. Predicted axis  (predicted_axis)
   Before anything is known (first views of the very first scan), a plausible axis from the
   plate position and the camera geometry, so the live model can start immediately.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from .axis_auto import rigid_ransac
from .geometry import rotation_about_axis


# =============================================================================
#  helpers
# =============================================================================
def rodrigues_batch(u, ang_deg):
    a = np.radians(ang_deg)[:, None, None]
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def perp_basis(u):
    a = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
    e1 = a / np.linalg.norm(a)
    return e1, np.cross(u, e1)


def small_rigid(x):
    """4x4 from (rx, ry, rz in deg, tx, ty, tz in mm)."""
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.radians(x[:3])).as_matrix()
    T[:3, 3] = x[3:6]
    return T


def corrected_P2(P2, corr):
    """Right projection matrix with a self-calibration correction applied."""
    if corr is None:
        return P2
    c = np.asarray(corr, float)
    K = P2[:, :3].copy()
    K[0, 0] *= 1 + c[6]
    K[1, 1] *= 1 + c[6]
    return np.c_[K, P2[:, 3:]] @ small_rigid(c[:6])


def calib_fingerprint(calib_dir: Path) -> str:
    f = Path(calib_dir) / "stereo_calib.yaml"
    if not f.exists():
        return ""
    return hashlib.sha1(f.read_bytes()).hexdigest()[:16]


# =============================================================================
#  1. turntable bundle adjustment
# =============================================================================
def collect_matches(feats, gaps=(1, 2, 3, 4), ratio=0.75, ransac_mm=2.5, min_inliers=10):
    """feats: list of (X, uv, des) per view. -> list of (i, j, Xa, Xb, uva, uvb) inlier matches."""
    n = len(feats)
    out = []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for g in gaps:
        if n <= 2 * g:
            continue
        for i in range(n):
            j = (i + g) % n
            Xa, uva, da = feats[i]
            Xb, uvb, db = feats[j]
            if len(da) < 8 or len(db) < 8:
                continue
            mm = [m[0] for m in bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < ratio * m[1].distance]
            if len(mm) < min_inliers:
                continue
            ia = np.array([m.queryIdx for m in mm])
            ib = np.array([m.trainIdx for m in mm])
            T, inl = rigid_ransac(Xa[ia], Xb[ib], ransac_mm)
            if T is None or inl.sum() < min_inliers:
                continue
            out.append((i, j, Xa[ia[inl]], Xb[ib[inl]], uva[ia[inl]], uvb[ib[inl]]))
    return out


def refine_turntable(angles, axis, P1, matches, prior_deg=2.0, scale_px=1.5, max_corr_deg=4.0, log=print):
    """Joint least squares: axis (4 dof) + per-view angles (view 0 fixed).
    Returns (axis, angles, info) - the input is returned unchanged if the result is not credible."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    t0 = time.perf_counter()
    n = len(angles)
    cmd = np.asarray(angles, float)
    info = {"applied": False}
    if len(matches) < max(4, n // 3):
        info["reason"] = "too few matched view pairs"
        return axis, cmd, info
    u0, p0, s = np.asarray(axis["u"], float), np.asarray(axis["p"], float), float(axis["sign"])
    e1, e2 = perp_basis(u0)
    K = P1[:, :3]
    I = np.concatenate([np.full(len(m[2]), m[0]) for m in matches])
    J = np.concatenate([np.full(len(m[2]), m[1]) for m in matches])
    A = np.vstack([m[2] for m in matches])
    B = np.vstack([m[3] for m in matches])
    ua = np.vstack([m[4] for m in matches])
    ub = np.vstack([m[5] for m in matches])
    # outliers first: matches that are far off at the start (wrong depth, mismatches) would drag
    # the angles around to reduce their huge residuals - drop them before optimising
    def _rep(u, p, th):
        d = ((th[J] - th[I] + 180) % 360) - 180
        R = rodrigues_batch(u, s * d)
        hb = (np.einsum("nij,nj->ni", R, A - p) + p) @ K.T
        ha = (np.einsum("nji,nj->ni", R, B - p) + p) @ K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            eb = np.linalg.norm(hb[:, :2] / hb[:, 2:3] - ub, axis=1)
            ea = np.linalg.norm(ha[:, :2] / ha[:, 2:3] - ua, axis=1)
        return np.nan_to_num(np.maximum(ea, eb), nan=1e9)
    e_init = _rep(u0, p0, cmd)
    good = e_init < max(4.0, 6.0 * float(np.median(e_init)))
    I, J, A, B, ua, ub = I[good], J[good], A[good], B[good], ua[good], ub[good]
    if len(A) > 40000:                                   # plenty: subsample for speed
        k = np.random.default_rng(0).choice(len(A), 40000, replace=False)
        I, J, A, B, ua, ub = I[k], J[k], A[k], B[k], ua[k], ub[k]
    m = len(A)
    if m < 50:
        info["reason"] = "too few consistent matches"
        return axis, cmd, info
    # views with little image evidence stay close to the motor angle (stronger prior)
    support = np.bincount(I, minlength=n) + np.bincount(J, minlength=n)
    prior_w = 1.0 + 300.0 / (support[1:] + 10.0)
    seen = np.zeros(n, bool)
    seen[I] = True
    seen[J] = True

    def unpack(x):
        u = u0 + x[0] * e1 + x[1] * e2
        u /= np.linalg.norm(u)
        th = cmd.copy()
        th[1:] += x[4:]
        return u, p0 + x[2] * e1 + x[3] * e2, th

    def proj(X):
        h = X @ K.T
        return h[:, :2] / h[:, 2:3]

    def fun(x):
        u, p, th = unpack(x)
        d = ((th[J] - th[I] + 180) % 360) - 180
        R = rodrigues_batch(u, s * d)
        Bp = np.einsum("nij,nj->ni", R, A - p) + p
        Ap = np.einsum("nji,nj->ni", R, B - p) + p
        r = np.hstack([proj(Bp) - ub, proj(Ap) - ua]).ravel()
        return np.concatenate([r, (th[1:] - cmd[1:]) / prior_deg * scale_px * prior_w])

    S = lil_matrix((4 * m + n - 1, 4 + n - 1), dtype=int)
    S[:, :4] = 1
    rows = np.arange(m)
    for idx in (I, J):
        sel = idx > 0
        for c in range(4):
            S[rows[sel] * 4 + c, 4 + idx[sel] - 1] = 1
    for k in range(n - 1):
        S[4 * m + k, 4 + k] = 1
    r0 = fun(np.zeros(4 + n - 1))
    res = least_squares(fun, np.zeros(4 + n - 1), loss="soft_l1", f_scale=scale_px, jac_sparsity=S,
                        x_scale="jac", max_nfev=200)
    u, p, th = unpack(res.x)
    p = p - (p @ u) * u
    e0 = np.median(np.hypot(*r0[:4 * m].reshape(-1, 2).T))
    e1_ = np.median(np.hypot(*res.fun[:4 * m].reshape(-1, 2).T))
    corr = th - cmd
    info = {"applied": True, "matches": int(m), "pairs": len(matches), "reproj_px_before": round(float(e0), 3),
            "reproj_px_after": round(float(e1_), 3), "angle_corr_mean_deg": round(float(np.mean(np.abs(corr))), 3),
            "angle_corr_max_deg": round(float(np.max(np.abs(corr))), 3), "seconds": round(time.perf_counter() - t0, 2)}
    if e1_ > e0 * 1.02 or np.max(np.abs(corr)) > max_corr_deg:
        info.update(applied=False, reason="result not credible (kept the motor angles)")
        log(f"  turntable bundle adjustment rejected ({info['reason']})")
        return axis, cmd, info
    th[~seen] = cmd[~seen] + np.interp(np.nonzero(~seen)[0], np.nonzero(seen)[0], corr[seen]) if seen.any() else cmd[~seen]
    out = dict(axis)
    out.update(u=u.tolist(), p=p.tolist())
    log(f"  turntable bundle adjustment: {m} matches, reprojection {e0:.2f} -> {e1_:.2f} px, "
        f"view angles corrected by {info['angle_corr_mean_deg']:.2f} deg mean / {info['angle_corr_max_deg']:.2f} max "
        f"({info['seconds']:.1f} s)")
    return out, th, info


# =============================================================================
#  2. silhouette self-calibration
# =============================================================================
class _Coherence:
    """Fast mean IoU of the re-projected hull vs the silhouettes, half resolution."""

    def __init__(self, sils, X, ds=2):
        self.ds = ds
        self.sils = [cv2.resize(s.astype(np.uint8), None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA) > 0
                     for s in sils]
        self.h, self.w = self.sils[0].shape
        self.Xh = np.c_[X, np.ones(len(X))]
        self.k = np.ones((3, 3), np.uint8)
        self.area = np.array([s.sum() for s in self.sils], float)

    def __call__(self, mats):
        n = len(self.Xh)
        miss = np.zeros(n, np.int16)
        pix = []
        for M, s in zip(mats, self.sils):
            hp = self.Xh @ M.T
            z = hp[:, 2]
            okz = z > 1
            u = np.full(len(z), -1, np.int32)
            v = np.full(len(z), -1, np.int32)
            u[okz] = (hp[okz, 0] / z[okz] / self.ds).astype(np.int32)
            v[okz] = (hp[okz, 1] / z[okz] / self.ds).astype(np.int32)
            ok = okz & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
            hit = np.zeros(n, bool)
            hit[ok] = s[v[ok], u[ok]]
            miss += ~hit
            pix.append((u, v, ok))
        alive = miss == 0
        ious = []
        for (u, v, ok), s, a in zip(pix, self.sils, self.area):
            sel = ok & alive
            m = np.zeros((self.h, self.w), np.uint8)
            m[v[sel], u[sel]] = 1
            m = cv2.dilate(m, self.k) > 0
            inter = (m & s).sum()
            ious.append(inter / max(1.0, a + m.sum() - inter))
        return np.array(ious)


def self_calibrate(views, sil_of, angles, axis, P1, P2, candidates, n_views=12, max_evals=500, log=print):
    """Tune axis (4) + right-camera correction (7) for silhouette agreement.
    candidates: (n,3) points of a generous hull. Returns (axis, correction|None, info)."""
    from scipy.optimize import minimize
    t0 = time.perf_counter()
    n = len(views)
    sel = sorted(set(np.linspace(0, n - 1, min(n, n_views)).round().astype(int).tolist()))
    sils = [sil_of(views[i], s) for i in sel for s in (0, 1)]
    C = _Coherence(sils, candidates)
    u0, p0, sgn = np.asarray(axis["u"], float), np.asarray(axis["p"], float), float(axis["sign"])
    e1, e2 = perp_basis(u0)

    def unpack(x):
        u = u0 + np.radians(x[0]) * e1 + np.radians(x[1]) * e2
        u /= np.linalg.norm(u)
        return u, p0 + x[2] * e1 + x[3] * e2, np.r_[x[4:10], x[10] * 0.01]

    def mats(x):
        u, p, corr = unpack(x)
        P2c = corrected_P2(P2, corr)
        out = []
        for i in sel:
            Ti = np.linalg.inv(rotation_about_axis(u, p, -sgn * (angles[i] - angles[0])))
            out += [P1 @ Ti, P2c @ Ti]
        return out

    f = lambda x: -float(C(mats(x)).mean())
    i0 = C(mats(np.zeros(11)))
    res = minimize(f, np.zeros(11), method="Powell", options={"xtol": 1e-2, "ftol": 1e-5, "maxfev": int(max_evals)})
    u, p, corr = unpack(res.x)
    i1 = C(mats(res.x))
    gain = float(i1.mean() - i0.mean())
    info = {"iou_before": round(float(i0.mean()), 4), "iou_after": round(float(i1.mean()), 4),
            "iou_left": round(float(i1[0::2].mean()), 4), "iou_right": round(float(i1[1::2].mean()), 4),
            "correction": [round(float(c), 4) for c in corr], "evals": int(res.nfev),
            "seconds": round(time.perf_counter() - t0, 1)}
    sane = (np.all(np.abs(corr[:3]) < 1.5) and np.all(np.abs(corr[3:6]) < 8.0) and abs(corr[6]) < 0.03
            and np.degrees(np.arccos(np.clip(u @ u0, -1, 1))) < 3.0)
    info["applied"] = bool(gain > 0.003 and sane)
    log(f"  silhouette self-calibration: agreement {info['iou_before']:.3f} -> {info['iou_after']:.3f} "
        f"({'applied' if info['applied'] else 'not needed' if sane else 'rejected'}, {info['seconds']:.1f} s)")
    if not info["applied"]:
        return axis, None, info
    out = dict(axis)
    p = p - (p @ u) * u
    out.update(u=u.tolist(), p=p.tolist())
    return out, corr.tolist(), info


# =============================================================================
#  3. predicted axis (live mode before anything is known)
# =============================================================================
def predicted_axis(calib, matcher, plate_px, depth_mm):
    """Vertical axis (rectified camera 'up') through the plate centre at the expected depth."""
    if plate_px:
        uv = cv2.undistortPoints(np.array([[plate_px]], np.float32), calib.K1, calib.D1,
                                 R=calib.R1, P=calib.P1).reshape(2)
    else:
        uv = np.array([matcher.cx, matcher.cy + 0.25 * matcher.cy])
    d = np.array([(uv[0] - matcher.cx) / matcher.f, (uv[1] - matcher.cy) / matcher.f, 1.0])
    base = d / d[2] * float(depth_mm)
    u = np.array([0.0, -1.0, 0.0])                       # 'up' in the camera frame (image y points down)
    p = base - (base @ u) * u
    return {"u": u.tolist(), "p": p.tolist(), "sign": 1.0, "predicted": True}


# =============================================================================
#  4. axis from silhouettes alone (objects without texture)
# =============================================================================
def silhouette_axis(sils, angles, P1, P2, plate_px_rect, depth_range, radius_mm, height_mm,
                    voxel=6.0, n_views=12, plate_known=True, log=print):
    """Find the turntable axis from silhouette coherence only (no features needed).
    The axis stands on the plate: its foot B lies on the camera ray through the plate centre
    (rectified pixel plate_px_rect) at unknown depth d; its direction is the camera 'up' tilted by
    (pitch, roll). Grid search over (d, pitch, turning direction), then Powell refinement of
    (d, pitch, roll, foot offset). Score: mean IoU of re-projected hull vs silhouettes.
    sils: list of (left, right) masks; angles: degrees. Returns (axis | None, info)."""
    t0 = time.perf_counter()
    n = len(sils)
    sel = sorted(set(np.linspace(0, n - 1, min(n, n_views)).round().astype(int).tolist()))
    ds = 2
    S = [[cv2.resize(sils[i][s].astype(np.uint8), None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA) > 0
          for s in (0, 1)] for i in sel]
    h, w = S[0][0].shape
    area = np.array([[m.sum() for m in pair] for pair in S], float)
    f, cx, cy = P1[0, 0], P1[0, 2], P1[1, 2]
    ray = np.array([(plate_px_rect[0] - cx) / f, (plate_px_rect[1] - cy) / f, 1.0])
    ray /= ray[2]
    # local grid (a, b, t) of the cylinder around the axis
    r = np.arange(-radius_mm, radius_mm + 1e-6, voxel)
    tt = np.arange(0, height_mm + 1e-6, voxel)
    A, Bg, T = np.meshgrid(r, r, tt, indexing="ij")
    keep = A ** 2 + Bg ** 2 <= radius_mm ** 2
    loc = np.stack([A[keep], Bg[keep], T[keep]], 1)
    k = np.ones((3, 3), np.uint8)
    foot_px = int(np.ceil(voxel * f / (float(np.mean(depth_range)) * ds) / 2.0))   # voxel footprint
    ang = np.asarray(angles, float)

    def axis_of(x):
        d, pitch, roll, ox, oy = x
        u = np.array([0.0, -1.0, 0.0])
        cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
        cr, sr = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        u = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ u          # pitch about camera x
        u = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ u          # roll about camera z
        foot = ray * d + np.array([ox, 0.0, oy])
        return u / np.linalg.norm(u), foot

    def score(x, sgn):
        u, foot = axis_of(x)
        e1, e2 = perp_basis(u)
        X = foot + loc[:, :1] * e1 + loc[:, 1:2] * e2 + loc[:, 2:3] * u
        Xh = np.c_[X, np.ones(len(X))]
        alive = np.ones(len(X), bool)
        pix = []
        for vi, i in enumerate(sel):
            Ti = np.linalg.inv(rotation_about_axis(u, foot, -sgn * (ang[i] - ang[sel[0]])))
            for s, P in ((0, P1), (1, P2)):
                hp = Xh @ (P @ Ti).T
                z = hp[:, 2]
                okz = z > 1
                uu = np.full(len(z), -1, np.int32)
                vv = np.full(len(z), -1, np.int32)
                uu[okz] = (hp[okz, 0] / z[okz] / ds).astype(np.int32)
                vv[okz] = (hp[okz, 1] / z[okz] / ds).astype(np.int32)
                ok = okz & (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                hit = np.ones(len(X), bool)                  # outside the picture: unknown
                hit[ok] = S[vi][s][vv[ok], uu[ok]]
                alive &= hit
                pix.append((vi, s, uu, vv, ok))
        if alive.sum() < 30:
            return 0.0
        ious = []
        for vi, s, uu, vv, ok in pix:
            m = np.zeros((h, w), np.uint8)
            sl = ok & alive
            m[vv[sl], uu[sl]] = 1
            m = cv2.dilate(m, k, iterations=foot_px) > 0
            inter = (m & S[vi][s]).sum()
            ious.append(inter / max(1.0, area[vi, s] + m.sum() - inter))
        return float(np.mean(ious))

    lo, hi = float(depth_range[0]), float(depth_range[1])
    best = (-1, None, 1.0)
    offsets = [(0.0, 0.0)] if plate_known else [(ox, oz) for ox in (-60, 0, 60) for oz in (-60, 0, 60)]
    for sgn in (1.0, -1.0):
        for d in np.linspace(lo, hi, 11):
            for pitch in np.arange(-40, 41, 8):
                for ox, oz in offsets:
                    sc = score([d, pitch, 0.0, ox, oz], sgn)
                    if sc > best[0]:
                        best = (sc, [d, pitch, 0.0, ox, oz], sgn)
    if best[1] is None or best[0] < 0.3:
        log(f"  silhouette axis search: no consistent axis found (best agreement {best[0]:.2f})")
        return None, {"applied": False, "iou": best[0]}
    sgn = best[2]
    # pattern search (robust on this quantised objective, unlike gradient/Powell methods):
    # try +-step on every parameter, keep improvements, halve the steps when nothing helps
    x, iou = list(best[1]), best[0]
    steps = [(hi - lo) / 20.0, 4.0, 4.0, 12.0, 12.0]
    for _ in range(5):
        improved = True
        while improved:
            improved = False
            for i in range(5):
                for sign_ in (1, -1):
                    xt = list(x)
                    xt[i] += sign_ * steps[i]
                    sc = score(xt, sgn)
                    if sc > iou + 1e-4:
                        x, iou, improved = xt, sc, True
        steps = [st / 2 for st in steps]
    u, foot = axis_of(x)
    p = foot - (foot @ u) * u
    info = {"applied": True, "iou": round(float(iou), 4), "depth_mm": round(float(x[0]), 1),
            "tilt_deg": round(float(x[1]), 2), "roll_deg": round(float(x[2]), 2), "sign": sgn,
            "seconds": round(time.perf_counter() - t0, 1)}
    log(f"  silhouette axis search: agreement {iou:.3f}, plate at {x[0]:.0f} mm, axis tilted {x[1]:.1f} deg "
        f"({info['seconds']:.1f} s)")
    return {"u": u.tolist(), "p": p.tolist(), "sign": sgn, "residual_rms_mm": float("nan"),
            "pairs_used": 0, "source_method": "silhouettes"}, info
