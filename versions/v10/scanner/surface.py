"""Flat-face correction: stereo pulls the visual hull onto the real surface where needed.

Why: a visual hull built from N discrete views cannot see a flat face edge-on unless a view
happens to line up with it. Between two views the hull keeps a ridge in front of every flat
face - up to (face width / 2) * tan(180 deg / N): 3.5 mm on an 80 mm face with 36 views.
That ridge is what makes boxes look rounded/barrel-shaped. Silhouettes carry no information
about it; stereo (the face's texture) does.

How:
  * rim support (gate): for every hull vertex, count the cameras whose silhouette OUTLINE
    passes through it. On curved surfaces several neighbouring views graze every point - the
    hull is exact there and stereo would only add noise. On a flat-face ridge only 1-2 cameras
    support the hull surface: that is where stereo is allowed to move it.
  * the stereo points are searched in a CYLINDER along the vertex normal (a ball around the
    vertex would miss the real surface when the hull bulges further than the ball radius)
  * robust per-vertex estimate: median offset, accepted only when the points agree (MAD)
  * iterated (the ridge normals are tilted, so one step only goes part of the way) with the
    TOTAL motion capped: inward up to max_inward_mm, outward only max_outward_mm (hull = outer bound)
Measured on the digital-twin box (exact ground truth): mean error 2.07 -> 0.49 mm (ungated).
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np
import open3d as o3d

from .coherence import project_all

K_NEIGHBOURS = 48


def rim_support(V, mats, sils, eps_px=1.0):
    """Number of cameras whose silhouette outline passes within eps_px of each vertex."""
    sup = np.zeros(len(V), np.int16)
    h, w = sils[0].shape
    k3 = np.ones((3, 3), np.uint8)
    for M, s in zip(mats, sils):
        s8 = s.astype(np.uint8)
        edge = s8 - cv2.erode(s8, k3)
        dt = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)
        u, v, z = project_all(V, M)
        with np.errstate(invalid="ignore"):
            ui, vi = np.nan_to_num(np.round(u), nan=-1).astype(int), np.nan_to_num(np.round(v), nan=-1).astype(int)
        ok = (z > 1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        d = np.full(len(V), 1e3, np.float32)
        d[ok] = dt[vi[ok], ui[ok]]
        sup += d <= eps_px
    return sup


def support_gate(support, lo, hi):
    """1 = stereo decides (flat-face ridge), 0 = keep the hull (outline-supported), blend between."""
    return np.clip((float(hi) - support) / max(1e-6, float(hi) - float(lo)), 0.0, 1.0)


def _group_median(keys, vals, n):
    """Per-group median and count for integer keys (vectorised: one sort)."""
    order = np.lexsort((vals, keys))
    k, v = keys[order], vals[order]
    starts = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    counts = np.diff(np.r_[starts, len(k)])
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    med = 0.5 * (v[lo] + v[hi])
    out_med = np.zeros(n)
    out_cnt = np.zeros(n, int)
    out_med[k[starts]] = med
    out_cnt[k[starts]] = counts
    return out_med, out_cnt


def refine_surface(mesh, pts, gate=None, max_inward=4.0, max_outward=1.0, radius=3.0, min_points=12,
                   max_mad=1.0, iterations=3, smooth_mm=4.0, taubin=10, spread_iters=None, deadband=0.0):
    """Returns (mesh, n_vertices_supported_by_stereo). Fully vectorised."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    if len(pts) < 100:
        return mesh, 0
    tree = cKDTree(pts)
    mesh = o3d.geometry.TriangleMesh(mesh)
    V0 = np.asarray(mesh.vertices).copy()
    n = len(V0)
    g = np.ones(n) if gate is None else np.asarray(gate, float)
    F = np.asarray(mesh.triangles)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    Adj = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    Adj.sum_duplicates()
    Adj.data[:] = 1.0
    deg = np.asarray(Adj.sum(1)).ravel()
    # row-stochastic smoothing operator (self + neighbours); k steps ~ Gaussian of sigma ~ edge*sqrt(k/2)
    from scipy.sparse import diags, identity
    Wsm = diags(1.0 / (deg + 1.0)) @ (Adj + identity(n, format="csr"))
    edge = float(np.mean(np.linalg.norm(V0[e[:len(e) // 2, 0]] - V0[e[:len(e) // 2, 1]], axis=1))) if len(e) else 1.0
    k_smooth = int(np.clip(2.0 * (float(smooth_mm) / max(edge, 1e-3)) ** 2, 3, 600)) if spread_iters is None \
        else int(spread_iters)
    c = 0.5 * (max_inward - max_outward)
    R = float(np.sqrt(radius ** 2 + (0.5 * (max_inward + max_outward)) ** 2))
    if gate is not None:
        # the gate is smoothed like the correction: a flat face is a LARGE region of low rim support,
        # isolated low-support spots on curved surfaces (noise) fade out instead of moving alone
        # (controlled test: round cup 0.73 -> 0.36 mm out-of-round, box unchanged)
        gs = g.copy()
        for _ in range(k_smooth):
            gs = Wsm @ gs
        g = np.clip((gs - 0.35) / 0.3, 0.0, 1.0)
    supported = 0
    for _ in range(int(iterations)):
        mesh.compute_vertex_normals()
        V = np.asarray(mesh.vertices).copy()
        N = np.asarray(mesh.vertex_normals)
        active = np.nonzero(g > 0)[0]
        off = np.zeros(n)
        w = np.zeros(n)
        if len(active):
            # the K nearest stereo points around a centre shifted INTO the hull: a fixed-size,
            # fully vectorised neighbourhood (a radius query returns tens of millions of pairs)
            _, nb = tree.query(V[active] - N[active] * c, k=K_NEIGHBOURS, distance_upper_bound=R, workers=-1)
            valid = nb < len(pts)
            nbc = np.where(valid, nb, 0)
            D = pts[nbc] - V[active][:, None, :]
            d = np.einsum("nkj,nj->nk", D, N[active])
            lat = np.linalg.norm(D - d[..., None] * N[active][:, None, :], axis=2)
            valid &= (lat <= radius) & (d >= -max_inward) & (d <= max_outward)
            dd = np.where(valid, d, np.nan)
            cnt = valid.sum(1)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(dd, axis=1)
                mad = np.nanmedian(np.abs(dd - med[:, None]), axis=1) * 1.4826
            ok = (cnt >= min_points) & (mad <= max_mad)
            off[active[ok]], w[active[ok]] = med[ok], 1.0
        supported = int((w > 0).sum())
        # smooth the correction field over smooth_mm (normalised convolution: supported vertices
        # carry the data, unsupported ones are filled from them). Stereo errors follow the printed
        # texture and are a few mm wide - a per-vertex field would copy them onto the surface.
        num, den = off * w, w.copy()
        for _ in range(k_smooth):
            num, den = Wsm @ num, Wsm @ den
        off = np.where(den > 1e-6, num / np.maximum(den, 1e-12), 0.0)
        if deadband > 0:
            # corrections smaller than the stereo noise are not real (a convex surface the outlines
            # already define): ignore them, so round objects are not roughened
            off = np.sign(off) * np.maximum(np.abs(off) - deadband, 0.0)
        w = np.clip(den * 4.0, 0, 1)                     # confidence: fades out far from stereo support
        Vn = V + (off * np.clip(w, 0, 1) * g)[:, None] * N
        disp = Vn - V0                                   # cap the TOTAL motion w.r.t. the hull
        mag = np.linalg.norm(disp, axis=1)
        cap = np.where(np.sum(disp * N, 1) < 0, max_inward, max_outward)
        Vn = V0 + disp * np.minimum(1.0, cap / np.maximum(mag, 1e-9))[:, None]
        mesh.vertices = o3d.utility.Vector3dVector(Vn)
    if taubin:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=int(taubin))
    mesh.compute_vertex_normals()
    return mesh, supported
