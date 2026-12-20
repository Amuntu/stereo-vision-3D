"""Colours from the camera photos - occlusion-aware vertex colours and a baked texture atlas.

For every triangle (or vertex) the cameras that REALLY see it are found by ray casting against
the mesh itself (a camera looking at the torso behind an arm sees the arm, not the torso), then
the 3 best of them (most frontal, sharper camera preferred) are blended. Blending hides the
small exposure differences between views that a single-camera choice shows as patches.

Texture atlas: every triangle gets its own small right-angled patch (two triangles share a
square cell), sampled from the photos at texel resolution. The exported GLB/OBJ then carry the
full photo detail independently of the mesh resolution, and every viewer shows them (unlike
vertex colours, which many viewers and Blender ignore without a material set up).
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import open3d as o3d


def _cameras(views, poses, matcher, weights):
    """[(view, side, image, centre(model frame), T(model->view camera), weight, inside-distance map)]

    The inside-distance map (pixels to the object's outline, 0 outside) lets the colouring use
    only pixels that really show the object: the reconstructed surface is never exactly where the
    photo's outline is, and a pixel just outside it shows the WALL behind the object (the white
    streaks / white 'lid' of a naive projection)."""
    out = []
    for v, pose in zip(views, poses):
        T = np.linalg.inv(pose)
        for side, img in ((0, v["color"]), (1, v.get("color_r"))):
            if img is None:
                continue
            sil = v.get("sil", (None, None))[side] if v.get("sil") is not None else None
            dmap = None
            if sil is not None:
                dmap = cv2.distanceTransform(np.pad(sil.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
            c_local = np.zeros(3) if side == 0 else matcher.right_centre
            out.append((v, side, img, pose[:3, :3] @ c_local + pose[:3, 3], T, float(weights[side]), dmap))
    return out


def _visibility_scores(P, N, cams, mesh, matcher=None, eps_mm=1.0, min_cos=0.25, edge_px=(0.7, 3.0)):
    """Score (n_points x n_cams): cos^2(normal, view direction) * camera weight * outline margin,
    0 if occluded, seen at a grazing angle or projecting outside / onto the outline of the object."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    S = np.zeros((len(P), len(cams)), np.float32)
    lo, hi = edge_px
    for k, (_, side, img, C, T, w, dmap) in enumerate(cams):
        d = P - C
        dist = np.linalg.norm(d, axis=1)
        dirs = d / np.maximum(dist[:, None], 1e-9)
        cos = -np.sum(dirs * N, axis=1)                      # normal facing the camera
        cand = cos > min_cos
        if not cand.any():
            continue
        ci = np.nonzero(cand)[0]
        margin = np.ones(len(ci), np.float32)
        if dmap is not None and matcher is not None:
            Q = P[ci] @ T[:3, :3].T + T[:3, 3]
            u, v, z = matcher.project(Q, right=(side == 1))
            h, wd = dmap.shape
            ui = np.clip(np.round(u).astype(int), 0, wd - 1)
            vi = np.clip(np.round(v).astype(int), 0, h - 1)
            inside = (z > 0) & (u >= 0) & (u < wd) & (v >= 0) & (v < h)
            dd = np.where(inside, dmap[vi, ui], 0.0)
            margin = np.clip((dd - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
            keep = margin > 0
            ci, margin = ci[keep], margin[keep]
            if not len(ci):
                continue
        rays = np.hstack([np.broadcast_to(C, (len(ci), 3)), dirs[ci]]).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis = t >= dist[ci] - eps_mm                         # nothing in front of the point
        sc = np.zeros(len(P), np.float32)
        sc[ci[vis]] = (cos[ci[vis]] ** 2) * w * (0.25 + 0.75 * margin[vis])
        S[:, k] = sc
    return S


def _diffuse(F, n, col, known, iters=12):
    """Colour for surface no camera saw (a cup's opening seen edge-on, the underside): the
    object's typical (median) colour, blended smoothly into the seen colours at the border -
    no white 'lid' copied from a bright rim, no grey patches, no hard seams."""
    if known.all() or not known.any():
        return col
    import scipy.sparse as sp
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(2 * len(e), np.float32), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    c = col.astype(np.float32).copy()
    med = np.median(col[known], axis=0)
    c[~known] = 0.6 * med + 0.4 * med.mean()        # a little desaturated: reads as 'unseen', not as a print
    for _ in range(iters):                       # relax only the unseen part (seen colours stay)
        avg = (A @ c) / deg[:, None]
        c[~known] = avg[~known]
    return c

def _top_k(S, k=3):
    """Indices (n,k) of the best cameras and normalised blend weights (n,k)."""
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, axis=1) ** 2              # sharpen: the best camera dominates
    s = w.sum(1, keepdims=True)
    return idx, np.where(s > 0, w / np.maximum(s, 1e-12), 0.0), (s[:, 0] > 0)


def _sample(img, u, v):
    """Bilinear colour (RGB 0..1) at continuous pixel coordinates (cv2.remap: fast, uint8 in)."""
    h, w = img.shape[:2]
    mx = np.clip(np.nan_to_num(u, nan=0.0), 0, w - 1.001).astype(np.float32).reshape(-1, 1)
    my = np.clip(np.nan_to_num(v, nan=0.0), 0, h - 1.001).astype(np.float32).reshape(-1, 1)
    out = np.empty((0, 3), np.float32)
    for a in range(0, len(mx), 32000):                       # remap maps are limited to 32767 rows
        c = cv2.remap(img, mx[a:a + 32000], my[a:a + 32000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = np.vstack([out, c.reshape(-1, 3).astype(np.float32)])
    return out[:, ::-1] / 255.0                              # BGR -> RGB


def _blend(P, cam_idx, cam_w, cams, matcher):
    """Blended colour of points P (model frame) from their chosen cameras (grouped per camera:
    one projection per camera instead of one full scan of all points per camera)."""
    col = np.zeros((len(P), 3), np.float32)
    for j in range(cam_idx.shape[1]):
        good = np.nonzero(cam_w[:, j] > 0)[0]
        if not len(good):
            continue
        order = good[np.argsort(cam_idx[good, j], kind="stable")]
        ks = cam_idx[order, j]
        cuts = np.flatnonzero(np.diff(ks)) + 1
        for sel in np.split(order, cuts):
            _, side, img, _, T, _, _ = cams[int(cam_idx[sel[0], j])]
            Q = P[sel] @ T[:3, :3].T + T[:3, 3]
            u, v, z = matcher.project(Q, right=(side == 1))
            col[sel] += _sample(img, u, v) * cam_w[sel, j:j + 1]
    return col


def colour_vertices(mesh, views, poses, matcher, weights=(1.0, 1.0), k=3):
    """Occlusion-aware, blended vertex colours (in place)."""
    mesh.compute_vertex_normals()
    V = np.asarray(mesh.vertices)
    N = np.asarray(mesh.vertex_normals)
    cams = _cameras(views, poses, matcher, weights)
    S = _visibility_scores(V, N, cams, mesh, matcher)
    idx, w, seen = _top_k(S, k)
    col = _blend(V, idx, w, cams, matcher)
    col = _diffuse(np.asarray(mesh.triangles), len(V), col, seen) if seen.any() else np.full_like(col, 0.6)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(col, 0, 1))
    return mesh


def bake_texture(mesh, views, poses, matcher, weights=(1.0, 1.0), atlas=2048, max_cell=16, k=3, log=None):
    """Texture atlas for `mesh` (model frame). Returns (uv (n_tri, 3, 2) in 0..1 with v DOWN,
    image RGB uint8 (atlas x atlas))."""
    t0 = time.perf_counter()
    mesh.compute_triangle_normals()
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    NF = np.asarray(mesh.triangle_normals)
    n = len(F)
    cells = int(np.ceil(np.sqrt(np.ceil(n / 2))))
    s = int(np.clip(atlas // max(cells, 1), 3, max_cell))
    A = int(atlas if s * cells <= atlas else s * cells)
    cams = _cameras(views, poses, matcher, weights)
    cent = V[F].mean(1)
    S = _visibility_scores(cent, NF, cams, mesh, matcher)
    idx, w, seen = _top_k(S, k)
    vcol = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    # texel pattern of the two triangle halves of a cell (diagonal = 1 px gutter)
    ii, jj = np.meshgrid(np.arange(s), np.arange(s), indexing="xy")
    ii, jj = ii.ravel(), jj.ravel()
    L = float(s - 1)
    lo = ii + jj <= s - 2
    up = ii + jj >= s
    pat = {0: (ii[lo], jj[lo], (ii[lo] + 0.5) / L, (jj[lo] + 0.5) / L),
           1: (ii[up], jj[up], (s - ii[up] - 0.5) / L, (s - jj[up] - 0.5) / L)}
    img = np.zeros((A, A, 3), np.float32)
    filled = np.zeros((A, A), bool)
    uv = np.zeros((n, 3, 2), np.float64)
    tri = np.arange(n)
    cx = (tri // 2) % cells * s
    cy = (tri // 2) // cells * s
    half = tri % 2
    # UV corners (pixel coordinates) of every triangle
    uv[half == 0, 0] = np.c_[cx, cy][half == 0]
    uv[half == 0, 1] = np.c_[cx + L, cy][half == 0]
    uv[half == 0, 2] = np.c_[cx, cy + L][half == 0]
    uv[half == 1, 0] = np.c_[cx + s, cy + s][half == 1]
    uv[half == 1, 1] = np.c_[cx + 1, cy + s][half == 1]
    uv[half == 1, 2] = np.c_[cx + s, cy + 1][half == 1]
    chunk = max(1, 400_000 // max(1, len(pat[0][0])))
    for hv in (0, 1):
        pi, pj, b1, b2 = pat[hv]
        b0 = 1 - b1 - b2
        tris = np.nonzero(half == hv)[0]
        for a in range(0, len(tris), chunk):
            t = tris[a:a + chunk]
            P = (V[F[t, 0]][:, None] * b0[None, :, None] + V[F[t, 1]][:, None] * b1[None, :, None]
                 + V[F[t, 2]][:, None] * b2[None, :, None]).reshape(-1, 3)
            ci = np.repeat(idx[t], len(pi), axis=0)
            cw = np.repeat(w[t], len(pi), axis=0)
            col = _blend(P, ci, cw, cams, matcher)
            px = (cx[t][:, None] + pi[None]).ravel()
            py = (cy[t][:, None] + pj[None]).ravel()
            ok = np.repeat(seen[t], len(pi))
            if vcol is not None and (~ok).any():
                # triangles no camera saw: smooth colour from the (diffused) vertex colours
                vc = (vcol[F[t, 0]][:, None] * b0[None, :, None] + vcol[F[t, 1]][:, None] * b1[None, :, None]
                      + vcol[F[t, 2]][:, None] * b2[None, :, None]).reshape(-1, 3)
                col = np.where(ok[:, None], col, vc)
                ok = np.ones_like(ok)
            img[py[ok], px[ok]] = col[ok]
            filled[py[ok], px[ok]] = True
    # gutters / unseen texels: grow the colours outward so texture filtering never shows black seams
    if filled.any():
        fill_col = img[filled].mean(0)
        m = filled.astype(np.float32)
        for _ in range(4):
            num = cv2.blur(img * m[..., None], (3, 3))
            den = cv2.blur(m, (3, 3))
            grow = (den > 0) & (m == 0)
            img[grow] = num[grow] / den[grow][:, None]
            m[grow] = 1.0
        img[m == 0] = fill_col
    uv /= A
    if log:
        log(f"  texture: {A}x{A} atlas, {s}px cells, {n} triangles, {100 * seen.mean():.0f}% seen by a camera "
            f"({time.perf_counter() - t0:.1f} s)")
    return uv, (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def vertex_colours_from_texture(F, uv, image, n_vertices):
    """Average texture colour around every vertex (for PLY/3MF/STEP from the textured mesh)."""
    A = image.shape[0]
    inner = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])   # just inside each corner
    acc = np.zeros((n_vertices, 3))
    cnt = np.zeros(n_vertices)
    for c in range(3):
        p = np.einsum("j,njk->nk", inner[c], uv) * A
        x = np.clip(p[:, 0].astype(int), 0, A - 1)
        y = np.clip(p[:, 1].astype(int), 0, A - 1)
        np.add.at(acc, F[:, c], image[y, x] / 255.0)
        np.add.at(cnt, F[:, c], 1)
    return acc / np.maximum(cnt, 1)[:, None]
