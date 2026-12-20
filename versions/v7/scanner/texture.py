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
    """[(view, side, image, centre(model frame), T(model->view camera), weight)]"""
    out = []
    for v, pose in zip(views, poses):
        T = np.linalg.inv(pose)
        for side, img in ((0, v["color"]), (1, v.get("color_r"))):
            if img is None:
                continue
            c_local = np.zeros(3) if side == 0 else matcher.right_centre
            out.append((v, side, img, pose[:3, :3] @ c_local + pose[:3, 3], T, float(weights[side])))
    return out


def _visibility_scores(P, N, cams, mesh, eps_mm=1.0, min_cos=0.15):
    """Score (n_points x n_cams): cos(normal, view direction) * camera weight, 0 if occluded."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    S = np.zeros((len(P), len(cams)), np.float32)
    for k, (_, _, _, C, _, w) in enumerate(cams):
        d = P - C
        dist = np.linalg.norm(d, axis=1)
        dirs = d / np.maximum(dist[:, None], 1e-9)
        cos = -np.sum(dirs * N, axis=1)                      # normal facing the camera
        cand = cos > min_cos
        if not cand.any():
            continue
        rays = np.hstack([np.broadcast_to(C, (int(cand.sum()), 3)), dirs[cand]]).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis = t >= dist[cand] - eps_mm                       # nothing in front of the point
        sc = np.zeros(len(P), np.float32)
        sc[np.nonzero(cand)[0][vis]] = (cos[cand][vis] ** 2) * w
        S[:, k] = sc
    return S


def _top_k(S, k=3):
    """Indices (n,k) of the best cameras and normalised blend weights (n,k)."""
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, axis=1) ** 2              # sharpen: the best camera dominates
    s = w.sum(1, keepdims=True)
    return idx, np.where(s > 0, w / np.maximum(s, 1e-12), 0.0), (s[:, 0] > 0)


def _sample(img, u, v):
    """Bilinear colour (RGB 0..1) at continuous pixel coordinates."""
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1.001)
    v = np.clip(v, 0, h - 1.001)
    x0, y0 = u.astype(np.int32), v.astype(np.int32)
    ax, ay = (u - x0)[:, None], (v - y0)[:, None]
    I = img.astype(np.float32)
    c = (I[y0, x0] * (1 - ax) + I[y0, x0 + 1] * ax) * (1 - ay) + (I[y0 + 1, x0] * (1 - ax) + I[y0 + 1, x0 + 1] * ax) * ay
    return c[:, ::-1] / 255.0                                # BGR -> RGB


def _blend(P, cam_idx, cam_w, cams, matcher):
    """Blended colour of points P (model frame) from their chosen cameras."""
    col = np.zeros((len(P), 3), np.float32)
    for j in range(cam_idx.shape[1]):
        for k in np.unique(cam_idx[:, j]):
            sel = np.nonzero((cam_idx[:, j] == k) & (cam_w[:, j] > 0))[0]
            if not len(sel):
                continue
            _, side, img, _, T, _ = cams[k]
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
    S = _visibility_scores(V, N, cams, mesh)
    idx, w, seen = _top_k(S, k)
    col = _blend(V, idx, w, cams, matcher)
    col[~seen] = col[seen].mean(0) if seen.any() else 0.6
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
    S = _visibility_scores(cent, NF, cams, mesh)
    idx, w, seen = _top_k(S, k)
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
