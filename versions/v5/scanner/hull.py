"""Visual hull (silhouette carving), mesh extraction, stereo refinement, colouring.

Visual hull: a voxel belongs to the object only if it falls inside the object's
silhouette in every camera view (left AND right camera, all turntable angles).
It needs no surface texture at all, so plain/white parts of an object are
reconstructed as well as printed ones. Its only limit: concave regions that no
silhouette reveals (e.g. the inside of a cup) are closed over. Stereo depth then
pushes the surface inward where it sees the true surface.
"""
from __future__ import annotations

import numpy as np
import open3d as o3d


def axis_basis(u):
    u = np.asarray(u, float)
    a = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
    e1 = a / np.linalg.norm(a)
    return e1, np.cross(u, e1)


class Grid:
    """Regular voxel grid aligned with the turntable axis."""

    def __init__(self, p, u, a_rng, b_rng, t_rng, voxel):
        self.p, self.u = np.asarray(p, float), np.asarray(u, float)
        self.e1, self.e2 = axis_basis(self.u)
        self.voxel = float(voxel)
        self.a = np.arange(a_rng[0], a_rng[1] + 1e-9, voxel)
        self.b = np.arange(b_rng[0], b_rng[1] + 1e-9, voxel)
        self.t = np.arange(t_rng[0], t_rng[1] + 1e-9, voxel)
        self.shape = (len(self.a), len(self.b), len(self.t))

    def points(self):
        A, B, T = np.meshgrid(self.a, self.b, self.t, indexing="ij")
        return self.to_model(np.column_stack([A.ravel(), B.ravel(), T.ravel()]))

    def to_model(self, abt):
        return self.p + abt[:, :1] * self.e1 + abt[:, 1:2] * self.e2 + abt[:, 2:3] * self.u

    def to_abt(self, X):
        d = X - self.p
        return np.column_stack([d @ self.e1, d @ self.e2, d @ self.u])

    def occupied_box(self, occ, margin):
        idx = np.argwhere(occ.reshape(self.shape))
        if len(idx) == 0:
            return None
        lo, hi = idx.min(0), idx.max(0)
        return ((self.a[lo[0]] - margin, self.a[hi[0]] + margin),
                (self.b[lo[1]] - margin, self.b[hi[1]] + margin),
                (self.t[lo[2]] - margin, self.t[hi[2]] + margin))


def carve(X, cams, matcher, max_misses, min_seen_frac, chunk=400_000):
    """cams: list of (T_cam_from_model 4x4, silhouette mask, right_camera bool).
    Returns bool occupancy for the points X (model frame)."""
    h, w = cams[0][1].shape
    occ = np.zeros(len(X), bool)
    for s in range(0, len(X), chunk):
        P = X[s:s + chunk]
        miss = np.zeros(len(P), np.int16)
        seen = np.zeros(len(P), np.int16)
        for T, sil, right in cams:
            Q = P @ T[:3, :3].T + T[:3, 3]
            u, v, z = matcher.project(Q, right=right)
            ui = np.round(u).astype(np.int64)
            vi = np.round(v).astype(np.int64)
            inside = (z > 1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            hit = np.zeros(len(P), bool)
            hit[inside] = sil[vi[inside], ui[inside]]
            seen += inside
            miss += inside & ~hit
        occ[s:s + chunk] = (miss <= max_misses) & (seen >= min_seen_frac * len(cams))
    return occ


def hull_mesh(grid: Grid, occ, smooth_sigma):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    vol = occ.reshape(grid.shape).astype(np.float32)
    vol = np.pad(vol, 2)
    if smooth_sigma > 0:
        vol = gaussian_filter(vol, smooth_sigma)
    verts, faces, _, _ = marching_cubes(vol, 0.5, spacing=(grid.voxel,) * 3)
    abt = verts + np.array([grid.a[0], grid.b[0], grid.t[0]]) - 2 * grid.voxel
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(grid.to_model(abt)),
                                     o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    ids, counts, _ = mesh.cluster_connected_triangles()
    ids, counts = np.asarray(ids), np.asarray(counts)
    if len(counts):
        mesh.remove_triangles_by_mask(ids != counts.argmax())   # keep the main body
        mesh.remove_unreferenced_vertices()
    _orient_outward(mesh)
    return mesh


def _orient_outward(mesh):
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.vertex_normals)
    if np.mean(np.sum((v - v.mean(0)) * n, axis=1)) < 0:
        f = np.asarray(mesh.triangles)
        mesh.triangles = o3d.utility.Vector3iVector(f[:, ::-1].copy())
        mesh.compute_vertex_normals()


def refine_with_points(mesh, pts, rf):
    """Move hull vertices along their normals onto nearby stereo points.

    The hull is an OUTER bound of the object, so vertices may move inward a lot
    (max_inward_mm, recovers shallow concavities) but outward only a little."""
    from scipy.spatial import cKDTree
    if len(pts) < 100:
        return mesh, 0
    mesh.compute_vertex_normals()
    V = np.asarray(mesh.vertices).copy()
    N = np.asarray(mesh.vertex_normals)
    tree = cKDTree(pts)
    nbrs = tree.query_ball_point(V, r=float(rf.radius_mm), workers=-1)
    moved = 0
    off = np.zeros(len(V))
    for k, idx in enumerate(nbrs):
        if len(idx) >= int(rf.min_points):
            d = (pts[idx] - V[k]) @ N[k]
            off[k] = np.clip(np.median(d), -float(rf.max_inward_mm), float(rf.max_outward_mm))
            moved += 1
    # smooth the offset field over the mesh so single bad points cannot make spikes
    adj = o3d.geometry.TriangleMesh(mesh)
    adj.compute_adjacency_list()
    A = adj.adjacency_list
    for _ in range(int(rf.offset_smoothing_iters)):
        off = np.array([0.5 * off[i] + 0.5 * np.mean(off[list(A[i])]) if len(A[i]) else off[i]
                        for i in range(len(off))])
    mesh.vertices = o3d.utility.Vector3dVector(V + off[:, None] * N)
    if int(rf.taubin_iters) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=int(rf.taubin_iters))
    mesh.compute_vertex_normals()
    return mesh, moved


def colour_mesh(mesh, views, poses, matcher, weights=(1.0, 1.0)):
    """Colour each vertex from the camera (left or right, any view) that looks at it most
    directly; weights favour the sharper camera."""
    V = np.asarray(mesh.vertices)
    N = np.asarray(mesh.vertex_normals)
    best = np.full(len(V), -1.0)
    col = np.full((len(V), 3), 0.6)
    for v, pose in zip(views, poses):
        T = np.linalg.inv(pose)
        Q = V @ T[:3, :3].T + T[:3, 3]
        for side, img in ((0, v["color"]), (1, v.get("color_r"))):
            if img is None:
                continue
            h, w = img.shape[:2]
            c_local = np.zeros(3) if side == 0 else matcher.right_centre
            cam = pose[:3, :3] @ c_local + pose[:3, 3]          # camera centre in model frame
            dirs = cam - V
            cos = np.sum(dirs * N, axis=1) / (np.linalg.norm(dirs, axis=1) + 1e-9)
            score = cos * float(weights[side])
            u, vv, z = matcher.project(Q, right=(side == 1))
            ui, vi = np.round(u).astype(int), np.round(vv).astype(int)
            ok = (score > best) & (cos > 0.2) & (z > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            col[ok] = img[vi[ok], ui[ok]][:, ::-1] / 255.0
            best[ok] = score[ok]
    mesh.vertex_colors = o3d.utility.Vector3dVector(col)
    return mesh


def refine_axis_by_silhouettes(axis, views, matcher, X, rc_axis, sides, poses_fn):
    """Fine-tune the axis so that the carved shape agrees with ALL silhouettes.

    Feature matching gives the axis position well but its tilt only roughly (the
    features cover a small part of the object). Silhouettes are very sensitive to
    the tilt: with a wrong axis, the views disagree and carve the object away.
    We maximise a smooth 'surviving volume' score over axis tilt (2 dof) and
    position (2 dof); the motor angles stay exact."""
    import cv2
    from scipy.optimize import minimize
    u0, p0, s = np.asarray(axis["u"], float), np.asarray(axis["p"], float), float(axis["sign"])
    e1, e2 = axis_basis(u0)
    dist = [[cv2.distanceTransform((~v["sil"][k]).astype(np.uint8), cv2.DIST_L2, 3) for k in sides]
            for v in views]
    h, w = dist[0][0].shape
    sigma = float(rc_axis.silhouette_sigma_px)
    out_penalty = 3.0 * sigma

    def unpack(x):
        u = u0 + x[0] * e1 + x[1] * e2
        u /= np.linalg.norm(u)
        return u, p0 + x[2] * e1 + x[3] * e2

    def score(x):
        u, p = unpack(x)
        cost = np.zeros(len(X))
        for v, T, dm in zip(views, poses_fn(views, {"u": u, "p": p, "sign": s}), dist):
            Ti = np.linalg.inv(T)
            Q = X @ Ti[:3, :3].T + Ti[:3, 3]
            for k, side in enumerate(sides):
                uu, vv, z = matcher.project(Q, right=(side == 1))
                ui, vi = np.round(uu).astype(int), np.round(vv).astype(int)
                ok = (z > 1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
                cost[ok] += dm[k][vi[ok], ui[ok]]
                # outside the image = no evidence FOR the voxel: penalise it, otherwise
                # tilting the axis so that parts leave the image would look "better"
                cost[~ok] += out_penalty
        return -float(np.sum(np.exp(-cost / sigma)))

    x0 = np.zeros(4)
    st_dir, st_pos = np.radians(float(rc_axis.refine_step_deg)), float(rc_axis.refine_step_mm)
    simplex = np.vstack([x0, np.diag([st_dir, st_dir, st_pos, st_pos])])
    f0 = score(x0)
    res = minimize(score, x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-3 * abs(f0),
                            "maxiter": int(rc_axis.refine_max_iter)})
    u, p = unpack(res.x)
    p = p - (p @ u) * u
    tilt = float(np.degrees(np.arccos(np.clip(u @ u0, -1, 1))))
    shift = float(np.linalg.norm((p - p0) - ((p - p0) @ u) * u))
    out = dict(axis)
    accepted = tilt <= float(rc_axis.refine_max_tilt_deg) and shift <= float(rc_axis.refine_max_shift_mm)
    out.update(silhouette_gain_pct=float(100 * (res.fun - f0) / f0) if f0 else 0.0,
               tilt_change_deg=tilt, shift_mm=shift, silhouette_refine_accepted=bool(accepted))
    if accepted:
        out.update(u=u.tolist(), p=p.tolist())
    return out
