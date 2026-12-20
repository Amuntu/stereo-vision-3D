"""Reconstruction engine - one implementation for batch AND real-time use.

    eng = ScanEngine(cfg, session_folder)
    for each new view:  eng.add_view(view_meta)      # ~0.1 s: silhouettes + incremental carving
                        eng.live_mesh()              # current 3D model for display
    eng.finalize()                                   # full-quality model, saved to disk

Speed comes from:
  * the turntable axis is a property of the RIG: it is cached (auto_axis.json),
    validated per scan in a fraction of a second, re-estimated only when needed
  * coarse-to-fine, shrinking voxel carving: a voxel is tested only while alive
  * stereo + features are computed lazily, only when something needs them
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

from .axis_auto import detect_features, estimate_axis, poses_from_axis
from .calib_io import load_stereo
from .coherence import carve_shrinking, coherence, project_all, view_matrices
from .config import path_of
from .geometry import rotation_about_axis
from .hull import axis_basis, colour_mesh, refine_with_points
from .imaging import colorize_disparity, fuse_frames, imread, imwrite, preprocess_for_matching
from .silhouette import SilhouetteExtractor, bbox
from .stereo import StereoMatcher, clean_disparity, raw_roi_to_rectified

AUTO_AXIS_FILE = "auto_axis.json"
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)


# =============================================================================
#  small helpers
# =============================================================================
def load_pair(folder: Path, cfg=None, refuse=None):
    """(left, right, white_left_or_None) of a view / background folder."""
    folder = Path(folder)
    if refuse and (folder / "raw").exists():
        tf = cfg.scan.get("trimmed_fraction", 0.2)
        L = fuse_frames([imread(p) for p in sorted((folder / "raw").glob("left_*"))], refuse, tf)
        R = fuse_frames([imread(p) for p in sorted((folder / "raw").glob("right_*"))], refuse, tf)
    else:
        L, R = imread(next(folder.glob("left.*"))), imread(next(folder.glob("right.*")))
    wl = list(folder.glob("left_white.*"))
    return L, R, (imread(wl[0]) if wl else None)


def morph(mask, px, op):
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return op(mask.astype(np.uint8), k) > 0


def sharpness(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    m = morph(mask, 3, cv2.erode)
    return float(lap[m].var()) if m.sum() > 50 else 0.0


def up_sign(u) -> float:
    """+1 if the axis direction u points 'up' (camera Y is down)."""
    return -1.0 if np.asarray(u)[1] > 0 else 1.0


def object_frame(axis, base_point):
    """4x4 model -> upright object frame: Z up the axis, X towards the cameras,
    origin at base_point (on the axis, at the object's base)."""
    u, p = np.asarray(axis["u"], float), np.asarray(axis["p"], float)
    z = u * up_sign(u)
    x = -p - (-p @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ base_point
    return M


class Level:
    """A set of voxels on a regular grid in the turntable-axis frame (a, b, t)."""

    def __init__(self, p, u, voxel, idx, origin):
        self.p, self.u = np.asarray(p, float), np.asarray(u, float)
        self.e1, self.e2 = axis_basis(self.u)
        self.voxel = float(voxel)
        self.idx = idx.astype(np.int32)           # (n, 3) integer cell coords
        self.origin = np.asarray(origin, float)   # abt of cell (0,0,0)
        self.alive = np.arange(len(idx))
        self.miss = np.zeros(len(idx), np.int16)
        self.seen = np.zeros(len(idx), np.int16)
        self._X = None

    @classmethod
    def cylinder(cls, p, u, voxel, radius, t0, t1):
        n = int(np.ceil(radius / voxel))
        a = np.arange(-n, n + 1)
        t = np.arange(int(np.floor(t0 / voxel)), int(np.ceil(t1 / voxel)) + 1)
        A, B, T = np.meshgrid(a, a, t, indexing="ij")
        keep = (A ** 2 + B ** 2) * voxel ** 2 <= radius ** 2
        idx = np.column_stack([A[keep], B[keep], T[keep]])
        mn = idx.min(0)
        return cls(p, u, voxel, idx - mn, mn * voxel)

    def abt(self, sel=None):
        i = self.idx if sel is None else self.idx[sel]
        return self.origin + i * self.voxel

    @property
    def X(self):
        if self._X is None:
            abt = self.abt()
            self._X = self.p + abt[:, :1] * self.e1 + abt[:, 1:2] * self.e2 + abt[:, 2:3] * self.u
        return self._X

    def carve(self, mats, masks, max_misses):
        """Carve the alive voxels with more cameras (incremental)."""
        h, w = masks[0].shape
        for M, m in zip(mats, masks):
            if len(self.alive) == 0:
                return
            u, v, z = project_all(self.X[self.alive], M)
            ui, vi = np.round(u).astype(np.int32), np.round(v).astype(np.int32)
            inside = (z > 1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            hit = np.zeros(len(self.alive), bool)
            hit[inside] = m[vi[inside], ui[inside]]
            self.seen[self.alive] += inside
            self.miss[self.alive] += ~hit          # outside the image counts as a miss too:
                                                   # an object must be visible to be scanned
            self.alive = self.alive[self.miss[self.alive] <= max_misses]

    def volume(self, sel=None):
        """Occupancy volume of the alive voxels: (vol, min_cell)."""
        sel = self.alive if sel is None else sel
        i = self.idx[sel]
        mn = i.min(0)
        vol = np.zeros(tuple(i.max(0) - mn + 1), bool)
        vol[tuple((i - mn).T)] = True
        return vol, mn

    def subdivide(self, factor: int, dilate: int = 1) -> "Level":
        """Finer level from the alive voxels (grown by `dilate` cells for safety)."""
        vol, mn = self.volume()
        if dilate:
            vol = binary_dilation(np.pad(vol, dilate), iterations=dilate)
            mn = mn - dilate
        cells = np.argwhere(vol) + mn
        off = np.stack(np.meshgrid(*[np.arange(factor)] * 3, indexing="ij"), -1).reshape(-1, 3)
        fine = (cells[:, None, :] * factor + off[None]).reshape(-1, 3)
        new_vox = self.voxel / factor
        origin = self.origin - (factor - 1) / 2 * new_vox
        fmn = fine.min(0)
        return Level(self.p, self.u, new_vox, fine - fmn, origin + fmn * new_vox)

    def mesh(self, keep_mask=None, smooth=1.0):
        from skimage.measure import marching_cubes
        sel = self.alive if keep_mask is None else self.alive[keep_mask]
        if len(sel) < 20:
            return None
        vol, mn = self.volume(sel)
        vol = np.pad(vol.astype(np.float32), 2)
        if smooth > 0:
            vol = gaussian_filter(vol, smooth)
        verts, faces, _, _ = marching_cubes(vol, 0.5, spacing=(self.voxel,) * 3)
        abt = verts + self.origin + (mn - 2) * self.voxel
        Xm = self.p + abt[:, :1] * self.e1 + abt[:, 1:2] * self.e2 + abt[:, 2:3] * self.u
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Xm),
                                         o3d.utility.Vector3iVector(faces.astype(np.int32)))
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        ids, counts, _ = mesh.cluster_connected_triangles()
        ids, counts = np.asarray(ids), np.asarray(counts)
        if len(counts):
            mesh.remove_triangles_by_mask(ids != counts.argmax())
            mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
        if len(V) and np.mean(np.sum((V - V.mean(0)) * N, axis=1)) < 0:
            mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles)[:, ::-1].copy())
            mesh.compute_vertex_normals()
        return mesh


# =============================================================================
#  engine
# =============================================================================
class ScanEngine:
    def __init__(self, cfg, session, log=print, refuse=None):
        t0 = time.perf_counter()
        self.cfg, self.rc, self.log = cfg, cfg.reconstruction, log
        self.session = Path(session)
        self.refuse = refuse
        self.calib_dir = path_of(cfg, "calib_dir")
        self.calib = load_stereo(self.calib_dir, cfg.calibration.get("rectification", "full"))
        self.m = StereoMatcher(self.calib, self.rc)
        self.rois = raw_roi_to_rectified(self.calib, self.m, self.rc.silhouette.get("roi"))
        self.bg_dir = self.session / "background"
        self.bg_per_view = (self.bg_dir / "view_000").exists()
        self._bg_single = None
        self.sides = (0, 1) if self.rc.hull.use_right_camera else (0,)
        self.views: list[dict] = []
        self.axis, self.axis_source = None, None
        self.live = None                      # Level used for live display
        self.coarse = None
        self.version = 0
        self.timings = {"init": 0.0, "views": 0.0, "live_carve": 0.0}
        self.cache_path = self.calib_dir / AUTO_AXIS_FILE
        mode = str(self.rc.axis.get("mode", "auto")).lower()
        if mode in ("auto", "cached") and self.cache_path.exists():
            self.axis = json.loads(self.cache_path.read_text())
            self.axis_source = "cache"
        self.zc = float(np.mean(self.rc.depth_range_mm))
        self.timings["init"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ views
    def _extractor(self, index):
        if self.bg_per_view and (self.bg_dir / f"view_{index:03d}").exists():
            bL, bR, _ = load_pair(self.bg_dir / f"view_{index:03d}")
            return SilhouetteExtractor(*self.m.rectify_pair(bL, bR), self.rc.silhouette, self.rois)
        if self._bg_single is None:
            src = self.bg_dir if not self.bg_per_view else self.bg_dir / "view_000"
            bL, bR, _ = load_pair(src)
            self._bg_single = SilhouetteExtractor(*self.m.rectify_pair(bL, bR), self.rc.silhouette, self.rois)
        return self._bg_single

    def add_view(self, vm: dict, carve: bool = True) -> dict:
        """Process one captured view. With carve=True and a known axis, the live model is
        updated immediately (this is what the real-time mode calls)."""
        t0 = time.perf_counter()
        folder = self.session / f"view_{vm['index']:03d}"
        L, R, white = load_pair(folder, self.cfg, self.refuse)
        if (L.shape[1], L.shape[0]) != tuple(self.calib.image_size):
            raise ValueError(f"image size {L.shape[1]}x{L.shape[0]} != calibration {self.calib.image_size}")
        Lr, Rr = self.m.rectify_pair(L, R)
        ex = self._extractor(vm["index"])
        sl, sr = ex(Lr, 0), ex(Rr, 1)
        v = {"index": vm["index"], "angle": float(vm["angle_deg"]), "Lr": Lr, "Rr": Rr,
             "color": self.m.rectify_left(white) if white is not None else Lr, "color_r": Rr,
             "sil": (sl, sr), "sharp": (sharpness(Lr, sl), sharpness(Rr, sr)), "stereo": None}
        self.views.append(v)
        self.timings["views"] += time.perf_counter() - t0
        if carve and self.axis is not None:
            self._carve_live(v)
        return v

    # ------------------------------------------------------------------ masks
    def _masks(self, v, extra_px):
        key = ("mask", extra_px)
        if key not in v:
            v[key] = [morph(v["sil"][s], extra_px, cv2.dilate) for s in self.sides]
        return v[key]

    def _foot(self, voxel):
        return int(np.ceil(self.m.f * voxel / self.zc / 2))

    def _pose(self, v, axis=None):
        axis = axis or self.axis
        a0 = self.views[0]["angle"]
        return rotation_about_axis(np.asarray(axis["u"]), np.asarray(axis["p"]),
                                   -float(axis["sign"]) * (v["angle"] - a0))

    # ------------------------------------------------------------------ live carving
    def _carve_live(self, v):
        t0 = time.perf_counter()
        hc = self.rc.hull
        tol = int(hc.silhouette_tolerance_px)
        mm = int(hc.max_misses)
        mats = view_matrices([self._pose(v)], self.m, self.sides)
        if self.coarse is None:
            p, u = np.asarray(self.axis["p"]), np.asarray(self.axis["u"])
            self.coarse = Level.cylinder(p, u, float(hc.coarse_voxel_mm), float(hc.search_radius_mm),
                                         -float(hc.search_half_height_mm), float(hc.search_half_height_mm))
        if self.live is None:
            # stay coarse until the first views have narrowed the volume down, then refine
            self.coarse.carve(mats, self._masks(v, tol + self._foot(self.coarse.voxel)), mm)
            factor = max(1, int(round(self.coarse.voxel / float(self.rc.live.voxel_mm))))
            if len(self.coarse.alive) * factor ** 3 < 600_000:
                self.live = self.coarse.subdivide(factor, dilate=1)
                done = [w for w in self.views]                  # re-apply all views so far
                self.live.carve(view_matrices([self._pose(w) for w in done], self.m, self.sides),
                                [mk for w in done for mk in self._masks(w, tol + self._foot(self.live.voxel))], mm)
        else:
            self.live.carve(mats, self._masks(v, tol + self._foot(self.live.voxel)), mm)
        self.version += 1
        self.timings["live_carve"] += time.perf_counter() - t0

    @property
    def coverage(self) -> float:
        """Fraction of a half-turn seen so far (a shape is fully determined after ~180 deg)."""
        if len(self.views) < 2:
            return 0.0
        a = np.array([v["angle"] for v in self.views])
        span = (a.max() - a.min()) if (a.max() - a.min()) <= 180 else 180.0
        return float(min(1.0, span / 180.0))

    def live_mesh(self, colour=True):
        """Current model (object frame, mm) for display, or None."""
        level = self.live or self.coarse
        if level is None or len(level.alive) < 20:
            return None
        keep = self._above_plate(level)
        mesh = level.mesh(keep, smooth=float(self.rc.live.smooth_sigma_vox))
        if mesh is None:
            return None
        poses = [self._pose(v) for v in self.views]
        if colour:
            colour_mesh(mesh, self.views, poses, self.m, self._colour_weights())
        mesh.transform(self._object_frame(mesh))
        return mesh

    # ------------------------------------------------------------------ plate / frame
    def _base_t(self):
        px = self.cfg.scene.get("plate_center_px")
        if not px or self.axis is None:
            return None
        c = self.calib
        uv = cv2.undistortPoints(np.array([[px]], np.float32), c.K1, c.D1, R=c.R1, P=c.P1).reshape(2)
        d = np.array([(uv[0] - self.m.cx) / self.m.f, (uv[1] - self.m.cy) / self.m.f, 1.0])
        d /= np.linalg.norm(d)
        u, p = np.asarray(self.axis["u"], float), np.asarray(self.axis["p"], float)
        b = d @ u
        return float(((d @ p) * b - (u @ p)) / (1 - b * b))

    def _above_plate(self, level):
        bt = self._base_t()
        if bt is None:
            return None
        t = level.abt(level.alive)[:, 2]
        return (t - bt) * up_sign(level.u) >= float(self.cfg.scene.get("base_offset_mm", 1.0))

    def _object_frame(self, mesh):
        u, p = np.asarray(self.axis["u"]), np.asarray(self.axis["p"])
        bt = self._base_t()
        if bt is None:                                  # lowest point of the model
            V = np.asarray(mesh.vertices)
            h = (V - p) @ (u * up_sign(u))
            bt = float(h.min()) * up_sign(u)
        return object_frame(self.axis, p + bt * u)

    def _colour_weights(self):
        a = np.mean([v["sharp"][0] for v in self.views]) if self.views else 1
        b = np.mean([v["sharp"][1] for v in self.views]) if self.views else 1
        mx = max(a, b, 1e-6)
        return (a / mx, b / mx)

    # ------------------------------------------------------------------ stereo (lazy)
    def _stereo(self, v):
        if v["stereo"] is not None:
            return v["stereo"]
        rc = self.rc
        sl = v["sil"][0]
        roi = bbox(sl, 8, sl.shape)
        gl = preprocess_for_matching(v["Lr"], rc.preprocess)
        gr = preprocess_for_matching(v["Rr"], rc.preprocess)
        if roi is None:
            v["stereo"] = {"pts": np.zeros((0, 3)), "rgb": np.zeros((0, 3)), "feat": detect_features(
                gl, sl, np.zeros(sl.shape, np.float32), self.m, rc.axis.features), "disp": None, "ok": None}
            return v["stereo"]
        disp, valid = self.m.disparity(gl, gr, roi)
        disp, valid = clean_disparity(disp, valid, rc.disparity_filter)
        Z, ok = self.m.depth(disp, valid)
        ok &= morph(sl, int(rc.silhouette.stereo_erode_px), cv2.erode)
        Z[~ok] = 0
        vv, uu = np.nonzero(ok)
        v["stereo"] = {"pts": self.m.backproject(uu, vv, Z[vv, uu]),
                       "rgb": v["color"][vv, uu][:, ::-1] / 255.0,
                       "feat": detect_features(gl, sl, Z, self.m, rc.axis.features),
                       "disp": disp, "ok": ok}
        return v["stereo"]

    # ------------------------------------------------------------------ axis
    def axis_coherence(self, axis, voxel=3.0):
        """Silhouette coherence (mean IoU) of a candidate axis with the current views."""
        hc = self.rc.hull
        p, u = np.asarray(axis["p"]), np.asarray(axis["u"])
        lev = Level.cylinder(p, u, voxel, float(hc.search_radius_mm),
                             -float(hc.search_half_height_mm), float(hc.search_half_height_mm))
        step = max(1, len(self.views) // 12)
        vs = self.views[::step]
        mats = view_matrices([self._pose(v, axis) for v in vs], self.m, self.sides)
        masks = [mk for v in vs for mk in self._masks(v, int(hc.silhouette_tolerance_px) + self._foot(voxel))]
        score, ious, _ = coherence(lev.X, mats, masks, voxel, self.m.f, self.zc, int(hc.max_misses) + 1)
        return score, ious

    def ensure_axis(self, force_estimate=False):
        """Make sure a valid axis is available (cached+validated, or estimated)."""
        ac = self.rc.axis
        if self.axis is not None and self.axis_source == "estimated" and not force_estimate:
            return self.axis                         # already estimated from this scan
        if str(ac.get("mode", "auto")).lower() == "estimate":
            force_estimate = True
        if self.axis is not None and self.axis_source == "cache" and not force_estimate:
            t0 = time.perf_counter()
            score, _ = self.axis_coherence(self.axis)
            self.axis["coherence"] = score
            self.log(f"Cached turntable axis: silhouette coherence {score:.3f} "
                     f"({time.perf_counter() - t0:.2f} s)")
            if score >= float(ac.cache_min_coherence):
                return self.axis
            self.log(f"  coherence below {ac.cache_min_coherence} -> the rig may have moved; re-estimating")
        t0 = time.perf_counter()
        axis, pairs = self._estimate_once()
        if axis is not None and ac.get("two_pass", True):
            # pass 2: measure how far the object really is, narrow the stereo search to it
            # (far fewer false matches -> much more accurate 3D features -> better axis)
            zr = self._object_depth_span(axis)
            lo, hi = self.rc.depth_range_mm
            if zr is not None and (zr[1] - zr[0]) + 50 < 0.8 * (hi - lo):
                new = [float(np.floor(zr[0] - 25)), float(np.ceil(zr[1] + 25))]
                self.log(f"  pass 2: object is {zr[0]:.0f}-{zr[1]:.0f} mm away -> stereo range {new} mm")
                d = json.loads(json.dumps(dict(self.rc)))
                d["depth_range_mm"] = new
                from .config import Cfg
                self.m = StereoMatcher(self.calib, Cfg(d))
                for v in self.views:
                    v["stereo"] = None
                axis2, pairs2 = self._estimate_once()
                if axis2 is not None:
                    axis, pairs = axis2, pairs2
        if axis is None:
            if self.axis is not None:
                self.log("  not enough texture to re-estimate - keeping the cached axis")
                return self.axis
            raise RuntimeError("Could not find the turntable axis: the object has too little texture. "
                               "Scan a printed/textured object once - the axis is then cached.")
        self.log(f"Axis estimated from {axis['pairs_used']} view pairs, residual "
                 f"{axis['residual_rms_mm']:.2f} mm ({time.perf_counter() - t0:.1f} s)")
        if ac.silhouette_refine:
            axis = self._refine_axis(axis)
        axis["coherence"] = self.axis_coherence(axis)[0]
        self.axis, self.axis_source = axis, "estimated"
        self.pairs = pairs
        if axis["pairs_used"] >= max(4, len(self.views) // 3):
            self.cache_path.write_text(json.dumps({k: v for k, v in axis.items()}, indent=2,
                                                  default=lambda o: o.tolist() if hasattr(o, "tolist") else o))
        self.coarse = self.live = None              # live grid was built on another axis
        return axis

    def _estimate_once(self):
        for v in self.views:
            self._stereo(v)
        fviews = [{"index": v["index"], "angle": v["angle"], "feat": v["stereo"]["feat"]} for v in self.views]
        return estimate_axis(fviews, self.rc.axis)

    def _object_depth_span(self, axis, voxel=4.0):
        """Nearest/farthest distance of the carved object from the cameras (mm)."""
        hc = self.rc.hull
        p, u = np.asarray(axis["p"]), np.asarray(axis["u"])
        lev = Level.cylinder(p, u, voxel, float(hc.search_radius_mm),
                             -float(hc.search_half_height_mm), float(hc.search_half_height_mm))
        poses = [self._pose(v, axis) for v in self.views]
        lev.carve(view_matrices(poses, self.m, self.sides),
                  [mk for v in self.views for mk in self._masks(v, int(hc.silhouette_tolerance_px) + self._foot(voxel))],
                  int(hc.max_misses) + 1)
        if len(lev.alive) < 20:
            return None
        X = lev.X[lev.alive]
        zs = np.concatenate([(X @ np.linalg.inv(T)[:3, :3].T + np.linalg.inv(T)[:3, 3])[:, 2] for T in poses[::2]])
        return float(zs.min()), float(zs.max())

    def _refine_axis(self, axis):
        """Fine-tune tilt/position so that all silhouettes agree (fast: only voxels in a
        band around the current surface are evaluated)."""
        from scipy.optimize import minimize
        ac, hc = self.rc.axis, self.rc.hull
        t0 = time.perf_counter()
        vox = float(ac.refine_voxel_mm)
        p0, u0, s = np.asarray(axis["p"], float), np.asarray(axis["u"], float), float(axis["sign"])
        lev = Level.cylinder(p0, u0, vox, float(hc.search_radius_mm),
                             -float(hc.search_half_height_mm), float(hc.search_half_height_mm))
        mats = view_matrices([self._pose(v, axis) for v in self.views], self.m, self.sides)
        masks = [mk for v in self.views for mk in self._masks(v, int(hc.silhouette_tolerance_px) + self._foot(vox))]
        lev.carve(mats, masks, int(hc.max_misses) + 2)
        if len(lev.alive) < 50:
            return axis
        vol, mn = lev.volume()
        vol = np.pad(vol, 3)
        band = binary_dilation(vol, iterations=2) & ~binary_erosion(vol, iterations=2)
        cells = np.argwhere(band) + mn - 3
        abt = lev.origin + cells * vox
        X = lev.p + abt[:, :1] * lev.e1 + abt[:, 1:2] * lev.e2 + abt[:, 2:3] * lev.u
        dist = [cv2.distanceTransform((~v["sil"][k]).astype(np.uint8), cv2.DIST_L2, 3)
                for v in self.views for k in self.sides]
        h, w = dist[0].shape
        sigma = float(ac.silhouette_sigma_px)
        e1, e2 = axis_basis(u0)
        Xh = np.column_stack([X, np.ones(len(X))])

        def unpack(x):
            u = u0 + x[0] * e1 + x[1] * e2
            u /= np.linalg.norm(u)
            return u, p0 + x[2] * e1 + x[3] * e2

        def score(x):
            u, p = unpack(x)
            cand = {"u": u, "p": p, "sign": s}
            cost = np.zeros(len(X))
            k = 0
            for v in self.views:
                Ti = np.linalg.inv(self._pose(v, cand))
                for side in self.sides:
                    P = self.m.P2 if side == 1 else self.m.P1
                    hp = Xh @ (P @ Ti).T
                    z = hp[:, 2]
                    ui = np.round(hp[:, 0] / z).astype(np.int32)
                    vi = np.round(hp[:, 1] / z).astype(np.int32)
                    ok = (z > 1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
                    cost[ok] += dist[k][vi[ok], ui[ok]]
                    cost[~ok] += 3 * sigma
                    k += 1
            return -float(np.sum(np.exp(-cost / sigma)))

        st_d, st_p = np.radians(float(ac.refine_step_deg)), float(ac.refine_step_mm)
        f0 = score(np.zeros(4))
        res = minimize(score, np.zeros(4), method="Nelder-Mead",
                       options={"initial_simplex": np.vstack([np.zeros(4), np.diag([st_d, st_d, st_p, st_p])]),
                                "xatol": 1e-4, "fatol": 1e-3 * abs(f0), "maxiter": int(ac.refine_max_iter)})
        u, p = unpack(res.x)
        p = p - (p @ u) * u
        tilt = float(np.degrees(np.arccos(np.clip(u @ u0, -1, 1))))
        shift = float(np.linalg.norm((p - p0) - ((p - p0) @ u) * u))
        out = dict(axis)
        ok = tilt <= float(ac.refine_max_tilt_deg) and shift <= float(ac.refine_max_shift_mm)
        out.update(tilt_change_deg=tilt, shift_mm=shift, silhouette_refine_accepted=ok)
        if ok:
            out.update(u=u.tolist(), p=p.tolist())
        self.log(f"  axis fine-tuning {'accepted' if ok else 'REJECTED'}: tilt {tilt:.2f} deg, shift {shift:.1f} mm "
                 f"({time.perf_counter() - t0:.1f} s, {len(X)} band voxels)")
        return out

    # ------------------------------------------------------------------ final
    def finalize(self, out_dir: Path | None = None, save_debug: bool | None = None) -> dict:
        t_all = time.perf_counter()
        rc, hc = self.rc, self.rc.hull
        if len(self.views) < 4:
            raise RuntimeError("too few usable views")
        self.ensure_axis()
        poses = [self._pose(v) for v in self.views]
        tol, mm = int(hc.silhouette_tolerance_px), int(hc.max_misses)
        t0 = time.perf_counter()
        # coarse -> (live) -> final, each level carved with ALL views, shrinking
        p, u = np.asarray(self.axis["p"]), np.asarray(self.axis["u"])
        coarse = Level.cylinder(p, u, float(hc.coarse_voxel_mm), float(hc.search_radius_mm),
                                -float(hc.search_half_height_mm), float(hc.search_half_height_mm))
        all_mats = view_matrices(poses, self.m, self.sides)
        coarse.carve(all_mats, [mk for v in self.views for mk in self._masks(v, tol + self._foot(coarse.voxel))], mm + 1)
        if len(coarse.alive) == 0:
            raise RuntimeError("visual hull is empty - silhouettes disagree (check debug images / axis)")
        factor = max(1, int(round(coarse.voxel / float(hc.voxel_mm))))
        final = coarse.subdivide(factor, dilate=1)
        final.carve(all_mats, [mk for v in self.views for mk in self._masks(v, tol)], mm)
        min_seen = int(float(hc.min_seen_fraction) * len(all_mats))
        final.alive = final.alive[final.seen[final.alive] >= min_seen]
        keep = self._above_plate(final)
        if keep is not None:
            self.log(f"  plate surface (scene.plate_center_px): removed {int((~keep).sum())} voxels below it")
        t_carve = time.perf_counter() - t0
        mesh_h = final.mesh(keep, smooth=float(hc.smooth_sigma_vox))
        if mesh_h is None:
            raise RuntimeError("no surface could be extracted")
        # optional stereo refinement
        cloud = o3d.geometry.PointCloud()
        moved = 0
        mesh = o3d.geometry.TriangleMesh(mesh_h)
        if rc.refine.enabled:
            pts, cols = [], []
            for v, T in zip(self.views, poses):
                st = self._stereo(v)
                if len(st["pts"]):
                    pts.append(st["pts"] @ T[:3, :3].T + T[:3, 3])
                    cols.append(st["rgb"])
            if pts:
                cloud.points = o3d.utility.Vector3dVector(np.vstack(pts))
                cloud.colors = o3d.utility.Vector3dVector(np.vstack(cols))
                cloud = cloud.voxel_down_sample(float(rc.refine.cloud_voxel_mm))
                if len(cloud.points) > 50:
                    cloud, _ = cloud.remove_statistical_outlier(20, 2.0)
                mesh, moved = refine_with_points(mesh, np.asarray(cloud.points), rc.refine)
        w = self._colour_weights()
        colour_mesh(mesh, self.views, poses, self.m, w)
        colour_mesh(mesh_h, self.views, poses, self.m, w)
        if not len(cloud.points):
            cloud = mesh.sample_points_uniformly(min(200_000, 20 * len(mesh.vertices)))
        M = self._object_frame(mesh_h)
        for geo in (mesh, mesh_h, cloud):
            geo.transform(M)
        ext = mesh.get_axis_aligned_bounding_box().get_extent()
        sl = np.mean([v["sharp"][0] for v in self.views])
        sr = np.mean([v["sharp"][1] for v in self.views])
        report = {"session": str(self.session), "views_used": len(self.views),
                  "axis": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in self.axis.items()},
                  "axis_source": self.axis_source, "hull_voxels": int(len(final.alive)),
                  "triangles": len(mesh.triangles), "vertices_refined": moved,
                  "size_mm": {"x": float(ext[0]), "y": float(ext[1]), "height": float(ext[2])},
                  "sharpness": {"left": sl, "right": sr},
                  "timings_s": {"views": round(self.timings["views"], 3), "carve": round(t_carve, 3),
                                "finalize": round(time.perf_counter() - t_all, 3)}}
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            o3d.io.write_triangle_mesh(str(out_dir / "mesh.ply"), mesh)
            o3d.io.write_triangle_mesh(str(out_dir / "mesh_hull.ply"), mesh_h)
            o3d.io.write_point_cloud(str(out_dir / "cloud.ply"), cloud)
            if save_debug if save_debug is not None else rc.save_debug_images:
                self._write_debug(out_dir / "debug")
            (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
        self.mesh = mesh
        return report

    def _write_debug(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        for v in self.views:
            ov = v["color"].copy()
            cs, _ = cv2.findContours(v["sil"][0].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cs, -1, (0, 255, 0), 1)
            right = np.zeros_like(ov)
            if v["stereo"] is not None and v["stereo"]["disp"] is not None:
                right = colorize_disparity(v["stereo"]["disp"], v["stereo"]["ok"])
            else:
                right = v["color_r"].copy()
                cs, _ = cv2.findContours(v["sil"][1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(right, cs, -1, (0, 255, 0), 1)
            imwrite(folder / f"view_{v['index']:03d}.jpg", np.hstack([ov, right]))


def mesh_to_arrays(mesh):
    """(vertices float32 (n,3), faces uint32 (m,3), colours uint8 (n,3)) for transport."""
    V = np.asarray(mesh.vertices, np.float32)
    F = np.asarray(mesh.triangles, np.uint32)
    C = (np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8) \
        if mesh.has_vertex_colors() else np.full((len(V), 3), 160, np.uint8)
    return V, F, C
