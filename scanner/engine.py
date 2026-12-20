"""Reconstruction engine - one implementation for batch AND real-time use.

    eng = ScanEngine(cfg, session_folder)
    for each new view:  eng.add_view(view_meta)      # ~0.1 s: silhouettes + incremental carving
                        eng.live_mesh()              # current 3D model for display
    eng.finalize()                                   # full-quality model, saved to disk

Speed comes from:
  * the turntable axis is a property of the RIG: it is cached (auto_axis.json, tied to the
    calibration file), validated per scan in a fraction of a second, re-estimated only when needed
  * coarse-to-fine, shrinking voxel carving: a voxel is tested only while alive
  * stereo + features are computed lazily, only when something needs them

Accuracy comes from (v6):
  * strict, distance-aware carving: a voxel that projects clearly outside ANY silhouette is
    removed; only near-outline disagreements (silhouette noise) are forgiven. The old
    "N cameras may disagree" rule let every flat face bulge outward (boxes looked like barrels)
  * multi-frame voting: every raw frame of a view gives its own silhouette, the majority wins,
    and the frames' agreement rates each view (unreliable views only vote softly)
  * turntable bundle adjustment: the true angle of every view from the feature matches
  * silhouette self-calibration: the two cameras are made to agree (cached per calibration)
  * flat-face correction: stereo pulls the hull onto flat/concave surfaces where the
    outlines cannot (see surface.py)
"""
from __future__ import annotations

import json
import os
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
from .imaging import colorize_disparity, fuse_frames, imread, imwrite, load_raw_frames, preprocess_for_matching
from .registration import (calib_fingerprint, collect_matches, corrected_P2, predicted_axis, refine_turntable,
                           self_calibrate, silhouette_axis)
from .surface import refine_surface, rim_support, support_gate
from .texture import bake_texture, colour_vertices
from .silhouette import SilhouetteExtractor, bbox
from .stereo import StereoMatcher, clean_disparity, raw_roi_to_rectified

AUTO_AXIS_FILE = "auto_axis.json"
DIST_Q = 4.0                       # signed distance maps are stored as int8 in 1/4 px (+-31.75 px)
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

    ignore_outside = False

    def carve_dist(self, mats, dists, extra_px, max_soft, soft_px, hard_px, hard_ok=None, ignore_outside=None):
        """Strict, distance-aware carving (incremental).
        dists[i]: distance (px) of every pixel to camera i's silhouette (0 inside).
        A voxel is removed when it lands more than hard_px outside ANY silhouette (cameras with
        hard_ok[i] False - unreliable views - only vote softly), or when more than max_soft
        cameras see it more than soft_px outside. extra_px grows the silhouettes (voxel footprint)."""
        h, w = dists[0].shape
        for i, (M, dt) in enumerate(zip(mats, dists)):
            if len(self.alive) == 0:
                return
            u, v, z = project_all(self.X[self.alive], M)
            ui, vi = _pixel_index(u, v, z)
            inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            # outside the picture: unknown (default) - the object may simply be bigger than the frame;
            # the working volume bounds it and min_seen_fraction removes what no camera saw
            ign = self.ignore_outside if ignore_outside is None else ignore_outside
            d = np.full(len(self.alive), -1.0 if ign else 1e3, np.float32)
            d[inside] = np.maximum(dt[vi[inside], ui[inside]], 0) * (1.0 / DIST_Q)
            d -= extra_px
            self.seen[self.alive] += inside
            self.miss[self.alive] += d > soft_px
            ok = self.miss[self.alive] <= max_soft
            if hard_ok is None or hard_ok[i]:
                ok &= d <= hard_px
            self.alive = self.alive[ok]

    def field(self, X, mats, dists, max_soft, soft_px, hard_px, hard_ok=None):
        """Continuous version of the carving rule for points X: f < 0 inside the hull, f > 0 outside,
        f = 0 exactly on the surface (in pixels). Lets marching cubes place the surface between voxel
        centres - no voxel terraces on slanted faces."""
        h, w = dists[0].shape
        sd = np.empty((len(mats), len(X)), np.float32)
        hard = np.full(len(X), -1e3, np.float32)
        for i, (M, dt) in enumerate(zip(mats, dists)):
            u, v, z = project_all(X, M)
            with np.errstate(invalid="ignore"):
                uf = np.nan_to_num(u, nan=-10.0)
                vf = np.nan_to_num(v, nan=-10.0)
            inside = (z > 1) & (uf >= 0) & (uf <= w - 1.001) & (vf >= 0) & (vf <= h - 1.001)
            d = np.full(len(X), -64.0 if self.ignore_outside else 64.0, np.float32)
            if inside.any():                               # bilinear: smooth across pixels
                x0, y0 = np.floor(uf[inside]).astype(np.int32), np.floor(vf[inside]).astype(np.int32)
                ax, ay = uf[inside] - x0, vf[inside] - y0
                d00 = dt[y0, x0].astype(np.float32); d10 = dt[y0, x0 + 1].astype(np.float32)
                d01 = dt[y0 + 1, x0].astype(np.float32); d11 = dt[y0 + 1, x0 + 1].astype(np.float32)
                d[inside] = ((d00 * (1 - ax) + d10 * ax) * (1 - ay) + (d01 * (1 - ax) + d11 * ax) * ay) / DIST_Q
            sd[i] = d
            if hard_ok is None or hard_ok[i]:
                hard = np.maximum(hard, d)
        k = min(int(max_soft), len(mats) - 1)
        kth = np.partition(sd, len(mats) - 1 - k, axis=0)[len(mats) - 1 - k]   # (max_soft+1)-th largest
        return np.maximum(hard - hard_px, kth - soft_px)

    def mesh_field(self, field_fn, keep_mask=None, band=2, smooth=0.6):
        """Surface at field = 0, evaluated only in a thin band around the carved surface."""
        from skimage.measure import marching_cubes
        sel = self.alive if keep_mask is None else self.alive[keep_mask]
        if len(sel) < 20:
            return None
        vol, mn = self.volume(sel)
        pad = band + 2
        vol = np.pad(vol, pad)
        near = binary_dilation(vol, iterations=band) & ~binary_erosion(vol, iterations=band)
        F = np.where(vol, -8.0, 8.0).astype(np.float32)
        cells = np.argwhere(near)
        abt = self.origin + (cells + mn - pad) * self.voxel
        X = self.p + abt[:, :1] * self.e1 + abt[:, 1:2] * self.e2 + abt[:, 2:3] * self.u
        f = field_fn(X)
        # carved-away cells stay outside (e.g. voxels no camera saw: their field is 'unknown')
        f = np.where(vol[tuple(cells.T)], np.minimum(f, 8.0), np.maximum(f, 0.05))
        F[tuple(cells.T)] = np.clip(f, -8.0, 8.0)
        if smooth > 0:
            F = gaussian_filter(F, smooth)
        verts, faces, _, _ = marching_cubes(F, 0.0, spacing=(self.voxel,) * 3)
        abt = verts + self.origin + (mn - pad) * self.voxel
        Xm = self.p + abt[:, :1] * self.e1 + abt[:, 1:2] * self.e2 + abt[:, 2:3] * self.u
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Xm),
                                         o3d.utility.Vector3iVector(faces.astype(np.int32)))
        return _clean_mesh(mesh)

    def volume(self, sel=None):
        """Occupancy volume of the alive voxels: (vol, min_cell)."""
        sel = self.alive if sel is None else sel
        i = self.idx[sel]
        mn = i.min(0)
        vol = np.zeros(tuple(i.max(0) - mn + 1), bool)
        vol[tuple((i - mn).T)] = True
        return vol, mn

    def subdivide(self, factor: int, dilate: int = 1, inner_margin: int = 0) -> "Level":
        """Finer level from the alive voxels (grown by `dilate` cells for safety).
        inner_margin > 0: fine voxels deeper than that many coarse cells inside the coarse model are
        flagged in .inner - they are certainly inside every outline and need no testing (octree
        carving: only the shell near the surface is carved at full resolution - several x faster)."""
        vol, mn = self.volume()
        inner_vol = None
        if inner_margin > 0:
            inner_vol = binary_erosion(np.pad(vol, 1), iterations=int(inner_margin))[1:-1, 1:-1, 1:-1]
        if dilate:
            vol = binary_dilation(np.pad(vol, dilate), iterations=dilate)
            mn = mn - dilate
        cells = np.argwhere(vol) + mn
        off = np.stack(np.meshgrid(*[np.arange(factor)] * 3, indexing="ij"), -1).reshape(-1, 3)
        fine = (cells[:, None, :] * factor + off[None]).reshape(-1, 3)
        new_vox = self.voxel / factor
        origin = self.origin - (factor - 1) / 2 * new_vox
        fmn = fine.min(0)
        lev = Level(self.p, self.u, new_vox, fine - fmn, origin + fmn * new_vox)
        lev.inner = None
        if inner_vol is not None:
            ci = cells - (self.volume()[1])                    # coarse cell index inside inner_vol
            ok = np.all((ci >= 0) & (ci < np.array(inner_vol.shape)), axis=1)
            cin = np.zeros(len(cells), bool)
            cin[ok] = inner_vol[tuple(ci[ok].T)]
            lev.inner = np.repeat(cin, len(off))
        return lev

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
        return _clean_mesh(mesh)


def _pixel_index(u, v, z):
    """Rounded pixel indices of projections; points behind/at the camera get -1 (fast: no nan_to_num)."""
    ok = z > 1
    ui = np.full(len(u), -1, np.int32)
    vi = np.full(len(v), -1, np.int32)
    with np.errstate(invalid="ignore", over="ignore"):
        uo, vo = u[ok], v[ok]
        good = (np.abs(uo) < 1e6) & (np.abs(vo) < 1e6)
        idx = np.nonzero(ok)[0][good]
        ui[idx] = np.floor(uo[good] + 0.5).astype(np.int32)
        vi[idx] = np.floor(vo[good] + 0.5).astype(np.int32)
    return ui, vi


def _clean_mesh(mesh):
    """Largest connected part, outward normals."""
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
        self.P2_raw = self.m.P2.copy()
        self.rois = raw_roi_to_rectified(self.calib, self.m, self.rc.silhouette.get("roi"))
        self._init_camera_matching()
        self.bg_dir = self.session / "background"
        self.bg_per_view = (self.bg_dir / "view_000").exists()
        self._bg_single = None
        self.sides = (0, 1) if self.rc.hull.use_right_camera else (0,)
        self.views: list[dict] = []
        self.axis, self.axis_source = None, None
        self.meta = {}
        try:
            self.meta = json.loads((self.session / "session.json").read_text())
        except (OSError, ValueError):
            pass
        self.right_correction = None
        self.registration = {}
        self.exposure_events = []
        self.view_camera = None
        self.plate_px = (self.cfg.get("scene") or {}).get("plate_center_px")   # may be re-detected
        self.plate_source = "configured" if self.plate_px else None
        self._plate_checked = False
        self.live = None                      # Level used for live display
        self.coarse = None
        self.version = 0
        self.timings = {"init": 0.0, "views": 0.0, "live_carve": 0.0}
        self.cache_path = self.calib_dir / AUTO_AXIS_FILE
        self.fingerprint = calib_fingerprint(self.calib_dir)
        mode = str(self.rc.axis.get("mode", "auto")).lower()
        if mode in ("auto", "cached") and self.cache_path.exists():
            cache = json.loads(self.cache_path.read_text())
            fp = cache.get("calib_fingerprint")
            if fp and self.fingerprint and fp != self.fingerprint:
                self.log("Saved turntable axis belongs to an OLDER calibration -> ignored (it will be re-estimated)")
            else:
                self.axis, self.axis_source = cache, "cache"
                if cache.get("right_correction") is not None and fp and self.rc.axis.get("self_calibrate", False):
                    self.right_correction = cache["right_correction"]
        self._apply_rig()
        self.ignore_outside = str(self.rc.hull.get("outside_image", "ignore")).lower() != "miss"
        Level.ignore_outside = self.ignore_outside      # field(): final surface only
        self.edge_hits = {}                   # view -> edges of the picture the object touches
        self._valid = None
        self.zc = float(np.mean(self.rc.depth_range_mm))
        mf = self.rc.get("multiframe", {}) or {}
        self.mf_enabled = bool(mf.get("enabled", False))
        self.mf_mode = str(mf.get("silhouettes", "fused")).lower()   # fused (robust) | vote
        self.mf_vote = float(mf.get("vote", 0.5))
        self.mf_min_agree = float(mf.get("min_agreement", 0.90))
        self.timings["init"] = time.perf_counter() - t0

    def _init_camera_matching(self):
        """Per-camera processing that makes the soft camera look like the sharp one (scanner/enhance.py)."""
        from .enhance import CameraMatcher, load_profile, measure_blur, save_profile
        ec = self.rc.get("camera_matching", {}) or {}
        self.cam_ready = False
        prof = load_profile(self.calib_dir)
        if ec.get("enabled", True) and (not prof or not prof.get("blur")):
            imgs = Path(self.cfg.paths.get("calib_images", self.calib_dir / "stereo_images"))
            if imgs.exists():
                try:
                    blur = measure_blur(imgs, self.cfg.chessboard.inner_corners, self.cfg.chessboard.use_sb_detector,
                                        log=self.log)
                    if blur:
                        prof = dict(prof or {}, blur=blur)
                        save_profile(self.calib_dir, prof)
                except Exception as e:  # noqa: BLE001  (an enhancement must never stop a scan)
                    self.log(f"  camera blur measurement skipped: {e}")
        c = self.calib
        scale = (float(c.P1[0, 0]) / float(c.K1[0, 0]), float(c.P2[0, 0]) / float(c.K2[0, 0]))
        self.cam_match = CameraMatcher(ec, prof, scale, log=self.log)

    def _ensure_camera_matching(self, Lr, Rr):
        if self.cam_ready:
            return
        self.cam_ready = True
        cm = self.cam_match
        if not (self.rc.get("camera_matching", {}) or {}).get("enabled", True):
            return
        try:
            if cm.sig is None:
                if (self.rc.get("camera_matching", {}) or {}).get("blur_from_scan", False):
                    cm.set_blur_from_scan(Lr, Rr)
                else:
                    self.log("  camera matching: this calibration has no chessboard pictures to measure the cameras' "
                             "blur -> no deblurring (white balance only)")
            cm.configure()
            src = self.bg_dir / "view_000" if self.bg_per_view else self.bg_dir
            bL, bR, _ = load_pair(src)
            cm.set_colour(*self.m.rectify_pair(bL, bR))
            self.registration["camera_matching"] = cm.info
        except Exception as e:  # noqa: BLE001
            self.log(f"  camera matching skipped: {e}")
            cm.deblur, cm.luts = [None, None], None

    def _matched_pair(self, L, R):
        Lr, Rr = self.m.rectify_pair(L, R)
        self._ensure_camera_matching(Lr, Rr)
        return self.cam_match(Lr, 0), self.cam_match(Rr, 1)

    def _apply_rig(self):
        """Right camera with the cached/estimated self-calibration correction (carving + colours)."""
        self.m.P2 = corrected_P2(self.P2_raw, self.right_correction)

    # ------------------------------------------------------------------ views
    def _extractor(self, index):
        if self.bg_per_view and (self.bg_dir / f"view_{index:03d}").exists():
            bL, bR, _ = load_pair(self.bg_dir / f"view_{index:03d}")
            return SilhouetteExtractor(*self._matched_pair(bL, bR), self.rc.silhouette, self.rois)
        if self._bg_single is None:
            src = self.bg_dir if not self.bg_per_view else self.bg_dir / "view_000"
            bL, bR, _ = load_pair(src)
            self._bg_single = SilhouetteExtractor(*self._matched_pair(bL, bR), self.rc.silhouette, self.rois)
        return self._bg_single

    def add_view(self, vm: dict, carve: bool = True) -> dict:
        """Process one captured view. With carve=True and a known axis, the live model is
        updated immediately (this is what the real-time mode calls)."""
        t0 = time.perf_counter()
        folder = self.session / f"view_{vm['index']:03d}"
        L, R, white = load_pair(folder, self.cfg, self.refuse)
        if (L.shape[1], L.shape[0]) != tuple(self.calib.image_size):
            raise ValueError(f"image size {L.shape[1]}x{L.shape[0]} != calibration {self.calib.image_size}")
        Lr, Rr = self._matched_pair(L, R)
        ex = self._extractor(vm["index"])
        sl, sr = ex(Lr, 0), ex(Rr, 1)
        holes = tuple(ex.last_holes)
        for side, inf in enumerate(ex.last_exposure):
            if inf and inf.get("method", "none") != "none":
                self.exposure_events.append((vm["index"], side, inf["method"]))
        agree, nframes = 1.0, 1
        if self.mf_enabled:
            Ls, Rs = load_raw_frames(folder)
            if len(Ls) >= 3:
                # multi-frame: a silhouette per raw frame, majority vote, agreement = reliability
                votes = [[], []]
                for a, b in zip(Ls, Rs):
                    ar, br = self._matched_pair(a, b)
                    votes[0].append(ex(ar, 0))
                    votes[1].append(ex(br, 1))
                probs = [np.mean(vs, axis=0) for vs in votes]
                unsure = sum(int(((p > 0.2) & (p < 0.8)).sum()) for p in probs)
                agree = float(1.0 - unsure / max(1, int(sl.sum() + sr.sum())))
                if self.mf_mode == "vote":
                    # per-frame vote (old behaviour). Single compressed frames are noisier than the
                    # fused image: glass sparkles / JPEG noise near the plate leak into the outline.
                    sl, sr = probs[0] >= self.mf_vote, probs[1] >= self.mf_vote
                nframes = len(Ls)
        v = {"index": vm["index"], "angle": float(vm["angle_deg"]), "Lr": Lr, "Rr": Rr,
             "color": self.cam_match.colour(self.cam_match(self.m.rectify_left(white), 0) if white is not None else Lr, 0),
             "color_r": self.cam_match.colour(Rr, 1),
             "sil": (sl, sr), "holes": holes, "sharp": (sharpness(Lr, sl), sharpness(Rr, sr)), "stereo": None,
             "agree": agree, "frames": nframes}
        touch = self._edges_touched(sl, sr)
        if touch:
            self.edge_hits[vm["index"]] = touch
        min_area = int(self.rc.silhouette.get("min_area_px", 300))
        if int(sl.sum()) < min_area or (len(self.sides) == 2 and int(sr.sum()) < min_area):
            # no object in this view (glitch, object out of the picture, background wrong):
            # one empty outline would carve EVERYTHING away - skip the view instead
            self.log(f"  view {vm['index']}: no object outline found -> view skipped (check the images)")
            self.skipped = getattr(self, "skipped", []) + [vm["index"]]
            self.timings["views"] += time.perf_counter() - t0
            return v
        self.views.append(v)
        self.timings["views"] += time.perf_counter() - t0
        if carve and self.axis is not None:
            self._carve_live(v)
        return v

    def _edges_touched(self, sl, sr):
        """Which edges of the camera picture the object outline touches ('top', 'bottom', 'left',
        'right' per camera). Parts beyond the picture cannot be reconstructed from that view."""
        if self._valid is None:
            ones = np.full(tuple(self.calib.image_size[::-1]), 255, np.uint8)
            vl, vr = self.m.rectify_pair(ones, ones)
            band = []
            for vm_ in (vl, vr):
                valid = vm_ > 128
                inner = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                band.append(valid & ~inner)
            self._valid = band
        if not hasattr(self, "_plate_row"):
            px = self.plate_px
            self._plate_row = None
            if px:
                c = self.calib
                self._plate_row = float(cv2.undistortPoints(np.array([[px]], np.float32), c.K1, c.D1, R=c.R1,
                                                            P=self.m.P1).reshape(2)[1])
        out = []
        for name, sil, band in (("left", sl, self._valid[0]), ("right", sr, self._valid[1])):
            hit = sil & band
            if self._plate_row is not None:                 # below the plate top = plate area, cut anyway
                hit[int(max(0, self._plate_row - 3)):] = False
            if int(hit.sum()) < 25:
                continue
            ys, xs = np.nonzero(hit)
            h, w = sil.shape
            for edge, sel in (("top", ys < h * 0.3), ("bottom", ys > h * 0.7), ("left", xs < w * 0.3),
                              ("right", xs > w * 0.7)):
                if int(sel.sum()) >= 15:
                    out.append(f"{name}:{edge}")
        return out

    def _model_edge_hits(self, level, keep, poses):
        """Edge warning from the RECONSTRUCTED model (its projection into every view), not from the
        raw outlines - stray outline patches (wall, lighting changes) no longer cause false alarms."""
        try:
            idx = level.alive if keep is None else level.alive[keep]
            if getattr(level, "inner", None) is not None:
                idx = idx[~level.inner[idx]]
            if len(idx) > 60000:
                idx = idx[np.random.default_rng(0).choice(len(idx), 60000, replace=False)]
            X = level.X[idx]
            h, w = self.views[0]["sil"][0].shape
            hits = {}
            for v, T in zip(self.views, poses):
                Ti = np.linalg.inv(T)
                Q = X @ Ti[:3, :3].T + Ti[:3, 3]
                masks = []
                for side in (0, 1):
                    uu, vv, z = self.m.project(Q, right=side == 1)
                    ok = (z > 0) & (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                    m = np.zeros((h, w), np.uint8)
                    m[vv[ok].astype(int), uu[ok].astype(int)] = 1
                    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
                    # parts beyond the picture: the model is cut by the picture border there
                    beyond = (~ok) & (z > 0)
                    if beyond.sum() > 25:
                        bu, bv = np.clip(uu[beyond], 0, w - 1).astype(int), np.clip(vv[beyond], 0, h - 1).astype(int)
                        m[bv, bu] = 1
                    masks.append(m.astype(bool) & v["sil"][side])
                t = self._edges_touched(masks[0], masks[1])
                if t:
                    hits[v["index"]] = t
            self.edge_hits = hits
        except Exception:  # noqa: BLE001  (a warning must never break a reconstruction)
            pass

    def edge_report(self):
        """Human summary of objects leaving the picture, or None."""
        if not self.edge_hits:
            return None
        from collections import Counter
        c = Counter(e for v in self.edge_hits.values() for e in v)
        n = len(self.views) or 1
        parts = [f"{k.split(':')[1]} edge of the {k.split(':')[0]} camera in {v}/{n} views" for k, v in c.most_common()]
        return ("the object touches the " + "; ".join(parts) +
                " - parts beyond the picture cannot be reconstructed. Move the cameras back, lower/raise "
                "them, or use a smaller object (the volume limits then bound the shape).")

    # ------------------------------------------------------------------ masks / distances
    def _masks(self, v, extra_px):
        key = ("mask", extra_px)
        if key not in v:
            v[key] = [morph(v["sil"][s], extra_px, cv2.dilate) for s in self.sides]
        return v[key]

    def _dists(self, v):
        """SIGNED distance of every pixel to the silhouette outline, per camera: positive outside,
        negative inside (int8 in 1/DIST_Q px: decisions only need ~30 px of range; small + fast)."""
        if "dist" not in v:
            out = []
            for s in self.sides:
                m = v["sil"][s].astype(np.uint8)
                d = np.clip(cv2.distanceTransform(1 - m, cv2.DIST_L2, 5), 0, 64) \
                    - np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5), 0, 64)
                out.append(np.clip(np.round(d * DIST_Q), -127, 127).astype(np.int8))
            v["dist"] = out
        return v["dist"]

    def _carve_args(self, views, voxel, loose=0):
        dists = [d for v in views for d in self._dists(v)]
        hard_ok = [v.get("agree", 1.0) >= self.mf_min_agree for v in views for _ in self.sides]
        # coarse / loose passes: grow by the voxel footprint (a big voxel may be partly inside);
        # the final level tests voxel CENTRES exactly - the soft band already absorbs noise
        extra_px = float(self._foot(voxel) + 1) if loose else 0.0
        return dists, hard_ok, extra_px

    def _carve(self, level, views, poses, loose=0, final=False):
        """Strict carving of `level` with the given views (loose > 0: more tolerant pass).
        final=True (all views at once): parts outside a picture are 'unknown' instead of 'outside',
        and voxels that too few cameras saw are dropped (they lie outside the pictures)."""
        hc = self.rc.hull
        dists, hard_ok, extra = self._carve_args(views, level.voxel, loose)
        if str(hc.get("carving", "strict")).lower() == "legacy":
            tol = int(hc.silhouette_tolerance_px) + self._foot(level.voxel)
            level.carve(view_matrices(poses, self.m, self.sides),
                        [mk for v in views for mk in self._masks(v, tol)], int(hc.max_misses) + loose)
            return
        ign = self.ignore_outside and final
        level.carve_dist(view_matrices(poses, self.m, self.sides), dists, extra,
                         int(hc.max_misses) + loose, float(hc.get("soft_px", 1.5)) * (1 + loose),
                         float(hc.get("hard_px", 3.0)) * (1 + loose), hard_ok, ignore_outside=ign)
        if ign and len(level.alive):
            n_cams = len(views) * len(self.sides)
            level.alive = level.alive[level.seen[level.alive] >= int(np.ceil(float(hc.min_seen_fraction) * n_cams))]

    def _foot(self, voxel):
        return int(np.ceil(self.m.f * voxel / self.zc / 2))

    def _pose(self, v, axis=None):
        axis = axis or self.axis
        a0 = self.views[0].get("angle_ref", self.views[0]["angle"])
        return rotation_about_axis(np.asarray(axis["u"]), np.asarray(axis["p"]),
                                   -float(axis["sign"]) * (v.get("angle_ref", v["angle"]) - a0))

    # ------------------------------------------------------------------ live carving
    def _carve_live(self, v):
        t0 = time.perf_counter()
        hc = self.rc.hull
        if self.coarse is None:
            p, u = np.asarray(self.axis["p"]), np.asarray(self.axis["u"])
            self.coarse = self._search_level(p, u, float(hc.coarse_voxel_mm))
        if self.live is None:
            # stay coarse until the first views have narrowed the volume down, then refine
            self._carve(self.coarse, [v], [self._pose(v)], loose=1)
            factor = max(1, int(round(self.coarse.voxel / float(self.rc.live.voxel_mm))))
            if len(self.coarse.alive) * factor ** 3 < 600_000:
                self.live = self.coarse.subdivide(factor, dilate=1)
                done = list(self.views)                         # re-apply all views so far
                self._carve(self.live, done, [self._pose(w) for w in done])
        else:
            self._carve(self.live, [v], [self._pose(v)])
        self.version += 1
        self.timings["live_carve"] += time.perf_counter() - t0

    def recarve_live(self):
        """Rebuild the live model from all views so far (after the axis changed)."""
        self.coarse = self.live = None
        for v in self.views:
            self._carve_live(v)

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
        if int(self.rc.live.get("taubin_iters", 5)) > 0:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=int(self.rc.live.get("taubin_iters", 5)))
            mesh.compute_vertex_normals()
        poses = [self._pose(v) for v in self.views]
        if colour:
            try:                                 # same clean colouring as the final model
                colour_vertices(mesh, self.views, poses, self.m, self._colour_weights())
            except Exception:  # noqa: BLE001
                colour_mesh(mesh, self.views, poses, self.m, self._colour_weights())
        M = self._object_frame(mesh)
        mesh.transform(M)
        self.view_camera = self.camera_in_object(M, poses[-1] if poses else None)
        return mesh

    @staticmethod
    def camera_in_object(M, pose):
        """Left camera centre of a view in the upright object frame (mm) - where the viewer's 3D
        camera goes to show the model exactly as that photo sees it."""
        if pose is None:
            return None
        c = M @ (pose @ np.array([0.0, 0.0, 0.0, 1.0]))
        return [round(float(x), 2) for x in c[:3]]

    # ------------------------------------------------------------------ live axis
    def provisional_axis(self):
        """Live mode without a saved axis: estimate from the views so far (needs ~60 deg of
        turning), else a predicted axis from the plate position, so the model shows at once.
        Returns the source ('estimated-live' / 'predicted') or None if unchanged."""
        if self.axis_source in ("cache", "estimated", "silhouettes"):
            return None
        n = len(self.views)
        due = self.axis_source != "estimated-live" or n in (12, 24)     # measure, then refine twice
        if n >= 6 and self.coverage >= 0.3 and due:
            for v in self.views:
                self._stereo(v)
            fviews = [{"index": v["index"], "angle": v["angle"], "feat": v["stereo"]["feat"]} for v in self.views]
            from .config import Cfg
            ac = dict(self.rc.axis)
            ac["pair_gaps"] = [g for g in ac.get("pair_gaps", [1, 2, 3]) if n > 2 * g] or [1]
            axis, _ = estimate_axis(fviews, Cfg(ac))
            if axis is not None:
                self.axis, self.axis_source = axis, "estimated-live"
                self.log(f"live axis estimated from {n} views (residual {axis['residual_rms_mm']:.2f} mm)")
                self.recarve_live()
                return self.axis_source
            if n >= 12 and self.coverage >= 0.5 and not getattr(self, "_sil_tried", False):
                self._sil_tried = True                   # plain object: silhouettes (once)
                try:
                    axis, how = self._axis_without_features()
                    self.axis, self.axis_source = axis, "estimated-live"
                    self.recarve_live()
                    return self.axis_source
                except RuntimeError as e:
                    self.log(f"live: {e}")
        if self.axis is None:
            self.axis = predicted_axis(self.calib, self.m, self.plate_px, self.zc)
            self.axis_source = "predicted"
            self.recarve_live()
            return self.axis_source
        return None

    # ------------------------------------------------------------------ plate / frame
    def _base_t(self, axis=None):
        if axis is None and getattr(self, "_plate_t_auto", None) is not None:
            return float(self._plate_t_auto)
        axis = axis or self.axis
        px = self.plate_px
        if not px or axis is None:
            return None
        c = self.calib
        uv = cv2.undistortPoints(np.array([[px]], np.float32), c.K1, c.D1, R=c.R1, P=c.P1).reshape(2)
        d = np.array([(uv[0] - self.m.cx) / self.m.f, (uv[1] - self.m.cy) / self.m.f, 1.0])
        d /= np.linalg.norm(d)
        u, p = np.asarray(axis["u"], float), np.asarray(axis["p"], float)
        b = d @ u
        return float(((d @ p) * b - (u @ p)) / (1 - b * b))

    def _bounds(self):
        """Reconstruction volume in the PLATE frame: (bottom_mm, top_mm, radius_mm) above the plate top.
        reconstruction.volume.* (UI: 'Bottom limit', 'Top limit', 'Radius'); bottom defaults to
        scene.base_offset_mm, radius to hull.search_radius_mm."""
        vc = self.rc.get("volume", {}) or {}
        bottom = vc.get("bottom_mm")
        bottom = float(self.cfg.scene.get("base_offset_mm", 1.0) if bottom is None else bottom)
        top = vc.get("top_mm")
        top = float(2 * float(self.rc.hull.search_half_height_mm) if top is None else top)
        radius = vc.get("radius_mm")
        radius = float(self.rc.hull.search_radius_mm if radius is None else radius)
        return bottom, max(top, bottom + 5.0), radius

    def _search_level(self, p, u, voxel, axis=None, lift=0.0):
        """Search cylinder around the axis: from the bottom to the top limit above the plate when the
        plate is known, else centred on the axis point closest to the cameras. lift: leave out this
        much above the bottom (axis / camera estimation: the base region holds the plate, its
        sparkles and reflections - they must not steer the geometry)."""
        bottom, top, radius = self._bounds()
        bottom += float(lift)
        bt = self._base_t(axis) if (axis is not None or self.axis is not None) else None
        if bt is None:
            H = float(self.rc.hull.search_half_height_mm)
            return Level.cylinder(p, u, voxel, radius, -H, H)
        sg = up_sign(np.asarray(u, float))
        t0, t1 = sorted((bt + sg * (bottom - voxel), bt + sg * (top + voxel)))
        return Level.cylinder(p, u, voxel, radius, t0, t1)

    def _choose_plate(self, level):
        """Configured and detected plate disagree: ask the model. An object rests on the plate, so right
        above the true plate height the model is about as wide as a few millimetres higher. Too low:
        a plate layer (much wider) or only specks (much thinner) sit there. The lowest height that
        fits is used."""
        cands = getattr(self, "_plate_candidates", None)
        if not cands or not len(level.alive):
            return
        self._plate_candidates = None
        sg = up_sign(level.u)
        t = level.abt(level.alive)[:, 2]
        keep_px = self.plate_px
        ev = []
        for name, px in cands:
            self.plate_px = px
            bt = self._base_t()
            if bt is None:
                continue
            h = (t - bt) * sg
            slab = int(((h >= 0.5) & (h < 3.5)).sum())
            above = int(((h >= 6.0) & (h < 9.0)).sum())
            r = slab / max(above, 1)
            # resting on the plate: the model right above the plate is about as wide as a little higher up.
            # Much wider = a plate layer is left; much thinner = only specks / nothing (the plate is lower).
            ev.append({"name": name, "px": px, "height": bt * sg, "plate_left": not (0.5 <= r <= 1.6),
                       "ratio": round(r, 2)})
        self.plate_px = keep_px
        if not ev:
            return
        # third witness: the model's own base, searched only between the two candidates (+-3 mm)
        hs = [e["height"] for e in ev]
        grid = np.arange(min(hs) - 3.0, max(hs) + 3.0, 0.5)
        hh = t * sg
        slabs = np.array([((hh >= g + 0.5) & (hh < g + 3.5)).sum() for g in grid], float)
        aboves = np.array([((hh >= g + 6.0) & (hh < g + 9.0)).sum() for g in grid], float)
        rr = slabs / np.maximum(aboves, 1)
        fit = (rr >= 0.5) & (rr <= 1.6) & (slabs >= 0.15 * max(slabs.max(), 1))
        if fit.any():
            g = float(grid[np.argmax(fit)])
            ev.append({"name": "model base", "px": None, "height": g, "plate_left": False,
                       "ratio": round(float(rr[np.argmax(fit)]), 2)})
        ok = [e for e in ev if not e["plate_left"]]
        best = min(ok, key=lambda e: e["height"]) if ok else min(ev, key=lambda e: abs(np.log(max(e["ratio"], 1e-3))))
        if best["px"] is None:
            self._plate_t_auto = best["height"] * sg            # _base_t() uses it (axis coordinate)
        else:
            self.plate_px = best["px"]
        self.plate_source = best["name"]
        self.log("  plate: " + ", ".join(f"{e['name']} {'does not fit the model base' if e['plate_left'] else 'fits the model base'} "
                                         f"(width ratio {e['ratio']})" for e in ev) + f" -> {best['name']} plate used")
        (self.registration.setdefault("plate", {}))["used"] = best["name"]

    def _above_plate(self, level):
        bt = self._base_t()
        if bt is None:
            return None
        t = level.abt(level.alive)[:, 2]
        bottom, top, _ = self._bounds()
        h = (t - bt) * up_sign(level.u)
        return (h >= bottom) & (h <= top)

    def check_plate(self, axis=None):
        """Find the plate's top surface in the empty-plate background picture (its rim is a circle
        around the axis) and compare it with scene.plate_center_px. A wrong/missing plate position
        leaves the plate, its sparkles and the object's mirror image in the model (a 'skirt'), or
        cuts the object's bottom off - so it is checked on every scan."""
        axis = axis if axis is not None else self.axis
        if self._plate_checked or axis is None:
            return
        self._plate_checked = True
        keep_axis, self.axis = self.axis, axis
        try:
            self._check_plate()
        finally:
            self.axis = keep_axis

    def _check_plate(self):
        mode = str(self.cfg.scene.get("plate_detect", "auto")).lower()
        if mode == "off":
            return
        try:
            found = self._detect_plate_rim()
        except Exception as e:  # noqa: BLE001  (detection is a safety net, never fatal)
            self.log(f"  plate check skipped: {e}")
            return
        if found is None:
            if self.plate_px is None:
                self.log("  plate: not visible in the background picture and not set - the model's bottom is "
                         "taken as the plate (set it in SETUP > Scene for best results)")
            return
        h_rim, radius, score, px_auto = found
        info = {"detected_px": [round(float(px_auto[0]), 1), round(float(px_auto[1]), 1)],
                "radius_mm": round(float(radius), 1), "score": round(float(score), 2), "configured_px": self.plate_px}
        sg = up_sign(np.asarray(self.axis["u"], float))
        bt = self._base_t() if self.plate_source == "configured" else None
        if bt is not None:
            diff = h_rim - bt * sg
            info["difference_mm"] = round(float(diff), 1)
            tol = float(self.cfg.scene.get("plate_tolerance_mm", 2.5))
            if abs(diff) <= tol:
                self.log(f"  plate: configured position confirmed by the picture ({diff:+.1f} mm)")
                info["used"] = "configured"
            elif mode == "auto":
                self.log(f"  plate: the configured position is {abs(diff):.0f} mm {'below' if diff > 0 else 'above'} "
                         f"the plate seen in the picture -> both are checked against the model")
                self._plate_candidates = [("configured", list(self.plate_px)), ("detected", [float(px_auto[0]), float(px_auto[1])])]
                self.plate_px = [float(px_auto[0]), float(px_auto[1])]
                self.plate_source = "detected"
                info["used"] = "detected"
        elif mode == "auto":
            if self.plate_source != "detected":
                self.log(f"  plate: detected in the background picture at pixel ({px_auto[0]:.0f}, {px_auto[1]:.0f}),"
                         f" radius {radius:.0f} mm")
            self.plate_px = [float(px_auto[0]), float(px_auto[1])]
            self.plate_source = "detected"
            info["used"] = "detected"
        self.registration["plate"] = info

    def _detect_plate_rim(self):
        """(height along the axis (up), radius, score, raw-left pixel of the centre) or None.
        The rim is searched in BOTH cameras: a camera that looks down on the plate sees its whole
        ellipse (strong height information), a camera at plate level sees only a line."""
        src = self.bg_dir / "view_000" if self.bg_per_view else self.bg_dir
        bL, bR, _ = load_pair(src)
        imgs = self._matched_pair(bL, bR)
        u = np.asarray(self.axis["u"], float)
        p = np.asarray(self.axis["p"], float)
        sg = up_sign(u)
        e1, e2 = axis_basis(u)
        ang = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
        H_ = float(self.rc.hull.search_half_height_mm)
        hs = np.arange(-H_, H_ * 0.5, 1.0)
        Rs = np.arange(30.0, float(self.rc.hull.search_radius_mm) + 1, 2.0)
        Ss = []
        for img, P in zip(imgs, (self.m.P1, self.m.P2)):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            valid = cv2.erode((gray > 3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
            gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
            Hh, Ww = g.shape
            S = np.zeros((len(hs), len(Rs)), np.float32)
            for i, h in enumerate(hs):
                c = p + (h * sg) * u
                X = c[None, None] + Rs[:, None, None] * ring[None]          # (nR, na, 3)
                Xh = np.concatenate([X, np.ones(X.shape[:2] + (1,))], axis=2) @ P.T
                z = Xh[..., 2]
                with np.errstate(all="ignore"):
                    uu, vv = Xh[..., 0] / z, Xh[..., 1] / z
                ok = (z > 1) & (uu > 2) & (uu < Ww - 3) & (vv > 2) & (vv < Hh - 3)
                if not ok.any():
                    continue
                ui, vi = np.clip(np.nan_to_num(uu), 0, Ww - 1).astype(int), np.clip(np.nan_to_num(vv), 0, Hh - 1).astype(int)
                ok &= valid[vi, ui]
                tx, ty = np.gradient(uu, axis=1), np.gradient(vv, axis=1)
                n = np.hypot(tx, ty) + 1e-9
                gn = np.abs(gx[vi, ui] * (-ty / n) + gy[vi, ui] * (tx / n))
                gn = np.where(ok, gn, np.nan)
                enough = ok.sum(1) >= 0.5 * len(ang)
                with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore")
                    med = np.nanmedian(gn, axis=1)
                S[i] = np.where(enough & np.isfinite(med), med, 0)
            Ss.append(S)
        # both cameras must see the rim: geometric mean (one camera's stray edge cannot win alone)
        S = np.sqrt(Ss[0] * Ss[1]) if len(self.sides) == 2 else Ss[0]
        if S.max() <= 0:
            return None
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        best = float(S[i, j])
        base = float(np.median(S[S > 0]))
        if best < 12.0 or best < 3.0 * base:
            return None
        # top and bottom rim of a thick plate share the radius: the plate TOP is the upper one
        same_r = np.abs(Rs - Rs[j]) <= 4
        cand = [(hs[a], Rs[b]) for a in range(len(hs)) for b in np.nonzero(same_r)[0]
                if S[a, b] >= 0.7 * best and abs(hs[a] - hs[i]) <= 25]
        h_top = max(c_[0] for c_ in cand)
        c3 = p + (h_top * sg) * u
        raw = cv2.projectPoints((self.calib.R1.T @ c3).reshape(1, 3), np.zeros(3), np.zeros(3),
                                self.calib.K1, self.calib.D1)[0].reshape(2)
        return float(h_top), float(Rs[j]), best, raw

    def _plate_guard(self, level, keep, poses):
        """Remove a rotating TEXTURED plate that survived carving (the 'skirt').

        A plate with a pattern turns with the object, so in every view it differs from the
        background picture and is outlined as 'object'; being a disc around the axis it is
        consistent with every view and survives carving - a wide flat layer under the object.
        It is recognised by (1) shape: a layer at the very bottom, clearly wider than the object
        just above it, and (2) material: where that layer is seen, the photo shows the SAME kind of
        colours as the empty plate in the background picture (a wide object base does not).
        scene.plate_guard: auto (default) | off."""
        if str(self.cfg.scene.get("plate_guard", "auto")).lower() == "off" or len(level.alive) < 500:
            return keep
        kk = np.ones(len(level.alive), bool) if keep is None else keep.copy()
        abt = level.abt(level.alive[kk])
        sg, vox = up_sign(level.u), level.voxel
        h = abt[:, 2] * sg
        r = np.hypot(abt[:, 0], abt[:, 1])
        h0, H = float(h.min()), float(h.max() - h.min())
        if H < 15:
            return keep
        sl = np.floor((h - h0) / vox).astype(int)
        ns = sl.max() + 1
        cnt = np.bincount(sl, minlength=ns).astype(float)
        r95 = np.zeros(ns)
        order = np.argsort(sl, kind="stable")
        bounds = np.searchsorted(sl[order], np.arange(ns + 1))
        for i in range(ns):
            seg = r[order[bounds[i]:bounds[i + 1]]]
            r95[i] = np.percentile(seg, 95) if len(seg) else 0.0
        best = None
        ref_n = max(3, int(round(12.0 / vox)))
        for c in range(1, min(ns - ref_n - 2, int(min(40.0, 0.45 * H) / vox) + 1)):
            ref = slice(c + 1, c + 1 + ref_n)
            a_ref, r_ref = np.median(cnt[ref]), np.median(r95[ref])
            if a_ref <= 0:
                continue
            below = slice(0, c)
            wide = (cnt[below].max() >= 1.5 * a_ref) or (r95[below].max() >= r_ref + 8.0)
            narrow_now = cnt[c] <= 1.3 * a_ref and r95[c] <= r_ref + 4.0
            if wide and narrow_now:
                best = (c, r_ref)                      # the FIRST narrowing above the wide layer
                break
        if best is None:
            return keep
        c, r_ref = best
        cut = h0 + c * vox
        ring = (h < cut) & (r > r_ref + 3.0)
        if ring.sum() < 30:
            return keep
        # material check: the ring's pixels in the photos vs the same pixels in the background picture
        X = level.p + abt[ring][:, :1] * level.e1 + abt[ring][:, 1:2] * level.e2 + abt[ring][:, 2:3] * level.u
        X = X[np.random.default_rng(0).choice(len(X), min(len(X), 4000), replace=False)]
        hv, hb = np.zeros(512), np.zeros(512)
        step = max(1, len(self.views) // 12)
        for v, T in list(zip(self.views, poses))[::step]:
            Ti = np.linalg.inv(T)
            uu, vv, z = self.m.project(X @ Ti[:3, :3].T + Ti[:3, 3])
            zc = (level.p @ Ti[:3, :3].T + Ti[:3, 3])[2]          # the axis' distance
            hh, ww = v["Lr"].shape[:2]
            # only the near half of the ring: the far half is hidden behind the object
            ok = (z > 0) & (z < zc - r_ref) & (uu >= 0) & (uu < ww - 1) & (vv >= 0) & (vv < hh - 1)
            if ok.sum() < 10:
                continue
            ui, vi = uu[ok].astype(int), vv[ok].astype(int)
            bg = self._extractor(v["index"]).bg[0][0]
            lab = cv2.cvtColor(v["Lr"], cv2.COLOR_BGR2LAB)
            for img, acc in ((lab[vi, ui].astype(float), hv), (bg[vi, ui], hb)):
                q = np.clip((img / 256.0 * 8).astype(int), 0, 7)
                np.add.at(acc, q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], 1)
        if hv.sum() < 30 or hb.sum() < 30:
            return keep
        sim = float(np.minimum(hv / hv.sum(), hb / hb.sum()).sum())
        self.registration["plate_guard"] = {"layer_mm": round(c * vox, 1), "object_radius_mm": round(float(r_ref), 1),
                                            "plate_similarity": round(sim, 3)}
        if sim < float(self.cfg.scene.get("plate_guard_similarity", 0.55)):
            self.log(f"  bottom layer ({c * vox:.0f} mm, wider than the object) looks like part of the object "
                     f"(colour match with the plate {sim:.2f}) -> kept")
            return keep
        idx = np.nonzero(kk)[0]
        kk[idx[h < cut + float(self.cfg.scene.get("base_offset_mm", 1.0))]] = False
        self._plate_t_auto = cut * sg                  # plate top = the object frame's z = 0
        self.log(f"  rotating plate detected under the object ({c * vox:.0f} mm layer, colour match {sim:.2f}) "
                 "-> removed. Set the plate position (SETUP > Scene) to avoid this check.")
        return kk

    def _object_frame(self, mesh):
        u, p = np.asarray(self.axis["u"]), np.asarray(self.axis["p"])
        bt = self._base_t()
        if bt is None:                                  # lowest point of the model
            V = np.asarray(mesh.vertices)
            h = (V - p) @ (u * up_sign(u))
            bt = float(h.min()) * up_sign(u)
        return object_frame(self.axis, p + bt * u)

    def working_volume(self):
        """The reconstruction volume in the object frame (z up from the plate top), mm."""
        if self.axis is None:
            return None
        bottom, top, radius = self._bounds()
        return {"radius": radius, "z0": bottom, "z1": top}

    def _colour_weights(self):
        a = np.mean([v["sharp"][0] for v in self.views]) if self.views else 1
        b = np.mean([v["sharp"][1] for v in self.views]) if self.views else 1
        mx = max(a, b, 1e-6)
        return (a / mx, b / mx)

    # ------------------------------------------------------------------ stereo (lazy)
    def _depth_map(self, Lr, Rr, sl, roi):
        rc = self.rc
        gl = preprocess_for_matching(Lr, rc.preprocess)
        gr = preprocess_for_matching(Rr, rc.preprocess)
        disp, valid = self.m.disparity(gl, gr, roi)
        disp, valid = clean_disparity(disp, valid, rc.disparity_filter)
        Z, ok = self.m.depth(disp, valid)
        ok &= morph(sl, int(rc.silhouette.stereo_erode_px), cv2.erode)
        Z[~ok] = 0
        self._last_gr = gr
        return Z, ok, disp, gl

    def _stereo(self, v):
        if v["stereo"] is not None:
            return v["stereo"]
        rc = self.rc
        sl = v["sil"][0]
        roi = bbox(sl, 8, sl.shape)
        if roi is None:
            gl = preprocess_for_matching(v["Lr"], rc.preprocess)
            v["stereo"] = {"pts": np.zeros((0, 3)), "rgb": np.zeros((0, 3)), "feat": detect_features(
                gl, sl, np.zeros(sl.shape, np.float32), self.m, rc.axis.features), "disp": None, "ok": None}
            return v["stereo"]
        Z, ok, disp, gl = self._depth_map(v["Lr"], v["Rr"], sl, roi)
        mf = self.rc.get("multiframe", {}) or {}
        if mf.get("stereo", False):
            # multi-frame stereo: a depth map per raw frame, per-pixel median, unstable pixels dropped
            Ls, Rs = load_raw_frames(self.session / f"view_{v['index']:03d}")
            if len(Ls) >= 3:
                Zs = [Z] + [self._depth_map(*self._matched_pair(a, b), sl, roi)[0] for a, b in zip(Ls, Rs)]
                Zs = np.where(np.stack(Zs) > 0, np.stack(Zs), np.nan)
                with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore")
                    med = np.nanmedian(Zs, 0)
                    iqr = np.nanpercentile(Zs, 75, 0) - np.nanpercentile(Zs, 25, 0)
                ok = (np.isfinite(Zs).sum(0) >= 0.6 * len(Zs)) & (iqr < float(mf.get("stereo_max_iqr_mm", 2.0)))
                Z = np.where(ok, np.nan_to_num(med), 0).astype(np.float32)
        gr = getattr(self, "_last_gr", None) if rc.axis.get("keypoint_stereo", True) else None
        vv, uu = np.nonzero(ok)
        v["stereo"] = {"pts": self.m.backproject(uu, vv, Z[vv, uu]),
                       "rgb": v["color"][vv, uu][:, ::-1] / 255.0,
                       "feat": detect_features(gl, sl, Z, self.m, rc.axis.features, gray_r=gr, mask_r=v["sil"][1],
                                               contrast=float(rc.axis.get("sift_contrast", 0.04))),
                       "disp": disp, "ok": ok}
        return v["stereo"]

    # ------------------------------------------------------------------ axis
    def axis_coherence(self, axis, voxel=3.0):
        """Silhouette coherence (mean IoU) of a candidate axis with the current views."""
        hc = self.rc.hull
        p, u = np.asarray(axis["p"]), np.asarray(axis["u"])
        lev = self._search_level(p, u, voxel, axis, lift=float(self.rc.axis.get("base_lift_mm", 10.0)))
        step = max(1, len(self.views) // 12)
        vs = self.views[::step]
        mats = view_matrices([self._pose(v, axis) for v in vs], self.m, self.sides)
        masks = [mk for v in vs for mk in self._masks(v, int(hc.silhouette_tolerance_px) + self._foot(voxel))]
        score, ious, _ = coherence(lev.X, mats, masks, voxel, self.m.f, self.zc, int(hc.max_misses) + 1)
        return score, ious

    def _plate_circle_axis(self, axis):
        """Fit the plate's rim (a circle around the axis) in the averaged empty-plate pictures of both
        cameras - independent of the object. The fitted circle (normal = axis direction, centre = a
        point on the axis) competes with the given axis on silhouette agreement; the better one is
        kept, so this can only help. The fit is drawn in plate_fit.jpg for checking."""
        if not self.rc.axis.get("plate_circle", True) or len(self.sides) < 2:
            return axis
        try:
            from .plate import PlateFinder
            u0, p0 = np.asarray(axis["u"], float), np.asarray(axis["p"], float)
            pf = PlateFinder(self.m, self.bg_dir, self.bg_per_view)
            H_ = float(self.rc.hull.search_half_height_mm)
            fit = pf.fit(u0, p0, up_sign(u0), h_range=(-H_, H_ * 0.5),
                         r_range=(30.0, float(self.rc.hull.search_radius_mm)), log=self.log)
            if fit is None or fit["contrast"] < 3.0 or fit["tilt_vs_start_deg"] > 8.0:
                self.log("  plate circle: rim not clear in the empty-plate pictures - not used")
                return axis
            self._plate_fit = (pf, fit)
            cand = dict(axis, p=[float(x) for x in fit["centre"]], u=[float(x) for x in fit["normal"]])
            c_old, c_new = self.axis_coherence(axis)[0], self.axis_coherence(cand)[0]
            better = c_new > c_old + 0.002
            self.log(f"  silhouette agreement: current axis {c_old:.3f} vs plate circle {c_new:.3f}"
                     f" -> {'plate circle' if better else 'current axis'}")
            self.registration["plate_circle"] = {
                "radius_mm": round(fit["radius_mm"], 1), "rim_contrast": round(fit["contrast"], 1),
                "tilt_vs_axis_deg": round(fit["tilt_vs_start_deg"], 2), "agreement_axis": round(c_old, 4),
                "agreement_plate": round(c_new, 4), "used": bool(better)}
            return cand if better else axis
        except Exception as e:  # noqa: BLE001  (a cross-check must never break a scan)
            self.log(f"  plate circle skipped: {e}")
            return axis

    def _write_plate_overlay(self, path):
        """plate_fit.jpg: the detected plate rim on both cameras' empty-plate pictures (for checking)."""
        try:
            pf_fit = getattr(self, "_plate_fit", None)
            if pf_fit is None and self.axis is not None and len(self.sides) == 2:
                from .plate import PlateFinder
                u0, p0 = np.asarray(self.axis["u"], float), np.asarray(self.axis["p"], float)
                pf = PlateFinder(self.m, self.bg_dir, self.bg_per_view)
                H_ = float(self.rc.hull.search_half_height_mm)
                fit = pf.fit(u0, p0, up_sign(u0), h_range=(-H_, H_ * 0.5),
                             r_range=(30.0, float(self.rc.hull.search_radius_mm)), log=lambda m: None)
                if fit is not None and fit["contrast"] >= 3.0:
                    pf_fit = (pf, fit)
            if pf_fit is not None:
                pf_fit[0].overlay(pf_fit[1], path)
        except Exception:  # noqa: BLE001
            pass

    def _check_depth_range(self):
        """How far the object really is, from the two cameras' outlines (disparity of their left and
        right edges, row by row). A depth range that does not contain it (a wrong setting, a moved
        rig) would make the axis search and stereo look in the wrong place: it is replaced."""
        if getattr(self, "_depth_checked", False) or len(self.sides) < 2:
            return
        self._depth_checked = True

        def main_part(m):
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            if n <= 1:
                return None
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            return lab == k

        zs, widths = [], []
        for v in self.views:
            L, R = main_part(v["sil"][0]), main_part(v["sil"][1])
            if L is None or R is None:
                continue
            rows = np.nonzero(L.any(1) & R.any(1))[0][::3]
            if len(rows) < 15:
                continue
            ds = []
            for r in rows:
                a, b = np.nonzero(L[r])[0], np.nonzero(R[r])[0]
                ds.append(0.5 * ((a.min() - b.min()) + (a.max() - b.max())))
                widths.append(a.max() - a.min())
            d = float(np.median(ds)) - float(self.calib.d_offset)
            if d > 1:
                zs.append(float(self.calib.fB) / d)
        if len(zs) < 4:
            return
        z0 = float(np.median(zs))
        half = max(80.0, 0.75 * float(np.percentile(widths, 90)) * z0 / float(self.m.f)) + 40.0
        lo, hi = (float(x) for x in self.rc.depth_range_mm)
        if lo + 0.25 * half <= z0 <= hi - 0.25 * half:
            return
        new = [float(np.floor(z0 - half)), float(np.ceil(z0 + half))]
        self.log(f"  object distance from the outlines: {z0:.0f} mm - outside the depth range {lo:.0f}-{hi:.0f} mm in "
                 f"the settings -> using {new[0]:.0f}-{new[1]:.0f} mm (fix reconstruction.depth_range_mm or run AUTO-SETUP)")
        dict.__getitem__(self.cfg, "reconstruction")["depth_range_mm"] = new
        self.rc = self.cfg.reconstruction
        self.zc = float(np.mean(new))
        from .stereo import StereoMatcher as _SM
        self.m = _SM(self.calib, self.rc)
        self.P2_raw = self.m.P2.copy()
        self._apply_rig()
        for v in self.views:
            v["stereo"] = None
        self.registration["depth_range_corrected"] = new

    def ensure_axis(self, force_estimate=False):
        """Make sure a valid axis is available (cached+validated, or estimated)."""
        self._check_depth_range()
        ac = self.rc.axis
        if self.axis is not None and self.axis_source == "estimated" and not force_estimate:
            return self.axis                         # already estimated from this scan
        if str(ac.get("mode", "auto")).lower() == "estimate":
            force_estimate = True
        if self.axis_source in ("predicted", "estimated-live"):
            force_estimate = True                    # live guesses: estimate properly with all views
            self.axis = None
        if self.axis is not None and self.axis_source == "cache" and not force_estimate:
            t0 = time.perf_counter()
            stored = self.axis.get("coherence")
            score, _ = self.axis_coherence(self.axis)
            self.axis["coherence"] = score
            self.log(f"Cached turntable axis: silhouette coherence {score:.3f} "
                     f"({time.perf_counter() - t0:.2f} s)")
            # valid when good in absolute terms, or as good as when it was measured (some objects
            # never reach the absolute value: thin, shiny, dark) - re-estimating costs ~10-30 s
            if score >= float(ac.cache_min_coherence) or \
                    (stored is not None and score >= float(stored) - float(ac.get("cache_drop", 0.03))):
                if score < float(ac.cache_min_coherence):
                    self.axis["coherence"] = max(score, float(stored) - float(ac.get("cache_drop", 0.03)))
                return self.axis
            self.log(f"  coherence below {ac.cache_min_coherence} -> the rig may have moved; re-estimating")
            self.right_correction = None
            self._apply_rig()
        t0 = time.perf_counter()
        axis, pairs = self._estimate_once()
        if axis is not None and self.plate_px is None:
            # no plate set: find it now from the feature axis, so the plate region never steers the
            # silhouette refinement; checked again with the final axis
            self.check_plate(axis)
            self._plate_checked = False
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
                self.P2_raw = self.m.P2.copy()
                self._apply_rig()
                for v in self.views:
                    v["stereo"] = None
                axis2, pairs2 = self._estimate_once()
                if axis2 is not None:
                    axis, pairs = axis2, pairs2
        if axis is None:
            if self.axis is not None:
                self.log("  not enough texture to re-estimate - keeping the cached axis")
                return self.axis
            axis, how = self._axis_without_features()
            axis = self._plate_circle_axis(axis)
            self.axis, self.axis_source = axis, how
            self.axis["coherence"] = self.axis_coherence(self.axis)[0]
            if self.axis["coherence"] >= float(ac.cache_min_coherence):
                self.save_axis_cache()
            self.coarse = self.live = None
            return self.axis
        self.log(f"Axis estimated from {axis['pairs_used']} view pairs, residual "
                 f"{axis['residual_rms_mm']:.2f} mm ({time.perf_counter() - t0:.1f} s)")
        if axis["pairs_used"] < max(6, len(self.views) // 3):
            # too few textured view pairs: the feature axis is weak - also try silhouettes, keep the better
            self.log(f"  only {axis['pairs_used']} view pairs matched (little texture) -> cross-checking with the "
                     "silhouette axis search")
            try:
                alt, how = self._axis_without_features()
                c_feat, c_alt = self.axis_coherence(axis)[0], self.axis_coherence(alt)[0]
                self.log(f"  silhouette agreement: features {c_feat:.3f} vs {how} {c_alt:.3f}")
                if c_alt > c_feat:
                    axis = dict(alt, pairs_used=axis["pairs_used"])
            except RuntimeError as e:
                self.log(f"  {e}")
        axis = self._plate_circle_axis(axis)
        if ac.silhouette_refine:
            axis = self._refine_axis(axis)
        self.axis, self.axis_source = axis, "estimated"
        self.pairs = pairs
        if ac.get("bundle_adjust", True):
            for _ in range(int(ac.get("bundle_passes", 3))):   # axis + true view angles; repeated from
                self.refine_angles()                 # the improved start until it settles
        if ac.get("self_calibrate", False):
            self.self_calibrate()
        self.axis["coherence"] = self.axis_coherence(self.axis)[0]
        if axis["pairs_used"] >= max(4, len(self.views) // 3) or \
                self.axis["coherence"] >= float(ac.cache_min_coherence):
            self.save_axis_cache()
        self.coarse = self.live = None              # live grid was built on another axis
        return self.axis

    def _axis_without_features(self):
        """The object has (almost) no texture: find the axis from the silhouettes alone."""
        self.log("  object has too little texture for feature matching -> finding the axis from the "
                 "silhouettes alone (works for plain objects; set scene.plate_center_px for best results)")
        px = self.plate_px
        c = self.calib
        auto = self._auto_plate_uv()
        suspicious = False
        if px:
            uv = cv2.undistortPoints(np.array([[px]], np.float32), c.K1, c.D1, R=c.R1, P=self.m.P1).reshape(2)
            if auto is not None and np.hypot(*(uv - auto)) > 60:
                self.log(f"  scene.plate_center_px is {np.hypot(*(uv - auto)):.0f} px away from where the object stands "
                         "-> also trying positions found in the pictures (re-run SETUP > Scene to fix the setting)")
                suspicious = True
            tries = [(uv, True)]
        else:
            suspicious = True
            tries = []
        if suspicious and auto is not None:
            # where the object stands is known well sideways; the plate's height in the picture less so
            tries += [(auto + np.array([0.0, dy]), True) for dy in (0.0, -20.0, -40.0, 20.0)]
        if not tries:
            tries = [(np.array([self.m.cx, self.m.cy * 1.3]), False)]
        bottom, top, radius = self._bounds()
        best = (None, {"iou": -1.0})
        for uv, known in tries:
            ax, inf = silhouette_axis([v["sil"] for v in self.views], [v["angle"] for v in self.views],
                                      self.m.P1, self.m.P2, uv, self.rc.depth_range_mm, min(radius, 160.0),
                                      min(top, 400.0), plate_known=known, log=self.log)
            if ax is not None and inf.get("iou", 0) > best[1].get("iou", -1):
                best = (ax, inf)
            if ax is not None and not suspicious:
                break
        if best[0] is None and not suspicious and auto is not None:
            ax, inf = silhouette_axis([v["sil"] for v in self.views], [v["angle"] for v in self.views],
                                      self.m.P1, self.m.P2, auto, self.rc.depth_range_mm, min(radius, 160.0),
                                      min(top, 400.0), plate_known=True, log=self.log)
            best = (ax, inf)
        axis, info = best
        if len(tries) > 1 and axis is not None:
            self.log(f"  silhouette axis: best agreement {info.get('iou'):.3f} of {len(tries)} starting positions")
        self.registration["silhouette_axis"] = info
        if axis is None:
            raise RuntimeError(
                "AXIS_NOT_FOUND: the turntable axis could not be found - the object has no texture for "
                "feature matching and its outlines do not agree on any axis. Check that "
                "scene.plate_center_px marks the plate centre (SETUP > Scene), that the calibration is GOOD, "
                "and that the object is fully inside the picture. Or scan a printed/textured object once: "
                "the axis is then saved and used for every later scan.")
        return axis, "silhouettes"

    def _auto_plate_uv(self):
        """Where the object stands, from its outlines over the whole turn (rectified left pixels):
        sideways, the mean outline centre over a full turn lies on the turntable axis; in height, the
        object rests on the plate at the bottom of its outline. Only the main part of each outline is
        used (wall patches from light changes are ignored). Independent of any clicked setting."""
        cx, bottoms = [], []
        for v in self.views:
            m = v["sil"][0].astype(np.uint8)
            n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
            if n <= 1:
                continue
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[k, cv2.CC_STAT_AREA] < 200:
                continue
            ys, xs = np.nonzero(lab == k)
            cx.append(float(xs.mean()))
            bottoms.append(float(np.percentile(ys, 97)))
        if len(cx) < 4:
            return None
        return np.array([float(np.mean(cx)), float(np.median(bottoms))])

    def save_axis_cache(self):
        data = {k: v for k, v in self.axis.items()}
        data["calib_fingerprint"] = self.fingerprint
        data["right_correction"] = self.right_correction
        self.cache_path.write_text(json.dumps(data, indent=2,
                                              default=lambda o: o.tolist() if hasattr(o, "tolist") else o))

    def refine_angles(self, keep_axis=False):
        """Turntable bundle adjustment: true per-view angles (and a polished axis) from the
        feature matches. Per scan: angles are not a rig property (slip, backlash)."""
        for v in self.views:
            self._stereo(v)
        ac = self.rc.axis
        matches = collect_matches([v["stereo"]["feat"] for v in self.views], gaps=(1, 2, 3, 4),
                                  ratio=float(ac.ratio), ransac_mm=float(ac.ransac_mm),
                                  min_inliers=int(ac.min_inliers))
        axis, th, info = refine_turntable([v["angle"] for v in self.views], self.axis, self.m.P1, matches,
                                          prior_deg=float(ac.get("angle_prior_deg", 2.0)), log=self.log)
        self.registration["bundle_adjustment"] = info
        if info.get("applied"):
            if not keep_axis:                        # a cached axis is tied to its camera correction
                self.axis = axis
            for v, a in zip(self.views, th):
                v["angle_ref"] = float(a)
            self.registration["view_angles_deg"] = [round(float(a), 3) for a in th]

    def self_calibrate(self):
        """Make both cameras agree on the silhouettes (axis + right-camera correction)."""
        hc = self.rc.hull
        p, u = np.asarray(self.axis["p"]), np.asarray(self.axis["u"])
        lev = self._search_level(p, u, 3.0, lift=float(self.rc.axis.get("base_lift_mm", 10.0)))
        self._carve(lev, self.views, [self._pose(v) for v in self.views], loose=2)
        if len(lev.alive) < 200 or len(self.sides) < 2:
            return
        self.right_correction = None
        self._apply_rig()
        cand = lev.X[lev.alive]
        if len(cand) > 20_000:                           # plenty for the agreement score, and fast
            cand = cand[np.random.default_rng(0).choice(len(cand), 20_000, replace=False)]
        axis, corr, info = self_calibrate(self.views, lambda v, s: v["sil"][s],
                                          [v.get("angle_ref", v["angle"]) for v in self.views], self.axis,
                                          self.m.P1, self.P2_raw, cand,
                                          n_views=int(self.rc.axis.get("self_calibrate_views", 12)),
                                          max_evals=int(self.rc.axis.get("self_calibrate_evals", 300)), log=self.log)
        self.registration["self_calibration"] = info
        if corr is not None:
            self.axis, self.right_correction = axis, corr
            self._apply_rig()

    def _estimate_once(self):
        for v in self.views:
            self._stereo(v)
        fviews = [{"index": v["index"], "angle": v["angle"], "feat": v["stereo"]["feat"]} for v in self.views]
        return estimate_axis(fviews, self.rc.axis)

    def _object_depth_span(self, axis, voxel=4.0):
        """Nearest/farthest distance of the carved object from the cameras (mm)."""
        hc = self.rc.hull
        p, u = np.asarray(axis["p"]), np.asarray(axis["u"])
        lev = self._search_level(p, u, voxel, axis)
        poses = [self._pose(v, axis) for v in self.views]
        self._carve(lev, self.views, poses, loose=1)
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
        lev = self._search_level(p0, u0, vox, {"u": u0, "p": p0, "sign": axis["sign"]}, lift=float(self.rc.axis.get("base_lift_mm", 10.0)))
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
    def _carve_volume(self, poses):
        """coarse -> final, each level carved with ALL views, shrinking"""
        hc = self.rc.hull
        p, u = np.asarray(self.axis["p"]), np.asarray(self.axis["u"])
        coarse = self._search_level(p, u, float(hc.coarse_voxel_mm))
        self._carve(coarse, self.views, poses, loose=1, final=True)
        if len(coarse.alive) == 0:
            raise RuntimeError("visual hull is empty - silhouettes disagree (check debug images / axis)")
        factor = max(1, int(round(coarse.voxel / float(hc.voxel_mm))))
        final = coarse.subdivide(factor, dilate=1, inner_margin=int(hc.get("octree_margin", 2)))
        n_cams = len(self.views) * len(self.sides)
        if final.inner is not None and final.inner.any():
            inner = np.nonzero(final.inner)[0]
            final.alive = np.nonzero(~final.inner)[0]           # carve only the shell
            self._carve(final, self.views, poses, final=True)
            final.seen[inner] = n_cams
            final.alive = np.union1d(final.alive, inner)
        else:
            self._carve(final, self.views, poses, final=True)
        min_seen = int(float(hc.min_seen_fraction) * n_cams)
        final.alive = final.alive[final.seen[final.alive] >= min_seen]
        return final

    def _open_confirmed_holes(self, level, poses):
        """See-through openings (handles, slots, the gap of a hole punch).
        Every view proposes openings: pixels inside the outline that show the empty-plate background
        at noise level. A voxel is 'seen through' when at least hole_min_votes camera views (and
        hole_min_fraction of the views that see it) look through it. An opening of a view is then
        confirmed when most of it lies over such voxels, and only confirmed openings are cut out of
        that view's outline. This is the voting idea of the probabilistic / robust visual hull
        (Franco & Boyer 2005; Laurentini 1994): one view alone can never remove volume."""
        hc = self.rc.hull
        idx = level.alive
        if not len(idx):
            return 0
        X = level.X[idx]
        h, w = self.views[0]["sil"][0].shape
        votes = np.zeros(len(X), np.int32)
        seen = np.zeros(len(X), np.int32)
        sectors = np.zeros((len(X), 12), bool)            # 30-degree sectors of the turn that look through
        proj = []
        for v, T in zip(self.views, poses):
            Ti = np.linalg.inv(T)
            Q = X @ Ti[:3, :3].T + Ti[:3, 3]
            row, vis, thr = [], np.ones(len(X), bool), np.ones(len(X), bool)
            for side in self.sides:
                uu, vv, z = self.m.project(Q, right=side == 1)
                ok = (z > 0) & (uu >= 0) & (uu < w - 0.5) & (vv >= 0) & (vv < h - 0.5)
                ui, vi = np.round(uu).astype(int).clip(0, w - 1), np.round(vv).astype(int).clip(0, h - 1)
                H = v.get("holes", (None, None))[side]
                vis &= ok
                thr &= ok & (H[vi, ui] if H is not None else False)
                row.append((ui, vi, ok))
            # a view looks THROUGH a place only when both of its cameras do (stereo consistency):
            # a plain label seen as 'backdrop' by the soft camera shows its print to the sharp one
            seen += vis
            votes += thr
            sectors[:, int((float(v["angle"]) % 360.0) // 30.0) % 12] |= thr
            proj.append(row)
        k_min = int(hc.get("hole_min_votes", 3))
        frac = float(hc.get("hole_min_fraction", 0.1))
        through = (votes >= k_min) & (votes >= frac * np.maximum(seen, 1))
        # a real opening goes THROUGH the object: it is seen through from roughly opposite sides of the
        # turn (120-240 degrees apart). A light print or a recess faces one side only.
        opposite = np.zeros(len(X), bool)
        for b in range(12):
            far = np.zeros(len(X), bool)
            for k in range(4, 9):
                far |= sectors[:, (b + k) % 12]
            opposite |= sectors[:, b] & far
        # one-sided (a low slot seen through only from one side, the cameras look down): it needs clearly
        # more support. Measured: light prints on a box got <= 6 views / <= 14 %, the gap of a hole punch 6-9 / 17-22 %.
        strong = (votes >= int(hc.get("hole_one_sided_votes", 6))) & \
                 (votes >= float(hc.get("hole_one_sided_fraction", 0.15)) * np.maximum(seen, 1))
        through &= opposite | strong
        if not through.any():
            return 0
        share = float(through.mean())
        if share > float(hc.get("hole_max_fraction", 0.25)):
            # openings would remove a large part of the object: far more likely that something light
            # behind the object's surface resembles the backdrop than a real hole - keep it closed
            self.log(f"  see-through openings: would remove {share * 100:.0f}% of the object -> not trusted, "
                     "kept closed (hull.hole_max_fraction)")
            return 0
        rad = max(1, int(round(0.6 * self.m.f * level.voxel / max(self.zc, 1.0))))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        opened = 0
        for v, row in zip(self.views, proj):
            sil = list(v["sil"])
            for k, side in enumerate(self.sides):
                H = v.get("holes", (None, None))[side]
                if H is None:
                    continue
                ui, vi, ok = row[k]
                P = np.zeros((h, w), np.uint8)
                sel = ok & through
                P[vi[sel], ui[sel]] = 1
                P = cv2.dilate(P, ker) > 0
                n, lab = cv2.connectedComponents(H.astype(np.uint8), connectivity=8)
                for c in range(1, n):
                    comp = lab == c
                    if (comp & P).sum() >= float(hc.get("hole_confirm", 0.5)) * comp.sum():
                        sil[side] = sil[side] & ~comp
                        opened += 1
            if any(a is not b for a, b in zip(sil, v["sil"])):
                v["sil"] = tuple(sil)
                for key in list(v):                         # cached distance maps / masks are stale
                    if key == "dist" or (isinstance(key, tuple) and key[0] == "mask"):
                        del v[key]
        if opened:
            self.log(f"  see-through openings: {opened} confirmed in the pictures "
                     f"({int(through.sum())} voxels seen through by >= {k_min} views) -> kept open")
            self.registration["openings"] = opened
        return opened

    def finalize(self, out_dir: Path | None = None, save_debug: bool | None = None) -> dict:
        t_all = time.perf_counter()
        rc, hc = self.rc, self.rc.hull
        self._plate_t_auto = None
        if len(self.views) < 4:
            raise RuntimeError("too few usable views")
        self.ensure_axis()
        self.check_plate()
        ac = rc.axis
        if self.axis_source == "cache":
            # rig properties come from the cache; the view angles are measured for THIS scan
            if ac.get("bundle_adjust", True):
                self.refine_angles(keep_axis=self.right_correction is not None)
            if ac.get("self_calibrate", False) and self.right_correction is None \
                    and not self.axis.get("self_calibrated") and len(self.sides) == 2:
                self.self_calibrate()
                self.axis["self_calibrated"] = True
                self.save_axis_cache()
        poses = [self._pose(v) for v in self.views]
        if self.exposure_events:
            nv = len({e[0] for e in self.exposure_events})
            light = sum(1 for e in self.exposure_events if e[2] == "light+tone")
            cams = sorted({"left" if e[1] == 0 else "right" for e in self.exposure_events})
            self.log(f"  NOTE: brightness/colour changed between the empty-plate pass and the object pass in "
                     f"{nv}/{len(self.views)} views ({' + '.join(cams)} camera{'s' if len(cams) > 1 else ''}"
                     f"{', uneven room light' if light else ''}) - compensated. For best results keep the room "
                     "light constant and the camera exposure locked (cameras.auto_exposure: false).")
            self.registration["exposure_compensated_views"] = nv
        t0 = time.perf_counter()
        final = self._carve_volume(poses)
        if hc.get("keep_holes", True) and any(h is not None for v in self.views for h in v.get("holes", ())):
            if self._open_confirmed_holes(final, poses):
                final = self._carve_volume(poses)                # again, with the openings
        self._choose_plate(final)
        keep = self._above_plate(final)
        if keep is not None:
            self.log(f"  plate surface (scene.plate_center_px): removed {int((~keep).sum())} voxels below it")
        keep = self._plate_guard(final, keep, poses)
        self._model_edge_hits(final, keep, poses)
        er = self.edge_report()
        if er:
            self.log("  WARNING: " + er)
        t_carve = time.perf_counter() - t0
        if str(hc.get("carving", "strict")).lower() == "legacy" or not hc.get("subvoxel_surface", True):
            mesh_h = final.mesh(keep, smooth=float(hc.smooth_sigma_vox))
        else:
            dists, hard_ok, _ = self._carve_args(self.views, final.voxel)
            mats = view_matrices(poses, self.m, self.sides)
            # where the SURFACE goes (not which voxels survive): surface_px outside the outline of the
            # (surface_misses+1)-th most restrictive camera. Carving tolerances forgive noise; using
            # them for the surface position too inflates the model by ~1-2 px on every side.
            s_px = float(hc.get("surface_px", hc.get("soft_px", 1.5)))
            s_miss = int(hc.get("surface_misses", hc.max_misses))
            mesh_h = final.mesh_field(lambda X: final.field(X, mats, dists, s_miss, s_px,
                                                            float(hc.get("hard_px", 3.0)), hard_ok),
                                      keep, smooth=float(hc.get("field_smooth_vox", 0.6)))
        if mesh_h is None:
            raise RuntimeError("no surface could be extracted")
        # flat-face correction / stereo surface refinement
        t0 = time.perf_counter()
        cloud = o3d.geometry.PointCloud()
        moved, surf = 0, {"mode": "off"}
        mesh = o3d.geometry.TriangleMesh(mesh_h)
        rf = rc.refine
        mode = str(rf.get("mode", "auto")).lower()
        if mode not in ("auto", "full", "off"):
            mode = "auto"
        if mode != "off":
            pts, cols = [], []
            for v, T in zip(self.views, poses):
                st = self._stereo(v)
                if len(st["pts"]):
                    pts.append(st["pts"] @ T[:3, :3].T + T[:3, 3])
                    cols.append(st["rgb"])
            if pts:
                cloud.points = o3d.utility.Vector3dVector(np.vstack(pts))
                cloud.colors = o3d.utility.Vector3dVector(np.vstack(cols))
                cloud = cloud.voxel_down_sample(float(rf.cloud_voxel_mm))
                if len(cloud.points) > 50:
                    cloud, _ = cloud.remove_statistical_outlier(20, 2.0)
                gate = None
                V = np.asarray(mesh_h.vertices)
                if mode == "auto":
                    sup = rim_support(V, view_matrices(poses, self.m, self.sides),
                                      [v["sil"][s] for v in self.views for s in self.sides],
                                      float(rf.get("rim_eps_px", 1.0)))
                    lo, hi = rf.get("gate_support", [2, 5])
                    gate = support_gate(sup, lo, hi)
                # never 'correct' the base: it touches the plate (stereo sees plate points there) and
                # the bottom face is the plate cut, not an observed surface
                Mo = self._object_frame(mesh_h)
                zb = V @ Mo[2, :3] + Mo[2, 3]                    # height above the base (object frame)
                base_keep = np.clip((zb - float(rf.get("base_margin_mm", 4.0))) / 2.0, 0.0, 1.0)
                gate = base_keep if gate is None else gate * base_keep
                mesh, moved = refine_surface(mesh_h, np.asarray(cloud.points), gate=gate,
                                             max_inward=float(rf.max_inward_mm), max_outward=float(rf.max_outward_mm),
                                             radius=float(rf.radius_mm), min_points=int(rf.min_points),
                                             max_mad=float(rf.get("max_mad_mm", 1.0)),
                                             iterations=int(rf.get("iterations", 3)),
                                             smooth_mm=float(rf.get("smooth_mm", 4.0)), taubin=int(rf.taubin_iters),
                                             deadband=float(rf.get("deadband_mm", 0.5)))
                dev = np.linalg.norm(np.asarray(mesh.vertices) - V, axis=1) if len(mesh.vertices) == len(V) else np.zeros(1)
                surf = {"mode": mode, "stereo_supported_vertices": moved,
                        "corrected_fraction": round(float(np.mean(gate > 0.5)) if gate is not None else 1.0, 3),
                        "mean_correction_mm": round(float(dev.mean()), 3), "max_correction_mm": round(float(dev.max()), 3)}
                self.log(f"  flat-face correction ({mode}): {surf['corrected_fraction'] * 100:.0f}% of the surface "
                         f"eligible, mean shift {surf['mean_correction_mm']:.2f} mm ({time.perf_counter() - t0:.1f} s)")
        t_surface = time.perf_counter() - t0
        w = self._colour_weights()
        t0 = time.perf_counter()
        colour_vertices(mesh, self.views, poses, self.m, w)       # occlusion-aware, 3 cameras blended
        # the raw hull (diagnostic export): nearest colour of the final surface - no second colouring
        Vh, Vm = np.asarray(mesh_h.vertices), np.asarray(mesh.vertices)
        if len(Vm):
            from scipy.spatial import cKDTree
            nn = cKDTree(Vm).query(Vh, k=1)[1]
            mesh_h.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors)[nn])
        # texture atlas for the exports (GLB / OBJ): full photo detail, shown by every viewer
        ec = self.cfg.get("export", {}) or {}
        tex = None
        if ec.get("texture", True):
            try:
                tmesh = o3d.geometry.TriangleMesh(mesh)
                mf = int(ec.get("texture_max_faces", 200_000))
                if len(tmesh.triangles) > mf:
                    tmesh = tmesh.simplify_quadric_decimation(mf)
                    tmesh.remove_unreferenced_vertices()
                    colour_vertices(tmesh, self.views, poses, self.m, w)
                uv, timg = bake_texture(tmesh, self.views, poses, self.m, w, atlas=int(ec.get("texture_size", 2048)),
                                        log=self.log)
                tex = (tmesh, uv, timg)
            except Exception as e:  # noqa: BLE001  (colours are a bonus - never lose the model for them)
                self.log(f"  texture baking skipped: {e}")
        t_colour = time.perf_counter() - t0
        if not len(cloud.points):
            cloud = mesh.sample_points_uniformly(min(200_000, 20 * len(mesh.vertices)))
        M = self._object_frame(mesh_h)
        self.object_frame = M
        for geo in (mesh, mesh_h, cloud) + ((tex[0],) if tex else ()):
            geo.transform(M)
        self.view_camera = self.camera_in_object(M, poses[0])
        ext = mesh.get_axis_aligned_bounding_box().get_extent()
        sl = np.mean([v["sharp"][0] for v in self.views])
        sr = np.mean([v["sharp"][1] for v in self.views])
        agree = [round(float(v.get("agree", 1.0)), 4) for v in self.views]
        report = {"session": str(self.session), "views_used": len(self.views),
                  "axis": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in self.axis.items()},
                  "axis_source": self.axis_source, "hull_voxels": int(len(final.alive)),
                  "carving": str(hc.get("carving", "strict")),
                  "registration": self.registration, "right_correction": self.right_correction,
                  "skipped_views": getattr(self, "skipped", []),
                  "edge_warning": self.edge_report(), "volume_limits_mm": dict(zip(("bottom", "top", "radius"),
                                                                                   self._bounds())),
                  "multiframe": {"frames_per_view": int(max(v.get("frames", 1) for v in self.views)),
                                 "agreement_mean": round(float(np.mean(agree)), 4),
                                 "unreliable_views": [v["index"] for v in self.views
                                                      if v.get("agree", 1.0) < self.mf_min_agree],
                                 "agreement_per_view": agree},
                  "surface": surf, "working_volume": self.working_volume(),
                  "camera_mm": self.view_camera, "plate": self.registration.get("plate"),
                  "object_frame": np.asarray(M).round(6).tolist(),
                  "triangles": len(mesh.triangles), "vertices_refined": moved,
                  "size_mm": {"x": float(ext[0]), "y": float(ext[1]), "height": float(ext[2])},
                  "volume_cm3": mesh_volume_cm3(mesh),
                  "sharpness": {"left": sl, "right": sr},
                  "timings_s": {"views": round(self.timings["views"], 3), "carve": round(t_carve, 3),
                                "surface": round(t_surface, 3), "colour": round(t_colour, 3),
                                "finalize": round(time.perf_counter() - t_all, 3)}}
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            o3d.io.write_triangle_mesh(str(out_dir / "mesh.ply"), mesh)
            o3d.io.write_triangle_mesh(str(out_dir / "mesh_hull.ply"), mesh_h)
            o3d.io.write_point_cloud(str(out_dir / "cloud.ply"), cloud)
            if tex is not None:
                tm, uv, timg = tex
                np.savez_compressed(out_dir / "textured.npz", vertices=np.asarray(tm.vertices, np.float32),
                                    faces=np.asarray(tm.triangles, np.int32), uv=uv.astype(np.float32),
                                    colors=np.asarray(tm.vertex_colors, np.float32))
                cv2.imwrite(str(out_dir / "texture.png"), cv2.cvtColor(timg, cv2.COLOR_RGB2BGR))
            if save_debug if save_debug is not None else rc.save_debug_images:
                self._write_debug(out_dir / "debug")
            self._write_plate_overlay(out_dir / "plate_fit.jpg")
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


def mesh_volume_cm3(mesh):
    """Enclosed volume (cm^3) if the surface is closed, else None. Fast: open3d's is_watertight()
    also runs a self-intersection test that takes tens of seconds on big meshes."""
    F = np.asarray(mesh.triangles)
    if not len(F):
        return None
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    if not np.all(cnt == 2):
        return None
    V = np.asarray(mesh.vertices)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return round(float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0 / 1000.0), 2)


def mesh_to_arrays(mesh):
    """(vertices float32 (n,3), faces uint32 (m,3), colours uint8 (n,3)) for transport."""
    V = np.asarray(mesh.vertices, np.float32)
    F = np.asarray(mesh.triangles, np.uint32)
    C = (np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8) \
        if mesh.has_vertex_colors() else np.full((len(V), 3), 160, np.uint8)
    return V, F, C
