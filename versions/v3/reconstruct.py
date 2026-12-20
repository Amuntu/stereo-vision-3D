#!/usr/bin/env python3
"""
STEP 3 - Reconstruct the scanned object. Only the two cameras are calibrated:
the turntable axis is found automatically and the projector is just a light.

  python reconstruct.py data/scans/cup_20261216-150000
  python reconstruct.py <session> --show
  python reconstruct.py <session> --step 2      # quick test with every 2nd view

Pipeline
  1. per view   rectify -> silhouette (difference to the empty-plate background,
                shadows suppressed) -> SGBM stereo on the object's own texture
                -> disparity clean-up -> depth map + coloured 3D points
  2. axis       SIFT features on the rotating object, 3D from stereo, matched
                between neighbouring views -> rotation axis (cached for plain objects)
  3. hull       silhouettes of all views (left + right cameras) carve a voxel
                volume -> complete closed shape, independent of texture
  4. refine     stereo points pull the hull surface inward where they see the true
                surface; outliers outside the hull are discarded
  5. output     upright object frame: origin on the axis at the object's base,
                +Z up the turntable axis, +X towards the cameras

Outputs in data/output/<session>/
    mesh.ply        refined, coloured mesh            <- main result
    mesh_hull.ply   pure silhouette hull
    cloud.ply       cleaned stereo points
    report.json     axis, per-view statistics, object size
    debug/          per-view  image + silhouette outline | stereo depth
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import open3d as o3d
except ImportError:
    sys.exit("open3d is required: pip install open3d")
from scipy.ndimage import binary_dilation

from scanner.axis_auto import detect_features, estimate_axis, poses_from_axis
from scanner.calib_io import load_stereo
from scanner.config import load_config, path_of
from scanner.hull import Grid, carve, colour_mesh, hull_mesh, refine_axis_by_silhouettes, refine_with_points
from scanner.imaging import colorize_disparity, fuse_frames, imread, imwrite, preprocess_for_matching
from scanner.silhouette import SilhouetteExtractor, bbox
from scanner.stereo import StereoMatcher, clean_disparity, raw_roi_to_rectified

AUTO_AXIS_FILE = "auto_axis.json"
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)


# =============================================================================
#  helpers
# =============================================================================
def load_pair(folder: Path, cfg, refuse=None):
    """Returns (left, right, white_left_or_None)."""
    if refuse and (folder / "raw").exists():
        tf = cfg.scan.get("trimmed_fraction", 0.2)
        L = fuse_frames([imread(p) for p in sorted((folder / "raw").glob("left_*"))], refuse, tf)
        R = fuse_frames([imread(p) for p in sorted((folder / "raw").glob("right_*"))], refuse, tf)
    else:
        L, R = imread(next(folder.glob("left.*"))), imread(next(folder.glob("right.*")))
    wl = list(folder.glob("left_white.*"))
    return L, R, (imread(wl[0]) if wl else None)


def _morph(mask, px, op):
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return op(mask.astype(np.uint8), k) > 0


def dilate(mask, px):
    return _morph(mask, px, cv2.dilate)


def erode(mask, px):
    return _morph(mask, px, cv2.erode)


def plate_height_on_axis(calib, matcher, axis, plate_px):
    """Clicked plate-centre pixel (raw LEFT image) -> position t of the plate top on the axis.
    The pixel's viewing ray and the turntable axis (nearly) intersect at the plate centre."""
    uv = cv2.undistortPoints(np.array([[plate_px]], np.float32), calib.K1, calib.D1,
                             R=calib.R1, P=calib.P1).reshape(2)
    d = np.array([(uv[0] - matcher.cx) / matcher.f, (uv[1] - matcher.cy) / matcher.f, 1.0])
    d /= np.linalg.norm(d)
    u, p = np.asarray(axis["u"], float), np.asarray(axis["p"], float)
    # closest points between ray (0 + s d) and axis (p + t u)
    b = d @ u
    t = ((d @ p) * b - (u @ p)) / (1 - b * b)
    return float(t)


def sharpness(img, mask):
    """Focus measure: variance of the Laplacian inside the object outline."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    m = erode(mask, 3)
    return float(lap[m].var()) if m.sum() > 50 else 0.0


def object_frame(axis, verts):
    """4x4 model -> upright object frame: Z up the axis, X towards the cameras,
    origin on the axis at the lowest point of the object."""
    u, p = np.asarray(axis["u"], float), np.asarray(axis["p"], float)
    z = -u if u[1] > 0 else u                     # camera Y points down -> "up" has Y < 0
    x = -p - (-p @ z) * z                         # from the axis towards the camera
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    origin = p + float(np.min((verts - p) @ z)) * z
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ origin
    return M


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--config", default=None)
    ap.add_argument("--refuse", default=None, help="re-fuse raw frames: median|mean|trimmed_mean|max")
    ap.add_argument("--step", type=int, default=1, help="use every N-th view")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    rc = cfg.reconstruction
    session = Path(args.session)
    with open(session / "session.json") as f:
        meta = json.load(f)
    calib_dir = path_of(cfg, "calib_dir")
    calib = load_stereo(calib_dir, cfg.calibration.get("rectification", "full"))
    matcher = StereoMatcher(calib, rc)
    out = path_of(cfg, "output_dir") / session.name
    (out / "debug").mkdir(parents=True, exist_ok=True)
    print(f"Stereo: baseline {calib.baseline_mm:.1f} mm, f {matcher.f:.0f} px, disparity "
          f"{matcher.min_d}..{matcher.min_d + matcher.num_d} px for depth "
          f"{rc.depth_range_mm[0]}-{rc.depth_range_mm[1]} mm")

    if not (session / "background").exists():
        sys.exit("This session has no background (empty plate) capture. Rescan with "
                 "scan.capture_background: true - the silhouettes need it.")
    rois = raw_roi_to_rectified(calib, matcher, rc.silhouette.get("roi"))
    if rois:
        print(f"Region of interest (raw left image): {list(rc.silhouette.roi)}")
    bg_dir = session / "background"
    bg_per_view = (bg_dir / "view_000").exists()      # empty plate at EVERY angle (best)
    if bg_per_view:
        print("Background: empty plate captured at every angle (plate & hub cancel out exactly)")
        sil_single = None
    else:
        sil_single = SilhouetteExtractor(*matcher.rectify_pair(*load_pair(bg_dir, cfg)[:2]), rc.silhouette, rois)

    def silhouettes_for(index):
        if bg_per_view and (bg_dir / f"view_{index:03d}").exists():
            bL, bR, _ = load_pair(bg_dir / f"view_{index:03d}", cfg)
            return SilhouetteExtractor(*matcher.rectify_pair(bL, bR), rc.silhouette, rois)
        return sil_single or SilhouetteExtractor(
            *matcher.rectify_pair(*load_pair(bg_dir / "view_000", cfg)[:2]), rc.silhouette, rois)

    # ------------------------------------------------------------ 1. per view
    views = []
    for vm in meta["views"][:: max(1, args.step)]:
        folder = session / f"view_{vm['index']:03d}"
        L, R, white = load_pair(folder, cfg, args.refuse)
        if (L.shape[1], L.shape[0]) != tuple(calib.image_size):
            sys.exit(f"image size {L.shape[1]}x{L.shape[0]} != calibration {calib.image_size}")
        Lr, Rr = matcher.rectify_pair(L, R)
        color = matcher.rectify_left(white) if white is not None else Lr
        sil = silhouettes_for(vm["index"])
        sl, sr = sil(Lr, 0), sil(Rr, 1)
        roi = bbox(sl, 8, sl.shape)
        if roi is None or sl.sum() < 200:
            print(f"  view {vm['index']:3d}: no object found (check background / silhouette.threshold)")
            continue
        gl = preprocess_for_matching(Lr, rc.preprocess)
        gr = preprocess_for_matching(Rr, rc.preprocess)
        disp, valid = matcher.disparity(gl, gr, roi)
        disp, valid = clean_disparity(disp, valid, rc.disparity_filter)
        Z, ok = matcher.depth(disp, valid)
        ok &= erode(sl, int(rc.silhouette.stereo_erode_px))
        Z[~ok] = 0
        vv, uu = np.nonzero(ok)
        pts = matcher.backproject(uu, vv, Z[vv, uu])
        rgb = color[vv, uu][:, ::-1] / 255.0
        feat = detect_features(gl, sl, Z, matcher, rc.axis.features)
        if rc.save_debug_images:
            ov = color.copy()
            cs, _ = cv2.findContours(sl.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cs, -1, (0, 255, 0), 1)
            imwrite(out / "debug" / f"view_{vm['index']:03d}.jpg", np.hstack([ov, colorize_disparity(disp, ok)]))
        cover = 100.0 * ok.sum() / max(1, sl.sum())
        print(f"  view {vm['index']:3d} {vm['angle_deg']:7.2f} deg  silhouette {int(sl.sum()):6d} px  "
              f"stereo {cover:5.1f}%  features {len(feat[0]):4d}")
        views.append({"index": vm["index"], "angle": float(vm["angle_deg"]), "sil": (sl, sr),
                      "pts": pts, "rgb": rgb, "feat": feat, "color": color, "color_r": Rr,
                      "sharp": (sharpness(Lr, sl), sharpness(Rr, sr))})
    if len(views) < 4:
        sys.exit("too few usable views - look at data/output/<session>/debug/")

    # ------------------------------------------------------------ 2. axis
    cache = calib_dir / AUTO_AXIS_FILE
    axis, pairs, save_cache = None, [], False
    if not rc.axis.use_cache_only:
        print("Finding the turntable axis from the rotating object ...")
        axis, pairs = estimate_axis(views, rc.axis)
    if axis is not None:
        print(f"  axis from {axis['pairs_used']} view pairs, residual {axis['residual_rms_mm']:.2f} mm, "
              f"rotation sign {int(axis['sign']):+d}")
        save_cache = axis["pairs_used"] >= max(4, len(views) // 3)
    elif cache.exists():
        with open(cache) as f:
            axis = json.load(f)
        print(f"  object has too little texture -> using {cache.name} from an earlier scan")
    else:
        sys.exit("Could not find the turntable axis: the object has too little texture.\n"
                 "Scan any printed/textured object once (a printed box, a book, newspaper around a can)."
                 f" That creates {cache.name}; afterwards every object works.")
    # ------------------------------------------------------------ 3. visual hull
    hc = rc.hull
    sides = (0, 1) if hc.use_right_camera else (0,)
    zc = float(np.mean(rc.depth_range_mm))
    foot = int(np.ceil(matcher.f * float(hc.coarse_voxel_mm) / zc / 2))   # half voxel in pixels

    def cams(poses, extra_px):
        return [(np.linalg.inv(T), dilate(v["sil"][s], extra_px), s == 1)
                for v, T in zip(views, poses) for s in sides]

    def coarse_box(axis, extra_mm):
        u, p = np.asarray(axis["u"]), np.asarray(axis["p"])
        r, hh = float(hc.search_radius_mm), float(hc.search_half_height_mm)
        g0 = Grid(p, u, (-r, r), (-r, r), (-hh, hh), hc.coarse_voxel_mm)
        occ0 = carve(g0.points(), cams(poses_from_axis(views, axis), foot + int(hc.silhouette_tolerance_px)),
                     matcher, int(hc.max_misses) + 2, float(hc.min_seen_fraction))
        return g0.occupied_box(occ0, extra_mm)

    if rc.axis.silhouette_refine:
        box = coarse_box(axis, 15.0)
        if box is not None:
            gr = Grid(axis["p"], axis["u"], *box, float(rc.axis.refine_voxel_mm))
            axis = refine_axis_by_silhouettes(axis, views, matcher, gr.points(), rc.axis, sides, poses_from_axis)
            if axis["silhouette_refine_accepted"]:
                print(f"  silhouette refinement: tilt {axis['tilt_change_deg']:.2f} deg, shift "
                      f"{axis['shift_mm']:.1f} mm, agreement +{axis['silhouette_gain_pct']:.1f}%")
            else:
                print(f"  silhouette refinement REJECTED (wanted tilt {axis['tilt_change_deg']:.1f} deg / "
                      f"shift {axis['shift_mm']:.1f} mm - beyond the safety limits); feature axis kept")
    if save_cache:
        with open(cache, "w") as f:
            json.dump(axis, f, indent=2)
        print(f"  axis saved as {cache.name} (reused automatically for plain objects)")
    poses = poses_from_axis(views, axis)
    u, p = np.asarray(axis["u"]), np.asarray(axis["p"])
    box = coarse_box(axis, 2 * float(hc.coarse_voxel_mm))
    if box is None:
        sys.exit("visual hull is empty - the silhouettes disagree. Check debug/ and the axis.")
    g = Grid(p, u, *box, hc.voxel_mm)
    print(f"Visual hull: {g.shape[0]} x {g.shape[1]} x {g.shape[2]} voxels of {hc.voxel_mm} mm")
    occ = carve(g.points(), cams(poses, int(hc.silhouette_tolerance_px)), matcher,
                int(hc.max_misses), float(hc.min_seen_fraction))
    # ---- remove the plate and everything below its top surface
    up = -1.0 if u[1] > 0 else 1.0                      # sign of 'up' along u
    base_t = None
    if cfg.scene.get("plate_center_px"):
        base_t = plate_height_on_axis(calib, matcher, axis, cfg.scene.plate_center_px)
        tt = np.broadcast_to(g.t[None, None, :], g.shape).ravel()
        below = (tt - base_t) * up < float(cfg.scene.base_offset_mm)
        print(f"  plate surface from scene.plate_center_px: removed {int((occ & below).sum())} voxels below it")
        occ &= ~below
    elif not bg_per_view:
        print("  NOTE: no scene.plate_center_px set and single background -> the plate may leak into "
              "the bottom. Run: python tools/setup_scene.py")
    mesh_h = hull_mesh(g, occ, float(hc.smooth_sigma_vox))

    # ------------------------------------------------------------ 4. stereo + refine
    rf = rc.refine
    cloud = o3d.geometry.PointCloud()
    allp = [v["pts"] @ T[:3, :3].T + T[:3, 3] for v, T in zip(views, poses) if len(v["pts"])]
    if allp:
        P = np.vstack(allp)
        C = np.vstack([v["rgb"] for v in views if len(v["pts"])])
        # keep stereo points inside the slightly grown hull -> background & outliers gone
        idx = np.round((g.to_abt(P) - [g.a[0], g.b[0], g.t[0]]) / g.voxel).astype(int)
        inb = np.all((idx >= 0) & (idx < g.shape), axis=1)
        grown = binary_dilation(occ.reshape(g.shape), iterations=max(1, int(np.ceil(rf.hull_band_mm / g.voxel))))
        keep = np.zeros(len(P), bool)
        keep[inb] = grown[idx[inb, 0], idx[inb, 1], idx[inb, 2]]
        cloud.points = o3d.utility.Vector3dVector(P[keep])
        cloud.colors = o3d.utility.Vector3dVector(C[keep])
        cloud = cloud.voxel_down_sample(float(rf.cloud_voxel_mm))
        if len(cloud.points) > 50:
            cloud, _ = cloud.remove_statistical_outlier(20, 2.0)
    mesh, moved = o3d.geometry.TriangleMesh(mesh_h), 0
    if rf.enabled:
        mesh, moved = refine_with_points(mesh, np.asarray(cloud.points), rf)
        print(f"  stereo refinement adjusted {moved}/{len(mesh.vertices)} surface vertices")
    sl_mean = np.mean([v["sharp"][0] for v in views])
    sr_mean = np.mean([v["sharp"][1] for v in views])
    weights = (sl_mean / max(sl_mean, sr_mean, 1e-6), sr_mean / max(sl_mean, sr_mean, 1e-6))
    print(f"  image sharpness: left {sl_mean:.0f}, right {sr_mean:.0f}"
          + ("   <- LEFT camera is blurry: refocus it (then recalibrate)" if sl_mean < 0.6 * sr_mean else "")
          + ("   <- RIGHT camera is blurry: refocus it (then recalibrate)" if sr_mean < 0.6 * sl_mean else ""))
    mesh = colour_mesh(mesh, views, poses, matcher, weights)
    mesh_h = colour_mesh(mesh_h, views, poses, matcher, weights)

    # ------------------------------------------------------------ 5. output
    M = object_frame(axis, np.asarray(mesh_h.vertices))
    for geo in (mesh, mesh_h, cloud):
        geo.transform(M)
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(str(out / "mesh_hull.ply"), mesh_h)
    o3d.io.write_point_cloud(str(out / "cloud.ply"), cloud)
    ext = mesh.get_axis_aligned_bounding_box().get_extent()
    report = {"session": str(session), "views_used": len(views), "axis": axis, "pairs": pairs,
              "hull_voxels": int(occ.sum()), "triangles": len(mesh.triangles),
              "stereo_points": len(cloud.points), "vertices_refined": moved,
              "size_mm": {"x": ext[0], "y": ext[1], "height": ext[2]}, "seconds": time.time() - t0}
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Object {ext[0]:.1f} x {ext[1]:.1f} mm, height {ext[2]:.1f} mm -> {out / 'mesh.ply'} "
          f"({time.time() - t0:.0f} s)")
    if args.show:
        o3d.visualization.draw_geometries([mesh])


if __name__ == "__main__":
    main()
