#!/usr/bin/env python3
"""
STEP 3 - Stereo reconstruction of a turntable scan into one 3D point cloud (+ mesh).

  python reconstruct.py data/scans/mug_20261216-130501
  python reconstruct.py <session> --show              # open the result in a viewer
  python reconstruct.py <session> --refuse trimmed_mean   # re-fuse raw bursts first
  python reconstruct.py <session> --step 2            # use every 2nd view (quick test)

Pipeline per view
  rectify -> CLAHE (identical on L/R) -> SGBM in an automatic ROI + disparity range
  -> left/right consistency check (or WLS) -> 3D points in left camera frame
  -> turntable frame -> crop to the object cylinder -> un-rotate by the view angle
  -> voxel + statistical outlier removal + normals (oriented to that camera)
Then for all views
  plate removal (RANSAC plane perpendicular to the axis) -> ICP + pose-graph
  refinement with loop closure -> merge -> clean -> largest cluster -> Poisson mesh.

Outputs in data/output/<session>/ : cloud.ply, mesh.ply, report.json, disparity/*.png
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

from scanner.calib_io import AXIS_FILE, STEREO_FILE, StereoCalib, TurntableAxis, rot_z
from scanner.config import load_config, path_of
from scanner.imaging import colorize_disparity, fuse_frames, imread, imwrite, preprocess_for_matching

_SGBM_MODES = {
    "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
    "HH": cv2.STEREO_SGBM_MODE_HH,
    "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "HH4": getattr(cv2, "STEREO_SGBM_MODE_HH4", cv2.STEREO_SGBM_MODE_HH),
}


# =============================================================================
#  session loading
# =============================================================================
def load_session(session: Path, refuse: str | None, cfg):
    meta_path = session / "session.json"
    if not meta_path.exists():
        sys.exit(f"no session.json in {session}")
    with open(meta_path) as f:
        meta = json.load(f)
    views = []
    for v in meta["views"]:
        vdir = session / f"view_{v['index']:03d}"
        views.append({"index": v["index"], "angle": float(v["angle_deg"]), "dir": vdir})
    return meta, views


def load_view_images(view: dict, refuse: str | None, cfg):
    vdir = view["dir"]
    if refuse and (vdir / "raw").exists():
        ls = [imread(p) for p in sorted((vdir / "raw").glob("left_*"))]
        rs = [imread(p) for p in sorted((vdir / "raw").glob("right_*"))]
        tf = cfg.scan.get("trimmed_fraction", 0.2)
        return fuse_frames(ls, refuse, tf), fuse_frames(rs, refuse, tf)
    left = next(vdir.glob("left.*"))
    right = next(vdir.glob("right.*"))
    return imread(left), imread(right)


# =============================================================================
#  disparity
# =============================================================================
class DisparityEngine:
    def __init__(self, calib: StereoCalib, axis: TurntableAxis, cfg):
        self.calib = calib
        self.rc = cfg.reconstruction
        self.maps = calib.rectify_maps()
        self.min_d, self.num_d, self.roi = self._search_window(axis)
        s = self.rc.sgbm
        bs = int(s.block_size)
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=self.min_d, numDisparities=self.num_d, blockSize=bs,
            P1=int(s.p1_factor) * bs * bs, P2=int(s.p2_factor) * bs * bs,
            disp12MaxDiff=int(s.disp12_max_diff), preFilterCap=int(s.pre_filter_cap),
            uniquenessRatio=int(s.uniqueness_ratio), speckleWindowSize=int(s.speckle_window),
            speckleRange=int(s.speckle_range), mode=_SGBM_MODES[s.mode.upper()])
        self.use_wls = bool(self.rc.wls.enabled) and hasattr(cv2, "ximgproc")
        if self.rc.wls.enabled and not self.use_wls:
            print("  WARNING: WLS requested but opencv-contrib-python is not installed")

    def _search_window(self, axis):
        """Disparity range + image ROI that can contain the object.

        With a calibrated axis the object cylinder is projected into the rectified
        left image: its depth span gives the exact disparity range (d = f*B/Z) and
        its bounding box the ROI. Fewer candidate disparities = fewer false matches
        and a much faster SGBM.
        """
        c, rc = self.calib, self.rc
        w, h = c.image_size
        if str(rc.disparity_range).lower() == "auto" and axis is not None:
            roi = rc.object_roi
            a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            ring = np.column_stack([np.cos(a), np.sin(a)]) * roi.radius_mm
            pts = []
            for z in (min(0.0, roi.z_min_mm) - 5.0, roi.z_max_mm):
                pts.append(np.column_stack([ring, np.full(len(a), z)]))
            pts = axis.table_to_cam(np.vstack(pts + [np.zeros((1, 3))]))
            pr = pts @ c.R1.T                                   # rectified-left frame
            if (pr[:, 2] <= 1).any():
                raise ValueError("object cylinder reaches behind the camera - check axis/ROI")
            zmin, zmax = pr[:, 2].min(), pr[:, 2].max()
            uv = (c.P1 @ np.column_stack([pr, np.ones(len(pr))]).T)
            uv = (uv[:2] / uv[2]).T
            m = int(rc.roi_margin_px)
            x0, y0 = np.floor(uv.min(axis=0)).astype(int) - m
            x1, y1 = np.ceil(uv.max(axis=0)).astype(int) + m
            roi_px = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
            if roi_px[2] <= roi_px[0] or roi_px[3] <= roi_px[1]:
                raise ValueError("object cylinder projects outside the image - check axis/ROI")
        else:
            zmin, zmax = rc.depth_range_mm
            roi_px = (0, 0, w, h)
        d_hi = c.fB / zmin * 1.03 + c.d_offset
        d_lo = c.fB / zmax * 0.97 + c.d_offset
        min_d = int(np.floor(d_lo))                 # may be negative - SGBM supports it
        num_d = max(16, int(np.ceil((d_hi - min_d) / 16.0)) * 16)
        return min_d, num_d, roi_px

    def rectify(self, L, R):
        (m1x, m1y), (m2x, m2y) = self.maps
        return (cv2.remap(L, m1x, m1y, cv2.INTER_LINEAR),
                cv2.remap(R, m2x, m2y, cv2.INTER_LINEAR))

    def compute(self, gl: np.ndarray, gr: np.ndarray):
        """Return (disparity px float32, valid mask) in FULL rectified image coords."""
        h, w = gl.shape
        x0, y0, x1, y1 = self.roi
        max_d = self.min_d + self.num_d
        # crop both images identically; the right image needs extra columns so every
        # candidate match x - d of a ROI pixel lies inside the crop
        cx0 = max(0, x0 - max_d)
        cx1 = min(w, x1 - min(self.min_d, 0))
        if cx1 - cx0 <= max_d + int(self.rc.sgbm.block_size):
            raise ValueError(
                f"disparity range {self.min_d}..{max_d} px is wider than the usable image. "
                "Reduce object_roi / depth_range_mm, toe the cameras in, or recalibrate "
                "with calibration.rectify_zero_disparity: false")
        L = np.ascontiguousarray(gl[y0:y1, cx0:cx1])
        R = np.ascontiguousarray(gr[y0:y1, cx0:cx1])
        invalid_raw = (self.min_d - 1) * 16

        if self.use_wls:
            right_m = cv2.ximgproc.createRightMatcher(self.matcher)
            dl = self.matcher.compute(L, R)
            dr = right_m.compute(R, L)
            wls = cv2.ximgproc.createDisparityWLSFilter(self.matcher)
            wls.setLambda(float(self.rc.wls["lambda"]))
            wls.setSigmaColor(float(self.rc.wls.sigma))
            filt = wls.filter(dl, L, disparity_map_right=dr)
            conf = wls.getConfidenceMap()
            disp = filt.astype(np.float32) / 16.0
            valid = (conf > 128) & (disp >= self.min_d) & (disp < self.min_d + self.num_d)
        else:
            dl = self.matcher.compute(L, R)
            disp = dl.astype(np.float32) / 16.0
            valid = dl > invalid_raw
            if self.rc.lr_check.enabled:
                # right-view disparity with the SAME matcher on mirrored images
                dr = cv2.flip(self.matcher.compute(cv2.flip(R, 1), cv2.flip(L, 1)), 1)
                dr = dr.astype(np.float32) / 16.0
                ys, xs = np.nonzero(valid)
                xr = np.round(xs - disp[ys, xs]).astype(int)
                inside = (xr >= 0) & (xr < dr.shape[1])
                ok = np.zeros(len(xs), bool)
                ok[inside] = np.abs(disp[ys[inside], xs[inside]] - dr[ys[inside], xr[inside]]) \
                    <= float(self.rc.lr_check.max_diff_px)
                valid[ys[~ok], xs[~ok]] = False
        # columns outside the ROI were only matching margin
        valid[:, : max(0, x0 - cx0)] = False
        valid[:, x1 - cx0:] = False

        full_d = np.zeros((h, w), np.float32)
        full_v = np.zeros((h, w), bool)
        full_d[y0:y1, cx0:cx1] = disp
        full_v[y0:y1, cx0:cx1] = valid
        return full_d, full_v

    def to_points(self, disp, valid, color_rect):
        """Valid disparities -> 3D points (LEFT camera frame, mm) + RGB colours."""
        v, u = np.nonzero(valid)
        d = disp[v, u]
        hom = np.column_stack([u, v, d, np.ones_like(d)]).astype(np.float64) @ self.calib.Q.T
        pts_rect = hom[:, :3] / hom[:, 3:4]
        pts_cam = pts_rect @ self.calib.R1          # R1^T * p
        rgb = color_rect[v, u][:, ::-1].astype(np.float64) / 255.0
        return pts_cam, rgb


# =============================================================================
#  point cloud helpers
# =============================================================================
def make_cloud(pts, rgb=None) -> o3d.geometry.PointCloud:
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    if rgb is not None:
        pc.colors = o3d.utility.Vector3dVector(rgb)
    return pc


def clean(pc, voxel, nb, std):
    if voxel > 0:
        pc = pc.voxel_down_sample(voxel)
    if len(pc.points) > nb:
        pc, _ = pc.remove_statistical_outlier(nb_neighbors=int(nb), std_ratio=float(std))
    return pc


def estimate_plate_height(clouds: list, roi) -> float | None:
    """RANSAC plane among points near z=0 whose normal is parallel to the axis."""
    pts = np.vstack([np.asarray(c.points) for c in clouds]) if clouds else np.zeros((0, 3))
    near = pts[np.abs(pts[:, 2]) < 20.0]
    if len(near) < 500:
        return None
    pc = make_cloud(near)
    plane, inl = pc.segment_plane(distance_threshold=1.0, ransac_n=3, num_iterations=2000)
    n = np.asarray(plane[:3]) / np.linalg.norm(plane[:3])
    if abs(n[2]) < np.cos(np.radians(10)) or len(inl) < 300:
        return None
    return float(np.median(near[inl, 2]))


def pairwise_icp(src, tgt, max_dist):
    """Point-to-plane ICP starting from the turntable pose (identity).
    Returns (T, information, fitness, gain) where gain = relative RMSE improvement
    over doing nothing. On symmetric shapes (spheres, cylinders) ICP can slide
    along the surface without improving anything - gain ~ 0 exposes that."""
    R = o3d.pipelines.registration
    before = R.evaluate_registration(src, tgt, max_dist, np.eye(4))
    reg = R.registration_icp(src, tgt, max_dist, np.eye(4),
                             R.TransformationEstimationPointToPlane(),
                             R.ICPConvergenceCriteria(max_iteration=60))
    info = R.get_information_matrix_from_point_clouds(src, tgt, max_dist, reg.transformation)
    gain = 0.0
    if before.inlier_rmse > 0 and reg.fitness >= before.fitness * 0.98:
        gain = 1.0 - reg.inlier_rmse / before.inlier_rmse
    return reg.transformation, info, reg.fitness, gain


def refine_registration(clouds: list, reg_cfg, verbose: bool = False) -> list[np.ndarray]:
    """Clouds are already aligned by the turntable angles. ICP between neighbours
    (+ loop closure last->first) and a global pose graph remove the residual
    error of the axis calibration / stepper. Implausibly large corrections are ignored."""
    n = len(clouds)
    max_d = float(reg_cfg.icp_max_dist_mm)
    max_corr = float(reg_cfg.icp_max_correction_mm)
    reg = o3d.pipelines.registration
    graph = reg.PoseGraph()
    odo = np.eye(4)
    graph.nodes.append(reg.PoseGraphNode(odo))
    pairs = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if n > 2 else [])
    rejected = 0
    for i, j in pairs:
        T, info, fit, gain = pairwise_icp(clouds[i], clouds[j], max_d)
        shift = np.linalg.norm(T[:3, 3])
        if verbose:
            print(f"    ICP {i:3d}->{j:3d}  fitness {fit:.2f}  shift {shift:.2f} mm  "
                  f"rmse gain {gain * 100:+.0f}%")
        if shift > max_corr or fit < 0.2 or gain < float(reg_cfg.get("icp_min_gain", 0.1)):
            T = np.eye(4)
            info = np.eye(6) * 1e-3
            rejected += 1
        if j == i + 1:
            odo = T @ odo
            graph.nodes.append(reg.PoseGraphNode(np.linalg.inv(odo)))
            graph.edges.append(reg.PoseGraphEdge(i, j, T, info, uncertain=False))
        else:
            graph.edges.append(reg.PoseGraphEdge(i, j, T, info, uncertain=True))
    if reg_cfg.pose_graph:
        opt = reg.GlobalOptimizationOption(max_correspondence_distance=max_d,
                                           edge_prune_threshold=0.25, reference_node=0)
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        reg.global_optimization(graph, reg.GlobalOptimizationLevenbergMarquardt(),
                                reg.GlobalOptimizationConvergenceCriteria(), opt)
    if rejected:
        print(f"  ICP: {rejected}/{len(pairs)} pairs kept the turntable pose "
              f"(no real improvement / implausible correction)")
    return [np.asarray(node.pose) for node in graph.nodes]


def largest_cluster(pc, eps, min_pts):
    labels = np.asarray(pc.cluster_dbscan(eps=float(eps), min_points=int(min_pts)))
    if labels.size == 0 or labels.max() < 0:
        return pc
    best = np.bincount(labels[labels >= 0]).argmax()
    return pc.select_by_index(np.nonzero(labels == best)[0])


def poisson_mesh(pc, mesh_cfg):
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pc, depth=int(mesh_cfg.poisson_depth))
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, float(mesh_cfg.density_trim_quantile)))
    bbox = pc.get_axis_aligned_bounding_box()
    bbox = bbox.scale(1.05, bbox.get_center())
    mesh = mesh.crop(bbox)
    mesh.compute_vertex_normals()
    return mesh


# =============================================================================
#  main
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="scan session folder (from scan.py)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--refuse", default=None, help="re-fuse raw frames: median|mean|trimmed_mean|max")
    ap.add_argument("--step", type=int, default=1, help="use every N-th view")
    ap.add_argument("--no-icp", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print per-pair ICP diagnostics")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rc = cfg.reconstruction
    session = Path(args.session)
    calib_dir = path_of(cfg, "calib_dir")
    calib = StereoCalib.load(calib_dir / STEREO_FILE)
    axis_path = calib_dir / AXIS_FILE
    if axis_path.exists():
        axis = TurntableAxis.load(axis_path)
        print(f"Axis calibration: {axis_path}")
    else:
        ng = cfg.nominal_geometry
        axis = TurntableAxis.from_axis(ng.axis_point_cam_mm, ng.axis_dir_cam, ng.rotation_sign)
        print("WARNING: no turntable_axis.yaml - using nominal_geometry (run calibrate.py "
              "axis-capture/axis-solve for accurate merging)")

    meta, views = load_session(session, args.refuse, cfg)
    views = views[:: max(1, args.step)]
    out = path_of(cfg, "output_dir") / session.name
    (out / "disparity").mkdir(parents=True, exist_ok=True)

    engine = DisparityEngine(calib, axis, cfg)
    x0, y0, x1, y1 = engine.roi
    print(f"Disparity search {engine.min_d}..{engine.min_d + engine.num_d} px, "
          f"ROI x[{x0},{x1}) y[{y0},{y1}), f*B = {calib.fB:.0f}")

    roi = rc.object_roi
    pv = rc.per_view
    cam_centre_table = axis.cam_to_table(np.zeros((1, 3)))[0]
    clouds, stats = [], []
    t0 = time.time()
    for view in views:
        L, R = load_view_images(view, args.refuse, cfg)
        if (L.shape[1], L.shape[0]) != tuple(calib.image_size):
            sys.exit(f"image size {L.shape[1]}x{L.shape[0]} != calibration {calib.image_size}")
        Lr, Rr = engine.rectify(L, R)
        gl = preprocess_for_matching(Lr, rc.preprocess)
        gr = preprocess_for_matching(Rr, rc.preprocess)
        disp, valid = engine.compute(gl, gr)
        if rc.save_disparity_previews:
            imwrite(out / "disparity" / f"view_{view['index']:03d}.png", colorize_disparity(disp, valid))

        pts_cam, rgb = engine.to_points(disp, valid, Lr)
        pts = axis.cam_to_table(pts_cam)
        r = np.hypot(pts[:, 0], pts[:, 1])
        keep = (r <= roi.radius_mm) & (pts[:, 2] >= -20.0) & (pts[:, 2] <= roi.z_max_mm)
        pts, rgb = pts[keep], rgb[keep]
        # undo the turntable rotation -> common object frame (= frame of view 0)
        Rinv = rot_z(-axis.rotation_sign * view["angle"])
        pts = pts @ Rinv.T
        cam = Rinv @ cam_centre_table
        pc = clean(make_cloud(pts, rgb), pv.voxel_mm, pv.sor_neighbors, pv.sor_std)
        if len(pc.points) > 30:
            pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * max(pv.voxel_mm, 0.5),
                                                                     max_nn=30))
            pc.orient_normals_towards_camera_location(cam)
        clouds.append(pc)
        stats.append({"index": view["index"], "angle": view["angle"],
                      "valid_px": int(valid.sum()), "points": len(pc.points)})
        print(f"  view {view['index']:3d}  {view['angle']:7.2f} deg  valid px {int(valid.sum()):8d}"
              f"  -> {len(pc.points):7d} pts")

    # ---------------------------------------------------------- plate removal
    z_cut = float(roi.z_min_mm)
    plate_z = None
    if str(rc.plate_removal).lower() == "auto":
        plate_z = estimate_plate_height(clouds, roi)
        if plate_z is not None:
            print(f"  plate plane found at z = {plate_z:+.2f} mm (table frame)")
            z_cut += plate_z
    for k, pc in enumerate(clouds):
        z = np.asarray(pc.points)[:, 2]
        clouds[k] = pc.select_by_index(np.nonzero(z >= z_cut)[0])

    if rc.save_per_view_clouds:
        for s, pc in zip(stats, clouds):
            o3d.io.write_point_cloud(str(out / f"view_{s['index']:03d}.ply"), pc)

    # ---------------------------------------------------------- registration
    nonempty = [i for i, pc in enumerate(clouds) if len(pc.points) > 100]
    if rc.registration.icp_refine and not args.no_icp and len(nonempty) > 2:
        print("Refining alignment (ICP + pose graph) ...")
        sub = [clouds[i] for i in nonempty]
        poses = refine_registration(sub, rc.registration, args.verbose)
        for i, T in zip(nonempty, poses):
            clouds[i].transform(T)

    merged = o3d.geometry.PointCloud()
    for pc in clouds:
        merged += pc
    if len(merged.points) == 0:
        sys.exit("no points survived - check calibration, ROI (object_roi) and disparity previews")
    fc = rc.final
    n_raw = len(merged.points)
    merged = clean(merged, fc.voxel_mm, fc.sor_neighbors, fc.sor_std)
    if fc.keep_largest_cluster:
        merged = largest_cluster(merged, fc.dbscan_eps_mm, fc.dbscan_min_points)
    if merged.has_normals():
        merged.normalize_normals()
    o3d.io.write_point_cloud(str(out / "cloud.ply"), merged)
    print(f"Point cloud: {n_raw} -> {len(merged.points)} points  -> {out / 'cloud.ply'}")

    mesh = None
    if rc.mesh.enabled and merged.has_normals() and len(merged.points) > 1000:
        mesh = poisson_mesh(merged, rc.mesh)
        o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
        print(f"Mesh: {len(mesh.triangles)} triangles -> {out / 'mesh.ply'}")

    ext = merged.get_axis_aligned_bounding_box().get_extent()
    report = {"session": str(session), "views": stats, "plate_z_mm": plate_z,
              "disparity_range": [engine.min_d, engine.min_d + engine.num_d],
              "roi_px": list(engine.roi), "points_final": len(merged.points),
              "object_extent_mm": ext.tolist(), "seconds": time.time() - t0}
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Object size (table X,Y,Z): {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm, "
          f"{time.time() - t0:.0f} s")
    if args.show:
        o3d.visualization.draw_geometries([merged] if mesh is None else [mesh])


if __name__ == "__main__":
    main()
