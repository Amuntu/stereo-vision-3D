"""Smart auto-setup: derive the important parameters from a scan, with reasons.

No neural network and no training data: every proposal comes from measurable
multi-view geometry, so it is deterministic, explainable and fast (seconds, CPU).

  Silhouette settings   try candidate thresholds / shadow handling; for each, carve
                        the shape and score it:
                          coherence    = do all views agree on one 3D shape (mean IoU)?
                          completeness = does the shape cover everything that is foreground
                                         at a permissive threshold AND consistent across
                                         views (catches faint parts a high threshold loses)?
                        best = highest coherence x completeness
  depth range           from the carved shape seen by every camera (+ margin)
  plate centre          lowest solid cross-section of the shape, projected to the image
  region of interest    the shape's projection in the left image (+ margin)
  hull tolerance        number of cameras whose outline disagrees with the rest
  exposure / focus      saturation inside the object, sharpness ratio of the cameras
"""
from __future__ import annotations

import copy
import time

import cv2
import numpy as np

from .coherence import coherence, reproject_mask, view_matrices
from .config import Cfg
from .engine import Level, ScanEngine, up_sign
from .silhouette import SilhouetteExtractor


def _sil_cfg(base, **over):
    d = copy.deepcopy(dict(base))
    d.update(over)
    return Cfg(d)


def auto_setup(cfg, session, log=print, max_views=12) -> dict:
    t_all = time.perf_counter()
    eng = ScanEngine(cfg, session, log=lambda m: log(f"  {m}"))
    meta_views = __import__("json").loads((eng.session / "session.json").read_text())["views"]
    for vm in meta_views:
        eng.add_view(vm, carve=False)
    eng.ensure_axis()
    rc, hc = eng.rc, eng.rc.hull
    step = max(1, len(eng.views) // max_views)
    vs = eng.views[::step]
    poses = [eng._pose(v) for v in vs]
    mats = view_matrices(poses, eng.m, eng.sides)
    vox = 3.0
    p, u = np.asarray(eng.axis["p"]), np.asarray(eng.axis["u"])
    grid = Level.cylinder(p, u, vox, float(hc.search_radius_mm), -float(hc.search_half_height_mm),
                          float(hc.search_half_height_mm))
    X = grid.X
    base_t = eng._base_t()
    foot = eng._foot(vox)
    sc0 = rc.silhouette

    # background extractors per view (the background does not depend on the thresholds)
    def extractor(v, sc):
        if eng.bg_per_view and (eng.bg_dir / f"view_{v['index']:03d}").exists():
            from .engine import load_pair
            bL, bR, _ = load_pair(eng.bg_dir / f"view_{v['index']:03d}")
            return SilhouetteExtractor(*eng.m.rectify_pair(bL, bR), sc, eng.rois)
        from .engine import load_pair
        src = eng.bg_dir if not eng.bg_per_view else eng.bg_dir / "view_000"
        bL, bR, _ = load_pair(src)
        return SilhouetteExtractor(*eng.m.rectify_pair(bL, bR), sc, eng.rois)

    def masks_for(sc):
        out = []
        ex_single = None
        for v in vs:
            ex = extractor(v, sc) if eng.bg_per_view else (ex_single := ex_single or extractor(v, sc))
            for s in eng.sides:
                img = v["Lr"] if s == 0 else v["Rr"]
                m = ex(img, s)
                out.append(m)
        return out

    def above(alive):
        if base_t is None:
            return alive
        t = grid.abt(alive)[:, 2]
        return alive[(t - base_t) * up_sign(u) >= 1.0]

    # --- strong evidence: clearly changed pixels that belong to a consistent 3D object
    t0 = time.perf_counter()
    loose = _sil_cfg(sc0, threshold=8, shadow_suppression=False)
    loose_masks = masks_for(loose)
    dil = [cv2.dilate(m.astype(np.uint8), np.ones((2 * foot + 3,) * 2, np.uint8)) > 0 for m in loose_masks]
    _, _, alive_loose = coherence(X, mats, dil, vox, eng.m.f, eng.zc, int(hc.max_misses) + 2)
    alive_loose = above(alive_loose)
    # reference = pixels that are foreground even at a permissive threshold AND belong to a
    # shape that all views agree on: includes faint parts (white rim on a white wall),
    # excludes noise (inconsistent between views) and the plate (below the plate surface)
    strong = []
    for k, M in enumerate(mats):
        region = reproject_mask(X[alive_loose], M, loose_masks[k].shape, foot) if len(alive_loose) \
            else np.zeros_like(loose_masks[k])
        strong.append(loose_masks[k] & region)

    # --- candidate search
    cands = []
    thr_list = sorted({8, 12, 16, 20, 25, 30, 40, int(round(float(sc0.threshold)))})
    for shadow in (True, False):
        for thr in thr_list:
            sc = _sil_cfg(sc0, threshold=thr, shadow_suppression=shadow)
            masks = [cv2.dilate(m.astype(np.uint8), np.ones((2 * foot + 1,) * 2, np.uint8)) > 0
                     for m in masks_for(sc)]
            score, ious, alive = coherence(X, mats, masks, vox, eng.m.f, eng.zc, int(hc.max_misses))
            alive = above(alive)
            comp = []
            for i, M in enumerate(mats):
                if strong[i].sum() < 50:
                    continue
                rp = reproject_mask(X[alive], M, strong[i].shape, foot + 1) if len(alive) else np.zeros_like(strong[i])
                comp.append((rp & strong[i]).sum() / strong[i].sum())
            completeness = float(np.mean(comp)) if comp else 0.0
            cands.append({"threshold": thr, "shadow": shadow, "coherence": score, "completeness": completeness,
                          "score": score * completeness, "ious": ious, "alive": alive})
    cands.sort(key=lambda c: -c["score"])
    best = cands[0]
    t_search = time.perf_counter() - t0
    for c in cands[:5]:
        log(f"    threshold {c['threshold']:2d} shadow {'on ' if c['shadow'] else 'off'}  coherence "
            f"{c['coherence']:.3f}  completeness {c['completeness']:.3f}  -> {c['score']:.3f}")

    props = []

    def prop(key, current, proposed, conf, why):
        props.append({"key": key, "current": current, "proposed": proposed,
                      "confidence": round(float(conf), 2), "reason": why,
                      "changed": current != proposed})

    # stability rule: keep the current setting unless the best is clearly better (> 1 %)
    cur = next((c for c in cands if c["threshold"] == int(round(float(sc0.threshold)))
                and c["shadow"] == bool(sc0.shadow_suppression)), None)
    kept = cur is not None and cur is not best and best["score"] - cur["score"] < 0.01
    if kept:
        log(f"    current setting scores {cur['score']:.3f} - within 1 % of the best ({best['score']:.3f}): keep it")
        best = cur
    margin = best["score"] - cands[1]["score"] if len(cands) > 1 else best["score"]
    # confidence = how good the best is x how clearly it beats the runner-up
    conf = float(np.clip(best["score"], 0, 1) * (0.6 + 0.4 * min(1.0, margin / 0.02)))
    if kept:
        conf = 0.8
    close = [c["threshold"] for c in cands if c["shadow"] == best["shadow"] and c["score"] >= best["score"] - 0.02]
    prop("reconstruction.silhouette.threshold", sc0.threshold, best["threshold"], conf,
         f"best multi-view agreement {best['coherence']:.3f} x completeness {best['completeness']:.3f}"
         + (f" (thresholds {min(close)}-{max(close)} all work similarly)" if len(close) > 1 else ""))
    prop("reconstruction.silhouette.shadow_suppression", bool(sc0.shadow_suppression), best["shadow"], conf,
         "shadow handling that gave the most consistent and complete shape")

    # --- geometry from the best shape
    pts = X[best["alive"]]
    if len(pts):
        zs = []
        for T in poses:
            Ti = np.linalg.inv(T)
            zs.append((pts @ Ti[:3, :3].T + Ti[:3, 3])[:, 2])
        zs = np.concatenate(zs)
        lo = int(np.floor((zs.min() - 40) / 10) * 10)
        hi = int(np.ceil((zs.max() + 40) / 10) * 10)
        prop("reconstruction.depth_range_mm", list(rc.depth_range_mm), [lo, hi], 0.9,
             f"object spans {zs.min():.0f}-{zs.max():.0f} mm from the cameras (+40 mm margin)")
        # plate centre: lowest solid cross-section
        t = grid.abt(best["alive"])[:, 2] * up_sign(u)
        bins = np.round(t / vox).astype(int)
        cnt = np.bincount(bins - bins.min())
        solid = np.nonzero(cnt >= 0.35 * np.median(cnt[cnt > 0]))[0]
        if len(solid):
            base_up = (solid.min() + bins.min()) * vox - vox / 2
            base_pt = p + (base_up * up_sign(u)) * u
            raw = cv2.projectPoints((eng.calib.R1.T @ base_pt).reshape(1, 3), np.zeros(3), np.zeros(3),
                                    eng.calib.K1, eng.calib.D1)[0].reshape(2)
            px = [int(round(raw[0])), int(round(raw[1]))]
            cur = cfg.scene.get("plate_center_px")
            why = "base of the carved shape on the turntable axis"
            if cur:
                why += f" (current setting differs by {np.hypot(px[0] - cur[0], px[1] - cur[1]):.0f} px)"
            prop("scene.plate_center_px", cur, px, 0.7 if eng.bg_per_view else 0.55, why)
        # ROI in the raw left image
        Xr = (pts @ eng.calib.R1)                     # rectified-left -> raw-left camera frame
        uv = cv2.projectPoints(Xr.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), eng.calib.K1, eng.calib.D1)[0].reshape(-1, 2)
        w, h = eng.calib.image_size
        x0, y0 = np.maximum(0, np.floor(uv.min(0) - 30)).astype(int)
        x1, y1 = np.minimum([w, h], np.ceil(uv.max(0) + 30)).astype(int)
        prop("reconstruction.silhouette.roi", sc0.get("roi"), [int(x0), int(y0), int(x1), int(y1)], 0.85,
             "projection of the object (+30 px) - ignores everything else in the room")
    # hull tolerance from outlier cameras
    ious = best["ious"]
    bad = int(np.sum(ious < min(0.8, ious.mean() - 2 * ious.std())))
    mm = int(np.clip(round(bad * len(eng.views) / max(1, len(vs))), 2, 6))
    prop("reconstruction.hull.max_misses", int(hc.max_misses), mm, 0.7,
         f"{bad} of {len(ious)} sampled cameras disagree with the shape")
    # exposure & focus
    sat = np.mean([(cv2.cvtColor(v["Lr"], cv2.COLOR_BGR2GRAY)[v["sil"][0]] >= 250).mean() for v in vs if v["sil"][0].any()])
    diag = {"saturated_in_object_pct": round(100 * float(sat), 2)}
    exp = cfg.cameras.get("exposure")
    if sat > 0.03 and isinstance(exp, (int, float)):
        prop("cameras.exposure", exp, exp - 1, 0.6, f"{100 * sat:.1f}% of object pixels are saturated")
    sl = np.mean([v["sharp"][0] for v in eng.views])
    sr = np.mean([v["sharp"][1] for v in eng.views])
    diag.update(sharpness_left=round(float(sl)), sharpness_right=round(float(sr)),
                axis_coherence=round(float(eng.axis.get("coherence", 0)), 3), axis_source=eng.axis_source,
                search_s=round(t_search, 2), total_s=round(time.perf_counter() - t_all, 2),
                candidates=[{k: c[k] for k in ("threshold", "shadow", "coherence", "completeness", "score")}
                            for c in cands])
    advice = []
    if min(sl, sr) < 0.6 * max(sl, sr):
        advice.append(f"{'LEFT' if sl < sr else 'RIGHT'} camera is blurry (sharpness {min(sl, sr):.0f} vs "
                      f"{max(sl, sr):.0f}) - refocus it with Camera check, then recalibrate")
    if not eng.bg_per_view:
        advice.append("this scan has a single background image - use scan.background_mode: per_view for a "
                      "clean plate removal")
    if diag["axis_coherence"] < 0.8:
        advice.append("low silhouette coherence - check the scene setup and that nothing moved")
    return {"proposals": props, "diagnostics": diag, "advice": advice}


def apply(cfg_path, proposals, keys=None):
    from .config import set_value
    n = 0
    for pr in proposals:
        if keys is not None and pr["key"] not in keys:
            continue
        sec, key = pr["key"].rsplit(".", 1)
        set_value(cfg_path, sec, key, pr["proposed"])
        n += 1
    return n
