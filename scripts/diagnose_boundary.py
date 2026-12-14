"""Diagnose where car points go wrong for a depth source.

A. Stereo 2015: signed disparity errors near car outlines (interior, edge, background ring).
B. KITTI val: frustum and cluster points placed relative to the GT box (inside/front/behind/beside).
C. KITTI val by occlusion level: occluder merging and signed box depth error.
"""
import argparse
import json

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import _bootstrap  # noqa: F401
from stereo3d.analysis import (DEFAULT_EDGES, STEREO2015_FB, bin_index, bin_labels, greedy_match,
                               iou2d_matrix)
from stereo3d.boxfit import fit_box, frustum_points, ground_from_disparity, select_cluster
from stereo3d.config import SPLITS_DIR, add_path_args, config_from_args, object_dir, stereo2015_dir
from stereo3d.detector2d import read_detections
from stereo3d.kitti import KittiObject, read_split
from stereo3d.stereo import read_disparity
from stereo3d.stereo.metrics import outliers

BANDS = ["car interior", "car edge", "bg ring", "bg other"]
PLACES = ["inside", "front", "behind", "beside"]


# ---------------------------------------------------------------- A. Stereo 2015 bands
def band_map(fg, edge_px, ring_px):
    """0 car interior, 1 car edge (<= edge_px from the outline), 2 background ring, 3 other bg."""
    d_in = distance_transform_edt(fg)          # car pixels: distance to the nearest background
    d_out = distance_transform_edt(~fg)        # background: distance to the nearest car pixel
    bands = np.full(fg.shape, 3, np.int8)
    bands[fg] = np.where(d_in[fg] <= edge_px, 1, 0)
    bands[~fg & (d_out <= ring_px)] = 2
    return bands


def stereo_bands(cfg, method, edge_px, ring_px, z_range):
    root = stereo2015_dir(cfg)
    disp_dir = cfg["output_root"] / "stereo2015" / method / "disp"
    acc = {b: {"n_gt": 0, "n_est": 0, "near": 0, "far": 0, "err": 0.0, "dz": []} for b in BANDS}
    for p in sorted(disp_dir.glob("*_10.png")):
        obj = cv2.imread(str(root / "obj_map" / p.name), cv2.IMREAD_UNCHANGED)
        if obj is None:
            continue
        pred, gt = read_disparity(p), read_disparity(root / "disp_occ_0" / p.name)
        bands = band_map(obj > 0, edge_px, ring_px)
        valid = gt > 0
        z_gt = np.where(valid, STEREO2015_FB / np.maximum(gt, 1e-6), np.inf)
        valid &= (z_gt >= z_range[0]) & (z_gt < z_range[1])
        bad, err = outliers(pred, gt)
        est = valid & (pred > 0)
        for k, b in enumerate(BANDS):
            m_gt = valid & (bands == k)
            m = est & (bands == k)
            a = acc[b]
            a["n_gt"] += int(m_gt.sum())
            a["n_est"] += int(m.sum())
            a["near"] += int((bad & m & (pred > gt)).sum())
            a["far"] += int((bad & m & (pred < gt)).sum())
            a["err"] += float(err[m].sum())
            a["dz"].append(np.abs(STEREO2015_FB / np.maximum(pred[m], 1e-6) - z_gt[m]).astype(np.float32))
    rows = []
    for b in BANDS:
        a = acc[b]
        n = max(a["n_est"], 1)
        dz = np.concatenate(a["dz"]) if a["dz"] else np.zeros(0)
        rows.append({"band": b, "n_gt": a["n_gt"], "density": 100 * a["n_est"] / max(a["n_gt"], 1),
                     "D1_est": 100 * (a["near"] + a["far"]) / n, "near_pct": 100 * a["near"] / n,
                     "far_pct": 100 * a["far"] / n, "EPE_est": a["err"] / n,
                     "dz_median": float(np.median(dz)) if len(dz) else np.nan})
    return rows


# ---------------------------------------------------------------- B. frustum points vs GT box
def place_points(pts, obj, margin):
    """0 inside, 1 in front of, 2 behind, 3 beside the GT box (BEV, along each point's ray)."""
    c, s = np.cos(obj.ry), np.sin(obj.ry)
    half = np.array([obj.l / 2 + margin, obj.w / 2 + margin])
    cx, cz = obj.loc[0], obj.loc[2]

    def to_local(x, z):
        dx, dz = x - cx, z - cz
        return np.stack([c * dx - s * dz, s * dx + c * dz], -1)

    o = to_local(np.zeros(1), np.zeros(1))[0]                      # camera in the box frame
    rng = np.hypot(pts[:, 0], pts[:, 2])
    dirs = to_local(pts[:, 0], pts[:, 2]) - o                      # point - camera, box frame
    dirs /= np.maximum(rng[:, None], 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):          # ray / slab intersection
        t1 = (-half - o) / dirs
        t2 = (half - o) / dirs
    t_in = np.nanmax(np.minimum(t1, t2), axis=1)
    t_out = np.nanmin(np.maximum(t1, t2), axis=1)
    place = np.full(len(pts), 3, np.int8)
    hit = t_out >= np.maximum(t_in, 0)
    place[hit & (rng < t_in)] = 1
    place[hit & (rng > t_out)] = 2
    place[hit & (rng >= t_in) & (rng <= t_out)] = 0
    return place


def frustum_records(cfg, method, ids, margin, prior):
    bcfg = cfg["boxfit"]
    ds = KittiObject(object_dir(cfg))
    disp_dir = cfg["output_root"] / "disparity" / method
    det_dir = cfg["output_root"] / "detections" / cfg["detector"]["name"]
    max_depth = cfg["pointcloud"]["max_depth"]
    recs = []
    for idx in ids:
        dpath, tpath = disp_dir / f"{idx}.png", det_dir / f"{idx}.txt"
        if not dpath.exists() or not tpath.exists():
            continue
        disp, calib = read_disparity(dpath), ds.calib(idx)
        boxes, _ = read_detections(tpath)
        cars = [o for o in ds.labels(idx) if o.type == "Car" and o.difficulty() >= 0]
        if not cars or not len(boxes):
            continue
        n, d = ground = ground_from_disparity(disp, calib, bcfg)
        gt_boxes = np.array([o.box2d for o in cars]).reshape(-1, 4)
        for gi, di in greedy_match(iou2d_matrix(gt_boxes, boxes), 0.5):
            g, box = cars[gi], boxes[di]
            pts, (u, v) = frustum_points(disp, calib, box, max_depth, bcfg["box_shrink"])
            if len(pts):
                h = pts @ n + d
                keep = (h > bcfg["min_height"]) & (h < bcfg["max_height"])
                pts, u, v = pts[keep], u[keep], v[keep]
            rec = {"z": float(g.loc[2]), "n_pts": len(pts), "occlusion": int(g.occlusion)}
            if len(pts) >= bcfg["min_points"]:
                x1, y1, x2, y2 = box
                central = (abs(u - (x1 + x2) / 2) < (x2 - x1) / 4) & (abs(v - (y1 + y2) / 2) < (y2 - y1) / 4)
                ref_z = np.median(pts[central, 2]) if central.sum() >= 5 else np.median(pts[:, 2])
                rec["frustum"] = np.bincount(place_points(pts, g, margin), minlength=4).tolist()
                near_gt = np.hypot(*_box_corners_bev(g).T).min()
                r = np.hypot(pts[:, 0], pts[:, 2])
                rec["gap_pct"] = float(100 * ((r >= near_gt - 2.5) & (r < near_gt - 0.5)).mean())
                cl = select_cluster(pts, ref_z, bcfg["dbscan_eps"], bcfg["dbscan_min_samples"], bcfg["max_points"])
                if cl is not None and len(cl):
                    rec["cluster"] = np.bincount(place_points(cl, g, margin), minlength=4).tolist()
                    # signed range error of the cluster's nearest surface vs the GT box's
                    rc = np.hypot(cl[:, 0], cl[:, 2])
                    rec["near_surface_dr"] = float(np.percentile(rc, 5) - near_gt)
                    rec["merged"] = bool((rc < near_gt - 1.5).mean() >= 0.05)
                    if len(cl) >= bcfg["min_points"]:
                        rec["box_dz"] = float(fit_box(cl, ground, prior)[3][2] - g.loc[2])
            recs.append(rec)
    return recs


def _box_corners_bev(o):
    c, s = np.cos(o.ry), np.sin(o.ry)
    lx = np.array([1, 1, -1, -1]) * o.l / 2
    lz = np.array([1, -1, -1, 1]) * o.w / 2
    return np.stack([o.loc[0] + c * lx + s * lz, o.loc[2] - s * lx + c * lz], -1)


def summarize_frustum(recs, edges):
    rows = []
    idx = bin_index([r["z"] for r in recs], edges)
    for b, label in [(b, l) for b, l in enumerate(bin_labels(edges))] + [(None, "all")]:
        sel = [r for k, r in zip(idx, recs) if (b is None and k >= 0) or k == b]
        row = {"bin": label, "cars": len(sel)}
        for key in ("frustum", "cluster"):
            tot = np.sum([r[key] for r in sel if key in r], axis=0) if any(key in r for r in sel) else np.zeros(4)
            row[key] = {p: 100 * tot[i] / max(tot.sum(), 1) for i, p in enumerate(PLACES)}
        dr = [r["near_surface_dr"] for r in sel if "near_surface_dr" in r]
        row["near_surface_dr_median"] = float(np.median(dr)) if dr else np.nan
        row["near_surface_abs_median"] = float(np.median(np.abs(dr))) if dr else np.nan
        rows.append(row)
    return rows


# ---------------------------------------------------------------- output
def summarize_occlusion(recs, z_range):
    rows = []
    for occ, label in [(0, "visible"), (1, "partly occluded"), (2, "largely occluded")]:
        sel = [r for r in recs if r["occlusion"] == occ and z_range[0] <= r["z"] < z_range[1] and "box_dz" in r]
        dz = np.array([r["box_dz"] for r in sel])
        rows.append({"occlusion": label, "cars": len(sel),
                     "merged_pct": 100 * np.mean([r["merged"] for r in sel]) if sel else np.nan,
                     "gap_pct": float(np.mean([r["gap_pct"] for r in sel])) if sel else np.nan,
                     "box_dz_median": float(np.median(dz)) if sel else np.nan,
                     "too_close_pct": float(100 * (dz < -1).mean()) if sel else np.nan})
    return rows


def print_occlusion(method, rows, z_range):
    print(f"\n[{method}] val cars {z_range[0]:g}-{z_range[1]:g} m by occlusion (box refit from the cluster)")
    print(f"{'occlusion':>17s}{'cars':>6s}{'merged %':>10s}{'gap pts %':>11s}{'box dz m':>10s}{'>1 m close %':>14s}")
    for r in rows:
        print(f"{r['occlusion']:>17s}{r['cars']:>6d}{r['merged_pct']:>10.1f}{r['gap_pct']:>11.1f}"
              f"{r['box_dz_median']:>+10.2f}{r['too_close_pct']:>14.1f}")


def print_bands(method, rows, z_range):
    print(f"\n[{method}] Stereo 2015 by distance to the car outline, GT depth {z_range[0]:g}-{z_range[1]:g} m")
    print(f"{'band':>13s}{'GT px':>11s}{'density':>9s}{'D1 est':>8s}{'near':>7s}{'far':>7s}{'EPE':>7s}{'|dz| m':>8s}")
    for r in rows:
        print(f"{r['band']:>13s}{r['n_gt']:>11d}{r['density']:>9.1f}{r['D1_est']:>8.2f}{r['near_pct']:>7.2f}"
              f"{r['far_pct']:>7.2f}{r['EPE_est']:>7.2f}{r['dz_median']:>8.2f}")


def print_frustum(method, rows):
    print(f"\n[{method}] val cars: where frustum / cluster points fall relative to the GT box (% of points)")
    head = "".join(f"{'F ' + p:>9s}" for p in PLACES) + "".join(f"{'C ' + p:>9s}" for p in PLACES)
    print(f"{'bin':>9s}{'cars':>6s}{head}{'C dr m':>8s}{'|dr| m':>8s}")
    for r in rows:
        vals = "".join(f"{r['frustum'][p]:>9.1f}" for p in PLACES) + "".join(f"{r['cluster'][p]:>9.1f}" for p in PLACES)
        print(f"{r['bin']:>9s}{r['cars']:>6d}{vals}{r['near_surface_dr_median']:>8.2f}{r['near_surface_abs_median']:>8.2f}")


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__,
                                               formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--methods", nargs="+", default=["sgbm", "sgm", "sgm_filt"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--edge-px", type=float, default=3, help="car edge band width (px)")
    ap.add_argument("--ring-px", type=float, default=6, help="background ring width (px)")
    ap.add_argument("--z-range", type=float, nargs=2, default=[10, 30], help="GT depth range for part A (m)")
    ap.add_argument("--margin", type=float, default=0.3, help="GT box enlargement for part B (m)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ids = read_split(SPLITS_DIR / f"{args.split}.txt")[: args.limit]
    edges = np.array(DEFAULT_EDGES, float)

    out = {"args": {k: v for k, v in vars(args).items() if k not in ("config",)}, "stereo2015": {}, "val": {}}
    for m in args.methods:
        for zr in ([0, 80], args.z_range):
            rows = stereo_bands(cfg, m, args.edge_px, args.ring_px, zr)
            out["stereo2015"][f"{m}@{zr[0]:g}-{zr[1]:g}"] = rows
            print_bands(m, rows, zr)
    prior_path = cfg["output_root"] / "car_prior.json"
    prior = tuple(json.loads(prior_path.read_text())["hwl"]) if prior_path.exists() \
        else tuple(cfg["boxfit"]["default_car_dims"])
    occ = {}
    for m in args.methods:
        recs = frustum_records(cfg, m, ids, args.margin, prior)
        rows = summarize_frustum(recs, edges)
        out["val"][m] = rows
        print_frustum(m, rows)
        occ[m] = summarize_occlusion(recs, args.z_range)
    out["occlusion"] = occ
    for m, rows in occ.items():
        print_occlusion(m, rows, args.z_range)
    path = cfg["output_root"] / "analysis" / "boundary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {path}")
    print("near/far = outliers predicted too close / too far (% of predicted pixels). "
          "F = all frustum points, C = DBSCAN cluster; C dr = 5th-percentile cluster range minus "
          "the GT box's nearest corner range (negative = points in front of the car).")


if __name__ == "__main__":
    main()
