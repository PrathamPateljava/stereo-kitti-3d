"""Disparity bias correction fitted on labelled train cars.

Reference disparities come from ray-casting the KITTI 3D boxes; delta(d) = median(d_ref - d)
per predicted-disparity bin, applied as d' = d + delta(d).
"""
import json
from pathlib import Path

import numpy as np

from .kitti import rot_y

# predicted-disparity bin edges (px); ~fu*b/d: 390 m ... 2 m
DEFAULT_EDGES = (1, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 19, 23, 28, 35, 45, 60, 80, 120, 200)


def cuboid_depth(calib, obj, u, v):
    """Depth where the left-camera ray through each pixel (u, v) first meets obj's 3D box;
    nan where it misses. Same camera model as Calib.img_to_rect."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    o = np.array([-calib.P2[0, 3] / calib.fu, -calib.P2[1, 3] / calib.fv, 0.0])
    dirs = np.stack([(u - calib.cu) / calib.fu, (v - calib.cv) / calib.fv, np.ones_like(u)], -1)
    R = rot_y(obj.ry)
    o_l = R.T @ (o - np.asarray(obj.loc, float))        # box frame: x length, y height (0..-h), z width
    d_l = dirs @ R                                       # = (R.T @ dir) per row
    lo = np.array([-obj.l / 2, -obj.h, -obj.w / 2])
    hi = np.array([obj.l / 2, 0.0, obj.w / 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o_l) / d_l, (hi - o_l) / d_l
    t_near = np.nanmax(np.minimum(t1, t2), axis=1)
    t_far = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (t_near <= t_far) & (t_near > 0)
    return np.where(hit, t_near, np.nan)                 # ray z-component is 1, so t is depth


def car_pixel_pairs(disp, calib, objects, min_height=15, rows=(0.4, 0.75), cols=(0.25, 0.75)):
    """(d_pred, d_ref, gt_depth) for valid pixels on unoccluded, untruncated cars.
    Only the central columns and the lower body rows are used (the cuboid fits the body
    there; windows and roof slope away from it). Pixels inside the 2D box of any nearer
    labelled object are dropped."""
    fb = calib.fu * calib.baseline
    out = []
    for obj in objects:
        if obj.type != "Car" or obj.occlusion != 0 or obj.truncation > 0.15 or obj.height_2d() < min_height:
            continue
        x1, y1, x2, y2 = obj.box2d
        u0, u1 = int(np.ceil(x1 + cols[0] * (x2 - x1))), int(np.floor(x1 + cols[1] * (x2 - x1)))
        v0, v1 = int(np.ceil(y1 + rows[0] * (y2 - y1))), int(np.floor(y1 + rows[1] * (y2 - y1)))
        if u1 <= u0 or v1 <= v0:
            continue
        vv, uu = np.mgrid[v0:v1 + 1, u0:u1 + 1]
        vv, uu = vv.ravel(), uu.ravel()
        ok = (vv < disp.shape[0]) & (uu < disp.shape[1])
        vv, uu = vv[ok], uu[ok]
        for other in objects:
            if other is obj or other.loc[2] >= obj.loc[2]:
                continue
            a1, b1, a2, b2 = other.box2d
            keep = ~((uu >= a1) & (uu <= a2) & (vv >= b1) & (vv <= b2))
            uu, vv = uu[keep], vv[keep]
        d = disp[vv, uu]
        z = cuboid_depth(calib, obj, uu, vv)
        ok = (d > 0) & np.isfinite(z)
        out.append(np.stack([d[ok], fb / z[ok], np.full(ok.sum(), obj.loc[2])], 1))
    return np.concatenate(out) if out else np.zeros((0, 3))


def fit_correction(d_pred, d_ref, edges=DEFAULT_EDGES, min_count=200, max_err=3.0):
    """Median offset per predicted-disparity bin (bins with fewer than min_count pixels dropped).
    Only inliers (|d_ref - d_pred| <= max_err px, KITTI's outlier threshold) are used: the
    correction targets the sub-pixel bias. Without this, bins of gross mismatches (e.g. bm
    returning 150 px on a car at 6 px) learn offsets of tens of pixels that would throw every
    pixel with that value to a wrong depth."""
    d_pred, d_ref = np.asarray(d_pred), np.asarray(d_ref)
    inlier = np.abs(d_ref - d_pred) <= max_err
    centres, delta, counts = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (d_pred >= a) & (d_pred < b) & inlier
        if m.sum() < min_count:
            continue
        centres.append(float(np.median(d_pred[m])))
        delta.append(float(np.median(d_ref[m] - d_pred[m])))
        counts.append(int(m.sum()))
    return {"d": centres, "delta": delta, "n": counts}


def apply_correction(disp, corr):
    """d' = d + delta(d) on valid pixels; delta is held constant beyond the fitted range."""
    out = disp.astype(np.float32, copy=True)
    ok = out > 0
    out[ok] += np.interp(out[ok], corr["d"], corr["delta"]).astype(np.float32)
    out[out <= 0] = 0.0
    return out


def correction_path(output_root, method):
    return Path(output_root) / "disp_correction" / f"{method}.json"


def load_correction(output_root, method):
    path = correction_path(output_root, method)
    if not path.exists():
        raise SystemExit(f"no disparity correction at {path}; run scripts/calibrate_disparity.py first")
    return json.loads(path.read_text())


def far_constant(corr, d_max=12.0):
    """Ablation: one constant offset, the median delta of the far bins (d < d_max px, i.e.
    beyond ~32 m), where the cuboid reference is accurate. Closer bins grow because a box
    sits in front of the real body, which the full curve partly absorbs."""
    c = float(np.median([x for d, x in zip(corr["d"], corr["delta"]) if d < d_max]))
    return dict(corr, d=[0.0, 1.0], delta=[c, c], variant=f"far constant (d < {d_max:g} px)")
