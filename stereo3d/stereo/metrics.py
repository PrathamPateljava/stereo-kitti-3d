"""KITTI Stereo 2015 disparity metrics.

D1: a pixel is an outlier if |d - d_gt| > 3 px AND > 5% of d_gt. D1-all is the percentage
of ground-truth pixels that are outliers. As in the official devkit, invalid predictions
are first filled by background interpolation (each row gap takes the smaller of its two
neighbouring valid disparities), so a sparse method is still scored on every GT pixel.
The pseudo-LiDAR pipeline only ever uses valid predictions, so we also report the same
metrics on predicted pixels only ("est"), together with the density.
"""
import numpy as np

ABS_THRESH, REL_THRESH = 3.0, 0.05


def interpolate_background(disp):
    """Fill invalid (<= 0) pixels row-wise with min(left valid, right valid); edges copy
    the nearest valid value. Rows with no valid pixel stay 0."""
    disp = np.asarray(disp, np.float32)
    valid = disp > 0
    H, W = disp.shape
    cols = np.broadcast_to(np.arange(W), (H, W))
    li = np.maximum.accumulate(np.where(valid, cols, -1), axis=1)
    ri = np.minimum.accumulate(np.where(valid, cols, W)[:, ::-1], axis=1)[:, ::-1]
    has_l, has_r = li >= 0, ri < W
    lv = np.take_along_axis(disp, np.clip(li, 0, W - 1), axis=1)
    rv = np.take_along_axis(disp, np.clip(ri, 0, W - 1), axis=1)
    fill = np.where(has_l & has_r, np.minimum(lv, rv), np.where(has_l, lv, rv))
    fill = np.where(has_l | has_r, fill, 0.0)
    return np.where(valid, disp, fill).astype(np.float32)


def outliers(pred, gt):
    err = np.abs(pred - gt)
    return (err > ABS_THRESH) & (err > REL_THRESH * gt), err


def frame_counts(pred, gt, fg=None):
    """Sums for one frame, so a dataset score can pool pixels across frames.
    Keys: n_<region>, bad_<region>, err_<region> for region in all/fg/bg (interpolated),
    and n_est / bad_est / err_est (predicted pixels only), plus n_gt for density."""
    gt_valid = gt > 0
    filled = interpolate_background(pred)
    bad, err = outliers(filled, gt)
    out = {"n_gt": int(gt_valid.sum())}
    regions = {"all": gt_valid}
    if fg is not None:
        regions["fg"] = gt_valid & fg
        regions["bg"] = gt_valid & ~fg
    for name, m in regions.items():
        out[f"n_{name}"] = int(m.sum())
        out[f"bad_{name}"] = int(bad[m].sum())
        out[f"err_{name}"] = float(err[m].sum())
    est = gt_valid & (pred > 0)
    bad_e, err_e = outliers(pred, gt)
    out["n_est"] = int(est.sum())
    out["bad_est"] = int(bad_e[est].sum())
    out["err_est"] = float(err_e[est].sum())
    return out


def summarize(counts):
    """Pool per-frame counts into percentages (D1) and mean errors (EPE)."""
    tot = {}
    for c in counts:
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v
    res = {}
    for region in ("all", "fg", "bg", "est"):
        n = tot.get(f"n_{region}", 0)
        if n:
            res[f"D1_{region}"] = 100.0 * tot[f"bad_{region}"] / n
            res[f"EPE_{region}"] = tot[f"err_{region}"] / n
    if tot.get("n_gt"):
        res["density"] = 100.0 * tot["n_est"] / tot["n_gt"]
    return res
