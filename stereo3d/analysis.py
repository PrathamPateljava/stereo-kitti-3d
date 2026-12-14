"""Distance-binned error analysis for detections (missed / dropped / placed) and stereo depth."""
import numpy as np

from .kitti import wrap_angle
from .rotated_iou import rotate_iou_cpu
from .stereo.metrics import outliers

DEFAULT_EDGES = (0, 10, 20, 30, 40, 80)
# KITTI Stereo 2015 calibration is not staged; its focal lengths are 707-721 px with a
# 0.54 m baseline, so depth labels on that side are approximate (bins are exact in disparity).
STEREO2015_FB = 721.5 * 0.54


def bin_labels(edges):
    return [f"{a:g}-{b:g} m" for a, b in zip(edges[:-1], edges[1:])]


def bin_index(z, edges):
    """Bin of each depth, -1 outside [edges[0], edges[-1])."""
    z = np.asarray(z, float)
    i = np.searchsorted(edges, z, side="right") - 1
    return np.where((z >= edges[0]) & (z < edges[-1]), i, -1)


def iou2d_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def greedy_match(iou, thresh):
    """One-to-one pairs (row, col), highest IoU first, IoU >= thresh."""
    pairs, used_r, used_c = [], set(), set()
    if iou.size == 0:
        return pairs
    rows, cols = np.unravel_index(np.argsort(-iou, axis=None), iou.shape)
    for r, c in zip(rows, cols):
        if iou[r, c] < thresh:
            break
        if r not in used_r and c not in used_c:
            pairs.append((int(r), int(c)))
            used_r.add(r)
            used_c.add(c)
    return pairs


def bev_box(o):
    return [o.loc[0], o.loc[2], o.l, o.w, o.ry]


def _is_fallback(p, det_boxes, det_scores):
    if det_scores is None or p.score is None or not len(det_boxes):
        return bool(np.isclose(abs(p.ry), np.pi / 2, atol=1e-3))
    k = int(np.argmin(np.abs(np.asarray(det_boxes) - p.box2d).sum(1)))
    return bool(np.isclose(p.score, 0.5 * det_scores[k], atol=1e-3))


def analyze_frame(gt_objs, det_boxes, preds, iou_thresh=0.5, det_scores=None):
    """Per-GT-car records and unmatched-prediction depths for one frame.
    det_scores (the 2D detector's, aligned with det_boxes) identify prior-only fallback boxes,
    which estimate_boxes writes with half the detection score. Without them a box heading
    exactly +-90 deg counts as fallback, which over-counts (fitted boxes snap there too)."""
    cars = [o for o in gt_objs if o.type == "Car" and o.difficulty() >= 0]
    gt_boxes = np.array([o.box2d for o in cars]).reshape(-1, 4)
    det_hit = {r for r, _ in greedy_match(iou2d_matrix(gt_boxes, det_boxes), iou_thresh)}
    pred_boxes = np.array([p.box2d for p in preds]).reshape(-1, 4)
    pairs = dict(greedy_match(iou2d_matrix(gt_boxes, pred_boxes), iou_thresh))
    records = []
    for i, g in enumerate(cars):
        rec = {"z": float(g.loc[2]), "difficulty": g.difficulty(), "detected": i in det_hit or i in pairs,
               "placed": i in pairs}
        if i in pairs:
            p = preds[pairs[i]]
            rec["dz"] = float(p.loc[2] - g.loc[2])
            rec["centre_err"] = float(np.hypot(p.loc[0] - g.loc[0], p.loc[2] - g.loc[2]))
            rec["bev_iou"] = float(rotate_iou_cpu(np.array([bev_box(p)]), np.array([bev_box(g)]))[0, 0])
            err = float(np.degrees(abs(wrap_angle(p.ry - g.ry))))       # 0..180
            rec["flipped"] = err > 90                                    # box faces backwards
            rec["heading_err"] = min(err, 180 - err)                     # axis error, 0..90
            rec["fallback"] = _is_fallback(p, det_boxes, det_scores)
        records.append(rec)
    # a prediction is a false positive unless it overlaps any labelled car-like object
    others = np.array([o.box2d for o in gt_objs if o.type in ("Car", "Van", "DontCare")]).reshape(-1, 4)
    ov = iou2d_matrix(pred_boxes, others)
    fp_z = [float(p.loc[2]) for k, p in enumerate(preds)
            if k not in pairs.values() and (ov.shape[1] == 0 or ov[k].max() < iou_thresh)]
    return records, fp_z


def summarize_detection(records, fp_z, edges=DEFAULT_EDGES):
    """Rows per depth bin (plus an 'all' row)."""
    idx = bin_index([r["z"] for r in records], edges)
    fidx = bin_index(fp_z, edges)
    labels = bin_labels(edges)
    rows = []
    for b, label in [(k, labels[k]) for k in range(len(labels))] + [(None, "all")]:
        sel = [r for r, i in zip(records, idx) if (i == b if b is not None else i >= 0)]
        n = len(sel)
        placed = [r for r in sel if r["placed"]]
        row = {"bin": label, "n_gt": n,
               "detected_pct": 100.0 * sum(r["detected"] for r in sel) / n if n else np.nan,
               "placed_pct": 100.0 * len(placed) / n if n else np.nan,
               "dropped_pct": 100.0 * sum(r["detected"] and not r["placed"] for r in sel) / n if n else np.nan,
               "fp": int((fidx == b).sum() if b is not None else (fidx >= 0).sum())}
        if placed:
            dz = np.array([r["dz"] for r in placed])
            iou = np.array([r["bev_iou"] for r in placed])
            row.update({
                "median_abs_dz": float(np.median(np.abs(dz))),
                "mean_dz": float(dz.mean()),
                "median_centre_err": float(np.median([r["centre_err"] for r in placed])),
                "median_heading_err": float(np.median([r["heading_err"] for r in placed])),
                "flipped_pct": 100.0 * np.mean([r["flipped"] for r in placed]),
                "fallback_pct": 100.0 * np.mean([r["fallback"] for r in placed]),
                "bev_iou50_pct": 100.0 * (iou >= 0.5).mean(),
                "bev_iou70_pct": 100.0 * (iou >= 0.7).mean(),
            })
        row["good50_of_gt_pct"] = 100.0 * sum(r.get("bev_iou", 0) >= 0.5 for r in sel) / n if n else np.nan
        rows.append(row)
    return rows


def stereo_frame_bins(pred, gt, edges=DEFAULT_EDGES, fb=STEREO2015_FB):
    """Per-bin sums for one Stereo 2015 frame, binned by GT depth fb / d_gt.
    Predicted pixels only (that is what becomes pseudo-LiDAR)."""
    gt_valid = gt > 0
    z_gt = np.where(gt_valid, fb / np.maximum(gt, 1e-6), np.inf)
    idx = bin_index(z_gt, edges)
    bad, err = outliers(pred, gt)
    est = gt_valid & (pred > 0)
    dz = np.abs(fb / np.maximum(pred, 1e-6) - z_gt)
    out = []
    for b in range(len(edges) - 1):
        m_gt = gt_valid & (idx == b)
        m = est & (idx == b)
        out.append({"n_gt": int(m_gt.sum()), "n_est": int(m.sum()), "bad": int(bad[m].sum()),
                    "err": float(err[m].sum()), "dz": dz[m].astype(np.float32)})
    return out


def summarize_stereo(frames, edges=DEFAULT_EDGES):
    rows = []
    for b, label in enumerate(bin_labels(edges)):
        n_gt = sum(f[b]["n_gt"] for f in frames)
        n = sum(f[b]["n_est"] for f in frames)
        dz = np.concatenate([f[b]["dz"] for f in frames]) if frames else np.zeros(0)
        rows.append({"bin": label, "n_gt": n_gt,
                     "density": 100.0 * n / n_gt if n_gt else np.nan,
                     "D1_est": 100.0 * sum(f[b]["bad"] for f in frames) / n if n else np.nan,
                     "EPE_est": sum(f[b]["err"] for f in frames) / n if n else np.nan,
                     "median_abs_dz": float(np.median(dz)) if len(dz) else np.nan})
    return rows
