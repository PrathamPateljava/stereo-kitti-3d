"""Part B: 3D car boxes from a disparity map and 2D detections.

Per frame: RANSAC ground plane, then per 2D box a frustum crop, DBSCAN, L-shape fit and size prior.
Options: occlusion_mask (drop pixels of nearer detections), extent_pct (percentile box edges),
lshape_d0 (closeness-criterion floor).
"""
import numpy as np
from sklearn.cluster import DBSCAN

from .kitti import Object3D, wrap_angle

DEFAULT_GROUND = (np.array([0.0, -1.0, 0.0]), 1.65)  # KITTI camera height is about 1.65 m
HEADING_X_EDGES = (-8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0)  # lateral bins (m) for the heading prior


# ---------------------------------------------------------------- ground plane
def fit_ground_plane(pts, iters=200, thresh=0.08, seed=0):
    """RANSAC plane with a near-vertical normal. Returns (n, d) with n pointing up
    (n_y < 0 since y points down), so height above ground is pts @ n + d."""
    if len(pts) < 50:
        return DEFAULT_GROUND
    rng = np.random.default_rng(seed)
    best, best_count = None, 0
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if abs(n[1]) < 0.9:
            continue
        if n[1] > 0:
            n = -n
        inl = np.abs(pts @ n - n @ s[0]) < thresh
        if inl.sum() > best_count:
            best, best_count = inl, inl.sum()
    if best is None or best_count < 30:
        return DEFAULT_GROUND
    # least-squares refinement on the inliers
    p = pts[best]
    c = p.mean(axis=0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][-1]
    if n[1] > 0:
        n = -n
    return n, -n @ c


def ground_from_disparity(disp, calib, cfg, stride=4):
    """Fit the ground on a subsample of the lower image half."""
    hgt = disp.shape[0]
    sub = disp[hgt // 2::stride, ::stride]
    vv, uu = np.nonzero(sub > 0)
    if len(vv) == 0:
        return DEFAULT_GROUND
    d = sub[vv, uu]
    pts = calib.img_to_rect(uu * stride, vv * stride + hgt // 2, calib.fu * calib.baseline / d)
    keep = (pts[:, 2] > 4) & (pts[:, 2] < 40) & (pts[:, 1] > 0.8) & (pts[:, 1] < 2.5)
    return fit_ground_plane(pts[keep], cfg["ground_iters"], cfg["ground_thresh"])


def ground_y(ground, x, z):
    n, d = ground
    return -(n[0] * x + n[2] * z + d) / n[1]


# ---------------------------------------------------------------- frustum
def frustum_points(disp, calib, box, max_depth, shrink=0.1):
    """Back-project the valid disparity pixels inside a (shrunk) 2D box.
    Returns Nx3 points and the matching pixel coordinates (u, v)."""
    hgt, wid = disp.shape
    x1, y1, x2, y2 = box
    sx, sy = (x2 - x1) * shrink, (y2 - y1) * shrink
    u0, u1 = int(max(0, np.floor(x1 + sx))), int(min(wid, np.ceil(x2 - sx)))
    v0, v1 = int(max(0, np.floor(y1 + sy))), int(min(hgt, np.ceil(y2 - sy)))
    empty = np.zeros((0, 3)), (np.zeros(0), np.zeros(0))
    if u1 <= u0 or v1 <= v0:
        return empty
    sub = disp[v0:v1, u0:u1]
    vv, uu = np.nonzero(sub > 0)
    if len(vv) == 0:
        return empty
    z = calib.fu * calib.baseline / sub[vv, uu]
    keep = z < max_depth
    u, v = uu[keep] + u0, vv[keep] + v0
    return calib.img_to_rect(u, v, z[keep]), (u, v)


def select_cluster(pts, ref_z, eps, min_samples, max_points, seed=0):
    """DBSCAN in bird's-eye view; keep the large cluster closest to the reference depth."""
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(pts[:, [0, 2]])
    best, best_score = None, -np.inf
    for lab in set(labels) - {-1}:
        c = pts[labels == lab]
        score = len(c) * np.exp(-abs(np.median(c[:, 2]) - ref_z) / 2.0)
        if score > best_score:
            best, best_score = c, score
    return best


# ---------------------------------------------------------------- box fitting
def lshape_fit(xz, step_deg=1.0, d0=0.01, extent_pct=0.0):
    """L-shape fitting (Zhang et al., IV 2017) with the closeness criterion.
    Returns theta and the point extents along e1=(cos, sin) and e2=(-sin, cos);
    extent_pct > 0 takes the extents at percentiles pct and 100 - pct instead of min / max."""
    th = np.deg2rad(np.arange(0.0, 90.0, step_deg))
    e1 = np.stack([np.cos(th), np.sin(th)])        # 2xA
    e2 = np.stack([-np.sin(th), np.cos(th)])
    c1, c2 = xz @ e1, xz @ e2                       # NxA
    if extent_pct > 0:
        # trimmed edges per angle; points beyond them are outliers and do not vote
        lo1, hi1 = np.percentile(c1, [extent_pct, 100.0 - extent_pct], axis=0)
        lo2, hi2 = np.percentile(c2, [extent_pct, 100.0 - extent_pct], axis=0)
    else:
        lo1, hi1, lo2, hi2 = c1.min(0), c1.max(0), c2.min(0), c2.max(0)
    d1 = np.minimum(hi1 - c1, c1 - lo1)
    d2 = np.minimum(hi2 - c2, c2 - lo2)
    d = np.minimum(d1, d2)
    d = np.where((d1 < 0) | (d2 < 0), np.inf, d)
    beta = (1.0 / np.maximum(d, d0)).sum(0)
    k = int(np.argmax(beta))
    return th[k], (lo1[k], hi1[k]), (lo2[k], hi2[k])


def pca_fit(xz, extent_pct=0.0):
    """Ablation baseline for lshape_fit: the box axis is the principal axis of the BEV points
    (largest-variance direction), folded into [0, 90) deg like lshape_fit. Same return value."""
    c = xz - xz.mean(0)
    _, vecs = np.linalg.eigh(c.T @ c)
    th = float(np.mod(np.arctan2(vecs[1, -1], vecs[0, -1]), np.pi / 2))
    e1, e2 = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    c1, c2 = xz @ e1, xz @ e2
    q = (extent_pct, 100.0 - extent_pct) if extent_pct > 0 else (0.0, 100.0)
    return th, tuple(np.percentile(c1, q)), tuple(np.percentile(c2, q))


def _extend(lo, hi, target):
    """Grow an observed extent to the prior size, keeping the side nearest the camera."""
    obs = hi - lo
    new = target if obs < target else min(obs, 1.25 * target)
    if np.isclose(new, obs):
        return lo, hi
    if lo <= 0.0 <= hi:
        mid = 0.5 * (lo + hi)
        return mid - new / 2, mid + new / 2
    if abs(lo) <= abs(hi):
        return lo, lo + new
    return hi - new, hi


def fit_box(pts, ground, prior, step_deg=1.0, extent_pct=0.0, d0=0.01, method="lshape"):
    """Oriented box for one car's points. prior = (h, w, l). Returns h, w, l, loc, ry.
    method: "lshape" (closeness criterion) or "pca" (principal axis, ablation)."""
    h_p, w_p, l_p = prior
    xz = pts[:, [0, 2]]
    if method == "pca":
        th, (a0, a1), (b0, b1) = pca_fit(xz, extent_pct)
    else:
        th, (a0, a1), (b0, b1) = lshape_fit(xz, step_deg, d0=d0, extent_pct=extent_pct)
    e1 = np.array([np.cos(th), np.sin(th)])
    e2 = np.array([-np.sin(th), np.cos(th)])
    L1, L2 = a1 - a0, b1 - b0
    if max(L1, L2) > 1.3 * w_p:          # a long side is visible
        len_axis = 1 if L1 >= L2 else 2
    else:                                 # one face only: length runs along the viewing ray
        view = xz.mean(0) / (np.linalg.norm(xz.mean(0)) + 1e-9)
        len_axis = 1 if abs(e1 @ view) >= abs(e2 @ view) else 2
    if len_axis == 1:
        (a0, a1), (b0, b1) = _extend(a0, a1, l_p), _extend(b0, b1, w_p)
        l, w, direction = a1 - a0, b1 - b0, e1
    else:
        (a0, a1), (b0, b1) = _extend(a0, a1, w_p), _extend(b0, b1, l_p)
        l, w, direction = b1 - b0, a1 - a0, e2
    cx, cz = e1 * (a0 + a1) / 2 + e2 * (b0 + b1) / 2
    ry = wrap_angle(np.arctan2(-direction[1], direction[0]))
    loc = np.array([cx, ground_y(ground, cx, cz), cz])
    return h_p, w, l, loc, ry


# ---------------------------------------------------------------- heading sign
def heading_prior_from_labels(objects, edges=HEADING_X_EDGES):
    """P(ry in [0, pi)) per lateral-position bin, from labelled cars.

    Stereo points give a box's axis but not which end is the front. On right-hand-traffic
    roads, cars left of the camera are mostly oncoming (ry in [0, pi)) and cars ahead or to
    the right mostly drive away, so position alone resolves most of the ambiguity."""
    x = np.array([o.loc[0] for o in objects])
    toward = np.isclose(np.mod([o.ry for o in objects], 2 * np.pi), np.mod([o.ry for o in objects], np.pi))
    k = np.digitize(x, edges)
    p = [float(toward[k == b].mean()) if (k == b).any() else 0.5 for b in range(len(edges) + 1)]
    return {"x_edges": list(map(float, edges)), "p_toward": p}


def orient_heading(ry, x, heading_prior):
    """Pick ry or ry + pi (same box axis) by the heading prior at lateral position x."""
    if heading_prior is None:
        return ry
    b = int(np.digitize(x, heading_prior["x_edges"]))
    want_toward = heading_prior["p_toward"][b] >= 0.5
    axis = float(np.mod(ry, np.pi))                       # candidate in [0, pi)
    return wrap_angle(axis if want_toward else axis - np.pi)


def _reference_depth(pts, u, v, box):
    """Median depth of the central part of the box, where the car itself is."""
    x1, y1, x2, y2 = box
    central = (abs(u - (x1 + x2) / 2) < (x2 - x1) / 4) & (abs(v - (y1 + y2) / 2) < (y2 - y1) / 4)
    return np.median(pts[central, 2]) if central.sum() >= 5 else np.median(pts[:, 2])


def mask_occluders(crops, boxes2d, margin):
    """Drop each crop's pixels that fall inside the 2D box of a detection whose reference depth
    is more than margin metres nearer. crops: list of (pts, u, v, ref_z) or None."""
    out = []
    for i, c in enumerate(crops):
        if c is None:
            out.append(None)
            continue
        pts, u, v, ref_z = c
        keep = np.ones(len(pts), bool)
        for j, cj in enumerate(crops):
            if j == i or cj is None or cj[3] >= ref_z - margin:
                continue
            x1, y1, x2, y2 = boxes2d[j]
            keep &= ~((u >= x1) & (u <= x2) & (v >= y1) & (v <= y2))
        if keep.all():
            out.append(c)
        elif keep.sum() >= 5:
            pts, u, v = pts[keep], u[keep], v[keep]
            out.append((pts, u, v, _reference_depth(pts, u, v, boxes2d[i])))
        else:                       # almost fully covered: keep the unmasked crop
            out.append(c)
    return out


def estimate_boxes(disp, calib, boxes2d, scores, cfg, prior, max_depth=80.0, heading_prior=None):
    """3D Car boxes (KITTI Object3D) for one frame. heading_prior (from
    heading_prior_from_labels) picks the front/back of each box; None keeps the fit's sign."""
    ground = ground_from_disparity(disp, calib, cfg)
    n, d = ground
    extent_pct = float(cfg.get("extent_pct", 0.0))
    # pass 1: frustum crop, height filter and reference depth for every detection
    crops = []
    for box in boxes2d:
        pts, (u, v) = frustum_points(disp, calib, box, max_depth, cfg["box_shrink"])
        if len(pts):
            height = pts @ n + d
            keep = (height > cfg["min_height"]) & (height < cfg["max_height"])
            pts, u, v = pts[keep], u[keep], v[keep]
        crops.append((pts, u, v, _reference_depth(pts, u, v, box)) if len(pts) >= 5 else None)
    if cfg.get("occlusion_mask", False):
        crops = mask_occluders(crops, boxes2d, float(cfg.get("occlusion_margin", 1.0)))
    # pass 2: isolate the car and fit its box
    out = []
    for box, score, crop in zip(boxes2d, scores, crops):
        if crop is None:
            continue
        pts, _, _, ref_z = crop
        obj_pts = None
        if len(pts) >= cfg["min_points"]:
            obj_pts = select_cluster(pts, ref_z, cfg["dbscan_eps"], cfg["dbscan_min_samples"],
                                     cfg["max_points"])
        if obj_pts is not None and len(obj_pts) >= cfg["min_points"]:
            h, w, l, loc, ry = fit_box(obj_pts, ground, prior, cfg["lshape_step_deg"], extent_pct,
                                       float(cfg.get("lshape_d0", 0.01)),
                                       cfg.get("fit_method", "lshape"))
        else:
            # too few points to fit: place a prior-sized box heading away from the camera
            h, w, l = prior
            z = ref_z + l / 2
            x = calib.img_to_rect((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, z)[0]
            loc, ry, score = np.array([x, ground_y(ground, x, z), z]), -np.pi / 2, score * 0.5
        ry = orient_heading(ry, loc[0], heading_prior)
        alpha = wrap_angle(ry - np.arctan2(loc[0], loc[2]))
        out.append(Object3D("Car", -1, -1, alpha, np.asarray(box, float), h, w, l, loc, ry, float(score)))
    return out
