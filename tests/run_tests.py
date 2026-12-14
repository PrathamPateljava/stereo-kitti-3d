"""Offline tests (no KITTI data, no GPU, no torch):  python tests/run_tests.py"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stereo3d.analysis import analyze_frame, bin_index, summarize_detection  # noqa: E402
from stereo3d.boxfit import (estimate_boxes, fit_box, ground_from_disparity,  # noqa: E402
                             heading_prior_from_labels, orient_heading)
from stereo3d.config import load_config  # noqa: E402
from stereo3d.dispcorr import apply_correction, cuboid_depth, fit_correction, far_constant  # noqa: E402
from stereo3d.kitti import Calib, Object3D, box_corners, object_corners, read_label, write_label, wrap_angle  # noqa: E402
from stereo3d.rotated_iou import rotate_iou_cpu  # noqa: E402
from stereo3d.stereo import read_disparity, sgbm, write_disparity  # noqa: E402
from stereo3d.stereo.bm import block_match, census_transform  # noqa: E402
from stereo3d.stereo.sgm import DIRECTIONS as SGM_DIRECTIONS, aggregate, sgm  # noqa: E402
from stereo3d.stereo.metrics import frame_counts, interpolate_background, summarize  # noqa: E402
import synthetic  # noqa: E402

CFG = load_config()


def bev_iou(a, b):
    box = lambda o: [o.loc[0], o.loc[2], o.l, o.w, o.ry]
    return float(rotate_iou_cpu(np.array([box(a)]), np.array([box(b)]))[0, 0])


def test_calib_roundtrip():
    calib = Calib(synthetic.P2, synthetic.P3)
    assert abs(calib.baseline - 0.532) < 0.01, calib.baseline
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-10, 10, 200), rng.uniform(-1, 2, 200), rng.uniform(5, 60, 200)]
    px, _ = calib.rect_to_img(pts)
    back = calib.img_to_rect(px[:, 0], px[:, 1], pts[:, 2])
    assert np.abs(back - pts).max() < 0.03, np.abs(back - pts).max()   # P2[2,3] causes mm-level error


def test_label_roundtrip():
    o = Object3D("Car", 0.0, 1, -1.57, np.array([100, 150, 200, 220.5]), 1.5, 1.6, 3.9,
                 np.array([1.0, 1.65, 20.0]), -1.6, 0.87)
    with tempfile.TemporaryDirectory() as d:
        write_label(Path(d) / "000001.txt", [o, o])
        objs = read_label(Path(d) / "000001.txt")
    assert len(objs) == 2 and objs[0].type == "Car" and abs(objs[0].score - 0.87) < 1e-4
    assert np.allclose(objs[0].loc, o.loc) and abs(objs[0].ry - o.ry) < 1e-3


def test_corner_convention():
    c = box_corners(1.5, 1.6, 4.0, [0, 1.65, 10], -np.pi / 2)  # heading straight away
    assert np.isclose(np.ptp(c[:, 2]), 4.0) and np.isclose(np.ptp(c[:, 0]), 1.6)
    assert np.isclose(c[:4, 1], 1.65).all() and np.isclose(c[4:, 1], 0.15).all()  # bottom then top


def test_disparity_png():
    disp = np.random.default_rng(1).uniform(0, 190, (50, 60)).astype(np.float32)
    disp[:5] = 0
    with tempfile.TemporaryDirectory() as d:
        write_disparity(Path(d) / "x.png", disp)
        back = read_disparity(Path(d) / "x.png")
    assert np.abs(back - disp).max() <= 1 / 512 + 1e-6 and (back[:5] == 0).all()


def test_rotated_iou():
    b = np.array([[0, 0, 4, 2, 0.3]])
    assert np.isclose(rotate_iou_cpu(b, b)[0, 0], 1, atol=1e-6)
    a = np.array([[0, 0, 2, 2, 0.0]])
    s = np.array([[1, 0, 2, 2, 0.0]])
    assert np.isclose(rotate_iou_cpu(a, s)[0, 0], 1 / 3, atol=1e-6)
    assert np.isclose(rotate_iou_cpu(a, s, 2)[0, 0], 2.0, atol=1e-6)
    sq = np.array([[0, 0, 2, 2, np.pi / 2]])
    assert np.isclose(rotate_iou_cpu(a, sq)[0, 0], 1, atol=1e-6)
    assert rotate_iou_cpu(a, np.array([[10, 10, 2, 2, 0.0]]))[0, 0] == 0
    # random pairs against Monte Carlo
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = np.r_[rng.uniform(-1, 1, 2), rng.uniform(1, 4, 2), rng.uniform(-np.pi, np.pi)]
        q = np.r_[rng.uniform(-1, 1, 2), rng.uniform(1, 4, 2), rng.uniform(-np.pi, np.pi)]
        pts = rng.uniform(-5, 5, (200000, 2))

        def inside(bx):
            d = pts - bx[:2]
            c, s_ = np.cos(bx[4]), np.sin(bx[4])
            lx, ly = d[:, 0] * c + d[:, 1] * s_, -d[:, 0] * s_ + d[:, 1] * c
            return (abs(lx) <= bx[2] / 2) & (abs(ly) <= bx[3] / 2)

        mc = (inside(p) & inside(q)).mean() * 100
        got = rotate_iou_cpu(p[None], q[None], 2)[0, 0]
        assert abs(mc - got) < 0.1, (mc, got)


def test_fit_box_partial_view():
    h, w, l, ry = 1.5, 1.6, 3.9, -0.6
    loc = np.array([3.0, 1.65, 18.0])
    c = box_corners(h, w, l, loc, ry)[:4][:, [0, 2]]
    # sample the two faces nearest the camera (as stereo would see them)
    near = np.argmin(np.linalg.norm(c, axis=1))
    rng = np.random.default_rng(0)
    pts = []
    for nb in ((near + 1) % 4, (near - 1) % 4):
        t = rng.uniform(0, 1, 300)
        xz = c[near] + t[:, None] * (c[nb] - c[near]) + rng.normal(0, 0.05, (300, 2))
        pts.append(np.c_[xz[:, 0], rng.uniform(0.5, 1.4, 300), xz[:, 1]])
    pts = np.vstack(pts)
    ground = (np.array([0, -1.0, 0]), 1.65)
    fh, fw, fl, floc, fry = fit_box(pts, ground, (h, w, l))
    pred = Object3D("Car", 0, 0, 0, np.zeros(4), fh, fw, fl, floc, fry)
    gt = Object3D("Car", 0, 0, 0, np.zeros(4), h, w, l, loc, ry)
    iou = bev_iou(pred, gt)
    assert iou > 0.7, iou
    assert abs(wrap_angle(2 * (fry - ry))) < np.deg2rad(6), (fry, ry)  # heading up to 180 deg
    # a few stray points 3 m in front of the car stretch min/max extents, not percentile ones
    stray = np.c_[np.full(8, c[near][0]), np.full(8, 1.0), np.full(8, c[near][1] - 3.0)]
    noisy = np.vstack([pts, stray])
    dz_minmax = fit_box(noisy, ground, (h, w, l))[3][2] - loc[2]
    dz_pct = fit_box(noisy, ground, (h, w, l), extent_pct=2.0)[3][2] - loc[2]
    assert dz_minmax < -0.5 and abs(dz_pct) < 0.3, (dz_minmax, dz_pct)


def test_mask_occluders():
    from stereo3d.boxfit import mask_occluders
    # car A at 20 m (box 0..100), nearer car B at 10 m covering columns 60..100 of A
    u = np.repeat(np.arange(100), 2).astype(float)
    v = np.full(200, 50.0)
    z = np.where(u >= 60, 10.0, 20.0)             # A's crop sees B where they overlap
    pts = np.c_[np.zeros(200), np.zeros(200), z]
    a = (pts, u, v, 20.0)
    ub = np.arange(60, 140, dtype=float)
    b = (np.c_[np.zeros(80), np.zeros(80), np.full(80, 10.0)], ub, np.full(80, 50.0), 10.0)
    boxes = [(0, 0, 100, 100), (60, 0, 140, 100)]
    ma, mb, _ = mask_occluders([a, b, None], boxes + [(0, 0, 1, 1)], 1.0)
    assert (ma[0][:, 2] == 20).all() and len(ma[0]) == 120 and ma[3] == 20
    assert len(mb[0]) == 80                         # the nearer car is untouched


def _shifted_pair(disp=12, h=60, w=160, seed=5):
    """Random texture and a copy shifted by a constant disparity: right(u) = left(u + disp)."""
    tex = (np.random.default_rng(seed).random((h, w + disp)) * 255).astype(np.uint8)
    tex = np.repeat(tex[:, :, None], 3, axis=2)
    return tex[:, :w].copy(), tex[:, disp:].copy()


def test_census_transform():
    g = np.zeros((5, 5), np.float32)
    g[2, 2] = 10                                     # centre brighter than every neighbour
    assert census_transform(g, (3, 3))[2, 2] == np.uint64(0xFF)
    assert census_transform(-g, (3, 3))[2, 2] == np.uint64(0)


def test_block_match_constant_shift():
    left, right = _shifted_pair(disp=12)
    cfg = {"num_disparities": 32, "bm": {"window": 7}}
    for cost in ("sad", "census"):
        disp = block_match(left, right, cfg, cost=cost)
        core = disp[5:-5, 25:-10]                    # skip borders and u < D
        good = np.abs(core - 12) < 0.5
        assert good.mean() > 0.95, (cost, good.mean())


def _naive_aggregate(C, p1, p2, dirs):
    """Eq. 2 written out directly, pixel by pixel (slow reference)."""
    H, W, D = C.shape
    S = np.zeros((H, W, D), np.int64)
    for dy, dx in dirs:
        L = np.zeros((H, W, D), np.int64)
        ys = range(H) if dy >= 0 else range(H - 1, -1, -1)
        xs = list(range(W)) if dx >= 0 else list(range(W - 1, -1, -1))
        for y in ys:
            for x in xs:
                py, px = y - dy, x - dx
                if not (0 <= py < H and 0 <= px < W) or (dy == 0 and dx == 0):
                    L[y, x] = C[y, x]
                    continue
                lp = L[py, px]
                mn = lp.min()
                for d in range(D):
                    cands = [lp[d], mn + p2]
                    if d > 0:
                        cands.append(lp[d - 1] + p1)
                    if d < D - 1:
                        cands.append(lp[d + 1] + p1)
                    L[y, x, d] = C[y, x, d] + min(cands) - mn
        S += L
    return S


def test_sgm_aggregation_matches_eq2():
    C = np.random.default_rng(7).integers(0, 60, (9, 11, 6)).astype(np.uint16)
    for paths in (4, 8):
        got = aggregate(C, 10, 120, paths)
        want = _naive_aggregate(C.astype(np.int64), 10, 120, SGM_DIRECTIONS[paths])
        assert (got.astype(np.int64) == want).all(), paths


def test_sgm_constant_shift():
    left, right = _shifted_pair(disp=12)
    cfg = {"num_disparities": 32}
    for opts in ({"cost": "census"}, {"cost": "sad"}, {"cost": "census", "paths": 4}):
        disp = sgm(left, right, dict(cfg, sgm=opts))
        good = np.abs(disp[5:-5, 25:-10] - 12) < 0.5
        assert good.mean() > 0.95, (opts, good.mean())
    # the post-filters keep a clean constant-disparity surface
    disp = sgm(left, right, dict(cfg, sgm={"speckle_size": 100, "speckle_range": 2, "uniqueness": 10}))
    assert (np.abs(disp[5:-5, 25:-10] - 12) < 0.5).mean() > 0.9


def test_remove_speckles():
    from stereo3d.stereo.sgm import remove_speckles
    disp = np.full((40, 40), 20.0, np.float32)
    disp[10:13, 10:13] = 50.0                        # 9-px island: removed
    disp[25:35, 25:35] = 40.0                        # 100-px region: kept at max_size 50
    out = remove_speckles(disp, 50, 2)
    assert (out[10:13, 10:13] == 0).all() and (out[25:35, 25:35] == 40).all()
    assert (out[:5] == 20).all()


def test_stereo_metrics():
    gt = np.full((4, 10), 50.0, np.float32)
    gt[0] = 0                                        # no GT in row 0
    pred = gt.copy()
    pred[1, 3] = 60                                  # 10 px off: outlier
    pred[2, 4] = 51                                  # 1 px off: inlier
    pred[3, 2:5] = 0                                 # gap: filled from neighbours
    filled = interpolate_background(pred)
    assert (filled[3] == 50).all()
    s = summarize([frame_counts(pred, gt)])
    assert np.isclose(s["D1_all"], 100 / 30) and np.isclose(s["EPE_all"], 11 / 30)
    assert np.isclose(s["density"], 100 * 27 / 30) and np.isclose(s["D1_est"], 100 / 27)
    row = np.array([[0, 0, 30, 0, 0, 20, 0]], np.float32)
    assert interpolate_background(row).tolist() == [[30, 30, 30, 20, 20, 20, 20]]


def test_distance_analysis():
    assert bin_index([0, 9.9, 10, 45, 80, -1], np.array([0, 10, 20, 80.0])).tolist() == [0, 0, 1, 2, -1, -1]
    car = lambda z, box: Object3D("Car", 0.0, 0, 0.0, np.array(box, float), 1.5, 1.6, 3.9,
                                  np.array([0.0, 1.65, z]), -np.pi / 2)
    near, far, missed = car(8, [100, 100, 200, 180]), car(35, [400, 150, 430, 180]), car(25, [600, 150, 650, 190])
    # detector finds near and far, box fitting only places near (1 m too deep); one FP at 50 m
    dets = np.array([[100, 100, 200, 180], [400, 150, 430, 180]], float)
    preds = [car(9, [101, 100, 200, 180]), car(50, [900, 150, 950, 190])]
    rec, fp_z = analyze_frame([near, far, missed], dets, preds)
    assert [r["detected"] for r in rec] == [True, True, False]
    assert [r["placed"] for r in rec] == [True, False, False]
    assert np.isclose(rec[0]["dz"], 1.0) and fp_z == [50.0]
    rows = {r["bin"]: r for r in summarize_detection(rec, fp_z, np.array([0, 10, 30, 80.0]))}
    assert rows["0-10 m"]["placed_pct"] == 100 and rows["30-80 m"]["dropped_pct"] == 100
    assert rows["10-30 m"]["detected_pct"] == 0 and rows["30-80 m"]["fp"] == 1
    assert rows["all"]["n_gt"] == 3 and np.isclose(rows["all"]["placed_pct"], 100 / 3)


def test_heading_prior():
    car = lambda x, ry: Object3D("Car", 0.0, 0, 0.0, np.zeros(4), 1.5, 1.6, 3.9, np.array([x, 1.65, 20.0]), ry)
    labels = [car(-6, np.pi / 2)] * 3 + [car(-6, -np.pi / 2)] + [car(3, -np.pi / 2)] * 4
    hp = heading_prior_from_labels(labels, edges=(0.0,))
    assert np.allclose(hp["p_toward"], [0.75, 0.0])
    # same axis, either sign in -> the prior's sign out
    for ry in (-np.pi / 2, np.pi / 2):
        assert np.isclose(orient_heading(ry, -6, hp), np.pi / 2)
        assert np.isclose(orient_heading(ry, 3, hp), -np.pi / 2)
    assert np.isclose(orient_heading(0.3, 3, hp), 0.3 - np.pi)
    assert orient_heading(0.3, 3, None) == 0.3


def test_end_to_end_synthetic():
    left, right, calib, car = synthetic.make_scene()
    disp = sgbm(left, right, CFG["stereo"])
    assert (disp > 0).mean() > 0.6, (disp > 0).mean()
    n, d = ground_from_disparity(disp, calib, CFG["boxfit"])
    assert abs(n[1] + 1) < 0.01 and abs(d - 1.65) < 0.1, (n, d)
    objs = estimate_boxes(disp, calib, [car.box2d], [0.9], CFG["boxfit"], (car.h, car.w, car.l))
    assert len(objs) == 1
    pred = objs[0]
    iou = bev_iou(pred, car)
    print(f"    synthetic car: BEV IoU {iou:.2f}, centre error {np.linalg.norm(pred.loc - car.loc):.2f} m")
    assert iou > 0.5, iou
    assert np.linalg.norm(pred.loc[[0, 2]] - car.loc[[0, 2]]) < 1.0


def test_disp_correction():
    calib = Calib(synthetic.P2, synthetic.P3)
    # box straight ahead, near face at z = 19 (l along x, w along z), bottom at y = 1
    car = Object3D("Car", 0.0, 0, 0.0, np.zeros(4), 1.5, 2.0, 4.0, np.array([0.0, 1.0, 20.0]), 0.0)
    u = np.array([calib.cu, calib.cu, calib.cu + 900])
    v = np.array([calib.cv, calib.cv + calib.fv * 0.5 / 19, calib.cv])
    x = calib.img_to_rect(u[0], v[0], 19.0)
    z = cuboid_depth(calib, car, u, v)
    assert abs(x[1]) < 0.2 and np.isclose(z[0], 19.0) and np.isclose(z[1], 19.0), z
    assert np.isnan(z[2])                                   # ray far to the right misses
    # a ray grazing the side face: rotate 90 deg, the near face moves to z = 18
    car.ry = np.pi / 2
    assert np.isclose(cuboid_depth(calib, car, u[:1], v[:1])[0], 18.0)
    # a constant -0.5 px bias is recovered and removed
    rng = np.random.default_rng(0)
    ref = rng.uniform(4, 60, 20000)
    pred = ref - 0.5 + rng.normal(0, 0.2, ref.size)
    corr = fit_correction(pred, ref)
    fixed = apply_correction(pred.astype(np.float32), corr)
    assert abs(np.median(fixed - ref)) < 0.02 and np.allclose(corr["delta"], 0.5, atol=0.05)
    assert np.allclose(far_constant(corr)["delta"], 0.5, atol=0.05)
    assert apply_correction(np.zeros(3, np.float32), corr).max() == 0    # invalid stays invalid


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t:.1f}s)")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if failed else 0)
