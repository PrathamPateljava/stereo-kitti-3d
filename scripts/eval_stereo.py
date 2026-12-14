"""Score stereo matchers on KITTI Stereo 2015 (D1, EPE, runtime).

Caches disparities in outputs/stereo2015/<method>/ (use --recompute after changes).
"""
import argparse
import json
import time

import cv2
import numpy as np

import _bootstrap  # noqa: F401
from stereo3d.config import add_path_args, config_from_args, stereo2015_dir
from stereo3d.stereo import get_matcher, read_disparity, write_disparity
from stereo3d.stereo.metrics import frame_counts, summarize

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x


def load_img(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def run_method(method, root, ids, cfg, out_dir, recompute):
    disp_dir = out_dir / "disp"
    times_path = out_dir / "times.json"
    times = {} if recompute or not times_path.exists() else json.loads(times_path.read_text())
    matcher = get_matcher(method)
    counts = {"occ": [], "noc": []}
    for idx in tqdm(ids, desc=method, mininterval=5):
        name = f"{idx}_10.png"
        path = disp_dir / name
        if path.exists() and not recompute and idx in times:
            disp = read_disparity(path)
        else:
            left, right = load_img(root / "image_2" / name), load_img(root / "image_3" / name)
            t = time.perf_counter()
            disp = matcher(left, right, cfg["stereo"])
            times[idx] = time.perf_counter() - t
            write_disparity(path, disp)
        fg = None
        obj = root / "obj_map" / name
        if obj.exists():
            fg = cv2.imread(str(obj), cv2.IMREAD_UNCHANGED) > 0
        for gt_kind in counts:
            gt = read_disparity(root / f"disp_{gt_kind}_0" / name)
            counts[gt_kind].append(frame_counts(disp, gt, fg))
    times_path.write_text(json.dumps(times, indent=0))
    res = {k: summarize(v) for k, v in counts.items()}
    res["sec_per_frame"] = float(np.mean([times[i] for i in ids]))
    res["frames"] = len(ids)
    res["stereo_cfg"] = cfg["stereo"]
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    return res


def print_table(results):
    cols = [("D1-all", "occ", "D1_all"), ("D1-fg", "occ", "D1_fg"), ("D1-bg", "occ", "D1_bg"),
            ("D1-all noc", "noc", "D1_all"), ("EPE", "occ", "EPE_all"),
            ("D1 est", "occ", "D1_est"), ("EPE est", "occ", "EPE_est"), ("density", "occ", "density")]
    head = f"{'method':12s}" + "".join(f"{c[0]:>11s}" for c in cols) + f"{'s/frame':>9s}"
    print("\n" + head + "\n" + "-" * len(head))
    for m, r in results.items():
        row = f"{m:12s}"
        for _, kind, key in cols:
            v = r[kind].get(key)
            row += f"{v:11.2f}" if v is not None else f"{'-':>11s}"
        print(row + f"{r['sec_per_frame']:9.2f}")
    print("D1 in % of GT pixels (interpolated, as KITTI), EPE in px; 'est' = predicted pixels only;"
          " density = % of GT pixels with a prediction.")


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__,
                                               formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--methods", nargs="+", default=["sgbm"])
    ap.add_argument("--limit", type=int, default=None, help="first N frames")
    ap.add_argument("--recompute", action="store_true", help="ignore cached disparities")
    args = ap.parse_args()
    cfg = config_from_args(args)
    root = stereo2015_dir(cfg)
    ids = sorted(p.name[:6] for p in (root / "disp_occ_0").glob("*_10.png"))[: args.limit]
    if not ids:
        raise SystemExit(f"no ground truth in {root / 'disp_occ_0'}; run scripts/stage_kitti.py")
    if not (root / "obj_map").exists():
        print(f"note: {root / 'obj_map'} missing, so no D1-fg / D1-bg")
    results = {}
    for m in args.methods:
        out_dir = cfg["output_root"] / "stereo2015" / m
        results[m] = run_method(m, root, ids, cfg, out_dir, args.recompute)
    print(f"\nKITTI Stereo 2015 training, {len(ids)} frames")
    print_table(results)


if __name__ == "__main__":
    main()
