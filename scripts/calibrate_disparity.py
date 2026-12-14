"""Fit a per-method disparity correction on labelled train cars.
Writes outputs/disp_correction/<method>.json, for use with run_baseline.py --disp-correction.
"""
import argparse
import json

import numpy as np

import _bootstrap  # noqa: F401
from stereo3d.config import SPLITS_DIR, add_path_args, config_from_args, object_dir
from stereo3d.dispcorr import apply_correction, car_pixel_pairs, correction_path, fit_correction
from stereo3d.kitti import KittiObject, read_split
from stereo3d.stereo import read_disparity

Z_EDGES = (0, 10, 20, 30, 40, 80)


def bias_table(pairs, corr, fb_med):
    rows = []
    for a, b in zip(Z_EDGES[:-1], Z_EDGES[1:]):
        m = (pairs[:, 2] >= a) & (pairs[:, 2] < b)
        if m.sum() == 0:
            continue
        d, ref = pairs[m, 0], pairs[m, 1]
        dc = apply_correction(d, corr)
        rows.append((f"{a}-{b} m", int(m.sum()), np.median(d - ref), np.median(fb_med / d - fb_med / ref),
                     np.median(dc - ref), np.median(fb_med / dc - fb_med / ref)))
    return rows


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__,
                                               formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()
    cfg = config_from_args(args)
    ds = KittiObject(object_dir(cfg))
    ids = read_split(SPLITS_DIR / f"{args.split}.txt")[: args.limit]
    for m in args.methods:
        pairs, fbs = [], []
        for idx in ids:
            p = cfg["output_root"] / "disparity" / m / f"{idx}.png"
            if not p.exists():
                continue
            calib = ds.calib(idx)
            pairs.append(car_pixel_pairs(read_disparity(p), calib, ds.labels(idx)))
            fbs.append(calib.fu * calib.baseline)
        if not pairs:
            raise SystemExit(f"{m}: no cached disparities for {args.split}[:{args.limit}]")
        pairs = np.concatenate(pairs)
        corr = fit_correction(pairs[:, 0], pairs[:, 1])
        corr.update(method=m, split=args.split, frames=len(fbs), pixels=len(pairs))
        path = correction_path(cfg["output_root"], m)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(corr, indent=2))
        print(f"\n[{m}] {len(fbs)} frames, {len(pairs)} car pixels -> {path}")
        print("  delta(d):  " + "  ".join(f"{d:.1f}:{x:+.2f}" for d, x in zip(corr["d"], corr["delta"])))
        print("     bin      px    dd before  dz before  |  dd after  dz after   (dd = pred - ref px, dz m)")
        for r in bias_table(pairs, corr, float(np.median(fbs))):
            print(f"  {r[0]:>7} {r[1]:7d}   {r[2]:+7.3f}   {r[3]:+7.2f}   |  {r[4]:+7.3f}  {r[5]:+7.2f}")


if __name__ == "__main__":
    main()
