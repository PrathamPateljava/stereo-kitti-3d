"""Sweep box-fitting options on cached train frames and report Car AP_R40."""
import argparse
import itertools
import json
import re

import numpy as np

import _bootstrap  # noqa: F401
from evaluate import evaluate
from run_baseline import car_prior, heading_prior
from stereo3d.boxfit import estimate_boxes
from stereo3d.config import SPLITS_DIR, add_path_args, config_from_args, object_dir
from stereo3d.detector2d import read_detections
from stereo3d.kitti import KittiObject, read_label, read_split, write_label
from stereo3d.stereo import read_disparity


def parse_ap(text):
    """Moderate Car AP_R40 for bev / 3d at IoU 0.7 and 0.5 from the evaluator's text."""
    out = {}
    for iou, header in (("0.7", r"AP_R40@0\.70, 0\.70, 0\.70"), ("0.5", r"AP_R40@0\.70, 0\.50, 0\.50")):
        block = re.search(header + r":\n(.*?)(?:\n\S+ AP_R40@|\Z)", text, re.S).group(1)
        for kind in ("bev", "3d", "aos"):
            m = re.search(rf"{kind}\s+AP:\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)", block)
            if m:
                out[f"{kind}@{iou}"] = float(m.group(2))
    return out


def axis_snap_pct(pred_dir, ids):
    """% of boxes whose heading is exactly +-90 deg (the L-shape snapped to the image axes)."""
    ry = [o.ry for i in ids for o in read_label(pred_dir / f"{i}.txt")]
    return 100.0 * float(np.mean(np.isclose(np.abs(ry), np.pi / 2, atol=1e-3))) if ry else 0.0


def settings(masks, margins, pcts, d0s):
    for mask, pct, d0 in itertools.product(masks, pcts, d0s):
        for margin in (margins if mask else [None]):
            tag = (f"mask{margin:g}" if mask else "nomask") + f"_pct{pct:g}" + (f"_d0{d0:g}" if len(d0s) > 1 else "")
            yield tag, {"occlusion_mask": mask, "occlusion_margin": margin or 1.0,
                        "extent_pct": pct, "lshape_d0": d0}


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__,
                                               formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--methods", nargs="+", default=["sgbm", "sgm_filt"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--margins", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--pcts", type=float, nargs="+", default=[0.0, 2.0, 5.0])
    ap.add_argument("--d0s", type=float, nargs="+", default=[0.01])
    ap.add_argument("--masks", type=int, nargs="+", default=[0, 1], help="occlusion_mask values (0/1)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out = cfg["output_root"]
    ds = KittiObject(object_dir(cfg))
    ids = read_split(SPLITS_DIR / f"{args.split}.txt")[: args.limit]
    prior, hprior = car_prior(cfg, ds), heading_prior(cfg, ds)
    det_dir = out / "detections" / cfg["detector"]["name"]

    results = {}
    for m in args.methods:
        frames = []
        for idx in ids:
            dpath, tpath = out / "disparity" / m / f"{idx}.png", det_dir / f"{idx}.txt"
            if not dpath.exists() or not tpath.exists():
                raise SystemExit(f"missing {dpath} or {tpath}: run scripts/run_baseline.py "
                                 f"--split {args.split} --limit {args.limit} --stereo {m} first")
            frames.append((idx, read_disparity(dpath), ds.calib(idx), *read_detections(tpath)))
        results[m] = {}
        for tag, opts in settings([bool(x) for x in args.masks], args.margins, args.pcts, args.d0s):
            bcfg = dict(cfg["boxfit"], **opts)
            run = f"tune/{m}/{tag}"
            pred_dir = out / "preds" / run / "data"
            for idx, disp, calib, boxes, scores in frames:
                write_label(pred_dir / f"{idx}.txt", estimate_boxes(
                    disp, calib, boxes, scores, bcfg, prior, cfg["pointcloud"]["max_depth"], hprior))
            ap_mod = parse_ap(evaluate(cfg, run, args.split, args.limit))
            ap_mod["axis_snap_pct"] = axis_snap_pct(pred_dir, ids)
            results[m][tag] = dict(opts, **ap_mod)
            print(f"{m:10s} {tag:22s} " + "  ".join(f"{k} {v:5.2f}" for k, v in ap_mod.items()), flush=True)

    path = out / "analysis" / f"tune_boxfit_{args.split}_{len(ids)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    print(f"wrote {path}  (Car AP_R40, Moderate)")


if __name__ == "__main__":
    main()
