"""End-to-end run: stereo depth -> 2D detections -> 3D boxes -> KITTI prediction files.

Disparities and detections are cached under outputs/, so re-running after a box-fitting
change only redoes Part B.
"""
import argparse
import json
import time

import _bootstrap  # noqa: F401
from stereo3d.boxfit import estimate_boxes, heading_prior_from_labels
from stereo3d.config import SPLITS_DIR, add_path_args, config_from_args, object_dir
from stereo3d.dispcorr import apply_correction, far_constant, load_correction
from stereo3d.detector2d import read_detections, write_detections
from stereo3d.kitti import KittiObject, class_mean_dims, read_split, write_label
from stereo3d.stereo import disparity_cached

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x


def car_prior(cfg, ds):
    path = cfg["output_root"] / "car_prior.json"
    if path.exists():
        return tuple(json.loads(path.read_text())["hwl"])
    try:
        hwl = class_mean_dims(ds, read_split(SPLITS_DIR / "train.txt"), "Car")
    except (FileNotFoundError, ValueError):
        return tuple(cfg["boxfit"]["default_car_dims"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"hwl": hwl, "source": "train split labels"}))
    return hwl


def heading_prior(cfg, ds):
    """Front/back prior from train-split labels (cached), or None when disabled."""
    if not cfg["boxfit"].get("heading_prior", True):
        return None
    path = cfg["output_root"] / "heading_prior.json"
    if path.exists():
        return json.loads(path.read_text())
    cars = [o for i in read_split(SPLITS_DIR / "train.txt") for o in ds.labels(i) if o.type == "Car"]
    hp = dict(heading_prior_from_labels(cars), source="train split labels")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hp, indent=2))
    return hp


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stereo", default=None, help="stereo method (default: config)")
    ap.add_argument("--run", default=None, help="run name (default: baseline_<stereo>)")
    ap.add_argument("--disp-correction", choices=["none", "fit", "far"], default="none",
                    help="add the train-fitted disparity offset (scripts/calibrate_disparity.py) before "
                         "box fitting: fit = the full curve, far = its far-range value held constant")
    args = ap.parse_args()
    cfg = config_from_args(args)
    method = args.stereo or cfg["stereo"]["method"]
    run = args.run or f"baseline_{method}"
    out = cfg["output_root"]
    disp_dir = out / "disparity" / method
    det_dir = out / "detections" / cfg["detector"]["name"]
    pred_dir = out / "preds" / run / "data"

    ds = KittiObject(object_dir(cfg))
    ids = read_split(SPLITS_DIR / f"{args.split}.txt")[:args.limit]
    prior = car_prior(cfg, ds)
    hprior = heading_prior(cfg, ds)
    corr = None
    if args.disp_correction != "none":
        corr = load_correction(out, method)
        corr = far_constant(corr) if args.disp_correction == "far" else corr
    print(f"{len(ids)} frames | stereo={method} | disp correction={args.disp_correction} | car prior (h,w,l)={tuple(round(x, 2) for x in prior)}")

    detector = None
    times = {"stereo": 0.0, "detect": 0.0, "boxfit": 0.0}
    n_boxes = 0
    for idx in tqdm(ids, mininterval=10):
        left, calib = ds.left(idx), ds.calib(idx)
        t = time.time()
        disp_path = disp_dir / f"{idx}.png"
        disp = disparity_cached(disp_path, left, None if disp_path.exists() else ds.right(idx),
                                method, cfg["stereo"])
        if corr is not None:
            disp = apply_correction(disp, corr)     # cache keeps the raw map
        times["stereo"] += time.time() - t

        t = time.time()
        det_path = det_dir / f"{idx}.txt"
        if det_path.exists():
            boxes, scores = read_detections(det_path)
        else:
            if detector is None:
                from stereo3d.detector2d import CarDetector
                detector = CarDetector(cfg["detector"]["score_thresh"], cfg["detector"]["classes"])
            boxes, scores = detector(left)
            write_detections(det_path, boxes, scores)
        times["detect"] += time.time() - t

        t = time.time()
        objs = estimate_boxes(disp, calib, boxes, scores, cfg["boxfit"], prior,
                              cfg["pointcloud"]["max_depth"], hprior)
        write_label(pred_dir / f"{idx}.txt", objs)   # written even when empty: the evaluator needs every frame
        times["boxfit"] += time.time() - t
        n_boxes += len(objs)

    per_frame = {k: round(v / max(len(ids), 1), 3) for k, v in times.items()}
    meta = {"run": run, "split": args.split, "frames": len(ids), "stereo": method,
            "boxes": n_boxes, "disp_correction": args.disp_correction if corr is None else corr, "sec_per_frame": per_frame, "prior_hwl": prior, "heading_prior": hprior, "config": {
                k: cfg[k] for k in ("stereo", "detector", "pointcloud", "boxfit")}}
    (pred_dir.parent / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {n_boxes} boxes to {pred_dir}  | sec/frame {per_frame}")
    print(f"next: python scripts/evaluate.py --run {run} --split {args.split}"
          + (f" --limit {args.limit}" if args.limit else ""))


if __name__ == "__main__":
    main()
