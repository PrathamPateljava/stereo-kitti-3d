"""Demo: 3D car detection from a stereo pair only (no LiDAR).

    python demo.py                  # our SGM on the bundled KITTI frames
    python demo.py --stereo bm      # another depth source
    python demo.py --detect         # run the 2D detector live

Writes demo/output/<frame>.png and .txt. Demo frames: KITTI (Geiger et al., 2012), CC BY-NC-SA 3.0.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from stereo3d.analysis import bev_box, greedy_match, iou2d_matrix  # noqa: E402
from stereo3d.boxfit import estimate_boxes, ground_from_disparity  # noqa: E402
from stereo3d.config import load_config  # noqa: E402
from stereo3d.detector2d import read_detections  # noqa: E402
from stereo3d.kitti import KittiObject, write_label  # noqa: E402
from stereo3d.rotated_iou import rotate_iou_cpu  # noqa: E402
from stereo3d.stereo import MATCHERS, get_matcher  # noqa: E402
from stereo3d.viz import render_detection  # noqa: E402


def load_priors(data, cfg):
    prior_path, heading_path = data / "car_prior.json", data / "heading_prior.json"
    prior = tuple(json.loads(prior_path.read_text())["hwl"]) if prior_path.exists() \
        else tuple(cfg["boxfit"]["default_car_dims"])
    heading = json.loads(heading_path.read_text()) if heading_path.exists() else None
    return prior, heading


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "demo" / "data",
                    help="KITTI-style folder with image_2/, image_3/, calib/ (label_2/, detections/ optional)")
    ap.add_argument("--frames", nargs="*", default=None, help="frame ids (default: every image in --data)")
    ap.add_argument("--stereo", default="sgm_filt", choices=sorted(MATCHERS))
    ap.add_argument("--detect", action="store_true", help="run the 2D detector live instead of cached boxes")
    ap.add_argument("--no-gt", action="store_true", help="do not draw or score ground-truth boxes")
    ap.add_argument("--out", type=Path, default=ROOT / "demo" / "output")
    args = ap.parse_args()

    cfg = load_config()
    ds = KittiObject(args.data)
    frames = args.frames or sorted(p.stem for p in (args.data / "image_2").glob("*.png"))
    prior, heading = load_priors(args.data, cfg)
    matcher = get_matcher(args.stereo)
    detector = None
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"stereo = {args.stereo} | car prior (h, w, l) = {tuple(round(x, 2) for x in prior)} | "
          f"{len(frames)} frame(s) -> {args.out}")

    for idx in frames:
        left, right, calib = ds.left(idx), ds.right(idx), ds.calib(idx)
        t0 = time.time()
        disp = matcher(left, right, cfg["stereo"])                      # Part A: stereo depth
        t_stereo = time.time() - t0

        det_path = args.data / "detections" / f"{idx}.txt"
        if args.detect or not det_path.exists():
            if detector is None:
                from stereo3d.detector2d import CarDetector
                detector = CarDetector(cfg["detector"]["score_thresh"], cfg["detector"]["classes"])
            boxes, scores = detector(left)
        else:
            boxes, scores = read_detections(det_path)

        t0 = time.time()
        preds = estimate_boxes(disp, calib, boxes, scores, cfg["boxfit"], prior,   # Part B: 3D boxes
                               cfg["pointcloud"]["max_depth"], heading)
        t_box = time.time() - t0
        write_label(args.out / f"{idx}.txt", preds)

        gt = [] if args.no_gt else [o for o in ds.labels(idx) if o.type == "Car"] \
            if (args.data / "label_2" / f"{idx}.txt").exists() else []
        ious = {}
        if gt and preds:
            for gi, pi in greedy_match(iou2d_matrix([o.box2d for o in gt], [p.box2d for p in preds]), 0.5):
                ious[pi] = rotate_iou_cpu(np.array([bev_box(preds[pi])]), np.array([bev_box(gt[gi])]))[0, 0]

        ground = ground_from_disparity(disp, calib, cfg["boxfit"])
        render_detection(args.out / f"{idx}.png", left, disp, calib, preds, gt, ground,
                         title=f"frame {idx}: {args.stereo} stereo → pseudo-LiDAR → 3D boxes (no LiDAR)",
                         method=args.stereo)
        print(f"\n[{idx}] stereo {t_stereo:.2f} s, box fitting {t_box:.2f} s, "
              f"{len(boxes)} 2D detections -> {len(preds)} 3D boxes, valid disparity {100 * (disp > 0).mean():.0f}%")
        print("   car   depth z   lateral x   l x w (m)    heading   BEV IoU vs GT")
        for k, p in sorted(enumerate(preds), key=lambda kp: kp[1].loc[2]):
            iou = f"{ious[k]:.2f}" if k in ious else ("no GT car" if gt else "-")
            print(f"   {k:3d}  {p.loc[2]:6.1f} m   {p.loc[0]:+7.1f} m   {p.l:.1f} x {p.w:.1f}   "
                  f"{np.degrees(p.ry):+6.0f} deg   {iou}")
        print(f"   -> {args.out / (idx + '.png')}")


if __name__ == "__main__":
    main()
