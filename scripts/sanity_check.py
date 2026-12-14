"""Sanity check: calibration, GT box projection, and stereo depth on a few val frames."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _bootstrap  # noqa: F401
from stereo3d.config import SPLITS_DIR, add_path_args, config_from_args, object_dir
from stereo3d.kitti import KittiObject, object_corners, read_split
from stereo3d.stereo import get_matcher
from stereo3d.viz import bev_plot, colorize_disparity, draw_box3d


def iou2d(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--n", type=int, default=5, help="number of validation frames")
    ap.add_argument("--stereo", default="sgbm")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ds = KittiObject(object_dir(cfg))
    ids = read_split(SPLITS_DIR / "val.txt")[: args.n]
    fig_dir = cfg["output_root"] / "figures" / "sanity"
    fig_dir.mkdir(parents=True, exist_ok=True)
    matcher = get_matcher(args.stereo)

    proj_ious, depth_rows = [], []
    for idx in ids:
        left, right, calib, objs = ds.left(idx), ds.right(idx), ds.calib(idx), ds.labels(idx)
        print(f"frame {idx}: fu={calib.fu:.1f}px  baseline={calib.baseline:.3f}m  objects={len(objs)}")
        disp = matcher(left, right, cfg["stereo"])
        depth = calib.disparity_to_depth(disp)
        hgt, wid = disp.shape

        cars = [o for o in objs if o.type == "Car"]
        for o in cars:
            px, _ = calib.rect_to_img(object_corners(o))
            proj = [px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()]
            if o.truncation < 0.1:
                proj_ious.append(iou2d(proj, o.box2d))
            if o.difficulty() < 0 or o.occlusion > 0:
                continue
            x1, y1, x2, y2 = o.box2d
            cu, cv_, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
            patch = depth[int(max(cv_ - bh, 0)):int(min(cv_ + bh, hgt)),
                          int(max(cu - bw, 0)):int(min(cu + bw, wid))]
            vals = patch[patch > 0]
            if len(vals) < 10:
                continue
            z_near = object_corners(o)[:, 2].min()
            med = float(np.median(vals))
            depth_rows.append((o.loc[2], z_near, med, z_near - 1.0 <= med <= o.loc[2] + 0.5))

        # figure: image with GT boxes | disparity | bird's-eye view
        img = left.copy()
        for o in objs:
            if o.type != "DontCare":
                draw_box3d(img, o, calib, (0, 255, 0) if o.type == "Car" else (255, 200, 0))
        vv, uu = np.nonzero(disp > 0)
        pts = calib.img_to_rect(uu, vv, depth[vv, uu])
        pts = pts[(pts[:, 2] < 60) & (pts[:, 1] > -3) & (pts[:, 1] < 1.4)]  # drop the road surface
        fig = plt.figure(figsize=(14, 8))
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.imshow(img[:, :, ::-1]); ax1.set_title(f"{idx}: GT 3D boxes projected with P2"); ax1.axis("off")
        ax2 = fig.add_subplot(2, 2, 3)
        ax2.imshow(colorize_disparity(disp)[:, :, ::-1]); ax2.set_title(f"{args.stereo} disparity"); ax2.axis("off")
        ax3 = fig.add_subplot(1, 2, 2)
        bev_plot(ax3, pts, gt=[o for o in objs if o.type == "Car"]); ax3.set_title("BEV: stereo points + GT cars")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{idx}.png", dpi=90)
        plt.close(fig)

    print("\n--- calibration ---")
    if proj_ious:
        print(f"projected-3D vs labelled 2D box IoU (untruncated cars): mean {np.mean(proj_ious):.2f} "
              f"over {len(proj_ious)} cars  (expect > 0.7)")
    print("\n--- stereo depth vs labels (unoccluded cars) ---")
    print(f"{'GT centre z':>12} {'nearest z':>10} {'stereo median':>14}  plausible")
    for z_c, z_n, med, ok in depth_rows:
        print(f"{z_c:12.1f} {z_n:10.1f} {med:14.1f}  {'yes' if ok else 'NO'}")
    if depth_rows:
        print(f"plausible: {sum(r[3] for r in depth_rows)}/{len(depth_rows)}")
    print(f"\nfigures in {fig_dir}")


if __name__ == "__main__":
    main()
