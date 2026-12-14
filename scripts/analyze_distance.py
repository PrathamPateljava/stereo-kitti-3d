"""Detection and stereo errors binned by distance, per depth source.
Writes outputs/analysis/distance.json and outputs/figures/distance_bins.png.
"""
import argparse
import json

import cv2
import numpy as np

import _bootstrap  # noqa: F401
from stereo3d.analysis import (DEFAULT_EDGES, analyze_frame, bin_labels, stereo_frame_bins,
                               summarize_detection, summarize_stereo)
from stereo3d.config import SPLITS_DIR, add_path_args, config_from_args, object_dir, stereo2015_dir
from stereo3d.detector2d import read_detections
from stereo3d.kitti import read_label, read_split
from stereo3d.stereo import read_disparity

# fixed colour per depth source (follows the entity, not its rank); marker = second channel
STYLE = {"sgbm": ("#257de0", "o"), "bm_census": ("#f47230", "s"), "bm": ("#00b894", "^"),
         "sgm": ("#f2a600", "D"), "sgm_filt": ("#6a4ce2", "X")}
EXTRA = [("#ee7fac", "v"), ("#008a17", "P"), ("#ec4647", "*")]


def method_name(run, cfg):
    """The run's depth source (from its run.json), so a method keeps one colour in every panel."""
    meta = cfg["output_root"] / "preds" / run / "run.json"
    if meta.exists():
        stereo = json.loads(meta.read_text()).get("stereo")
        if isinstance(stereo, dict):
            stereo = stereo.get("method")
        if isinstance(stereo, str):
            return stereo
    return run[len("baseline_"):] if run.startswith("baseline_") else run


def style_for(names):
    out, extra = {}, iter(EXTRA)
    for n in names:
        out[n] = STYLE.get(n) or next(extra)
    return out


def detection_rows(cfg, run, ids, edges):
    pred_dir = cfg["output_root"] / "preds" / run / "data"
    det_dir = cfg["output_root"] / "detections" / cfg["detector"]["name"]
    if not pred_dir.exists():
        raise SystemExit(f"no predictions in {pred_dir}; run scripts/run_baseline.py first")
    label_dir = object_dir(cfg) / "label_2"
    records, fps = [], []
    for idx in ids:
        det_path = det_dir / f"{idx}.txt"
        dets, scores = read_detections(det_path) if det_path.exists() else (np.zeros((0, 4)), None)
        pred_path = pred_dir / f"{idx}.txt"
        preds = read_label(pred_path) if pred_path.exists() else []
        r, f = analyze_frame(read_label(label_dir / f"{idx}.txt"), dets, preds, det_scores=scores)
        records += r
        fps += f
    return summarize_detection(records, fps, edges)


def stereo_rows(cfg, method, edges):
    root = stereo2015_dir(cfg)
    disp_dir = cfg["output_root"] / "stereo2015" / method / "disp"
    paths = sorted(disp_dir.glob("*_10.png"))
    if not paths:
        raise SystemExit(f"no cached disparities in {disp_dir}; run scripts/eval_stereo.py --methods {method}")
    frames = [stereo_frame_bins(read_disparity(p), read_disparity(root / "disp_occ_0" / p.name), edges)
              for p in paths]
    return summarize_stereo(frames, edges), len(paths)


def fmt(v, w=8, p=1):
    return f"{'-':>{w}s}" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:{w}.{p}f}"


def print_detection(name, rows):
    print(f"\n[{name}] detection by GT depth")
    cols = ["bin", "n_gt", "detected", "placed", "dropped", "|dz| m", "centre m", "axis deg",
            "flip", "prior", "BEV>=.5", "BEV>=.7", "good/GT", "FP"]
    print("".join(f"{c:>9s}" for c in cols))
    for r in rows:
        print(f"{r['bin']:>9s}{r['n_gt']:9d}" + "".join(fmt(r.get(k), 9, p) for k, p in [
            ("detected_pct", 1), ("placed_pct", 1), ("dropped_pct", 1), ("median_abs_dz", 2),
            ("median_centre_err", 2), ("median_heading_err", 1), ("flipped_pct", 1),
            ("fallback_pct", 1), ("bev_iou50_pct", 1),
            ("bev_iou70_pct", 1), ("good50_of_gt_pct", 1)]) + f"{r['fp']:9d}")


def print_stereo(name, rows, n):
    print(f"\n[{name}] Stereo 2015 ({n} frames), predicted pixels, by GT depth")
    print("".join(f"{c:>10s}" for c in ["bin", "GT px", "density", "D1 est", "EPE px", "|dz| m"]))
    for r in rows:
        print(f"{r['bin']:>10s}{r['n_gt']:10d}" + "".join(
            fmt(r[k], 10, p) for k, p in [("density", 1), ("D1_est", 2), ("EPE_est", 2), ("median_abs_dz", 2)]))


def plot(path, edges, det, stereo, styles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = bin_labels(edges)
    x = np.arange(len(labels))
    panels = []
    if stereo:
        panels.append(("Stereo 2015: median |depth error| (m)", stereo, "median_abs_dz"))
    panels += [("Val: median BEV centre error of placed boxes (m)", det, "median_centre_err"),
               ("Val: GT cars with a BEV IoU ≥ 0.5 box (%)", det, "good50_of_gt_pct")]
    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (title, data, key) in zip(axes, panels):
        for name, rows in data.items():
            c, m = styles[name]
            y = np.array([r.get(key, np.nan) for r in rows[: len(labels)]], float)
            ax.plot(x, y, color=c, marker=m, markersize=7, linewidth=2, label=name,
                    markeredgecolor="white", markeredgewidth=1.5)
            last = np.flatnonzero(~np.isnan(y))
            if len(data) <= 4 and len(last):
                ax.annotate(name, (x[last[-1]], y[last[-1]]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=text)
        ax.set_title(title, fontsize=9.5, color=text, loc="left")
        ax.set_xticks(x, labels, fontsize=8, color=text2)
        ax.tick_params(axis="y", labelsize=8, colors=text2, length=0)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.set_xlim(-0.3, len(labels) - 0.3)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("GT depth", fontsize=8, color=text2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__,
                                               formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--runs", nargs="+", required=True, help="names under outputs/preds/")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None, help="first N frames of the split")
    ap.add_argument("--stereo-methods", nargs="*", default=None,
                    help="Stereo 2015 methods to bin (default: the runs' methods, where cached)")
    ap.add_argument("--edges", type=float, nargs="+", default=list(DEFAULT_EDGES))
    args = ap.parse_args()
    cfg = config_from_args(args)
    edges = np.array(args.edges, float)
    ids = read_split(SPLITS_DIR / f"{args.split}.txt")[: args.limit]

    det = {}
    for run in args.runs:
        det[method_name(run, cfg)] = rows = detection_rows(cfg, run, ids, edges)
        print_detection(run, rows)

    methods = args.stereo_methods
    if methods is None:
        methods = [m for m in det if (cfg["output_root"] / "stereo2015" / m / "disp").exists()]
    stereo = {}
    for m in methods:
        rows, n = stereo_rows(cfg, m, edges)
        stereo[m] = rows
        print_stereo(m, rows, n)

    out = cfg["output_root"] / "analysis" / "distance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "frames": len(ids), "edges": edges.tolist(),
                               "detection": det, "stereo2015": stereo}, indent=2, default=float))
    fig = cfg["output_root"] / "figures" / "distance_bins.png"
    plot(fig, edges, det, stereo, style_for(list(dict.fromkeys(list(det) + list(stereo)))))
    print(f"\nwrote {out}\nwrote {fig}")


if __name__ == "__main__":
    main()
