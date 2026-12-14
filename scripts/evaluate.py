"""KITTI AP_R40 for a prediction run (OpenPCDet evaluator, CPU rotated IoU)."""
import argparse
import sys
import types
from pathlib import Path

import _bootstrap  # noqa: F401
from stereo3d.config import REPO_ROOT, SPLITS_DIR, add_path_args, config_from_args, object_dir
from stereo3d.kitti import read_split
from stereo3d.rotated_iou import rotate_iou_cpu


def load_evaluator(gpu_iou=False):
    tp = REPO_ROOT / "third_party"
    if not (tp / "kitti_object_eval_python" / "eval.py").exists():
        raise SystemExit("evaluator missing: run  bash scripts/get_kitti_eval.sh  first")
    sys.path.insert(0, str(tp))
    if not gpu_iou:
        stub = types.ModuleType("kitti_object_eval_python.rotate_iou")
        stub.rotate_iou_gpu_eval = rotate_iou_cpu
        sys.modules["kitti_object_eval_python.rotate_iou"] = stub
    from kitti_object_eval_python import eval as kitti_eval
    from kitti_object_eval_python import kitti_common
    return kitti_eval, kitti_common


def evaluate(cfg, run, split="val", limit=None, gpu_iou=False, cls="Car"):
    kitti_eval, kitti_common = load_evaluator(gpu_iou)
    pred_dir = cfg["output_root"] / "preds" / run / "data"
    ids = read_split(SPLITS_DIR / f"{split}.txt")[:limit]
    missing = [i for i in ids if not (pred_dir / f"{i}.txt").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} prediction files missing in {pred_dir} (first: {missing[0]})")
    int_ids = [int(i) for i in ids]
    gt = kitti_common.get_label_annos(Path(object_dir(cfg) / "label_2"), int_ids)
    dt = kitti_common.get_label_annos(Path(pred_dir), int_ids)
    result = kitti_eval.get_official_eval_result(gt, dt, cls)
    text = result[0] if isinstance(result, tuple) else result
    header = f"run={run} split={split} frames={len(ids)}\n"
    (pred_dir.parent / f"eval_{split}_{len(ids)}.txt").write_text(header + text)
    return header + text


if __name__ == "__main__":
    ap = add_path_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--run", required=True, help="name under outputs/preds/")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None, help="first N frames of the split")
    ap.add_argument("--gpu-iou", action="store_true")
    args = ap.parse_args()
    print(evaluate(config_from_args(args), args.run, args.split, args.limit, args.gpu_iou))
