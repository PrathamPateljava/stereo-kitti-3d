"""Reproduce every result in the report; finished steps are skipped.

    python reproduce.py --dry-run        # show what is cached and what would run
    python reproduce.py                  # run everything that is missing
    python reproduce.py --only stereo main
    python reproduce.py --force          # recompute results (disparities/detections stay cached)

Needs the KITTI data staged (see README). A step is done when its output file exists;
disparities and 2D detections are cached per frame, so reruns only redo box fitting.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stereo3d.config import SPLITS_DIR, load_config  # noqa: E402
from stereo3d.kitti import read_split  # noqa: E402

CFG = load_config()
OUT = CFG["output_root"]
PY = sys.executable

MAIN = ["sgm_filt", "sgm_speckle", "sgm", "sgbm", "bm_census", "bm"]
STEREO = ["bm", "bm_census", "sgm_sad", "sgm4", "sgm", "sgm_speckle", "sgm_filt", "sgbm"]
N_VAL = 3769


def script(name, *args):
    return [PY, str(ROOT / "scripts" / name), *map(str, args)]


def eval_file(run, n=N_VAL, split="val"):
    return OUT / "preds" / run / f"eval_{split}_{n}.txt"


def run_steps(run, stereo, limit=None, extra=()):
    """run_baseline + evaluate for one run; done when its eval file exists."""
    lim = ("--limit", limit) if limit else ()
    return (f"run {run}", [eval_file(run, limit or N_VAL)],
            [script("run_baseline.py", "--stereo", stereo, "--run", run, *lim, *extra),
             script("evaluate.py", "--run", run, *lim)])


def train_disparities_done(method, n=300):
    ids = read_split(SPLITS_DIR / "train.txt")[:n]
    return all((OUT / "disparity" / method / f"{i}.png").exists() for i in ids)


def distance_done():
    p = OUT / "analysis" / "distance.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text())
    return d.get("frames") == N_VAL and set(MAIN) <= set(d.get("detection", {}))


def plan():
    """Ordered (group, label, done_check, commands)."""
    steps = [("tests", "offline unit tests", None, [[PY, str(ROOT / "tests" / "run_tests.py")]]),
             ("tests", "sanity check (5 val frames)", [OUT / "figures" / "sanity"],
              [script("sanity_check.py", "--n", 5)])]
    steps.append(("stereo", "Stereo 2015: D1 / EPE / runtime (Table 1)",
                  [OUT / "stereo2015" / m / "metrics.json" for m in STEREO],
                  [script("eval_stereo.py", "--methods", *STEREO)]))
    for m in ("sgbm", "sgm_filt"):
        steps.append(("tune", f"train disparities {m} (300 frames)", lambda m=m: train_disparities_done(m),
                      [script("run_baseline.py", "--split", "train", "--limit", 300, "--stereo", m,
                              "--run", f"train300_{m}")]))
    steps.append(("tune", "box-fit sweep on train", [OUT / "analysis" / "tune_boxfit_train_300.json"],
                  [script("tune_boxfit.py", "--split", "train", "--limit", 300, "--methods", "sgbm", "sgm_filt")]))
    for m in MAIN + ["sgm4"]:
        label, done, cmds = run_steps(f"{m}_full", m)
        steps.append(("main", label + " (Table 2)", done, cmds))
    for m in MAIN:
        for run, extra in ((f"{m}_500_origfit", ("--config", ROOT / "configs" / "orig_boxfit.yaml")),
                           (f"{m}_pb2", ())):
            label, done, cmds = run_steps(run, m, limit=500, extra=extra)
            steps.append(("ablation", label + " (Table 4, 500 frames)", done, cmds))
    for m in ("sgbm", "sgm_filt"):
        for suffix, cfg in (("origfit", "orig_boxfit.yaml"), ("pca", "pca.yaml")):
            label, done, cmds = run_steps(f"{m}_full_{suffix}", m, extra=("--config", ROOT / "configs" / cfg))
            steps.append(("ablation", label, done, cmds))
    for m in MAIN:
        if m not in ("sgbm", "sgm_filt"):
            steps.append(("bias", f"train disparities {m} (300 frames)", lambda m=m: train_disparities_done(m),
                          [script("run_baseline.py", "--split", "train", "--limit", 300, "--stereo", m,
                                  "--run", f"train300_{m}")]))
    steps.append(("bias", "disparity correction fit on train cars",
                  [OUT / "disp_correction" / f"{m}.json" for m in MAIN],
                  [script("calibrate_disparity.py", "--methods", *MAIN)]))
    for m in MAIN:
        for v in ("fit", "far"):
            label, done, cmds = run_steps(f"{m}_full_dc{v}", m, extra=("--disp-correction", v))
            steps.append(("bias", label + " (Table 3)", done, cmds))
    steps.append(("analysis", "distance-binned errors (Figure 3)", distance_done,
                  [script("analyze_distance.py", "--runs", *[f"{m}_full" for m in MAIN],
                          "--stereo-methods", *MAIN)]))
    steps.append(("analysis", "occluder / boundary diagnosis", [OUT / "analysis" / "boundary.json"],
                  [script("diagnose_boundary.py", "--methods", "sgbm", "sgm", "sgm_filt")]))
    return steps


def is_done(check):
    if check is None:
        return False
    if callable(check):
        return check()
    return all(Path(p).exists() for p in check)


# ----------------------------------------------------------------------------- summary
def ap(run, n=N_VAL):
    from tune_boxfit import parse_ap
    p = eval_file(run, n)
    return parse_ap(p.read_text()) if p.exists() else None


def summary():
    from scipy.stats import spearmanr
    lines = ["# Reproduced results", ""]
    d1 = {}
    lines += ["## Stereo 2015 (Table 1)", "", "| method | D1-all | D1-fg | EPE | D1-est | density | s/frame |",
              "|---|---|---|---|---|---|---|"]
    for m in STEREO:
        p = OUT / "stereo2015" / m / "metrics.json"
        if p.exists():
            r = json.loads(p.read_text())
            o = r["occ"]
            d1[m] = o["D1_all"]
            lines.append(f"| {m} | {o['D1_all']:.2f} | {o['D1_fg']:.2f} | {o['EPE_all']:.2f} | {o['D1_est']:.2f} | "
                         f"{o['density']:.1f} | {r['sec_per_frame']:.2f} |")
    lines += ["", "## Car AP_R40 Moderate, full val (Table 2)", "",
              "| depth source | BEV@0.5 | 3D@0.5 | BEV@0.7 | 3D@0.7 | AOS |", "|---|---|---|---|---|---|"]
    bev = {}
    for m in MAIN + ["sgm4"]:
        a = ap(f"{m}_full")
        if a:
            bev[m] = a["bev@0.5"]
            lines.append(f"| {m} | {a['bev@0.5']:.2f} | {a['3d@0.5']:.2f} | {a['bev@0.7']:.2f} | "
                         f"{a['3d@0.7']:.2f} | {a['aos@0.5']:.2f} |")
    lines.append("")
    for name, ms in (("six matchers", MAIN), ("seven matchers", MAIN + ["sgm4"])):
        ms = [m for m in ms if m in d1 and m in bev]
        if len(ms) >= 3:
            rho = spearmanr([-d1[m] for m in ms], [bev[m] for m in ms])[0]
            lines.append(f"Spearman(D1-all, BEV@0.5), {name}: {rho:.3f}")
    before = {m: ap(f"{m}_500_origfit", 500) for m in MAIN}
    after = {m: ap(f"{m}_pb2", 500) for m in MAIN}
    lines += ["", "## Box-fit robustness, 500 val frames (Table 4, BEV/3D@0.5)", "",
              "| method | min/max, no mask | percentile + mask |", "|---|---|---|"]
    for m in MAIN:
        f = lambda a: f"{a['bev@0.5']:.1f}/{a['3d@0.5']:.1f}" if a else "-"  # noqa: E731
        lines.append(f"| {m} | {f(before[m])} | {f(after[m])} |")
    ms = [m for m in MAIN if before[m] and m in d1]
    if len(ms) >= 3:
        lines.append(f"\nSpearman(D1-all, BEV@0.5) with the original fit: "
                     f"{spearmanr([-d1[m] for m in ms], [before[m]['bev@0.5'] for m in ms])[0]:.3f}")
    lines += ["", "## Baseline vs ours and PCA, full val (BEV/3D@0.5)", ""]
    for run in ("sgbm_full_origfit", "sgbm_full", "sgm_filt_full_origfit", "sgm_filt_full",
                "sgbm_full_pca", "sgm_filt_full_pca"):
        a = ap(run)
        lines.append(f"- {run}: " + (f"{a['bev@0.5']:.1f}/{a['3d@0.5']:.1f}" if a else "-"))
    lines += ["", "## Disparity correction, full val BEV@0.5 (Table 3)", "",
              "| correction | " + " | ".join(MAIN) + " |", "|---" * (len(MAIN) + 1) + "|"]
    for v, suffix in (("none", ""), ("full curve", "_dcfit"), ("far-only", "_dcfar")):
        cells = [ap(f"{m}_full{suffix}") for m in MAIN]
        lines.append(f"| {v} | " + " | ".join(f"{a['bev@0.5']:.2f}" if a else "-" for a in cells) + " |")
    text = "\n".join(lines) + "\n"
    path = OUT / "analysis" / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print("\n" + text + f"\nwritten to {path}")


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--dry-run", action="store_true", help="list steps and their cache status only")
    ap_.add_argument("--force", action="store_true", help="rerun steps even if their outputs exist")
    groups = ["tests", "stereo", "tune", "main", "ablation", "bias", "analysis"]
    ap_.add_argument("--only", nargs="+", choices=groups, help="run only these groups")
    ap_.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    args = ap_.parse_args()

    steps = [s for s in plan() if not args.only or s[0] in args.only]
    todo = [s for s in steps if args.force or not is_done(s[2])]
    for group, label, check, _ in steps:
        state = "run" if (args.force or not is_done(check)) else "cached"
        print(f"[{state:6s}] {group:9s} {label}")
    print(f"\n{len(steps) - len(todo)} cached, {len(todo)} to run")
    if args.dry_run:
        return
    failed = []
    for k, (group, label, _, cmds) in enumerate(todo, 1):
        print(f"\n=== [{k}/{len(todo)}] {group}: {label}", flush=True)
        t = time.time()
        for cmd in cmds:
            if subprocess.run(cmd, cwd=ROOT).returncode != 0:
                failed.append(label)
                print(f"FAILED: {label}")
                if not args.keep_going:
                    sys.exit(1)
                break
        print(f"--- {label}: {time.time() - t:.0f} s")
    summary()
    if failed:
        print("\nfailed steps:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
