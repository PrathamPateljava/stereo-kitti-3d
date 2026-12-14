# Stereo 3D car detection on KITTI

CS 5330 project. Stereo depth (Part A, implemented from scratch) → pseudo-LiDAR point cloud →
3D boxes fitted inside 2D-detection frusta (Part B) → KITTI AP_R40.

## Quick demo (no dataset needed)

```bash
pip install -r requirements.txt
python demo.py                 # our census SGM on 3 bundled KITTI frames, ~10 s on a laptop CPU
python demo.py --stereo bm     # same frames with another depth source (sgbm, bm, bm_census, sgm, ...)
python demo.py --detect        # run the Faster R-CNN 2D detector live (downloads COCO weights once)
```

Outputs go to `demo/output/`: `<frame>.png` (3D boxes on the image, disparity map, bird's-eye
view of the pseudo-LiDAR points; red = predicted, green = ground truth) and `<frame>.txt`
(KITTI-format predictions). The method has no trained weights: stereo matching and box fitting
are classical, and the only network is torchvision's COCO-pretrained Faster R-CNN, whose
detections for the demo frames are bundled in `demo/data/detections/`. Demo frames are from KITTI
(Geiger et al., CVPR 2012), CC BY-NC-SA 3.0. The full experiments need the KITTI data staged as
described below.

## Reproduce all results

```bash
python reproduce.py --dry-run     # which steps are cached and which would run
python reproduce.py               # run what is missing, then print every table
python reproduce.py --only main   # one group: tests, stereo, tune, main, ablation, bias, analysis
```

Each step is skipped when its output exists (Stereo 2015 metrics, `eval_val_*.txt` per run, the
tuning and correction JSONs, the analysis files); `--force` recomputes them. Disparities and 2D
detections are cached per frame, so reruns only redo box fitting. From scratch on a laptop CPU the
full run takes about 10 hours, mostly SGM on the 3,769 validation frames. The summary tables are
written to `outputs/analysis/summary.md`.

## Layout

```
configs/default.yaml        paths (Colab vs local), download links, all parameters
stereo3d/
  kitti.py                  calibration, labels, splits, frame loading, box corners
  stereo/__init__.py        matcher registry, OpenCV SGBM baseline, disparity cache (KITTI 16-bit PNG)
  stereo/bm.py              block matching (SAD or census, WTA, sub-pixel, left-right check)
  stereo/sgm.py             SGM: census/SAD cost volume, 4/8-path aggregation (Numba), LR check,
                            uniqueness + speckle post-filters
  stereo/metrics.py         Stereo 2015 D1 / EPE (KITTI background interpolation)
  detector2d.py             Faster R-CNN (COCO) car detector, detection cache
  boxfit.py                 ground RANSAC, frustum crop, occluder masking, DBSCAN, L-shape fit
                            (percentile edges), size prior
  dispcorr.py               disparity bias correction fitted on labelled train cars (ablation; off by default)
  rotated_iou.py            CPU rotated IoU so the evaluator runs without CUDA
  viz.py                    3D boxes on images, bird's-eye view, disparity colouring
  analysis.py               distance-binned matching and error summaries
scripts/
  stage_kitti.py            download → extract only what's needed → cache tar on Drive
  get_splits.py             standard 3,712 / 3,769 train/val split
  get_kitti_eval.sh         fetches OpenPCDet's KITTI evaluator into third_party/
  sanity_check.py           week-1 checks: calibration, projection, stereo depth vs labels
  eval_stereo.py            D1-all / fg / bg, EPE, density, runtime on Stereo 2015 (200 frames)
  analyze_distance.py       errors binned by depth (stereo + detection), figures/distance_bins.png
  diagnose_boundary.py      car-edge stereo errors, frustum points vs GT box, occluder merging
  tune_boxfit.py            sweep Part B options on train frames (cached disparities + detections)
  calibrate_disparity.py    fit the per-matcher correction on train cars (run_baseline.py --disp-correction fit|far)
  run_baseline.py           end-to-end predictions in KITTI format
  evaluate.py               AP_R40 (2D / BEV / 3D / AOS) for a run
tests/run_tests.py          offline tests on a ray-traced synthetic stereo scene
notebooks/colab_runner.ipynb
```

## Colab (main workflow)

1. Push this folder to GitHub (or upload it to `MyDrive/stereo3d-kitti/code`).
2. Open `notebooks/colab_runner.ipynb` in Colab with a GPU runtime and run it top to bottom.

The first `stage_kitti.py` run downloads about 26 GB on the Colab VM (not your Drive), keeps only
the training calib/labels/left images, the right images for the 3,769 validation frames, and the
Stereo 2015 training set, then writes one tar to `MyDrive/stereo3d-kitti/data_cache/`.
Later sessions restore that tar instead of downloading. Use `right_images: all` in the config
if you want every right image (larger tar).

Everything you produce goes to `MyDrive/stereo3d-kitti/outputs/`:

```
outputs/disparity/<method>/<id>.png     cached disparities (KITTI format: disp * 256)
outputs/detections/<detector>/<id>.txt  cached 2D detections
outputs/preds/<run>/data/<id>.txt       KITTI-format 3D predictions
outputs/preds/<run>/run.json            config + timing for the run
outputs/preds/<run>/eval_val_<n>.txt    evaluator output
outputs/figures/                        sanity-check and report figures
```

## Local (MacBook)

```bash
pip install -r requirements.txt
python tests/run_tests.py                      # no data needed
python scripts/get_splits.py
python scripts/stage_kitti.py --zips-dir ~/Downloads/kitti   # if you already have the zips
python scripts/sanity_check.py --n 3
```
Local paths default to `~/data/kitti` and `./outputs` (see `configs/default.yaml`).

## Stereo matchers

Registered in `stereo3d/stereo/__init__.py` (`MATCHERS`): `sgbm` (OpenCV), `bm`, `bm_census`,
`sgm` (census, 8 paths), `sgm4` (4 paths), `sgm_sad`, and with SGBM-style post-filters
`sgm_speckle` (speckle removal) and `sgm_filt` (speckle + uniqueness). Options live under `stereo:` in the config.
A new matcher has the same interface as `sgbm` and gets its own name, because disparities are
cached per name. Typical loop:

```bash
python scripts/run_baseline.py --stereo sgm --run sgm_v1
python scripts/evaluate.py --run sgm_v1
python scripts/eval_stereo.py --methods sgbm bm bm_census sgm sgm4 sgm_sad sgm_speckle sgm_filt
```
Detections are reused from the cache, so only stereo and box fitting re-run.

## Deliverables

- `report/report.pdf` (submitted) and `report/report.docx`, NeurIPS 2020 layout; `report/report.tex` holds the
  same text for the LaTeX template, with its figures in `report/figures/`.
- `presentation/slides.pptx`: 4-slide talk with the speaking script in the notes;
  `presentation/gallery/`: stereo-only 3D detection images.
- Ablations: PCA box fit `--config configs/pca.yaml`, original (non-robust) box fit
  `--config configs/orig_boxfit.yaml`, disparity-bias correction `scripts/calibrate_disparity.py` then
  `run_baseline.py --disp-correction fit|far`.
