"""Stereo matchers. Each takes (left_bgr, right_bgr, cfg['stereo']) and returns a float32
disparity map in pixels for the LEFT image, with 0 marking invalid pixels.

Register your own implementations here as you build them (weeks 2-4):
    bm  -> stereo3d/stereo/bm.py   (cost volume + winner-take-all)
    sgm -> stereo3d/stereo/sgm.py  (census cost + path aggregation)
"""
from pathlib import Path

import cv2
import numpy as np


def sgbm(left, right, cfg):
    """OpenCV semi-global block matching: the week-1 baseline and later a comparison point."""
    gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    bs = int(cfg.get("block_size", 5))
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=int(cfg.get("num_disparities", 192)),
        blockSize=bs,
        P1=8 * bs * bs,
        P2=32 * bs * bs,
        disp12MaxDiff=1,
        uniquenessRatio=int(cfg.get("uniqueness", 10)),
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = matcher.compute(gl, gr).astype(np.float32) / 16.0
    disp[disp <= 0] = 0.0
    return disp


from .bm import bm_census, bm_sad  # noqa: E402
from .sgm import sgm, sgm4, sgm_filt, sgm_sad, sgm_speckle  # noqa: E402

# one name per variant, so cached disparities (outputs/disparity/<name>/) never mix variants
MATCHERS = {"sgbm": sgbm, "bm": bm_sad, "bm_census": bm_census,
            "sgm": sgm, "sgm4": sgm4, "sgm_sad": sgm_sad,
             "sgm_speckle": sgm_speckle, "sgm_filt": sgm_filt}


def get_matcher(name):
    if name not in MATCHERS:
        raise KeyError(f"unknown stereo method '{name}'; available: {sorted(MATCHERS)}")
    return MATCHERS[name]


# ---------------------------------------------------------------- disparity cache
def write_disparity(path, disp):
    """KITTI format: uint16 PNG holding disparity * 256, 0 = invalid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    png = np.clip(np.round(disp * 256.0), 0, 65535).astype(np.uint16)
    png[disp <= 0] = 0
    if not cv2.imwrite(str(path), png):
        raise IOError(f"could not write {path}")


def read_disparity(path):
    png = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if png is None:
        raise FileNotFoundError(path)
    return png.astype(np.float32) / 256.0


def disparity_cached(path, left, right, method, cfg):
    """Load a cached disparity map, or compute and cache it."""
    path = Path(path)
    if path.exists():
        return read_disparity(path)
    disp = get_matcher(method)(left, right, cfg)
    write_disparity(path, disp)
    return disp
