"""Semi-Global Matching (Hirschmueller, TPAMI 2008) with a census or SAD cost.

Pipeline (Eq. 2 in the proposal):
    1. cost volume    C[v, u, d] = cost of left pixel (u, v) against right pixel (u - d, v)
    2. aggregation    for each path direction r, scanning the image along r:
                          L_r(p, d) = C(p, d) + min( L_r(p-r, d),
                                                     L_r(p-r, d-1) + P1,
                                                     L_r(p-r, d+1) + P1,
                                                     min_k L_r(p-r, k) + P2 ) - min_k L_r(p-r, k)
                      and S(p, d) = sum_r L_r(p, d)
    3. winner         d*(p) = argmin_d S(p, d), refined to sub-pixel with a parabola
    4. checks         left-right consistency (right winners come from the same S), median filter

P1 penalises 1-px disparity changes between neighbours (slanted surfaces), P2 any larger jump
(object boundaries). Subtracting min_k L_r(p-r, k) keeps L_r bounded by max(C) + P2.

Memory: C and S are uint16, H x W x D (375 x 1242 x 192 -> about 180 MB each).
Only one scan line of L_r is kept per direction, so aggregation needs no extra volume.
The path loops are compiled with Numba (the first call takes about 10-20 s to compile).

Config (cfg = cfg['stereo'], SGM options under cfg['stereo']['sgm']):
    num_disparities    D
    sgm.cost           census | sad
    sgm.census_window  [h, w]
    sgm.sad_window     side of the mean-SAD window (sad cost only)
    sgm.paths          4 or 8
    sgm.p1, sgm.p2     penalties; defaults depend on the cost (see DEFAULT_PENALTIES)
    sgm.subpixel, sgm.lr_check, sgm.lr_tol, sgm.median
    sgm.uniqueness     percent margin (OpenCV's uniquenessRatio); 0 = off
    sgm.speckle_size   remove connected regions smaller than this (px); 0 = off
    sgm.speckle_range  max disparity step (px) inside one region
"""
import cv2
import numba as nb
import numpy as np

from .bm import census_transform

# (p1, p2) per cost. Census Hamming distances are 0..62 for a 7x9 window; mean SAD is 0..255
# grey levels, where OpenCV's SGBM defaults amount to P1 = 8, P2 = 32 per pixel.
DEFAULT_PENALTIES = {"census": (10, 120), "sad": (8, 32)}
MAX_COST = {"census": 64, "sad": 255}
# scan directions (dy, dx): 4 paths = horizontal + vertical, 8 adds the diagonals
DIRECTIONS = {4: [(0, 1), (0, -1), (1, 0), (-1, 0)],
              8: [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]}


# ---------------------------------------------------------------- 1. cost volume
def cost_volume(left_gray, right_gray, max_disp, cost="census", census_window=(7, 9), sad_window=5):
    """C[v, u, d] (uint16). Columns u < d have no right pixel and get the maximum cost."""
    H, W = left_gray.shape
    C = np.empty((H, W, max_disp), np.uint16)
    if cost == "census":
        cl = census_transform(left_gray, census_window)
        cr = census_transform(right_gray, census_window)
        for d in range(max_disp):
            C[:, :d, d] = MAX_COST["census"]
            C[:, d:, d] = np.bitwise_count(cl[:, d:] ^ cr[:, :W - d])
    elif cost == "sad":
        gl, gr = left_gray.astype(np.float32), right_gray.astype(np.float32)
        for d in range(max_disp):
            diff = np.full((H, W), 255.0, np.float32)
            diff[:, d:] = np.abs(gl[:, d:] - gr[:, :W - d])
            diff = cv2.boxFilter(diff, -1, (sad_window, sad_window), borderType=cv2.BORDER_REPLICATE)
            diff[:, :d] = MAX_COST["sad"]
            C[:, :, d] = np.round(diff)
    else:
        raise ValueError(f"unknown SGM cost '{cost}'")
    return C


# ---------------------------------------------------------------- 2. aggregation
@nb.njit(inline="always")
def _path_step(c, lp, lc, p1, p2):
    """One step of Eq. 2: lc[d] from the previous pixel's lp[:] along the path."""
    D = c.shape[0]
    mn = lp[0]
    for d in range(1, D):
        if lp[d] < mn:
            mn = lp[d]
    for d in range(D):
        v = lp[d]
        if d > 0 and lp[d - 1] + p1 < v:
            v = lp[d - 1] + p1
        if d < D - 1 and lp[d + 1] + p1 < v:
            v = lp[d + 1] + p1
        if mn + p2 < v:
            v = mn + p2
        lc[d] = c[d] + v - mn


@nb.njit(parallel=True, cache=True)
def _aggregate_horizontal(C, S, dx, p1, p2):
    """Paths along a row (dy = 0): rows are independent, so they run in parallel."""
    H, W, D = C.shape
    for y in nb.prange(H):
        lp = np.empty(D, np.int32)
        lc = np.empty(D, np.int32)
        x = 0 if dx > 0 else W - 1
        for d in range(D):
            lp[d] = C[y, x, d]
            S[y, x, d] += lp[d]
        for _ in range(W - 1):
            x += dx
            _path_step(C[y, x], lp, lc, p1, p2)
            for d in range(D):
                S[y, x, d] += lc[d]
            lp, lc = lc, lp


@nb.njit(parallel=True, cache=True)
def _aggregate_rows(C, S, dy, dx, p1, p2):
    """Paths with a vertical component (dy = +-1): rows in scan order, pixels of a row in
    parallel, each reading its predecessor (y - dy, x - dx) from the previous row's buffer."""
    H, W, D = C.shape
    prev = np.empty((W, D), np.int32)
    cur = np.empty((W, D), np.int32)
    y = 0 if dy > 0 else H - 1
    for x in range(W):
        for d in range(D):
            prev[x, d] = C[y, x, d]
            S[y, x, d] += prev[x, d]
    for _ in range(H - 1):
        y += dy
        for x in nb.prange(W):
            xp = x - dx
            if 0 <= xp < W:
                _path_step(C[y, x], prev[xp], cur[x], p1, p2)
            else:                                   # path starts at the image border
                for d in range(D):
                    cur[x, d] = C[y, x, d]
            for d in range(D):
                S[y, x, d] += cur[x, d]
        prev, cur = cur, prev


def aggregate(cost, p1, p2, directions=8):
    """S = sum over path directions r of L_r (Eq. 2)."""
    if directions not in DIRECTIONS:
        raise ValueError("directions must be 4 or 8")
    if directions * (int(cost.max()) + p2) >= 2 ** 16:
        raise ValueError("p2 too large for a uint16 aggregate")
    S = np.zeros_like(cost, dtype=np.uint16)
    for dy, dx in DIRECTIONS[directions]:
        if dy == 0:
            _aggregate_horizontal(cost, S, dx, p1, p2)
        else:
            _aggregate_rows(cost, S, dy, dx, p1, p2)
    return S


# ---------------------------------------------------------------- 3-4. winner, checks
@nb.njit(parallel=True, cache=True)
def _winners(S, subpixel, uniqueness):
    """Left disparity (sub-pixel) and right-view integer disparity from one aggregate.
    The right image's cost at (u, d) is the left cost at (u + d, d).
    Uniqueness (as in OpenCV): a pixel is ambiguous when some d with |d - d*| > 1 has
    S(d) * (100 - uniqueness) < S(d*) * 100."""
    H, W, D = S.shape
    left = np.zeros((H, W), np.float32)
    ambiguous = np.zeros((H, W), np.bool_)
    left_int = np.zeros((H, W), np.int32)
    right_int = np.zeros((H, W), np.int32)
    for y in nb.prange(H):
        for x in range(W):
            best, bd = S[y, x, 0], 0
            for d in range(1, D):
                if S[y, x, d] < best:
                    best, bd = S[y, x, d], d
            left_int[y, x] = bd
            if uniqueness > 0:
                for d in range(D):
                    if (d < bd - 1 or d > bd + 1) and \
                            np.int64(S[y, x, d]) * (100 - uniqueness) < np.int64(best) * 100:
                        ambiguous[y, x] = True
                        break
            disp = np.float32(bd)
            if subpixel and 0 < bd < D - 1:
                a = np.float32(S[y, x, bd - 1])
                b = np.float32(S[y, x, bd + 1])
                denom = a - 2 * np.float32(best) + b
                if denom > 0:
                    off = (a - b) / (2 * denom)
                    disp += max(np.float32(-0.5), min(np.float32(0.5), off))
            left[y, x] = disp
            best, bd = S[y, x, 0], 0
            for d in range(1, min(D, W - x)):
                if S[y, x + d, d] < best:
                    best, bd = S[y, x + d, d], d
            right_int[y, x] = bd
    return left, left_int, right_int, ambiguous


def sgm(left, right, cfg):
    """Same interface as stereo3d.stereo.sgbm: float32 disparity for the left image, 0 = invalid."""
    opts = cfg.get("sgm", {})
    cost_name = opts.get("cost", "census")
    p1_def, p2_def = DEFAULT_PENALTIES[cost_name]
    p1, p2 = int(opts.get("p1", p1_def)), int(opts.get("p2", p2_def))
    gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    D = min(int(cfg.get("num_disparities", 192)), gl.shape[1] - 1)

    C = cost_volume(gl, gr, D, cost_name, tuple(opts.get("census_window", (7, 9))),
                    int(opts.get("sad_window", 5)))
    S = aggregate(C, p1, p2, int(opts.get("paths", 8)))
    del C
    disp, d_int, d_right, ambiguous = _winners(S, bool(opts.get("subpixel", True)),
                                               int(opts.get("uniqueness", 0)))

    if opts.get("median", True):
        disp = cv2.medianBlur(disp, 3)
    if opts.get("lr_check", True):
        W = disp.shape[1]
        ur = np.clip(np.arange(W)[None, :] - d_int, 0, W - 1)
        mismatch = np.abs(d_int - np.take_along_axis(d_right, ur, axis=1)) > float(opts.get("lr_tol", 1.0))
        disp[mismatch] = 0.0
    disp[ambiguous] = 0.0
    if int(opts.get("speckle_size", 0)) > 0:
        disp = remove_speckles(disp, int(opts["speckle_size"]), float(opts.get("speckle_range", 2)))
    disp[:, :1] = 0.0
    disp[disp <= 0] = 0.0
    return disp


def remove_speckles(disp, max_size, max_diff):
    """Zero connected regions (neighbours differing by <= max_diff px) smaller than max_size.
    Uses OpenCV's filterSpeckles on a 1/16-px fixed-point copy, as StereoSGBM does."""
    fixed = np.round(disp * 16).astype(np.int16)
    cv2.filterSpeckles(fixed, 0, max_size, int(max_diff * 16))
    out = disp.copy()
    out[fixed == 0] = 0.0
    return out


def _variant(**overrides):
    """A registered SGM variant: overrides win over cfg['stereo']['sgm']."""
    def run(left, right, cfg):
        return sgm(left, right, dict(cfg, sgm=dict(cfg.get("sgm", {}), **overrides)))
    return run


sgm4 = _variant(paths=4)          # ablation: 4 vs 8 paths
sgm_sad = _variant(cost="sad")    # ablation: SAD vs census
# post-filters matching OpenCV SGBM's (speckleWindowSize 100, speckleRange 2, uniquenessRatio 10)
sgm_speckle = _variant(speckle_size=100, speckle_range=2)
sgm_filt = _variant(speckle_size=100, speckle_range=2, uniqueness=10)
