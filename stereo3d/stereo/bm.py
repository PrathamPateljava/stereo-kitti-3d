"""Block matching: per-pixel cost -> window aggregation -> winner-take-all (Part A baseline).

Costs:
    sad     sum of absolute grey-level differences over a square window
    census  Hamming distance between census bit strings, summed over a square window

The cost volume is never stored. We sweep d = 0..D-1 once, keeping for every pixel the
best cost so far and its neighbours C(d-1), C(d+1) (for parabola sub-pixel refinement).
The same sweep also gives the right-view winner, because the right image's cost at
(u, d) is the left cost at (u + d, d). That makes the left-right check free.

Config keys (cfg is cfg['stereo']; BM options live under cfg['stereo']['bm']):
    num_disparities  D
    bm.window        aggregation window side (odd)
    bm.census_window [h, w] census window (h * w - 1 <= 64 bits)
    bm.lr_check      drop pixels whose left and right winners disagree by more than bm.lr_tol
    bm.subpixel      parabola fit around the winner
"""
import cv2
import numpy as np


def census_transform(gray, window=(7, 9)):
    """uint64 census bit string per pixel: bit k = (neighbour k < centre)."""
    h, w = window
    if h * w - 1 > 64:
        raise ValueError(f"census window {window} needs more than 64 bits")
    ry, rx = h // 2, w // 2
    g = np.asarray(gray, np.float32)
    pad = np.pad(g, ((ry, ry), (rx, rx)), mode="edge")
    H, W = g.shape
    out = np.zeros((H, W), np.uint64)
    for dy in range(h):
        for dx in range(w):
            if dy == ry and dx == rx:
                continue
            out = (out << np.uint64(1)) | (pad[dy:dy + H, dx:dx + W] < g).astype(np.uint64)
    return out


def _pixel_cost(left, right, d, cost):
    """Raw cost of left (v, u) vs right (v, u - d). Columns u < d get the maximum cost."""
    H, W = left.shape
    if cost == "sad":
        c = np.full((H, W), 255.0, np.float32)
        c[:, d:] = np.abs(left[:, d:] - right[:, :W - d])
    else:
        c = np.full((H, W), 64.0, np.float32)
        c[:, d:] = np.bitwise_count(left[:, d:] ^ right[:, :W - d])
    return c


def block_match(left_bgr, right_bgr, cfg, cost=None):
    bm = cfg.get("bm", {})
    cost = cost or bm.get("cost", "sad")
    if cost not in ("sad", "census"):
        raise ValueError(f"unknown BM cost '{cost}'")
    D = int(cfg.get("num_disparities", 192))
    win = int(bm.get("window", 9))
    gl = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gr = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if cost == "census":
        cw = tuple(bm.get("census_window", (7, 9)))
        gl, gr = census_transform(gl, cw), census_transform(gr, cw)
    H, W = gl.shape
    D = min(D, W - 1)

    inf = np.float32(np.inf)
    best = np.full((H, W), inf, np.float32)        # left view
    best_d = np.zeros((H, W), np.int32)
    c_lo = np.full((H, W), inf, np.float32)        # C(best_d - 1)
    c_hi = np.full((H, W), inf, np.float32)        # C(best_d + 1)
    best_r = np.full((H, W), inf, np.float32)      # right view
    best_dr = np.zeros((H, W), np.int32)
    prev = np.full((H, W), inf, np.float32)
    cols = np.arange(W)

    for d in range(D):
        c = cv2.boxFilter(_pixel_cost(gl, gr, d, cost), -1, (win, win), normalize=False,
                          borderType=cv2.BORDER_REPLICATE)
        c[:, :d] = inf                                   # no right pixel to match
        c_hi[best_d == d - 1] = c[best_d == d - 1]       # right neighbour of last step's winners
        better = c < best
        best[better], best_d[better] = c[better], d
        c_lo[better], c_hi[better] = prev[better], inf
        prev = c
        # right view: cost at right column ur is the left cost at ur + d
        cr = np.full((H, W), inf, np.float32)
        cr[:, :W - d] = c[:, d:]
        better = cr < best_r
        best_r[better], best_dr[better] = cr[better], d

    disp = best_d.astype(np.float32)
    if bm.get("subpixel", True):
        denom = c_lo - 2 * best + c_hi
        ok = np.isfinite(c_lo) & np.isfinite(c_hi) & (denom > 0)
        off = np.zeros_like(disp)
        off[ok] = (c_lo[ok] - c_hi[ok]) / (2 * denom[ok])
        disp += np.clip(off, -0.5, 0.5)
    if bm.get("lr_check", True):
        ur = np.clip(cols[None, :] - best_d, 0, W - 1)
        dr = np.take_along_axis(best_dr, ur, axis=1)
        disp[np.abs(best_d - dr) > float(bm.get("lr_tol", 1.0))] = 0.0
    disp[~np.isfinite(best)] = 0.0
    disp[disp <= 0] = 0.0
    return disp


def bm_sad(left, right, cfg):
    return block_match(left, right, cfg, cost="sad")


def bm_census(left, right, cfg):
    return block_match(left, right, cfg, cost="census")
