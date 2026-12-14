"""Rotated-rectangle overlap on the CPU, vectorised with NumPy.

Drop-in replacement for `rotate_iou_gpu_eval` in the KITTI evaluator, which otherwise
needs numba.cuda and a GPU. Boxes are rows of (cx, cy, w, h, angle).
criterion: -1 IoU, 0 inter/area(box), 1 inter/area(query), 2 raw intersection area.
"""
import numpy as np

_DX = np.array([0.5, -0.5, -0.5, 0.5])
_DY = np.array([0.5, 0.5, -0.5, -0.5])


def _corners(b):
    cx, cy, w, h, a = (b[:, i:i + 1] for i in range(5))
    c, s = np.cos(a), np.sin(a)
    x = cx + w * _DX * c - h * _DY * s
    y = cy + w * _DX * s + h * _DY * c
    return np.stack([x, y], axis=-1)  # (M, 4, 2), counter-clockwise


def _clip(poly, n, a, b):
    """Sutherland-Hodgman: clip each polygon (M, K, 2) with n valid vertices
    to the half-plane left of the directed edge a->b. Returns (M, K+4, 2), counts."""
    m, k = poly.shape[:2]
    out = np.zeros((m, k + 4, 2))
    cnt = np.zeros(m, dtype=int)
    rows = np.arange(m)
    edge = b - a

    def side(p):
        return edge[:, 0] * (p[:, 1] - a[:, 1]) - edge[:, 1] * (p[:, 0] - a[:, 0])

    for i in range(k):
        valid = i < n
        cur = poly[:, i]
        nxt = poly[rows, (i + 1) % np.maximum(n, 1)]
        sc, sn = side(cur), side(nxt)
        cin, nin = sc >= 0, sn >= 0
        t = sc / np.where(sc - sn == 0, 1e-12, sc - sn)
        inter = cur + t[:, None] * (nxt - cur)
        # cur inside -> emit cur
        e = valid & cin
        out[rows[e], cnt[e]] = cur[e]
        cnt[e] += 1
        # edge crosses the line -> emit intersection
        e = valid & (cin != nin)
        out[rows[e], cnt[e]] = inter[e]
        cnt[e] += 1
    return out, cnt


def _area(poly, n):
    m, k = poly.shape[:2]
    idx = np.arange(k)[None, :]
    nxt = np.where(idx + 1 < n[:, None], idx + 1, 0)
    p1 = poly
    p2 = np.take_along_axis(poly, nxt[..., None].repeat(2, axis=2), axis=1)
    cross = p1[..., 0] * p2[..., 1] - p2[..., 0] * p1[..., 1]
    cross = np.where(idx < n[:, None], cross, 0.0)
    return np.abs(cross.sum(1)) / 2


def intersection_area(b1, b2):
    """Pairwise-aligned intersection areas: b1[i] with b2[i]."""
    if len(b1) == 0:
        return np.zeros(0)
    poly = _corners(b1)
    n = np.full(len(b1), 4)
    clip = _corners(b2)
    for j in range(4):
        poly, n = _clip(poly, n, clip[:, j], clip[:, (j + 1) % 4])
    return _area(poly, n)


def rotate_iou_cpu(boxes, query_boxes, criterion=-1):
    boxes = np.asarray(boxes, dtype=np.float64)
    query_boxes = np.asarray(query_boxes, dtype=np.float64)
    out = np.zeros((len(boxes), len(query_boxes)), dtype=np.float32)
    if len(boxes) == 0 or len(query_boxes) == 0:
        return out
    # only pairs whose circumscribed circles touch can overlap
    r1 = np.hypot(boxes[:, 2], boxes[:, 3]) / 2
    r2 = np.hypot(query_boxes[:, 2], query_boxes[:, 3]) / 2
    dist = np.hypot(boxes[:, None, 0] - query_boxes[None, :, 0], boxes[:, None, 1] - query_boxes[None, :, 1])
    i, j = np.nonzero(dist < r1[:, None] + r2[None, :])
    if len(i) == 0:
        return out
    inter = intersection_area(boxes[i], query_boxes[j])
    a1 = boxes[i, 2] * boxes[i, 3]
    a2 = query_boxes[j, 2] * query_boxes[j, 3]
    if criterion == -1:
        val = inter / np.maximum(a1 + a2 - inter, 1e-12)
    elif criterion == 0:
        val = inter / np.maximum(a1, 1e-12)
    elif criterion == 1:
        val = inter / np.maximum(a2, 1e-12)
    else:
        val = inter
    out[i, j] = val
    return out
