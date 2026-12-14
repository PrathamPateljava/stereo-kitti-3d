"""KITTI 3D Object I/O: calibration, labels, splits, frames.

Coordinates are the rectified reference camera frame used by the labels:
x right, y down, z forward (metres). A label's location is the BOTTOM centre of the box.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- calibration
@dataclass
class Calib:
    P2: np.ndarray  # 3x4, left colour camera
    P3: np.ndarray  # 3x4, right colour camera

    @classmethod
    def from_file(cls, path):
        vals = {}
        for line in Path(path).read_text().splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            nums = rest.split()
            if nums:
                vals[key.strip()] = np.array([float(x) for x in nums])
        return cls(P2=vals["P2"].reshape(3, 4), P3=vals["P3"].reshape(3, 4))

    @property
    def fu(self):
        return self.P2[0, 0]

    @property
    def fv(self):
        return self.P2[1, 1]

    @property
    def cu(self):
        return self.P2[0, 2]

    @property
    def cv(self):
        return self.P2[1, 2]

    @property
    def baseline(self):
        """Distance between the colour cameras in metres (about 0.54 on KITTI)."""
        return (self.P2[0, 3] - self.P3[0, 3]) / self.fu

    def disparity_to_depth(self, disp):
        """Depth Z = f_x * b / d; 0 where the disparity is invalid (<= 0)."""
        depth = np.zeros_like(disp, dtype=np.float32)
        ok = disp > 0
        depth[ok] = self.fu * self.baseline / disp[ok]
        return depth

    def img_to_rect(self, u, v, depth):
        """Back-project left-image pixels with depth into the rectified reference frame."""
        u, v, depth = (np.asarray(a, dtype=np.float64) for a in (u, v, depth))
        x = (u - self.cu) * depth / self.fu - self.P2[0, 3] / self.fu
        y = (v - self.cv) * depth / self.fv - self.P2[1, 3] / self.fv
        return np.stack([x, y, depth], axis=-1)

    def rect_to_img(self, pts, P=None):
        """Project Nx3 rectified points with P (default P2). Returns Nx2 pixels and Nx depth."""
        P = self.P2 if P is None else P
        hom = np.hstack([pts, np.ones((len(pts), 1))]) @ P.T
        return hom[:, :2] / hom[:, 2:3], hom[:, 2]


# ---------------------------------------------------------------- labels
@dataclass
class Object3D:
    type: str
    truncation: float
    occlusion: int
    alpha: float
    box2d: np.ndarray  # x1, y1, x2, y2
    h: float
    w: float
    l: float
    loc: np.ndarray  # x, y, z (bottom centre)
    ry: float
    score: float = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_line(cls, line):
        f = line.split()
        obj = cls(
            type=f[0], truncation=float(f[1]), occlusion=int(float(f[2])), alpha=float(f[3]),
            box2d=np.array([float(x) for x in f[4:8]]),
            h=float(f[8]), w=float(f[9]), l=float(f[10]),
            loc=np.array([float(x) for x in f[11:14]]), ry=float(f[14]),
        )
        if len(f) > 15:
            obj.score = float(f[15])
        return obj

    def to_line(self):
        x1, y1, x2, y2 = self.box2d
        s = (f"{self.type} {self.truncation:.2f} {self.occlusion:d} {self.alpha:.4f} "
             f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} {self.h:.3f} {self.w:.3f} {self.l:.3f} "
             f"{self.loc[0]:.3f} {self.loc[1]:.3f} {self.loc[2]:.3f} {self.ry:.4f}")
        return s if self.score is None else s + f" {self.score:.4f}"

    def height_2d(self):
        return self.box2d[3] - self.box2d[1]

    def difficulty(self):
        """KITTI difficulty: 0 easy, 1 moderate, 2 hard, -1 ignored."""
        hgt = self.height_2d()
        if hgt >= 40 and self.occlusion <= 0 and self.truncation <= 0.15:
            return 0
        if hgt >= 25 and self.occlusion <= 1 and self.truncation <= 0.30:
            return 1
        if hgt >= 25 and self.occlusion <= 2 and self.truncation <= 0.50:
            return 2
        return -1


def read_label(path):
    path = Path(path)
    if not path.exists():
        return []
    return [Object3D.from_line(l) for l in path.read_text().splitlines() if l.strip()]


def write_label(path, objects):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(o.to_line() + "\n" for o in objects))


def rot_y(ry):
    c, s = np.cos(ry), np.sin(ry)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def box_corners(h, w, l, loc, ry):
    """8x3 corners. 0-3 bottom face, 4-7 top face (y points down, so top is -h)."""
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([0, 0, 0, 0, -h, -h, -h, -h])
    z = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    return (rot_y(ry) @ np.vstack([x, y, z])).T + np.asarray(loc)


def object_corners(obj):
    return box_corners(obj.h, obj.w, obj.l, obj.loc, obj.ry)


BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- splits & frames
def read_split(path):
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


class KittiObject:
    """Access to one KITTI 3D Object split directory (e.g. .../object/training)."""

    def __init__(self, root):
        self.root = Path(root)

    def left(self, idx):
        return self._img("image_2", idx)

    def right(self, idx):
        return self._img("image_3", idx)

    def calib(self, idx):
        return Calib.from_file(self.root / "calib" / f"{idx}.txt")

    def labels(self, idx):
        return read_label(self.root / "label_2" / f"{idx}.txt")

    def _img(self, sub, idx):
        p = self.root / sub / f"{idx}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        return img


def class_mean_dims(dataset, ids, cls="Car"):
    """Mean (h, w, l) of a class over the given frames' labels."""
    dims = [(o.h, o.w, o.l) for i in ids for o in dataset.labels(i) if o.type == cls]
    if not dims:
        raise ValueError(f"no {cls} labels found")
    return tuple(float(x) for x in np.mean(dims, axis=0))
