"""Ray-cast a textured stereo scene (ground, one car-sized box, back wall) with KITTI
calibration, so the pipeline can be tested without downloading any data."""
import numpy as np

from stereo3d.kitti import Calib, Object3D, box_corners, rot_y

# KITTI-like colour camera matrices (from a typical calib file)
P2 = np.array([[721.5377, 0.0, 609.5593, 44.85728],
               [0.0, 721.5377, 172.854, 0.2163791],
               [0.0, 0.0, 1.0, 0.002745884]])
P3 = np.array([[721.5377, 0.0, 609.5593, -339.5242],
               [0.0, 721.5377, 172.854, 2.199936],
               [0.0, 0.0, 1.0, 0.002729905]])
W, H = 1242, 375

_rng = np.random.default_rng(42)
_TABLE = _rng.random((512, 512))


def _noise(s, t, cell):
    """Bilinear value noise on a 512x512 hashed grid."""
    a, b = s / cell, t / cell
    i, j = np.floor(a).astype(int), np.floor(b).astype(int)
    fa, fb = a - i, b - j
    i0, j0, i1, j1 = i % 512, j % 512, (i + 1) % 512, (j + 1) % 512
    return ((_TABLE[i0, j0] * (1 - fa) + _TABLE[i1, j0] * fa) * (1 - fb)
            + (_TABLE[i0, j1] * (1 - fa) + _TABLE[i1, j1] * fa) * fb)


def _texture(s, t, cell):
    return 0.6 * _noise(s, t, cell) + 0.4 * _noise(s + 17.3, t - 9.1, cell * 4)


def render(P, car):
    K = P[:, :3]
    centre = -np.linalg.solve(K, P[:, 3])
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    rays = np.linalg.solve(K, np.stack([u, v, np.ones_like(u)]).reshape(3, -1)).T  # (N, 3)

    t_best = np.full(len(rays), np.inf)
    img = np.zeros(len(rays))

    # ground plane y = 1.65
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (1.65 - centre[1]) / rays[:, 1]
    hit = (t > 0) & np.isfinite(t)
    p = centre + t[:, None] * rays
    m = hit & (t < t_best)
    img[m] = _texture(p[m, 0], p[m, 2], 0.08)
    t_best[m] = t[m]

    # back wall z = 70
    t = (70.0 - centre[2]) / rays[:, 2]
    p = centre + t[:, None] * rays
    m = (t > 0) & (t < t_best)
    img[m] = _texture(p[m, 0], p[m, 1], 0.4)
    t_best[m] = t[m]

    # oriented box (slab test in the box frame)
    R = rot_y(car.ry)
    c = car.loc + np.array([0, -car.h / 2, 0])
    half = np.array([car.l, car.h, car.w]) / 2
    o = R.T @ (centre - c)
    d = rays @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-half - o) / d, (half - o) / d
    tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
    t_near, t_far = tn.max(1), tf.min(1)
    m = (t_near < t_far) & (t_near > 0) & (t_near < t_best)
    q = o + t_near[m, None] * d[m]
    face = np.argmax(np.abs(q) / half, axis=1)
    s_coord = np.where(face == 0, q[:, 2], q[:, 0])
    t_coord = np.where(face == 1, q[:, 2], q[:, 1])
    img[m] = _texture(s_coord + 3 * face, t_coord, 0.05)
    t_best[m] = t_near[m]

    gray = (img.reshape(H, W) * 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def make_scene(loc=(2.0, 1.65, 15.0), ry=-1.2, dims=(1.5, 1.6, 3.9)):
    h, w, l = dims
    car = Object3D("Car", 0.0, 0, 0.0, np.zeros(4), h, w, l, np.array(loc, float), ry)
    calib = Calib(P2=P2.copy(), P3=P3.copy())
    px, _ = calib.rect_to_img(box_corners(h, w, l, car.loc, ry))
    car.box2d = np.array([px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()])
    return render(P2, car), render(P3, car), calib, car
