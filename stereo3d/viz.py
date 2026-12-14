"""Drawing helpers for sanity checks and the report."""
import cv2
import numpy as np

from .kitti import BOX_EDGES, object_corners


def draw_box3d(img, obj, calib, color=(0, 255, 0), thickness=2):
    corners = object_corners(obj)
    if np.any(corners[:, 2] < 0.1):   # behind the camera
        return img
    px, _ = calib.rect_to_img(corners)
    px = px.astype(int)
    for a, b in BOX_EDGES:
        cv2.line(img, tuple(px[a]), tuple(px[b]), color, thickness, cv2.LINE_AA)
    return img


def draw_box2d(img, box, color=(255, 128, 0), thickness=1):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


def colorize_disparity(disp, max_disp=96):
    d = np.clip(disp / max_disp * 255, 0, 255).astype(np.uint8)
    out = cv2.applyColorMap(d, cv2.COLORMAP_TURBO)
    out[disp <= 0] = 0
    return out


def bev_plot(ax, pts=None, gt=(), pred=(), max_depth=60, max_points=30000):
    """Bird's-eye view: x across, z forward. GT boxes green, predictions red."""
    if pts is not None and len(pts):
        if len(pts) > max_points:
            pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
        ax.scatter(pts[:, 0], pts[:, 2], s=0.2, c="0.5", alpha=0.5, linewidths=0)
    for objs, color in ((gt, "tab:green"), (pred, "tab:red")):
        for o in objs:
            c = object_corners(o)[[0, 1, 2, 3, 0]]
            ax.plot(c[:, 0], c[:, 2], color=color, lw=1.2)
    ax.set_xlim(-25, 25)
    ax.set_ylim(0, max_depth)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")


def render_detection(path, img, disp, calib, preds, gt=(), ground=None, title=None, max_depth=60.0,
                     method="sgm_filt", dpi=200):
    """One figure per frame: 3D boxes on the left image, the disparity map, and a bird's-eye view
    of the above-ground pseudo-LiDAR points. Predictions red, ground truth (if given) green."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vis = img.copy()
    for o in gt:
        draw_box3d(vis, o, calib, (60, 200, 60), 2)
    for o in preds:
        draw_box3d(vis, o, calib, (40, 40, 235), 2)
    v, u = np.nonzero(disp > 0)
    z = calib.fu * calib.baseline / disp[v, u]
    pts = calib.img_to_rect(u, v, z)
    keep = z < max_depth
    if ground is not None:
        n, d = ground
        h = pts @ n + d
        keep &= (h > 0.2) & (h < 2.5)
    pts = pts[keep]
    fig = plt.figure(figsize=(12, 5.6))
    ax1 = fig.add_axes([0.0, 0.47, 0.70, 0.44])
    ax2 = fig.add_axes([0.0, 0.0, 0.70, 0.44])
    ax3 = fig.add_axes([0.75, 0.07, 0.24, 0.84])
    ax1.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax1.set_title("3D boxes from stereo only (no LiDAR): predicted red" + (", ground truth green" if len(gt) else ""),
                  loc="left", fontsize=10)
    ax2.imshow(cv2.cvtColor(colorize_disparity(disp), cv2.COLOR_BGR2RGB))
    ax2.set_title(f"{method} disparity (near = red, far = blue, black = rejected)", loc="left", fontsize=10)
    for a in (ax1, ax2):
        a.axis("off")
    if len(pts) > 40000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 40000, replace=False)]
    ax3.scatter(pts[:, 0], pts[:, 2], s=0.6, c=pts[:, 2], cmap="turbo_r", vmin=0, vmax=max_depth, linewidths=0)
    for objs, color, lw in ((gt, "tab:green", 1.3), (preds, "red", 1.6)):
        for o in objs:
            c = object_corners(o)[[0, 1, 2, 3, 0]]
            ax3.plot(c[:, 0], c[:, 2], color=color, lw=lw)
    ax3.plot([0], [0], marker="^", color="k", ms=8)
    ax3.set_xlim(-20, 20)
    ax3.set_ylim(0, max_depth)
    ax3.set_aspect("equal")
    ax3.set_xlabel("x (m)")
    ax3.set_ylabel("depth z (m)")
    ax3.set_title("bird's-eye view (pseudo-LiDAR)", loc="left", fontsize=10)
    if title:
        fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path
