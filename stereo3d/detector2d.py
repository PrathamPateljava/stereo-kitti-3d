"""2D car detection on the left image with a COCO-pretrained Faster R-CNN (torchvision).
Detections are cached per frame so box-fitting experiments never re-run the detector."""
import warnings
from pathlib import Path

import cv2
import numpy as np


class CarDetector:
    def __init__(self, score_thresh=0.3, classes=("car",), device=None):
        import torch
        from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                                  fasterrcnn_resnet50_fpn_v2)
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=score_thresh)
        self.model.eval().to(self.device)
        self.transform = weights.transforms()
        cats = weights.meta["categories"]
        self.keep = [cats.index(c) for c in classes]

    def __call__(self, img_bgr):
        torch = self.torch
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        x = self.transform(torch.from_numpy(rgb).permute(2, 0, 1)).to(self.device)
        with torch.no_grad():
            out = self.model([x])[0]
        mask = np.isin(out["labels"].cpu().numpy(), self.keep)
        return out["boxes"].cpu().numpy()[mask], out["scores"].cpu().numpy()[mask]


def write_detections(path, boxes, scores):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.hstack([boxes, scores[:, None]]) if len(boxes) else np.zeros((0, 5))
    np.savetxt(path, rows, fmt="%.2f %.2f %.2f %.2f %.4f")


def read_detections(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # empty file = no detections
        rows = np.loadtxt(path, ndmin=2)
    if rows.size == 0:
        return np.zeros((0, 4)), np.zeros(0)
    return rows[:, :4], rows[:, 4]
