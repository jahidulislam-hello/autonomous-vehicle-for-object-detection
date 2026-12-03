"""YOLOv5/v8 object detection wrapper (ultralytics)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class Detection:
    class_name: str
    class_id: int
    confidence: float
    bbox: tuple  # x1, y1, x2, y2 (pixels)
    center: tuple  # cx, cy

    @property
    def x1(self) -> float:
        return float(self.bbox[0])

    @property
    def y1(self) -> float:
        return float(self.bbox[1])

    @property
    def x2(self) -> float:
        return float(self.bbox[2])

    @property
    def y2(self) -> float:
        return float(self.bbox[3])


# COCO class names used by ultralytics defaults
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


class YOLODetector:
    """Thin wrapper around ultralytics YOLO for KITTI-relevant classes."""

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        target_classes: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
    ):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf_threshold
        self.iou = iou_threshold
        self.device = device
        self.target_classes = set(c.lower() for c in (target_classes or [
            "car", "truck", "bus", "motorcycle", "bicycle", "person"
        ]))

    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        """Run detection on a BGR image; return filtered detections."""
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            device=self.device,
        )
        detections: List[Detection] = []
        if not results:
            return detections

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return detections

        names = r0.names if hasattr(r0, "names") and r0.names else {
            i: n for i, n in enumerate(COCO_NAMES)
        }
        xyxy = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        clss = r0.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            name = str(names.get(int(cls_id), str(cls_id))).lower()
            if name not in self.target_classes:
                continue
            x1, y1, x2, y2 = map(float, box)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            detections.append(
                Detection(
                    class_name=name,
                    class_id=int(cls_id),
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                )
            )
        return detections
