"""Accuracy evaluation: match fused detections to KITTI ground-truth labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import KITTILabel
from .fusion import FusedObject


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


# Map detector COCO names -> KITTI label types
CLASS_ALIASES = {
    "car": {"car"},
    "truck": {"truck", "van"},
    "bus": {"tram", "truck"},
    "motorcycle": {"cyclist"},
    "bicycle": {"cyclist"},
    "person": {"pedestrian", "person_sitting"},
}


def _classes_compatible(det_name: str, gt_type: str) -> bool:
    det = det_name.lower()
    gt = gt_type.lower()
    if det == gt:
        return True
    aliases = CLASS_ALIASES.get(det, {det})
    return gt in aliases


@dataclass
class DepthMatch:
    class_name: str
    pred_depth: float
    gt_depth: float
    iou: float
    abs_err: float
    rel_err: float


@dataclass
class EvalReport:
    matches: List[DepthMatch] = field(default_factory=list)
    num_detections: int = 0
    num_gt: int = 0
    num_matched: int = 0
    detection_precision: float = 0.0
    detection_recall: float = 0.0

    def metrics(self) -> Dict[str, float]:
        if not self.matches:
            return {
                "mae_m": float("nan"),
                "rmse_m": float("nan"),
                "median_abs_err_m": float("nan"),
                "mean_rel_err": float("nan"),
                "num_matched": 0.0,
                "detection_precision": self.detection_precision,
                "detection_recall": self.detection_recall,
            }
        abs_errs = np.array([m.abs_err for m in self.matches], dtype=float)
        rel_errs = np.array([m.rel_err for m in self.matches], dtype=float)
        return {
            "mae_m": float(np.mean(abs_errs)),
            "rmse_m": float(np.sqrt(np.mean(abs_errs ** 2))),
            "median_abs_err_m": float(np.median(abs_errs)),
            "mean_rel_err": float(np.mean(rel_errs)),
            "num_matched": float(len(self.matches)),
            "detection_precision": self.detection_precision,
            "detection_recall": self.detection_recall,
        }

    def to_dict(self) -> Dict:
        m = self.metrics()
        return {
            "num_detections": self.num_detections,
            "num_gt": self.num_gt,
            "num_matched": self.num_matched,
            **m,
            "pairs": [
                {
                    "class": x.class_name,
                    "pred_depth": x.pred_depth,
                    "gt_depth": x.gt_depth,
                    "abs_err": x.abs_err,
                    "rel_err": x.rel_err,
                    "iou": x.iou,
                }
                for x in self.matches
            ],
        }


def match_and_evaluate(
    fused: Sequence[FusedObject],
    labels: Sequence[KITTILabel],
    *,
    iou_threshold: float = 0.3,
    ignore_types: Optional[Sequence[str]] = None,
) -> EvalReport:
    """Greedy 2D-IoU matching between fused detections (with depth) and KITTI labels."""
    ignore = set(t.lower() for t in (ignore_types or ["dontcare", "misc"]))
    gt = [lb for lb in labels if lb.type.lower() not in ignore and lb.depth > 0]
    preds = [f for f in fused if f.depth_m is not None]

    report = EvalReport(num_detections=len(preds), num_gt=len(gt))
    if not preds or not gt:
        return report

    # Build IoU matrix
    iou_mat = np.zeros((len(preds), len(gt)), dtype=float)
    for i, p in enumerate(preds):
        for j, g in enumerate(gt):
            if not _classes_compatible(p.class_name, g.type):
                continue
            iou_mat[i, j] = box_iou(p.bbox, g.bbox)

    used_gt = set()
    used_pred = set()
    # Greedy by highest IoU
    flat = [
        (iou_mat[i, j], i, j)
        for i in range(len(preds))
        for j in range(len(gt))
        if iou_mat[i, j] >= iou_threshold
    ]
    flat.sort(reverse=True)

    matches: List[DepthMatch] = []
    for iou, i, j in flat:
        if i in used_pred or j in used_gt:
            continue
        used_pred.add(i)
        used_gt.add(j)
        pred_d = float(preds[i].depth_m)
        gt_d = float(gt[j].depth)
        abs_err = abs(pred_d - gt_d)
        rel_err = abs_err / max(gt_d, 1e-6)
        matches.append(
            DepthMatch(
                class_name=preds[i].class_name,
                pred_depth=pred_d,
                gt_depth=gt_d,
                iou=float(iou),
                abs_err=abs_err,
                rel_err=rel_err,
            )
        )

    report.matches = matches
    report.num_matched = len(matches)
    report.detection_precision = len(matches) / max(len(preds), 1)
    report.detection_recall = len(matches) / max(len(gt), 1)
    return report


def merge_reports(reports: Sequence[EvalReport]) -> EvalReport:
    merged = EvalReport()
    for r in reports:
        merged.matches.extend(r.matches)
        merged.num_detections += r.num_detections
        merged.num_gt += r.num_gt
        merged.num_matched += r.num_matched
    if merged.num_detections:
        merged.detection_precision = merged.num_matched / merged.num_detections
    if merged.num_gt:
        merged.detection_recall = merged.num_matched / merged.num_gt
    return merged
