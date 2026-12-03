"""End-to-end KITTI LiDAR + vision fusion pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from tqdm import tqdm

from .dataset import FrameData, KITTISequence
from .demo_data import generate_demo_sequence
from .detection import Detection, YOLODetector
from .evaluation import EvalReport, match_and_evaluate, merge_reports
from .fusion import fuse_detections_with_lidar
from .visualization import (
    overlay_lidar_and_detections,
    plot_depth_error_scatter,
    plot_metrics_bars,
    save_overlay,
)


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _labels_to_detections(frame: FrameData) -> List[Detection]:
    """Oracle detections from KITTI labels (for fusion accuracy isolation / demo)."""
    dets: List[Detection] = []
    if not frame.labels:
        return dets
    name_map = {
        "car": "car",
        "van": "car",
        "truck": "truck",
        "tram": "bus",
        "pedestrian": "person",
        "person_sitting": "person",
        "cyclist": "bicycle",
    }
    for lb in frame.labels:
        mapped = name_map.get(lb.type.lower())
        if mapped is None:
            continue
        x1, y1, x2, y2 = lb.bbox
        dets.append(
            Detection(
                class_name=mapped,
                class_id=-1,
                confidence=1.0,
                bbox=(x1, y1, x2, y2),
                center=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
            )
        )
    return dets


class SensorFusionPipeline:
    def __init__(self, config: Dict[str, Any], detection_mode: str = "yolo"):
        self.config = config
        self.detection_mode = detection_mode  # "yolo" | "gt" | "auto"
        self.detector: Optional[YOLODetector] = None
        if detection_mode in ("yolo", "auto"):
            m = config["model"]
            self.detector = YOLODetector(
                weights=m["weights"],
                conf_threshold=m["conf_threshold"],
                iou_threshold=m["iou_threshold"],
                target_classes=m.get("target_classes"),
            )

    def process_frame(self, frame: FrameData) -> Dict[str, Any]:
        if self.detection_mode == "gt":
            detections = _labels_to_detections(frame)
        elif self.detection_mode == "auto":
            assert self.detector is not None
            detections = self.detector.detect(frame.image)
            if not detections and frame.labels:
                detections = _labels_to_detections(frame)
        else:
            assert self.detector is not None
            detections = self.detector.detect(frame.image)

        fcfg = self.config["fusion"]
        fusion = fuse_detections_with_lidar(
            detections,
            frame.points,
            frame.calib,
            frame.image.shape,
            depth_percentile=fcfg.get("depth_percentile", 30),
            depth_method=fcfg.get("depth_method", "mode"),
            min_points_per_box=fcfg.get("min_points_per_box", 5),
            bbox_margin=fcfg.get("bbox_margin", 2),
            bbox_shrink=fcfg.get("bbox_shrink", 0.25),
            bottom_crop=fcfg.get("bottom_crop", 0.35),
            min_depth=fcfg.get("min_depth", 1.0),
            max_depth=fcfg.get("max_depth", 80.0),
        )

        eval_report: Optional[EvalReport] = None
        if frame.labels:
            eval_report = match_and_evaluate(
                fusion.fused,
                frame.labels,
                iou_threshold=self.config.get("evaluation", {}).get("iou_match_threshold", 0.3),
            )

        overlay = overlay_lidar_and_detections(
            frame.image,
            fusion,
            fusion.fused,
            max_depth=fcfg.get("max_depth", 80.0),
        )

        return {
            "frame_id": frame.frame_id,
            "detections": detections,
            "fusion": fusion,
            "overlay": overlay,
            "eval": eval_report,
        }

    def run(
        self,
        sequence: KITTISequence,
        output_dir: str | Path,
        max_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        output_dir = Path(output_dir)
        overlay_dir = output_dir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)

        reports: List[EvalReport] = []
        per_frame: List[Dict[str, Any]] = []
        n = len(sequence) if max_frames is None else min(len(sequence), max_frames)

        for i in tqdm(range(n), desc="Fusion pipeline"):
            frame = sequence.get(i)
            result = self.process_frame(frame)

            if self.config.get("output", {}).get("save_overlays", True):
                save_overlay(result["overlay"], overlay_dir / f"{frame.frame_id}_fused.jpg")

            frame_summary = {
                "frame_id": frame.frame_id,
                "num_detections": len(result["detections"]),
                "objects": [
                    {
                        "class": o.class_name,
                        "confidence": o.confidence,
                        "bbox": list(o.bbox),
                        "depth_m": o.depth_m,
                        "num_points": o.num_points,
                        "xyz_cam": list(o.mean_xyz_cam) if o.mean_xyz_cam else None,
                    }
                    for o in result["fusion"].fused
                ],
            }
            if result["eval"] is not None:
                reports.append(result["eval"])
                frame_summary["metrics"] = result["eval"].metrics()
            per_frame.append(frame_summary)

        merged = merge_reports(reports) if reports else EvalReport()
        metrics = merged.metrics()
        summary = {
            "num_frames": n,
            "detection_mode": self.detection_mode,
            "metrics": metrics,
            "frames": per_frame,
            "pairs": merged.to_dict().get("pairs", []),
        }

        if self.config.get("output", {}).get("save_metrics", True):
            metrics_path = output_dir / "metrics.json"
            with metrics_path.open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            gt_d = [p["gt_depth"] for p in summary["pairs"]]
            pred_d = [p["pred_depth"] for p in summary["pairs"]]
            show = bool(self.config.get("output", {}).get("show_plots", False))
            if gt_d:
                plot_depth_error_scatter(
                    gt_d, pred_d, save_path=output_dir / "depth_scatter.png", show=show
                )
            plot_metrics_bars(metrics, save_path=output_dir / "metrics_bars.png", show=show)

        return summary


def ensure_demo_data(config: Dict[str, Any]) -> Path:
    data_cfg = config["data"]
    root = Path(data_cfg["root"]) / data_cfg["sequence"]
    img_dir = root / data_cfg.get("image_subdir", "image_2")
    if img_dir.exists() and any(img_dir.glob("*.png")):
        return root

    demo = config.get("demo", {})
    print(f"No KITTI data at {root}; generating synthetic demo sequence...")
    generate_demo_sequence(
        root,
        num_frames=int(demo.get("num_frames", 5)),
        image_width=int(demo.get("image_width", 1242)),
        image_height=int(demo.get("image_height", 375)),
        num_lidar_points=int(demo.get("num_lidar_points", 20000)),
    )
    print(f"Demo data ready: {root}")
    return root


def build_sequence(config: Dict[str, Any], data_root: Optional[Path] = None) -> KITTISequence:
    data_cfg = config["data"]
    root = data_root or (Path(data_cfg["root"]) / data_cfg["sequence"])
    return KITTISequence(
        root=root,
        image_subdir=data_cfg.get("image_subdir", "image_2"),
        lidar_subdir=data_cfg.get("lidar_subdir", "velodyne"),
        label_subdir=data_cfg.get("label_subdir", "label_2"),
        calib_file=data_cfg.get("calib_file", "calib.txt"),
    )
