"""Sensor fusion: associate YOLO boxes with LiDAR points for depth estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .calibration import KITTICalibration
from .detection import Detection


@dataclass
class FusedObject:
    detection: Detection
    depth_m: Optional[float]
    num_points: int
    point_indices: np.ndarray = field(repr=False, default_factory=lambda: np.array([], dtype=int))
    mean_xyz_cam: Optional[Tuple[float, float, float]] = None

    @property
    def class_name(self) -> str:
        return self.detection.class_name

    @property
    def confidence(self) -> float:
        return self.detection.confidence

    @property
    def bbox(self) -> tuple:
        return self.detection.bbox

    @property
    def center(self) -> tuple:
        return self.detection.center


@dataclass
class FusionResult:
    fused: List[FusedObject]
    uv: np.ndarray                 # projected LiDAR pixels (M,2)
    depths: np.ndarray             # camera Z for those points (M,)
    front_mask: np.ndarray         # mask into original Nx4 cloud
    in_image_mask: np.ndarray      # subset of front points inside image
    roi_point_mask: np.ndarray     # front∩image points that fall in any bbox


def project_lidar(
    points: np.ndarray,
    calib: KITTICalibration,
    image_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Project LiDAR -> image.

    Returns uv, depths, front_mask, in_image_mask (relative to front points).
    """
    h, w = image_shape[:2]
    uv, depths, front_mask = calib.project_velo_to_image(points[:, :3])
    if uv.size == 0:
        return uv, depths, front_mask, np.zeros((0,), dtype=bool)
    in_image = (
        (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    )
    return uv, depths, front_mask, in_image


def _shrink_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    shrink: float,
    bottom_crop: float,
) -> Tuple[float, float, float, float]:
    """Shrink box toward center; optionally crop bottom (ground) fraction."""
    shrink = float(np.clip(shrink, 0.0, 0.45))
    bottom_crop = float(np.clip(bottom_crop, 0.0, 0.6))
    w = x2 - x1
    h = y2 - y1
    x1s = x1 + shrink * w
    x2s = x2 - shrink * w
    y1s = y1 + shrink * h
    y2s = y2 - shrink * h
    # Crop lower portion where road returns dominate
    y2s = y1s + (1.0 - bottom_crop) * (y2s - y1s)
    if x2s <= x1s or y2s <= y1s:
        return x1, y1, x2, y2
    return x1s, y1s, x2s, y2s


def estimate_depth(zs: np.ndarray, method: str = "mode", percentile: float = 30.0) -> float:
    """
    Robust object depth from LiDAR Z samples inside a box.

    - mode: histogram peak (rejects mixed ground/clutter depths)
    - percentile: lower percentile favors object front face
    - median: classic median
    """
    zs = np.asarray(zs, dtype=np.float64)
    method = (method or "mode").lower()
    if method == "median":
        return float(np.median(zs))
    if method == "percentile":
        return float(np.percentile(zs, percentile))

    # Histogram mode with ~1 m bins; refine with median of peak bin (+neighbors)
    z_min, z_max = float(zs.min()), float(zs.max())
    if z_max - z_min < 1e-3:
        return float(zs.mean())
    bin_w = 1.0
    edges = np.arange(np.floor(z_min), np.ceil(z_max) + bin_w, bin_w)
    if len(edges) < 2:
        return float(np.median(zs))
    counts, edges = np.histogram(zs, bins=edges)
    peak = int(np.argmax(counts))
    lo = edges[max(0, peak - 1)]
    hi = edges[min(len(edges) - 1, peak + 2)]
    in_peak = zs[(zs >= lo) & (zs < hi)]
    if len(in_peak) == 0:
        in_peak = zs
    return float(np.median(in_peak))


def fuse_detections_with_lidar(
    detections: Sequence[Detection],
    points: np.ndarray,
    calib: KITTICalibration,
    image_shape: Tuple[int, int],
    *,
    depth_percentile: float = 30.0,
    depth_method: str = "mode",
    min_points_per_box: int = 5,
    bbox_margin: int = 2,
    bbox_shrink: float = 0.25,
    bottom_crop: float = 0.35,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> FusionResult:
    """
    For each 2D detection, collect LiDAR points projected into a shrunk bbox ROI
    and estimate object depth with a robust statistic (mode / percentile).
    """
    uv_all, depths_all, front_mask, in_image = project_lidar(points, calib, image_shape)
    roi_mask = np.zeros(len(uv_all), dtype=bool)

    if uv_all.size == 0:
        fused = [
            FusedObject(detection=d, depth_m=None, num_points=0)
            for d in detections
        ]
        return FusionResult(
            fused=fused,
            uv=uv_all,
            depths=depths_all,
            front_mask=front_mask,
            in_image_mask=in_image,
            roi_point_mask=roi_mask,
        )

    uv = uv_all[in_image]
    depths = depths_all[in_image]
    front_indices = np.flatnonzero(front_mask)
    in_image_front_idx = front_indices[in_image]
    in_image_positions = np.flatnonzero(in_image)

    range_ok = (depths >= min_depth) & (depths <= max_depth)
    fused_list: List[FusedObject] = []

    for det in detections:
        x1 = det.x1 - bbox_margin
        y1 = det.y1 - bbox_margin
        x2 = det.x2 + bbox_margin
        y2 = det.y2 + bbox_margin
        x1, y1, x2, y2 = _shrink_bbox(x1, y1, x2, y2, bbox_shrink, bottom_crop)

        inside = (
            (uv[:, 0] >= x1)
            & (uv[:, 0] <= x2)
            & (uv[:, 1] >= y1)
            & (uv[:, 1] <= y2)
            & range_ok
        )
        selected_front = in_image_front_idx[inside]
        roi_mask[in_image_positions[inside]] = True

        n = int(inside.sum())
        if n < min_points_per_box:
            fused_list.append(
                FusedObject(
                    detection=det,
                    depth_m=None,
                    num_points=n,
                    point_indices=np.array([], dtype=int),
                )
            )
            continue

        zs = depths[inside]
        depth = estimate_depth(zs, method=depth_method, percentile=depth_percentile)
        # Prefer points near estimated depth for 3D center
        near = np.abs(zs - depth) <= 1.5
        uv_use = uv[inside][near] if near.any() else uv[inside]
        u_med = float(np.median(uv_use[:, 0]))
        v_med = float(np.median(uv_use[:, 1]))
        fx, fy = calib.P2[0, 0], calib.P2[1, 1]
        cx, cy = calib.P2[0, 2], calib.P2[1, 2]
        x_cam = (u_med - cx) * depth / fx
        y_cam = (v_med - cy) * depth / fy
        fused_list.append(
            FusedObject(
                detection=det,
                depth_m=depth,
                num_points=n,
                point_indices=selected_front.astype(int),
                mean_xyz_cam=(x_cam, y_cam, depth),
            )
        )

    return FusionResult(
        fused=fused_list,
        uv=uv_all,
        depths=depths_all,
        front_mask=front_mask,
        in_image_mask=in_image,
        roi_point_mask=roi_mask,
    )
