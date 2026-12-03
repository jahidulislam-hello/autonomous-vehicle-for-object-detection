"""Visualization: overlay LiDAR projections and fused depths on camera images."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .fusion import FusedObject, FusionResult


def _depth_to_color(depths: np.ndarray, max_depth: float = 80.0) -> np.ndarray:
    """Map depths to BGR colors (near=red, far=blue) via jet-like colormap."""
    if len(depths) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    norm = np.clip(depths / max_depth, 0.0, 1.0)
    # OpenCV colormap expects 0-255 uint8 single channel
    gray = (norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(gray.reshape(-1, 1), cv2.COLORMAP_JET)
    return colored.reshape(-1, 3)


def overlay_lidar_and_detections(
    image_bgr: np.ndarray,
    fusion: FusionResult,
    fused_objects: Sequence[FusedObject],
    *,
    max_depth: float = 80.0,
    point_radius: int = 1,
    draw_all_points: bool = True,
) -> np.ndarray:
    """Draw projected LiDAR (colored by depth) + boxes with depth labels."""
    out = image_bgr.copy()
    h, w = out.shape[:2]

    if draw_all_points and fusion.uv.size:
        uv = fusion.uv[fusion.in_image_mask]
        depths = fusion.depths[fusion.in_image_mask]
        colors = _depth_to_color(depths, max_depth=max_depth)
        for (u, v), color in zip(uv, colors):
            x, y = int(round(u)), int(round(v))
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(out, (x, y), point_radius, color.tolist(), -1)

    for obj in fused_objects:
        x1, y1, x2, y2 = map(int, obj.bbox)
        color = (0, 255, 0) if obj.depth_m is not None else (0, 0, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{obj.class_name} {obj.confidence:.2f}"
        if obj.depth_m is not None:
            label += f" | {obj.depth_m:.1f}m ({obj.num_points}pts)"
        else:
            label += " | depth=N/A"
        cv2.putText(
            out,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


def save_overlay(image_bgr: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image_bgr)
    return path


def plot_depth_error_scatter(
    gt_depths: Sequence[float],
    pred_depths: Sequence[float],
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    gt = np.asarray(gt_depths, dtype=float)
    pred = np.asarray(pred_depths, dtype=float)
    if len(gt) == 0:
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gt, pred, c="steelblue", alpha=0.7, edgecolors="k", linewidths=0.3)
    lim = max(gt.max(), pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", label="ideal")
    ax.set_xlabel("Ground-truth depth (m)")
    ax.set_ylabel("Predicted depth (m)")
    ax.set_title("Depth estimation accuracy")
    ax.legend()
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=140)
    if show:
        plt.show()
    plt.close(fig)


def plot_metrics_bars(
    metrics: dict,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    keys = ["mae_m", "rmse_m", "median_abs_err_m", "mean_rel_err"]
    labels = ["MAE (m)", "RMSE (m)", "MedAE (m)", "Rel err"]
    vals = [float(metrics.get(k, 0.0)) for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, vals, color=["#2a9d8f", "#e76f51", "#264653", "#f4a261"])
    ax.set_title("Depth fusion error summary")
    ax.grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=140)
    if show:
        plt.show()
    plt.close(fig)
