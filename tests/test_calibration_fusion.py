"""Unit tests for calibration projection and depth fusion."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calibration import default_demo_calib
from src.detection import Detection
from src.fusion import fuse_detections_with_lidar


def test_project_and_fuse_known_depth():
    calib = default_demo_calib(1242, 375)
    # A point in camera frame at Z=15m, on optical axis-ish
    cam_pt = np.array([[0.0, 0.0, 15.0]])
    velo = calib.camera_to_velo(cam_pt)
    points = np.hstack([velo.astype(np.float32), np.zeros((1, 1), dtype=np.float32)])

    # Project to get expected pixel
    uv, depths, front = calib.project_velo_to_image(points[:, :3])
    assert front.any()
    assert abs(float(depths[0]) - 15.0) < 0.5

    u, v = float(uv[0, 0]), float(uv[0, 1])
    det = Detection(
        class_name="car",
        class_id=2,
        confidence=0.99,
        bbox=(u - 20, v - 20, u + 20, v + 20),
        center=(u, v),
    )
    # Add more points around the same depth so min_points is satisfied
    cam_cloud = np.random.default_rng(0).normal(loc=[0, 0, 15], scale=[0.3, 0.3, 0.2], size=(40, 3))
    velo_cloud = calib.camera_to_velo(cam_cloud)
    cloud = np.hstack([velo_cloud.astype(np.float32), np.zeros((40, 1), np.float32)])

    result = fuse_detections_with_lidar(
        [det],
        cloud,
        calib,
        (375, 1242, 3),
        min_points_per_box=5,
    )
    assert result.fused[0].depth_m is not None
    assert abs(result.fused[0].depth_m - 15.0) < 1.5


if __name__ == "__main__":
    test_project_and_fuse_known_depth()
    print("OK")
