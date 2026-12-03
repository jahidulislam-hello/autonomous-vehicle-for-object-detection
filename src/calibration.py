"""KITTI calibration loading and rigid-body transforms (LiDAR <-> camera)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass
class KITTICalibration:
    """Calibration matrices for projecting Velodyne points into camera image space."""

    P2: np.ndarray          # 3x4 projection matrix (rectified cam2)
    R0_rect: np.ndarray     # 3x3 rectification
    Tr_velo_to_cam: np.ndarray  # 3x4 velodyne -> camera

    @property
    def T_velo_to_cam(self) -> np.ndarray:
        """4x4 homogeneous Velodyne -> camera transform."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :] = self.Tr_velo_to_cam
        return T

    @property
    def R0_rect_homo(self) -> np.ndarray:
        """4x4 homogeneous rectification."""
        R = np.eye(4, dtype=np.float64)
        R[:3, :3] = self.R0_rect
        return R

    def project_velo_to_image(self, points_velo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project Nx3 (or Nx4) Velodyne points into image_2 pixel coordinates.

        Returns
        -------
        uv : (M, 2) float — pixel coordinates (u, v)
        depths : (M,) float — camera-frame Z (depth in meters)
        mask : boolean index into original points (in front of camera)
        """
        pts = np.asarray(points_velo, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError("points_velo must be Nx3 or Nx4")
        if pts.shape[1] == 3:
            pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        else:
            pts_h = pts[:, :4].copy()
            pts_h[:, 3] = 1.0

        # velo -> cam -> rect -> image
        cam = (self.T_velo_to_cam @ pts_h.T).T
        rect = (self.R0_rect_homo @ cam.T).T
        depths = rect[:, 2]
        front = depths > 0.1
        if not np.any(front):
            return (
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                front,
            )

        proj = (self.P2 @ rect[front].T).T
        uv = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-8)
        return uv, depths[front], front

    def camera_to_velo(self, points_cam: np.ndarray) -> np.ndarray:
        """Inverse transform: camera (Nx3) -> Velodyne (Nx3)."""
        pts = np.asarray(points_cam, dtype=np.float64)
        if pts.shape[1] == 3:
            pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
        else:
            pts_h = pts.copy()
            pts_h[:, 3] = 1.0
        # Undo rect then undo Tr
        unrect = (np.linalg.inv(self.R0_rect_homo) @ pts_h.T).T
        velo = (np.linalg.inv(self.T_velo_to_cam) @ unrect.T).T
        return velo[:, :3]


def _parse_calib_line(line: str) -> np.ndarray:
    parts = line.strip().split()
    # KITTI lines look like: "P2: a b c ..." or "P2 a b c ..."
    nums = [float(x) for x in parts if _is_float(x)]
    return np.array(nums, dtype=np.float64)


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def load_kitti_calib(path: str | Path) -> KITTICalibration:
    """Load a KITTI calib.txt (object detection or raw format)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    values: Dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key = line.split(":")[0].split()[0].rstrip(":")
            arr = _parse_calib_line(line)
            values[key] = arr

    # Support both object-detection calib and raw calib_cam_to_cam + calib_velo_to_cam
    def _get(*names: str, shape: Tuple[int, ...]) -> np.ndarray:
        for name in names:
            if name in values:
                return values[name].reshape(shape)
        raise KeyError(f"Missing calibration key among {names} in {path}")

    P2 = _get("P2", "P_rect_02", shape=(3, 4))
    try:
        R0 = _get("R0_rect", "R_rect_00", "R_rect_02", shape=(3, 3))
    except KeyError:
        R0 = np.eye(3, dtype=np.float64)
    Tr = _get("Tr_velo_to_cam", "Tr_velo_cam", shape=(3, 4))

    return KITTICalibration(P2=P2, R0_rect=R0, Tr_velo_to_cam=Tr)


def default_demo_calib(img_w: int = 1242, img_h: int = 375) -> KITTICalibration:
    """
    Approximate KITTI camera-2 / Velodyne calibration for synthetic demos.
    Intrinsics scaled to img_w x img_h.
    """
    fx = fy = 721.5377 * (img_w / 1242.0)
    cx = 609.5593 * (img_w / 1242.0)
    cy = 172.8540 * (img_h / 375.0)
    baseline_tx = -386.1448 * (img_w / 1242.0)  # stereo baseline term in P2

    P2 = np.array(
        [
            [fx, 0.0, cx, baseline_tx],
            [0.0, fy, cy, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    R0 = np.eye(3, dtype=np.float64)
    # Typical KITTI Velodyne -> camera (approx)
    Tr = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -0.08],
            [1.0, 0.0, 0.0, -0.27],
        ],
        dtype=np.float64,
    )
    return KITTICalibration(P2=P2, R0_rect=R0, Tr_velo_to_cam=Tr)


def save_calib(calib: KITTICalibration, path: str | Path) -> None:
    """Write a KITTI-style calib.txt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("P0: " + " ".join(f"{x:.12e}" for x in np.zeros(12)) + "\n")
        f.write("P1: " + " ".join(f"{x:.12e}" for x in np.zeros(12)) + "\n")
        f.write("P2: " + " ".join(f"{x:.12e}" for x in calib.P2.reshape(-1)) + "\n")
        f.write("P3: " + " ".join(f"{x:.12e}" for x in np.zeros(12)) + "\n")
        f.write("R0_rect: " + " ".join(f"{x:.12e}" for x in calib.R0_rect.reshape(-1)) + "\n")
        f.write(
            "Tr_velo_to_cam: "
            + " ".join(f"{x:.12e}" for x in calib.Tr_velo_to_cam.reshape(-1))
            + "\n"
        )
        f.write("Tr_imu_to_velo: " + " ".join(f"{x:.12e}" for x in np.eye(3, 4).reshape(-1)) + "\n")
