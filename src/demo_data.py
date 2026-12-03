"""Generate a synthetic KITTI-like sequence for offline pipeline testing."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from .calibration import KITTICalibration, default_demo_calib, save_calib


def _box_corners_cam(center: np.ndarray, size_hwl: Tuple[float, float, float], yaw: float) -> np.ndarray:
    """Return 8 corners of a 3D box in camera coordinates (Nx3)."""
    h, w, l = size_hwl
    # KITTI box: bottom-center is location; corners relative to center of box
    x_corners = [l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2]
    y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
    z_corners = [w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2]
    corners = np.vstack([x_corners, y_corners, z_corners])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return (R @ corners).T + center.reshape(1, 3)


def _project_points(calib: KITTICalibration, pts_cam: np.ndarray) -> np.ndarray:
    pts_h = np.hstack([pts_cam, np.ones((pts_cam.shape[0], 1))])
    proj = (calib.P2 @ pts_h.T).T
    uv = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-8)
    return uv


def _cam_to_velo(calib: KITTICalibration, pts_cam: np.ndarray) -> np.ndarray:
    return calib.camera_to_velo(pts_cam)


def _sample_box_points_cam(
    center: np.ndarray,
    size_hwl: Tuple[float, float, float],
    yaw: float,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample random points roughly filling a 3D box in camera frame."""
    h, w, l = size_hwl
    xs = rng.uniform(-l / 2, l / 2, n)
    ys = rng.uniform(-h, 0.0, n)
    zs = rng.uniform(-w / 2, w / 2, n)
    local = np.stack([xs, ys, zs], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return (R @ local.T).T + center.reshape(1, 3)


def _draw_scene_image(
    width: int,
    height: int,
    objects: List[dict],
    calib: KITTICalibration,
) -> np.ndarray:
    """Paint a simple road scene with colored rectangles for objects."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # sky / road gradient
    for y in range(height):
        t = y / max(height - 1, 1)
        img[y, :] = (
            int(40 + 30 * t),
            int(50 + 40 * t),
            int(55 + 20 * (1 - t)),
        )
    # horizon line
    horizon = int(height * 0.45)
    cv2.line(img, (0, horizon), (width, horizon), (80, 80, 80), 1)
    # road wedge
    pts = np.array(
        [[width * 0.2, height], [width * 0.8, height], [width * 0.55, horizon], [width * 0.45, horizon]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, pts, (60, 60, 65))

    color_map = {
        "Car": (40, 120, 220),
        "Pedestrian": (40, 200, 80),
        "Cyclist": (220, 160, 40),
        "Truck": (180, 80, 200),
    }
    for obj in objects:
        corners = _box_corners_cam(obj["center"], obj["size"], obj["yaw"])
        uv = _project_points(calib, corners)
        xs = uv[:, 0]
        ys = uv[:, 1]
        # Keep only front corners
        front = corners[:, 2] > 0.5
        if not np.any(front):
            continue
        x1 = int(np.clip(xs[front].min(), 0, width - 1))
        y1 = int(np.clip(ys[front].min(), 0, height - 1))
        x2 = int(np.clip(xs[front].max(), 0, width - 1))
        y2 = int(np.clip(ys[front].max(), 0, height - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        color = color_map.get(obj["type"], (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
        # store 2D bbox for label file
        obj["bbox2d"] = (float(x1), float(y1), float(x2), float(y2))
    return img


def _write_label(path: Path, objects: List[dict]) -> None:
    lines = []
    for obj in objects:
        if "bbox2d" not in obj:
            continue
        x1, y1, x2, y2 = obj["bbox2d"]
        h, w, l = obj["size"]
        cx, cy, cz = obj["center"]
        # KITTI format
        lines.append(
            f"{obj['type']} 0.0 0 0.0 {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"{h:.2f} {w:.2f} {l:.2f} {cx:.2f} {cy:.2f} {cz:.2f} {obj['yaw']:.2f}"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def generate_demo_sequence(
    out_root: str | Path,
    *,
    num_frames: int = 5,
    image_width: int = 1242,
    image_height: int = 375,
    num_lidar_points: int = 20000,
    seed: int = 42,
) -> Path:
    """
    Create a mini KITTI-style dataset under out_root with images, velodyne,
    labels, and calib so the full pipeline can run without a real download.
    """
    out_root = Path(out_root)
    img_dir = out_root / "image_2"
    lidar_dir = out_root / "velodyne"
    label_dir = out_root / "label_2"
    for d in (img_dir, lidar_dir, label_dir):
        d.mkdir(parents=True, exist_ok=True)

    calib = default_demo_calib(image_width, image_height)
    save_calib(calib, out_root / "calib.txt")

    rng = np.random.default_rng(seed)

    # Object templates that move slightly across frames
    templates = [
        {"type": "Car", "center0": np.array([2.0, 1.5, 12.0]), "size": (1.5, 1.7, 4.2), "yaw": 0.05, "du": 0.15},
        {"type": "Car", "center0": np.array([-3.5, 1.55, 22.0]), "size": (1.5, 1.8, 4.5), "yaw": -0.1, "du": -0.1},
        {"type": "Pedestrian", "center0": np.array([4.5, 1.6, 10.0]), "size": (1.7, 0.6, 0.7), "yaw": 1.5, "du": 0.05},
        {"type": "Truck", "center0": np.array([-1.0, 1.2, 35.0]), "size": (3.0, 2.4, 8.0), "yaw": 0.0, "du": 0.2},
    ]

    for fi in range(num_frames):
        frame_id = f"{fi:06d}"
        objects = []
        for t in templates:
            center = t["center0"].copy()
            center[0] += t["du"] * fi
            center[2] += 0.3 * fi  # slowly move away
            objects.append(
                {
                    "type": t["type"],
                    "center": center,
                    "size": t["size"],
                    "yaw": t["yaw"],
                }
            )

        image = _draw_scene_image(image_width, image_height, objects, calib)
        # Soft noise so YOLO may still struggle; add textured blobs that look more car-like
        # Re-draw with slight blur edges
        image = cv2.GaussianBlur(image, (3, 3), 0)
        cv2.imwrite(str(img_dir / f"{frame_id}.png"), image)
        _write_label(label_dir / f"{frame_id}.txt", objects)

        # Background LiDAR: ground plane + random clutter in camera, then to velo
        n_bg = num_lidar_points
        # Ground points in camera: y≈1.7 (camera height), z forward, x lateral
        n_ground = n_bg // 2
        gx = rng.uniform(-20, 20, n_ground)
        gz = rng.uniform(2, 60, n_ground)
        gy = np.full(n_ground, 1.65) + rng.normal(0, 0.02, n_ground)
        ground_cam = np.stack([gx, gy, gz], axis=1)

        n_clutter = n_bg - n_ground
        cx = rng.uniform(-15, 15, n_clutter)
        cy = rng.uniform(-2, 2, n_clutter)
        cz = rng.uniform(3, 55, n_clutter)
        clutter_cam = np.stack([cx, cy, cz], axis=1)

        obj_pts = []
        for obj in objects:
            n_obj = 800 if obj["type"] != "Pedestrian" else 200
            obj_pts.append(
                _sample_box_points_cam(obj["center"], obj["size"], obj["yaw"], n_obj, rng)
            )
        all_cam = np.vstack([ground_cam, clutter_cam] + obj_pts)
        all_velo = _cam_to_velo(calib, all_cam)
        reflectance = rng.uniform(0, 1, size=(all_velo.shape[0], 1)).astype(np.float32)
        cloud = np.hstack([all_velo.astype(np.float32), reflectance])
        cloud.tofile(str(lidar_dir / f"{frame_id}.bin"))

    return out_root
