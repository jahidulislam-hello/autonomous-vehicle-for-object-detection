"""KITTI-style dataset loader (images, LiDAR .bin, labels, calibration)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .calibration import KITTICalibration, load_kitti_calib


@dataclass
class FrameData:
    frame_id: str
    image: np.ndarray          # BGR uint8 HxWx3
    points: np.ndarray         # Nx4 float32 (x,y,z,reflectance)
    calib: KITTICalibration
    labels: Optional[List["KITTILabel"]] = None
    image_path: Optional[Path] = None
    lidar_path: Optional[Path] = None


@dataclass
class KITTILabel:
    type: str
    truncated: float
    occluded: int
    alpha: float
    bbox: Tuple[float, float, float, float]  # x1,y1,x2,y2
    dimensions: Tuple[float, float, float]   # h,w,l
    location: Tuple[float, float, float]     # x,y,z camera
    rotation_y: float

    @property
    def depth(self) -> float:
        return float(self.location[2])


def load_velodyne_bin(path: str | Path) -> np.ndarray:
    """Load KITTI Velodyne binary scan -> Nx4 float32."""
    path = Path(path)
    pts = np.fromfile(str(path), dtype=np.float32)
    if pts.size % 4 != 0:
        raise ValueError(f"Unexpected Velodyne file size: {path}")
    return pts.reshape(-1, 4)


def parse_label_file(path: str | Path) -> List[KITTILabel]:
    """Parse KITTI object label_2 file."""
    path = Path(path)
    labels: List[KITTILabel] = []
    if not path.exists():
        return labels
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            labels.append(
                KITTILabel(
                    type=parts[0],
                    truncated=float(parts[1]),
                    occluded=int(parts[2]),
                    alpha=float(parts[3]),
                    bbox=(float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])),
                    dimensions=(float(parts[8]), float(parts[9]), float(parts[10])),
                    location=(float(parts[11]), float(parts[12]), float(parts[13])),
                    rotation_y=float(parts[14]),
                )
            )
    return labels


class KITTISequence:
    """
    Expects layout:
      root/
        image_2/000000.png
        velodyne/000000.bin
        label_2/000000.txt   (optional)
        calib.txt            (shared) OR calib/000000.txt
    """

    def __init__(
        self,
        root: str | Path,
        image_subdir: str = "image_2",
        lidar_subdir: str = "velodyne",
        label_subdir: str = "label_2",
        calib_file: str = "calib.txt",
    ):
        self.root = Path(root)
        self.image_dir = self.root / image_subdir
        self.lidar_dir = self.root / lidar_subdir
        self.label_dir = self.root / label_subdir
        self.calib_path = self.root / calib_file
        self.calib_dir = self.root / "calib"

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory missing: {self.image_dir}")
        if not self.lidar_dir.exists():
            raise FileNotFoundError(f"LiDAR directory missing: {self.lidar_dir}")

        exts = {".png", ".jpg", ".jpeg"}
        self.frame_ids = sorted(
            p.stem for p in self.image_dir.iterdir() if p.suffix.lower() in exts
        )
        if not self.frame_ids:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

        self._shared_calib: Optional[KITTICalibration] = None
        if self.calib_path.exists():
            self._shared_calib = load_kitti_calib(self.calib_path)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _calib_for(self, frame_id: str) -> KITTICalibration:
        per_frame = self.calib_dir / f"{frame_id}.txt"
        if per_frame.exists():
            return load_kitti_calib(per_frame)
        if self._shared_calib is not None:
            return self._shared_calib
        raise FileNotFoundError(
            f"No calibration for frame {frame_id}. Expected {self.calib_path} or {per_frame}"
        )

    def get(self, index: int) -> FrameData:
        frame_id = self.frame_ids[index]
        # resolve image path
        image_path = None
        for ext in (".png", ".jpg", ".jpeg"):
            candidate = self.image_dir / f"{frame_id}{ext}"
            if candidate.exists():
                image_path = candidate
                break
        if image_path is None:
            raise FileNotFoundError(f"Image for frame {frame_id} not found")

        lidar_path = self.lidar_dir / f"{frame_id}.bin"
        if not lidar_path.exists():
            raise FileNotFoundError(f"LiDAR scan missing: {lidar_path}")

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        labels = parse_label_file(self.label_dir / f"{frame_id}.txt")
        return FrameData(
            frame_id=frame_id,
            image=image,
            points=load_velodyne_bin(lidar_path),
            calib=self._calib_for(frame_id),
            labels=labels or None,
            image_path=image_path,
            lidar_path=lidar_path,
        )

    def __iter__(self) -> Iterator[FrameData]:
        for i in range(len(self)):
            yield self.get(i)

    def __getitem__(self, index: int) -> FrameData:
        return self.get(index)
