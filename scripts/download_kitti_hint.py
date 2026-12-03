#!/usr/bin/env python3
"""Print instructions / optional helper paths for placing real KITTI data."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "kitti" / "training"

GUIDE = f"""
KITTI Object Detection dataset layout expected by this project
==============================================================

1) Create / download into:
   {TARGET}

2) Required folders (object detection benchmark):
   {TARGET}/image_2/     # left color images  (e.g. 000000.png)
   {TARGET}/velodyne/    # LiDAR .bin scans   (e.g. 000000.bin)
   {TARGET}/label_2/     # ground-truth labels
   {TARGET}/calib/       # per-frame calib    (e.g. 000000.txt)
   OR a single calib.txt in the sequence root

Official downloads (registration required):
  http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d

3) Point config.yaml at your sequence:
   data:
     root: data/kitti
     sequence: training

4) Run with YOLO on real images:
   python main.py run --mode yolo --data "{TARGET}"

For a quick local check without downloading ~GB of data:
   python main.py run --mode gt --demo
"""


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    print(GUIDE)


if __name__ == "__main__":
    main()
