#!/usr/bin/env python3
"""
KITTI LiDAR + Camera sensor fusion — build, run, and check accuracy.

Examples
--------
  # Generate demo data + run full system (GT boxes for depth accuracy)
  python main.py run --mode gt

  # Run with YOLO detections (needs real/camera-like images; auto falls back to GT)
  python main.py run --mode auto

  # Only generate demo KITTI-like data
  python main.py prepare-demo

  # Evaluate / print last metrics
  python main.py metrics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (
    SensorFusionPipeline,
    build_sequence,
    ensure_demo_data,
    load_config,
)


def cmd_prepare_demo(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.force:
        import shutil

        target = Path(config["data"]["root"]) / config["data"]["sequence"]
        if target.exists():
            shutil.rmtree(target)
    root = ensure_demo_data(config)
    print(f"OK: demo sequence at {root}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.weights:
        config["model"]["weights"] = args.weights
    if args.show:
        config.setdefault("output", {})["show_plots"] = True

    data_root = ensure_demo_data(config) if args.demo or args.mode in ("gt", "auto") else None
    if args.data:
        data_root = Path(args.data)
    elif data_root is None:
        data_root = Path(config["data"]["root"]) / config["data"]["sequence"]
        if not (data_root / config["data"].get("image_subdir", "image_2")).exists():
            print(f"Data not found at {data_root}. Use --demo or: python main.py prepare-demo")
            return 1

    sequence = build_sequence(config, data_root=data_root)
    out_dir = Path(args.output) if args.output else Path(config["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    mode = args.mode
    print(f"Frames: {len(sequence)} | detection mode: {mode} | output: {out_dir}")
    pipeline = SensorFusionPipeline(config, detection_mode=mode)
    summary = pipeline.run(sequence, out_dir, max_frames=args.max_frames)

    metrics = summary["metrics"]
    print("\n=== Accuracy summary ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}" if v == v else f"  {k}: n/a")
        else:
            print(f"  {k}: {v}")
    print(f"\nOverlays: {out_dir / 'overlays'}")
    print(f"Metrics:  {out_dir / 'metrics.json'}")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(f"No metrics file at {path}. Run: python main.py run --mode gt")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(data.get("metrics", data), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LiDAR + vision sensor fusion on KITTI (obstacle mapping & depth)"
    )
    p.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-demo", help="Create synthetic KITTI-like demo data")
    prep.add_argument("--force", action="store_true", help="Regenerate even if present")
    prep.set_defaults(func=cmd_prepare_demo)

    run = sub.add_parser("run", help="Run full fusion pipeline and compute accuracy")
    run.add_argument(
        "--mode",
        choices=["yolo", "gt", "auto"],
        default="gt",
        help="yolo=detector only; gt=ground-truth boxes (depth fusion accuracy); "
        "auto=YOLO then fall back to GT if empty",
    )
    run.add_argument("--demo", action="store_true", help="Ensure demo data exists then run")
    run.add_argument("--data", type=str, default=None, help="Override sequence root path")
    run.add_argument("--output", type=str, default=None, help="Output directory")
    run.add_argument("--max-frames", type=int, default=None, help="Limit frames processed")
    run.add_argument("--weights", type=str, default=None, help="YOLO weights path/name")
    run.add_argument("--show", action="store_true", help="Show matplotlib plots")
    run.set_defaults(func=cmd_run)

    met = sub.add_parser("metrics", help="Print metrics.json")
    met.add_argument(
        "--path",
        default=str(ROOT / "outputs" / "metrics.json"),
        help="Path to metrics.json",
    )
    met.set_defaults(func=cmd_metrics)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
