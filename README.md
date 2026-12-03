# KITTI LiDAR + Vision Sensor Fusion

Python project that replicates **sensor synergy of LiDAR and camera** for obstacle mapping and depth estimation on KITTI-style data (from *Replicate Work detailed Plan.pdf*).

## What it does

1. **Calibration** — load KITTI `calib.txt`, Velodyne → camera → image projection  
2. **Detection** — YOLOv8 (ultralytics) 2D boxes, or ground-truth boxes for depth-only accuracy  
3. **Fusion** — collect LiDAR points inside each box → robust depth (median Z)  
4. **Visualization** — depth-colored LiDAR overlay + labeled boxes  
5. **Accuracy** — match to KITTI labels (IoU), report MAE / RMSE / relative error  

## Quick start

```powershell
cd "C:\AV\autonomous _vehicle"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Generate synthetic KITTI-like data + run full system + accuracy
python main.py run --mode gt --demo
```

Outputs:

- `outputs/overlays/*_fused.jpg` — fused visualization  
- `outputs/metrics.json` — depth / detection accuracy  
- `outputs/depth_scatter.png`, `outputs/metrics_bars.png`  

## Commands

| Command | Purpose |
|--------|---------|
| `python main.py prepare-demo` | Create `data/kitti/demo/` |
| `python main.py run --mode gt --demo` | Full pipeline (GT boxes → depth accuracy) |
| `python main.py run --mode auto --demo` | YOLO, fall back to GT if no detections |
| `python main.py run --mode yolo --data <path>` | YOLO on real KITTI images |
| `python main.py metrics` | Print last `metrics.json` |
| `python scripts/download_kitti_hint.py` | Where to put real KITTI data |
| `python tests/test_calibration_fusion.py` | Unit check for projection/fusion |

## Detection modes

- **`gt`** — uses label boxes; best for checking **depth fusion accuracy** (works on synthetic demo)  
- **`yolo`** — ultralytics YOLO only (needs real camera images)  
- **`auto`** — YOLO first; if empty, uses GT boxes  

## Real KITTI data

Place object-detection split under `data/kitti/training/` (`image_2`, `velodyne`, `label_2`, `calib`), then:

```powershell
python main.py run --mode yolo --data "data/kitti/training"
```

Update `config.yaml` (`data.sequence`, thresholds, YOLO weights) as needed.

## Project layout

```
main.py                 # CLI entry
config.yaml             # paths + fusion/eval settings
src/
  calibration.py        # transforms
  dataset.py            # KITTI loader
  detection.py          # YOLO wrapper
  fusion.py             # LiDAR↔box depth
  evaluation.py         # accuracy vs GT
  visualization.py      # overlays + plots
  demo_data.py          # synthetic sequence
  pipeline.py           # end-to-end
```

## Accuracy metrics

- **mae_m / rmse_m / median_abs_err_m** — depth error vs KITTI `location.z`  
- **mean_rel_err** — mean \|pred−gt\| / gt  
- **detection_precision / recall** — 2D IoU-matched boxes with depth  
