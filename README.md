# An Active-Perception Multi-Sensor Visual-Inertial Odometry Framework for UUV Terminal Docking

Official implementation of **"An Active-Perception Multi-Sensor Visual-Inertial Odometry Framework for UUV Terminal Docking"** (accepted by **Measurement**).

This repository provides a complete perception-to-state-estimation pipeline for UUV terminal docking against an artificial lamp array: luminance-aware segmentation, topological lamp-ID matching (LAM-Net), PnP, and a tightly coupled sliding-window backend that can fuse vision with IMU, pressure depth, and DVL.

---

## Highlights

- **Active perception:** a lightweight CNN classifies underwater luminance into four levels and adapts segmentation thresholds at low cost.
- **Topological matching (LAM-Net):** an 80-D geometric feature (coordinates, distance ranks, pairwise distances, and angles) plus a residual network recovers lamp IDs under strong perspective distortion.
- **Tightly coupled multi-sensor fusion:** factor-graph / sliding-window optimization jointly uses visual reprojection, IMU preintegration (optional), pressure depth (optional), and DVL velocity (optional).
- **Edge-side friendly:** designed for real-time operation on resource-constrained platforms (e.g. NVIDIA Jetson). The backend uses SciPy `least_squares` and does **not** require GTSAM.

---

## System Architecture

The framework follows a **Perception – Inference – Verification – Fusion** pipeline:

1. **Luminance-aware prior:** a compact CNN maps the current frame to one of four illumination classes (extremely dark / weak / normal / strong).
2. **Condition-driven segmentation:** class-dependent thresholds extract circular lamp blobs without a heavy instance-segmentation network.
3. **LAM-Net matching:** unordered detections are assigned to the eight known lamp IDs.
4. **Sliding-window backend:** a fixed-size window minimizes weighted residuals of visual reprojection and (when enabled) IMU, depth, and DVL.

---

## Key Results

- **Centimeter-level accuracy:** physical simulation experiments report an APE RMSE of **7.03 cm**.
- **Occlusion robustness:** tracking remains continuous when 1–4 lamps are blocked in bursts.
- **Pool trials:** validated on a custom 6-DoF UUV under fluctuating underwater lighting.

---

## Repository Layout

```
.
├── README.md
├── requirements.txt
├── 光学导引1/
│   ├── 1_rosbag_紧耦合.py              # main entry (ROS bag → trajectory)
│   ├── brightness_inference.py         # luminance classifier
│   ├── Segmentationmod2vice_bag_fast.py
│   ├── paixu_jiesuan_vice_bag.py       # LAM-Net + PnP wrapper
│   ├── px_vice_model_bag.py            # LAM-Net inference
│   ├── pnp_vice_bag.py                 # solvePnP + reprojection check
│   ├── utils.py                        # geometry helpers used by LAM-Net / PnP
│   ├── brightness_level_model.pth      # luminance CNN weights
│   ├── 8Lamp_bag_best.pt               # LAM-Net TorchScript weights
│   └── fusion/                         # tightly coupled backend
│       ├── config.py                   # camera, lamp map, topics, noise, window
│       ├── sensor_reader.py            # synchronized bag reader
│       ├── fusion_backend.py
│       ├── sliding_window_optimizer.py
│       ├── imu_preintegration.py
│       ├── initializer.py
│       └── state.py
```

---

## Requirements

- Ubuntu 20.04 with **ROS Noetic** (`rosbag`, `cv_bridge`)
- Python 3.9+ (developed with Python 3.10 and the `Lamp_recongize` conda environment)
- PyTorch, OpenCV, NumPy, SciPy, Pillow

ROS Python packages are provided by the system ROS install, not by `pip`.

---

## Installation

```bash
# 1) ROS Noetic
source /opt/ros/noetic/setup.bash

# 2) Python dependencies (conda or venv recommended)
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA / CPU setup from [https://pytorch.org](https://pytorch.org) if the default wheel is not suitable.

Weights shipped in this repo:

| File | Role |
| --- | --- |
| `光学导引1/brightness_level_model.pth` | 4-class luminance network |
| `光学导引1/8Lamp_bag_best.pt` | LAM-Net (TorchScript) |

---

## Quick Start

Prepare a ROS bag that contains at least the color image topic. IMU / depth / DVL topics are optional and are used only when the corresponding flags are set.

Default topics (edit `光学导引1/fusion/config.py` if yours differ):

| Sensor | Topic |
| --- | --- |
| Color image | `/D435i_camera/color/image_raw` |
| IMU | `/example_auv/imu` |
| Pressure depth | `/example_auv/depth` |
| DVL | `/example_auv/dvl` |

Run from the repository root:

```bash
source /opt/ros/noetic/setup.bash

# Vision-only
python 光学导引1/1_rosbag_紧耦合.py --bag /path/to/your.bag

# Vision + IMU + depth + DVL
python 光学导引1/1_rosbag_紧耦合.py \
  --bag /path/to/your.bag \
  --use-imu --use-depth --use-dvl

# Headless (no OpenCV window)
python 光学导引1/1_rosbag_紧耦合.py --bag /path/to/your.bag --no-display
```

Press `Esc` in the preview window to stop.

### Command-line options

| Argument | Description |
| --- | --- |
| `--bag` | **Required.** Path to the ROS bag |
| `--output` | TUM-format trajectory file (default: `stamped_traj_estimate_tight_coupling.txt`) |
| `--runtime` | Per-frame timing log (default: `run_time_cost_tight_coupling.txt`) |
| `--use-imu` | Enable IMU preintegration / weak prior |
| `--use-depth` | Enable pressure-depth factors |
| `--use-dvl` | Enable DVL velocity factors |
| `--reproj-filter` | Discard poses with large reprojection error |
| `--no-display` | Disable the live preview |

### Output format

Trajectory lines follow the TUM convention:

```
timestamp tx ty tz qx qy qz qw
```

Position is in the **lamp-array frame** (same units as the 3D lamp map in `fusion/config.py`, millimeters by default). Quaternion is `xyzw`.

---

## Calibration and configuration

Edit `光学导引1/fusion/config.py` before running on your own platform:

- **Camera intrinsics** `FX, FY, CX, CY` (must match the values used by PnP / LAM-Net undistortion)
- **Lamp-array 3D map** `OBJ_POINTS_WORLD` (8 points, millimeters)
- **Camera–IMU extrinsics** `T_BC_4x4` (`USE_CAMERA_IMU_EXTRINSIC`)
- **IMU noise**, sliding-window size, and factor weights
- **ROS topic names**

The same intrinsics and lamp map are also used in `pnp_vice_bag.py` and `px_vice_model_bag.py`. Keep them consistent.

---

## Citation

If this work is useful for your research, please cite:

```bibtex
@article{wang2026active,
  title={An Active-Perception Multi-Sensor Visual-Inertial Odometry Framework for UUV Terminal Docking},
  author={Wang, Jiongming and Zhang, Zimo and Wang, Zixuan and Shi, Yefan and Zhang, Wei},
  journal={Measurement},
  year={2026}
}
```

---

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).

You may redistribute and modify it under GPL-3.0. Derivative works that you distribute must also be released under GPL-3.0, and the corresponding source must remain available. There is no warranty. See `LICENSE` for the full terms.
