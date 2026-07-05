# An Active-Perception Multi-Sensor Visual-Inertial Odometry Framework for UUV Terminal Docking

This repository contains the official implementation of the paper: **"An Active-Perception Multi-Sensor Visual-Inertial Odometry Framework for UUV Terminal Docking"** (Accepted by **Measurement**)[cite: 1].

---

## 💡 Highlights

* **Active-Perception Mechanism:** Automatically identifies underwater luminance levels to dynamically and adaptively adjust image processing strategies at a low computational cost[cite: 1].
* **Topological Feature Matching (LAM-Net):** Powered by a lightweight residual network, ensuring precise light-source ID identification even under severe perspective distortions or tilted viewing angles[cite: 1].
* **Tightly-Coupled Multi-Sensor Fusion (FGO):** Integrates vision with an IMU, a DVL, and a pressure depth sensor to maintain accurate state estimation during visual degradation or partial occlusions[cite: 1].
* **Edge-Side Deployment:** Demonstrates a low computational footprint, making it highly suitable for stable, real-time operation on resource-constrained embedded platforms (e.g., NVIDIA Jetson series)[cite: 1].

---

## 🏗️ System Architecture

The proposed framework adopts a **"Perception-Inference-Verification-Data Fusion"** architecture, meticulously engineered for resource-constrained underwater unmanned systems:

1. **Luminance-Aware Prior Perception Model:** Utilizes a lightweight CNN backbone to categorize ambient light intensity into four distinct levels (Extremely Dark, Weak Light, Normal Light, Strong Light), establishing a critical physical prior for subsequent stages[cite: 1].
2. **Condition-Driven Adaptive Segmentation Module:** Leverages the captured illumination prior to dynamically drive and adjust parameter thresholds for image segmentation. This bypasses the need for heavy, data-hungry deep learning models, enabling high-quality mask extraction at minimal computational overhead[cite: 1].
3. **Lamp Array Matching Network (LAM-Net):** Constructs an 80-dimensional composite geometric feature vector that holistically encodes global coordinates, distance rankings, pairwise distances, and angular matrices. A deep residual architecture then eliminates topological ambiguity to yield definitive point-to-ID correspondences[cite: 1].
4. **Factor-Graph-Based Sliding Window Optimization Backend:** Maintains a fixed-size sliding window to jointly minimize the collective weighted residuals of visual reprojections, IMU pre-integration, absolute depth, and DVL velocities, strictly guaranteeing long-term geometric consistency[cite: 1].

---

## 📊 Key Results

* **Centimeter-Level Accuracy:** Physical simulation experiments yield a high-precision absolute pose error (APE RMSE) of just **7.03 cm**[cite: 1].
* **Exceptional Occlusion Robustness:** Even during severe landmark bursts where 1 to 4 light sources are blocked consecutively, the system maintains continuous, non-divergent tracking.
* **Real-World Validation:** Successfully verified in physical water pool trials using our custom-developed 6-DoF UUV platform, smoothly handling fluctuating underwater light conditions.

---

## 🛠️ Getting Started

> 🔔 **Note:** The codebase is currently being cleaned up and prepared for open-source release. It will be rolled out in stages very soon. Stay tuned!

### Prerequisites
* Ubuntu 20.04 / 22.04
* ROS Noetic
* Python 3.9+ & PyTorch

---

## ✍️ Citation

If you find this work helpful for your research, please consider citing our paper:

```bibtex
@article{wang2026active,
  title={An Active-Perception Multi-Sensor Visual-Inertial Odometry Framework for UUV Terminal Docking},
  author={Wang, Jiongming and Zhang, Zimo and Wang, Zixuan and Shi, Yefan and Zhang, Wei},
  journal={Measurement},
  year={2026}
}
