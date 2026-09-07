#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tight-coupling entry: synchronized image + IMU + depth from a ROS bag,
ORB-SLAM3-style initialization, and sliding-window joint optimization.

Default topics (see fusion/config.py):
  /D435i_camera/color/image_raw, /example_auv/imu, /example_auv/depth
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from Segmentationmod2vice_bag_fast import Segmentation_vice
from paixu_jiesuan_vice_bag import px_pnp_vice
import brightness_inference

from fusion import (
    read_synced_from_bag_with_depth,
    FusionBackend,
    BodyState,
)
from fusion.config import (
    IMAGE_TOPIC, IMU_TOPIC, DEPTH_TOPIC, DVL_TOPIC,
    DEPTH_SYNC_MAX_DT, DVL_SYNC_MAX_DT,
    K, OBJ_POINTS_WORLD, NUM_LAMPS,
    USE_CAMERA_IMU_EXTRINSIC, R_B_C, T_B_C, P_WB_UNIT_MM,
    IMU_IN_CAMERA_FRAME,
)

REPROJ_MAX_PIX = 5.0
REPROJ_SCALE_RATIO = 0.01


def reprojection_filter(
    state: BodyState,
    img_points: np.ndarray,
    K: np.ndarray,
    obj_points_world: np.ndarray,
    max_pix: float = REPROJ_MAX_PIX,
    scale_ratio: float = REPROJ_SCALE_RATIO,
    R_b_c=None,
    t_b_c_mm=None,
) -> tuple:
    """
    Reproject the lamp-array 3D points with the current body pose (and optional
    camera-IMU extrinsics) and compare against image observations.
    Returns (max_distance, max_pairwise_image_distance, is_bad).
    """
    n = min(len(obj_points_world), len(img_points))
    if n == 0:
        return 0.0, 0.0, False
    R_wb = state.R_wb()
    p_wb = state.p_wb
    point_pro = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        P_w = obj_points_world[i]
        if R_b_c is None or t_b_c_mm is None:
            P_c = R_wb.T @ (P_w - p_wb)
        else:
            R_bw = R_wb.T
            p_wc = p_wb + R_bw @ t_b_c_mm
            P_c = R_b_c.T @ R_wb.T @ (P_w - p_wc)
        if P_c[2] <= 1e-6:
            return float("inf"), 0.0, True
        point_pro[i, 0] = K[0, 0] * P_c[0] / P_c[2] + K[0, 2]
        point_pro[i, 1] = K[1, 1] * P_c[1] / P_c[2] + K[1, 2]
    img_pts = np.asarray(img_points[:n], dtype=np.float64).reshape(n, 2)
    distances = np.sqrt(np.sum((point_pro - img_pts) ** 2, axis=1))
    max_distance = float(np.max(distances))
    max_distance_real = 0.0
    for i in range(len(img_pts)):
        for j in range(i + 1, len(img_pts)):
            d = np.sqrt(np.sum((img_pts[i] - img_pts[j]) ** 2))
            max_distance_real = max(max_distance_real, d)
    is_bad = max_distance >= max_pix and (max_distance >= scale_ratio * max_distance_real)
    return max_distance, max_distance_real, is_bad


def parse_args():
    parser = argparse.ArgumentParser(
        description="Active-perception multi-sensor VIO for UUV terminal docking."
    )
    parser.add_argument(
        "--bag",
        type=str,
        required=True,
        help="Path to the input ROS bag.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="stamped_traj_estimate_tight_coupling.txt",
        help="TUM-format trajectory output (timestamp tx ty tz qx qy qz qw).",
    )
    parser.add_argument(
        "--runtime",
        type=str,
        default="run_time_cost_tight_coupling.txt",
        help="Per-frame runtime log (timestamp duration_s).",
    )
    parser.add_argument("--use-imu", action="store_true", help="Enable IMU factors.")
    parser.add_argument("--use-depth", action="store_true", help="Enable pressure-depth factors.")
    parser.add_argument("--use-dvl", action="store_true", help="Enable DVL velocity factors.")
    parser.add_argument(
        "--reproj-filter",
        action="store_true",
        help="Drop poses whose max reprojection error exceeds the threshold.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable the OpenCV preview window.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    bag_path = args.bag
    output_txt = args.output
    runtime_txt = args.runtime
    use_imu = args.use_imu
    use_depth = args.use_depth
    use_dvl = args.use_dvl
    use_reprojection_filter = args.reproj_filter
    show_display = not args.no_display

    if not os.path.isfile(bag_path):
        raise FileNotFoundError("ROS bag not found: {}".format(bag_path))

    brightness_inference.load_model()
    print("Bag: {}".format(bag_path))
    print("Image: {}, IMU: {}, Depth: {}, DVL: {}".format(
        IMAGE_TOPIC, IMU_TOPIC, DEPTH_TOPIC, DVL_TOPIC
    ))
    print("Trajectory: {}, IMU: {}, depth: {}, DVL: {}".format(
        output_txt, use_imu, use_depth, use_dvl
    ))
    print("Reprojection filter: {}".format("on" if use_reprojection_filter else "off"))

    rvec_guess = tvec_guess = None
    backend = FusionBackend(use_imu=use_imu, use_depth=use_depth, use_dvl=use_dvl)

    try:
        with open(output_txt, "w") as f_traj, open(runtime_txt, "w") as f_time:
            for synced in read_synced_from_bag_with_depth(
                bag_path,
                image_topic=IMAGE_TOPIC,
                imu_topic=IMU_TOPIC if use_imu else None,
                depth_topic=DEPTH_TOPIC if use_depth else None,
                dvl_topic=DVL_TOPIC if use_dvl else None,
                depth_time_tol=DEPTH_SYNC_MAX_DT,
                dvl_time_tol=DVL_SYNC_MAX_DT,
                imu_rotation_cam_to_body=R_B_C if (use_imu and IMU_IN_CAMERA_FRAME) else None,
            ):
                frame = synced.image
                ts = synced.timestamp
                start_time = time.perf_counter()

                t0 = time.perf_counter()
                imgPoints, img_segmentation, t_zhufu, t_fuquan = Segmentation_vice(frame)
                t_seg = time.perf_counter() - t0
                t1 = time.perf_counter()
                result_pnp, rvec, tvec, b_vio_ok = px_pnp_vice(
                    imgPoints, img_segmentation, t_zhufu, t_fuquan, rvec_guess, tvec_guess
                )
                t_pnp = time.perf_counter() - t1
                rvec_guess = rvec
                tvec_guess = tvec

                img_points_for_fusion = None
                if b_vio_ok and imgPoints is not None and len(imgPoints) >= 8:
                    img_points_for_fusion = np.array(imgPoints[:8], dtype=np.float64)

                t2 = time.perf_counter()
                if b_vio_ok and rvec is not None and tvec is not None:
                    state = backend.update(
                        timestamp=ts,
                        rvec=rvec,
                        tvec=tvec,
                        imu_since_prev=synced.imu_since_prev if use_imu else [],
                        img_points=img_points_for_fusion,
                        depth_value=synced.depth_value if use_depth else None,
                        dvl_velocity_body=synced.dvl_velocity_body if use_dvl else None,
                    )
                    do_write = True
                    if (
                        use_reprojection_filter
                        and img_points_for_fusion is not None
                        and len(img_points_for_fusion) >= NUM_LAMPS
                    ):
                        r_b_c = R_B_C if USE_CAMERA_IMU_EXTRINSIC else None
                        t_b_c_mm = (T_B_C * 1000.0) if (USE_CAMERA_IMU_EXTRINSIC and P_WB_UNIT_MM) else None
                        max_dist, max_real, is_bad = reprojection_filter(
                            state, img_points_for_fusion, K, OBJ_POINTS_WORLD,
                            max_pix=REPROJ_MAX_PIX, scale_ratio=REPROJ_SCALE_RATIO,
                            R_b_c=r_b_c, t_b_c_mm=t_b_c_mm,
                        )
                        if is_bad:
                            do_write = False
                            print(
                                "[reproj-filter] drop ts={:.3f} max={:.2f}px scale={:.1f}".format(
                                    ts, max_dist, max_real
                                )
                            )
                    if do_write:
                        tx, ty, tz = state.p_wb
                        quat = state.q_wb
                        f_traj.write(
                            "{:.6f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f}\n".format(
                                ts, tx, ty, tz, quat[0], quat[1], quat[2], quat[3]
                            )
                        )
                else:
                    state = backend.get_state()
                    if state is not None:
                        tx, ty, tz = state.p_wb
                        quat = state.q_wb
                        f_traj.write(
                            "{:.6f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f}\n".format(
                                ts, tx, ty, tz, quat[0], quat[1], quat[2], quat[3]
                            )
                        )
                t_backend = time.perf_counter() - t2

                duration = time.perf_counter() - start_time
                f_time.write("{:.6f} {:.6f}\n".format(ts, duration))
                if duration > 0.08:
                    print(
                        "[timing] ts={:.3f} total={:.0f}ms seg={:.0f}ms pnp={:.0f}ms backend={:.0f}ms".format(
                            ts, duration * 1000, t_seg * 1000, t_pnp * 1000, t_backend * 1000
                        )
                    )

                if show_display:
                    display_info = "VIO OK | Time: {:.4f}s".format(duration) if b_vio_ok else "VIO LOST"
                    cv2.putText(
                        frame, display_info, (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if b_vio_ok else (0, 0, 255), 2,
                    )
                    init_status = (
                        "IMU init OK" if backend.is_initialized()
                        else ("IMU init ..." if use_imu else "No IMU")
                    )
                    cv2.putText(
                        frame, init_status, (40, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if backend.is_initialized() else (0, 165, 255), 2,
                    )
                    cv2.imshow("Tight coupling", frame)
                    if cv2.waitKey(1) == 27:
                        break
    except Exception as e:
        print("Runtime error: {}".format(e))
        import traceback
        traceback.print_exc()
    finally:
        if show_display:
            cv2.destroyAllWindows()
        print("---------------------------------------")
        print("Trajectory: {}".format(os.path.abspath(output_txt)))
        print("Runtime log: {}".format(os.path.abspath(runtime_txt)))


if __name__ == "__main__":
    main()
