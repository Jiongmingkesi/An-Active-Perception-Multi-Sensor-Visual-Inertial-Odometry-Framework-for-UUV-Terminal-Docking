# -*- coding: utf-8 -*-
"""
ORB-SLAM3 风格视觉-惯性初始化：短序列视觉位姿 + IMU → 陀螺 bias、灯阵系重力 g、各帧速度。
灯阵尺度已知，无需估计尺度。重力在灯阵系下由数据估计，无需 config 手填。
"""
import numpy as np
from scipy.spatial.transform import Rotation as R_tool
from typing import List, Tuple, Optional
from .state import BodyState
from .imu_preintegration import IMUPreintegrator
from .config import G_WORLD, INIT_MIN_FRAMES, INIT_MAX_DT, USE_CAMERA_IMU_EXTRINSIC, R_B_C, T_B_C


def _log_so3(R: np.ndarray) -> np.ndarray:
    return R_tool.from_matrix(R).as_rotvec()


def run_initialization(
    frame_data: List[dict],
    g_w: Optional[np.ndarray] = None,
) -> Tuple[Optional[BodyState], Optional[BodyState], Optional[np.ndarray], Optional[np.ndarray], bool, Optional[np.ndarray]]:
    """
    frame_data: 每项 { 'timestamp', 'rvec', 'tvec', 'imu_since_prev' }。
    返回: (首帧状态 state0, 末帧状态 state_last, b_a, b_g, success, g_est)。
    g_est 为灯阵系下估计的重力向量 (3,)，成功时由数据估计，供后端预积分使用。
    """
    if g_w is None:
        g_w = G_WORLD
    n = len(frame_data)
    if n < INIT_MIN_FRAMES:
        return None, None, None, None, False, None
    if frame_data[-1]["timestamp"] - frame_data[0]["timestamp"] > INIT_MAX_DT:
        return None, None, None, None, False, None

    r_b_c = R_B_C if USE_CAMERA_IMU_EXTRINSIC else None
    t_b_c = T_B_C if USE_CAMERA_IMU_EXTRINSIC else None
    # 预积分不依赖 g，仅用占位即可；b_g 估计也不依赖 g
    preint = IMUPreintegrator(g_w=g_w)
    states = [
        BodyState.from_pnp_rvec_tvec(d["timestamp"], d["rvec"], d["tvec"], R_b_c=r_b_c, t_b_c=t_b_c)
        for d in frame_data
    ]

    # 1) 估计 b_g：旋转残差迭代（与 g 无关）
    b_g_est = np.zeros(3)
    for _ in range(5):
        A_bg, b_bg = [], []
        for i in range(n - 1):
            j = i + 1
            R_vis = states[i].R_wb().T @ states[j].R_wb()
            res = preint.integrate(frame_data[i]["imu_since_prev"], np.zeros(3), b_g_est)
            R_preint = R_tool.from_quat(res.delta_q).as_matrix()
            r_rot = _log_so3(R_vis.T @ R_preint)
            b_bg.append(r_rot)
            A_bg.append(np.eye(3))
        A_bg = np.vstack(A_bg)
        b_bg = np.concatenate(b_bg)
        db_g = np.linalg.lstsq(A_bg, b_bg, rcond=None)[0]
        b_g_est = b_g_est + db_g
        b_g_est = np.clip(b_g_est, -0.05, 0.05)
        if np.linalg.norm(db_g) < 1e-6:
            break

    # 2) 联合估计灯阵系重力 g 与各帧速度 v（v_0=0），线性方程组 A x = b，x = [g; v_1; ...; v_{n-1}]
    # 位置: 0.5*dt^2*g + dt*v_i = p_j - p_i - R_i@delta_p；速度: -dt*g - v_i + v_j = R_i@delta_v
    ndim = 3 * n  # 3 (g) + 3*(n-1) (v_1..v_{n-1})
    A_list, b_list = [], []
    for i in range(n - 1):
        j = i + 1
        res = preint.integrate(frame_data[i]["imu_since_prev"], np.zeros(3), b_g_est)
        R_i = states[i].R_wb()
        dt = max(res.dt, 1e-6)
        rhs_p = (states[j].p_wb - states[i].p_wb - R_i @ res.delta_p).ravel()
        rhs_v = (R_i @ res.delta_v).ravel()
        # 位置行: 0.5*dt^2*g + dt*v_i = rhs_p
        row_p = np.zeros((3, ndim))
        row_p[:, 0:3] = 0.5 * dt * dt * np.eye(3)
        if i >= 1:
            row_p[:, 3 + 3 * (i - 1) : 3 + 3 * i] = dt * np.eye(3)
        A_list.append(row_p)
        b_list.append(rhs_p)
        # 速度行: -dt*g - v_i + v_j = rhs_v
        row_v = np.zeros((3, ndim))
        row_v[:, 0:3] = -dt * np.eye(3)
        if i >= 1:
            row_v[:, 3 + 3 * (i - 1) : 3 + 3 * i] = -np.eye(3)
        row_v[:, 3 + 3 * (j - 1) : 3 + 3 * j] = np.eye(3)
        A_list.append(row_v)
        b_list.append(rhs_v)
    A = np.vstack(A_list)
    b = np.concatenate(b_list)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    g_est = np.asarray(x[0:3], dtype=np.float64)
    g_norm = np.linalg.norm(g_est)
    if g_norm > 1e-6:
        g_est = (g_est / g_norm) * 9.81
    v_all = np.zeros((n, 3), dtype=np.float64)
    for k in range(1, n):
        v_all[k] = x[3 + 3 * (k - 1) : 3 + 3 * k]

    b_a_est = np.zeros(3)
    state0 = BodyState(
        timestamp=states[0].timestamp,
        p_wb=states[0].p_wb,
        v_w=v_all[0],
        q_wb=states[0].q_wb,
        b_a=b_a_est,
        b_g=b_g_est,
    )
    state_last = BodyState(
        timestamp=states[-1].timestamp,
        p_wb=states[-1].p_wb,
        v_w=v_all[-1],
        q_wb=states[-1].q_wb,
        b_a=b_a_est,
        b_g=b_g_est,
    )
    return state0, state_last, b_a_est, b_g_est, True, g_est
