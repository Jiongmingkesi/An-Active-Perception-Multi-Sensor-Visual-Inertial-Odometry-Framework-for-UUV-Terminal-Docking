# -*- coding: utf-8 -*-
"""
IMU 预积分（类 ORB-SLAM3）：在 body_i 系下积分，得到 delta_p, delta_v, delta_q。
- 状态 (p, v, q) 均在灯阵系（视觉 PnP 解算的坐标系，非 Z 竖直世界系）；IMU 的 omega/acc 在 body 系。
- 约束：p_j = p_i + v_i*dt + 0.5*g*dt^2 + R_i @ delta_p,  v_j = v_i + g*dt + R_i @ delta_v,  q_j = q_i * delta_q.
  其中 R_i = body→灯阵系，g = 灯阵系下重力 G_WORLD（由灯阵安装方向决定，非 (0,0,-9.81) 假定）。
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional
from scipy.spatial.transform import Rotation as R_tool


@dataclass
class PreintegrationResult:
    """body_i 系下的预积分量，用于 IMU 残差。含协方差对角 sqrt（信息矩阵 = C^{-1} 对角）。"""
    delta_p: np.ndarray   # (3,) 位移 m
    delta_v: np.ndarray   # (3,) 速度增量 m/s
    delta_q: np.ndarray   # (4,) 四元数 xyzw，body_j = body_i * delta_q
    dt: float
    jacobian_bias_a: Optional[np.ndarray]
    jacobian_bias_g: Optional[np.ndarray]
    # 9 维残差 (r_p,r_v,r_q) 的对角标准差，用于 r^T C^{-1} r 白化；None 时由调用方用 imu_residual_sigmas(dt) 补
    sigma_p: Optional[float] = None   # m
    sigma_v: Optional[float] = None  # m/s
    sigma_q: Optional[float] = None  # rad


def _so3_from_omega(omega: np.ndarray, dt: float) -> np.ndarray:
    """角速度 * dt 对应 so3 旋转向量"""
    angle = np.linalg.norm(omega) * dt
    if angle < 1e-12:
        return np.zeros(3)
    return omega * dt


def _exp_so3(phi: np.ndarray) -> np.ndarray:
    """so3 向量 -> 旋转矩阵"""
    angle = np.linalg.norm(phi)
    if angle < 1e-12:
        return np.eye(3)
    axis = phi / angle
    return R_tool.from_rotvec(axis * angle).as_matrix()


class IMUPreintegrator:
    """
    在 body_i 系下预积分：不依赖 v_i、g，只依赖 b_a、b_g。
    积分结果满足：R_i^T (p_j - p_i - v_i*dt - 0.5*g*dt^2) = delta_p,
                 R_i^T (v_j - v_i - g*dt) = delta_v,
                 q_j = q_i * delta_q (四元数乘法顺序：q_i 左乘 delta_q).
    """

    def __init__(self, g_w: Optional[np.ndarray] = None):
        from .config import G_WORLD
        self.g_w = np.asarray(g_w if g_w is not None else G_WORLD, dtype=np.float64)

    def integrate(
        self,
        imu_list: list,
        b_a: np.ndarray,
        b_g: np.ndarray,
    ) -> PreintegrationResult:
        """
        imu_list: [(t_k, omega_k, acc_k), ...] 按时间递增。
        b_a, b_g: 帧 i 的 bias。
        返回 body_i 系下的 delta_p, delta_v, delta_q（与 v_i、g 无关，仅由 IMU 与 bias 决定）。
        """
        if not imu_list:
            return PreintegrationResult(
                delta_p=np.zeros(3),
                delta_v=np.zeros(3),
                delta_q=np.array([0.0, 0.0, 0.0, 1.0]),
                dt=0.0,
                jacobian_bias_a=None,
                jacobian_bias_g=None,
                sigma_p=None,
                sigma_v=None,
                sigma_q=None,
            )
        b_a = np.asarray(b_a, dtype=np.float64).reshape(3)
        b_g = np.asarray(b_g, dtype=np.float64).reshape(3)

        # 在 body_i 系下积分
        delta_q = np.array([0.0, 0.0, 0.0, 1.0])
        delta_v = np.zeros(3)
        delta_p = np.zeros(3)
        t0 = imu_list[0][0]

        for k in range(len(imu_list) - 1):
            t1, omega1, acc1 = imu_list[k]
            t2, omega2, acc2 = imu_list[k + 1]
            dt = t2 - t1
            if dt <= 0:
                continue
            omega = (np.asarray(omega1) - b_g).reshape(3)
            acc = (np.asarray(acc1) - b_a).reshape(3)
            dphi = _so3_from_omega(omega, dt)
            dR = _exp_so3(dphi)
            # body_i 到当前 body 的旋转：delta_q 左乘 dR
            R_delta_old = R_tool.from_quat(delta_q).as_matrix()
            R_delta_new = R_delta_old @ dR
            delta_q = R_tool.from_matrix(R_delta_new).as_quat()
            # body_i 系下速度增量：a 在当前 body 系，转到 body_i 系为 R_delta_new^T @ a
            delta_v = delta_v + R_delta_new.T @ acc * dt
            # body_i 系下位移增量
            delta_p = delta_p + delta_v * dt

        total_dt = imu_list[-1][0] - t0
        # 预积分不确定度（对角 C 的 sqrt）：与 ORB-SLAM3 一致，用于信息矩阵 Omega = C^{-1} 白化
        from .config import IMU_NOISE_GYRO, IMU_NOISE_ACC, IMU_FREQUENCY
        dt_safe = max(total_dt, 1e-6)
        sigma_q = float(IMU_NOISE_GYRO * (dt_safe ** 0.5))
        sigma_v = float(IMU_NOISE_ACC * (dt_safe ** 0.5))
        sigma_p = float(IMU_NOISE_ACC * (dt_safe ** 1.5) / (3.0 ** 0.5))
        sigma_q = max(sigma_q, 1e-9)
        sigma_v = max(sigma_v, 1e-9)
        sigma_p = max(sigma_p, 1e-9)
        return PreintegrationResult(
            delta_p=delta_p,
            delta_v=delta_v,
            delta_q=delta_q,
            dt=total_dt,
            jacobian_bias_a=None,
            jacobian_bias_g=None,
            sigma_p=sigma_p,
            sigma_v=sigma_v,
            sigma_q=sigma_q,
        )

    def residual(
        self,
        res: PreintegrationResult,
        p_i: np.ndarray,
        v_i: np.ndarray,
        q_i: np.ndarray,
        p_j: np.ndarray,
        v_j: np.ndarray,
        q_j: np.ndarray,
    ) -> tuple:
        """
        计算 IMU 残差（3+3+3 维）：r_p, r_v, r_q.
        r_p = R_i^T (p_j - p_i - v_i*dt - 0.5*g*dt^2) - delta_p
        r_v = R_i^T (v_j - v_i - g*dt) - delta_v
        r_q = 2 * (delta_q^{-1} * q_i^{-1} * q_j).vec()  (取虚部，即 so3 形式)
        """
        R_i = R_tool.from_quat(q_i).as_matrix()
        dt = res.dt
        r_p = R_i.T @ (p_j - p_i - v_i * dt - 0.5 * self.g_w * dt * dt) - res.delta_p
        r_v = R_i.T @ (v_j - v_i - self.g_w * dt) - res.delta_v
        q_i_inv = R_tool.from_quat(q_i).inv()
        q_j_rot = R_tool.from_quat(q_j)
        q_diff = R_tool.from_quat(res.delta_q).inv() * q_i_inv * q_j_rot
        quat_diff = q_diff.as_quat()  # xyzw
        r_q = 2.0 * quat_diff[:3]  # 小角度时 2*vec 近似 so3
        return r_p, r_v, r_q
