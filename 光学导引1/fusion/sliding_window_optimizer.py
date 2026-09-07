# -*- coding: utf-8 -*-
"""
滑动窗口内视觉 + IMU 联合优化（类 ORB-SLAM3）。
单帧与滑动窗口均使用 SciPy least_squares，无 GTSAM 依赖。
状态：每关键帧 (p, v, q)，窗口内共享一组 (b_a, b_g)。
因子：8 灯重投影、相邻帧 IMU 预积分；可选深度、DVL。
"""
import numpy as np
from scipy.spatial.transform import Rotation as R_tool
from scipy.optimize import least_squares
from typing import List, Optional, Tuple
from dataclasses import dataclass

from .config import (
    K, OBJ_POINTS_WORLD, NUM_LAMPS,
    IMU_WEIGHT, VISUAL_WEIGHT, OPT_ITERATIONS, DEPTH_WEIGHT,
    DEPTH_AXIS, DEPTH_SIGN, P_WB_UNIT_MM,
    DEPTH_USE_DELTA, DEPTH_AXIS_VECTOR, DEPTH_DELTA_MIN_DT,
    DVL_WEIGHT,
    USE_CAMERA_IMU_EXTRINSIC, R_B_C, T_B_C,
    imu_residual_sigmas,
    IMU_HUBER_DELTA,
    USE_IMU_AS_WEAK_PRIOR_ONLY,
    IMU_PRIOR_WEIGHT,
    IMU_PRIOR_SIGMA_P_MM,
    IMU_PRIOR_SIGMA_Q_RAD,
)
from .state import BodyState
from .imu_preintegration import IMUPreintegrator, PreintegrationResult


def _huber_residual(r: np.ndarray, delta: float) -> np.ndarray:
    """Huber 鲁棒残差：|x|<=delta 时不变，否则 sign(x)*sqrt(delta*(|x|-delta/2))，使 sum(out^2)=Huber 代价。"""
    if delta <= 0:
        return r
    r = np.asarray(r, dtype=np.float64)
    abs_r = np.abs(r)
    out = np.where(abs_r <= delta, r, np.sign(r) * np.sqrt(delta * (abs_r - 0.5 * delta)))
    return out


def _get_imu_sigmas(res: PreintegrationResult) -> Tuple[float, float, float]:
    """优先用预积分结果自带的 C 对角（sigma），否则用 config.imu_residual_sigmas(dt)。"""
    if res.sigma_p is not None and res.sigma_v is not None and res.sigma_q is not None:
        return res.sigma_p, res.sigma_v, res.sigma_q
    return imu_residual_sigmas(res.dt)


@dataclass
class KeyframeData:
    """单关键帧数据"""
    state: BodyState
    img_points: np.ndarray   # (8, 2) 灯点像素
    depth_value: Optional[float] = None  # 压力传感器深度，UUV 相对水面（米）
    dvl_velocity_body: Optional[np.ndarray] = None  # DVL 速度 body 系 FRD (3,) m/s
    imu_to_next: Optional[PreintegrationResult] = None  # 到下一帧的预积分


def _project(R_wb: np.ndarray, p_wb: np.ndarray, P_w: np.ndarray,
             R_b_c=None, t_b_c_mm=None) -> np.ndarray:
    """灯阵系 3D 点 P_w 投影到像素。有外参时：body->camera 再投影；否则 body 即相机。返回 (2,) u,v。"""
    if R_b_c is None or t_b_c_mm is None:
        P_c = R_wb.T @ (P_w - p_wb)
    else:
        # 正确的外参变换：Camera在World系下的平移 = Body的平移 + R_wb * t_bc
        p_wc = p_wb + R_wb @ t_b_c_mm
        P_c = R_b_c.T @ R_wb.T @ (P_w - p_wc)
    if P_c[2] <= 1e-6:
        return np.array([1e10, 1e10])
    u = K[0, 0] * P_c[0] / P_c[2] + K[0, 2]
    v = K[1, 1] * P_c[1] / P_c[2] + K[1, 2]
    return np.array([u, v])


def _state_to_x(state: BodyState) -> np.ndarray:
    """单帧状态 -> 9 维向量 [p(3), v(3), so3(3)=0 为当前]"""
    return np.concatenate([state.p_wb, state.v_w, np.zeros(3)])


def _x_to_state(x: np.ndarray, state_ref: BodyState) -> BodyState:
    """9 维 + 参考状态 -> BodyState（so3 为增量更新 q）"""
    p = x[:3]
    v = x[3:6]
    dtheta = x[6:9]
    q = (R_tool.from_rotvec(dtheta) * R_tool.from_quat(state_ref.q_wb)).as_quat()
    return BodyState(
        timestamp=state_ref.timestamp,
        p_wb=p,
        v_w=v,
        q_wb=q,
        b_a=state_ref.b_a,
        b_g=state_ref.b_g,
    )


def _pack_window(keyframes: List[KeyframeData], b_a: np.ndarray, b_g: np.ndarray) -> np.ndarray:
    """窗口状态打包: [p0,v0,theta0, ..., pN,vN,thetaN, b_a, b_g]"""
    n = len(keyframes)
    x = np.zeros(9 * n + 6)
    for i in range(n):
        s = keyframes[i].state
        x[9 * i : 9 * i + 3] = s.p_wb
        x[9 * i + 3 : 9 * i + 6] = s.v_w
        x[9 * i + 6 : 9 * i + 9] = 0.0
    x[9 * n : 9 * n + 3] = b_a
    x[9 * n + 3 : 9 * n + 6] = b_g
    return x


def _depth_delta_pairs(keyframes: List[KeyframeData], min_dt: float) -> List[Tuple[int, int]]:
    """深度变化量因子仅加在时间间隔≥min_dt 的帧对上（避免相邻~50ms 同一次深度采样）。返回 [(i,j), ...]。"""
    n = len(keyframes)
    pairs = []
    for i in range(n):
        if keyframes[i].depth_value is None:
            continue
        t_i = keyframes[i].state.timestamp
        for j in range(i + 1, n):
            if keyframes[j].depth_value is None:
                continue
            if keyframes[j].state.timestamp - t_i >= min_dt:
                pairs.append((i, j))
                break
    return pairs


def _unpack_window(x: np.ndarray, keyframes: List[KeyframeData]) -> Tuple[List[BodyState], np.ndarray, np.ndarray]:
    """解包并写回 keyframes 的 state 与 bias"""
    n = len(keyframes)
    b_a = x[9 * n : 9 * n + 3].copy()
    b_g = x[9 * n + 3 : 9 * n + 6].copy()
    states = []
    for i in range(n):
        s_ref = keyframes[i].state
        p = x[9 * i : 9 * i + 3]
        v = x[9 * i + 3 : 9 * i + 6]
        dtheta = x[9 * i + 6 : 9 * i + 9]
        q = (R_tool.from_rotvec(dtheta) * R_tool.from_quat(s_ref.q_wb)).as_quat()
        states.append(BodyState(
            timestamp=s_ref.timestamp,
            p_wb=p, v_w=v, q_wb=q, b_a=b_a, b_g=b_g,
        ))
    return states, b_a, b_g


def _single_frame_x_to_state(x: np.ndarray, ref: BodyState, optimize_velocity: bool = True) -> BodyState:
    """
    单帧 x -> BodyState。
    optimize_velocity=True：x 为 9 维 [p(3), v(3), so3(3)]，q = exp(so3)*ref.q_wb。
    optimize_velocity=False：x 为 6 维 [p(3), so3(3)]，v 固定为 ref.v_w。
    （IMU_WEIGHT=0 时代价里没有对 v 的观测，优化 9 维会奇异，故只优化 6 维。）
    """
    if optimize_velocity and len(x) >= 9:
        p, v = x[:3].copy(), x[3:6].copy()
        dtheta = x[6:9]
    else:
        p = x[:3].copy()
        v = ref.v_w.copy()
        dtheta = x[3:6] if len(x) >= 6 else np.zeros(3)
    q = (R_tool.from_rotvec(dtheta) * R_tool.from_quat(ref.q_wb)).as_quat()
    return BodyState(
        timestamp=ref.timestamp,
        p_wb=p, v_w=v, q_wb=q, b_a=ref.b_a, b_g=ref.b_g,
    )


def _single_frame_residual(
    x: np.ndarray,
    prev_state: BodyState,
    current_prior: BodyState,
    preint_res: Optional[PreintegrationResult],
    img_points_8: np.ndarray,
    depth_prev: Optional[float],
    depth_current: Optional[float],
    dvl_velocity_body: Optional[np.ndarray],
    preintegrator: IMUPreintegrator,
    optimize_velocity: bool = True,
) -> np.ndarray:
    """单帧优化残差。optimize_velocity=False 时 x 为 6 维 [p,so3]，v 不参与（避免 IMU_WEIGHT=0 时 Hessian 奇异）。"""
    r_b_c = R_B_C if USE_CAMERA_IMU_EXTRINSIC else None
    t_b_c_mm = (T_B_C * 1000.0) if (USE_CAMERA_IMU_EXTRINSIC and P_WB_UNIT_MM) else (T_B_C if USE_CAMERA_IMU_EXTRINSIC else None)
    scale = 1000.0 if P_WB_UNIT_MM else 1.0
    cur = _single_frame_x_to_state(x, current_prior, optimize_velocity=optimize_velocity)
    R_wb = cur.R_wb()
    p_wb = cur.p_wb
    v_w = cur.v_w
    r_list = []

    for lamp in range(min(NUM_LAMPS, len(img_points_8))):
        P_w = OBJ_POINTS_WORLD[lamp]
        u, v = _project(R_wb, p_wb, P_w, r_b_c, t_b_c_mm)
        r_list.append(VISUAL_WEIGHT * (u - img_points_8[lamp, 0]))
        r_list.append(VISUAL_WEIGHT * (v - img_points_8[lamp, 1]))

    if preint_res is not None and preint_res.dt > 0:
        dt = preint_res.dt
        R_prev = R_tool.from_quat(prev_state.q_wb).as_matrix()
        p_prev_m = prev_state.p_wb / scale
        # IMU 预测位姿（米）：p_imu = p_prev + v_prev*dt + 0.5*g*dt^2 + R_prev @ delta_p, q_imu = q_prev ⊗ delta_q
        # 弱先验下仅利用位移平滑和加速度积分，不信任长期积分的 v_w，衰减速度项避免 p_imu 被带飞
        if USE_IMU_AS_WEAK_PRIOR_ONLY:
            p_imu_m = p_prev_m + prev_state.v_w * dt * 0.5 + 0.5 * preintegrator.g_w * dt * dt + R_prev @ preint_res.delta_p
        else:
            p_imu_m = p_prev_m + prev_state.v_w * dt + 0.5 * preintegrator.g_w * dt * dt + R_prev @ preint_res.delta_p
        q_imu = (R_tool.from_quat(prev_state.q_wb) * R_tool.from_quat(preint_res.delta_q)).as_quat()

        if USE_IMU_AS_WEAK_PRIOR_ONLY:
            # 仅弱先验：当前位姿接近 IMU 预测，权重小，视觉为主、只做平滑
            p_imu_storage = p_imu_m * scale  # 与 p_wb 同单位（mm 或 m）
            sigma_p = max(IMU_PRIOR_SIGMA_P_MM if P_WB_UNIT_MM else IMU_PRIOR_SIGMA_P_MM / 1000.0, 1e-6)
            sigma_q = max(IMU_PRIOR_SIGMA_Q_RAD, 1e-9)
            r_prior_p = (cur.p_wb - p_imu_storage) / sigma_p
            q_diff = R_tool.from_quat(cur.q_wb) * R_tool.from_quat(q_imu).inv()
            r_prior_q = q_diff.as_rotvec() / sigma_q
            r_list.extend(IMU_PRIOR_WEIGHT * np.concatenate([r_prior_p, r_prior_q]))
        else:
            # 完整预积分残差（易乱飞，需细调 IMU_WEIGHT）
            p_i_m = prev_state.p_wb / scale
            p_j_m = cur.p_wb / scale
            r_p, r_v, r_q = preintegrator.residual(
                preint_res,
                p_i_m, prev_state.v_w, prev_state.q_wb,
                p_j_m, cur.v_w, cur.q_wb,
            )
            sigma_p, sigma_v, sigma_q = _get_imu_sigmas(preint_res)
            r_imu = np.concatenate([r_p / sigma_p, r_v / sigma_v, r_q / sigma_q])
            if IMU_HUBER_DELTA > 0:
                r_imu = _huber_residual(r_imu, IMU_HUBER_DELTA)
            r_list.extend(IMU_WEIGHT * r_imu)

    if DEPTH_USE_DELTA and depth_prev is not None and depth_current is not None:
        delta_pred = np.dot((cur.p_wb - prev_state.p_wb) / scale, DEPTH_AXIS_VECTOR)
        r_list.append(DEPTH_WEIGHT * ((depth_current - depth_prev) - delta_pred))
    elif not DEPTH_USE_DELTA and depth_current is not None:
        depth_pred = DEPTH_SIGN * cur.p_wb[DEPTH_AXIS] / scale
        r_list.append(DEPTH_WEIGHT * (depth_current - depth_pred))

    if dvl_velocity_body is not None and optimize_velocity:
        v_body_pred = R_wb.T @ v_w
        r_list.extend(DVL_WEIGHT * (np.asarray(dvl_velocity_body).ravel() - v_body_pred))

    return np.array(r_list, dtype=np.float64)


def optimize_single_frame_scipy(
    prev_state: BodyState,
    current_prior: BodyState,
    imu_since_prev: list,
    img_points_8: np.ndarray,
    depth_prev: Optional[float],
    depth_current: Optional[float],
    dvl_velocity_body: Optional[np.ndarray],
    b_a: np.ndarray,
    b_g: np.ndarray,
    preintegrator: IMUPreintegrator,
    iterations: int = 5,
) -> BodyState:
    """
    单帧联合优化（SciPy）：上一帧固定，当前帧位姿(及在有权速观测时速度)优化。
    当代价里没有对速度的观测时（IMU_WEIGHT=0 且无 DVL）：只优化 6 维 [p,so3]，v=先验，
    避免 Hessian 奇异导致 LM 不稳定、轨迹飞。有 IMU 权重或 DVL 时优化 9 维 [p,v,so3]。
    """
    preint_res = preintegrator.integrate(imu_since_prev, b_a, b_g) if imu_since_prev else None
    # IMU 弱先验模式下固定速度，仅优化 6 dof；非弱先验时若有 IMU 预积分或 DVL 再优化 9 dof
    has_velocity_in_cost = (not USE_IMU_AS_WEAK_PRIOR_ONLY) and (
        (preint_res is not None and preint_res.dt > 0 and IMU_WEIGHT != 0)
        or (dvl_velocity_body is not None)
    )
    if has_velocity_in_cost:
        x0 = np.concatenate([
            current_prior.p_wb.copy(),
            current_prior.v_w.copy(),
            np.zeros(3),
        ])
    else:
        x0 = np.concatenate([current_prior.p_wb.copy(), np.zeros(3)])

    def fun(x):
        return _single_frame_residual(
            x, prev_state, current_prior, preint_res,
            img_points_8, depth_prev, depth_current, dvl_velocity_body, preintegrator,
            optimize_velocity=has_velocity_in_cost,
        )

    ls = least_squares(
        fun, x0,
        method="lm",
        max_nfev=max(20, iterations * 15),
        ftol=1e-6,
        xtol=1e-8,
    )
    return _single_frame_x_to_state(ls.x, current_prior, optimize_velocity=has_velocity_in_cost)


def compute_residuals_and_jacobian(
    x: np.ndarray,
    keyframes: List[KeyframeData],
    preintegrator: IMUPreintegrator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算残差 r 与雅可比 J (数值微分简化版)。
    r = [r_vis; r_imu]; 每灯 2 维，每帧 8 灯；IMU 每段 9 维。
    """
    n = len(keyframes)
    states, b_a, b_g = _unpack_window(x, keyframes)
    eps = 1e-7
    r_list = []
    r_b_c = R_B_C if USE_CAMERA_IMU_EXTRINSIC else None
    t_b_c_mm = (T_B_C * 1000.0) if (USE_CAMERA_IMU_EXTRINSIC and P_WB_UNIT_MM) else (T_B_C if USE_CAMERA_IMU_EXTRINSIC else None)

    # 视觉残差
    for i in range(n):
        R_wb = states[i].R_wb()
        p_wb = states[i].p_wb
        pts = keyframes[i].img_points
        for lamp in range(NUM_LAMPS):
            P_w = OBJ_POINTS_WORLD[lamp]
            u, v = _project(R_wb, p_wb, P_w, r_b_c, t_b_c_mm)
            r_list.append(VISUAL_WEIGHT * (u - pts[lamp, 0]))
            r_list.append(VISUAL_WEIGHT * (v - pts[lamp, 1]))

    # IMU：弱先验模式只加「当前帧接近 IMU 预测」的 6 维先验，否则加 9 维预积分残差
    scale = 1000.0 if P_WB_UNIT_MM else 1.0
    sigma_prior_p = max(IMU_PRIOR_SIGMA_P_MM if P_WB_UNIT_MM else IMU_PRIOR_SIGMA_P_MM / 1000.0, 1e-6)
    sigma_prior_q = max(IMU_PRIOR_SIGMA_Q_RAD, 1e-9)
    for i in range(n - 1):
        if keyframes[i].imu_to_next is None:
            continue
        res = keyframes[i].imu_to_next
        if USE_IMU_AS_WEAK_PRIOR_ONLY:
            dt = res.dt
            R_prev = R_tool.from_quat(states[i].q_wb).as_matrix()
            p_prev_m = states[i].p_wb / scale
            p_imu_m = p_prev_m + states[i].v_w * dt * 0.5 + 0.5 * preintegrator.g_w * dt * dt + R_prev @ res.delta_p
            q_imu = (R_tool.from_quat(states[i].q_wb) * R_tool.from_quat(res.delta_q)).as_quat()
            p_imu_storage = p_imu_m * scale
            r_prior_p = (states[i + 1].p_wb - p_imu_storage) / sigma_prior_p
            q_diff = R_tool.from_quat(states[i + 1].q_wb) * R_tool.from_quat(q_imu).inv()
            r_prior_q = q_diff.as_rotvec() / sigma_prior_q
            r_list.extend(IMU_PRIOR_WEIGHT * np.concatenate([r_prior_p, r_prior_q]))
        else:
            p_i_m = states[i].p_wb / scale
            p_j_m = states[i + 1].p_wb / scale
            r_p, r_v, r_q = preintegrator.residual(
                res,
                p_i_m, states[i].v_w, states[i].q_wb,
                p_j_m, states[i + 1].v_w, states[i + 1].q_wb,
            )
            sigma_p, sigma_v, sigma_q = _get_imu_sigmas(res)
            r_imu = np.concatenate([r_p / sigma_p, r_v / sigma_v, r_q / sigma_q])
            if IMU_HUBER_DELTA > 0:
                r_imu = _huber_residual(r_imu, IMU_HUBER_DELTA)
            r_list.extend(IMU_WEIGHT * r_imu)

    # 压力传感器深度残差：变化量（仅时间间隔≥DEPTH_DELTA_MIN_DT 的帧对）或绝对深度
    scale = 1000.0 if P_WB_UNIT_MM else 1.0
    if DEPTH_USE_DELTA:
        for i, j in _depth_delta_pairs(keyframes, DEPTH_DELTA_MIN_DT):
            d_i = keyframes[i].depth_value
            d_j = keyframes[j].depth_value
            delta_pred = np.dot((states[j].p_wb - states[i].p_wb) / scale, DEPTH_AXIS_VECTOR)
            r_list.append(DEPTH_WEIGHT * ((d_j - d_i) - delta_pred))
    else:
        for i in range(n):
            dv = keyframes[i].depth_value
            if dv is not None:
                depth_pred = DEPTH_SIGN * states[i].p_wb[DEPTH_AXIS] / scale
                r_list.append(DEPTH_WEIGHT * (dv - depth_pred))

    # DVL 速度残差：body 系观测 v_dvl 与 预测 R_wb^T @ v_w（误差非零，用 DVL_WEIGHT 与后端噪声模型）
    for i in range(n):
        v_dvl = keyframes[i].dvl_velocity_body
        if v_dvl is not None:
            R_wb = states[i].R_wb()
            v_w = states[i].v_w
            v_body_pred = R_wb.T @ v_w
            r_list.extend(DVL_WEIGHT * (v_dvl - v_body_pred))

    r = np.array(r_list, dtype=np.float64)
    dim_x = 9 * n + 6
    J = np.zeros((len(r), dim_x))
    for col in range(dim_x):
        x_plus = x.copy()
        x_plus[col] += eps
        r_plus_list = []
        states_p, _, _ = _unpack_window(x_plus, keyframes)
        for i in range(n):
            R_wb = states_p[i].R_wb()
            p_wb = states_p[i].p_wb
            for lamp in range(NUM_LAMPS):
                u, v = _project(R_wb, p_wb, OBJ_POINTS_WORLD[lamp], r_b_c, t_b_c_mm)
                r_plus_list.append(VISUAL_WEIGHT * (u - keyframes[i].img_points[lamp, 0]))
                r_plus_list.append(VISUAL_WEIGHT * (v - keyframes[i].img_points[lamp, 1]))
        for i in range(n - 1):
            if keyframes[i].imu_to_next is None:
                continue
            res = keyframes[i].imu_to_next
            if USE_IMU_AS_WEAK_PRIOR_ONLY:
                dt = res.dt
                R_prev = R_tool.from_quat(states_p[i].q_wb).as_matrix()
                p_prev_m = states_p[i].p_wb / scale
                p_imu_m = p_prev_m + states_p[i].v_w * dt * 0.5 + 0.5 * preintegrator.g_w * dt * dt + R_prev @ res.delta_p
                q_imu = (R_tool.from_quat(states_p[i].q_wb) * R_tool.from_quat(res.delta_q)).as_quat()
                p_imu_storage = p_imu_m * scale
                r_prior_p = (states_p[i + 1].p_wb - p_imu_storage) / sigma_prior_p
                q_diff = R_tool.from_quat(states_p[i + 1].q_wb) * R_tool.from_quat(q_imu).inv()
                r_prior_q = q_diff.as_rotvec() / sigma_prior_q
                r_plus_list.extend(IMU_PRIOR_WEIGHT * np.concatenate([r_prior_p, r_prior_q]))
            else:
                p_i_m = states_p[i].p_wb / scale
                p_j_m = states_p[i + 1].p_wb / scale
                r_p, r_v, r_q = preintegrator.residual(
                    res,
                    p_i_m, states_p[i].v_w, states_p[i].q_wb,
                    p_j_m, states_p[i + 1].v_w, states_p[i + 1].q_wb,
                )
                sigma_p, sigma_v, sigma_q = _get_imu_sigmas(res)
                r_imu = np.concatenate([r_p / sigma_p, r_v / sigma_v, r_q / sigma_q])
                if IMU_HUBER_DELTA > 0:
                    r_imu = _huber_residual(r_imu, IMU_HUBER_DELTA)
                r_plus_list.extend(IMU_WEIGHT * r_imu)
        if DEPTH_USE_DELTA:
            for i, j in _depth_delta_pairs(keyframes, DEPTH_DELTA_MIN_DT):
                delta_pred = np.dot((states_p[j].p_wb - states_p[i].p_wb) / scale, DEPTH_AXIS_VECTOR)
                r_plus_list.append(DEPTH_WEIGHT * ((keyframes[j].depth_value - keyframes[i].depth_value) - delta_pred))
        else:
            for i in range(n):
                if keyframes[i].depth_value is not None:
                    depth_pred = DEPTH_SIGN * states_p[i].p_wb[DEPTH_AXIS] / scale
                    r_plus_list.append(DEPTH_WEIGHT * (keyframes[i].depth_value - depth_pred))
        for i in range(n):
            if keyframes[i].dvl_velocity_body is not None:
                v_body_pred = states_p[i].R_wb().T @ states_p[i].v_w
                r_plus_list.extend(DVL_WEIGHT * (keyframes[i].dvl_velocity_body - v_body_pred))
        r_plus = np.array(r_plus_list)
        J[:, col] = (r_plus - r) / eps
    return r, J


def optimize_window(
    keyframes: List[KeyframeData],
    b_a: np.ndarray,
    b_g: np.ndarray,
    preintegrator: IMUPreintegrator,
    iterations: int = OPT_ITERATIONS,
) -> Tuple[List[BodyState], np.ndarray, np.ndarray]:
    """
    对当前窗口做 SciPy least_squares 优化。返回更新后的各帧状态与 bias。
    """
    n = len(keyframes)
    x0 = _pack_window(keyframes, b_a, b_g)

    def fun(x):
        r, _ = compute_residuals_and_jacobian(x, keyframes, preintegrator)
        return r

    def jac(x):
        _, J = compute_residuals_and_jacobian(x, keyframes, preintegrator)
        return J

    ls = least_squares(
        fun, x0,
        jac=jac,
        method="trf",
        max_nfev=max(50, iterations * 30),
        ftol=1e-6,
        xtol=1e-8,
    )
    x = ls.x.copy()
    # 限制 so3 步长（防止旋转过大导致四元数异常）
    for i in range(n):
        dtheta = x[9 * i + 6 : 9 * i + 9]
        norm = np.linalg.norm(dtheta)
        if norm > np.pi:
            x[9 * i + 6 : 9 * i + 9] = dtheta * (np.pi / norm)
    states, b_a_new, b_g_new = _unpack_window(x, keyframes)
    return states, b_a_new, b_g_new
