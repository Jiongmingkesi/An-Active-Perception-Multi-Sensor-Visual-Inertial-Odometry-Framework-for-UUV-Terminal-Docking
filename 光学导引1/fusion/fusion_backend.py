# -*- coding: utf-8 -*-
"""
紧耦合后端：ORB-SLAM3 风格初始化 + 滑动窗口联合优化。
滑动窗口优化可在子进程中执行（推荐，避免 GIL），或在同进程线程中执行。
"""
import numpy as np
import threading
import queue
import time
from typing import List, Optional, Tuple
from scipy.spatial.transform import Rotation as R_tool
from .state import BodyState
from .imu_preintegration import IMUPreintegrator, PreintegrationResult
from .initializer import run_initialization
from .sliding_window_optimizer import KeyframeData, optimize_window, optimize_single_frame_scipy
from .config import (
    G_WORLD,
    SLIDING_WINDOW_SIZE,
    KEYFRAME_EVERY_N,
    INIT_MIN_FRAMES,
    INIT_MAX_DT,
    USE_ASYNC_OPT_IN_PROCESS,
    USE_CAMERA_IMU_EXTRINSIC,
    R_B_C,
    T_B_C,
    USE_PER_FRAME_OPTIMIZATION,
    PER_FRAME_OPT_ITERATIONS,
    PER_FRAME_OPT_VERBOSE,
    USE_IMU_AS_WEAK_PRIOR_ONLY,
)


def _run_sliding_window_optimization(
    keyframes: List[KeyframeData],
    b_a: np.ndarray,
    b_g: np.ndarray,
    preintegrator: IMUPreintegrator,
) -> Tuple[List[BodyState], np.ndarray, np.ndarray]:
    """返回 (states_new, b_a_new, b_g_new)。使用 SciPy least_squares。"""
    return optimize_window(keyframes, b_a, b_g, preintegrator)


def _optimizer_worker_process(task_queue, result_queue):
    """子进程入口：从 task_queue 取任务 (keyframes, b_a, b_g, g_w)，跑优化，结果放入 result_queue。"""
    from .imu_preintegration import IMUPreintegrator
    while True:
        try:
            task = task_queue.get()
        except Exception:
            break
        if task is None:
            break
        keyframes, b_a, b_g, g_w = task
        if len(keyframes) < 2:
            continue
        preintegrator = IMUPreintegrator(g_w=g_w)
        try:
            states_new, b_a_new, b_g_new = _run_sliding_window_optimization(
                keyframes, b_a, b_g, preintegrator,
            )
            result_queue.put((states_new, b_a_new, b_g_new))
        except Exception:
            pass


class FusionBackend:
    def __init__(self, use_imu: bool = True, use_depth: bool = False, use_dvl: bool = False):
        self.use_imu = use_imu
        self.use_depth = use_depth
        self.use_dvl = use_dvl
        self._g_w = np.asarray(G_WORLD, dtype=np.float64).copy()  # 灯阵系重力，初始化成功后由估计值覆盖
        self.preintegrator = IMUPreintegrator(g_w=self._g_w)
        self._state: Optional[BodyState] = None
        self._b_a = np.zeros(3)
        self._b_g = np.zeros(3)
        self._initialized = False
        self._init_buffer: List[dict] = []
        self._keyframes: List[KeyframeData] = []
        self._frame_count = 0
        self._imu_since_last_kf: list = []  # 自上一关键帧以来的 IMU，用于预积分
        self._prev_depth_value: Optional[float] = None  # 上一帧深度，供每帧联合优化深度变化量用
        self._per_frame_opt_run_count = 0  # 已执行单帧优化的次数，用于 VERBOSE 打印
        self._last_init_warn_time = 0.0    # 上次打印「初始化未成功」警告的时间，用于节流
        self._lock = threading.Lock()
        self._use_opt_process = USE_ASYNC_OPT_IN_PROCESS

        if self._use_opt_process:
            import multiprocessing as mp
            self._opt_task_queue = mp.Queue(maxsize=1)
            self._opt_result_queue = mp.Queue()
            self._opt_process = mp.Process(
                target=_optimizer_worker_process,
                args=(self._opt_task_queue, self._opt_result_queue),
                daemon=True,
            )
            self._opt_process.start()
            self._opt_queue = None
            self._opt_thread = None
        else:
            self._opt_queue = queue.Queue(maxsize=1)
            self._opt_thread = threading.Thread(target=self._optimizer_worker, daemon=True)
            self._opt_thread.start()
            self._opt_task_queue = None
            self._opt_result_queue = None
            self._opt_process = None

    def _optimizer_worker(self) -> None:
        """后台线程：取优化任务，跑滑动窗口优化，完成后在锁内写回 keyframes 状态与 bias。"""
        while True:
            try:
                keyframes_copy, b_a_cp, b_g_cp = self._opt_queue.get()
            except Exception:
                break
            n = len(keyframes_copy)
            if n < 2:
                continue
            states_new, b_a_new, b_g_new = _run_sliding_window_optimization(
                keyframes_copy, b_a_cp, b_g_cp, self.preintegrator,
            )
            with self._lock:
                if len(self._keyframes) < len(states_new):
                    continue
                for i in range(len(states_new)):
                    self._keyframes[i].state = states_new[i]
                self._b_a = b_a_new
                self._b_g = b_g_new
                # 不要把异步窗口结果写成“当前帧状态”，避免旧关键帧覆盖当前帧导致轨迹抖动

    def update(
        self,
        timestamp: float,
        rvec: np.ndarray,
        tvec: np.ndarray,
        imu_since_prev: list,
        img_points: Optional[np.ndarray] = None,
        depth_value: Optional[float] = None,
        dvl_velocity_body: Optional[np.ndarray] = None,
    ) -> BodyState:
        prior = BodyState.from_pnp_rvec_tvec(
            timestamp, rvec, tvec,
            b_a=self._b_a.copy(), b_g=self._b_g.copy(),
            R_b_c=R_B_C if USE_CAMERA_IMU_EXTRINSIC else None,
            t_b_c=T_B_C if USE_CAMERA_IMU_EXTRINSIC else None,
        )
        img_pts = np.asarray(img_points) if img_points is not None else None

        if not self._initialized:
            self._init_buffer.append({
                "timestamp": timestamp,
                "rvec": np.asarray(rvec).ravel(),
                "tvec": np.asarray(tvec).ravel(),
                "imu_since_prev": imu_since_prev,
            })
            if len(self._init_buffer) >= INIT_MIN_FRAMES and self.use_imu:
                state0, state_last, b_a, b_g, ok, g_est = run_initialization(self._init_buffer)
                if ok and state_last is not None:
                    self._state = state_last
                    self._b_a = b_a if b_a is not None else np.zeros(3)
                    self._b_g = b_g if b_g is not None else np.zeros(3)
                    if g_est is not None:
                        self._g_w = np.asarray(g_est, dtype=np.float64)
                        self.preintegrator = IMUPreintegrator(g_w=self._g_w)
                    self._initialized = True
                    print("[FusionBackend] IMU 初始化成功，灯阵系重力已估计，开始紧耦合跟踪。")
                    if img_pts is not None and img_pts.shape[0] >= 8:
                        kf = KeyframeData(
                            state=BodyState(
                                timestamp=state_last.timestamp,
                                p_wb=state_last.p_wb, v_w=state_last.v_w, q_wb=state_last.q_wb,
                                b_a=self._b_a, b_g=self._b_g,
                            ),
                            img_points=img_pts[:8],
                            depth_value=depth_value,
                            dvl_velocity_body=dvl_velocity_body if self.use_dvl else None,
                            imu_to_next=None,
                        )
                        self._keyframes.append(kf)
                    self._init_buffer.clear()
                    return self._state
                # 初始化未成功：滑动窗口丢弃最旧一帧，继续重试直到成功；期间周期性打印警告
                now = time.perf_counter()
                if now - self._last_init_warn_time >= 1.0:
                    self._last_init_warn_time = now
                    print("[FusionBackend] 警告: IMU 初始化未成功，继续重试中（仅输出 PnP），请检查数据或运动条件。")
                # 丢弃最旧帧，保证下次用新数据重试；若时间跨度过大则多丢几帧以满足 INIT_MAX_DT
                while (len(self._init_buffer) > INIT_MIN_FRAMES
                       and self._init_buffer[-1]["timestamp"] - self._init_buffer[0]["timestamp"] > INIT_MAX_DT):
                    self._init_buffer.pop(0)
                if len(self._init_buffer) >= INIT_MIN_FRAMES:
                    self._init_buffer.pop(0)
            elif not self.use_imu:
                self._state = prior
                self._initialized = True
                self._keyframes.append(KeyframeData(
                    state=prior, img_points=img_pts[:8] if img_pts is not None and len(img_pts) >= 8 else np.zeros((8, 2)),
                    depth_value=depth_value, dvl_velocity_body=dvl_velocity_body if self.use_dvl else None, imu_to_next=None,
                ))
                return self._state
            # 未达初始化条件：仍用 PnP 作为输出
            self._state = prior
            return self._state

        # 已初始化：预积分到当前帧、关键帧管理、滑动窗口优化
        prev_state = self._state
        if self.use_imu and imu_since_prev and prev_state is not None:
            res = self.preintegrator.integrate(imu_since_prev, self._b_a, self._b_g)
            R_prev = prev_state.R_wb()
            v_pred = prev_state.v_w + self.preintegrator.g_w * res.dt + R_prev @ res.delta_v
            # 弱先验且无 DVL 时速度无观测修正，做衰减防止积分发散
            if USE_IMU_AS_WEAK_PRIOR_ONLY and not self.use_dvl:
                v_pred = v_pred * 0.9
            self._state = BodyState(
                timestamp=timestamp,
                p_wb=prior.p_wb,
                v_w=v_pred,
                q_wb=prior.q_wb,
                b_a=self._b_a,
                b_g=self._b_g,
            )
        else:
            self._state = prior

        current_prior = self._state
        current_frame_state = self._state
        if (
            USE_PER_FRAME_OPTIMIZATION
            and img_pts is not None
            and img_pts.shape[0] >= 8
            and prev_state is not None
        ):
            imu_len = len(imu_since_prev) if imu_since_prev else 0
            do_verbose = PER_FRAME_OPT_VERBOSE and (self._per_frame_opt_run_count < 5 or (self._per_frame_opt_run_count > 0 and self._per_frame_opt_run_count % 10 == 0))
            try:
                opt = optimize_single_frame_scipy(
                    prev_state,
                    current_prior,
                    imu_since_prev or [],
                    img_pts[:8],
                    self._prev_depth_value,
                    depth_value,
                    dvl_velocity_body if self.use_dvl else None,
                    self._b_a,
                    self._b_g,
                    self.preintegrator,
                    PER_FRAME_OPT_ITERATIONS,
                )
                current_frame_state = opt
                self._state = opt
                self._per_frame_opt_run_count += 1
                if do_verbose:
                    print(f"[per_frame_opt] run #{self._per_frame_opt_run_count} t={timestamp:.3f} imu_meas={imu_len} -> used optimized state (SciPy)")
            except Exception as e:
                self._per_frame_opt_run_count += 1
                if PER_FRAME_OPT_VERBOSE:
                    print(f"[per_frame_opt] run #{self._per_frame_opt_run_count} t={timestamp:.3f} imu_meas={imu_len} -> exception (kept prior): {e}")

        # 当前帧的输出状态：必须返回本帧的 state，不能返回后续异步优化写回的“上一窗口最后关键帧”状态，否则轨迹会错帧飘飞
        state_for_new_kf = current_frame_state

        # 累积自上一关键帧以来的 IMU
        if self.use_imu and imu_since_prev:
            self._imu_since_last_kf.extend(imu_since_prev)

        # 关键帧：每 KEYFRAME_EVERY_N 帧或首帧后
        self._frame_count += 1
        should_add_kf = (
            img_pts is not None and img_pts.shape[0] >= 8
            and (len(self._keyframes) == 0 or self._frame_count % KEYFRAME_EVERY_N == 0)
        )
        if should_add_kf and state_for_new_kf is not None:
            # 上一关键帧到当前的 IMU 预积分（仅当已有关键帧且有 IMU 时）
            with self._lock:
                last_kf_state = self._keyframes[-1].state if self._keyframes else None
            if last_kf_state is not None and self._imu_since_last_kf:
                preint_res = self.preintegrator.integrate(
                    self._imu_since_last_kf, last_kf_state.b_a, last_kf_state.b_g,
                )
                with self._lock:
                    if self._keyframes:
                        self._keyframes[-1].imu_to_next = preint_res
            with self._lock:
                self._imu_since_last_kf = []
                self._keyframes.append(KeyframeData(
                    state=BodyState(
                        timestamp=state_for_new_kf.timestamp,
                        p_wb=state_for_new_kf.p_wb.copy(),
                        v_w=state_for_new_kf.v_w.copy(),
                        q_wb=state_for_new_kf.q_wb.copy(),
                        b_a=state_for_new_kf.b_a.copy(),
                        b_g=state_for_new_kf.b_g.copy(),
                    ),
                    img_points=img_pts[:8].astype(np.float64),
                    depth_value=depth_value,
                    dvl_velocity_body=dvl_velocity_body if self.use_dvl else None,
                    imu_to_next=None,
                ))
                while len(self._keyframes) > SLIDING_WINDOW_SIZE:
                    self._keyframes.pop(0)
                n = len(self._keyframes)
                keyframes_copy = list(self._keyframes)
                b_a_cp = self._b_a.copy()
                b_g_cp = self._b_g.copy()
            if n >= 2:
                if self._use_opt_process:
                    try:
                        self._opt_task_queue.put((keyframes_copy, b_a_cp, b_g_cp, self._g_w), block=False)
                    except queue.Full:
                        try:
                            self._opt_task_queue.get(block=False)
                            self._opt_task_queue.put((keyframes_copy, b_a_cp, b_g_cp, self._g_w), block=False)
                        except queue.Empty:
                            pass
                else:
                    try:
                        self._opt_queue.put_nowait((keyframes_copy, b_a_cp, b_g_cp))
                    except queue.Full:
                        try:
                            self._opt_queue.get_nowait()
                            self._opt_queue.put_nowait((keyframes_copy, b_a_cp, b_g_cp))
                        except queue.Empty:
                            pass

        # 子进程模式：非阻塞取优化结果并写回，避免主线程被 GIL 拖慢
        if self._use_opt_process and self._opt_result_queue is not None:
            try:
                states_new, b_a_new, b_g_new = self._opt_result_queue.get(block=False)
            except queue.Empty:
                pass
            except Exception:
                pass
            else:
                with self._lock:
                    if len(self._keyframes) >= len(states_new):
                        for i in range(len(states_new)):
                            self._keyframes[i].state = states_new[i]
                        self._b_a = b_a_new
                        self._b_g = b_g_new
                        # 仅回写关键帧和 bias，不覆盖当前帧状态

        if depth_value is not None:
            self._prev_depth_value = depth_value

        # 始终返回本帧状态，避免把“上一窗口优化结果”误当作本帧输出导致轨迹飘飞
        with self._lock:
            state = current_frame_state
        return state

    def get_state(self) -> Optional[BodyState]:
        with self._lock:
            return self._state

    def get_keyframes(self) -> List[KeyframeData]:
        with self._lock:
            return list(self._keyframes)

    def is_initialized(self) -> bool:
        return self._initialized
