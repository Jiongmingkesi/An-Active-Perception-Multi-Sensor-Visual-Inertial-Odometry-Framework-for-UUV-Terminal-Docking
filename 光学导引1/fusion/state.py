# -*- coding: utf-8 -*-
"""
紧耦合状态量：与 ORB-SLAM3 对齐
位姿与速度均在灯阵坐标系下（视觉 PnP 解算的坐标系，非 Z 竖直世界系）。
"""
import numpy as np
import cv2
from dataclasses import dataclass
from scipy.spatial.transform import Rotation as R_tool


@dataclass
class BodyState:
    """单帧 body 状态（灯阵系下：p_wb 位置、v_w 速度、q_wb 旋转均为灯阵系）"""
    timestamp: float
    p_wb: np.ndarray   # 位置 (3,)
    v_w: np.ndarray   # 速度 (3,)
    q_wb: np.ndarray  # 四元数 [x,y,z,w]
    b_a: np.ndarray   # 加速度计 bias (3,)
    b_g: np.ndarray   # 陀螺仪 bias (3,)

    def __post_init__(self):
        self.p_wb = np.asarray(self.p_wb, dtype=np.float64).reshape(3)
        self.v_w = np.asarray(self.v_w, dtype=np.float64).reshape(3)
        self.q_wb = np.asarray(self.q_wb, dtype=np.float64).reshape(4)
        self.b_a = np.asarray(self.b_a, dtype=np.float64).reshape(3)
        self.b_g = np.asarray(self.b_g, dtype=np.float64).reshape(3)

    def R_wb(self):
        """Body → 灯阵系的旋转矩阵 (3,3)。将 body 系向量变到灯阵系：v_灯阵 = R_wb @ v_body。"""
        return R_tool.from_quat(self.q_wb).as_matrix()

    def R_bw(self):
        """灯阵系 → body 的旋转矩阵，即 R_wb 的转置。"""
        return self.R_wb().T

    @classmethod
    def from_pnp_rvec_tvec(cls, timestamp: float, rvec: np.ndarray, tvec: np.ndarray,
                           v_w=None, b_a=None, b_g=None,
                           R_b_c=None, t_b_c=None):
        """
        由当前 PnP 的 rvec/tvec（相机在灯阵系下位姿）得到 body 状态初值。
        相机与 body 同体时：R_b_c=None, t_b_c=None，则 R_wb = R_cw.T，p_wb = -R_wb @ tvec。
        有外参时：R_wb = R_wc @ R_c_b = R_cw.T @ R_b_c.T，p_wb = p_wc - R_wb @ t_b_c（tvec 与 p_wb 同单位，t_b_c 为米则转 mm）。
        """
        R_cw, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3))
        tvec = np.asarray(tvec).reshape(3)
        if R_b_c is None or t_b_c is None:
            R_wb = R_cw.T
            p_wb = (-R_wb @ tvec).ravel()
        else:
            R_b_c = np.asarray(R_b_c, dtype=np.float64).reshape(3, 3)
            t_b_c = np.asarray(t_b_c, dtype=np.float64).reshape(3)
            R_wc = R_cw.T
            p_wc = (-R_wc @ tvec).ravel()
            R_c_b = R_b_c.T
            R_wb = R_wc @ R_c_b
            R_bw = R_wb.T
            try:
                from .config import P_WB_UNIT_MM
                t_b_c_same_unit = t_b_c * 1000.0 if P_WB_UNIT_MM else t_b_c
            except Exception:
                t_b_c_same_unit = t_b_c * 1000.0
            # t_b_c 为 body 系下相机原点，故 p_wc = p_wb + R_bw @ t_b_c => p_wb = p_wc - R_bw @ t_b_c
            p_wb = (p_wc - R_bw @ t_b_c_same_unit).ravel()
        q_wb = R_tool.from_matrix(R_wb).as_quat()  # xyzw
        if v_w is None:
            v_w = np.zeros(3)
        if b_a is None:
            b_a = np.zeros(3)
        if b_g is None:
            b_g = np.zeros(3)
        return cls(
            timestamp=timestamp,
            p_wb=p_wb,
            v_w=v_w,
            q_wb=q_wb,
            b_a=b_a,
            b_g=b_g,
        )
