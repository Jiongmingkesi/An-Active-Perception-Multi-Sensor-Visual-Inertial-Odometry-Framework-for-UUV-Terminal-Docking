# -*- coding: utf-8 -*-
"""
紧耦合统一配置：相机内参、灯阵 8 点地图、重力、话题名（与 pnp_vice_bag 一致）
"""
import numpy as np

# --------------- 话题（与参考代码一致）---------------
IMAGE_TOPIC = "/D435i_camera/color/image_raw"
IMU_TOPIC = "/example_auv/imu"
DEPTH_TOPIC = "/example_auv/depth"
DVL_TOPIC = "/example_auv/dvl"   # DVL 速度（body 系 FRD，m/s）

# --------------- 相机内参（与 pnp_vice_bag 一致）---------------
FX, FY = 462.4, 462.4
CX, CY = 320.0, 240.0
K = np.array([
    [FX, 0, CX],
    [0, FY, CY],
    [0, 0, 1],
], dtype=np.float64)
DIST_COEFFS = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

# --------------- 灯阵 8 点 3D（灯阵坐标系，单位 mm；与 PnP 解算一致，非 Z 竖直世界系）---------------
OBJ_POINTS_WORLD = np.array([
    [20, 150 + 120, 0],
    [20, 150 - 120, 0],
    [120, 150 - 120, 0],
    [220, 150 - 120, 0],
    [220, 150 + 120, 0],
    [120, 150 + 60, 0],
    [20, 150, 0],
    [220, 150, 0],
], dtype=np.float64)
NUM_LAMPS = OBJ_POINTS_WORLD.shape[0]

# --------------- 重力（灯阵系下，m/s^2）---------------
# 仅作兜底：未使用 IMU 或 IMU 初始化未成功时使用。成功完成 IMU 初始化后，灯阵系重力由初始化阶段从数据估计（见 initializer），本项不再使用。
# 默认 (0,0,-9.81) 仅占位；若需在不做 IMU 初始化时跑通，可按灯阵安装设为灯阵系下重力向量，模长约 9.81。
G_WORLD = np.array([0.0, 0.0, -9.81], dtype=np.float64)

# --------------- 相机-IMU 外参 T_b_c（camera 到 body/IMU，单位：旋转 3x3，平移 m）---------------
# 若 USE_CAMERA_IMU_EXTRINSIC=False 或未设置，则视为相机与 body 同体。
USE_CAMERA_IMU_EXTRINSIC = True
# IMU.T_b_c：4x4 行优先，[R_b_c | t_b_c; 0 0 0 1]，t_b_c 单位米
T_BC_4x4 = np.array([
    [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
    [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
    [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
R_B_C = T_BC_4x4[:3, :3].copy()
T_B_C = T_BC_4x4[:3, 3].copy()

# --------------- 压力传感器深度（到水面距离，单位 m）---------------
# 深度在灯阵系下建模：与灯阵系轴向一致，不假定灯阵系 Z 竖直。
# 绝对深度（DEPTH_USE_DELTA=False）：深度(米) = DEPTH_SIGN * p_wb[DEPTH_AXIS] / 1000
DEPTH_AXIS = 2                # 灯阵系中与深度变化对应的轴 (0=x, 1=y, 2=z)，按实际灯阵安装设
DEPTH_SIGN = -1.0             # 深度(米) = DEPTH_SIGN * p_wb[DEPTH_AXIS] / 1000，符号使“深度增加”与 DEPTH_AXIS_VECTOR 一致
# 深度变化量约束（DEPTH_USE_DELTA=True）：残差 = (depth_j - depth_i)_观测 - (p_wb_j - p_wb_i)_米 · DEPTH_AXIS_VECTOR
DEPTH_USE_DELTA = True        # True：用关键帧间深度变化量做约束（推荐，抗原点/旋转不对齐）
DEPTH_DELTA_MIN_DT = 0.12     # 秒（约 2 个关键帧间隔以上，确保深度计有更新）
# 灯阵系下“深度增加”方向的单位向量（与 p_wb 单位一致时，沿此方向 p 增加对应深度增加）。按灯阵系实际方向设。
DEPTH_AXIS_VECTOR = np.array([0.0, 0.0, -1.0], dtype=np.float64)  # 单位向量，可标定后修改
_norm = np.linalg.norm(DEPTH_AXIS_VECTOR)
if _norm > 1e-9:
    DEPTH_AXIS_VECTOR = DEPTH_AXIS_VECTOR / _norm
P_WB_UNIT_MM = True           # p_wb 是否为 mm（是则除以 1000 得到米）

# --------------- 传感器频率与 bag 同步（供对齐参考）---------------
# IMU ~200Hz, 视觉 ~20Hz, DVL ~10Hz, 深度 ~7Hz。关键帧按视觉触发，间隔多帧（非普通帧 50ms）。
# 深度/DVL 按图像帧时间戳在 bag 里就近匹配：与图像时间戳差距超过下值则不抓取（该帧 depth/DVL 置 None）。
DEPTH_SYNC_MAX_DT = 0.02     # 秒（20ms），超过则不对齐、不抓取该帧深度
DVL_SYNC_MAX_DT = 0.02       # 秒（20ms），超过则不对齐、不抓取该帧 DVL

# --------------- IMU 噪声参数（用于预积分协方差与优化中 IMU 残差加权）---------------
# 单位：噪声密度 /√Hz；bias 随机游走 /√Hz。与 ORB-SLAM3 / 常见 IMU 标定格式一致。
IMU_NOISE_GYRO = 3.39e-03   # rad/s/√Hz，陀螺角速度白噪声
IMU_NOISE_ACC = 4.000e-03   # m/s²/√Hz，加速度计白噪声
IMU_GYRO_WALK = 3.879e-05   # rad/s²/√Hz，陀螺 bias 随机游走
IMU_ACC_WALK = 6.000e-03    # m/s³/√Hz，加速度计 bias 随机游走
IMU_FREQUENCY = 100.0       # Hz，IMU 采样频率（用于离散化与预积分时间步）


def imu_residual_sigmas(dt: float):
    """
    由预积分时间 dt（秒）与 IMU 噪声参数，得到 9 维 IMU 残差 (r_p, r_v, r_q) 各分量的标准差。
    用于优化时对 IMU 残差做白化：残差除以 sigma 后按高斯等价于 Mahalanobis。
    公式：角速度白噪声积分 -> 转角 std ∝ sqrt(dt)；加速度白噪声积分 -> 速度 std ∝ sqrt(dt)，位移 std ∝ sqrt(dt^3/3)。
    返回 (sigma_p, sigma_v, sigma_q)，各为 3 维或标量（各轴同方差时用标量即可）。
    """
    if dt <= 0:
        dt = 1.0 / IMU_FREQUENCY
    dt = max(dt, 1e-6)
    sigma_q = float(IMU_NOISE_GYRO * (dt ** 0.5))   # rad
    sigma_v = float(IMU_NOISE_ACC * (dt ** 0.5))    # m/s
    sigma_p = float(IMU_NOISE_ACC * (dt ** 1.5) / (3.0 ** 0.5))  # m
    # 避免除零，给下限
    sigma_q = max(sigma_q, 1e-9)
    sigma_v = max(sigma_v, 1e-9)
    sigma_p = max(sigma_p, 1e-9)
    return sigma_p, sigma_v, sigma_q


# IMU 残差鲁棒核（类 ORB-SLAM3）：Huber delta，白化后残差绝对值超过此值则降权。0 表示不用 Huber
IMU_HUBER_DELTA = 3.0

# --------------- IMU 与灯阵系约定 ---------------
# 状态 p_wb/q_wb 在灯阵系（视觉 PnP 解算的坐标系，非 Z 竖直世界系）；IMU 在 body 系；预积分传播到灯阵系时用 R_wb 与 G_WORLD（灯阵系下重力）。
# 若加 IMU 后轨迹乱飞：先确认 G_WORLD 为灯阵系下正确的重力向量；可设 IMU_PRIOR_WEIGHT=0 验证是否恢复纯视觉。
# 若 bag 里 IMU 在相机系（少数情况），设为 True 会用 R_B_C 转到 body 系；一般 IMU 已在 body 系，保持 False。
IMU_IN_CAMERA_FRAME = False

# --------------- IMU 仅作弱先验（推荐：减震、不乱飞）---------------
# True：不加预积分残差，只加「当前位姿接近 IMU 预测」的弱先验，视觉为主、IMU 只平滑
# False：使用完整预积分残差（易与视觉抢权，需细调 IMU_WEIGHT）
USE_IMU_AS_WEAK_PRIOR_ONLY = True
IMU_PRIOR_WEIGHT = 0.1       # 弱先验权重，小则更贴视觉，大则更平滑（建议 0.01～0.1）
IMU_PRIOR_SIGMA_P_MM = 50.0  # 位置先验标准差 mm，用于白化 (p-cur - p-imu)
IMU_PRIOR_SIGMA_Q_RAD = 0.03 # 旋转先验标准差 rad（约 1.7°），用于白化 so3(q*q_imu^{-1})


# IMU 残差权重（仅当 USE_IMU_AS_WEAK_PRIOR_ONLY=False 时用）；弱先验模式用 IMU_PRIOR_WEIGHT
IMU_WEIGHT = 0.01
VISUAL_WEIGHT = 15.0           # 视觉重投影因子权重
DEPTH_WEIGHT = 0.5            # 压力传感器深度因子权重
DVL_WEIGHT = 0.5              # DVL 速度因子权重




# 注：bias 更新后预积分未重算（ORB-SLAM3 会 SetNewBias 后重积分），若需可后续在滑动窗口优化后对窗口内预积分重算

# --------------- 滑动窗口与初始化 ---------------
INIT_MIN_FRAMES = 20          # 初始化最少有效 PnP 帧数
INIT_MAX_DT = 2.0             # 初始化时间跨度上限（秒）
SLIDING_WINDOW_SIZE = 5      # 滑动窗口关键帧数
KEYFRAME_EVERY_N = 1000000          # 每 N 帧插入关键帧（或按运动）
OPT_ITERATIONS = 5           # 每次滑动窗口优化迭代次数（SciPy）

# DVL 速度观测误差：仿真可能为 0，实际/鲁棒性应设非零，避免当完美测量
DVL_VELOCITY_SIGMA = 0.05     # 速度各分量标准差 (m/s)，非零表示不把 DVL 当零误差
# 滑动窗口与每帧优化均使用 SciPy least_squares（无 GTSAM 依赖）
# 滑动窗口优化放子进程可避免 GIL 竞争，主线程分割/PnP 不再被拖慢（推荐 True）
USE_ASYNC_OPT_IN_PROCESS = True  # True=子进程跑优化；False=同进程内线程（会与主线程抢 GIL）



# 每帧联合优化：重投影 + IMU（弱先验或预积分）。推荐 True + USE_IMU_AS_WEAK_PRIOR_ONLY=True 减震
USE_PER_FRAME_OPTIMIZATION = False
PER_FRAME_OPT_ITERATIONS = 5
PER_FRAME_OPT_VERBOSE = True   # True 时打印单帧优化是否执行、IMU 测量数、是否成功，便于确认
