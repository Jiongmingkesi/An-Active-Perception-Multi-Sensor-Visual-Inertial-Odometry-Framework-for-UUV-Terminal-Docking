# -*- coding: utf-8 -*-
"""
从 rosbag 同步读取：图像 + IMU + 深度
时间对齐策略：以图像时间戳为帧时间，收集该帧之前的最近 IMU 和对应时刻的深度
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional

try:
    import rosbag
    from cv_bridge import CvBridge
except ImportError:
    rosbag = None
    CvBridge = None


# 与 config 及参考代码一致
DEFAULT_IMAGE_TOPIC = "/D435i_camera/color/image_raw"
DEFAULT_IMU_TOPIC = "/example_auv/imu"
DEFAULT_DEPTH_TOPIC = "/example_auv/depth"
DEFAULT_DVL_TOPIC = "/example_auv/dvl"


@dataclass
class SyncedFrame:
    """一帧同步后的数据"""
    timestamp: float          # 帧时间（一般用图像时间戳）
    image: np.ndarray        # (H, W, 3) BGR
    depth_value: Optional[float]  # 压力传感器深度，UUV 相对水面（米），正=水下；无则为 None
    dvl_velocity_body: Optional[np.ndarray]  # DVL 速度 body 系 FRD (forward, right, down) m/s；无则为 None
    imu_since_prev: list     # 自上一帧以来的 IMU 测量 [(t, omega, acc), ...]
    encoding: str = "bgr8"


def _image_to_bgr(msg, bridge):
    if msg.encoding in ("bgr8", "rgb8"):
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    if bridge is not None:
        import cv2
        return bridge.imgmsg_to_cv2(msg, "bgr8")
    return None


def _dvl_velocity_from_msg(msg) -> Optional[np.ndarray]:
    """
    从 DVL 消息解析 body 系速度 (m/s)。
    FRD 约定：Forward = DVL.z, Right = -DVL.y, Down = DVL.x。
    """
    try:
        v = getattr(msg, "velocity", None)
        if v is None:
            return None
        vx = getattr(v, "x", 0.0) or 0.0
        vy = getattr(v, "y", 0.0) or 0.0
        vz = getattr(v, "z", 0.0) or 0.0
        # FRD: forward = DVL.z, right = -DVL.y, down = DVL.x
        v_forward = float(vz)
        v_right = -float(vy)
        v_down = float(vx)
        return np.array([v_forward, v_right, v_down], dtype=np.float64)
    except Exception:
        return None


def _depth_scalar_from_msg(msg) -> Optional[float]:
    """
    从压力/深度话题解析标量深度（米）。
    支持：std_msgs/Float64 (.data)、sensor_msgs/FluidPressure (压力 Pa 转深度 m)。
    """
    if hasattr(msg, "data") and isinstance(getattr(msg, "data", None), (int, float)):
        return float(msg.data)
    if hasattr(msg, "fluid_pressure"):
        # 海水约 1025 kg/m^3，深度 h = (p - p_atm) / (rho * g)
        p_atm = 101325.0
        rho_g = 1025.0 * 9.81
        return (float(msg.fluid_pressure) - p_atm) / rho_g
    return None


def _imu_to_body_if_needed(
    omega: np.ndarray, acc: np.ndarray, R_cam_to_body: Optional[np.ndarray]
) -> tuple:
    """若 R_cam_to_body 非空，将 omega/acc 从相机系转到 body 系；否则原样返回。"""
    if R_cam_to_body is None:
        return omega, acc
    return R_cam_to_body @ omega, R_cam_to_body @ acc


def read_synced_from_bag(
    bag_path: str,
    image_topic: str = DEFAULT_IMAGE_TOPIC,
    imu_topic: str = DEFAULT_IMU_TOPIC,
    depth_topic: Optional[str] = DEFAULT_DEPTH_TOPIC,
    max_imu_per_frame: int = 200,
    depth_time_tol: float = 0.02,
    imu_rotation_cam_to_body: Optional[np.ndarray] = None,
):
    """
    从 bag 按图像帧迭代，每帧产出 SyncedFrame：
    - image: 当前帧图像
    - depth: 与当前帧时间戳最近的深度（若时间差 ≤ depth_time_tol，否则不抓取）
    - imu_since_prev: 从上一帧图像到当前帧图像之间的所有 IMU 测量（已转为 body 系若指定 imu_rotation_cam_to_body）

    若 bag 里 IMU 在相机系，传入 3x3 的 R_B_C（camera→body），会先转到 body 系再写入。
    """
    if rosbag is None:
        raise ImportError("需要安装 rosbag 与 cv_bridge")

    bridge = CvBridge() if CvBridge else None
    imu_buffer = []
    last_image_t = None
    depth_topic = depth_topic or ""

    # 先收集所有图像、IMU、深度消息的时间戳，用于按时间顺序遍历
    with rosbag.Bag(bag_path, "r") as bag:
        topics = [image_topic]
        if imu_topic:
            topics.append(imu_topic)
        if depth_topic:
            topics.append(depth_topic)
        # 按时间顺序读
        for topic, msg, t in bag.read_messages(topics=topics):
            ts = msg.header.stamp.to_sec() if hasattr(msg.header.stamp, "to_sec") else t.to_sec()
            if topic == image_topic:
                frame = _image_to_bgr(msg, bridge)
                if frame is None:
                    continue
                # 收集 [last_image_t, ts) 之间的 IMU
                imu_since_prev = [x for x in imu_buffer if last_image_t is not None and last_image_t <= x[0] < ts]
                imu_since_prev = imu_since_prev[:max_imu_per_frame]
                yield SyncedFrame(
                    timestamp=ts,
                    image=frame,
                    depth_value=None,
                    dvl_velocity_body=None,
                    imu_since_prev=imu_since_prev,
                    encoding="bgr8",
                )
                last_image_t = ts
            elif topic == imu_topic:
                omega = np.array([
                    msg.angular_velocity.x,
                    msg.angular_velocity.y,
                    msg.angular_velocity.z,
                ], dtype=np.float64)
                acc = np.array([
                    msg.linear_acceleration.x,
                    msg.linear_acceleration.y,
                    msg.linear_acceleration.z,
                ], dtype=np.float64)
                omega, acc = _imu_to_body_if_needed(omega, acc, imu_rotation_cam_to_body)
                imu_buffer.append((ts, omega, acc))
            # 深度在“按时间流”里难以与图像严格对齐，下面用简化：单独缓存深度再匹配
        # 若需要深度，可先遍历一遍把深度按时间缓存，再在上面 yield 时查最近
    # 若希望带深度，可实现 read_synced_from_bag_with_depth：先读全深度帧再按 ts 匹配
    return


def read_synced_from_bag_with_depth(
    bag_path: str,
    image_topic: str = DEFAULT_IMAGE_TOPIC,
    imu_topic: str = DEFAULT_IMU_TOPIC,
    depth_topic: Optional[str] = DEFAULT_DEPTH_TOPIC,
    dvl_topic: Optional[str] = DEFAULT_DVL_TOPIC,
    max_imu_per_frame: int = 200,
    depth_time_tol: float = 0.02,
    dvl_time_tol: float = 0.02,
    imu_rotation_cam_to_body: Optional[np.ndarray] = None,
):
    """
    带压力深度 + DVL 对齐：以图像帧时间戳为基准，在 bag 里取时间最近的深度/DVL 消息。
    若与图像时间戳差距超过 depth_time_tol / dvl_time_tol，则该帧不抓取（depth_value / dvl 置为 None）。
    若 bag 里 IMU 在相机系，传入 imu_rotation_cam_to_body=R_B_C（3x3 camera→body），会先转到 body 系。
    """
    if rosbag is None or CvBridge is None:
        raise ImportError("需要 rosbag 与 cv_bridge")

    bridge = CvBridge()
    depth_list = []  # (ts, depth_value in meters)
    if depth_topic:
        with rosbag.Bag(bag_path, "r") as bag:
            for _, msg, _ in bag.read_messages(topics=[depth_topic]):
                try:
                    ts = msg.header.stamp.to_sec()
                except Exception:
                    ts = 0.0
                d = _depth_scalar_from_msg(msg)
                if d is not None:
                    depth_list.append((ts, d))

    dvl_list = []  # (ts, v_body (3,) FRD m/s)
    if dvl_topic:
        with rosbag.Bag(bag_path, "r") as bag:
            for _, msg, _ in bag.read_messages(topics=[dvl_topic]):
                try:
                    ts = msg.header.stamp.to_sec()
                except Exception:
                    ts = 0.0
                v = _dvl_velocity_from_msg(msg)
                if v is not None:
                    dvl_list.append((ts, v))

    imu_buffer = []
    last_image_t = None
    with rosbag.Bag(bag_path, "r") as bag:
        for topic, msg, t in bag.read_messages(topics=[image_topic, imu_topic] if imu_topic else [image_topic]):
            ts = msg.header.stamp.to_sec() if hasattr(msg.header.stamp, "to_sec") else t.to_sec()
            if topic == image_topic:
                frame = _image_to_bgr(msg, bridge)
                if frame is None:
                    continue
                imu_since_prev = [x for x in imu_buffer if last_image_t is not None and last_image_t <= x[0] < ts][:max_imu_per_frame]
                depth_value = None
                if depth_list:
                    best = min(depth_list, key=lambda x: abs(x[0] - ts))
                    if abs(best[0] - ts) <= depth_time_tol:
                        depth_value = best[1]
                dvl_velocity_body = None
                if dvl_list:
                    best_dvl = min(dvl_list, key=lambda x: abs(x[0] - ts))
                    if abs(best_dvl[0] - ts) <= dvl_time_tol:
                        dvl_velocity_body = best_dvl[1]
                yield SyncedFrame(
                    timestamp=ts,
                    image=frame,
                    depth_value=depth_value,
                    dvl_velocity_body=dvl_velocity_body,
                    imu_since_prev=imu_since_prev,
                    encoding="bgr8",
                )
                last_image_t = ts
            elif topic == imu_topic:
                omega = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=np.float64)
                acc = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z], dtype=np.float64)
                omega, acc = _imu_to_body_if_needed(omega, acc, imu_rotation_cam_to_body)
                imu_buffer.append((ts, omega, acc))
