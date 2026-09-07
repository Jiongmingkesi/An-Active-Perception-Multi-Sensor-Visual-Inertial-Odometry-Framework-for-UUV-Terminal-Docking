# -*- coding: utf-8 -*-
"""PnP pose from ordered lamp-array observations."""
import math
import cv2
import numpy as np

from utils import project_verify


def _is_rotation_matrix(R):
    Rt = np.transpose(R)
    should_be_identity = np.dot(Rt, R)
    I = np.identity(3, dtype=R.dtype)
    return np.linalg.norm(I - should_be_identity) < 1e-6


def rot2euler(R):
    """Rotation matrix to XYZ Euler angles in degrees."""
    assert _is_rotation_matrix(R)
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(R[2, 1], R[2, 2]) * 180 / np.pi
        y = math.atan2(-R[2, 0], sy) * 180 / np.pi
        z = math.atan2(R[1, 0], R[0, 0]) * 180 / np.pi
    else:
        x = math.atan2(-R[1, 2], R[1, 1]) * 180 / np.pi
        y = math.atan2(-R[2, 0], sy) * 180 / np.pi
        z = 0
    return np.array([x, y, z])


def pnp_vice(imgPoints, rvec_guess, tvec_guess):
    fx, fy, cx, cy = 462.4, 462.4, 320, 240
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    distCoeffs = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

    objPoints = np.array(
        [
            [20, 150 + 120, 0],
            [20, 150 - 120, 0],
            [120, 150 - 120, 0],
            [220, 150 - 120, 0],
            [220, 150 + 120, 0],
            [120, 150 + 60, 0],
            [20, 150, 0],
            [220, 150, 0],
        ],
        dtype=np.float64,
    )
    imgPoints = np.array(imgPoints)

    if rvec_guess is None:
        success, rvec, tvec = cv2.solvePnP(
            objPoints, imgPoints, K, distCoeffs, flags=cv2.SOLVEPNP_SQPNP
        )
    else:
        success, rvec, tvec = cv2.solvePnP(
            objPoints,
            imgPoints,
            K,
            distCoeffs,
            rvec=rvec_guess,
            tvec=tvec_guess,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

    R_c_w, _ = cv2.Rodrigues(rvec)
    R_w_c = R_c_w.T
    P_oc = np.dot(-R_w_c, tvec)
    x_world, y_world, z_world = P_oc[0][0], P_oc[1][0], P_oc[2][0]
    roll, pitch, yaw = rot2euler(R_w_c)
    result_pnp = [x_world, y_world, z_world, roll, pitch, yaw]

    point_pro = project_verify(rvec, tvec, distCoeffs, K, objPoints)
    distances = np.sqrt(np.sum((point_pro - imgPoints) ** 2, axis=1))
    max_distance = np.max(distances)

    max_distance_real = 0.0
    for i in range(len(imgPoints)):
        for j in range(i + 1, len(imgPoints)):
            dist = np.sqrt(np.sum((imgPoints[i] - imgPoints[j]) ** 2))
            max_distance_real = max(max_distance_real, dist)

    b_project_err = False
    if (max_distance >= 18 and (max_distance >= 0.08 * max_distance_real)) or not success:
        print("Unreliable PnP reprojection")
        b_project_err = True

    return result_pnp, b_project_err, rvec, tvec
