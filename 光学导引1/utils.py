# -*- coding: utf-8 -*-
"""Geometry helpers for LAM-Net features and PnP reprojection checks."""
import numpy as np
import cv2


def get_theta(aa, bb):
    """Angle (degrees) of the vector from point bb to aa, in (-90, 90]."""
    x = aa[0] - bb[0]
    y = aa[1] - bb[1]
    if np.abs(x) <= 0.001:
        x += 0.001
    theta = np.arctan(y / x) * 180.0 / np.pi
    if np.abs(np.abs(theta) - 90.0) < 0.01:
        theta = 90.0
    return theta


def get_theta_matrix_np(points):
    """Upper-triangular pairwise angle matrix of shape (N, N)."""
    n = points.shape[0]
    arr_theta = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            arr_theta[i, j] = get_theta(points[i], points[j])
    return arr_theta


def get_distance_matrix_np(points):
    """Pairwise Euclidean distance matrix of shape (N, N)."""
    n = points.shape[0]
    arr_distance = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            arr_distance[i, j] = np.linalg.norm(points[i] - points[j])
    return arr_distance


def scale_reset_np(points, dis_init):
    """
    Normalize a 2D point set: translate by the point nearest to the origin,
    scale so that the maximum pairwise distance equals ``dis_init``,
    then shift into the first quadrant.
    """
    arr_distance = get_distance_matrix_np(points)
    max_value = np.max(arr_distance)
    norms = np.linalg.norm(points, axis=1)
    min_index = np.argmin(norms)
    scaled = (points - points[min_index]) * dis_init / max_value
    min_x = np.min(scaled[:, 0])
    min_y = np.min(scaled[:, 1])
    return scaled - np.array([min_x, min_y])


def project_verify(rvec, tvec, dist_coeffs, K, points_3d):
    """Project 3D object points into the image using OpenCV ``projectPoints``."""
    points_3d = np.asarray(points_3d)
    point_2d = cv2.projectPoints(
        points_3d.T,
        np.asarray(rvec),
        np.asarray(tvec),
        np.asarray(K),
        np.asarray(dist_coeffs),
    )[0].squeeze()
    return point_2d
