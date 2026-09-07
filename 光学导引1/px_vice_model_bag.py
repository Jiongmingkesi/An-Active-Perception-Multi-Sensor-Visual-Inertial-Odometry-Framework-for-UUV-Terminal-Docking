# -*- coding: utf-8 -*-
"""LAM-Net: topological lamp-ID matching from an 80-D geometric feature vector."""
import os
import copy
import cv2
import numpy as np
import torch

from utils import get_theta_matrix_np, get_distance_matrix_np, scale_reset_np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LAMNET_PATH = os.path.join(_THIS_DIR, "8Lamp_bag_best.pt")

_model = None
VERBOSE = False


def _load_lamnet():
    global _model
    if _model is None:
        if not os.path.isfile(LAMNET_PATH):
            raise FileNotFoundError("LAM-Net weights not found: {}".format(LAMNET_PATH))
        model = torch.jit.load(LAMNET_PATH, map_location="cpu")
        model.eval()
        _model = model
    return _model


def px_vice(imgpoints):
    """
    Assign IDs to 8 unordered image points using LAM-Net.

    Returns:
        ordered_points: (8, 2) detections sorted by predicted lamp ID
        predicted_ids: (8,) IDs aligned with the original detection order after sort
        b_error: True if the lowest assignment confidence is below 0.3
    """
    if VERBOSE:
        print("[LAM-Net] matching 8 lamp detections")

    model_inputs = np.array([])
    imgpoints = np.array(imgpoints)
    center_distorted = copy.deepcopy(imgpoints)
    center = copy.deepcopy(imgpoints)
    numclass = 8
    numclass_use = 8

    fx, fy, cx, cy = 462.4, 462.4, 320, 240
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    dist_coeffs = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

    undistorted_points = cv2.undistortPoints(
        np.array(center).reshape(-1, 1, 2), K, dist_coeffs, P=K
    )
    center = undistorted_points.squeeze()

    imgpoints_rescale = scale_reset_np(center, 936)

    arr_theta = get_theta_matrix_np(imgpoints_rescale)
    arr_distance = get_distance_matrix_np(imgpoints_rescale)
    list_distance_sum = np.sum(arr_distance, axis=1)
    arr_distance_sum = np.array(list_distance_sum, dtype=np.float32)
    sort_distancesum = np.argsort(arr_distance_sum)
    index_distance = np.zeros(numclass_use)
    for j in range(len(imgpoints_rescale)):
        index_distance[sort_distancesum[j]] = j

    model_inputs = np.append(model_inputs, imgpoints_rescale.flatten())
    model_inputs = np.append(model_inputs, index_distance.flatten())
    for i in range(arr_distance.shape[0] - 1):
        model_inputs = np.append(model_inputs, arr_distance[i, i + 1:].flatten())
    for i in range(arr_theta.shape[0] - 1):
        model_inputs = np.append(model_inputs, arr_theta[i, i + 1:].flatten())

    model = _load_lamnet()
    model_inputs_use = torch.from_numpy(np.expand_dims(model_inputs, axis=0)).float()
    with torch.no_grad():
        outputs = model(model_inputs_use)

    outputs = outputs.to(torch.float)
    batch_size = 1
    predicted_valid = torch.zeros(batch_size, numclass_use)
    outputs = torch.softmax(outputs, dim=-1)

    last_largest_value = None
    for _ in range(numclass_use):
        outputs_reshape = outputs.view(-1, numclass_use * numclass)
        max_indices = outputs_reshape.argmax(dim=1)
        last_largest_value = torch.gather(
            outputs_reshape, 1, max_indices.unsqueeze(1)
        ).squeeze()
        for j in range(batch_size):
            row_indices = max_indices[j] // numclass
            col_indices = max_indices[j] % numclass
            predicted_valid[j, row_indices] = col_indices
            outputs[j, row_indices, :] = 0
            outputs[j, :, col_indices] = 0

    predicted_valid = predicted_valid.int()
    index_center = predicted_valid.squeeze()
    sort_index = np.argsort(index_center)
    index_center_new = np.array(index_center[sort_index])
    center_new_real = np.array(center_distorted[sort_index])

    b_error = (last_largest_value < 0.3)
    if VERBOSE:
        print("b_error:", b_error, last_largest_value)

    return center_new_real, index_center_new, b_error
