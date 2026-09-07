# -*- coding: utf-8 -*-
"""Luminance-aware adaptive segmentation of the 8-lamp array."""
import math
import cv2
import numpy as np
import brightness_inference

# Cap candidate count so the O(n^2) distance matrix cannot explode on noisy frames.
MAX_CANDIDATES_FOR_DIST = 24


def _compute_dis_mat_vectorized(points):
    """Vectorized pairwise distance matrix."""
    P = np.asarray(points, dtype=np.float64)
    n = P.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    dx = P[:, 0:1] - P[:, 0:1].T
    dy = P[:, 1:2] - P[:, 1:2].T
    return np.sqrt(dx * dx + dy * dy)


def Segmentation_vice(img, k=0.9, b=0, min_area=None):
    """
    Args:
        img: BGR image
        k, b: overridden by the brightness-level lookup table
        min_area: unused; area thresholds are computed dynamically
    Returns:
        imgpoints: fitted lamp centers
        img_seg: binary mask used for debugging
        t, tf: reserved (always 0 in the single-array pipeline)
    """
    k_b_brightness_levels = np.array([
        [0.85, 0.30],
        [0.70, 0.40],
        [0.55, 0.50],
        [0.40, 0.55],
    ])

    try:
        level_idx = brightness_inference.predict_brightness(img)
    except Exception as e:
        print("Brightness prediction failed, using level 0: {}".format(e))
        level_idx = 0

    level_idx = int(np.clip(level_idx, 0, len(k_b_brightness_levels) - 1))
    k = k_b_brightness_levels[level_idx, 0]
    b = k_b_brightness_levels[level_idx, 1]

    img2 = img.copy()
    h, w = img.shape[:2]
    total_pixels = h * w

    roi_mask_height = int(h * 0.15)
    img2[0:roi_mask_height, :] = 0

    gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    gray_max = np.max(gray)
    gray_th = gray_max * k
    _, thresh = cv2.threshold(gray, gray_th, 255, cv2.THRESH_BINARY)

    img_seg = cv2.medianBlur(thresh, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    img_seg = cv2.morphologyEx(img_seg, cv2.MORPH_OPEN, kernel)

    center = []
    valid_contours = []
    limit_max_area = total_pixels / 100.0

    contours, _ = cv2.findContours(img_seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        all_areas = [cv2.contourArea(c) for c in contours]
        max_area_found = max(all_areas) if all_areas else 0
        limit_min_area_dynamic = max_area_found / 4.0
    else:
        limit_min_area_dynamic = 0

    limit_circularity2 = min((limit_min_area_dynamic / 20), 0.5)
    limit_circularity = max(limit_circularity2, 0.4)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (limit_min_area_dynamic < area < limit_max_area):
            cv2.drawContours(img_seg, [cnt], -1, 0, thickness=-1)
            continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)
        if radius == 0:
            cv2.drawContours(img_seg, [cnt], -1, 0, thickness=-1)
            continue

        circularity = area / (math.pi * (radius ** 2))
        if circularity > limit_circularity:
            center.append([x, y])
            valid_contours.append(cnt)
        else:
            cv2.drawContours(img_seg, [cnt], -1, 0, thickness=-1)

    t = 0
    tf = 0
    indexed_center = [{'pt': pt, 'original_idx': idx} for idx, pt in enumerate(center)]

    if len(indexed_center) > MAX_CANDIDATES_FOR_DIST:
        areas = np.array([
            cv2.contourArea(valid_contours[item['original_idx']]) for item in indexed_center
        ])
        top_idx = np.argsort(-areas)[:MAX_CANDIDATES_FOR_DIST]
        final_candidates = [indexed_center[i] for i in top_idx]
    else:
        final_candidates = indexed_center

    candidate_points = [x['pt'] for x in final_candidates]

    if len(candidate_points) <= 8:
        imgpoints = np.array(candidate_points) if candidate_points else np.empty((0, 2), dtype=np.float64)
    else:
        Distance_mat = _compute_dis_mat_vectorized(candidate_points)
        bb = np.sum(Distance_mat, axis=1)
        c = np.argsort(bb)
        keep_indices = c[:8]
        drop_indices = c[8:]
        imgpoints = np.array([candidate_points[i] for i in keep_indices])
        for idx in drop_indices:
            original_idx = final_candidates[idx]['original_idx']
            cv2.drawContours(img_seg, [valid_contours[original_idx]], -1, 0, thickness=-1)

    return imgpoints, img_seg, t, tf
