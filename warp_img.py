import os
import json
import cv2
import numpy as np
from glob import glob


def warp_img(img, h_lines, v_lines):
    # 处理图像
    cleaned_img = pre_processing(img)
    h, w = cleaned_img.shape

    # 处理线条，找到矫正点
    all_lines = np.concatenate([h_lines, v_lines], axis=0)
    points = extract_all_line_points(all_lines)
    src_pts = find_four_edge_points(points, h, w)
    warped_img = rectify_image(cleaned_img, src_pts)

    return warped_img


def pre_processing(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 自适应Gamma校正
    mean = np.mean(gray)
    if mean < 1e-3:  # 处理全黑图像
        return gray

    gamma = np.log(128) / np.log(mean / 255) if (mean / 255) > 0.1 else 2.0
    gamma_adjusted = adjust_gamma(gray, gamma)

    return gamma_adjusted


def adjust_gamma(image, gamma=1.0):
    """增强数值稳定性的Gamma校正"""
    # 限制gamma范围
    gamma = max(min(gamma, 3.0), 0.8)
    inv_gamma = 1.0 / gamma

    # 安全计算查表
    with np.errstate(divide='ignore', invalid='ignore'):
        lut = ((np.arange(256) / 255.0) ** inv_gamma) * 255

    # 处理异常值
    lut = np.nan_to_num(lut).clip(0, 255).astype("uint8")
    return cv2.LUT(image, lut)


def find_four_edge_points(points, height, width):
    """
    从大量点中找到最靠近图像边缘的四个点
    并按 [tl, tr, br, bl] 顺序返回
    """
    # 1. 数据格式标准化：转为numpy数组，确保浮点型
    points = np.array(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points必须是Nx2的数组（每行是(x,y)坐标）")
    if len(points) < 4:
        raise ValueError("点集数量必须不少于4个")

    # 2. 定义图像的四个角落坐标
    corners = np.array([
        [0, 0],  # 左上角落 (tl_corner)
        [width - 1, 0],  # 右上角落 (tr_corner)
        [width - 1, height - 1],  # 右下角落 (br_corner)
        [0, height - 1]  # 左下角落 (bl_corner)
    ], dtype=np.float32)

    # 3. 计算每个点到四个角落的欧氏距离
    # 距离矩阵：shape为 (点数量, 4)，每行是该点到四个角落的距离
    distances = np.zeros((len(points), 4), dtype=np.float32)
    for i, corner in enumerate(corners):
        distances[:, i] = np.linalg.norm(points - corner, axis=1)

    # 4. 为每个角落找到距离最近的点
    edge_points = []
    for i in range(4):
        # 找到距离第i个角落最近的点的索引
        min_idx = np.argmin(distances[:, i])
        edge_points.append(points[min_idx])

    # 5. 转为numpy数组并按顺时针顺序整理
    edge_points = np.array(edge_points, dtype=np.float32)

    return order_points_clockwise(edge_points)


def order_points_clockwise(pts):
    """
    输入: (4,2)
    输出: [tl, tr, br, bl]
    """
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect


def extract_all_line_points(lines):
    points = []

    for line in lines:
        line = line.squeeze()
        p1, p2 = (line[0], line[1]), (line[2], line[3])
        points.append(tuple(p1))
        points.append(tuple(p2))

    return np.array(points, dtype=np.float32)  # (N, 2)


def rectify_image(image, src_pts):
    h, w = image.shape[:2]

    if len(src_pts) < 4:
        raise ValueError("Not enough line points")

    # ===== 1. 目标矩形 =====
    min_x, min_y = np.min(src_pts, axis=0)
    max_x, max_y = np.max(src_pts, axis=0)

    min_x, min_y = int(min_x), int(min_y)
    max_x, max_y = int(max_x), int(max_y)

    dst_pts = np.array([
        [min_x, min_y],
        [max_x, min_y],
        [max_x, max_y],
        [min_x, max_y],
    ], dtype=np.float32)

    # ===== 2. 透视变换 =====
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(
        image,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )

    # ===== 3. 主区域 mask =====
    main_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(main_mask, dst_pts.astype(np.int32), 255)

    # ===== 4. 上横条 =====
    top_strip = warped.copy()
    top_mask = np.zeros((h, w), dtype=np.uint8)
    if min_y > 0:
        top_mask[0:min_y, :] = 255
    top_strip[top_mask == 0] = 255

    # ===== 5. 下横条 =====
    bottom_strip = warped.copy()
    bottom_mask = np.zeros((h, w), dtype=np.uint8)
    if max_y < h:
        bottom_mask[max_y:h, :] = 255
    bottom_strip[bottom_mask == 0] = 255

    return warped, top_strip, bottom_strip
