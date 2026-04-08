import os
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks


def peak_detect(
    h_bin,
    v_bin,
    image,
    output_dir,
    basename,
    min_line_ratio=0.01,
    min_dist_ratio=0.005
):
    """
    从 UNet 输出的二值 mask 中检测横向 / 纵向线条峰值

    参数:
        h_bin: 横线 mask (H, W), uint8, 0/255
        v_bin: 竖线 mask (H, W), uint8, 0/255
        min_line_ratio: 一行/列中最少线条像素比例
        min_dist_ratio: 峰值最小间距比例

    返回:
        h_peaks: 横线位置 (y)
        v_peaks: 竖线位置 (x)
    """

    assert h_bin.ndim == 2 and v_bin.ndim == 2

    H, W = h_bin.shape

    # ---------- 1. 投影（直接用 mask） ----------
    h_proj = np.sum(h_bin > 0, axis=1)   # (H,)
    v_proj = np.sum(v_bin > 0, axis=0)   # (W,)

    # ---------- 2. 自适应阈值 ----------
    h_thresh = max(5, int(W * min_line_ratio))
    v_thresh = max(5, int(H * min_line_ratio))

    h_min_dist = max(5, int(H * min_dist_ratio))
    v_min_dist = max(5, int(W * min_dist_ratio))

    # ---------- 3. 峰值检测（不使用 prominence） ----------
    h_peaks, _ = find_peaks(
        h_proj,
        height=h_thresh,
        distance=h_min_dist
    )

    v_peaks, _ = find_peaks(
        v_proj,
        height=v_thresh,
        distance=v_min_dist
    )

    # =========================================================
    # 4. 可视化
    # =========================================================
    vis = image.copy()

    # 横线（红）
    for y in h_peaks:
        cv2.line(vis, (0, int(y)), (W, int(y)), (0, 0, 255), 1)

    # 纵线（绿）
    for x in v_peaks:
        cv2.line(vis, (int(x), 0), (int(x), H), (0, 255, 0), 2)


    # =========================================================
    # 5. 保存
    # =========================================================
    save_path = output_dir / f"{basename}_hv_peaks.jpg"
    cv2.imwrite(str(save_path), vis)

    return h_peaks.astype(np.int32), v_peaks.astype(np.int32)


def detect_cells_from_lines(h_result, v_result, mids_dir, basename):

    # 1. fuse lines
    grid = cv2.bitwise_or(h_result, v_result)

    # 2. morphology close
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    grid_closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 3. invert
    cell_mask = (grid_closed == 0).astype(np.uint8) * 255

    # 4. connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        cell_mask, connectivity=4
    )

    H, W = cell_mask.shape
    img_area = H * W
    print(f"img_size: {img_area},height: {H},width: {W}")

    cells = []

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]

        if w < 10 or h < 10:  # 根据长宽的筛选规则
            continue

        cells.append((x, y, w, h))

    # 仅保留最小粒度的 cell
    cells = sorted(cells, key=lambda c: c[2] * c[3])
    cells = filter_outer_cells(cells)

    # 5. visualization
    vis = cv2.cvtColor(cell_mask, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in cells:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imwrite(str(mids_dir / f"{basename}_cells.png"), vis)

    return cells


def filter_outer_cells(cells):
    """
    只保留最小 cell（不包含其他 cell）
    """
    keep = [True] * len(cells)

    areas = [w*h for (_, _, w, h) in cells]

    for i in range(len(cells)):
        for j in range(len(cells)):
            if i == j:
                continue

            # 只在 i 比 j 大的情况下判断
            if areas[i] <= areas[j]:
                continue

            if contains(cells[i], cells[j]):
                keep[i] = False
                break

    return [c for k, c in zip(keep, cells) if k]



def contains(a, b, eps=1):
    """
    a 是否严格包含 b
    a, b: (x, y, w, h)
    """
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b

    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    return (
        ax1 <= bx1 + eps and
        ay1 <= by1 + eps and
        ax2 >= bx2 - eps and
        ay2 >= by2 - eps
    )
