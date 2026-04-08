import cv2
import numpy as np


def remove_warped_lines(
    warped,
    new_corners,
    cleaned_h_peaks,
    cleaned_v_peaks,
    peak_tol=15,
    diff_tol=10,
    max_thickness=12,
):
    """
    强化版表格线去除：
    - 更强的方向性增强
    - 更低的 Hough 阈值
    - 更短的最小线长
    - 仍严格受 peaks 约束
    """

    out = warped.copy()
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    h, w = gray.shape

    # 表格尺寸
    table_w = int(np.linalg.norm(np.array(new_corners[0]) - np.array(new_corners[1])))
    table_h = int(np.linalg.norm(np.array(new_corners[1]) - np.array(new_corners[2])))

    # ======================================================
    # 1️⃣ 横向线处理（增强版）
    # ======================================================

    # —— 更激进的横向增强
    blur_h = cv2.GaussianBlur(gray, (51, 3), 0)

    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 3))
    morph_h = cv2.morphologyEx(
        blur_h,
        cv2.MORPH_CLOSE,
        kernel_h,
        iterations=3
    )

    # 二值化让线条更“硬”
    _, bin_h = cv2.threshold(
        morph_h, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    edges_h = cv2.Canny(bin_h, 30, 120)

    lines_h = cv2.HoughLinesP(
        edges_h,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=int(0.1 * table_w),
        maxLineGap=3
    )

    if lines_h is not None:
        for peak_y in cleaned_h_peaks:
            candidates = []

            for line in lines_h:
                x1, y1, x2, y2 = line[0]

                # 必须近似水平
                if abs(y1 - y2) > diff_tol:
                    continue

                # 必须落在 peak 附近
                if abs(y1 - peak_y) <= peak_tol and abs(y2 - peak_y) <= peak_tol:
                    candidates.append((x1, y1, x2, y2))

            if not candidates:
                continue

            # 决定擦哪一条
            if peak_y < h / 2:
                y_draw = min(min(y1, y2) for _, y1, _, y2 in candidates)
            else:
                y_draw = max(max(y1, y2) for _, y1, _, y2 in candidates)

            cv2.line(
                out,
                (0, y_draw),
                (w - 1, y_draw),
                (200, 200, 255),
                thickness=max_thickness
            )

    # ======================================================
    # 2️⃣ 纵向线处理（增强版）
    # ======================================================

    blur_v = cv2.GaussianBlur(gray, (3, 51), 0)

    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 35))
    morph_v = cv2.morphologyEx(
        blur_v,
        cv2.MORPH_CLOSE,
        kernel_v,
        iterations=3
    )

    _, bin_v = cv2.threshold(
        morph_v, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    edges_v = cv2.Canny(bin_v, 30, 120)

    lines_v = cv2.HoughLinesP(
        edges_v,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=int(0.1 * table_h),
        maxLineGap=3
    )

    if lines_v is not None:
        for peak_x in cleaned_v_peaks:
            candidates = []

            for line in lines_v:
                x1, y1, x2, y2 = line[0]

                # 必须近似垂直
                if abs(x1 - x2) > diff_tol:
                    continue

                if abs(x1 - peak_x) <= peak_tol and abs(x2 - peak_x) <= peak_tol:
                    candidates.append((x1, y1, x2, y2))

            if not candidates:
                continue

            if peak_x < w / 2:
                x_draw = min(min(x1, x2) for x1, _, x2, _ in candidates)
            else:
                x_draw = max(max(x1, x2) for x1, _, x2, _ in candidates)

            cv2.line(
                out,
                (x_draw, 0),
                (x_draw, h - 1),
                (200, 200, 255),
                thickness=max_thickness
            )

    return out
