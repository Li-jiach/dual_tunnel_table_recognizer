import openpyxl
import cv2
import numpy as np

from openpyxl.styles import Border, Side
from openpyxl.utils import get_column_letter


def excel_recreate(
        excel_name,
        rectangle_cells,
        wb,
        mids_dir,
        merge_tol=20
):
    ws = wb.create_sheet(title=excel_name)


    # =====================================================
    # 1. 从 rectangle_cells 中推断隐式表格线
    # =====================================================
    xs, ys = [], []
    for x, y, w, h in rectangle_cells:
        xs.extend([x, x + w])
        ys.extend([y, y + h])

    xs = sorted(xs)
    ys = sorted(ys)

    def merge_positions(vals, tol):
        merged = []
        for v in vals:
            if not merged or abs(v - merged[-1]) > tol:
                merged.append(v)
            else:
                merged[-1] = (merged[-1] + v) / 2
        return merged

    col_lines = merge_positions(xs, merge_tol)
    row_lines = merge_positions(ys, merge_tol)

    col_lines = sorted(col_lines)
    row_lines = sorted(row_lines)

    len_cols = len(col_lines)
    len_rows = len(row_lines)

    print(f"len_cols={len_cols}, len_rows={len_rows}")

    build_excel(ws, row_lines, col_lines)  # 构建单元格长宽及边框线

    # =====================================================
    # 2. 创建 ws 表格
    # =====================================================
    for r in range(1, len_rows):
        for c in range(1, len_cols):
            ws.cell(row=r, column=c, value=None)

    # =====================================================
    # 3. 基于 rectangle_cell 的逐 cell IoU 合并判断
    # =====================================================

    rows = len(row_lines) - 1
    cols = len(col_lines) - 1

    # 默认认为所有内部线都存在
    h_exist = [[1 for _ in range(cols)] for _ in range(rows)]
    v_exist = [[1 for _ in range(cols)] for _ in range(rows)]

    # 标记基础单元格是否已经被处理
    processed = [[False for _ in range(cols)] for _ in range(rows)]

    def cell_bbox(r, c):
        """第 r 行 c 列基础 cell 的 bbox（图像坐标）"""
        return (
            col_lines[c],
            row_lines[r],
            col_lines[c + 1],
            row_lines[r + 1]
        )

    def intersection_area(a, b):
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        if x2 <= x1 or y2 <= y1:
            return 0
        return (x2 - x1) * (y2 - y1)

    CELL_OCCUPY_RATIO = 0.5  # 单元格被 rectangle_cell 覆盖超过一半

    for x, y, w, h in rectangle_cells:
        rect_bbox = (x, y, x + w, y + h)

        # -------------------------------------------------
        # 1. 用中心点定位起始 cell
        # -------------------------------------------------
        cx = x + w / 2
        cy = y + h / 2

        start_r, start_c = None, None

        for r in range(rows):
            if row_lines[r] <= cy <= row_lines[r + 1]:
                start_r = r
                break

        for c in range(cols):
            if col_lines[c] <= cx <= col_lines[c + 1]:
                start_c = c
                break

        if start_r is None or start_c is None:
            continue

        # -------------------------------------------------
        # 2. 遍历 rectangle_cell 覆盖到的所有基础单元格
        # -------------------------------------------------

        # 先确定cell占据单元格范围
        r_start = None
        r_end = None

        for r in range(rows):
            if row_lines[r + 1] > y and row_lines[r] < y + h:
                if r_start is None:
                    r_start = r
                r_end = r

        c_start = None
        c_end = None

        for c in range(cols):
            if col_lines[c + 1] > x and col_lines[c] < x + w:
                if c_start is None:
                    c_start = c
                c_end = c

        # 对范围内的单元格进行全方位判断
        for r in range(r_start, r_end + 1):
            for c in range(c_start, c_end + 1):

                if processed[r][c]:
                    continue

                cb = cell_bbox(r, c)
                inter = intersection_area(rect_bbox, cb)
                cell_area = (cb[2] - cb[0]) * (cb[3] - cb[1])

                if cell_area <= 0:
                    continue

                ratio = inter / cell_area

                # -------------------------------------------------
                # 3. 覆盖率判断
                # -------------------------------------------------
                if ratio >= CELL_OCCUPY_RATIO:
                    processed[r][c] = True

                    # ---------- 横向合并：抹掉上方横线 ----------
                    if r > 0:
                        upper_cb = cell_bbox(r - 1, c)
                        upper_inter = intersection_area(rect_bbox, upper_cb)
                        upper_area = (upper_cb[2] - upper_cb[0]) * (upper_cb[3] - upper_cb[1])

                        if upper_area > 0 and upper_inter / upper_area >= CELL_OCCUPY_RATIO:
                            h_exist[r - 1][c] = 0

                    # ---------- 纵向合并：抹掉左侧竖线 ----------
                    if c > 0:
                        left_cb = cell_bbox(r, c - 1)
                        left_inter = intersection_area(rect_bbox, left_cb)
                        left_area = (left_cb[2] - left_cb[0]) * (left_cb[3] - left_cb[1])

                        if left_area > 0 and left_inter / left_area >= CELL_OCCUPY_RATIO:
                            v_exist[r][c - 1] = 0

    # =====================================================
    # 4. 合并单元格
    # =====================================================

    # 代表以判断过的单元格
    visited = [[False for _ in range(cols)] for _ in range(rows)]

    def expand_merge(r, c):
        r_end = r
        c_end = c

        # -------- 向右扩展 --------
        while c_end + 1 < cols and v_exist[r][c_end] == 0:
            c_end += 1

        # -------- 向下扩展（要求整行都能通） --------
        can_expand = True
        while can_expand and r_end + 1 < rows:
            for cc in range(c, c_end + 1):
                if h_exist[r_end][cc] != 0:
                    can_expand = False
                    break
            if can_expand:
                r_end += 1

        return r_end, c_end

    # 根据矩阵结果进行合并
    for r in range(rows):
        for c in range(cols):
            if visited[r][c]:
                continue

            r2, c2 = expand_merge(r, c)

            # 标记区域为已访问
            for rr in range(r, r2 + 1):
                for cc in range(c, c2 + 1):
                    visited[rr][cc] = True

            # Excel index 从 1 开始, 留出第一行给title
            if r != r2 or c != c2:
                ws.merge_cells(
                    start_row=r + 2,
                    end_row=r2 + 2,
                    start_column=c + 1,
                    end_column=c2 + 1
                )

    ws.merge_cells(
        start_row=1,
        end_row=1,
        start_column=1,
        end_column=c2 + 1
    )
    ws.merge_cells(
        start_row=r+2,
        end_row=r+2,
        start_column=1,
        end_column=c2 + 1
    )

    # =====================================================
    # 5. 用rectangle_cell 原值构建 cells_template，无视start和end
    # =====================================================

    cells_template = []

    # 直接使用worksheet重构模板
    merged_ranges = list(ws.merged_cells.ranges)

    for mr in merged_ranges:
        r1 = mr.min_row
        r2 = mr.max_row
        c1 = mr.min_col
        c2 = mr.max_col

        if r1 ==1 or r1 == len(xs):
            print(f"first {r1}")
            continue

        cells_template.append({
            "row": r1-1,
            "col": c1,
            "row_start": r1-1,
            "row_end": r2-1,
            "col_start": c1,
            "col_end": c2,
            "bbox": None,  # 后面可再映射回图像
            "text": ""
        })

    merged_cells_set = set()

    for mr in merged_ranges:
        for r in range(mr.min_row, mr.max_row + 1):
            for c in range(mr.min_col, mr.max_col + 1):
                merged_cells_set.add((r, c))

    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            if (r, c) in merged_cells_set:
                continue

            cells_template.append({
                "row": r-1,
                "col": c,
                "row_start": r-1,
                "row_end": r-1,
                "col_start": c,
                "col_end": c,
                "bbox": None,
                "text": ""
            })


    rows = len(row_lines) - 1
    cols = len(col_lines) - 1

    for x, y, w, h in rectangle_cells:
        bbox = (x, y, x + w, y + h)

        # 1. 用中心点定位落在哪个基础 cell

        cx = x + w / 2
        cy = y + h / 2

        hit_row = None
        hit_col = None

        for r in range(rows):
            if row_lines[r] <= cy <= row_lines[r + 1]:
                hit_row = r + 1  # Excel index
                break

        for c in range(cols):
            if col_lines[c] <= cx <= col_lines[c + 1]:
                hit_col = c + 1
                break

        if hit_row is None or hit_col is None:
            print(f"[WARN] center 未命中任何 cell: {bbox}")
            continue


        # 2. 根据 row_span / col_span 找所属的合并单元格

        target_cell = None

        for cell in cells_template:
            if (
                    cell["row_start"] <= hit_row <= cell["row_end"]
                    and cell["col_start"] <= hit_col <= cell["col_end"]
            ):
                target_cell = cell
                break

        if target_cell is None:
            print(f"[WARN] 未找到所属合并单元格: row={hit_row}, col={hit_col}")
            continue

        # 3. 写入到【左上角单元格】对应的 template
        if target_cell["bbox"] is None:
            target_cell["bbox"] = bbox
        else:
            # 如果真的出现多个 bbox，保留面积最大的
            old = target_cell["bbox"]
            old_area = (old[2] - old[0]) * (old[3] - old[1])
            new_area = w * h
            if new_area > old_area:
                target_cell["bbox"] = bbox

    for cell in cells_template:
        if cell["bbox"] is not None:
            continue

        # 直接存放数据，不再合并
        r1 = cell["row_start"] -1
        r2 = cell["row_start"]
        c1 = cell["col_start"] -1
        c2 = cell["col_start"]

        # 边界安全检查
        if (
                r1 < 0 or r2 >= len(row_lines)
                or c1 < 0 or c2 >= len(col_lines)
        ):
            print(f"[WARN] 行列越界，无法补 bbox: {cell}")
            continue

        x1 = int(col_lines[c1])
        x2 = int(col_lines[c2])
        y1 = int(row_lines[r1])
        y2 = int(row_lines[r2])

        # 过滤异常情况
        if x2 <= x1 or y2 <= y1:
            print(f"[WARN] 非法 bbox 尺寸，跳过: {cell}")
            continue

        cell["bbox"] = (x1, y1, x2, y2)

    visualize_lines_and_cells(  # 可视化
        row_lines,
        col_lines,
        rectangle_cells,
        cells_template,
        mids_dir,
        prefix=excel_name
    )

    return ws, cells_template, len(row_lines), len(col_lines), c2 + 1


# ------------------- 构建excel -------------------
def build_excel(ws, h_lines, v_lines, h_exist=None, v_exist=None):
    """
    根据隐式表格线构建 Excel 外观（行高、列宽、边框）

    参数:
        ws: openpyxl worksheet
        h_lines: row_lines（y 坐标）
        v_lines: col_lines（x 坐标）
        h_exist: 水平线是否存在 (len(h_lines)-1, len(v_lines)-1) or None
        v_exist: 垂直线是否存在 (len(h_lines)-1, len(v_lines)-1) or None
    """

    # =====================================================
    # 1. 行高 & 列宽（像素 → Excel 单位）
    # =====================================================

    SIZEUP_INDEX = max(h_lines[-1]-h_lines[0], v_lines[-1]-v_lines[0])  # 指定标准尺寸
    magnification = 500 / SIZEUP_INDEX

    for i in range(len(h_lines) - 1):
        px_h = h_lines[i + 1] - h_lines[i]
        ws.row_dimensions[i + 1].height = px_h * magnification

    for j in range(len(v_lines) - 1):
        px_w = v_lines[j + 1] - v_lines[j]
        ws.column_dimensions[get_column_letter(j + 1)].width = px_w / 5 * magnification

    # =====================================================
    # 2. 边框样式
    # =====================================================
    thin = Side(style="thin")
    none = Side(style=None)

    rows = len(h_lines) - 1
    cols = len(v_lines) - 1

    for r in range(rows):
        for c in range(cols):
            cell = ws.cell(row=r + 1, column=c + 1)

            # ---- 水平线 ----
            top = thin
            bottom = thin
            left = thin
            right = thin

            if h_exist is not None:
                if not h_exist[r][c]:
                    bottom = none

            if v_exist is not None:
                if not v_exist[r][c]:
                    right = none

            cell.border = Border(
                left=left,
                right=right,
                top=top,
                bottom=bottom
            )


# ---------------------- 可视化 -----------------------------
import matplotlib
matplotlib.use("Agg")    # 不显示图像

import matplotlib.pyplot as plt
from pathlib import Path


def visualize_lines_and_cells(
        row_lines,
        col_lines,
        rectangle_cells,
        cells_template,
        mids_dir,
        prefix="table"
):
    mids_dir = Path(mids_dir)
    mids_dir.mkdir(parents=True, exist_ok=True)

    xmin, xmax = col_lines[0], col_lines[-1]
    ymin, ymax = row_lines[0], row_lines[-1]

    # =====================================================
    # 1️⃣ 仅网格线
    # =====================================================
    fig, ax = plt.subplots(figsize=(10, 8))

    for y in row_lines:
        ax.plot([xmin, xmax], [y, y], linewidth=1)

    for x in col_lines:
        ax.plot([x, x], [ymin, ymax], linewidth=1)

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Grid Lines")

    plt.savefig(mids_dir / f"{prefix}_grid_lines.png", dpi=200)
    plt.close(fig)

    # =====================================================
    # 2️⃣ 原始 rectangle_cells
    # =====================================================
    fig, ax = plt.subplots(figsize=(10, 8))

    for x, y, w, h in rectangle_cells:
        ax.add_patch(
            plt.Rectangle(
                (x, y),
                w,
                h,
                fill=False,
                linewidth=1.5
            )
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.set_aspect("equal")
    ax.set_title("Rectangle Cells (Raw)")

    plt.savefig(mids_dir / f"{prefix}_rectangle_cells.png", dpi=200)
    plt.close(fig)

    # =====================================================
    # 3️⃣ 映射到网格后的 cell（cells_template）
    # =====================================================
    fig, ax = plt.subplots(figsize=(10, 8))

    for cell in cells_template:
        r1 = cell["row_start"] - 1
        r2 = cell["row_end"]
        c1 = cell["col_start"] - 1
        c2 = cell["col_end"]

        if r2 >= len(row_lines) or c2 >= len(col_lines):
            continue

        x1 = col_lines[c1]
        x2 = col_lines[c2]
        y1 = row_lines[r1]
        y2 = row_lines[r2]

        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                linewidth=2
            )
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.set_aspect("equal")
    ax.set_title("Cells After Grid Mapping")

    plt.savefig(mids_dir / f"{prefix}_cells_template.png", dpi=200)
    plt.close(fig)

    # =====================================================
    # 4️⃣ 全部叠加（最终调试用）
    # =====================================================
    fig, ax = plt.subplots(figsize=(10, 8))

    # grid
    for y in row_lines:
        ax.plot([xmin, xmax], [y, y], linewidth=1, alpha=0.4)

    for x in col_lines:
        ax.plot([x, x], [ymin, ymax], linewidth=1, alpha=0.4)

    # raw bbox
    for x, y, w, h in rectangle_cells:
        ax.add_patch(
            plt.Rectangle(
                (x, y),
                w,
                h,
                fill=False,
                linewidth=1,
                alpha=0.6
            )
        )

    # mapped cell
    for cell in cells_template:
        r1 = cell["row_start"] - 1
        r2 = cell["row_end"]
        c1 = cell["col_start"] - 1
        c2 = cell["col_end"]

        if r2 >= len(row_lines) or c2 >= len(col_lines):
            continue

        x1 = col_lines[c1]
        x2 = col_lines[c2]
        y1 = row_lines[r1]
        y2 = row_lines[r2]

        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                linewidth=2
            )
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.set_aspect("equal")
    ax.set_title("Overlay: Grid + Raw + Final")

    plt.savefig(mids_dir / f"{prefix}_overlay_all.png", dpi=200)
    plt.close(fig)

    print(f"[VIS] visualization saved to {mids_dir}")
