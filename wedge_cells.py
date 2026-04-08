import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from operator import itemgetter


def arrange_cells_on_background(warped, cells, ocr_rounds, save_dir, max_cells_per_round=None):
    # 预处理单元格数据并计算宽高
    processed_cells = []
    max_width = 0
    max_height = 0

    for cell in cells:
        xmin, ymin, xmax, ymax = map(int, cell['bbox'])
        width = xmax - xmin
        height = ymax - ymin
        if width <= 0 or height <= 0:
            continue
        if width > max_width:
            max_width = width
        if height > max_height:
            max_height = height
        processed_cells.append({
            'orig_cell': cell,
            'width': width,
            'height': height,
            'img': warped[ymin:ymax, xmin:xmax],
            'status': 'PENDING'  # 新增
        })
    cell_spacing = max(80 + 5 * ocr_rounds, 100)

    total_height = sum(c['height'] for c in processed_cells)
    estimated_rows = len(processed_cells) // 5 + 1

    if ocr_rounds == 0:
        bg_height = min(
            total_height + estimated_rows * cell_spacing,
            3072
        )
    else:
        bg_height = min(
            total_height + estimated_rows * cell_spacing,
            2048
        )

    # 确定正方形背景尺寸（在img较短边长、cell最大宽度、cell最大高度中取最大值）
    h, w = warped.shape[:2]
    bg_width = max(min(w, h), max_width, max_height)

    # 创建白色背景
    background = np.ones((bg_height, bg_width, 3), dtype=np.uint8) * 255

    # 按高度降序排序
    processed_cells.sort(key=lambda x: -x['height'])

    # 行管理数据结构
    rows = []
    max_height = 0  # 记录最大高度
    skipped_cells = []

    heights = [c['height'] for c in processed_cells]
    if not processed_cells:
        return warped, [], cells

    max_row_height = int(np.percentile(heights, 90))
    placed_count = 0  # 计算放置的cell数量

    for cell_data in processed_cells:
        width = cell_data['width']
        height = cell_data['height']
        img = cell_data['img']

        # 跳过过小的单元格
        if img.shape[0] < 20 or img.shape[1] < 20:
            cell_data['status'] = 'SKIPPED'
            skipped_cells.append(cell_data['orig_cell'])
            continue

        # 尝试找到最佳行（剩余宽度最小但能容纳）
        best_row = None
        min_remaining = float('inf')

        for row in rows:
            if height > row['height']:
                continue  # 高于行高的 cell 不允许进该行

            remaining = bg_width - row['current_x'] - cell_spacing
            if remaining >= width:
                if remaining < min_remaining:
                    min_remaining = remaining
                    best_row = row

        # 如果找到合适的行
        if best_row is not None:
            x = best_row['current_x'] + cell_spacing
            y = best_row['y']

            # 严格检查是否超出背景边界
            if x + width > bg_width or y + height > bg_height:
                cell_data['status'] = 'SKIPPED'
                skipped_cells.append(cell_data['orig_cell'])
                continue

            if len(img.shape) == 2:
                # 灰度 → BGR
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            background[y:y + height, x:x + width] = img

            # 更新行信息
            best_row['current_x'] = x + width

            # 更新单元格坐标
            updated_cell = {
                'row': cell_data['orig_cell']['row'],
                'col': cell_data['orig_cell']['col'],
                'wedged_bbox': [x, y, x + width, y + height],
                'warp_bbox': cell_data['orig_cell']['warp_bbox'],
            }
        else:
            # 创建新行
            if rows:
                new_y = rows[-1]['y'] + rows[-1]['height'] + cell_spacing
            else:
                new_y = 0

            # 严格检查垂直空间（不能超过方形高度）
            if new_y + height > bg_height:
                skipped_cells.append(cell_data['orig_cell'])
                print(f"Cell skipped (no vertical space in square background)")
                continue

            # 放置图像
            x = 0
            y = new_y
            if len(img.shape) == 2:
                # 灰度 → BGR
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            background[y:y + height, x:x + width] = img

            # 添加新行
            new_row = {
                'y': y,
                'height': height,
                'current_x': x + width
            }
            rows.append(new_row)

            # 更新单元格坐标
            updated_cell = {
                'row': cell_data['orig_cell']['row'],
                'col': cell_data['orig_cell']['col'],
                'wedged_bbox': [x, y, x + width, y + height],
                'warp_bbox': cell_data['orig_cell']['warp_bbox'],
            }

            cell_data['updated_cell'] = updated_cell
            cell_data['status'] = 'PLACED'
            placed_count += 1

        # 更新最大高度（不超过方形尺寸）
        current_cell_bottom = y + height
        if current_cell_bottom > max_height:
            max_height = min(current_cell_bottom, bg_height)

        cell_data['updated_cell'] = updated_cell
        cell_data['status'] = 'PLACED'
        placed_count += 1

        if max_cells_per_round is not None and placed_count >= max_cells_per_round:
            print(f"[INFO] Reached max_cells_per_round = {max_cells_per_round}")

            # 剩余 cell 全部标记为 skipped（留给下一轮）
            remaining_cells = processed_cells[
                              processed_cells.index(cell_data) + 1:
                              ]
            for rem in remaining_cells:
                if rem['status'] == 'PENDING':
                    rem['status'] = 'SKIPPED'
                    skipped_cells.append(rem['orig_cell'])
            break

    # 裁切背景到最大高度+30像素（不超过正方形尺寸）
    if rows:
        crop_bottom = min(max_height + 30, bg_height)
        background = background[:crop_bottom, :]

    updated_cells = [
        data['updated_cell']
        for data in processed_cells
        if 'updated_cell' in data
    ]

    # ===== 保存本轮 wedge 结果 =====
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 1. 原始 background
        cv2.imwrite(
            str(save_dir / f"wedge_{ocr_rounds}_raw.png"),
            background
        )

        # 2. 画 bbox 的 debug 图
        debug_img = background.copy()
        for cell in updated_cells:
            x1, y1, x2, y2 = map(int, cell['wedged_bbox'])
            cv2.rectangle(
                debug_img,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )
            cv2.putText(
                debug_img,
                f"{cell['row']},{cell['col']}",
                (x1 + 2, y1 + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 0, 0),
                1
            )

        cv2.imwrite(
            str(save_dir / f"wedge_r{ocr_rounds}_cells{len(updated_cells)}_skip{len(skipped_cells)}.png"),
            debug_img
        )

    return background, updated_cells, skipped_cells
