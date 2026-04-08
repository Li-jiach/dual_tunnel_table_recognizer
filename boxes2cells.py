from typing import List, Dict, Tuple, Any
import numpy as np

def compute_area(box: List[int]) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def compute_intersection(box1: List[int], box2: List[int]) -> int:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    return compute_area([x1, y1, x2, y2])

def char_replacement(text):
    # 定义替换规则字典，未来发现更多识别错误可以更新
    replacement_rules = {
        'o':'0',
        'O':'0',
        '-': '1',
        '—': '1',
        '一': '1',
        '/': '1',
        '\\': '1',
        '=': '1',
        '|': '1',
        '！': '1',
        '!': '1',
        '(': '1',
        ')': '1',
        '（': '1',
        '）': '1',
        '工': '2',
        'Z': '2',
        'z': '2',
        'ユ': '2'
    }
    if text in replacement_rules:
        ocr_result = replacement_rules[text]
    else:
        ocr_result = text
    return ocr_result

def assign_texts_to_cells(
    rec_boxes: List[List[int]],
    rec_texts: List[str],
    cells_template: List[Dict[str, Any]],
    iob_threshold: float = 0.6,
    ioc_threshold: float = 0.25
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
    """
    将OCR结果分配到对应的单元格中。

    Returns:
        d_cells: [{'row': int, 'col': int, 'text': str, 'box': List[int]}]
        tbd_cells: List of cell dicts（原样拷贝）
        unmatched_box_indices: List of rec_box indices that matched nothing
    """
    from collections import defaultdict

    rec_texts = [char_replacement(text) for text in rec_texts]
    d_cell_map = defaultdict(list)  # key: (row, col) -> list of (text, box)
    tbd_cells = []
    tbd_cell_keys = set()
    unmatched_indices = []

    rec_areas = [compute_area(box) for box in rec_boxes]
    cell_boxes = [cell['wedged_bbox'] for cell in cells_template]
    cell_areas = [compute_area(b) for b in cell_boxes]

    for i, (box, text) in enumerate(zip(rec_boxes, rec_texts)):
        if not text or len(text.strip()) < 1 or rec_areas[i] == 0:
            unmatched_indices.append(i)
            continue

        matched_ioc_cells = []
        best_iob = 0
        best_cell = None

        for j, cell in enumerate(cells_template):
            cell_box = cell_boxes[j]

            # 粗略跳过完全不重合的框
            if box[0] > cell_box[2] or box[2] < cell_box[0] or \
               box[1] > cell_box[3] or box[3] < cell_box[1]:
                continue

            inter_area = compute_intersection(box, cell_box)
            if inter_area == 0:
                continue

            box_area = rec_areas[i]
            cell_area = cell_areas[j]

            # 除法后置
            if inter_area >= ioc_threshold * cell_area:
                matched_ioc_cells.append(cell)

            if inter_area >= iob_threshold * box_area and inter_area > best_iob:
                best_iob = inter_area
                best_cell = cell

        if len(matched_ioc_cells) > 1:
            for cell in matched_ioc_cells:
                key = (cell['row'] << 16) | cell['col']
                if key not in tbd_cell_keys:
                    tbd_cells.append(cell)
                    tbd_cell_keys.add(key)
        elif best_cell is not None:
            key = (best_cell['row'], best_cell['col'])
            d_cell_map[key].append((text, box))
        else:
            unmatched_indices.append(i)

    # 合并 d_cells 中属于同一个 cell 的多个 box 内容，按从上到下、左到右排序
    d_cells = []
    for (row, col), items in d_cell_map.items():
        sorted_items = sorted(items, key=lambda x: (x[1][1], x[1][0]))  # 按 ymin, xmin 排序
        merged_text = ''.join([t for t, _ in sorted_items])
        d_cells.append({
            'row': row,
            'col': col,
            'text': merged_text,
            'wedged_bbox': [
                min(b[0] for _, b in sorted_items),
                min(b[1] for _, b in sorted_items),
                max(b[2] for _, b in sorted_items),
                max(b[3] for _, b in sorted_items),
            ],
            'warp_bbox': next(
                cell['warp_bbox']
                for cell in cells_template
                if cell['row'] == row and cell['col'] == col
            )
        })

    return d_cells, tbd_cells, unmatched_indices

