import copy
import os
import time
from pathlib import Path

import cv2
import numpy as np
import openpyxl


def template_reshape(cells_template, peaks, values, ws):
    """
    更新表格模板数据

    Args:
        cells_template: 原始单元格模板数据
        peaks: 检测到的新峰值数据
        ws: Excel模板数据

    Returns:
        更新后的模板数据
    """
    # 如果同时有超过连续两行没有bbox，则放入一个记录与peak对应
    # 如果同时有超过连续两行没有bbox，则放入一个记录与peak对应
    # 获取所有行的y坐标并去重排序
    unique_coords = set()

    # 如果同时有超过连续两行没有bbox，则放入一个记录与peak对应
    # 如果同时有超过连续两行没有bbox，则放入一个记录与peak对应
    row_num = cells_template[0]['row']  # 起始行号可能是2
    row_span = cells_template[0]['rowspan']

    cells_template = sorted(cells_template, key=lambda x: x['row'])  # 根据行号排序
    prev_bottom = None

    for cell in cells_template:
        current_row = cell['row']

        # 检测行号跳跃（跳过超过1行）
        # 注意：行号从2开始，所以 row_num=2, current_row=4 表示跳过了行3
        if current_row > row_num + row_span + 1:
            # 在跳跃位置插入标记
            if prev_bottom is not None:
                # 计算插入位置：上一行底部 + 1
                insert_pos = prev_bottom + 1
                unique_coords.add(insert_pos)
                print(f"检测到行号跳跃: {row_num} -> {current_row}, 插入标记位置: {insert_pos}")

        # 添加当前单元格的边界坐标
        top_y = cell['bbox'][1]
        bottom_y = cell['bbox'][3]
        unique_coords.add(top_y)
        unique_coords.add(bottom_y)

        # 更新状态
        row_num = current_row
        prev_bottom = bottom_y

    unique_sorted_rows = sorted(unique_coords)

    # 对于某些表格，会出现意外将表尾文字当成一行的情况，需要删除不合理的线条
    if len(unique_sorted_rows) + 1 == len(peaks):
        # 找出值最小的峰值（最可能是表尾文字）
        min_value_index = np.argmin(values)
        value_to_remove = peaks[min_value_index]

        # 从peaks中删除这个值
        if value_to_remove is not None:
            peaks = np.delete(peaks, np.where(peaks == value_to_remove))
            print(f"Removed tail line at position {value_to_remove} with value {values[min_value_index]:.1f}")


    # 创建映射字典：旧坐标 -> 新峰值
    mapping_dict = dict(zip(unique_sorted_rows, peaks[:len(unique_sorted_rows) + 1]))

    print(mapping_dict)

    # 更新单元格的y坐标
    for cell in cells_template:
        bbox = cell['bbox']
        try:
            bbox[1] = mapping_dict[bbox[1]]
            bbox[3] = mapping_dict[bbox[3]]
        except KeyError as e:
            print(f"Warning: No projection of {e}.")

    # 处理多余峰值数据
    if len(unique_sorted_rows) < len(peaks):
        print(f'processing {len(peaks) - len(unique_sorted_rows)} additional peaks')
        num = len(peaks) - cells_template[-1]['row']

        # 记录需要复制的起始行号
        src_min_row = ws.max_row - num
        src_max_row = ws.max_row - 1

        # 先拿走最后一行，不做复制
        last_row_data = []
        for col in range(1, ws.max_column + 1):
            cell = ws.cell(row=src_max_row + 1, column=col)
            last_row_data.append({
                'value': cell.value,
                'style': cell._style,
                'number_format': cell.number_format
            })

        # 复制所有合并区域
        merged_ranges = list(ws.merged_cells.ranges)

        for merge in merged_ranges:
            min_col, min_row, max_col, max_row = openpyxl.utils.range_boundaries(str(merge))
            # 对最后一行进行拆分
            if min_row == src_max_row + 1 and max_row == src_max_row + 1:
                ws.unmerge_cells(str(merge))
                continue

        for merge in merged_ranges:
            min_col, min_row, max_col, max_row = openpyxl.utils.range_boundaries(str(merge))
            if min_row >= src_min_row:
                offset = num
                # 添加新合并区域
                ws.merge_cells(
                    start_row=min_row + offset,
                    start_column=min_col,
                    end_row=max_row + offset,
                    end_column=max_col
                )

        # 复制单元格数据和样式
        pos = src_min_row
        cell = []
        for row in ws.iter_rows(min_row=src_min_row, max_row=src_max_row):
            new_row_num = pos + num
            for cell in row:
                # 创建新单元格
                new_cell = ws.cell(
                    row=new_row_num,
                    column=cell.column,
                    value=cell.value
                )
                # 复制所有格式和内容
                new_cell._style = copy.deepcopy(cell._style)
                rd = cell.parent.row_dimensions[cell.row]
                new_cell.parent.row_dimensions[new_cell.row].height = rd.height
                if isinstance(cell, openpyxl.cell.cell.MergedCell):
                    continue  # 跳过合并单元格
                new_cell.value = cell.value
            pos += 1

        # 放回最后一行
        insert_row = src_max_row + num + 1  # 计算插入位置
        ws.insert_rows(insert_row)

        for col, data in enumerate(last_row_data, start=1):
            new_cell = ws.cell(row=insert_row, column=col)
            new_cell.value = data['value']
            new_cell._style = data['style']
            rd = cell.parent.row_dimensions[cell.row]
            new_cell.parent.row_dimensions[new_cell.row].height = rd.height
            new_cell.number_format = data['number_format']

        # 将新增的n行复制到模板末尾
        copied_bboxes = [copy.deepcopy(cell) for cell in cells_template
                         if cell['bbox'][3] in [int(y) for y in peaks][-2 * num:-num]]
        for cell in copied_bboxes:
            index = np.where(peaks == cell['bbox'][1])[0]
            cell['bbox'][1] = int(peaks[index + num].item())
            cell['row'] = cell['row'] + num
            index = np.where(peaks == cell['bbox'][3])[0]
            cell['bbox'][3] = int(peaks[index + num].item())
        cells_template.extend(copied_bboxes)

    return cells_template, ws


if __name__ == '__main__':
    # 图像及存放结果的地址
    img_path = r"D:\workplace\Projects\Pdf2excel\Pdf2excel\imgs\P1-0918-images-2"
    mids_dir = r'D:\workplace\pdf2excel\pdf2excel\core\morphed'

    # 表头检测
    head = "生物多样性影响穗期害虫危害性调查记录表"
    rotate = "270"

    # 图像读取和旋转
    img = cv2.imread(img_path)
    img = fix_rotate(img, rotate)

    # 角点检测
    basename = os.path.basename(img_path)
    corners = get_corners(img, basename, mids_dir)

    # 工作表读取
    templates_folder = r'D:\workplace\pdf2excel\templates'
    xlsx_template = (Path(templates_folder) / head / head).with_suffix('.xlsx')
    wb = openpyxl.load_workbook(xlsx_template)
    ws = wb.worksheets[0]

    # 模板读取
    dst_corners, cells_template = extract_template(head)
    warped = warp(img, corners, dst_corners)

    peaks = peak_detect(warped, head, basename, mids_dir)

    reshaped_cells_template, reshaped_ws_template = template_reshape(cells_template, peaks, ws)

    if ws.title in wb.sheetnames:
        del wb[ws.title]
    wb._add_sheet(reshaped_ws_template)  # 使用内部方法

    print(reshaped_cells_template)

    wb.save(f'{mids_dir}/{basename}.xlsx')

    t1 = time.time()
    for cell in reshaped_cells_template:
        row = cell['row']
        if row < 33:
            continue
        col = cell['col']
        bbox = [int(round(i)) for i in cell['bbox']]
        xmin, ymin, xmax, ymax = bbox
        cell_img = warped[ymin:ymax, xmin:xmax]
        content = get_cell_content(cell_img, row, col)
        print(content)
        rec_text = content.get('rec_text', [])
        content = ''.join(rec_text) if isinstance(rec_text, list) else str(rec_text)
        print(f'row {row}, col {col}, content {content}')
        ws.cell(row=row, column=col, value=content)
