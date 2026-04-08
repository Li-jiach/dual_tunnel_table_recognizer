import openpyxl
from openpyxl.utils import get_column_letter


def copy_worksheet(source_ws, target_wb,sheet_num):

    target_ws = target_wb.create_sheet(f'Sheet {sheet_num}')

    # 复制单元格样式
    copy_cells_with_styles(source_ws, target_ws)

    # 复制合并单元格
    copy_merged_ranges(source_ws, target_ws)

    # 复制行宽列高
    copy_dimensions(source_ws, target_ws)

    return target_ws


def copy_cells_with_styles(source_ws, target_ws):
    """复制单元格数据和样式"""
    for row in source_ws.iter_rows():
        for cell in row:
            target_cell = target_ws.cell(
                row=cell.row,
                column=cell.column,
                value=cell.value
            )

            # 复制样式（如果存在）
            if cell.has_style:
                copy_cell_style(cell, target_cell)
    return target_ws


def copy_cell_style(source_cell, target_cell):
    """复制单个单元格的样式"""
    # 复制字体
    if source_cell.font:
        target_cell.font = source_cell.font.__copy__()

    # 复制边框
    if source_cell.border:
        target_cell.border = source_cell.border.__copy__()

    # 复制填充
    if source_cell.fill:
        target_cell.fill = source_cell.fill.__copy__()

    # 复制数字格式
    target_cell.number_format = source_cell.number_format

    # 复制对齐方式
    if source_cell.alignment:
        target_cell.alignment = source_cell.alignment.__copy__()

def copy_merged_ranges(source_ws, target_ws):
    merged_ranges = list(source_ws.merged_cells.ranges)
    for merge in merged_ranges:
        min_col, min_row, max_col, max_row = openpyxl.utils.range_boundaries(str(merge))
        # 添加新合并区域
        target_ws.merge_cells(
            start_row=min_row,
            start_column=min_col,
            end_row=max_row,
            end_column=max_col
            )
    return target_ws

def copy_dimensions(source_ws, target_ws):
    """复制列宽和行高"""
    # 复制列宽
    for col in range(1, source_ws.max_column + 1):
        col_letter = get_column_letter(col)
        if col_letter in source_ws.column_dimensions:
            source_dim = source_ws.column_dimensions[col_letter]
            target_dim = target_ws.column_dimensions[col_letter]
            target_dim.width = source_dim.width
            target_dim.hidden = source_dim.hidden

    # 复制行高
    for row in range(1, source_ws.max_row + 1):
        if row in source_ws.row_dimensions:
            source_dim = source_ws.row_dimensions[row]
            target_dim = target_ws.row_dimensions[row]
            target_dim.height = source_dim.height
            target_dim.hidden = source_dim.hidden

    return target_ws
