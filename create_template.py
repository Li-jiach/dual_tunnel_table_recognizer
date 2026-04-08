def create_template(
    h_peaks,
    v_peaks,
    sheet_name="sheet1"
):
    """
    根据横线和竖线坐标生成 cell 模板

    h_peaks: list[int]  横线 y 坐标
    v_peaks: list[int]  竖线 x 坐标

    return: list[dict]
    """

    # 1. 排序（非常重要）
    h_peaks = sorted(h_peaks)
    v_peaks = sorted(v_peaks)

    cells = []

    num_rows = len(h_peaks) - 1
    num_cols = len(v_peaks) - 1

    for r in range(num_rows):
        y_top = h_peaks[r]
        y_bottom = h_peaks[r + 1]

        for c in range(num_cols):
            x_left = v_peaks[c]
            x_right = v_peaks[c + 1]

            cell = {
                "sheet": sheet_name,
                "row": r + 1,      # 行号从 1 开始（更符合表格语义）
                "col": c + 1,      # 列号从 1 开始
                "rowspan": 1,
                "colspan": 1,
                'grid_bbox': (r, c, r + 1, c + 1),
                "bbox": [
                    float(x_left),
                    float(y_top),
                    float(x_right),
                    float(y_bottom)
                ]
            }

            cells.append(cell)

    return cells
