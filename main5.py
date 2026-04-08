import os
import time

import cv2
import openpyxl
import traceback
import copy
import numpy as np
from pathlib import Path
from PIL import Image
from collections import defaultdict

# 导入评查主逻辑和预处理逻辑
from initialize import initialize
from folder2path import folder2path
from adjust_gamma import advanced_preprocessing
from warp_img import warp_img
from peak_detect import peak_detect, clean_fake_peaks
from CNN_test import *
from directional_unet_test import *
from get_cell_content import has_text, get_cell_content, test_whole_image, box_match_cell
from wedge_cells import arrange_cells_on_background
from boxes2cells import assign_texts_to_cells
from excel_recreate import excel_recreate, save_temp_template


def process_pdf_task(imgs_folder_path: str):
    try:

        page_start = time.time()
        run_dir = initialize(imgs_folder_path)
        final_results_dir = Path(imgs_folder_path)
        imgs_dir = run_dir / 'imgs'
        mids_dir = run_dir / 'mids'
        results_dir = run_dir / 'results'

        imgs_path_list = folder2path(imgs_dir, imgs_folder_path)

        print('starting processing imgs...')

        # 模型加载
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = UNetLineDetector(out_channels=2)
        model.load_state_dict(torch.load("line_model.pth", map_location=DEVICE))
        model.to(DEVICE)
        model.eval()

        wb_output = openpyxl.Workbook()
        default_sheet = wb_output.active
        wb_output.remove(default_sheet)

        for page_num, img_path in enumerate(imgs_path_list, 1):
            basename = os.path.basename(img_path)
            image = cv2.imread(img_path)
            gamma_img = advanced_preprocessing(image)  # 黑白处理
            print("gamma preprocess done ")

            # 模型粗略预测结构
            height, width = gamma_img.shape[:2]

            h_test, v_test = cnn_test(
                model,
                gamma_img,
                device=DEVICE,
                img_size=(1024, 1024),
                threshold=0.5,
                save_path=mids_dir / f"cnn_{basename}"
            )

            h_lines = cv2.HoughLinesP(h_test, 1, np.pi / 180,
                                      threshold=100,
                                      minLineLength=width / 10,
                                      maxLineGap=width / 10)

            v_lines = cv2.HoughLinesP(v_test, 1, np.pi / 180,
                                      threshold=100,
                                      minLineLength=height / 10,
                                      maxLineGap=height / 10)

            warped = warp_img(image, h_lines, v_lines)

            cv2.imwrite(mids_dir / f"warped_{basename}", warped)
            print('[image warp completed]')

            model_start = time.time()
            h_result, v_result = hv_unet_inference(
                model=model,
                img_path=mids_dir / f"warped_{basename}",
                device=DEVICE,
                img_size=(1024, 1024),
                threshold=0.1,
                save_dir=mids_dir
            )
            model_end = time.time()
            print("model spend time: ", model_end - model_start)

            h_peaks, v_peaks = peak_detect(warped, basename, mids_dir)  # 粗略找到峰值
            print('[peak detection completed]')

            cleaned_h_peaks, cleaned_v_peaks = clean_fake_peaks(
                h_result,
                v_result,
                h_peaks,
                v_peaks,
                warped,
                mids_dir,
                basename)

            cleaned_h_peaks = sorted(set(map(int, cleaned_h_peaks)))
            cleaned_v_peaks = sorted(set(map(int, cleaned_v_peaks)))

            # 返回 worksheet + cells
            ws, cells_template = excel_recreate(
                excel_name=f"sheet {page_num}",
                h_path=mids_dir / f"cnn_{basename}_h.png",
                v_path=mids_dir / f"cnn_{basename}_v.png",
                h_peaks=cleaned_h_peaks,
                v_peaks=cleaned_v_peaks,
                wb=wb_output  # 直接往最终 workbook 里写
            )

            # 读取表格template样式
            save_temp_template(mids_dir / f"cnn_{basename}_h.png", mids_dir / f"cnn_{basename}_v.png",
                               cleaned_h_peaks,
                               cleaned_v_peaks)

            # 表格识别
            wedged_cells = cells_template

            # 提取所有cells真值
            for cell in cells_template:
                cell['warp_bbox'] = cell['bbox'].copy()

            # 在 warped 图上绘制cell提取结果
            warped_tmp = copy.deepcopy(warped)
            for cell in cells_template:
                xmin, ymin, xmax, ymax = cell['bbox']
                cv2.rectangle(warped_tmp, (int(xmin), int(ymin)), (int(xmax), int(ymax)), color=(255, 0, 0),
                              thickness=2,
                              lineType=cv2.LINE_AA)

            ocr_rounds = 0
            cell_matrix = [[1 for _ in range(len(cleaned_v_peaks))] for _ in range(len(cleaned_h_peaks))]
            print('[boxes - cells assignment completed]')
            all_skipped = []  # 记录本轮未识别出的cell
            prev_skipped = []  # 记录上一轮未识别出的cell

            while True:
                current_cells = []
                for cell in all_skipped + wedged_cells:
                    r = cell['row'] - 1
                    c = cell['col'] - 1

                    # 检查cell是否有内容
                    xmin, ymin, xmax, ymax = map(int, cell['bbox'])
                    if xmin < xmax and ymin < ymax:
                        ymin = max(0, ymin)
                        ymax = min(warped.shape[0], ymax)
                        xmin = max(0, xmin)
                        xmax = min(warped.shape[1], xmax)
                        cell_region = warped[ymin:ymax, xmin:xmax]
                        if isinstance(cell_region, np.ndarray):
                            img_pil = Image.fromarray(cv2.cvtColor(cell_region, cv2.COLOR_BGR2RGB))
                        else:
                            img_pil = cell_region
                        # 检查cell是否有内容
                        cropped_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                        text_threshold = 0.01 * cell_matrix[r][c]
                        text_bool, score = has_text(cropped_cv, text_threshold,
                                                    cell_matrix[cell['row']][cell['col']])
                        if text_bool:
                            cell_matrix[r][c] += 1
                            cell['bbox'] = cell['warp_bbox']  # 🔥 强制还原
                            current_cells.append(cell)

                all_skipped = []

                wedged_img, wedged_cells, new_skipped = arrange_cells_on_background(warped, current_cells,
                                                                                    ocr_rounds, mids_dir,
                                                                                    max_cells_per_round=50)

                print('OCR model processing...')
                result = test_whole_image(wedged_img, 99, 99)
                rec_boxes = result['rec_boxes']
                rec_texts = result['rec_texts']

                # 在 wedged 图上绘制识别结果
                warped_tmp = copy.deepcopy(wedged_img)

                for cell in rec_boxes:
                    xmin, ymin, xmax, ymax = cell
                    cv2.rectangle(warped_tmp,
                                  (int(xmin), int(ymin)),
                                  (int(xmax), int(ymax)),
                                  color=(255, 255, 0), thickness=3, lineType=cv2.LINE_AA)

                d_cells, tbd_cells, unmatched = assign_texts_to_cells(rec_boxes, rec_texts, wedged_cells)
                print('[cells detect completed]')

                valid_cells = []
                invalid_cells = []

                for cell in d_cells:
                    # 判断ocr结果是否引入了边框
                    wedged_bbox = list(map(int, cell['wedged_bbox']))
                    is_outside = True

                    for box in rec_boxes:
                        rec_bbox = [int(round(v)) for v in box]

                        if box_match_cell(
                                wedged_bbox,
                                rec_bbox,
                                min_inside_ratio=0.7,
                                x_tol_ratio=-0.05
                        ):
                            is_outside = False
                            break

                    if is_outside:
                        row = cell['row']
                        col = cell['col']
                        print(f'row{row}, col{col} is outside the bounding box')
                        invalid_cells.append(cell)
                    else:
                        # 展示结果
                        row = cell['row']
                        col = cell['col']
                        content = cell['text']
                        print(f'row{row}, col{col},content {content}')
                        ws.cell(row=row, column=col, value=content)

                        # 写入表格
                        valid_cells.append(cell)

                # --- 绘制ocr结果图像 ---
                cv2.imwrite(str(mids_dir / f'wedged_{page_num}_{ocr_rounds}.png'), warped_tmp)

                wedged_cells = [
                    cell for cell in wedged_cells
                    if not any(
                        (cell['row'] == matched_cell['row']) and
                        (cell['col'] == matched_cell['col'])
                        for matched_cell in d_cells
                    )
                ]

                # 本轮未识别的 cell
                remaining_cells = []

                remaining_cells.extend(new_skipped)
                remaining_cells.extend(tbd_cells)
                remaining_cells.extend(unmatched)

                if len(wedged_cells) == 0 and len(remaining_cells) == 0:
                    print(f'[INFO] All cells recognized at round {ocr_rounds}, break')
                    break

                # wedged_cells 转换为 warped坐标
                next_round_cells = []
                for wedged_cell in wedged_cells:
                    for cell in current_cells:
                        if cell['row'] == wedged_cell['row'] and cell['col'] == wedged_cell['col']:
                            next_round_cells.append(cell)
                            break
                wedged_cells = next_round_cells

                MAX_OCR_ROUNDS = 10
                if ocr_rounds >= MAX_OCR_ROUNDS:
                    print('[WARN] OCR rounds exceeded, force break')
                    break

                all_skipped.extend(new_skipped)

                if prev_skipped == all_skipped:
                    print(f'[INFO] All cells unrecognized at round {ocr_rounds}, break')
                    break

                prev_skipped = all_skipped

                ocr_rounds += 1

            # 开始对未识别成功的cell进行单独ocr
            print(f'[{len(wedged_cells)} tbd_cells content recog started]')
            for cell in wedged_cells:
                row = cell['row']
                col = cell['col']
                bbox = [int(round(i)) for i in cell['warp_bbox']]
                xmin, ymin, xmax, ymax = bbox
                cell_img = warped[ymin:ymax, xmin:xmax]

                if xmax - xmin < 5 or ymax - ymin < 5: continue
                cv2.imwrite(str(results_dir / f"page{page_num}_{row}_{col}.jpg"), cell_img)
                content = get_cell_content(cell_img, row, col)
                rec_text = content.get('rec_text', [])
                content = ''.join(rec_text) if isinstance(rec_text, list) else str(rec_text)
                print(f'row{row}, col{col},content {content}')
                try:
                    ws.cell(row=row, column=col, value=content)
                except AttributeError as e:
                    if "'MergedCell' object attribute 'value' is read-only" in str(e):
                        continue
                    else:
                        raise  # 重新抛出其他AttributeError

            page_end = time.time()
            print(f'page {page_num} ocr time: {page_end - page_start}')
            print('[cell content recog completed]')

            xlsx_path = (results_dir / "result_excel").with_suffix('.xlsx')
            wb_output.save(xlsx_path)

    except Exception as e:
        error_info = traceback.format_exc()
        print(error_info)


if __name__ == '__main__':
    folder_path = r"/data3/yc/pdf2excel/pdf2excel/core2/test_imgs"
    process_pdf_task(folder_path)
