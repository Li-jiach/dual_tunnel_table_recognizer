from collections import Counter

import requests
import os
import time
import math
from pathlib import Path
import numpy as np
import cv2
from io import BytesIO
from PIL import Image


def char_replacement(text):
    # 定义替换规则字典，未来发现更多识别错误可以更新
    replacement_rules = {
        'D': '0',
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


def get_cell_content(img, row, col, contrast_alpha=1.0):
    start_time = time.time()
    # 第一次识别
    response = test_single_cell_image(img, row, col, contrast_alpha=contrast_alpha)  # 修正变量名

    if not response.get('success'):
        return {
            'success': False,
            'row': row,
            'col': col,
            'error': response.get('error'),
            'response_time': time.time() - start_time
        }

    # 收集所有识别结果 (修正缩进，移出if块)
    all_results = []
    if 'rec_text' in response:
        all_results.append(response['rec_text'])

    # # 对比度增强识别
    # if contrast_alpha == 1.0:
    #     res = test_single_cell_image(img, row, col, contrast_alpha=1.1)
    #     if res.get('success') and 'rec_text' in res:
    #         all_results.append(res['rec_text'])
    #
    # if len(all_results) == 2 and all_results[0] != all_results[1]:
    #     res = test_single_cell_image(img, row, col, contrast_alpha=1.2)
    #     if res.get('success') and 'rec_text' in res:
    #         all_results.append(res['rec_text'])

    # 递归展平列表
    def flatten(nested_list):
        for item in nested_list:
            if isinstance(item, (list, tuple)):
                yield from flatten(item)
            elif item and isinstance(item, str):  # 过滤空字符串
                yield item

    # 展平所有结果
    flat_results = list(flatten(all_results))

    # 安全统计频率
    if not flat_results:
        return {
            'success': True,
            'row': row,
            'col': col,
            'rec_text': "",
            'response_time': time.time() - start_time,
            'all_results': all_results
        }

    count = Counter(flat_results)
    most_common = count.most_common(1)
    final_text = most_common[0][0] if most_common else ""

    # 查找包含最终文本的最上层结果
    target_list = next(
        (lst for lst in all_results
         if any(item == final_text for item in flatten(lst))),
        all_results[0] if all_results else []  # 默认使用第一个结果
    )

    # 连接结果并应用字符替换
    rec_text = "".join(
        str(item) for item in target_list
        if isinstance(item, (str, int, float))
    )

    ocr_result = char_replacement(rec_text) if rec_text else ""

    return {
        'success': True,
        'row': row,
        'col': col,
        'rec_text': ocr_result,
        'response_time': time.time() - start_time,
        'all_results': all_results  # 调试用，可选
    }


import cv2
import numpy as np
from functools import lru_cache

# 预设高斯核尺寸（可根据实际需求调整）
PRESET_SIZES = {
    'square': (64, 64),  # 正方形
    'wide': (128, 32),  # 横向长条
    'tall': (32, 128),  # 纵向长条
    'extreme_wide': (256, 16),  # 极端横向长条
    'extreme_tall': (16, 256)  # 极端纵向长条
}


# 使用缓存存储预计算的高斯核
@lru_cache(maxsize=5)
def get_preset_gaussian_kernel(kernel_type):
    """获取预设的高斯核"""
    w, h = PRESET_SIZES[kernel_type]

    # 固定sigma比例
    sigma_x = w / 10
    sigma_y = h / 10

    # 生成高斯核
    y = np.linspace(-(h - 1) / 2., (h - 1) / 2., h)
    x = np.linspace(-(w - 1) / 2., (w - 1) / 2., w)
    xx, yy = np.meshgrid(x, y)
    kernel = np.exp(-0.5 * (np.square(xx) / sigma_x ** 2 + np.square(yy) / sigma_y ** 2))
    return kernel / kernel.sum()


def select_kernel_type(w, h):
    """根据长宽比选择最接近的预设核类型"""
    h = h if h != 0 else 1
    aspect_ratio = w / h

    if aspect_ratio > 6:
        return 'extreme_wide'
    elif aspect_ratio > 4:
        return 'wide'
    elif aspect_ratio < 1 / 6:
        return 'extreme_tall'
    elif aspect_ratio < 1 / 4:
        return 'tall'
    else:
        return 'square'


def has_text(image, threshold, rounds=1):
    """优化后的文本检测函数"""
    try:
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)

        # 获取图像尺寸
        h, w = gray.shape

        # 裁切边缘5像素（防止边缘噪声干扰）
        cropped = gray[5:h - 5, 5:w - 5]  # 裁掉上下左右各5像素
        h_cropped, w_cropped = cropped.shape  # 更新尺寸

        # 选择最接近的预设核类型
        kernel_type = select_kernel_type(w_cropped, h_cropped)
        target_w, target_h = PRESET_SIZES[kernel_type]

        # 将图像缩放到目标尺寸
        resized = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # 自适应阈值处理
        thresh = cv2.adaptiveThreshold(resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 8)

        # 形态学优化
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        morphed = cv2.dilate(morphed, dilate_kernel, iterations=1)

        # 获取预设高斯核
        gaussian_kernel = get_preset_gaussian_kernel(kernel_type)

        # 计算加权分数
        weighted_pixels = morphed * gaussian_kernel
        score = np.sum(weighted_pixels) / (255 * np.sum(gaussian_kernel))

        # 针对极端长条形区域进行定向膨胀
        if kernel_type == 'extreme_wide' and rounds == 0 or kernel_type == 'extreme_tall' and rounds == 0:
            score = 0.03   # 最多允许进入三次

        # score *= min(1 + math.log(max(h, w) / min(h, w)), 2)
        return score > threshold, score
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'response_time': 0
        }


def box_match_cell(
        cell_bbox,
        rec_bbox,
        min_inside_ratio=0.6,
        x_tol_ratio=0.1,
):
    """
    判断 rec_bbox 是否“属于” cell_bbox

    判定逻辑：
    1. 横向中心必须落在 cell 横向范围（允许一定比例容差）
    2. bbox 与 cell 的交集面积 / bbox 面积 ≥ min_inside_ratio
    """

    cxmin, cymin, cxmax, cymax = cell_bbox
    rxmin, rymin, rxmax, rymax = rec_bbox

    # -------- 0️⃣ bbox合法性 --------
    rec_w = max(0, rxmax - rxmin)
    rec_h = max(0, rymax - rymin)
    if rec_w == 0 or rec_h == 0:
        return False

    rec_area = rec_w * rec_h

    # -------- 1️⃣ 横向中心判断（软约束） --------
    cell_w = cxmax - cxmin
    x_tol = cell_w * x_tol_ratio

    rec_x_center = (rxmin + rxmax) / 2

    if not (cxmin - x_tol <= rec_x_center <= cxmax + x_tol):
        return False

    # -------- 2️⃣ 计算交集面积 --------
    ixmin = max(cxmin, rxmin)
    iymin = max(cymin, rymin)
    ixmax = min(cxmax, rxmax)
    iymax = min(cymax, rymax)

    inter_w = max(0, ixmax - ixmin)
    inter_h = max(0, iymax - iymin)
    inter_area = inter_w * inter_h

    inside_ratio = inter_area / rec_area

    # -------- 3️⃣ 面积占比判断 --------
    if inside_ratio < min_inside_ratio:
        return False

    return True


def test_single_cell_image(img, row, col, server_url="http://localhost:8801/cellocr", contrast_alpha=1.0):
    """测试单个图片文件，调用cellocr接口"""
    try:
        start_time = time.time()

        # 转换为PIL Image格式
        if isinstance(img, np.ndarray):
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            img_pil = img

        # 转换为OpenCV格式
        cropped_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        contrast_cv = cv2.convertScaleAbs(cropped_cv, alpha=contrast_alpha)

        # # 显示二值化图像
        # cv2.imshow("Binary Image", contrast_cv)
        # cv2.waitKey(0)  # 按任意键关闭窗口
        # cv2.destroyAllWindows()

        # 应用文字检测
        has_word, score = has_text(cropped_cv)

        # 如果没有检测到文字，直接返回空结果
        if not has_word:
            return {'success': True, 'rec_text': ''}

        success, encoded_img = cv2.imencode('.png', contrast_cv)
        if not success:
            raise ValueError("图像编码失败")

        img_bytes = BytesIO(encoded_img.tobytes())

        r = requests.post(
            server_url,
            files={"img": ("cell.png", img_bytes, "image/png")},
            data={"row": row, "col": col}
        )
        end_time = time.time()
        if r.status_code == 200:
            data = r.json()
            data.update({
                'success': True,
                'response_time': end_time - start_time
            })
            print(f"cell {row}-{col} score:{score}")
            return data
        else:
            raise ValueError(f"API请求失败: {r.status_code}")

    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'response_time': 0
        }


def test_whole_image(img, row, col, server_url="http://localhost:8801/headocr", gamma=0.8, contrast_alpha=1.1,
                     down_sample=0.6, blur_size=3):
    """测试整张图片文件，调用headocr接口"""
    try:
        start_time = time.time()

        # 转换为PIL Image格式
        if isinstance(img, np.ndarray):
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            img_pil = img

        # 转换为OpenCV格式
        cropped_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        contrast_cv = cv2.convertScaleAbs(cropped_cv, alpha=contrast_alpha)

        # Gamma校正
        if gamma != 1.0:
            contrast_cv = np.power(contrast_cv / 255.0, gamma) * 255.0
            contrast_cv = contrast_cv.astype(np.uint8)

        # 模糊处理
        if blur_size > 0:
            contrast_cv = cv2.GaussianBlur(contrast_cv, (blur_size, blur_size), 0)

        success, encoded_img = cv2.imencode('.png', contrast_cv)
        if not success:
            raise ValueError("图像编码失败")

        img_bytes = BytesIO(encoded_img.tobytes())

        r = requests.post(
            server_url,
            files={"img": ("cell.png", img_bytes, "image/png")},
            data={"row": row, "col": col, "down_sample": down_sample}
        )
        end_time = time.time()
        if r.status_code == 200:
            data = r.json()
            data.update({
                'success': True,
                'response_time': end_time - start_time
            })
            return data
        else:
            raise ValueError(f"API请求失败: {r.status_code}")

    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'response_time': 0
        }


if __name__ == '__main__':
    img = cv2.imread(r'/data3/yc/pdf2excel/imgs/page_1.png')
    result = test_whole_image(img, 2, 2)
    print(type(result))
    print(result)
