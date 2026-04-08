import os
import cv2
import numpy as np

def adjust_gamma(image, gamma=1.0):
    """增强数值稳定性的Gamma校正"""
    gamma = max(min(gamma, 4.0), 1.5)
    inv_gamma = 1.0 / gamma

    with np.errstate(divide='ignore', invalid='ignore'):
        lut = ((np.arange(256) / 255.0) ** inv_gamma) * 255

    lut = np.nan_to_num(lut).clip(0, 255).astype("uint8")
    return cv2.LUT(image, lut)

def advanced_preprocessing(img):
    """增强鲁棒性的预处理并让黑线更粗更明显"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mean = np.mean(gray)
    if mean < 1e-3:  # 处理全黑图像
        return gray

    # 自适应Gamma校正
    gamma = np.log(128) / np.log(mean / 255) if (mean / 255) > 0.1 else 2.0
    gamma_adjusted = adjust_gamma(gray, gamma)

    # 二值化（黑线会变得更明显）
    _, binary = cv2.threshold(gamma_adjusted, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 膨胀，让线条更粗
    kernel = np.ones((2, 2), np.uint8)  # 可以调节(2,2)为(3,3)更粗
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # 可选：再反转回原来的颜色（黑线在白底上）
    processed = cv2.bitwise_not(dilated)

    return processed


def gamma_produce(imgs_path:str):

    # 支持的图像后缀
    img_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']

    # 创建输出文件夹
    output_dir = os.path.join(imgs_path, "processed")
    os.makedirs(output_dir, exist_ok=True)

    # 遍历目录下所有文件
    for filename in os.listdir(imgs_path):
        if any(filename.lower().endswith(ext) for ext in img_extensions):
            file_path = os.path.join(imgs_path, filename)
            print(f"Processing {filename}...")

            # 读取图像
            img = cv2.imread(file_path)
            if img is None:
                print(f"无法读取 {filename}, 跳过")
                continue

            # 处理图像
            processed = advanced_preprocessing(img)

            # 保存处理后的图像
            save_path = os.path.join(output_dir, f"{filename}")
            cv2.imwrite(save_path, processed)
            print(f"保存至 {save_path}")

    print("处理完成！")

