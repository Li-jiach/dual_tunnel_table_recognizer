import os
import json
import cv2
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from directional_unet_training import *

# -------------------- 损失函数定义 ---------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------- 测试 -----------------------

def hv_unet_inference(
    model,
    img_path,
    device,
    img_size=(1024, 1024),
    threshold=0.1,
    save_dir="test_results"
):
    """
    HV-UNet 单图推理函数
    输出：H / V 二值线条图
    """

    os.makedirs(save_dir, exist_ok=True)

    # ---------- 1. 读取图像 ----------
    img_bgr = cv2.imread(img_path)
    assert img_bgr is not None, f"Failed to load {img_path}"

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = img_rgb.shape[:2]

    # ---------- 2. resize ----------
    img_resized = cv2.resize(img_rgb, img_size)

    # ---------- 3. transform（与训练一致） ----------
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    input_tensor = transform(img_resized).unsqueeze(0).to(device)

    # ---------- 4. 推理 ----------
    model.eval()
    model.to(device)

    with torch.no_grad():
        output = model(input_tensor)  # (1, 2, H, W)

    pred_h = output[0, 0].cpu().numpy()
    pred_v = output[0, 1].cpu().numpy()

    # ---------- 5. resize 回原图 ----------
    pred_h = cv2.resize(pred_h, (w0, h0))
    pred_v = cv2.resize(pred_v, (w0, h0))

    # ---------- 6. 二值化 ----------
    h_bin = (pred_h >= threshold).astype(np.uint8) * 255
    v_bin = (pred_v >= threshold).astype(np.uint8) * 255

    # ---------- 7. 保存 ----------
    base = os.path.splitext(os.path.basename(img_path))[0]

    cv2.imwrite(os.path.join(save_dir, f"{base}_H.png"), h_bin)
    cv2.imwrite(os.path.join(save_dir, f"{base}_V.png"), v_bin)

    print(f"[TEST] Saved H/V results to {save_dir}")

    return h_bin, v_bin, pred_h, pred_v



def overlay_hv_lines(
    image_rgb,
    h_mask,
    v_mask,
    alpha=0.7
):
    """
    红色：H
    蓝色：V
    """
    overlay = image_rgb.copy()

    overlay[h_mask > 0] = [255, 0, 0]
    overlay[v_mask > 0] = [0, 0, 255]

    return cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)


if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HVUNetLineDetector()
    model.load_state_dict(torch.load("hv_unet_best.pth", map_location=DEVICE))

    img_path = "/data3/yc/pdf2excel/cnn_test/test.jpg"

    h_bin, v_bin, pred_h, pred_v = hv_unet_inference(
        model=model,
        img_path=img_path,
        device=DEVICE,
        threshold=0.1,
        save_dir="test_results"
    )
