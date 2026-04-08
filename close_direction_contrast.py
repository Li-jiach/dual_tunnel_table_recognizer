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

# -------------------- 损失函数定义 ---------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

from close_direction_training import (
    HVUNetLineDetector,
    TableLineDataset,
    draw_predicted_lines
)

def test_model(
    model,
    test_imgs,
    test_jsons,
    img_size,
    transform,
    device,
    threshold=0.1,
    save_md="test_metrics.md",
    save_dir="results"
):
    """
    Pixel-aligned evaluation for HV-UNet + save prediction images
    """

    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    model.to(device)

    test_ds = TableLineDataset(
        test_imgs,
        test_jsons,
        img_size=img_size,
        transform=transform
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=4
    )

    # -------- 累计量 --------
    total_gt_pixels = 0
    total_tp_pixels = 0
    total_fp_pixels = 0
    total_junction_gt = 0
    total_junction_tp = 0

    with torch.no_grad():
        for idx, (images, targets) in enumerate(test_loader):
            images = images.to(device)
            targets = targets.to(device)

            preds = model(images)

            # ---- binarize ----
            pred_bin = (preds >= threshold).float()
            gt = targets.float()

            # =======================
            # 1) GT 线条像素召回
            # =======================
            gt_pos = gt.sum()
            tp = (pred_bin * gt).sum()
            total_gt_pixels += gt_pos.item()
            total_tp_pixels += tp.item()

            # =======================
            # 2) 虚假线条像素数量
            # =======================
            fp = ((pred_bin == 1) & (gt == 0)).sum()
            total_fp_pixels += fp.item()

            # =======================
            # 3) Junction 响应
            # =======================
            gt_h = gt[:, 0]
            gt_v = gt[:, 1]
            pred_h = pred_bin[:, 0]
            pred_v = pred_bin[:, 1]

            gt_junction = (gt_h * gt_v) > 0
            pred_junction = (pred_h * pred_v) > 0

            total_junction_gt += gt_junction.sum().item()
            total_junction_tp += (gt_junction & pred_junction).sum().item()

            # =======================
            # 4) 保存预测结果图像
            # =======================
            image = images[0].cpu().permute(1, 2, 0).numpy()
            image = (image * 0.5 + 0.5).clip(0, 1)

            pred_h_np = preds[0, 0].cpu().numpy()
            pred_v_np = preds[0, 1].cpu().numpy()

            pred_h_bin_np = (pred_h_np >= threshold).astype(np.uint8) * 255
            pred_v_bin_np = (pred_v_np >= threshold).astype(np.uint8) * 255

            overlay = draw_predicted_lines(
                image, pred_h_np, pred_v_np, threshold
            )

            base_name = os.path.splitext(
                os.path.basename(test_imgs[idx])
            )[0]

            cv2.imwrite(
                os.path.join(save_dir, f"{base_name}_overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            )

    # -------- 计算最终指标 --------
    line_pixel_recall = total_tp_pixels / (total_gt_pixels + 1e-6)
    junction_recall = total_junction_tp / (total_junction_gt + 1e-6)

    # -------- 写 Markdown --------
    with open(save_md, "w") as f:
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| Line Pixel Recall | {line_pixel_recall:.4f} |\n")
        f.write(f"| False Positive Pixels | {int(total_fp_pixels)} |\n")
        f.write(f"| Junction Recall | {junction_recall:.4f} |\n")

    print("[TEST] Evaluation finished")
    print(f"[TEST] Line Pixel Recall: {line_pixel_recall:.4f}")
    print(f"[TEST] False Positive Pixels: {int(total_fp_pixels)}")
    print(f"[TEST] Junction Recall: {junction_recall:.4f}")
    print(f"[TEST] Saved metrics to {save_md}")
    print(f"[TEST] Saved prediction images to {save_dir}")

def prepare_test_data(
    data_dir,
    img_ext=".png",
    json_ext=".json",
    test_ratio=0.1
):
    """
    从数据集中拆出 test set
    """
    imgs, jsons = [], []

    for f in os.listdir(data_dir):
        if f.endswith(img_ext):
            j = os.path.splitext(f)[0] + json_ext
            jp = os.path.join(data_dir, j)
            if os.path.exists(jp):
                imgs.append(os.path.join(data_dir, f))
                jsons.append(jp)

    _, test_imgs, _, test_jsons = train_test_split(
        imgs, jsons,
        test_size=test_ratio,
        random_state=42
    )

    return test_imgs, test_jsons


def main():
    # ================= 配置区 =================
    DATA_DIR = "/data3/yc/pdf2excel/cnn_test/training_resources/warped"
    WEIGHT_PATH = "line_model_close_direction.pth"

    IMG_SIZE = (1024, 1024)
    THRESHOLD = 0.3

    RESULT_DIR = "./close_direction_test"
    SAVE_MD = os.path.join(RESULT_DIR, "metrics.md")

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(RESULT_DIR, exist_ok=True)

    print(f"[INFO] Using device: {DEVICE}")

    # ================= 数据 =================
    test_imgs, test_jsons = prepare_test_data(DATA_DIR)

    print(f"[INFO] Test samples: {len(test_imgs)}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ])

    # ================= 模型 =================
    model = HVUNetLineDetector()
    model.load_state_dict(
        torch.load(WEIGHT_PATH, map_location=DEVICE)
    )

    # ================= 评测 =================
    test_model(
        model=model,
        test_imgs=test_imgs,
        test_jsons=test_jsons,
        img_size=IMG_SIZE,
        transform=transform,
        device=DEVICE,
        threshold=THRESHOLD,
        save_md=SAVE_MD,
        save_dir=RESULT_DIR
    )


if __name__ == "__main__":
    main()


