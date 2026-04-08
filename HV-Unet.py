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


class HVUNetLoss(nn.Module):
    """
    Full loss for HV-UNet line detection:
    1. BCE + Dice (pixel supervision)
    2. Non-true line penalty (false positive suppression)
    3. Line continuity loss (structural consistency)
    4. Orientation consistency loss (direction prior)
    """
    def __init__(
        self,
        dice_weights=(0.5, 0.5),
        bce_weight=0.4,
        dice_weight=0.4,
        neg_weight=0.1,
        continuity_weight=0.1,
        orientation_weight=0.1,
        neg_threshold=0.3,
        smooth=1e-6
    ):
        super().__init__()

        # --- pixel-wise losses ---
        self.bce = nn.BCELoss()
        self.dice = WeightedDiceLoss(
            weights=dice_weights,
            smooth=smooth
        )

        # --- structural penalties ---
        self.neg_penalty = NonTrueLinePenalty(
            threshold=neg_threshold,
            weight=1.0
        )
        self.continuity_loss = LineContinuityLoss()
        self.orientation_loss = OrientationConsistencyLoss()

        # --- weights ---
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.neg_weight = neg_weight
        self.continuity_weight = continuity_weight
        self.orientation_weight = orientation_weight

    def forward(self, pred, target):
        """
        pred: (B, 2, H, W)  sigmoid output
        target: (B, 2, H, W) binary GT
        """

        # Pixel-level supervision
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)

        # False positive suppression (non-line penalty)
        neg_loss = self.neg_penalty(pred, target)

        # Structural continuity
        cont_loss = self.continuity_loss(pred)

        # Directional consistency
        orient_loss = self.orientation_loss(pred)

        total_loss = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
            + self.neg_weight * neg_loss
            + self.continuity_weight * cont_loss
            + self.orientation_weight * orient_loss
        )

        return total_loss




class WeightedBCE_Dice_Loss(nn.Module):
    """BCE + Weighted Dice 组合损失"""
    def __init__(self, weights=[0.5, 0.5], bce_weight=0.5, dice_weight=0.5, smooth=1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCELoss()
        self.dice = WeightedDiceLoss(weights=weights, smooth=smooth)

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        return total_loss


# -------------------------- 网络模型定义 --------------------------
class HVConvBlock(nn.Module):
    """
    Horizontal-Vertical aware convolution block
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()

        # 水平分支
        self.h_conv = nn.Conv2d(
            in_ch, out_ch // 2, kernel_size=(1, 3), padding=(0, 1)
        )

        # 垂直分支
        self.v_conv = nn.Conv2d(
            in_ch, out_ch // 2, kernel_size=(3, 1), padding=(1, 0)
        )

        # 融合
        self.fuse = nn.Conv2d(out_ch, out_ch, kernel_size=1)

        self.norm = nn.GroupNorm(8, out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.h_conv(x)
        v = self.v_conv(x)
        x = torch.cat([h, v], dim=1)
        x = self.fuse(x)
        return self.act(self.norm(x))



class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            HVConvBlock(in_ch, out_ch)
        )

    def forward(self, x):
        return self.block(x)



class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = HVConvBlock(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(
            x1,
            [diffX // 2, diffX - diffX // 2,
             diffY // 2, diffY - diffY // 2]
        )
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class DirectionalDilatedBlock(nn.Module):
    """
    对于深层核进行方向增强，深入识别线条结构
    """
    def __init__(self, ch):
        super().__init__()
        self.h = nn.Conv2d(
            ch, ch, kernel_size=(1, 7), padding=(0, 3), dilation=1
        )
        self.v = nn.Conv2d(
            ch, ch, kernel_size=(7, 1), padding=(3, 0), dilation=1
        )
        self.norm = nn.GroupNorm(8, ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.h(x) + self.v(x)))

class NonTrueLinePenalty(nn.Module):
    """
    Penalize high-confidence predictions on non-line (background) regions
    """
    def __init__(self, threshold=0.3, weight=1.0):
        super().__init__()
        self.threshold = threshold
        self.weight = weight

    def forward(self, pred, target):
        """
        pred, target: (B, C, H, W)
        """
        # 非真实线条区域
        neg_mask = (target < 0.5).float()

        # 高置信预测
        high_conf = F.relu(pred - self.threshold)

        # 只惩罚：非线条 + 高置信
        penalty = (high_conf * neg_mask).mean()

        return self.weight * penalty


class LineContinuityLoss(nn.Module):
    """
    要求识别的线条必需保持连续
    """
    def forward(self, pred):
        # pred: (B, 2, H, W)
        pred_h = pred[:, 0]
        pred_v = pred[:, 1]

        # 水平线：x 方向连续
        dx_h = torch.abs(pred_h[:, :, 1:] - pred_h[:, :, :-1])

        # 垂直线：y 方向连续
        dy_v = torch.abs(pred_v[:, 1:, :] - pred_v[:, :-1, :])

        return dx_h.mean() + dy_v.mean()

class OrientationConsistencyLoss(nn.Module):
    def forward(self, pred):
        pred_h = pred[:, 0]
        pred_v = pred[:, 1]

        # Sobel 核
        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]],
                               device=pred.device).float().view(1,1,3,3)
        sobel_y = sobel_x.transpose(2,3)

        grad_x_h = F.conv2d(pred_h.unsqueeze(1), sobel_x, padding=1)
        grad_y_h = F.conv2d(pred_h.unsqueeze(1), sobel_y, padding=1)

        grad_x_v = F.conv2d(pred_v.unsqueeze(1), sobel_x, padding=1)
        grad_y_v = F.conv2d(pred_v.unsqueeze(1), sobel_y, padding=1)

        # 水平线不应有 y 梯度，垂直线不应有 x 梯度
        loss_h = torch.abs(grad_y_h).mean()
        loss_v = torch.abs(grad_x_v).mean()

        return loss_h + loss_v


class HVUNetLineDetector(nn.Module):
    def __init__(self, in_channels=3, out_channels=2):
        super().__init__()

        self.inc = HVConvBlock(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        # ⭐ 方向增强瓶颈
        self.bottleneck = DirectionalDilatedBlock(512)

        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 = Up(128, 64)

        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)
        self.act = nn.Sigmoid()

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x4 = self.bottleneck(x4)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        return self.act(self.outc(x))



# ------------------- 绘图 --------------------

def draw_predicted_points_overlay(
    image,
    pred_h,
    pred_v,
    threshold=0.3,
    alpha=0.6
):
    """
    image: (H, W, 3) float32, [0,1]
    pred_h, pred_v: (H, W) float32, [0,1]
    """
    base = (image * 255).astype(np.uint8)
    overlay = base.copy()

    # ---------- 阈值过滤 ----------
    h_mask = pred_h > threshold
    v_mask = pred_v > threshold

    # ---------- 红色：水平线概率 ----------
    overlay[h_mask, 0] = 255  # R
    overlay[h_mask, 1] = 0
    overlay[h_mask, 2] = 0

    # ---------- 绿色：垂直线概率 ----------
    overlay[v_mask, 0] = 0
    overlay[v_mask, 1] = 255  # G
    overlay[v_mask, 2] = 0

    # ---------- 半透明融合 ----------
    vis = cv2.addWeighted(overlay, alpha, base, 1 - alpha, 0)
    return vis


# ----------------------- 测试 -----------------------
def resize_with_padding_top_left(img, target_size, pad_value=255):
    h, w = img.shape[:2]

    # 1️⃣ 等比缩放（长边对齐）
    scale = target_size / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 2️⃣ 创建画布
    padded = np.full(
        (target_size, target_size, 3),
        pad_value,
        dtype=np.uint8
    )

    # 3️⃣ 左上角贴边
    offset_x = 0
    offset_y = 0
    padded[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

    return padded, scale, new_w, new_h, offset_x, offset_y




def pred_to_binary_image(pred, threshold=0.5):
    """
    将模型输出的预测图转为黑底白线的二值图

    Args:
        pred (np.ndarray): HxW 的预测概率图
        threshold (float): 阈值

    Returns:
        binary_img (np.ndarray): uint8, HxW, 0 或 255
    """
    binary = (pred >= threshold).astype(np.uint8) * 255
    return binary

def cnn_test(
    model,
    img,
    device,
    img_size=(1024, 1024),
    threshold=0.5,
    save_path="test_result"
):
    model.eval()
    model.to(device)

    # ---------- 0. 原图尺寸 ----------
    orig_h, orig_w = img.shape[:2]

    # ---------- 1. 灰度 → RGB ----------
    if img.ndim == 2:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = img.copy()

    # ---------- 2. resize + 左上角 padding ----------
    padded_img, scale, new_w, new_h, offset_x, offset_y = \
        resize_with_padding_top_left(img_rgb, img_size[0])

    # ---------- 3. ToTensor ----------
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])
    input_tensor = transform(padded_img).unsqueeze(0).to(device)

    # ---------- 4. 推理 ----------
    with torch.no_grad():
        output = model(input_tensor)

    pred_h = output[0, 0].cpu().numpy()
    pred_v = output[0, 1].cpu().numpy()

    # ---------- 5. 裁掉 padding（仍然通过 offset） ----------
    pred_h_crop = pred_h[
        offset_y:offset_y + new_h,
        offset_x:offset_x + new_w
    ]
    pred_v_crop = pred_v[
        offset_y:offset_y + new_h,
        offset_x:offset_x + new_w
    ]

    # ---------- 6. resize 回原图尺寸 ----------
    pred_h_orig = cv2.resize(
        pred_h_crop,
        (orig_w, orig_h),
        interpolation=cv2.INTER_LINEAR
    )
    pred_v_orig = cv2.resize(
        pred_v_crop,
        (orig_w, orig_h),
        interpolation=cv2.INTER_LINEAR
    )

    # ---------- 7. 二值化 ----------
    h_result = (pred_h_orig >= threshold).astype(np.uint8) * 255
    v_result = (pred_v_orig >= threshold).astype(np.uint8) * 255

    # ---------- 8. 保存 ----------
    cv2.imwrite(f"{save_path}_h.png", h_result)
    cv2.imwrite(f"{save_path}_v.png", v_result)

    print("[TEST] Top-left padded inference finished")

    return h_result, v_result




if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HVUNetLineDetector(out_channels=2)

    model.load_state_dict(torch.load("line_model.pth", map_location=DEVICE))

    cnn_test(
        model,
        image_path="/data3/yc/pdf2excel/cnn_test/test.jpg",
        device=DEVICE,
        img_size=(1024, 1024),
        threshold=0.5,
        save_path="/data3/yc/pdf2excel/cnn_test/result.jpg"
    )
