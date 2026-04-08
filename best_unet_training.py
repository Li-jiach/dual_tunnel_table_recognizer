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

        self.junction_loss = JunctionLoss(
            weight=1.0,
            neighborhood=3
        )
        self.junction_weight = 0.1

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

        # Junction pixel existence
        junction_loss = self.junction_loss(pred, target)

        total_loss = (
                self.bce_weight * bce_loss
                + self.dice_weight * dice_loss
                + self.neg_weight * neg_loss
                + self.continuity_weight * cont_loss
                + self.orientation_weight * orient_loss
                + self.junction_weight * junction_loss
        )

        return total_loss

class WeightedDiceLoss(nn.Module):
    """
    Weighted Dice Loss for multi-channel binary segmentation
    pred, target: (B, C, H, W)
    """
    def __init__(self, weights=(0.5, 0.5), smooth=1e-6):
        super().__init__()
        self.weights = weights
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: sigmoid output, (B, C, H, W)
        target: binary GT, (B, C, H, W)
        """
        assert pred.shape == target.shape

        dice_loss = 0.0
        C = pred.shape[1]

        for c in range(C):
            p = pred[:, c].contiguous().view(-1)
            t = target[:, c].contiguous().view(-1)

            intersection = (p * t).sum()
            dice = (2. * intersection + self.smooth) / (
                p.sum() + t.sum() + self.smooth
            )

            weight = self.weights[c] if c < len(self.weights) else 1.0
            dice_loss += weight * (1.0 - dice)

        return dice_loss / C


class JunctionLoss(nn.Module):
    """
    交点损失：Encourage H/V predictions to co-exist at table junctions
    """
    def __init__(self, weight=1.0, neighborhood=3):
        super().__init__()
        self.weight = weight
        self.neighborhood = neighborhood
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        """
        pred, target: (B, 2, H, W)
        """

        pred_h = pred[:, 0]
        pred_v = pred[:, 1]

        gt_h = target[:, 0]
        gt_v = target[:, 1]

        # ---------- GT junction mask ----------
        gt_junction = gt_h * gt_v  # exact intersection

        if self.neighborhood > 1:
            gt_junction = F.max_pool2d(
                gt_junction.unsqueeze(1),
                kernel_size=self.neighborhood,
                stride=1,
                padding=self.neighborhood // 2
            ).squeeze(1)

        # ---------- Pred junction ----------
        pred_junction = pred_h * pred_v

        loss = self.bce(pred_junction, gt_junction)

        return self.weight * loss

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

def pred_to_binary_image(pred, threshold=0.1):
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


# -------------- 记录效果数据 ----------------
def init_markdown_logger(md_path):
    if not os.path.exists(md_path):
        with open(md_path, "w") as f:
            f.write("| Epoch | Train Loss | Val Loss | H-Recall | V-Recall | F1 |\n")
            f.write("|-------|------------|----------|----------|----------|----|\n")


def append_markdown_log(
    md_path,
    epoch,
    train_loss,
    val_loss,
    h_recall,
    v_recall,
    f1
):
    with open(md_path, "a") as f:
        f.write(
            f"| {epoch} | "
            f"{train_loss:.4f} | "
            f"{val_loss:.4f} | "
            f"{h_recall:.4f} | "
            f"{v_recall:.4f} | "
            f"{f1:.4f} |\n"
        )


def compute_hv_metrics(pred, target, eps=1e-6):
    """
    pred, target: torch.Tensor (B, 2, H, W), binary
    """
    pred = pred.float()
    target = target.float()

    metrics = {}

    for idx, name in enumerate(["H", "V"]):
        p = pred[:, idx]
        t = target[:, idx]

        tp = (p * t).sum()
        fn = ((1 - p) * t).sum()

        recall = tp / (tp + fn + eps)
        metrics[f"{name}_recall"] = recall.item()

    # macro F1（H/V 平均）
    f1_h = 2 * metrics["H_recall"] / (1 + metrics["H_recall"] + eps)
    f1_v = 2 * metrics["V_recall"] / (1 + metrics["V_recall"] + eps)
    metrics["F1"] = (f1_h + f1_v) / 2

    return metrics


def prepare_data(data_dir, img_ext='.png', json_ext='.json'):
    """准备数据集路径列表"""
    image_paths = []
    json_paths = []

    # 遍历数据目录，匹配图像和JSON文件
    for filename in os.listdir(data_dir):
        if filename.endswith(img_ext):
            # 假设图像和JSON文件同名 (如 img1.png 和 img1.json)
            json_name = os.path.splitext(filename)[0] + json_ext
            json_path = os.path.join(data_dir, json_name)
            if os.path.exists(json_path):
                image_paths.append(os.path.join(data_dir, filename))
                json_paths.append(json_path)

    # 划分训练集、验证集、测试集 (7:2:1)
    train_imgs, temp_imgs, train_jsons, temp_jsons = train_test_split(
        image_paths, json_paths, test_size=0.3, random_state=42
    )
    val_imgs, test_imgs, val_jsons, test_jsons = train_test_split(
        temp_imgs, temp_jsons, test_size=1 / 3, random_state=42
    )

    return (train_imgs, train_jsons), (val_imgs, val_jsons), (test_imgs, test_jsons)



class TableLineDataset(Dataset):
    def __init__(self, img_paths, json_paths, img_size=(1024,1024), transform=None):
        self.img_paths = img_paths
        self.json_paths = json_paths
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # --- load image ---
        img = cv2.imread(self.img_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h0, w0 = img.shape[:2]  # 原图尺寸

        img = cv2.resize(img, self.img_size)
        h1, w1 = self.img_size  # 新尺寸

        sx = w1 / w0
        sy = h1 / h0

        # --- load GT ---
        with open(self.json_paths[idx], 'r') as f:
            ann = json.load(f)

        h_mask = np.zeros((h1, w1), np.uint8)
        v_mask = np.zeros((h1, w1), np.uint8)

        for shape in ann["shapes"]:
            pts = np.array(shape["points"], dtype=np.float32)

            # 坐标同步缩放
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            pts = pts.astype(np.int32)

            if shape["label"] == "h":
                cv2.line(h_mask, tuple(pts[0]), tuple(pts[1]), 1, 2)
            elif shape["label"] == "v":
                cv2.line(v_mask, tuple(pts[0]), tuple(pts[1]), 1, 2)

        target = np.stack([h_mask, v_mask], axis=0).astype(np.float32)

        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.

        target = torch.from_numpy(target)

        return img, target


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=20,
    lr=1e-3,
    save_path="hv_unet.pth",
    log_md="train_log.md",
    threshold=0.1
):
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = HVUNetLoss()

    init_markdown_logger(log_md)

    best_f1 = 0.0

    for epoch in range(1, epochs + 1):
        # =================== Train ===================
        model.train()
        train_loss = 0.0

        for img, target in train_loader:
            img = img.to(device)
            target = target.to(device)

            pred = model(img)
            loss = criterion(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # =================== Validation ===================
        model.eval()
        val_loss = 0.0

        all_pred = []
        all_gt = []

        with torch.no_grad():
            for img, target in val_loader:
                img = img.to(device)
                target = target.to(device)

                pred = model(img)
                loss = criterion(pred, target)
                val_loss += loss.item()

                # ---------- 二值化用于指标 ----------
                pred_bin = (pred >= threshold).float()

                all_pred.append(pred_bin.cpu())
                all_gt.append(target.cpu())

        val_loss /= len(val_loader)

        all_pred = torch.cat(all_pred, dim=0)
        all_gt = torch.cat(all_gt, dim=0)

        metrics = compute_hv_metrics(all_pred, all_gt)

        h_recall = metrics["H_recall"]
        v_recall = metrics["V_recall"]
        f1 = metrics["F1"]

        # =================== Logging ===================
        append_markdown_log(
            log_md,
            epoch,
            train_loss,
            val_loss,
            h_recall,
            v_recall,
            f1
        )

        # =================== Visualization ===================
        if epoch % 1 == 0:
            visualize_epoch_results(
                model=model,
                dataloader=val_loader,
                device=device,
                epoch=epoch,
                threshold=threshold,
                max_vis=5,
                save_dir="epoch_results"
            )


        print(
            f"[Epoch {epoch}/{epochs}] "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | "
            f"H-Rec: {h_recall:.4f} | "
            f"V-Rec: {v_recall:.4f} | "
            f"F1: {f1:.4f}"
        )

        # =================== Save best ===================
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), save_path)
            print(f"✔ Saved best model (F1={best_f1:.4f})")

    return model


def draw_predicted_lines(image, pred_h, pred_v, threshold=0.1):
    """
    简单将预测的 h / v 热图叠加到原图
    image: HWC, [0,1]
    """
    img = (image * 255).astype(np.uint8).copy()

    h_mask = (pred_h > threshold).astype(np.uint8) * 255
    v_mask = (pred_v > threshold).astype(np.uint8) * 255

    # 红色：H，蓝色：V
    img[h_mask > 0] = [255, 0, 0]
    img[v_mask > 0] = [0, 0, 255]

    return img
def save_hv_predictions(
    model,
    dataloader,
    device,
    save_dir="results",
    threshold=0.1,
    max_save=None
):
    """
    Save H/V prediction results for dataset

    Args:
        model: trained model
        dataloader: DataLoader
        device: torch device
        save_dir: output folder
        threshold: binarization threshold
        max_save: limit number of saved samples (None = all)
    """
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    idx = 0

    with torch.no_grad():
        for batch_i, (images, targets) in enumerate(dataloader):
            images = images.to(device)
            preds = model(images)

            B = images.size(0)

            for b in range(B):
                if max_save is not None and idx >= max_save:
                    return

                # ---------- 原图 ----------
                img = images[b].cpu().permute(1, 2, 0).numpy()
                img = (img * 0.5 + 0.5).clip(0, 1)
                img_uint8 = (img * 255).astype(np.uint8)

                # ---------- 预测 ----------
                pred_h = preds[b, 0].cpu().numpy()
                pred_v = preds[b, 1].cpu().numpy()

                pred_h_bin = (pred_h >= threshold).astype(np.uint8) * 255
                pred_v_bin = (pred_v >= threshold).astype(np.uint8) * 255

                # ---------- Overlay ----------
                overlay = img_uint8.copy()
                overlay[pred_h_bin > 0] = [255, 0, 0]   # H: red
                overlay[pred_v_bin > 0] = [0, 0, 255]   # V: blue

                # ---------- 保存 ----------
                base = f"sample_{idx:05d}"
                cv2.imwrite(
                    os.path.join(save_dir, f"{base}_input.png"),
                    cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
                )
                cv2.imwrite(
                    os.path.join(save_dir, f"{base}_pred_h.png"),
                    pred_h_bin
                )
                cv2.imwrite(
                    os.path.join(save_dir, f"{base}_pred_v.png"),
                    pred_v_bin
                )
                cv2.imwrite(
                    os.path.join(save_dir, f"{base}_overlay.png"),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
                )

                idx += 1

    print(f"[SAVE] Saved {idx} prediction results to {save_dir}")


def visualize_epoch_results(
    model,
    dataloader,
    device,
    epoch,
    threshold=0.1,
    max_vis=5,
    save_dir="epoch_results"
):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for i, (images, heatmaps) in enumerate(dataloader):
            if i >= max_vis:
                break

            images = images.to(device)
            heatmaps = heatmaps.to(device)

            outputs = model(images)

            # ---- 取第一个样本 ----
            image = images[0].cpu().permute(1, 2, 0).numpy()
            image = (image * 0.5 + 0.5).clip(0, 1)

            gt_h = heatmaps[0, 0].cpu().numpy()
            gt_v = heatmaps[0, 1].cpu().numpy()

            pred_h = outputs[0, 0].cpu().numpy()
            pred_v = outputs[0, 1].cpu().numpy()

            pred_h_bin = (pred_h > threshold).astype(np.float32)
            pred_v_bin = (pred_v > threshold).astype(np.float32)

            overlay = draw_predicted_lines(image, pred_h, pred_v, threshold)

            # ---- Plot ----
            plt.figure(figsize=(18, 10))

            plt.subplot(2, 4, 1)
            plt.imshow(image)
            plt.title(f"Input (Epoch {epoch})")
            plt.axis("off")

            plt.subplot(2, 4, 2)
            plt.imshow(gt_h, cmap="gray")
            plt.title("GT H")
            plt.axis("off")

            plt.subplot(2, 4, 3)
            plt.imshow(pred_h_bin, cmap="gray")
            plt.title("Pred H")
            plt.axis("off")

            plt.subplot(2, 4, 4)
            plt.imshow(overlay)
            plt.title("Overlay")
            plt.axis("off")

            plt.subplot(2, 4, 6)
            plt.imshow(gt_v, cmap="gray")
            plt.title("GT V")
            plt.axis("off")

            plt.subplot(2, 4, 7)
            plt.imshow(pred_v_bin, cmap="gray")
            plt.title("Pred V")
            plt.axis("off")

            plt.tight_layout()
            save_path = os.path.join(
                save_dir, f"epoch_{epoch}_sample_{i}.png"
            )
            plt.savefig(save_path, dpi=150)
            plt.close()

            print(f"[VIS] Saved {save_path}")


if __name__ == "__main__":
    DATA_DIR = "/data3/yc/pdf2excel/cnn_test/training_resources/warped"
    IMG_SIZE = (1024, 1024)
    BATCH_SIZE = 4
    EPOCHS = 20
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (train_imgs, train_jsons), (val_imgs, val_jsons), _ = prepare_data(DATA_DIR)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    train_ds = TableLineDataset(train_imgs, train_jsons, IMG_SIZE, transform)
    val_ds   = TableLineDataset(val_imgs, val_jsons, IMG_SIZE, transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = HVUNetLineDetector()

    train_model(
        model,
        train_loader,
        val_loader,
        device=DEVICE,
        epochs=EPOCHS,
        lr=1e-3,
        save_path="hv_unet_best.pth"
    )

