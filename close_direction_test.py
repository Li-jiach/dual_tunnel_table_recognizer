import os
import cv2
import torch
import numpy as np
from pathlib import Path

# ====== 如果模型定义在其他文件，确保能 import ======
# from your_model_file import HVUNetLineDetector


@torch.no_grad()
def close_direction_unet_test(
    model,
    img_path,
    device,
    img_size=(1024, 1024),
    threshold=0.3,
    save_dir=None
):
    """
    使用训练好的 HV-UNet 进行单张图像推理（close direction 版本）

    Returns:
        h_bin  : uint8, HxW, {0,255}
        v_bin  : uint8, HxW, {0,255}
        h_mask : bool,  HxW
        v_mask : bool,  HxW
    """

    model.eval()
    model.to(device)

    img_path = str(img_path)
    if save_dir is None:
        save_dir = os.path.dirname(img_path)
    os.makedirs(save_dir, exist_ok=True)

    # ---------- 1. 读取 & 预处理 ----------
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {img_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = img_rgb.shape[:2]

    img_resized = cv2.resize(img_rgb, img_size)
    img_norm = img_resized.astype(np.float32) / 255.0

    img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(device)

    # ---------- 2. 推理 ----------
    pred = model(img_tensor)  # (1, 2, H, W)
    pred = pred.squeeze(0).cpu().numpy()

    pred_h = pred[0]
    pred_v = pred[1]

    # ---------- 3. resize 回原图尺寸 ----------
    pred_h = cv2.resize(pred_h, (w0, h0))
    pred_v = cv2.resize(pred_v, (w0, h0))

    # ---------- 4. 二值化 ----------
    h_bin = (pred_h >= threshold).astype(np.uint8) * 255
    v_bin = (pred_v >= threshold).astype(np.uint8) * 255

    h_mask = pred_h >= threshold
    v_mask = pred_v >= threshold
    hv_mask = h_mask & v_mask

    # ---------- 5. 绘制 ----------
    overlay = img_rgb.copy()

    overlay[h_mask] = [255, 0, 0]       # H: 红
    overlay[v_mask] = [0, 0, 255]       # V: 蓝
    overlay[hv_mask] = [255, 0, 255]    # 交点: 紫

    alpha = 0.5
    vis = cv2.addWeighted(img_rgb, 1 - alpha, overlay, alpha, 0)

    # ---------- 6. 保存 ----------
    base = os.path.splitext(os.path.basename(img_path))[0]
    save_path = os.path.join(save_dir, f"{base}_hv_overlay.png")
    cv2.imwrite(save_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    print(f"[TEST] Saved overlay result to {save_path}")

    return h_bin, v_bin, h_mask, v_mask


# ==================== 主函数示例 ====================
if __name__ == "__main__":
    from hv_unet_model import HVUNetLineDetector  # ← 按你实际文件名改

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HVUNetLineDetector()
    model.load_state_dict(
        torch.load("line_model_close_direction.pth", map_location=DEVICE)
    )

    mids_dir = Path("./test_images")
    basename = "example.png"

    h_result, v_result, h_mask, v_mask = close_direction_unet_test(
        model=model,
        img_path=mids_dir / f"{basename}",
        device=DEVICE,
        img_size=(1024, 1024),
        threshold=0.3,
        save_dir=mids_dir
    )

    print("H bin shape:", h_result.shape)
    print("V bin shape:", v_result.shape)
