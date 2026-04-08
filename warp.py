import cv2
import numpy as np


def warp(image, src_pts, dst_pts):
    """
    将图像按照原始角点 src_pts 变换到目标角点 dst_pts。
    输出经过透视变换后的图像，并绘制目标角点。

    参数：
        image: 原图
        src_pts: 原始角点，形状为 (4, 2)，float32
        dst_pts: 目标角点，形状为 (4, 2)，float32 or int
        output_size: 指定输出图像尺寸 (w, h)，默认自动计算

    返回：
        warped_img: 透视变换后的图像，已绘制角点
    """


    output_size = [image.shape[1], image.shape[0]]

    src_pts = np.array(src_pts, dtype=np.float32)
    dst_pts = np.array(dst_pts, dtype=np.float32)

    # 自动确定输出尺寸（最大x/y差）
    if output_size is None:
        w = int(np.max(dst_pts[:, 0]) - np.min(dst_pts[:, 0]))
        h = int(np.max(dst_pts[:, 1]) - np.min(dst_pts[:, 1]))
        output_size = (w, h)

    # 获取透视变换矩阵
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # 透视变换图像
    warped = cv2.warpPerspective(image, matrix, output_size,
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)

    print(warped.shape)

    return warped, matrix

def update_corners(corners, matrix):
    """
    使用透视变换矩阵，将原始 corners 映射到 warped 图像坐标系

    Args:
        corners (list or np.ndarray):
            [(x1,y1),(x2,y2),(x3,y3),(x4,y4)]
        matrix (np.ndarray):
            3x3 perspective transform matrix

    Returns:
        updated_corners (list):
            [(x1',y1'),(x2',y2'),(x3',y3'),(x4',y4')]
    """

    # 转为 (N,1,2) 的 float32
    pts = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)

    # 透视变换
    warped_pts = cv2.perspectiveTransform(pts, matrix)

    # 转回 list[(x,y)]
    updated_corners = [
        (float(x), float(y)) for [[x, y]] in warped_pts
    ]

    return updated_corners

