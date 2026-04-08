import itertools
from datetime import datetime
import math
import os
import traceback
import cv2
import shutil
import numpy as np

""" 程序入口 """


def get_corners(img, basename, output_dir, max_attempts=3):
    """
    获取图像角点，如果检测到的角点不合理则尝试旋转图像后重新检测

    参数:
        img: 输入图像 (BGR格式)
        basename: 基础文件名
        output_dir: 输出目录
        max_attempts: 最大尝试次数

    返回:
        检测到的角点坐标 (4,2) 数组
    """
    attempts = 0
    rotation_direction = 1  # 初始旋转方向：向左
    original_img = img.copy()  # 保留原始图像

    while attempts < max_attempts:
        # 处理当前图像
        result = process_single_image(img, basename, output_dir)

        # 检查结果是否合理
        if is_corners_valid(result):
            return result

        # 如果不合理，尝试旋转图像
        attempts += 1
        print(f"尝试 {attempts}: 检测到的角点不合理，尝试旋转图像...")

        # 计算旋转角度（正负交替）
        angle = rotation_direction * 1  # 1度

        # 旋转图像
        img = rotate_image(original_img, angle)

        # 下次尝试反向旋转
        rotation_direction *= -1

    # 如果所有尝试都失败，返回最后一次结果
    print("警告：达到最大尝试次数，返回最后一次检测结果")
    return result


""" 检查角点有效性（是否足够分离） """


def is_corners_valid(corners):
    """
    检查检测到的角点是否合理

    参数:
        corners: (4,2) 数组，包含4个角点坐标

    返回:
        bool: 如果角点合理返回True，否则返回False
    """
    if corners is None or len(corners) != 4:
        return False

    # 获取左上和右下点
    top_left = corners[0]
    bottom_right = corners[2]

    # 计算x和y方向的差值
    dx = abs(bottom_right[0] - top_left[0])
    dy = abs(bottom_right[1] - top_left[1])

    # 如果差值小于500像素，则认为不合理
    if dx < 500 or dy < 500:
        print(f"检测到不合理角点：x方向差值={dx}, y方向差值={dy}")
        return False

    return True


""" 失败时旋转图像，重新处理 """


def rotate_image(img, angle):
    """
    旋转图像指定角度

    参数:
        img: 输入图像
        angle: 旋转角度（正值为逆时针，负值为顺时针）

    返回:
        旋转后的图像
    """
    # 获取图像中心
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)

    # 计算旋转矩阵
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 执行旋转
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return rotated


""" 单个图像的处理主流程 """


def process_single_image(img, basename, output_dir):
    try:

        img_copy = img.copy()

        # 角点检测流程
        advanced_preprocessing(img_copy)
        corners = find_achievable_points(img_copy)

        # 亚像素优化
        if corners is not None:
            refined = subpixel_refinement(img_copy, corners)

            # 保存结果
            save_results(img, refined, basename, output_dir)

            return refined.reshape(4, 2)
        else:
            print("未找到角点。")
            return None

    except Exception as e:

        # 获取完整的异常信息（包括行号）
        error_msg = f"处理失败: {str(e)}\n"
        error_msg += "=" * 50 + "\n"
        error_msg += "异常详细信息:\n"
        error_msg += traceback.format_exc()  # 这会包含行号

        # 重新抛出异常
        raise


""" 预处理 """


def advanced_preprocessing(img):
    """增强鲁棒性的预处理"""
    # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = img.copy()

    height, width = img.shape[:2]

    # 自适应Gamma校正
    mean = np.mean(gray)
    if mean < 1e-3:  # 处理全黑图像
        return gray

    gamma = np.log(128) / np.log(mean / 255) if (mean / 255) > 0.1 else 2.0
    gamma_adjusted = adjust_gamma(gray, gamma)
    # gamma_adjusted = gray.copy()


    # # CLAHE直方图均衡
    # clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(4, 4))
    # enhanced = clahe.apply(gamma_adjusted)
    #
    # # clahe方法
    # output_dir = os.path.join(os.path.dirname(__file__), "tempfiles")
    # os.makedirs(output_dir, exist_ok=True)
    # cv2.imwrite(os.path.join(output_dir, "enhanced.png"), enhanced)

    # 多尺度差分处理
    blur1 = cv2.GaussianBlur(gamma_adjusted, (5, 5), 0)
    blur2 = cv2.GaussianBlur(gamma_adjusted, (9,9), 0)
    diff = cv2.absdiff(blur1, blur2)

    # 动态阈值处理
    thresh = cv2.adaptiveThreshold(diff, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 7)

    # 膨胀腐蚀
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # 先膨胀，让黑线更粗
    morphed = cv2.dilate(thresh, kernel, iterations=2)

    # 再腐蚀，去掉噪点，同时保留加粗后的线条
    # morphed = cv2.erode(dilated, kernel, iterations=1)

    # morphed作为备用图像
    output_dir = os.path.join(os.path.dirname(__file__), "tempfiles")
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, "morphed.png"), morphed)

    # 创建一个与morphed大小相同的纯黑图像
    hough = np.zeros_like(morphed)

    # 获取图像短边长度
    short_side = min(height, width)

    # 计算边缘强度（Canny边缘检测后非零像素占比）
    edges = cv2.Canny(thresh, 50, 150)
    edge_strength = np.sum(edges > 0) / edges.size  # 边缘像素占比

    # 动态设置霍夫变换阈值
    hough_threshold = int(edge_strength * 5000)  # 比例缩放
    hough_threshold = max(150, min(hough_threshold, 300))  # 限制范围

    # 霍夫变换直线检测
    lines = cv2.HoughLinesP(morphed, 1, np.pi / 180,
                            threshold=hough_threshold,
                            minLineLength=short_side / 10,
                            maxLineGap=short_side / 50)

    # 在新图像上用白色绘制检测到的直线
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(hough, (x1, y1), (x2, y2), (255, 255, 255), 3)  # 白色线条



    # 保存结果
    output_dir = os.path.join(os.path.dirname(__file__), "tempfiles")
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, "hough.png"), hough)

    return hough


""" gamma校正 """


def adjust_gamma(image, gamma=1.0):
    """增强数值稳定性的Gamma校正"""
    # 限制gamma范围
    gamma = max(min(gamma, 3.0), 0.7)
    inv_gamma = 1.0 / gamma

    # 安全计算查表
    with np.errstate(divide='ignore', invalid='ignore'):
        lut = ((np.arange(256) / 255.0) ** inv_gamma) * 255

    # 处理异常值
    lut = np.nan_to_num(lut).clip(0, 255).astype("uint8")
    return cv2.LUT(image, lut)



""" 读取图像 """


def get_image(img_type):
    path = os.path.join(os.path.dirname(__file__), "tempfiles", f"{str(img_type)}.png")
    MORPHED_IMG = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if MORPHED_IMG is None:
        raise FileNotFoundError(f"无法读取morphed图像: {path}")
    return MORPHED_IMG


""" 角点检测 """


def hybrid_corner_detection(img_copy, img, img_type):
    """
    统一角点检测入口
    返回:
        corners: (4,1,2) or None
        confidence: float
    """

    # ========== Stage 1：Harris + 凸包 ==========
    try:
        corners, conf = detect_by_harris_hull(img)
        if corners is not None:
            return corners, conf
    except Exception as e:
        print(f"[HarrisHull] failed: {e}")

    return None, 0.0


def detect_by_harris_hull(img):
    corners = cv2.goodFeaturesToTrack(
        img, 200, 0.01, 10,
        blockSize=5,
        useHarrisDetector=True
    )

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if corners is not None:
        for p in corners:
            x, y = p[0]
            cv2.circle(vis, (int(x), int(y)), 2, (0, 255, 0), -1)

    corners = corners.reshape(-1, 2).astype(np.float32)

    if corners is None or len(corners) < 4:
        return None, 0.0

    pts = corners.reshape(-1, 2).astype(np.float32)

    # ========= 2️⃣ 以图像中心划分四个象限 =========
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2

    quad_points = {
        "tl": [],
        "tr": [],
        "br": [],
        "bl": []
    }

    for x, y in pts:
        if x < cx and y < cy:
            quad_points["tl"].append([x, y])
        elif x >= cx and y < cy:
            quad_points["tr"].append([x, y])
        elif x >= cx and y >= cy:
            quad_points["br"].append([x, y])
        else:
            quad_points["bl"].append([x, y])

    # 若某个象限没有点，直接失败
    for k, v in quad_points.items():
        if len(v) == 0:
            print("存在无点的象限！")
            return None, 0.0

    # ========= 3️⃣ 每个象限选若干候选角点 =========
    quad_points = {
        "tl": [],
        "tr": [],
        "br": [],
        "bl": []
    }

    # 1️⃣ 按象限划分
    for x, y in corners:
        if x < cx and y < cy:
            quad_points["tl"].append([x, y])
        elif x >= cx and y < cy:
            quad_points["tr"].append([x, y])
        elif x >= cx and y >= cy:
            quad_points["br"].append([x, y])
        else:
            quad_points["bl"].append([x, y])

    def select_far_cluster_candidates(pts, cx, cy, radius=50):
        """
        先选距离中心最远的点
        再取该点 radius 像素范围内的点
        """
        if len(pts) == 0:
            return np.empty((0, 2))

        pts = np.asarray(pts, dtype=np.float32)

        # 2️⃣ 计算到图像中心的距离
        center = np.array([cx, cy], dtype=np.float32)
        dists = np.linalg.norm(pts - center, axis=1)

        # 3️⃣ 找最远点
        far_idx = np.argmax(dists)
        far_pt = pts[far_idx]

        # 4️⃣ 取最远点附近 radius 内的点
        local_dists = np.linalg.norm(pts - far_pt, axis=1)
        mask = local_dists <= radius

        return pts[mask]

    def keep_convex_hull_points(pts, center):
        """
        pts: (N,2) 角点候选
        center: (2,) 图像中心
        返回：仅保留位于凸包上的角点（不包含 center）
        """
        if len(pts) < 3:
            return pts  # 点太少，没必要算凸包

        pts = np.asarray(pts, dtype=np.float32)
        center = np.asarray(center, dtype=np.float32).reshape(1, 2)

        # 合并 center
        all_pts = np.vstack([pts, center])

        # 计算凸包
        hull = cv2.convexHull(all_pts, returnPoints=True)
        hull = hull.reshape(-1, 2)

        # 只保留 hull 上、且不是 center 的点
        result = []
        for p in pts:
            if np.any(np.all(np.isclose(hull, p, atol=1e-3), axis=1)):
                result.append(p)

        return np.asarray(result, dtype=np.float32)

    # 3️⃣ 对四个象限分别处理
    tl_candidates = select_far_cluster_candidates(quad_points["tl"], cx, cy, radius=200)
    tr_candidates = select_far_cluster_candidates(quad_points["tr"], cx, cy, radius=50)
    br_candidates = select_far_cluster_candidates(quad_points["br"], cx, cy, radius=50)
    bl_candidates = select_far_cluster_candidates(quad_points["bl"], cx, cy, radius=200)

    center = np.array([cx, cy], dtype=np.float32)
    # 只保留凸包上的点
    tl_candidates = keep_convex_hull_points(tl_candidates, center)
    tr_candidates = keep_convex_hull_points(tr_candidates, center)
    br_candidates = keep_convex_hull_points(br_candidates, center)
    bl_candidates = keep_convex_hull_points(bl_candidates, center)

    # ========= 4️⃣ 枚举组合，用 is_online 打分 =========
    best_score = -1
    best_pts = None

    # 对morphed图像生成积分图
    morphed = get_image("morphed")
    if morphed is None:
        raise FileNotFoundError("无法读取 morphed 图像")

    bin_img = (morphed > 0).astype(np.uint8)
    ii = cv2.integral(bin_img, sdepth=cv2.CV_32S)
    ii = ii[1:, 1:]

    for tl in tl_candidates:
        for tr in tr_candidates:
            for br in br_candidates:
                for bl in bl_candidates:
                    pts = np.array([tl, tr, br, bl], dtype=np.float32)
                    online_score = is_online(ii,pts)
                    total_score = online_score

                    if total_score > best_score:
                        best_score = total_score
                        best_pts = pts

    if best_pts is None:
        return None, 0.0

    sorted_pts = sort_corners(best_pts)
    confidence = float(best_score)

    return sorted_pts, confidence


""" 判断新点连线对原图边框的匹配程度 """


def is_online(ii, pts, step=50, radius=10):
    """
    使用积分图判断预测点是否在线条上
    返回：
        score: int，命中邻域的采样点数量
    """

    h, w = ii.shape
    pts = np.asarray(pts).reshape(-1, 2)

    score = 0

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            p1 = pts[i]
            p2 = pts[j]

            line_pixels = get_line_pixels(p1, p2)
            if not line_pixels:
                continue

            for k in range(0, len(line_pixels), step):
                x, y = line_pixels[k]

                if x < 0 or y < 0 or x >= w or y >= h:
                    continue

                # 邻域框
                x1 = max(0, x - radius)
                y1 = max(0, y - radius)
                x2 = min(w - 1, x + radius)
                y2 = min(h - 1, y + radius)

                # 积分图区域求和
                region_sum = ii[y2, x2]
                if x1 > 0:
                    region_sum -= ii[y2, x1 - 1]
                if y1 > 0:
                    region_sum -= ii[y1 - 1, x2]
                if x1 > 0 and y1 > 0:
                    region_sum += ii[y1 - 1, x1 - 1]

                if region_sum > 0:
                    score += 1

    return score



""" 返回连线匹配度 """

def get_line_pixels(p1, p2):
    """使用Bresenham算法生成两点之间的所有像素坐标"""
    # 转换为整数坐标
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    pixels = []

    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    steep = dy > dx

    if steep:
        x1, y1 = y1, x1
        x2, y2 = y2, x2

    if x1 > x2:
        x1, x2 = x2, x1
        y1, y2 = y2, y1

    dx = x2 - x1
    dy = abs(y2 - y1)
    error = dx // 2
    y_step = 1 if y1 < y2 else -1
    y = y1

    for x in range(x1, x2 + 1):
        coord = (y, x) if steep else (x, y)
        pixels.append(coord)
        error -= dy
        if error < 0:
            y += y_step
            error += dx

    return pixels


""" 坐标排序 """


def sort_corners(pts):
    """改进的坐标排序算法"""
    pts = np.array(pts, dtype=np.float32)  # fp32 -> fp64

    # 计算旋转矩阵
    rect = cv2.minAreaRect(pts)
    angle = rect[2] - 90 if rect[2] > 45 else rect[2]
    M = cv2.getRotationMatrix2D(rect[0], angle, 1)

    # 坐标变换和排序
    rotated = cv2.transform(pts.reshape(1, -1, 2), M).squeeze()
    order = np.lexsort((rotated[:, 0], rotated[:, 1]))
    sorted_pts = pts[order]

    # 左上、右上、右下、左下的顺序
    (tl, tr, br, bl) = sorted_pts
    if tl[0] > tr[0]: tl, tr = tr, tl
    if bl[0] > br[0]: bl, br = br, bl
    sorted_pts = np.array([tl, tr, br, bl], dtype=np.float32)

    # 新增方向验证逻辑
    if (tr[1] - tl[1]) > (bl[1] - tl[1]):
        sorted_pts = np.roll(sorted_pts, 1, axis=0)
    return sorted_pts.reshape(-1, 1, 2)


""" 几何验证 """


def geometric_validation(img_shape, corners):
    h, w = img_shape[:2]

    # 边界有效性检查
    valid = [pt for pt in corners.reshape(-1, 2)
             if 20 < pt[0] < w - 20 and 20 < pt[1] < h - 20]

    if len(valid) != 4:
        raise RuntimeError(f"有效角点不足：{len(valid)}/4")

    return corners


""" 找到可行点 """


def find_achievable_points(img_copy):
    # 尝试使用霍夫图和原图分别判定
    corners = None
    hough_corners = None
    morphed_corners = None
    hough_confidence = 0
    morphed_confidence = 0
    try:
        processed = get_image("hough")
        hough_corners, hough_confidence = hybrid_corner_detection(img_copy, processed, "hough")
        print(f"hough_corners: {hough_corners}")
        geometric_validation(processed.shape, hough_corners)

    except Exception as hough_error:  # hough 方法失效
        print(f"hough_exception:{hough_error}")
    try:
        processed = get_image("morphed")
        morphed_corners, morphed_confidence = hybrid_corner_detection(img_copy, processed, "morphed")
        geometric_validation(processed.shape, morphed_corners)

    except Exception as morphed_error:  # morph 方法失效
        print(f"morphed_exception:{morphed_error}")

    if hough_corners is not None and morphed_corners is not None:
        distances = []
        for i in range(4):
            pt1 = hough_corners[i][0]
            pt2 = morphed_corners[i][0]
            distance = pt1 - pt2
            distances.append(distance)

        # 选用和表格线条更匹配的一个图像处理方式
        if hough_confidence >= morphed_confidence:
            corners = hough_corners
            print(f"选用hough方法，hough置信度：{hough_confidence}>morphed置信度：{morphed_confidence}")
        else:
            corners = morphed_corners
            print(f"选用morphed方法，morphed置信度：{morphed_confidence}>hough置信度{hough_confidence}")

    # 选择Hough方法结果（唯一可用）
    elif hough_corners is not None:
        corners = hough_corners
        print(f"选用hough方法，置信度：{hough_confidence}")

    # 选择Morphed方法结果（唯一可用）
    elif morphed_corners is not None:
        corners = morphed_corners
        print(f"选用morphed方法，置信度：{morphed_confidence}")

    return corners


""" 亚像素优化 """


def subpixel_refinement(gray_img, corners):
    """精确的亚像素优化"""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(gray_img,
                               corners.astype(np.float32),
                               (15, 15),
                               (-1, -1),
                               criteria)
    return refined


def save_results(img, corners, filename, output_dir):
    """整合所有输出功能的保存函数"""
    base = os.path.splitext(filename)[0]
    marked = img.copy()

    try:
        # 绘制原始角点
        for i, (x, y) in enumerate(corners.reshape(-1, 2)):
            cv2.circle(marked, (int(x), int(y)), 15, (0, 255, 0), 3)
            cv2.putText(marked, str(i + 1), (int(x) + 20, int(y) + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # 执行透视变换
        h, w = img.shape[:2]
        src_pts = corners.reshape(4, 2).astype(np.float32)

        # 计算目标尺寸（扩展画布）
        dst_w = int(w * 1.5)
        dst_h = int(h * 1.5)
        dst_pts = np.array([
            [w * 0.25, h * 0.25],
            [w * 1.25, h * 0.25],
            [w * 1.25, h * 1.25],
            [w * 0.25, h * 1.25]
        ], dtype=np.float32)

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, M, (dst_w, dst_h),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)

        # 保存基础结果
        cv2.imwrite(os.path.join(output_dir, f"{base}_marked.jpg"), marked)
        # np.savetxt(os.path.join(output_dir, f"{base}_corners.csv"),
        #            src_pts, fmt="%.2f", delimiter=", ",
        #            header="x, y (original coordinates)")

    except Exception as e:
        raise RuntimeError(f"保存失败: {str(e)}")


if __name__ == "__main__":
    # 读取和处理图像
    img_path = r"/data3/yc/pdf2excel/pdf2excel/core2/test_imgs/run31/imgs/IMG_20251217_105105.jpg"
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("无法读取图像文件")

    basename = os.path.basename(img_path)

    output_dir = r'/data3/yc/pdf2excel/pdf2excel/core2/test_imgs/run31/results'


    corners = get_corners(img, basename, output_dir)
    print(corners)
    print(img.shape)

    #
    # imgs_path = r"/data3/yc/pdf2excel/pdf2excel/core2/test_imgs/run31/imgs"
    #
    # # 读取和处理图像
    # for img_path in os.listdir(imgs_path):
    #     img = cv2.imread(os.path.join(imgs_path, img_path))
    #     if img is None:
    #         raise ValueError("无法读取图像文件")
    #
    #     basename = os.path.basename(img_path)
    #
    #     output_dir = r'/data3/yc/pdf2excel/pdf2excel/core2/test_imgs/run31/results'
    #
    #
    #     corners = get_corners(img, basename, output_dir)
    #     print(corners)
    #     print(img.shape)
