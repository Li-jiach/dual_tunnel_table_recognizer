from pathlib import Path
from typing import List


def folder2path(
    imgs_dir: Path,
    fallback_dir: str,
    exts=(".png", ".jpg", ".jpeg", ".bmp", ".tiff")
) -> List[str]:
    """
    获取待处理图片路径列表（按页码顺序）

    优先使用 imgs_dir（initialize 产物）
    若 imgs_dir 不存在或为空，则回退到 fallback_dir

    返回：List[str]（绝对路径）
    """

    def collect_images(p: Path) -> List[Path]:
        if not p.exists():
            return []
        return sorted(
            [x for x in p.iterdir() if x.suffix.lower() in exts],
            key=lambda x: x.stem
        )

    imgs_dir = Path(imgs_dir)
    fallback_dir = Path(fallback_dir)

    # 1️⃣ 优先使用 imgs_dir
    img_paths = collect_images(imgs_dir)

    # 2️⃣ fallback
    if not img_paths:
        img_paths = collect_images(fallback_dir)

    if not img_paths:
        raise FileNotFoundError(
            f"No image files found in {imgs_dir} or {fallback_dir}"
        )

    # 3️⃣ 打印调试信息
    print(f"[INFO] Loaded {len(img_paths)} images:")
    for i, p in enumerate(img_paths, 1):
        print(f"  {i:03d}: {p.name}")

    return [str(p.resolve()) for p in img_paths]
