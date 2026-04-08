from pathlib import Path
from pdf2image import convert_from_path
from PIL import Image
import os

from PIL import Image
from pathlib import Path
import os


def pdf2img(imgs_dir, pdf_file, dpi=300):
    imgs_dir = Path(imgs_dir)
    imgs_dir.mkdir(parents=True, exist_ok=True)

    imgs = convert_from_path(pdf_file, dpi=dpi)
    imgs_list = []

    filename = Path(pdf_file).stem

    for i, img in enumerate(imgs):
        # 调试输出原始尺寸
        print(f"Page {i + 1} size: {img.size}")

        while img.width > 4000 or img.height > 4000:
            new_size = (img.width // 2, img.height // 2)
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            print(f"Resized to: {img.size}")  # 调试输出新尺寸

        img_path = (imgs_dir / f"{filename}_page_{i + 1}").with_suffix('.png')
        img.save(img_path, "PNG")
        imgs_list.append(img_path)

    return imgs_list