"""讀取照片。不做任何影像增強。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_rgb(path):
    """回傳 float32 RGB（0–1），已套用 EXIF 方向。"""
    p = Path(path)
    if p.suffix.lower() in (".heic", ".heif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def load_exif(path):
    """照片的 EXIF（card.locate 用裡面的焦距算手機歪了幾度）。先呼叫過 load_rgb，HEIC 才打得開。"""
    with Image.open(path) as img:
        return img.getexif()
