from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_image_to_grayscale_array(image: Image.Image, size: int = 256) -> np.ndarray:
    """Convert image to a fixed-size grayscale array."""
    gray = image.convert("L").resize((size, size))
    return np.array(gray)


def count_images_in_folder(folder: Path) -> int:
    if not folder.exists():
        return 0
    return len([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
