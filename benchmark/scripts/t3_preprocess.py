"""Shared Pillow/NumPy RGB preprocessing with separately timed decode and prepare steps."""

from io import BytesIO

import numpy as np
from PIL import Image


SIZE = (224, 224)
RGB_SHAPE = (*SIZE, 3)
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 3, 1, 1)


def decode_rgb(encoded):
    source = BytesIO(encoded) if isinstance(encoded, bytes) else encoded
    with Image.open(source) as image:
        return image.convert("RGB")


def resize_rgb(image):
    return np.asarray(image.resize(SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)


def normalize_rgb(resized):
    tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= np.float32(255)
    tensor -= MEAN
    tensor /= STD
    return tensor


def prepare_rgb(image):
    return normalize_rgb(resize_rgb(image))


def preprocess(source):
    """Convert a file or preloaded image bytes to float32 NCHW."""
    return prepare_rgb(decode_rgb(source))
