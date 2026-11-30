"""Завантаження зображень для ЛР4: перетворення таке саме, як для test у ЛР3.

Resize((S, S)) -> ToTensor() -> Normalize(mean, std); S береться з img_size у lab3_model.pt.
Імпортує torchvision, тому відокремлено від common.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

from common import MEAN, STD


def eval_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def image_path(data_root: Path, part: str, label: str, file: str) -> Path:
    sub = "seg_train/seg_train" if part == "train" else "seg_test/seg_test"
    return Path(data_root) / sub / label / file


def load_array(data_root: Path, rows: list[dict], img_size: int) -> np.ndarray:
    """Масив float32 форми (N, 3, S, S) у порядку rows."""
    tf = eval_transform(img_size)
    out = np.empty((len(rows), 3, img_size, img_size), dtype=np.float32)
    for i, r in enumerate(rows):
        with Image.open(image_path(data_root, r["part"], r["label"], r["file"])) as im:
            out[i] = tf(im.convert("RGB")).numpy()
    return out
