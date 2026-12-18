"""Dataset and preprocessing. Used by the notebook (training) and by the GUI (demo).

Every model receives the same input: a batch of N x 1 x 48 x 48 float images in [0, 1].
Models that need another size or 3 channels convert it themselves.
"""
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
IMG_SIZE = 48
CACHE = Path(__file__).parent / "data" / "fer2013_clean.npz"
SPLITS = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# ---------- preprocessing (same function for training images and webcam faces) ----------
def preprocess(face):
    """Gray or RGB uint8 face crop -> 48x48 gray uint8 with equalised contrast."""
    if face.ndim == 3:
        face = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    if face.shape != (IMG_SIZE, IMG_SIZE):
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return _clahe.apply(face)


# ---------- loading and cleaning ----------
def load_raw():
    """Download FER2013 (first time only) and return images, labels, split names."""
    import kagglehub  # only needed for training, not for the GUI

    folder = Path(kagglehub.dataset_download("deadskull7/fer2013"))
    df = pd.read_csv(next(folder.rglob("fer2013.csv")))
    images = np.stack([np.array(p.split(), dtype=np.uint8) for p in df["pixels"]])
    return (
        images.reshape(-1, IMG_SIZE, IMG_SIZE),
        df["emotion"].to_numpy(),
        df["Usage"].map(SPLITS).to_numpy(),
    )


def find_bad_images(images, split):
    """Return two masks: blank images, and exact copies of an image already kept.

    Test is checked first, then val, then train. So when the same picture is in
    two splits, the copy in the training set is the one removed (no data leakage).
    """
    blank = images.reshape(len(images), -1).std(axis=1) == 0
    duplicate = np.zeros(len(images), dtype=bool)
    seen = set()
    for name in ["test", "val", "train"]:
        for i in np.where((split == name) & ~blank)[0]:
            key = images[i].tobytes()
            duplicate[i] = key in seen
            seen.add(key)
    return blank, duplicate


def load_data():
    """Return {'train': (x, y), 'val': ..., 'test': ...}, cleaned and preprocessed."""
    if not CACHE.exists():
        images, labels, split = load_raw()
        blank, duplicate = find_bad_images(images, split)
        keep = ~(blank | duplicate)
        images = np.stack([preprocess(im) for im in images[keep]])
        labels, split = labels[keep], split[keep]
        arrays = {}
        for name in ["train", "val", "test"]:
            arrays[f"x_{name}"] = images[split == name]
            arrays[f"y_{name}"] = labels[split == name]
        CACHE.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHE, **arrays)
    d = np.load(CACHE)
    return {name: (d[f"x_{name}"], d[f"y_{name}"]) for name in ["train", "val", "test"]}


# ---------- batches ----------
def to_input(x):
    """uint8 images (N x 48 x 48) -> float model input (N x 1 x 48 x 48) in [0, 1]."""
    return torch.as_tensor(x).unsqueeze(1).float() / 255


def augment(x):
    """Random flip, rotation (+/-15 deg), zoom and shift (+/-10%), different per image."""
    n, device = len(x), x.device

    def rand(low, high):
        return torch.empty(n, device=device).uniform_(low, high)

    angle = rand(-15, 15) * math.pi / 180
    zoom = rand(0.9, 1.1)
    flip = torch.where(rand(0, 1) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    matrix = torch.stack(
        [
            torch.stack([cos * flip, -sin, rand(-0.2, 0.2)], dim=1),  # 0.2 = 10% of width
            torch.stack([sin * flip, cos, rand(-0.2, 0.2)], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def batches(x, y, batch_size, train=False):
    """Yield (input, label) batches. x and y are tensors already on the GPU/CPU."""
    order = torch.randperm(len(x), device=x.device) if train else torch.arange(len(x), device=x.device)
    for idx in order.split(batch_size):
        xb = to_input(x[idx])
        yield (augment(xb) if train else xb), y[idx]


def class_weights(y):
    """Rare classes count more in the loss. The square root keeps 'disgust' from dominating."""
    counts = np.bincount(y, minlength=len(CLASSES))
    w = np.sqrt(counts.mean() / counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)
