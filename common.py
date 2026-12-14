import os

import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 128
CHANNELS = 3
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def list_images(directory):
    return sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXT))


def load_images(paths):
    imgs = [np.asarray(Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE))) for p in paths]
    return np.stack(imgs).astype("float32") / 255.0


def fold_paths(data_root, k=4, seed=0):
    """Image paths per fold.

    Sub-directories whose names start with 'fold' are used as predefined folds
    (recommended, so that variants of one geometry stay in one fold). Otherwise
    all images in data_root are split at random into k folds.
    """
    subdirs = sorted(d for d in os.listdir(data_root)
                     if os.path.isdir(os.path.join(data_root, d)) and d.lower().startswith("fold"))
    if subdirs:
        return [list_images(os.path.join(data_root, d)) for d in subdirs]
    paths = np.array(list_images(data_root))
    if len(paths) < k:
        raise ValueError(f"Found {len(paths)} images in {data_root}; need at least {k}.")
    order = np.random.default_rng(seed).permutation(len(paths))
    return [sorted(paths[idx].tolist()) for idx in np.array_split(order, k)]


def all_paths(data_root):
    paths = [p for fold in fold_paths(data_root, k=1) for p in fold]
    if not paths:
        raise ValueError(f"No images found in {data_root}.")
    return paths


def metrics(x, x_hat):
    err = x - x_hat
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((x - x.mean()) ** 2)) + 1e-12
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(mse)),
        "MSE": mse,
        "R2": 1.0 - float(np.sum(err ** 2)) / ss_tot,
        "SSIM": float(np.mean(tf.image.ssim(x, x_hat, max_val=1.0))),
    }
