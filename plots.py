"""Figures from the outputs of the training scripts.

  python plots.py cv        --run runs/cv          training loss (mean +/- std) and uncertainty panel
  python plots.py gan       --run runs/gan         generator and discriminator losses
  python plots.py ablation  --run runs/ablation    error, SSIM and uncertainty vs training ratio
  python plots.py traversal --run runs/vae         latent traversals of the decoder
"""
import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np

from models import decode


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", "NA") else np.nan for r in rows]) for k in rows[0]}


def cv(run):
    hist = [read_csv(p) for p in sorted(glob.glob(os.path.join(run, "fold_*", "history.csv")))]
    n = min(len(h["loss"]) for h in hist)
    loss = np.stack([h["loss"][:n] for h in hist])
    epochs = np.arange(1, n + 1)
    plt.figure(figsize=(5, 3.2))
    plt.plot(epochs, loss.mean(0), label="mean")
    plt.fill_between(epochs, loss.mean(0) - loss.std(0), loss.mean(0) + loss.std(0), alpha=0.3, label="±1 std")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run, "training_loss.png"), dpi=300)
    plt.close()

    ex = [np.load(p) for p in sorted(glob.glob(os.path.join(run, "fold_*", "test_examples.npz")))]
    x = np.concatenate([e["x"][:2] for e in ex])
    recon = np.concatenate([e["recon"][:2] for e in ex])
    var = np.concatenate([e["var"][:2] for e in ex])
    rows = [x, recon, np.abs(x - recon).mean(-1), var.mean(-1)]
    fig, axes = plt.subplots(4, len(x), figsize=(1.6 * len(x), 6.6), squeeze=False)
    for r, (imgs, label) in enumerate(zip(rows, ["(a)", "(b)", "(c)", "(d)"])):
        for c in range(len(x)):
            axes[r, c].imshow(np.clip(imgs[c], 0, 1) if r < 2 else imgs[c], cmap=None if r < 2 else "gray")
            axes[r, c].axis("off")
        axes[r, 0].text(-0.1, 0.5, label, transform=axes[r, 0].transAxes, ha="right", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(run, "uncertainty_maps.png"), dpi=300)
    plt.close()


def gan(run):
    h = read_csv(os.path.join(run, "history.csv"))
    plt.figure(figsize=(5, 3.2))
    plt.plot(h["epoch"] + 1, h["loss_G"], label="Generator")
    plt.plot(h["epoch"] + 1, h["loss_D"], label="Discriminator")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run, "gan_loss.png"), dpi=300)
    plt.close()


def ablation(run):
    r = read_csv(os.path.join(run, "ablation_results.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, key, label in zip(axes, ["test_RMSE", "test_SSIM", "test_UQ"],
                              ["Reconstruction RMSE", "SSIM", "Epistemic variance"]):
        ax.plot(r["ratio"], r[key], marker="o")
        ax.set_xlabel("Training ratio")
        ax.set_ylabel(label)
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(run, "ablation.png"), dpi=300)
    plt.close()


def traversal(run, steps=7, span=3.0):
    decoder = keras.models.load_model(os.path.join(run, "decoder.keras"))
    d = decoder.input_shape[-1]
    values = np.linspace(-span, span, steps)
    fig, axes = plt.subplots(d, steps, figsize=(1.4 * steps, 1.5 * d), squeeze=False)
    for i in range(d):
        z = np.zeros((steps, d), dtype="float32")
        z[:, i] = values
        for j, img in enumerate(decode(decoder, z)):
            axes[i, j].imshow(np.clip(img, 0, 1))
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(f"{values[j]:+.1f}", fontsize=8)
        axes[i, 0].text(-0.1, 0.5, f"z[{i}]", transform=axes[i, 0].transAxes, ha="right", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(run, "latent_traversal.png"), dpi=300)
    plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figure", choices=["cv", "gan", "ablation", "traversal"])
    p.add_argument("--run", required=True)
    a = p.parse_args()
    {"cv": cv, "gan": gan, "ablation": ablation, "traversal": traversal}[a.figure](a.run)


if __name__ == "__main__":
    main()
