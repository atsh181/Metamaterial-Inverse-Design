"""k-fold cross-validation of the VAE with Monte Carlo dropout uncertainty (Sec. III-A)."""
import argparse
import csv
import os

import keras
import numpy as np

from common import fold_paths, load_images, metrics
from models import LATENT_DIM, decode, encode, mc_dropout
from train_vae import EPOCHS, fit_vae

MC_PASSES = 30
METRICS = ["MAE", "RMSE", "MSE", "R2", "SSIM"]


def evaluate(encoder, decoder, x_train, x_test, passes=MC_PASSES):
    row = {f"train_{k}": v for k, v in metrics(x_train, decode(decoder, encode(encoder, x_train))).items()}
    row.update({f"test_{k}": v for k, v in metrics(x_test, decode(decoder, encode(encoder, x_test))).items()})
    mean, var = mc_dropout(encoder, decoder, x_test, passes)
    row["test_UQ"] = float(var.mean())
    return row, mean, var


def write_results(rows, path):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
        for name, fn in (("mean", np.mean), ("std", np.std)):
            w.writerow({k: (name if k == "fold" else fn([r[k] for r in rows])) for k in keys})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/cv")
    p.add_argument("--folds", type=int, default=4, help="used only if --data has no fold* sub-directories")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    folds = fold_paths(a.data, a.folds, a.seed)
    print("images per fold:", [len(f) for f in folds])
    rows = []
    for k in range(len(folds)):
        keras.utils.set_random_seed(a.seed + k)
        out = os.path.join(a.out, f"fold_{k + 1}")
        x_test = load_images(folds[k])
        x_train = load_images([q for j, f in enumerate(folds) if j != k for q in f])
        encoder, decoder = fit_vae(x_train, out, a.epochs, a.latent_dim)
        row, mean, var = evaluate(encoder, decoder, x_train, x_test)
        n = min(8, len(x_test))
        np.savez_compressed(os.path.join(out, "test_examples.npz"), x=x_test[:n], recon=mean[:n], var=var[:n])
        rows.append({"fold": k + 1, "n_train": len(x_train), "n_test": len(x_test), **row})
        print({key: round(v, 5) if isinstance(v, float) else v for key, v in rows[-1].items()})

    write_results(rows, os.path.join(a.out, "cv_results.csv"))
    print("saved", os.path.join(a.out, "cv_results.csv"))


if __name__ == "__main__":
    main()
