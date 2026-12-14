"""Dataset-size ablation: train on a fraction of the shuffled data, test on the rest."""
import argparse
import csv
import os

import keras
import numpy as np

from common import all_paths, load_images
from cross_validate import evaluate
from train_vae import EPOCHS, fit_vae


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/ablation")
    p.add_argument("--ratios", type=float, nargs="+", default=[0.75, 0.60, 0.40, 0.20])
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    x = load_images(all_paths(a.data))
    x = x[np.random.default_rng(a.seed).permutation(len(x))]
    rows = []
    for r in a.ratios:
        keras.utils.set_random_seed(a.seed)
        n = int(round(r * len(x)))
        if n < 1 or n >= len(x):
            raise ValueError(f"ratio {r} leaves an empty training or test set")
        encoder, decoder = fit_vae(x[:n], os.path.join(a.out, f"ratio_{int(r * 100)}"), a.epochs)
        row, _, _ = evaluate(encoder, decoder, x[:n], x[n:])
        rows.append({"ratio": r, "n_train": n, "n_test": len(x) - n, **row})
        print(rows[-1])

    path = os.path.join(a.out, "ablation_results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
