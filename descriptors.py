"""Topology-independent morphological descriptors of the dataset (Sec. II-H)."""
import argparse
import csv
import math
import os

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import exposure, feature, filters, measure, morphology
from skimage.color import rgb2gray
from skimage.morphology import disk

from common import all_paths, load_images

FEATURES = ["area_frac", "perimeter", "euler_number", "n_components", "largest_comp_frac", "compactness",
            "anisotropy", "edge_density", "sym_h", "sym_v", "sym_hv", "min_width", "median_width"]


def binary_mask(img):
    g = exposure.equalize_adapthist(rgb2gray(img), clip_limit=0.02)
    mask = g < filters.threshold_otsu(g)
    if not 0.02 <= mask.mean() <= 0.80:
        mask = ~mask
    mask = morphology.remove_small_objects(mask, max_size=39)
    mask = morphology.remove_small_holes(mask, max_size=39)
    return morphology.closing(morphology.opening(mask, disk(1)), disk(1))


def describe(m):
    props = measure.regionprops(measure.label(m, connectivity=2))
    if not props:
        return dict.fromkeys(FEATURES, 0.0) | {"area_frac": float(m.mean())}
    largest = max(props, key=lambda r: r.area)
    perim = float(measure.perimeter(m, neighborhood=8))
    eig = np.sort(largest.inertia_tensor_eigvals)[::-1]
    s = m.astype(np.float32)
    s = (s - s.mean()) / (s.std() + 1e-8)
    width = distance_transform_edt(m)[morphology.skeletonize(m)]
    return {
        "area_frac": float(m.mean()),
        "perimeter": perim,
        "euler_number": float(measure.euler_number(m, connectivity=2)),
        "n_components": float(len(props)),
        "largest_comp_frac": largest.area / m.sum(),
        "compactness": 4.0 * math.pi * m.sum() / (perim ** 2 + 1e-8),
        "anisotropy": float((eig[0] + 1e-8) / (eig[-1] + 1e-8)),
        "edge_density": float(feature.canny(m.astype(float), sigma=1.0).mean()),
        "sym_h": float(np.mean(s * np.fliplr(s))),
        "sym_v": float(np.mean(s * np.flipud(s))),
        "sym_hv": float(np.mean(s * np.flipud(np.fliplr(s)))),
        "min_width": float(width.min()) if width.size else 0.0,
        "median_width": float(np.median(width)) if width.size else 0.0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/descriptors")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    paths = all_paths(a.data)
    feats = [describe(binary_mask(img)) for img in load_images(paths)]
    with open(os.path.join(a.out, "descriptors.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file"] + FEATURES)
        w.writeheader()
        w.writerows({"file": os.path.basename(q), **d} for q, d in zip(paths, feats))
    table = np.array([[d[k] for k in FEATURES] for d in feats])
    with open(os.path.join(a.out, "descriptor_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "min", "max", "mean", "std"])
        for k, col in zip(FEATURES, table.T):
            w.writerow([k, col.min(), col.max(), col.mean(), col.std()])
    print(f"{len(paths)} images; summary in {a.out}")


if __name__ == "__main__":
    main()
