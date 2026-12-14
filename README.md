# VAE–GAN inverse design of metamaterial absorbers

Implementation of the method in *Automatic Inverse Design of Metamaterial Absorbers via Variational Latent Manifold Learning and Generative Modeling* (IEEE Transactions on Artificial Intelligence, under review).

A VAE learns a 4-D latent manifold of unit-cell geometry images. A GAN learns the distribution of the encoded latent vectors. Generated latent vectors are decoded into candidate geometries, which are exported for full-wave validation in CST Microwave Studio.

## Installation

```bash
pip install -r requirements.txt
```

## Data

Unit-cell images in any common image format; they are resized to 128 × 128 × 3 and scaled to [0, 1]. Either layout works:

```
data/                 all images in one folder (folds are drawn at random), or
data/fold_1 … fold_k  predefined folds (recommended, so that variants of one geometry share a fold)
```

The number of images and folds is read from the data.

## Usage

```bash
# Cross-validation: reconstruction metrics and MC-dropout uncertainty
python cross_validate.py --data data --out runs/cv            # --latent-dim for the sensitivity study
python ablation.py       --data data --out runs/ablation      # training-set size study

# Final models and generation
python train_vae.py --data data --out runs/vae
python train_gan.py --data data --vae runs/vae --out runs/gan
python generate.py  --gan runs/gan --vae runs/vae --n 10 --out runs/generated
python export_dxf.py runs/generated/design_001.png design_001.dxf --period <unit-cell period>

# Screening of CST results: CSV with frequency (GHz) followed by one column per incidence angle
python screen.py results/design_001.csv            # absorption values; use --s11-db for S11 in dB

# Figures and dataset description
python plots.py cv --run runs/cv            # also: gan, ablation, traversal
python descriptors.py --data data
```

The results files are `cv_results.csv` (per-fold values, mean and std of MAE, RMSE, MSE, R², SSIM and MC-dropout variance) and `ablation_results.csv`.

## Configuration

| | VAE | GAN |
|---|---|---|
| Architecture | Table I; latent dimension 4 | G: 3 → 16 → 32 → 4 (ReLU, linear output); D: 4 → 256 → 128 → 64 → 1 (ReLU, dropout 0.3, sigmoid) |
| Loss | per-image summed BCE + KL, β = 1 | binary cross-entropy, Eqs. (7)–(8) |
| Optimizer | Adam, lr 1e-4, gradient-norm clip 1.0 | Adam, lr 1e-3 (G and D) |
| Batch / epochs | 32 / 5000 | 1 / 100 |
| Other | dropout 0.15 (also used for 30 MC-dropout passes); log-variance clipped to [−10, 10] | trained on the encoder means µ(x) |

Screening (Sec. II-J): 7–12 GHz on a 50-segment grid; absorption > 80 % over a contiguous band of at least 1.5 GHz at normal incidence, and > 80 % over that band up to 45°.

## Relation to the published results

This is a clean implementation that follows the manuscript. It was not used to produce the results reported in the paper. It differs from the original research code as follows:

- One VAE (Table I, latent dimension 4) is used throughout. In the original code, the GAN was trained on the mean and log-variance of a separate VAE with a 2-D latent space.
- The GAN is trained on the encoder means of this VAE. Its discriminator has one output, as in Table I; the original discriminator had three.
- The GAN is implemented in Keras; the original was in PyTorch.
- DXF export keeps the image orientation and scales to the unit-cell period. The original mirrored the image vertically and used unit pixels.
- `screen.py` implements the criteria of Sec. II-J; in the original work, this screening was done in CST.
- The ablation and cross-validation use seeded data splits.
