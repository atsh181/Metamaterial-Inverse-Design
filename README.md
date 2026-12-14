# VAE–GAN inverse design of metamaterial absorbers

Implementation of the method in *Automatic Inverse Design of Metamaterial Absorbers via Variational Latent Manifold Learning and Generative Modeling* .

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

## Data Availability

The repository includes an extended set of representative
unit-cell geometries for testing and exploring the framework.
The original training dataset is available upon reasonable
request following publication.

Contact information will be provided upon publication.
