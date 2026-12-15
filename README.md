
# VAE–GAN Inverse Design of Metamaterial Absorbers

This repository provides the implementation of the method presented in:

**Automatic Inverse Design of Metamaterial Absorbers via
Variational Latent Manifold Learning and Generative Modeling**

IEEE Transactions on Artificial Intelligence

## Overview

The proposed framework combines variational autoencoders (VAEs)
and generative adversarial networks (GANs) for the automated
design of wideband metamaterial absorbers.

The VAE maps high-dimensional unit-cell geometries into a
four-dimensional continuous latent space. The GAN learns the
distribution of the encoded latent vectors and generates new
samples within this space. The trained VAE decoder reconstructs
these samples into candidate absorber geometries.

The generated designs are subsequently evaluated through
full-wave electromagnetic simulations in CST Microwave Studio
to assess their absorption performance and angular stability.

## Dataset

The geometry dataset includes multiple metamaterial topology
families, such as:

- Square and circular resonators
- Concentric and multi-resonator structures
- Frequency-selective surfaces (FSS)
- Symmetric and asymmetric configurations
- Connected and disconnected metallic patterns
- Geometries with varying gaps, slot widths, and resonator dimensions

The designs represent a diverse geometric space rather than
a parameter sweep of a single predefined topology.

Images are resized to 128 × 128 × 3 and normalized to [0, 1]
before training.

The recovered original geometry images and newly generated
synthetic extensions are identified by their provenance.
The synthetic extensions are supplementary samples and are
not presented as part of the original experimental dataset.

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Data Organization

The implementation supports two dataset layouts:

```text
data/
    1.png
    2.png
    ...
```

Alternatively, predefined cross-validation folds can be used:

```text
data/
    fold_1/
    fold_2/
    ...
    fold_k/
```

Predefined folds are recommended when multiple geometric
variants belong to the same topology family.

The dataset size and number of predefined folds are determined
from the supplied data.

## Training and Evaluation

### 1. VAE Cross-Validation

```bash
python cross_validate.py --data data --out runs/cv
```

The evaluation includes MAE, RMSE, MSE, R², SSIM, and epistemic
uncertainty estimated using Monte Carlo dropout.

### 2. Dataset Size and Latent Dimension Analysis

```bash
python ablation.py --data data --out runs/ablation
```

Latent dimension sensitivity can be investigated using the
`--latent-dim` argument in the cross-validation script.

### 3. VAE Training

```bash
python train_vae.py --data data --out runs/vae
```

### 4. GAN Training

```bash
python train_gan.py --data data --vae runs/vae --out runs/gan
```

The GAN is trained on the latent representations obtained
from the trained VAE rather than directly on the geometry images.

### 5. Geometry Generation

```bash
python generate.py --gan runs/gan --vae runs/vae --n 10 --out runs/generated
```

The generated latent vectors are decoded into new candidate
unit-cell geometries.

## Electromagnetic Validation

Generated geometries can be exported in DXF format for
import into CST Microwave Studio.

```bash
python export_dxf.py runs/generated/design_001.png design_001.dxf --period <unit-cell period>
```

Full-wave simulations are performed separately in CST.
The resulting electromagnetic responses can be screened using:

```bash
python screen.py results/design_001.csv
```

The input CSV contains frequency values in GHz followed by
absorption values for the corresponding incidence angles.
For S11 values expressed in dB, use the `--s11-db` option.

## Morphological Analysis

The geometric diversity of the dataset can be characterized using:

- Connected components
- Euler number
- Metallic area coverage
- Shape anisotropy
- Local feature widths based on the distance transform

```bash
python descriptors.py --data data
```

## Visualization

The plotting utilities support reconstruction performance,
GAN training dynamics, ablation studies, and latent-space
traversals.

```bash
python plots.py cv --run runs/cv
```

Other available plotting modes include `gan`, `ablation`,
and `traversal`.

## Output Files

- `cv_results.csv`: Cross-validation metrics and uncertainty estimates.
- `ablation_results.csv`: Dataset size sensitivity results.
- Trained VAE and GAN models.
- Generated unit-cell geometry images.

## Citation

If you use this implementation in your research, please cite
the associated manuscript.
