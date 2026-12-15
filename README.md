
# Automatic Inverse Design of Metamaterial Absorbers via Variational Latent Manifold Learning and Generative Modeling

## Methodological Framework

The proposed methodology formulates electromagnetic inverse design
as a generative learning problem over a low-dimensional geometric
manifold. Rather than operating directly on high-dimensional unit-cell
geometries or predefined parametric design spaces, the framework
learns a continuous latent representation of structurally diverse
metamaterial configurations.

A variational autoencoder (VAE) establishes a probabilistic mapping
between the geometry space and a four-dimensional latent domain.
A generative adversarial network (GAN) subsequently learns the
distribution of the encoded representations, enabling the exploration
of new candidate geometries within the learned manifold.

The methodology separates three principal stages:

- Variational latent representation learning
- Adversarial distribution learning in the latent domain
- Geometry reconstruction and full-wave electromagnetic validation

Candidate selection is governed by electromagnetic performance
criteria evaluated in CST Microwave Studio.

## MAG-500 Dataset

**MAG-500 (Metamaterial Absorber Geometry Dataset)** is a collection
of planar metamaterial unit-cell geometries developed for
electromagnetic inverse design, latent representation learning,
and deep generative modeling.

The dataset encompasses multiple topology families, including
square and circular resonators, concentric structures,
frequency-selective surfaces (FSS), and multi-resonator
configurations.

Unlike conventional parameterized datasets, the geometric design
space is not restricted to a universal parameter vector or a single
predefined topology.

Structural variations include resonator dimensions, metallic
connectivity, slot widths, spatial arrangements, symmetry,
anisotropy, and metal coverage.

All geometries are mapped to a normalized 128 × 128 × 3
image representation prior to latent-space learning.

**Dataset access:** [MAG-500](./MAG-500/)

**Dataset documentation:** [MAG-500 README](./MAG-500/README.md)

## Dataset Ownership and Availability

MAG-500 was developed as part of the authors' research on
electromagnetic metamaterial absorbers and is the intellectual
property of the research team.

The collection is publicly available to support further research
in electromagnetic inverse design, geometric representation
learning, and latent-space generative modeling.

The released collection includes subsequently generated geometry
samples and is not an exact archival copy of the dataset used
to obtain the originally reported experimental results.

Researchers using or extending MAG-500 are requested to cite
the associated manuscript and acknowledge the original source.

## Network Configuration

The training configuration reported in the manuscript is
summarized below.

| Parameter | VAE | GAN |
|---|---|---|
| Latent representation dimension | 4 | 4 |
| Optimizer | Adam | Adam |
| Learning rate | 1e-4 | 1e-3 |
| Batch size | 32 | 1 |
| Training epochs | 5000 | 100 |
| Objective | Reconstruction + KL divergence | Binary cross-entropy |

The VAE objective corresponds to the negative evidence lower
bound (ELBO), with a KL divergence weighting coefficient
of β = 1.

The adversarial learning stage operates exclusively on the
VAE-encoded latent representations rather than directly on
the original high-dimensional geometry images.

## Installation

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

## Data Organization

The implementation supports both a common image directory
and predefined cross-validation folds.

```text
MAG-500/
    1.png
    2.png
    ...
    500.png
```

Alternatively:

```text
MAG-500/
    fold_1/
    fold_2/
    ...
    fold_k/
```

Predefined folds allow related geometric configurations to
remain within the same partition, reducing information leakage
between training and validation sets.

The dataset size and available folds are determined automatically
from the supplied data.

## Training and Evaluation

### Reconstruction Performance and Epistemic Uncertainty

```bash
python cross_validate.py --data MAG-500 --out runs/cv
```

Reconstruction performance is evaluated using mean absolute
error (MAE), root mean squared error (RMSE), mean squared
error (MSE), coefficient of determination (R²), and structural
similarity index (SSIM).

Epistemic uncertainty is estimated through Monte Carlo dropout
during inference, providing spatially resolved uncertainty
estimates for reconstructed geometries.

### Sensitivity Analysis

```bash
python ablation.py --data MAG-500 --out runs/ablation
```

The implementation supports training-set size analysis and
latent dimensionality assessment through the `--latent-dim`
argument of the cross-validation script.

These analyses examine the relationship between representation
capacity, dataset size, and geometric reconstruction fidelity.

### Variational Representation Learning

```bash
python train_vae.py --data MAG-500 --out runs/vae
```

The VAE learns a probabilistic representation of the geometric
design space through joint reconstruction and latent distribution
regularization.

### Adversarial Latent Distribution Learning

```bash
python train_gan.py --data MAG-500 --vae runs/vae --out runs/gan
```

The generator learns to synthesize latent vectors consistent
with the distribution of the encoded geometries, while the
discriminator distinguishes generated samples from
VAE-encoded representations.

### Latent-Space Design Synthesis

```bash
python generate.py --gan runs/gan --vae runs/vae --n 10 --out runs/generated
```

Generated latent vectors are mapped back to the geometric
domain using the trained VAE decoder, providing candidate
unit-cell configurations for subsequent electromagnetic
evaluation.

## Electromagnetic Validation

Decoded geometries are exported as DXF files for subsequent
full-wave electromagnetic analysis in CST Microwave Studio.

```bash
python export_dxf.py runs/generated/design_001.png design_001.dxf --period UNIT_CELL_PERIOD
```

Replace `UNIT_CELL_PERIOD` with the numerical value of the
physical unit-cell period.

The absorption coefficient is defined as:

$$
\alpha(\omega,\theta)
=1-|S_{11}(\omega,\theta)|^2-|S_{21}(\omega,\theta)|^2.
$$

For grounded metamaterial absorbers with negligible
transmission:

$$
\alpha(\omega,\theta)\approx1-|S_{11}(\omega,\theta)|^2.
$$

The electromagnetic screening procedure evaluates broadband
absorption and angular stability using full-wave simulation
results.

```bash
python screen.py results/design_001.csv
```

The input CSV contains frequency values in GHz followed by
the corresponding absorption values at different incidence
angles.

The `--s11-db` option supports reflection coefficients
expressed in decibels.

Candidate geometries satisfying the prescribed electromagnetic
performance criteria are retained. Otherwise, new latent
samples are generated and evaluated.

The reported neural inference time refers to candidate
generation and excludes downstream CST validation.

## Morphological Characterization

The geometric coverage of MAG-500 can be characterized using
topology-independent morphological descriptors:

- Number of connected components
- Euler characteristic
- Metallic area fraction
- Shape anisotropy
- Distance-transform-based local feature widths

```bash
python descriptors.py --data MAG-500
```

These descriptors characterize structural complexity,
connectivity, geometric elongation, and spatial coverage
independently of topology-specific parameterizations.

## Latent-Space Interpretability

Latent traversals are performed by varying individual latent
coordinates within the interval [-3, 3] while keeping the
remaining coordinates fixed.

The decoded configurations provide a qualitative assessment
of the geometric variations captured by the learned manifold,
including connectivity, radial symmetry, enclosure, topology,
and spatial distribution of metallic features.

The traversal analysis is restricted to geometric interpretation
and does not establish a direct correspondence between individual
latent coordinates and electromagnetic response parameters.

## Visualization

```bash
python plots.py cv --run runs/cv
```

Available visualization modes include:

- Cross-validation performance (`cv`)
- Adversarial training dynamics (`gan`)
- Sensitivity analysis (`ablation`)
- Latent-space traversals (`traversal`)

## Computational Outputs

The implementation provides the following computational
outputs:

- `cv_results.csv`: Fold-level reconstruction metrics and
  Monte Carlo dropout uncertainty statistics.
- `ablation_results.csv`: Training-set size sensitivity results.
- Trained variational and adversarial network parameters.
- Generated unit-cell geometries for electromagnetic validation.

## Citation

When using the methodology, source code, or MAG-500 dataset,
please cite the associated manuscript:

**Automatic Inverse Design of Metamaterial Absorbers via
Variational Latent Manifold Learning and Generative Modeling.**

IEEE Transactions on Artificial Intelligence.

**Code repository:**

https://github.com/atsh181/Metamaterial-Inverse-Design/

**Dataset:** [MAG-500](./MAG-500/)

## Acknowledgment

The methodology, source code, and MAG-500 dataset were
developed as part of the authors' research on generative
modeling and electromagnetic inverse design.

Please acknowledge the original research team when using
or extending the resources provided in this repository.
