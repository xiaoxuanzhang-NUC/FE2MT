# FE2MT

## Frequency-Enhanced Embedding Multimodal Transformer for HSI–LiDAR Collaborative Classification

> **Paper Status:** Under Review

FE2MT is a frequency-enhanced multimodal Transformer framework for collaborative classification of hyperspectral imagery (HSI) and LiDAR data. The framework jointly exploits local multidomain representations and global multimodal interactions to improve complementary feature learning across heterogeneous modalities.

Specifically, FE2MT incorporates wavelet-based frequency information into modality-specific token representations. Center-guided frequency fusion (CGF2) adaptively modulates high-frequency details based on low-frequency feature similarity to the center location. Adaptive dual-domain feature fusion (AD2F2) then dynamically balances frequency-domain features and their corresponding spectral-spatial or spatial features through token-wise gating.

Subsequently, a structured global multimodal Transformer encoder progressively integrates spatial self-attention enhancement (SpaSAE), adaptive dual-modal feature alignment (ADMFA), spectral self-attention enhancement (SpeSAE), and bidirectional cross-attention fusion (BCAF). Finally, a center-assisted classification strategy integrates classification (CLS) tokens with the corresponding center tokens of both modalities to jointly exploit global contextual and target-specific information.

## Framework

<p align="center">
  <img src="figures/Architecture.png" width="95%">
</p>

<p align="center">
  Overall architecture of the proposed FE2MT.
</p>

## Datasets

Experiments are conducted on three widely used HSI–LiDAR datasets: Houston2013, MUUFL, and Trento.

The datasets should be organized as follows:

```text
data/
├── Houston2013/
│   ├── hsi.mat
│   ├── lidar.mat
│   └── gt.mat
├── MUUFL/
│   ├── hsi.mat
│   ├── lidar.mat
│   └── gt.mat
└── Trento/
    ├── hsi.mat
    ├── lidar.mat
    └── gt.mat
```

The variables stored in the MAT files should be named `HSI`, `LiDAR`, and `gt`, respectively.

## Requirements

* Python 3.13.2
* PyTorch 2.7.1
* CUDA 12.8
* NumPy 2.2.6
* SciPy 1.16.1
* scikit-learn 1.7.1
* Matplotlib 3.10.0

Install dependencies:

```bash
pip install -r requirements.txt
```

## Project Structure

```text
FE2MT/
├── data/
├── figures/
│   ├── Architecture.png
│   ├── houston_result.png
│   ├── muufl_result.png
│   └── trento_result.png
├── data_loader.py
├── fe2mt.py
├── train.py
├── visualize_results.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Usage

### Houston2013

```bash
python train.py --dataset_root data/Houston2013
```

### MUUFL

```bash
python train.py --dataset_root data/MUUFL --train_per_class 60
```

### Trento

```bash
python train.py --dataset_root data/Trento
```

Experimental configuration:

* Training samples per class: 20 for Houston2013 and Trento, 60 for MUUFL
* Patch size: 16
* Embedding dimension: 128
* Transformer depth: 4
* Number of attention heads: 8
* Dropout rate: 0.1
* Training epochs: 100
* Batch size: 64
* Optimizer: Adam
* Learning rate: 1e-4
* Learning rate scheduler: CosineAnnealingLR (minimum learning rate: 1e-6)
* Number of runs: 10

## Results

The quantitative results are reported as the mean and standard deviation over 10 independent runs with different random seeds.

| Dataset     |       OA (%) |       AA (%) |    Kappa (%) |
| ----------- | -----------: | -----------: | -----------: |
| Houston2013 | 96.60 ± 0.52 | 97.07 ± 0.45 | 96.32 ± 0.57 |
| MUUFL       | 89.70 ± 0.50 | 89.90 ± 0.49 | 86.54 ± 0.63 |
| Trento      | 99.20 ± 0.37 | 98.71 ± 0.41 | 98.93 ± 0.49 |

## Classification Maps

<p align="center">
  <img src="figures/houston_result.png" width="85%">
</p>

<p align="center">
  Classification result on the Houston2013 dataset.
</p>

<p align="center">
  <img src="figures/muufl_result.png" width="85%">
</p>

<p align="center">
  Classification result on the MUUFL dataset.
</p>

<p align="center">
  <img src="figures/trento_result.png" width="85%">
</p>

<p align="center">
  Classification result on the Trento dataset.
</p>