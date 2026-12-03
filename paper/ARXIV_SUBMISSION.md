# arXiv Submission Checklist & Copy-Paste Metadata

## 1. Ready-to-Upload Bundles
- **Direct arXiv upload (recommended):** `paper/marulho_arxiv.tar.gz`
  - Contains `main.tex` (with `\pdfoutput=1`), pre-compiled `main.bbl` (all 26 `plainnat` references), and the 4 vector PDF figures in `figures/`.
  - Note: `.bib` and `.png` files are intentionally excluded per arXiv guidelines.
- **Overleaf preview bundle (optional, to visually inspect the compiled PDF first):** `paper/marulho_overleaf.zip`
  - Contains `main.tex`, `refs.bib`, and `figures/*.pdf`. Upload via **Overleaf → New Project → Upload Project** to inspect every page and table before submitting to arXiv.

## 2. Copy-Paste Fields for the arXiv Web Form

### Title
```text
Marulho: Learning Hierarchical Representations and Continual Classifiers Without Backpropagation
```

### Authors
```text
Thiago Maceno Rocha Goulart
```

### Categories
- **Primary:** `cs.LG` (Machine Learning)
- **Cross-list:** `cs.CV` (Computer Vision and Pattern Recognition)
- **Optional Cross-list:** `cs.SD` (Sound)

### Abstract (copy-paste verbatim; 1,701 chars — under arXiv's 1,920-char limit)
```text
Modern vision and audio models rely on passing gradients backward through deep networks with stochastic gradient descent (SGD). We ask how far a strictly forward-only architecture can go when backpropagation across layers, iterative SGD, and pretrained weights are removed altogether. We present Marulho, a hierarchical spectral operator pipeline built entirely from closed-form linear algebra: local contrast normalization, double-precision patch ZCA whitening, spherical k-means, hybrid ridge/PCA channel projection, second-order spatial covariance, unsupervised hypersphere whitening, low-rank Average Gradient Outer Product (AGOP) metric warping, and single-pass Nystrom multi-kernel ridge regression. The same formulation handles 2D images, 2D spectrograms, 1D audio waveforms, and memory-bounded continual learning.

We develop the method step by step as a self-contained tutorial, prove positive semi-definiteness of the centered spherical mixture kernel via Schoenberg's theorem, and evaluate where closed-form hierarchies succeed and where gradient-trained networks remain ahead. Under a matched kernel head on CIFAR-100, Marulho's 5-stage hierarchy outperforms random CReLU features by +14.5 pp and single-layer Coates-Ng ZCA by +9.8 pp, reaching 65.46% +- 0.26% (3-seed dual TTA-6; 63.97% +- 0.30% single 2-view) under a configuration locked on a held-out validation split. The same locked configuration transfers unchanged to 96x96 STL-10 at 78.12% single-model (79.93% dual) with 16K unlabeled images, surpassing unsupervised kernel and Hebbian baselines while trailing augmented supervised WideResNet (87.3%). On one A100 GPU, Marulho streams 1.27M 224x224 ImageNet-1K images in a single pass at 830 img/s to reach 28.53% Top-1 (28.13% single branch), beating SoftHebb (27.3%) without SGD while trailing SGD-trained patch classifiers (36.0%-39.4%) and ResNet-18 (69.76%). In continual learning, a frozen unsupervised Task-0 backbone (<48 MB, zero replay) fitted on 2.5K images from 10 classes matches fitting on 5K images from 50 classes (50.4%-50.5% across B10-B50 Split-CIFAR-100), leading supervised ResNet-18+ACIL on balanced cross-domain transfer (76.1% vs. 51.7%) while losing overall accuracy once half the classes are supervised at B50 (50.5% vs. 60.1%).
```

### Comments
```text
Code, tests, and full benchmark logs (Apache-2.0): https://github.com/Tuafo/marulho
```
*(Update page count in Comments after arXiv/Overleaf compiles the PDF, e.g., `11 pages, 5 figures. Code, tests, and benchmark logs (Apache-2.0): https://github.com/Tuafo/marulho`.)*

### License
- Choose **CC BY 4.0** (recommended for open ML preprints) or **arXiv.org perpetual, non-exclusive license**.

## 3. Before Clicking "Submit"
1. **Verify the compiled PDF** on arXiv's Preview step (check every table width, Figure 1–4 placement, and that all 26 references resolve with zero `[?]`).
2. **Make `https://github.com/Tuafo/marulho` Public** on GitHub right before arXiv announces the paper so readers clicking the link in the paper and comments can access the repo.
