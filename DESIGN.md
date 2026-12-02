# Marulho — Mathematical Design & Supervision Accounting

## 1. Core Pipeline

Marulho builds hierarchical representations and closed-form classifiers for 2D images, 2D spectrograms, and 1D sequences without backpropagation, SGD, or pretrained weights:

```text
Raw Input (2D Image / 2D Spectrogram / 1D Sequence)
  │
  ▼
[1] Multi-Scale ZCA Patch Stem (ColorZCAPatchBank / TemporalZCAPatchBank)
    Local Contrast Normalization (LCN) + Patch-ZCA + spherical s-means++ + CReLU
    (Triton kernels: fused_channel_moments + fused_lcn_crelu)
  │
  ▼
[2] Hierarchical Operator Stages (Stages 1..4 for 2D; Stages 1..3 for 1D)
    • Channel projection: unsupervised PCA, or closed-form HybridDiscCh (QR([U_pca, SVD(W_ridge)]))
    • Local spatial/temporal filter bank: Patch-ZCA + spherical s-means++ + CReLU
    • Multi-scale pooling pyramid (RichPyr)
    • Dedicated second-order spatial/temporal covariance stage (CovStage)
  │
  ▼
[3] Unsupervised StageSoftZCA Hypersphere Whitening
    z_w = L2Norm((z - μ) + ((z - μ) V · scale) V^T)   [unsupervised SVD, no labels]
  │
  ▼
[4] Per-Stage AGOP Metric Warping + Streaming Multi-Kernel Ridge Head
    • Matrix-free O(D · r) LowRankRFM estimating E[J^T J]
    • Johnson-Lindenstrauss orthonormal class sketch Q_jl ∈ R^{C × 128} when C > 128
    • Residual power-weighted warp: z' = L2Norm(z + β · U Λ^p U^T z)
    • Triton kernel: fused_gemm_multikernel (centered Depth-2 Cho-Saul + Laplace RBF)
    • Single-pass O(N · M) streaming Gram accumulation (KtK, KtY) in fp64, solved in fp64
  │
  ▼
[5] Continual Analytic Learner (MarulhoContinualMachine)
    • Seed-regenerated CReLU primal projections (0 MB stored projections when compact_memory=True)
    • Packed upper-triangle fp32 primal Gram matrix G_triu + B, upcast to fp64 for the final solve
    • frozen_t0: backbone fixed after Task 0 (0 labeled replay, 0 unlabeled anchors)
    • progressive_procrustes: adds Subspace Orthogonal Procrustes R = I + Q(R_k - I)Q^T and
      retains a bounded unlabeled anchor_buffer (e.g. 512 raw images) for alignment and
      residual-branch background negatives (counted in total_state_mb)
```

---

## 2. Supervision Accounting

No component uses backpropagation or pretrained weights. Label usage per component:

| Component | Uses Task Labels `y`? | Closed-Form Rule |
| :--- | :---: | :--- |
| `ColorZCAPatchBank` / `TemporalZCAPatchBank` | No | LCN + Patch-ZCA + spherical s-means++ |
| `fit_unsupervised()` hierarchy | No | Per-stage channel PCA + Patch-ZCA + spherical s-means++ |
| `StageSoftZCA` | No | Per-stage randomized SVD whitening on raw stage outputs |
| `MarulhoContinualMachine(mode="frozen_t0")` backbone | No | Unsupervised hierarchy fitted on Task-0 inputs only |
| `fit_discriminative_hierarchy()` (`HybridDiscCh`) | Yes | Single-pass Ridge `W` → `SVD(W)` → QR merge with PCA |
| `PerStageAGOPMetric` (`LowRankRFM` + JL sketch) | Yes | Kernel Ridge Jacobian outer product $M = \mathbb{E}[J^\top J]$ |
| `MarulhoMultiKernelHead` | Yes | `fp64` Gram accumulation and `fp64` Cholesky ridge solve |
| `MarulhoContinualMachine` primal head | Yes | `fp32` primal Gram accumulation/packing; `fp64` Cholesky solve |

---

## 3. Built-In Priors vs. Learned Parameters

| Built-In Priors | Learned From Data (Closed Form) |
| :--- | :--- |
| LCN, CReLU polarity splitting, pooling grids | 2D and 1D ZCA patch filter banks (`w_eff`, `b_eff`) |
| Stage topology and default stage weights `(0.75, 1.00, 1.25, 1.35, 1.15, 1.10)` | Inter-stage channel subspaces (`ch_pca`: PCA or `HybridDiscCh`) and higher-order filters |
| Kernel family (Cho-Saul + Laplace), AGOP & Procrustes operators | Second-order covariance projections (`cov_proj`) and Soft-ZCA bases (`V_list`) |
| Cholesky ridge solver | AGOP eigenvectors (`U_list`, `betas`), Nyström weights (`alpha`), continual ridge weights (`W_sol`) |

---

## 4. Precision, Replay, and Evaluation Notes

1. **Gram precision:** `MarulhoMultiKernelHead` accumulates and solves `KtK` and `KtY` in `fp64`. `MarulhoContinualMachine` accumulates and stores its primal Gram matrix `G` in `fp32` to fit within a `< 48 MB` state budget, and upcasts `G` and `B` to `fp64` for the final Cholesky solve.
2. **Continual replay accounting:** `frozen_t0` stores `0` labeled replay samples and `0` unlabeled anchors; its low forgetting is a mathematical consequence of freezing the backbone after Task 0 and solving analytic ridge on an accumulated Gram matrix (the same mechanism as ACIL and RanPAC). `progressive_procrustes` stores `0` labeled replay samples but retains a bounded unlabeled `anchor_buffer` of past raw inputs for Procrustes alignment and residual-branch negatives, measured and included in `memory_report()["total_state_mb"]`.
3. **Hyperparameter vs. design splits:** Per-run regularization (`lam`) and AGOP warp strength (`betas`) are tuned on held-out validation splits (including strictly disjoint Parquet shards on ImageNet-1K). Architectural defaults (layer widths, `gamma`, stage weights) were iterated across earlier research logs that also reported on `--split test`; new design sweeps should use `--split val`.
