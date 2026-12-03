# Marulho: Learning Hierarchical Representations and Continual Classifiers Without Backpropagation

**Thiago Maceno Rocha Goulart**  
Code & logs (Apache-2.0): https://github.com/Tuafo/marulho

---

## Abstract

Modern vision and audio models rely on passing gradients backward through deep networks with stochastic gradient descent (SGD). We ask how far a strictly forward-only architecture can go when backpropagation across layers, iterative SGD, and pretrained weights are removed altogether. We present **Marulho**, a hierarchical spectral operator pipeline built entirely from closed-form linear algebra: local contrast normalization, double-precision patch ZCA whitening, spherical $k$-means, hybrid ridge/PCA channel projection, second-order spatial covariance, unsupervised hypersphere whitening, low-rank Average Gradient Outer Product (AGOP) metric warping, and single-pass Nyström multi-kernel ridge regression. The same formulation handles 2D images, 2D spectrograms, 1D audio waveforms, and memory-bounded continual learning.

We develop the method step by step as a self-contained tutorial, prove positive semi-definiteness of the centered spherical mixture kernel via Schoenberg's theorem, and evaluate where closed-form hierarchies succeed and where gradient-trained networks remain ahead. Under a matched kernel head on CIFAR-100, Marulho's 5-stage hierarchy outperforms random CReLU features by +14.5 pp and single-layer Coates–Ng ZCA by +9.8 pp, reaching 65.46% ± 0.26% (3-seed dual TTA-6; 63.97% ± 0.30% single 2-view) under a configuration locked on a held-out validation split. The same locked configuration transfers unchanged to 96×96 STL-10 at 78.12% single-model (79.93% dual) with 16K unlabeled images, surpassing unsupervised kernel and Hebbian baselines while trailing augmented supervised WideResNet (87.3%). On one A100 GPU, Marulho streams 1.27M 224×224 ImageNet-1K images in a single pass at 830 img/s to reach 28.53% Top-1 (28.13% single branch), beating SoftHebb (27.3%) without SGD while trailing SGD-trained patch classifiers (36.0%–39.4%) and ResNet-18 (69.76%). In continual learning, a frozen unsupervised Task-0 backbone (<48 MB, zero replay) fitted on 2.5K images from 10 classes matches fitting on 5K images from 50 classes (50.4%–50.5% across $B_{10}$–$B_{50}$ Split-CIFAR-100), leading supervised ResNet-18+ACIL on balanced cross-domain transfer (76.1% vs. 51.7%) while losing overall accuracy once half the classes are supervised at $B_{50}$ (50.5% vs. 60.1%).

---

## 1. Introduction: What Happens Without Backpropagation?

End-to-end backpropagation with stochastic gradient descent (SGD) dominates modern perception because, given abundant labels and multi-epoch compute, it learns rich hierarchical representations. At the same time, iterative gradient training brings well-known trade-offs: sensitivity to optimization schedules, repeated passes over massive datasets, and catastrophic forgetting when tasks arrive sequentially.

This paper studies the opposite design point. Suppose we forbid backpropagation across network layers, iterative SGD, and pretrained weights completely. Every stage must be fitted in a single forward pass using elementary closed-form linear algebra — sample covariances, singular value decompositions (SVDs), spherical clustering, and ridge regression. Throughout, "no backpropagation" means no gradients are propagated through feature layers; our final metric-warping stage (Section 2.4) uses the closed-form input Jacobian of a shallow kernel ridge predictor, not layerwise autograd.

**Overview of empirical findings:**
1. **Depth matters even without backpropagation.** Plugged into the exact same multi-kernel ridge head ($M = 16{,}384$ training landmarks), Marulho's 5-stage unsupervised hierarchy outperforms random CReLU features by +12.3 pp on CIFAR-100 (61.79% vs. 49.49%) and single-layer Coates–Ng ZCA by +7.5 pp (61.79% vs. 54.26%; +9.31 pp at the identical supervised-AGOP metric). Closed-form hybrid discriminative channel projection adds +2.2 pp on 100-class CIFAR-100 (64.02%) and +0.2 pp on 10-class CIFAR-10 (83.24%).
2. **Validation-locked transfer to higher resolution.** Sweeping stage weights, kernel bandwidth, and discriminative fraction strictly on a CIFAR-100 validation split (45K/5K) selects uniform stage weights and $\gamma = 0.50$. Locked and run across 3 seeds, this achieves 63.97% ± 0.30% single 2-view (65.46% ± 0.26% dual TTA-6) on CIFAR-100 and 83.61% ± 0.39% (84.81% ± 0.16% dual) on CIFAR-10. Applied unchanged to untouched 96×96 STL-10, it reaches 75.51% single / 79.24% dual using only the 5K labeled images (78.12% single / 79.93% dual with 16K unlabeled), surpassing unsupervised kernel and Hebbian baselines (Mairal CKN 62.3%, SoftHebb 76.2%) while trailing augmented supervised WideResNet-16-8 (85.8%–87.3%).
3. **Single-pass ImageNet-1K and unified 1D+2D audio.** Streaming 1,272,453 224×224 ImageNet-1K images once at 830 img/s yields 28.13% Top-1 single branch and 28.53% Top-1 / 52.53% Top-5 dual branch (surpassing SoftHebb's 27.3% without SGD, while trailing Thiry et al.'s 36.0%–39.4% whitened-patch+SGD models and ResNet-18's 69.76%). On Speech Commands-35, unifying 1D (88.88%, 28 s) and 2D (89.95%, 63 s) branches reaches 91.49% under a pre-set 65/35 fusion (vs. 94.93% AudioResNet1D and 97.2% MatchboxNet).
4. **Early saturation of unsupervised continual features and the $B_{50}$ crossover.** Under a frozen unsupervised Task-0 backbone and packed `fp32` continual ridge head (<48 MB, zero replay), fitting the backbone on 2.5K Task-0 images from 10 classes ($B_{10}$: 50.50%) matches fitting on 4K images from 25 classes ($B_{25}$: 50.35%) or 5K images from 50 classes ($B_{50}$: 50.54%). Under matched 4-view augmentation, it exceeds 90-epoch supervised ResNet-18+ACIL on balanced 4-Domain transfer (76.10% vs. 51.71%) and edges ahead at $B_{25}$ (50.35% vs. 47.05%, single seed), whereas supervised ResNet-18+ACIL wins decisively once half the classes are labeled at $B_{50}$ (60.08% vs. 50.54%), even though Marulho transfers +6.0 pp better on the 50 unseen incremental classes (51.2% vs. 45.2%). (At $B_{10}$, Marulho also exceeds an archived 2-view ResNet-18+ACIL run at 33.91%.)

---

## 2. Building Marulho Step by Step

### 2.1 Step 1: Turning Raw Pixels or Waveforms Into Decorrelated Edges
Adjacent pixels are correlated; clustering raw patches wastes prototypes on flat brightness shifts (Coates et al., 2011). For sampled patches $p_i \in \mathbb{R}^d$:
1. **Local Contrast Normalization (LCN):** $\tilde{p}_i = (p_i - \bar{p}_i\mathbf{1}) / \sqrt{\operatorname{Var}(p_i) + 0.01}$.
2. **Double-precision Patch-ZCA:** Compute $\Sigma = \frac{1}{n_p}\tilde{P}_c^\top \tilde{P}_c = E\operatorname{diag}(\lambda)E^\top$ directly in `fp64` so the small-eigenvalue tail amplified by $W_{\text{ZCA}} = E\operatorname{diag}((\max(\lambda, 0) + \varepsilon_{\text{zca}})^{-1/2})E^\top$ is not degraded by `fp32`/TF32.
3. **Spherical $s$-means++:** Normalize whitened patches to unit length and learn $K$ unit-norm prototypes $D \in \mathbb{R}^{K \times d}$.
4. **Fold into one convolution + CReLU:** $W_{\text{eff}} = D W_{\text{ZCA}}^\top$, $b_{\text{eff}} = -W_{\text{eff}}\mu$, keeping both polarities via $\operatorname{CReLU}_\alpha(z) = [\max(0, z-\alpha), \max(0, -z-\alpha)]$ (Shang et al., 2016). For RGB images, append a parameter-free opponent-color pyramid.

### 2.2 Step 2: Stacking Deeper Stages Without Channel Explosion
Each deeper stage pools incoming maps by 2×2 (0.5/0.5 avg+max) and projects $C_{\text{in}}$ channels into an orthonormal subspace $Q \in \mathbb{R}^{C_{\text{in}} \times q_c}$ ($q_c \in [64, 112]$) via either:
- **Unsupervised Channel PCA:** Top-$q_c$ eigenvectors $U_{\text{pca}}$ of the `fp64` channel covariance (zero labels).
- **Hybrid Discriminative Channel Projection:** Pool each training map to a 2×2 grid ($z \in \mathbb{R}^{4C_{\text{in}}}$), solve one `fp64` ridge regression $W = (Z^\top Z + \lambda_c I)^{-1}Z^\top Y$, reshape $W$ to $C_{\text{in}} \times 4C$, take its top $q_{\text{disc}} = \lfloor f_{\text{disc}}\,q_c \rfloor$ left singular vectors $U_{\text{disc}}$, and orthonormalize with $q_{\text{pca}} = q_c - q_{\text{disc}}$ PCA vectors via $Q_{\text{hyb}} = \operatorname{QR}([U_{\text{pca}, :q_{\text{pca}}}, U_{\text{disc}}])$.

Then repeat the exact same `fp64` Patch-ZCA → spherical $s$-means++ → folded conv + CReLU block over 2×2 (2D) or length-3 (1D) super-patches and multi-scale pyramid pooling.

### 2.3 Step 3: Second-Order Covariance and Unsupervised Hypersphere Whitening
To capture filter co-occurrences lost by first-order pooling, each stage projects activations onto top $d_{\text{cov}} \le 24$ channel PCs (`fp64`), takes the upper triangle of the per-image spatial covariance, and applies Hellinger normalization $\operatorname{sign}(c)\sqrt{|c|}$ before $L_2$-normalizing. Next, unsupervised per-stage soft ZCA whitens centered descriptors on the sphere using top-$r$ right singular vectors $V_s$ (randomized SVD, zero labels, $p = 0.25, \varepsilon = 0.05$):
$$z_c = z - \mu_s, \qquad z_w = z_c + ((z_c V_s) \odot \gamma_s) V_s^\top, \qquad z_{\text{out}} = z_w / \|z_w\|_2.$$

### 2.4 Step 4: Closed-Form Metric Warping via Low-Rank AGOP and JL Sketching
Following Radhakrishnan et al. (2024), the Average Gradient Outer Product $M = \frac{1}{n}\sum_i J(z_i)^\top J(z_i)$ of a shallow Nyström kernel ridge predictor has a closed-form input Jacobian (no layerwise backprop). We extract its top-$r$ eigenpairs $(U_s, \Lambda_s)$ matrix-free in $O(Dr)$ memory via randomized range finding. When $C > 128$ (ImageNet-1K), we multiply centered targets by a single fixed orthonormal Johnson–Lindenstrauss sketch $Q_{\text{JL}} \in \mathbb{R}^{C \times 128}$ (unbiased in expectation over random draws of $Q_{\text{JL}}$, with concentration controlled by $k = 128$ at 8× lower cost). Each stage is warped via $z'^{(s)} = \operatorname{L2Norm}(z^{(s)} + \beta_s U_s \tilde{\Lambda}_s^p U_s^\top z^{(s)})$ with $\beta_s \ge 0$ tuned per stage on validation.

### 2.5 Step 5: Centered Spherical Multi-Kernel Ridge Regression & PSD Proof
On unit vectors with cosine $c = \langle x, l \rangle$, we mix centered depth-2 Cho–Saul $\tilde{k}_2(c) = (k_2(c) - k_2(0))/(1 - k_2(0))$ and centered exponential Laplace $\tilde{k}_{\text{lap}}(c) = (e^{-\gamma\sqrt{2-2c}} - e^{-\gamma\sqrt{2}})/(1 - e^{-\gamma\sqrt{2}})$.

**Lemma 1 (Positive Semi-Definiteness of the Centered Mixture Kernel).** *For every dimension $d \ge 1$, bandwidth $\gamma > 0$, and $\alpha_{\text{lap}} \in [0, 1]$, $k_{\text{mix}}(\langle x, l\rangle) = (1-\alpha_{\text{lap}})\tilde{k}_2(c) + \alpha_{\text{lap}}\tilde{k}_{\text{lap}}(c)$ is PSD on $\mathbb{S}^{d-1}$.*  
*Proof.* By Schoenberg's theorem (1942), a continuous dot-product kernel $k(\langle x, l\rangle) = \sum_{n=0}^{\infty} a_n \langle x, l\rangle^n$ converging on $[-1, 1]$ is PSD on $\mathbb{S}^{d-1}$ for all $d \ge 1$ iff $a_n \ge 0$ for all $n \ge 0$.
- For $k_1(c)$, $k_1''(c) = \frac{1}{\pi}(1-c^2)^{-1/2}$ has non-negative Maclaurin coefficients, so $k_1$ and every derivative $k_1^{(n)}(u)$ are non-negative on $[0, 1)$. Expanding the outer $k_1$ around $u_0 = k_1(0) = 1/\pi$ gives $k_1(u) = \sum_{m=0}^{\infty} c_m (u - 1/\pi)^m$ with $c_m \ge 0$; substituting $u - 1/\pi = k_1(c) - 1/\pi$ (zero constant term, non-negative Maclaurin coefficients) yields $k_2(c) = \sum_{n=0}^{\infty} b_n c^n$ with $b_n \ge 0$. Subtracting $k_2(0) = b_0$ zeroes only the constant term.
- For $f(c) = e^{-\gamma\sqrt{2-2c}}$, setting $u(c) = \sqrt{2-2c}$ gives $u^{(k)}(c) < 0$ for all $k \ge 1$ while $(-1)^k (e^{-\gamma u})^{(k)} > 0$; by Faà di Bruno's formula, $f^{(n)}(0) > 0$ for all $n \ge 0$, so subtracting $f(0)$ leaves strictly positive coefficients for $n \ge 1$.
- Because both centered series have non-negative coefficients and finite endpoint value $\tilde{k}_2(1) = \tilde{k}_{\text{lap}}(1) = 1$, monotone convergence yields $\sum_{n=1}^{\infty} a_n = 1 < \infty$, guaranteeing absolute and uniform convergence on $[-1, 1]$. Thus both are PSD on $\mathbb{S}^{d-1}$ for all $d \ge 1$, and their convex combination $k_{\text{mix}}$ is PSD. $\square$

In finite-precision CUDA execution, `fp16` GEMM accumulation and the $\sqrt{1-|x|}\,P_3(|x|)$ approximation to $\arccos$ introduce $< 10^{-4}$ numerical perturbations, which are absorbed by the ridge term $\lambda K_{LL}$.

With $M$ landmarks drawn strictly from training rows, $(K_{NL}^\top K_{NL} + \lambda K_{LL})\alpha = K_{NL}^\top (Y - \bar{y})$ streams in a single pass with constant $O(M^2)$ memory in `fp64`.

### 2.6 Step 6: Continual Learning Without Labeled Replay
In frozen Task-0 mode, an unsupervised backbone $\phi_0$ fitted on Task 0 feeds seed-regenerated CReLU random projections ($P = 4{,}352$) into running sufficient statistics $G \leftarrow G + \Psi_t^\top \Psi_t$ and $B \leftarrow B + \Psi_t^\top Y_t$ with $W = (G+\lambda I)^{-1}B$. Near-zero forgetting holds by associativity (the same analytic mechanism as ACIL and RanPAC). Packing the upper triangle of $G$ in `fp32` (37.8 MB) plus `fp16` backbone weights (~10 MB) stays under 48 MB with zero replay and zero anchors, upcasting to `fp64` for the final solve. We also test progressive Procrustes alignment ($R = I + Q(R_k - I)Q^\top$) using a bounded unlabeled anchor buffer.

### 2.7 Component Mapping, Supervision, and Precision

| Conceptual Step | Code Identifier | Labels `y`? | Precision | Closed-Form Rule |
| :--- | :--- | :---: | :--- | :--- |
| Patch-whitened stem | `Color/TemporalZCAPatchBank` | No | `fp64` cov → `fp16/32` | LCN + Patch-ZCA + $s$-means++ |
| Unsupervised stages | `fit_unsupervised` | No | `fp64` cov → `fp16/32` | Channel PCA + Patch-ZCA |
| Covariance & whitening | `CovStage`, `StageSoftZCA` | No | `fp64` cov / `fp16` $V_s$ | Hellinger cov + soft SVD |
| Frozen continual backbone | `frozen_t0` | No | `fp16` pruned | Unsupervised Task-0 fit |
| Hybrid channel projection | `HybridDiscCh` | Yes | `fp64` ridge → `fp32` QR | $\text{QR}([U_{\text{pca}}, \text{SVD}(W)])$ |
| Low-rank AGOP warp | `PerStageAGOPMetric` | Yes | `fp32` / `fp64` solve | $O(Dr)$ $\mathbb{E}[J^\top J]$ + JL sketch |
| Streaming kernel head | `MarulhoMultiKernelHead` | Yes | `fp16` GEMM → `fp64` solve | Triton kernel + `fp64` Cholesky |
| Continual primal head | `MarulhoContinualMachine` | Yes | `fp32` $G_{\text{triu}}$ → `fp64` solve | Seed-regen CReLU ridge |

---

## 3. Systems Engineering: Running Fast on One GPU

Four GPU optimizations in `marulho/kernels.py` take single-pass ImageNet-1K throughput from 455 to **830 img/s** on one A100 (1.61× end-to-end speedup):
1. **Register-fused Triton multi-kernel GEMM:** Fuses `fp16` Tensor-Core $X L^\top$ with centered Cho–Saul + Laplace in registers. On CUDA, $\arccos(x)$ uses the Abramowitz–Stegun form $\sqrt{1-|x|}\,P_3(|x|)$ (max error $< 7\times 10^{-5}$ vs. CPU `torch.acos`).
2. **Single-pass channel moments & LCN-CReLU:** Eliminates full `fp32` cast buffers on 224×224 maps (1.39× faster encoding).
3. **Upper-triangle `fp64` Gram & sparse one-hot $K^\top Y$:** Halves symmetric `fp64` Gram writes and avoids dense $B \times 1{,}000$ one-hot matrices.
4. **Async prefetching & GPU-streamed TTA-6:** Overlaps CPU Parquet/JPEG decode with GPU compute (1.58× faster under 30 ms/batch decode) and speeds up TTA-6 by 5.15× on RTX 3060.

---

## 4. Experiments

**Provenance & statistical scope:** Primary tables come from two full A100 runs: (i) `imagenet1k_dual_and_4domain_a100.json`, which records `git_commit: 21f03a7` with `git_dirty: true` (uncommitted/mode diff not recorded at runtime; `provenance()` now logs `git_status_short` for future runs; 20/20 tests passed on A100), and (ii) `paper1_reviewer_controls_a100.json`, executed on the `marulho` v0.1.0 codebase before `provenance()` was wired into the scripts, so its metadata was attached post-hoc without an automated commit hash. CIFAR locked runs report 3-seed mean ± std; STL-10, ImageNet-1K, Speech-35, and continual runs are single-seed (Seed 0). Single-branch 2-view rows are shown alongside single-model baselines.

### 4.1 Matched-Head Controls

![Figure 1: Matched-head hierarchy ladder](figures/fig1_matched_head_ladder.png)

| Feature Extractor | Head Metric | CIFAR-100 (%) | CIFAR-10 (%) | Time (s) |
| :--- | :--- | :---: | :---: | :---: |
| Random CReLU features | Isotropic | 46.70 | 74.51 | 29–35 |
| Random CReLU features | + Supervised AGOP | 49.49 | 75.12 | 29–35 |
| Single-Layer Coates–Ng ZCA | Isotropic | 54.26 | 80.23 | 27 |
| Single-Layer Coates–Ng ZCA | + Supervised AGOP | 52.48 | 79.39 | 27 |
| Marulho 5-Stage Unsupervised | + Supervised AGOP | 61.79 | 83.05 | 54–57 |
| Marulho 5-Stage Discriminative | + Supervised AGOP | **64.02** | **83.24** | 67 |

Comparing at the identical supervised-AGOP metric, 5-stage unsupervised Marulho beats single-layer Coates–Ng ZCA by +9.31 pp on CIFAR-100 (61.79% vs. 52.48%; +7.53 pp over isotropic Coates–Ng 54.26%) and +12.30 pp over random CReLU+AGOP (49.49%), and by +3.66 pp / +2.82 pp / +7.93 pp on CIFAR-10. (An isotropic Marulho row was not logged in this sweep.)

### 4.2 Validation-Locked Protocol and Untouched 96×96 STL-10

![Figure 2: Validation sweep and untouched STL-10](figures/fig2_val_locked_stl10.png)

| Dataset | Regime | Single (2v / TTA-6) | Dual (2v / TTA-6) | Published / Reference Comparators |
| :--- | :--- | :---: | :---: | :--- |
| CIFAR-100 (3-seed) | 50K/10K, 0 BP | 63.97 ± 0.30 / 64.25 ± 0.41 | 65.29 ± 0.29 / 65.46 ± 0.26 | Scattering (Oyallon & Mallat, 2015): 56.8%; ResNet-18: ~77.5% |
| CIFAR-10 (3-seed) | 50K/10K, 0 BP | 83.61 ± 0.39 / 84.14 ± 0.28 | 84.53 ± 0.16 / 84.81 ± 0.16 | PCANet 78.7%; CKN 82.2%; Scat+SVM 82.3%; SoftHebb 80.3%; Thiry'21 ~88.5%; CNTK ~89.8% |
| STL-10 (96×96) | 5K labeled only | 75.51 / 76.55 | 78.93 / 79.24 | In-repo 90-ep ResNet-18: 74.74%; WRN no-aug: 76.52%; WRN aug/+Cutout (DeVries & Taylor, 2017): 85.79% / 87.26% |
| STL-10 (96×96) | 16K unlab + 5K | 78.12 / 78.68 | — / 79.93 | Coates–Ng 60.1%; CKN 62.3%; SoftHebb (100K+5K): 76.2% |

*(Note: This locked uniform $\gamma=0.50$ configuration applies to CIFAR and STL-10; ImageNet-1K and Speech-35 below use the script defaults $\gamma=0.45$ and deep-emphasis weights.)*

### 4.3 Scaling to ImageNet-1K (1.27M Images) and Unified 1D+2D Speech-35

![Figure 4: ImageNet-1K, Speech-35, and 4-Domain CL](figures/fig4_multidomain_scale.png)

| Dataset & Method | Backprop / SGD | Data / Pass | Top-1 (%) | Top-5 (%) | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| ImageNet-1K: Marulho 5% (`M=24,576`, JL-AGOP) | None | 64K (1-pass) | 20.22 | 38.62 | 148 s (731 img/s) |
| ImageNet-1K: Marulho Branch B `(3,5)` (single) | None | 1.27M (1-pass) | 27.63 | 51.26 | 832 img/s, 25.8 GB |
| ImageNet-1K: Marulho Branch A `(4,6)` (single) | None | 1.27M (1-pass) | 28.13 | 51.82 | 830 img/s, 33.2 GB |
| ImageNet-1K: Marulho Dual `(4,6)+(3,5)` | None | 1.27M (1-pass) | 28.53 | 52.53 | 224×224, 0.0 reload drift |
| ImageNet-1K: SoftHebb (Journé et al., 2023) | Linear head SGD | 1.28M | 27.3 | — | Hebbian + SGD head |
| ImageNet-1K: Thiry et al. (2021) (T2a / T2b) | Linear / 1-hid SGD | 1.28M | 36.0 / 39.4 | 57.6 / 62.1 | 128×128 / 64×64 patches+SGD |
| ImageNet-1K: AlexNet / ResNet-18 | End-to-end SGD | 1.28M | ~56.5 / 69.76 | ~79.1 / 89.08 | Backprop references |
| Speech-35: Marulho 1D / 2D (single branches) | None | Full (1-pass) | 88.88 / 89.95 | — | 28 s / 63 s on A100 |
| Speech-35: Marulho Unified 1D+2D (65/35) | None | Full (1-pass) | 91.49 | — | Pre-set fusion weight |
| Speech-35: AudioResNet1D / MatchboxNet | End-to-end SGD | Full | 94.93 / 97.2 | — | v2 35-class SGD refs |

### 4.4 Continual Learning: Feature Saturation, the $B_{50}$ Crossover, and Both 4-Domain Protocols

![Figure 3: Split-CIFAR-100 B10-B25-B50 crossover](figures/fig3_continual_crossover.png)

Marulho's Task-0 unsupervised backbone is fitted on 2,500 images from 10 classes at $B_{10}$, 4,000 from 25 classes at $B_{25}$, and 5,000 from 50 classes at $B_{50}$ (while the continual ridge head and supervised ResNet-18 receive all 5K / 12.5K / 25K Task-0 training images). Fitting on 2.5K images from 10 classes already matches fitting on 5K from 50 classes (50.50% vs. 50.35% vs. 50.54%). Supervised ResNet-18+ACIL reaches 47.05% at $B_{25}$ and 60.08% last-task CIL at $B_{50}$ under matched 4-view augmentation (in line with the $B_{50}$ frozen-backbone analytic regime studied by Zhuang et al., 2022 and Petit et al., 2023). On 4-Domain cross-domain transfer, we report both the balanced 5K/1K protocol (76.10% vs. 51.71% ResNet-18+ACIL, 62.54% DER++-512, 70.71% DER++-2000) and the full unbalanced protocol (71.28% vs. 50.86% in-repo 100-ep SimCLR+ACIL, where Tiny-20 drops from 49.6% to 23.4% due to 5–7× sample imbalance).

| Setting | Method | State | Total CIL | Base $T_0$ | New Tasks | TIL | TIL Forg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $B_{10}$ (10+9×10) | Marulho frozen T0 (0 BP) | 48.0 MB | 50.50 | 49.60 | 50.60 | 78.78 | 0.0119 |
| $B_{10}$ (10+9×10) | 90-ep Sup. ResNet-18+ACIL‡ | 89.0 MB | 33.91 | 62.80 | 30.70 | 69.05 | 0.0094 |
| $B_{25}$ (25+5×15) | Marulho frozen T0 (0 BP) | 48.0 MB | 50.35 | 50.68 | 50.24 | 73.11 | 0.0097 |
| $B_{25}$ (25+5×15) | 90-ep Sup. ResNet-18+ACIL | 89.0 MB | 47.05 | 75.04 | 37.72 | 75.18 | 0.0027 |
| $B_{50}$ (50+5×10) | Marulho frozen T0 (0 BP) | 48.0 MB | 50.54 | 49.86 | 51.22 | 75.08 | 0.0084 |
| $B_{50}$ (50+5×10) | 90-ep Sup. ResNet-18+ACIL | 89.0 MB | 60.08 | 74.92 | 45.24 | 82.36 | 0.0039 |
| 4-Domain (balanced 5K/1K) | Marulho frozen T0 (0 BP) | 46.3 MB | 76.10 | 87.00 | 65.90 | 73.07 | 0.0083 |
| 4-Domain (balanced 5K/1K) | Marulho prog. Procrustes | 47.4 MB | 74.64 | 86.47 | 62.94 | 74.20 | 0.0076 |
| 4-Domain (balanced 5K/1K) | 90-ep Sup. ResNet-18+ACIL | 88.1 MB | 51.71 | 91.73 | 27.48 | 51.48 | 0.0024 |
| 4-Domain (full unbalanced) | Marulho frozen T0 (0 BP) | 46.3 MB | 71.28 | 85.33 | 55.42 | 70.16 | 0.0185 |
| 4-Domain (full unbalanced) | 100-ep SimCLR ResNet-18+ACIL† | 47.2 MB | 50.86 | 79.97 | 30.95 | 54.36 | 0.0120 |

*‡Archived 2-view flip-averaged ResNet-18+ACIL run (pre-dates matched 4-view augmentation used in $B_{25}$, $B_{50}$, and 4-Domain).*  
*†In-repo 100-epoch SimCLR baseline is under-trained relative to standard 800-epoch SSL schedules (staying flat at 27.4%–29.0% across $B_{10}$–$B_{50}$ despite 5× more data) and is reported for completeness.*

### 4.5 Archived Component Ablation

In our archived pre-split CIFAR-100 ablation (`vision_ablations_and_acil_a100.json`, Seed 0, deep-emphasis weights, $\gamma=0.45$, $M=16{,}384$), individual additions improve over the plain 5-stage unsupervised ZCA stack (61.00%): multi-scale pooling + covariance + soft ZCA reaches 61.83% (+0.83 pp); hybrid discriminative channels reaches 63.20% (+1.37 pp); wide stem + TTA-6 reaches 63.57%; and dual-branch fusion reaches 64.26% ± 0.37% across 3 seeds. (Separately, the validation-locked uniform $\gamma=0.50$ configuration in Section 4.2 reaches 65.46% ± 0.26%.)

---

## 5. Limitations and Negative Results

- **Accuracy gap to gradient-trained models:** Trails end-to-end backprop widely on ImageNet-1K (28.53% vs. 69.76% ResNet-18), CIFAR-100 (65.46% vs. ~77.5%), and 5K STL-10 (79.24% vs. 87.26% WRN-16-8+Cutout), and trails Thiry et al.'s SGD-trained whitened-patch classifiers on ImageNet-1K (36.0% at 128×128; 39.4% at 64×64) and CIFAR-10 (~88.5%).
- **Single-seed runs & missed stretch targets:** Only CIFAR locked runs use 3 seeds; STL-10, ImageNet-1K, Speech-35, and continual runs are single-seed. ImageNet-1K dual passed 11/13 pre-set checks but missed stretch targets of 29.5% Top-1 and 53.0% Top-5.
- **Evolving Procrustes did not beat frozen Task 0:** Progressive Procrustes (74.64%, 256 anchors) underperformed simpler frozen Task 0 (76.10%, 0 anchors).
- **Baseline, internal split, & provenance caveats:** In-repo ResNet-18, SimCLR, and DER++ baselines are less tuned than specialized external recipes, and the $B_{10}$ ResNet-18+ACIL comparator is from an archived 2-view run. Hybrid channel projection shares `X_tr` labels with the head's 10% internal validation split (zero test leakage; ImageNet-1K uses disjoint shards). Finally, `paper1_reviewer_controls_a100.json` carries post-hoc metadata without an automated commit hash, and `imagenet1k_dual_and_4domain_a100.json` shows `git_dirty: true` (uncommitted/mode diff not recorded at runtime).

---

## 6. Conclusion

Removing backpropagation forces every layer to reduce to transparent linear algebra. Stacking double-precision Patch-ZCA, spherical clustering with CReLU, hybrid ridge/PCA channel projection, Hellinger spatial covariance, unsupervised soft whitening, and matrix-free JL-sketched AGOP inside a provably PSD single-pass Nyström multi-kernel solver scales cleanly to 1.27M ImageNet-1K images, 1D+2D audio, and untouched 96×96 STL-10 on a single GPU. It does not match end-to-end deep networks on large supervised datasets or beat a supervised $B_{50}$ backbone on its own base classes; instead, it offers a fast, predictable, zero-SGD baseline whose unsupervised representations saturate quickly and transfer well across small-data, higher-resolution, and cross-domain continual settings.
