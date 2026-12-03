# Marulho: Learning Hierarchical Representations and Continual Classifiers Without Backpropagation

**Thiago Maceno Rocha Goulart**  
Code & logs (Apache-2.0): https://github.com/Tuafo/marulho

---

## Abstract

Most modern vision and audio models learn by pushing gradients backward through many layers with stochastic gradient descent (SGD). This paper asks a simple, concrete question: *how far can we get if we refuse to differentiate through the network at all?* We present **Marulho**, a forward-only representation and classification system built entirely from closed-form linear algebra — local contrast normalization, patch-level ZCA whitening, spherical $k$-means, closed-form ridge channel projection, second-order spatial covariance, unsupervised hypersphere whitening, low-rank Average Gradient Outer Product (AGOP) metric warping, and single-pass Nyström multi-kernel ridge regression. The same pipeline handles 2D images, 2D spectrograms, 1D audio sequences, and memory-bounded continual learning with zero backpropagation and zero pretrained weights.

We write this paper as a step-by-step guide so that every equation can be built and verified from scratch, and we report both where the method succeeds and where end-to-end backprop still wins by a wide margin. On CIFAR-100 and CIFAR-10, matched-head controls show that Marulho's 5-stage hierarchy outperforms RanPAC-style random features by +14.5 pp (64.02% vs. 49.49%) and single-layer Coates–Ng ZCA by +9.8 pp (64.02% vs. 54.26%). Locking hyperparameters strictly on a held-out CIFAR-100 validation split selects simpler uniform stage weights ($\gamma = 0.5$), yielding 65.46% ± 0.26% on CIFAR-100 and 84.81% ± 0.16% on CIFAR-10 across 3 seeds, and transferring on its first-ever run to untouched 96×96 STL-10 at 79.24% with 5K labeled images (79.93% with 16K unlabeled), surpassing a live 90-epoch ResNet-18 (74.74%) and published SoftHebb (76.2%). On a single A100 GPU, Marulho streams all 1.27M 224×224 ImageNet-1K training images in one pass at 830 img/s to reach 28.53% Top-1 / 52.53% Top-5 (surpassing SoftHebb's 27.3% without any SGD readout, while still trailing ResNet-18's 69.76%), and fuses 1D+2D Speech Commands-35 to 91.49%–91.63%. Finally, a Split-CIFAR-100 base-size sweep ($B_{10} \to B_{25} \to B_{50}$) maps the exact continual-learning trade-off: Marulho's frozen Task-0 spectral features (48 MB, zero replay) stay invariant at 50.4%–50.5% across base sizes, outperforming 90-epoch supervised ResNet-18+ACIL at $B_{10}$ (+16.6 pp), $B_{25}$ (+3.3 pp), and balanced 4-Domain transfer (+24.4 pp), while supervised ResNet-18+ACIL wins overall accuracy at $B_{50}$ (60.08% vs. 50.54%) from its base-class fit even as Marulho still transfers +6.0 pp better to unseen incremental classes.

---

## 1. Introduction: What Happens Without Gradients?

Backpropagation and stochastic gradient descent (SGD) are the default engine of modern machine learning, and for good reason: when labeled data is abundant and compute budgets allow hundreds of epochs, end-to-end gradient descent learns remarkably strong features. Yet iterative gradient training comes with practical costs — hyperparameter sensitivity across learning-rate schedules, multi-epoch I/O over large datasets, and catastrophic forgetting when tasks arrive one after another.

This paper explores the opposite extreme. Suppose we ban backpropagation, SGD, and pretrained weights completely. Every layer must be fitted in a single forward sweep using elementary closed-form operations: sample covariances, singular value decompositions (SVDs), spherical clustering, and ridge regression. How much of hierarchical visual and audio perception can such a system capture? Where does it actually help, and where does it hit a wall?

Rather than presenting a black-box architecture with a long list of tricks, we build **Marulho** (*Portuguese, pronounced mah-ROO-lyoo: the continuous swell and roll of ocean waves — reflecting a forward-flowing pipeline without backward passes*) one piece at a time, explaining *why* each step exists before writing its formula. The entire system fits in ten small PyTorch/Triton modules (Apache-2.0) and covers 2D vision, 1D/2D audio, and continual learning under one unified design.

**Summary of empirical findings (including limitations):**
1. **Depth still matters without backpropagation.** Plugged into the exact same multi-kernel ridge head (`M = 16,384` landmarks), a 5-stage unsupervised Marulho hierarchy beats RanPAC-style random projections by +12.3 pp on CIFAR-100 (61.79% vs. 49.49%) and single-layer Coates–Ng ZCA by +7.5 pp (61.79% vs. 54.26%). Adding closed-form discriminative channel selection (`HybridDiscCh`) adds another +2.2 pp on 100-class CIFAR-100 (64.02%) and +0.2 pp on 10-class CIFAR-10 (83.24%).
2. **Generalization holds without test-set tuning.** Sweeping design choices strictly on a CIFAR-100 validation split (45K/5K) selects simpler uniform stage weights and $\gamma = 0.5$. Locked and evaluated once across 3 seeds, Marulho reaches 65.46% ± 0.26% on CIFAR-100 and 84.81% ± 0.16% on CIFAR-10. Applied unchanged to untouched 96×96 STL-10, it reaches 79.24% using only the 5,000 labeled images (79.93% with 16K unlabeled images), outperforming both a live 90-epoch ResNet-18 (74.74%) and published SoftHebb (76.2%, which uses 100K unlabeled images plus an SGD linear head).
3. **Single-pass scaling to 1.27M images and 1D+2D audio.** Using matrix-free low-rank AGOP with a 128-dim Johnson–Lindenstrauss class sketch and custom Triton kernels, Marulho streams all 1,272,453 224×224 ImageNet-1K images in one forward pass at 830 img/s on a single A100 to achieve 28.53% Top-1 / 52.53% Top-5 (surpassing SoftHebb's 27.3% with zero SGD, though far below ResNet-18's 69.76%). The exact same 1D+2D code fuses Speech Commands-35 to 91.49%–91.63%.
4. **Base-size invariance in continual learning — and its exact crossover.** Freezing an unsupervised Task-0 backbone and accumulating a packed `fp32` primal Gram matrix (< 48 MB, zero replay) keeps Split-CIFAR-100 accuracy flat at 50.35%–50.54% across base sizes $B_{10}$, $B_{25}$, and $B_{50}$. This beats 90-epoch supervised ResNet-18+ACIL at $B_{10}$ (+16.6 pp), $B_{25}$ (+3.3 pp), and balanced 4-Domain transfer (76.10% vs. 51.71%, matched 4-view augmentation), whereas supervised ResNet-18+ACIL wins decisively at $B_{50}$ (60.08% vs. 50.54%) because half the classes are supervised in Task 0, while Marulho still transfers +6.0 pp better to the 50 unseen incremental classes (51.2% vs. 45.2%).

---

## 2. Building Marulho Step by Step

Think of Marulho as a five-stage assembly line. Each stage solves one concrete statistical problem left behind by the previous stage. Everything runs strictly forward: we fit Stage 0, pass a subset of training data through it to fit Stage 1, and repeat until the final kernel ridge solve.

```text
Input x (2D Image / 2D Spectrogram / 1D Waveform)
  │
  ▼
Step 1: Stem (ColorZCAPatchBank / TemporalZCAPatchBank)
        LCN -> fp64 Patch-ZCA -> Spherical s-means++ -> Folded Conv + CReLU
  │
  ▼
Step 2: Stages 1–4 (MarulhoStage)
        Channel Projection (PCA or HybridDiscCh) -> Patch-ZCA -> s-means++ -> CReLU -> Pyramid
  │
  ▼
Step 3: Second-Order & Whitening (CovStage + StageSoftZCA)
        Signed-sqrt upper-triangle channel covariance + per-stage unsupervised hypersphere whitening
  │
  ▼
Step 4: Metric Warping (PerStageAGOPMetric)
        Low-rank matrix-free AGOP M = E[J^T J] (+ 128-dim JL sketch) -> z' = L2Norm(z + β U Λ^p U^T z)
  │
  ▼
Step 5: Analytic Head (MarulhoMultiKernelHead or MarulhoContinualMachine)
        Single-pass O(NM) centered Depth-2 Cho-Saul + Laplace RBF -> fp64 Cholesky ridge
```

### 2.1 Step 1: Turning Raw Pixels (or Waveforms) Into Decorrelated Edges

**Why start with whitening?** Neighboring pixels in a natural image are strongly correlated: knowing one pixel almost predicts the next. If you cluster raw patches directly with $k$-means, almost every cluster center looks like a flat gray or colored square, wasting capacity on brightness instead of edges and textures (Coates et al., 2011).

**The four-line recipe.** Given a training set of 2D tensors $X \in \mathbb{R}^{N \times C \times H \times W}$ (or 1D sequences $X \in \mathbb{R}^{N \times C \times T}$), we sample $n_p$ random patches $p_i \in \mathbb{R}^d$ of size $P \times P$ (or length $P$ in 1D; for RGB vision we use two parallel stem scales, e.g. 4×4 and 6×6):

1. **Local Contrast Normalization (LCN):** Subtract each patch's own mean and divide by its standard deviation so brightness and contrast changes disappear:
   $$\tilde{p}_i = \frac{p_i - \bar{p}_i \mathbf{1}}{\sqrt{\operatorname{Var}(p_i) + \varepsilon_{\text{var}}}}, \qquad \varepsilon_{\text{var}} = 0.01.$$
2. **Exact `fp64` Patch-ZCA Whitening:** Center the normalized patches in `fp64`, compute the symmetric covariance $\Sigma = \frac{1}{n_p}\tilde{P}_c^\top \tilde{P}_c = E \operatorname{diag}(\lambda) E^\top$, and form:
   $$W_{\text{ZCA}} = E \operatorname{diag}\!\big((\max(\lambda, 0) + \varepsilon_{\text{zca}})^{-1/2}\big) E^\top.$$
   Computing $\Sigma$ in `fp64` (rather than `fp32`/TF32) protects the small-eigenvalue tail that $(\lambda + \varepsilon_{\text{zca}})^{-1/2}$ amplifies.
3. **Spherical $s$-means++:** Project each whitened patch onto the unit sphere $u_i = (\tilde{p}_i - \mu)W_{\text{ZCA}} / \|(\tilde{p}_i - \mu)W_{\text{ZCA}}\|_2$, and run 12–18 iterations of spherical $k$-means++ to learn $K$ unit-norm prototypes $D \in \mathbb{R}^{K \times d}$.
4. **Fold into one convolution + CReLU:** Because ZCA is linear, we fold whitening and prototype matching into one effective weight and bias:
   $$W_{\text{eff}} = D W_{\text{ZCA}}^\top, \qquad b_{\text{eff}} = - W_{\text{eff}} \mu.$$
   At inference time, we never unfold patches explicitly — we compute patch mean $\bar{x}$ and variance $\sigma_x^2$ via average pooling and run one `conv2d` (or `conv1d`), then keep both polarities via Concatenated ReLU (Shang et al., 2016):
   $$\operatorname{CReLU}_\alpha(z) = [\max(0, z - \alpha),\; \max(0, -z - \alpha)] \in \mathbb{R}^{2K}.$$
   Keeping both polarities doubles orientation coverage for free. For 2D RGB images, we also concatenate a lightweight opponent-color pyramid from the raw image (zero parameters) so color cues removed by patch LCN are preserved.

### 2.2 Step 2: Stacking Deeper Stages Without Channel Explosion

**The problem with naive stacking.** After Stage 0, a feature map has $C_{\text{in}} \approx 256\text{–}512$ channels. Directly taking 2×2 patches across all channels would produce $4C_{\text{in}} \approx 2{,}048$-dimensional patches — too large for clean ZCA on a few thousand images.

**Solution: compress channels first, then repeat the exact same patch operator.** Each `MarulhoStage` pools the previous stage by 2×2 (a 0.5/0.5 average+max blend) and projects its $C_{\text{in}}$ channels down to $q_c \in [64, 112]$ orthonormal channels $Q \in \mathbb{R}^{C_{\text{in}} \times q_c}$ in one of two closed-form ways:

- **Unsupervised Channel PCA (`fit_unsupervised`):** Top-$q_c$ eigenvectors $U_{\text{pca}}$ of the `fp64` channel covariance (zero labels).
- **Hybrid Discriminative Channels (`HybridDiscCh`, `fit_discriminative_hierarchy`):** Pool each input map to a 2×2 grid ($z \in \mathbb{R}^{4C_{\text{in}}}$ per image), solve one closed-form `fp64` ridge regression against centered one-hot labels $Y \in \mathbb{R}^{N \times C}$:
  $$W = (Z^\top Z + \lambda_c I)^{-1} Z^\top Y \in \mathbb{R}^{4C_{\text{in}} \times C},$$
  reshape $W$ to $W_{\text{ch}} \in \mathbb{R}^{C_{\text{in}} \times 4C}$, take its top $q_{\text{disc}} = \lfloor f_{\text{disc}}\, q_c \rfloor$ left singular vectors $U_{\text{disc}}$, and orthonormalize them alongside $q_{\text{pca}} = q_c - q_{\text{disc}}$ PCA directions via reduced QR:
  $$Q_{\text{hyb}} = \operatorname{QR}\!\big([U_{\text{pca}, :q_{\text{pca}}},\; U_{\text{disc}}]\big) \in \mathbb{R}^{C_{\text{in}} \times q_c}.$$
  In one sentence: *keep 25% of channels for unsupervised variance and 75% for the subspace that best predicts labels linearly, orthonormalized together.*

After a 1×1 projection to $q_c$ channels, the stage applies the exact same `fp64` Patch-ZCA → spherical $s$-means++ → folded conv + CReLU block over 2×2 (2D) or length-3 (1D) super-patches and pools over a multi-scale pyramid.

### 2.3 Step 3: Second-Order Covariance (`CovStage`) and Unsupervised `StageSoftZCA`

Mean and max pooling record *how much* each filter fired, but throw away *which filters fired together*. For each stage, we project spatial activations onto their top $d_{\text{cov}}$ channel PCs (`fp64`), compute the per-image spatial covariance matrix, take its upper triangle, and apply signed square-root (Hellinger) normalization $\operatorname{sign}(c)\sqrt{|c|}$ before $L_2$-normalizing. Concatenating these forms `CovStage`.

Because CReLU outputs are non-negative, raw stage vectors sit inside a narrow positive cone where unrelated images still have high cosine similarity. Before the kernel head, we apply unsupervised `StageSoftZCA`:
$$z_c = z - \mu_s, \qquad z_w = z_c + \big((z_c V_s) \odot \gamma_s\big) V_s^\top, \qquad z_{\text{out}} = \frac{z_w}{\|z_w\|_2},$$
with $\gamma_{s,j} = (\hat{\lambda}_j + \varepsilon)^{-p}/(1+\varepsilon)^{-p} - 1$ ($p = 0.25, \varepsilon = 0.05$, top-$r$ right singular vectors $V_s$ via randomized SVD, zero labels). Quantizing $V_s$ through `fp16` during fitting ensures exact 0.0 checkpoint reload drift.

### 2.4 Step 4: Learning a Metric Without Backprop (Low-Rank AGOP + JL Sketching)

Following Radhakrishnan et al. (2024), the Average Gradient Outer Product $M = \frac{1}{n}\sum_{i=1}^n J(z_i)^\top J(z_i)$ of a kernel ridge predictor points along the task-relevant subspace and has a closed-form Jacobian. Two fixes make it practical at scale:
1. **Matrix-free $O(Dr)$ range finding (`LowRankRFM`):** Never materialize $M \in \mathbb{R}^{D \times D}$; apply $M$ implicitly to a Gaussian test matrix $\Omega \in \mathbb{R}^{D \times (r+16)}$ to extract top-$r$ eigenpairs $(U_s, \Lambda_s)$.
2. **128-dim Johnson–Lindenstrauss class sketching:** When $C > 128$ (e.g. $C = 1{,}000$ on ImageNet-1K), multiply centered targets by an orthonormal sketch $Q_{\text{JL}} \in \mathbb{R}^{C \times 128}$. Since $\mathbb{E}[Q_{\text{JL}} Q_{\text{JL}}^\top] = \frac{128}{C} I_C$, the sketched AGOP preserves the exact eigenspace of $M$ in expectation at 8× lower cost.

Each stage is warped via a residual identity + scaled projection on the sphere:
$$z'^{(s)} = \operatorname{L2Norm}\!\big(z^{(s)} + \beta_s\, U_s \tilde{\Lambda}_s^p U_s^\top z^{(s)}\big),$$
with $\beta_s \ge 0$ picked per stage on validation (if AGOP does not help, $\beta_s = 0$ leaves the stage untouched).

### 2.5 Step 5: Single-Pass Streaming Multi-Kernel Ridge Regression

On unit vectors with cosine $c = \langle x, l \rangle$, we mix the centered depth-2 Cho–Saul arc-cosine kernel $\tilde{k}_2(c)$ and centered exponential Laplace kernel $\tilde{k}_{\text{lap}}(c)$, summed across stages $K(x, l) = \sum_s w_s k_{\text{mix}}(\langle z'^{(s)}(x), z'^{(s)}(l) \rangle)$ (empirically $\lambda_{\min}(K_{LL}) \ge 0.19$ across tested dimensions and $\gamma \in [0.45, 1.2]$).

Drawing $M$ landmarks strictly from training rows, Nyström ridge solves $(K_{NL}^\top K_{NL} + \lambda K_{LL})\alpha = K_{NL}^\top (Y - \bar{y})$. Because $K_{NL}^\top K_{NL} = \sum_b K_b^\top K_b$ and $K_{NL}^\top Y = \sum_b K_b^\top Y_b$, we stream 1.27M images **once** in constant $O(M^2)$ memory, accumulate in `fp64`, pick $\lambda$ on disjoint validation shards, and solve one `fp64` Cholesky system.

### 2.6 Step 6: Continual Learning Without Replay (`MarulhoContinualMachine`)

In `frozen_t0` mode, an unsupervised Marulho backbone is fitted on Task 0 (zero labels), stages are expanded via seed-regenerated CReLU random projections into $\psi(x) \in \mathbb{R}^{4352}$, and tasks update running sufficient statistics $G \leftarrow G + \Psi_t^\top \Psi_t$ and $B \leftarrow B + \Psi_t^\top Y_t$ with $W = (G + \lambda I)^{-1}B$. Because matrix addition is associative, near-zero forgetting is **built in by construction** (the same analytic mechanism as ACIL and RanPAC). Packing the upper triangle of $G$ in `fp32` (37.8 MB) + `fp16` backbone weights (~10 MB) + seed-regenerated projections (0 MB) keeps total state under 48 MB with 0 replay samples and 0 anchors, upcasting to `fp64` for the final Cholesky solve. We also implement `progressive_procrustes`, which aligns evolving stage bases via rank-safe Subspace Orthogonal Procrustes $R = I + Q(R_k - I)Q^\top$ using a bounded unlabeled `anchor_buffer` (bytes counted in `total_state_mb`).

### 2.7 Supervision and Precision Accounting

| Component | Uses Labels `y`? | Precision | Closed-Form Operation |
| :--- | :---: | :--- | :--- |
| Stem (`Color/TemporalZCAPatchBank`) | No | `fp64` cov → `fp16/32` conv | LCN + Patch-ZCA + $s$-means++ + CReLU |
| `fit_unsupervised()` stages | No | `fp64` cov → `fp16/32` conv | Channel PCA + Patch-ZCA + $s$-means++ |
| `CovStage` & `StageSoftZCA` | No | `fp64` cov / `fp16`-quantized $V_s$ | Hellinger spatial cov + soft SVD whitening |
| `Continual(frozen_t0)` backbone | No | `fp16` pruned inference weights | Unsupervised Task-0 hierarchy only |
| `HybridDiscCh` (`fit_discriminative`) | Yes | `fp64` ridge → `fp32` SVD/QR | 2×2 pooled ridge $W$ → $\text{QR}([U_{\text{pca}}, U_{\text{disc}}])$ |
| `PerStageAGOPMetric` (+ JL sketch) | Yes | `fp32` / `fp64` ridge solve | Matrix-free $O(Dr)$ $\mathbb{E}[J^\top J]$ + grid $\beta_s$ |
| `MarulhoMultiKernelHead` | Yes | `fp16` GEMM → `fp64` Gram/solve | Triton multi-kernel + `fp64` Cholesky |
| `Continual` analytic head | Yes | `fp32` packed $G_{\text{triu}}$ → `fp64` solve | Seed-regenerated CReLU primal ridge |

---

## 3. Systems Engineering: Running Fast on One GPU

Four GPU optimizations in `marulho/kernels.py` bring single-pass ImageNet-1K throughput from 455 to **830 img/s** on one A100 (1.61× faster end-to-end):
1. **Register-fused Triton multi-kernel GEMM (`fused_gemm_multikernel`):** Fuses `fp16` Tensor-Core matmul $X L^\top$ with the centered Cho–Saul + Laplace epilogue in registers (using a degree-3 polynomial `acos` on CUDA with max error $< 7 \times 10^{-5}$ vs. CPU `torch.acos`).
2. **Single-pass channel moments + LCN-CReLU (`fused_channel_moments`, `fused_lcn_crelu`):** Eliminates full `fp32` cast buffers on 224×224 feature maps (1.39× faster encoding).
3. **Upper-triangle `fp64` Gram (`fast_sym_gram_accum`) + sparse one-hot `index_add_` (`fast_gram_accum_onehot`):** Cuts symmetric `fp64` Gram FLOPs/writes nearly in half and avoids dense $B \times 1{,}000$ one-hot matrices.
4. **Async prefetching + GPU-streamed TTA-6:** `AsyncBatchPrefetcher` overlaps CPU decoding with GPU encoding (1.58× speedup under 30 ms/batch decode) and GPU-streamed TTA-6 runs 5.15× faster on an RTX 3060 (1.91 s → 0.37 s).

---

## 4. Experiments: What Works and Where It Breaks

All primary results come from two full A100 runs executed directly on `marulho` v0.1.0: `results/paper1_reviewer_controls_a100.json` and `results/imagenet1k_dual_and_4domain_a100.json` (`git_commit: 21f03a7`, with 20/20 tests passing on A100). Three auxiliary L4/ablation logs are preserved verbatim from pre-split runs and clearly noted as archived.

### 4.1 Does the Hierarchy Actually Matter? (Matched-Head Controls)

![Figure 1: Matched-head hierarchy ladder](figures/fig1_matched_head_ladder.png)

| Feature Extractor | Head Metric | CIFAR-100 (%) | CIFAR-10 (%) | Time (s) |
| :--- | :--- | :---: | :---: | :---: |
| RanPAC-style Random CReLU | Isotropic | 46.70 | 74.51 | 29–35 |
| RanPAC-style Random CReLU | + Supervised AGOP | 49.49 | 75.12 | 29–35 |
| Single-Layer Coates–Ng ZCA | Isotropic | 54.26 | 80.23 | 27 |
| Single-Layer Coates–Ng ZCA | + Supervised AGOP | 52.48 | 79.39 | 27 |
| Marulho 5-Stage Unsupervised | + Supervised AGOP | 61.79 | 83.05 | 54–57 |
| **Marulho 5-Stage Discriminative (`HybridDiscCh`)** | + Supervised AGOP | **64.02** | **83.24** | 67 |

The 5-stage unsupervised hierarchy accounts for the largest jump (+7.53 pp over Coates–Ng and +12.30 pp over RanPAC+AGOP on CIFAR-100; +2.82 pp / +7.93 pp on CIFAR-10). `HybridDiscCh` adds +2.23 pp on 100-class CIFAR-100 and +0.19 pp on 10-class CIFAR-10.

### 4.2 Validation-Locked Protocol and Untouched 96×96 STL-10

![Figure 2: Validation sweep and untouched STL-10](figures/fig2_val_locked_stl10.png)

Sweeping `{stage_weights, gamma, disc_frac}` strictly on CIFAR-100 `--split val` (45K/5K) selected simpler **uniform** stage weights with $\gamma = 0.50, f_{\text{disc}} = 0.75$ (61.30% val vs. 61.00% for the earlier deep-emphasis heuristic). Locked and evaluated once across 3 seeds — plus a first-ever run on untouched 96×96 STL-10:

| Dataset | Regime | Locked Single (2v / TTA-6) | Locked Dual (2v / TTA-6) | Reference Comparators |
| :--- | :--- | :---: | :---: | :--- |
| CIFAR-100 (3-seed) | 50K/10K, 0 BP | 63.97 ± 0.30 / 64.25 ± 0.41 | 65.29 ± 0.29 / **65.46 ± 0.26** | Scattering 56.8%; ResNet-18 ~77.5% |
| CIFAR-10 (3-seed) | 50K/10K, 0 BP | 83.61 ± 0.39 / 84.14 ± 0.28 | 84.53 ± 0.16 / **84.81 ± 0.16** | SoftHebb 80.3%; Thiry'21 ~88.5%; CNTK ~89.8% |
| STL-10 (96×96, untouched) | 5K labeled only | 75.51 / 76.55 | 78.93 / **79.24** | Live 90-ep ResNet-18 (5K): 74.74% |
| STL-10 (96×96, untouched) | 16K unlab + 5K | 78.12 / 78.68 | — / **79.93** | SoftHebb (100K+5K, SGD head): 76.2% |

### 4.3 Scaling to ImageNet-1K (1.27M Images) and Unified 1D+2D Speech-35

![Figure 4: ImageNet-1K, Speech-35, and 4-Domain CL](figures/fig4_multidomain_scale.png)

From the live `21f03a7` A100 run (`4,457.1 s` total, 0.0 max reload drift across all domains):

| Dataset & Method | Backprop / SGD | Data / Pass | Top-1 (%) | Top-5 (%) | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| ImageNet-1K: Marulho 5% (`M=24,576`, JL-AGOP) | None | 64K (1-pass) | 20.22 | 38.62 | 148 s (731 img/s) |
| ImageNet-1K: Marulho Branch B `(3,5)` | None | 1.27M (1-pass) | 27.63 | 51.26 | 832 img/s, 25.8 GB |
| ImageNet-1K: Marulho Branch A `(4,6)` | None | 1.27M (1-pass) | 28.13 | 51.82 | 830 img/s, 33.2 GB |
| **ImageNet-1K: Marulho Dual `(4,6)+(3,5)`** | None | 1.27M (1-pass) | **28.53** | **52.53** | 1.06–2.17 pp val gap, 0.0 reload drift |
| ImageNet-1K: SoftHebb (ICLR 2023) | Linear head SGD | 1.28M | 27.3 | — | Hebbian + SGD head |
| ImageNet-1K: AlexNet / ResNet-18 | End-to-end SGD | 1.28M | ~56.5 / 69.76 | ~79.1 / 89.08 | Backprop references |
| Speech-35: Marulho 1D / 2D Disc | None | Full (1-pass) | 88.88 / 89.95 | — | 28 s / 63 s on A100 |
| **Speech-35: Marulho Unified 1D+2D Fused** | None | Full (1-pass) | **91.49 / 91.63** | — | 65/35 and 55/45 fusion |
| Speech-35: EdgeSpike SNN / AudioResNet1D | SNN / SGD | Full | 91.4 / 94.93 | — | Published / SGD reference |

### 4.4 Continual Learning: Base-Size Invariance and the $B_{50}$ Crossover

![Figure 3: Split-CIFAR-100 B10-B25-B50 crossover](figures/fig3_continual_crossover.png)

| Setting | Method | State | Total CIL | Base $T_0$ | New Tasks | TIL | TIL Forg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $B_{10}$ (10+9×10) | Marulho `frozen_t0` (0 BP) | 48.0 MB | **50.50** | 49.60 | **50.60** | 78.78 | 0.0119 |
| $B_{10}$ (10+9×10) | 90-ep Sup. ResNet-18+ACIL | 89.0 MB | 33.91 | 62.80 | 30.70 | 69.05 | 0.0094 |
| $B_{10}$ (10+9×10) | 100-ep SimCLR ResNet-18+ACIL | 48.7 MB | 27.38 | 29.40 | 27.16 | 60.88 | 0.0027 |
| $B_{25}$ (25+5×15) | Marulho `frozen_t0` (0 BP) | 48.0 MB | **50.35** | 50.68 | **50.24** | 73.11 | 0.0097 |
| $B_{25}$ (25+5×15) | 90-ep Sup. ResNet-18+ACIL | 89.0 MB | 47.05 | 75.04 | 37.72 | 75.18 | 0.0027 |
| $B_{25}$ (25+5×15) | 100-ep SimCLR ResNet-18+ACIL | 48.7 MB | 28.95 | 31.92 | 27.96 | 54.83 | 0.0018 |
| $B_{50}$ (50+5×10) | Marulho `frozen_t0` (0 BP) | 48.0 MB | 50.54 | 49.86 | **51.22** | 75.08 | 0.0084 |
| $B_{50}$ (50+5×10) | 90-ep Sup. ResNet-18+ACIL | 89.0 MB | **60.08** | **74.92** | 45.24 | **82.36** | 0.0039 |
| $B_{50}$ (50+5×10) | 100-ep SimCLR ResNet-18+ACIL | 48.7 MB | 28.22 | 29.32 | 27.12 | 56.48 | 0.0038 |
| 4-Domain (5K/1K) | Marulho `frozen_t0` (0 BP) | 46.3 MB | **76.10** | 87.00 | **65.90** | 73.07 | 0.0083 |
| 4-Domain (5K/1K) | Marulho `progressive_proc.` | 47.4 MB | 74.64 | 86.47 | 62.94 | 74.20 | 0.0076 |
| 4-Domain (5K/1K) | 90-ep Sup. ResNet-18+ACIL | 88.1 MB | 51.71 | 91.73 | 27.48 | 51.48 | 0.0024 |

Marulho's unsupervised features are invariant to base-task size (50.35%–50.54% across $B_{10}, B_{25}, B_{50}$). Supervised ResNet-18+ACIL wins decisively at $B_{50}$ (60.08% vs. 50.54%) due to its supervised base-class fit (74.9% vs. 49.9%), while Marulho still transfers +6.0 pp better to the 50 unseen incremental classes (51.2% vs. 45.2%) and +24.4 pp better across domains (76.10% vs. 51.71%, matched 4-view augmentation).

---

## 5. Limitations, Negative Results, and Open Questions

- **Large gap to deep backprop on large labeled datasets:** On ImageNet-1K (28.53% vs. 69.76% ResNet-18) and CIFAR (65.46% vs. ~78% / 84.81% vs. ~95%), end-to-end gradient descent still learns far stronger deep features when abundant labels are available.
- **Missed stretch targets:** ImageNet-1K Dual passed 11 of 13 pre-set checks (including Speech-35 fusion and all reload/leakage checks) but missed our stretch targets of 29.5% Top-1 and 53.0% Top-5 (28.53% / 52.53%).
- **Evolving Procrustes vs. frozen Task 0:** `progressive_procrustes` (74.64% on 4-Domain, 256 unlabeled anchors) did not beat simpler `frozen_t0` (76.10%, 0 anchors). Improving representations continually without backprop remains open.
- **In-repo baselines & internal validation overlap:** Live 90-ep ResNet-18, 100-ep SimCLR (under-trained vs. 800-ep SSL), DER++, and 5% from-scratch deep nets were trained in-repo; stronger low-data scattering/CNTK baselines remain to be tested directly on 5% splits. In `fit_discriminative_hierarchy`, `HybridDiscCh` samples labels across `X_tr` before `fit_classifier` carves its 10% internal validation split (zero test leakage; ImageNet-1K uses disjoint Parquet shards).
- **Provenance scope:** Both primary A100 logs covering all headline tables ran directly on `marulho` v0.1.0; three auxiliary L4/ablation logs in `results/` are preserved verbatim from pre-split runs.

---

## 6. Conclusion

Refusing to use backpropagation forces every layer of a model to be explicit, inspectable, and mathematically elementary. Stacking five closed-form linear-algebra operations — exact `fp64` Patch-ZCA, spherical clustering with CReLU, hybrid ridge/PCA channel projection, Hellinger spatial covariance with soft hypersphere whitening, and matrix-free JL-sketched AGOP inside a single-pass multi-kernel ridge solver — scales cleanly to 1.27M ImageNet-1K images, 1D+2D audio, and untouched 96×96 STL-10 on a single GPU. It does not replace deep backprop on large supervised datasets, nor does it beat a supervised $B_{50}$ backbone on its own base classes. Instead, it offers a fast, predictable, zero-SGD baseline whose unsupervised representations generalize out of the box to small-data, high-resolution, and cross-domain continual regimes.
