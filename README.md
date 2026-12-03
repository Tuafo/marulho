# Marulho

A zero-backpropagation, closed-form spectral operator library for 2D vision, 1D/2D audio, and analytic continual learning.

> *Marulho* (Portuguese, `/maˈɾu.ʎu/`): the continuous swell and roll of ocean waves — reflecting a forward-flowing architecture built from closed-form second-order statistics rather than iterative gradient descent.

`marulho` builds multi-scale representations and analytic classifiers from ZCA patch whitening, multi-scale `HybridDiscCh` (`PCA + Disc-SVD`) and `LCN-CReLU` stages, a second-order spatial/temporal covariance stage (`CovStage`), unsupervised `StageSoftZCA`, Residual Power-Weighted Per-Stage AGOP (`PerStageAGOPMetric`) with Johnson–Lindenstrauss class sketching, custom Triton multi-kernel and LCN kernels, and Subspace Orthogonal Procrustes alignment.

See [DESIGN.md](DESIGN.md) for the mathematical formulation, precision notes, and supervision accounting.

---

## Scope, Supervision, and Caveats

* **No backpropagation or pretrained weights:** All representations and classifiers are fitted in closed form (ZCA, SVD, AGOP, and Cholesky ridge solves).
* **Unsupervised vs. supervised components:** `ColorZCAPatchBank`, `TemporalZCAPatchBank`, `fit_unsupervised`, `StageSoftZCA`, and `MarulhoContinualMachine(mode="frozen_t0")` backbones use no labels. `fit_discriminative_hierarchy` (`HybridDiscCh`), `PerStageAGOPMetric`, `MarulhoMultiKernelHead`, and continual analytic heads use task labels `y` in closed form.
* **Gram precision:** `MarulhoMultiKernelHead` accumulates and solves `KtK` and `KtY` in `fp64`. `MarulhoContinualMachine` accumulates and packs its primal Gram matrix `G` in `fp32` to stay under a 48 MB state budget, and upcasts `G` and `B` to `fp64` for the final ridge solve.
* **Continual replay accounting:** `frozen_t0` stores `0` labeled replay samples and `0` unlabeled anchors. Its near-zero forgetting is built in by construction (a frozen Task-0 backbone plus analytic ridge on an accumulated Gram matrix — the same mechanism as ACIL and RanPAC). `progressive_procrustes` stores `0` labeled replay samples but retains a bounded `anchor_buffer` of `512` unlabeled raw images from past tasks for Procrustes alignment and residual-branch background negatives (bytes included in `total_state_mb`).
* **Gap to deep backprop and stronger baselines:** On full-data vision, `marulho` trails end-to-end deep networks (`65.46% ± 0.26%` val-locked Dual TTA-6 vs `~77–78%` tuned ResNet-18 on CIFAR-100; `84.81% ± 0.16%` vs `~88.5%` whitened-patch kernels [Thiry et al., 2021], `~89.8%` exact $O(N^2)$ Myrtle-10 CNTK [Shankar et al., 2020], and `~95%` ResNet-18 on CIFAR-10; `28.53%` Top-1 vs `~56.5%` AlexNet and `69.76%` ResNet-18 on ImageNet-1K). On continual learning (`Split-CIFAR-100`), the `B10 → B25 → B50` sweep (`results/paper1_reviewer_controls_a100.json`) shows that **unsupervised spectral features are invariant to base-task size** (`50.35–50.54%` CIL at `48.0 MB` across `B10`, `B25`, and `B50`): this outperforms 90-epoch Supervised `ResNet-18 + ACIL` (`89.0 MB`) when Task 0 is small (`B10`: `50.50%` vs `33.91%`; `B25`: `50.35%` vs `47.05%`), whereas **Supervised `ResNet-18 + ACIL` wins decisively at `B50` (`60.08%` vs `50.54%`)** due to its supervised base-task accuracy (`74.92%` vs `49.86%` on classes 0–49), while `marulho` retains higher accuracy on the 50 unseen incremental classes (`51.22%` vs `45.24%`).
* **In-repo and low-data baselines:** The live `90-ep ResNet-18`, `100-ep SimCLR ResNet-18`, `DER++`, and 5% from-scratch `ResNet-18`/`ViT-Tiny` comparators were trained in-repo rather than imported from heavily tuned external training recipes; in particular, 100-epoch SimCLR on 5K–25K images is under-trained relative to 800-epoch SSL schedules, and unregularized 5% from-scratch deep nets (`19.8%` ResNet-18 / `13.9%` ViT-Tiny on 5% CIFAR-100) are weak comparators compared to low-data scattering/CNTK/kernel baselines, which remain to be evaluated directly.
* **Provenance and CI scope:** Both primary Paper-1 A100 logs — [`paper1_reviewer_controls_a100.json`](results/paper1_reviewer_controls_a100.json) (matched-head baselines, `B10/B25/B50` & SimCLR continual learning, val-locked 3-seed CIFAR-100/10, and untouched STL-10) and [`imagenet1k_dual_and_4domain_a100.json`](results/imagenet1k_dual_and_4domain_a100.json) (`git_commit: 21f03a7`, covering ImageNet-1K 5%/100%, Unified 1D+2D Speech-35, and 4-Domain continual learning with matched `aug_views=4`) — were executed directly on this `marulho` v0.1.0 tree (with 20/20 `pytest` tests passing on CUDA/Triton A100). Three auxiliary L4/ablation logs in `results/` preserve numerical measurements verbatim from pre-split runs (`"status": "archived_pre_split"`). All benchmark scripts call `marulho.provenance()` automatically. GitHub Actions CI runs CPU-only; CUDA/Triton kernel parity is verified locally and on Colab A100.
* **Hyperparameter vs. design splits:** The test split is never used during fitting or tuning; on ImageNet-1K, `val_X` for $\lambda$ selection comes from two disjoint Parquet shards. Note one minor internal overlap in discriminative mode (`fit_discriminative_hierarchy`): `HybridDiscCh` uses labels sampled across `X_tr`, and `fit_classifier` then carves its internal 10% `val_idx` for $(\lambda, \beta)$ selection out of that same `X_tr` (while keeping Nyström landmarks restricted to `tr_idx`). Earlier architectural defaults evolved across iterative runs on `--split test`; to control for selection optimism, [`paper1_reviewer_controls_a100.json`](results/paper1_reviewer_controls_a100.json) sweeps stage weights, `gamma`, and `disc_frac` on CIFAR-100 `--split val` (`45K/5K`), locks the validation winner (`uniform` stage weights, `gamma=0.5`, `disc_frac=0.75`), and evaluates once across 3 seeds on `--split test` (`65.46% ± 0.26%` CIFAR-100, `84.81% ± 0.16%` CIFAR-10) plus untouched `96×96` STL-10 (`79.24%` 5K-only / `79.93%` +16K unlabeled vs `74.74%` live 90-ep ResNet-18 and `76.2%` SoftHebb).
* **Component attribution (matched-head controls):** Plugging simpler closed-form feature extractors into the exact same `MarulhoMultiKernelHead` (`M=16,384`) confirms that the 5-stage patch-whitening hierarchy accounts for most of the gain (`+12.30 pp` over RanPAC-style random features and `+7.53 pp` over single-layer Coates–Ng ZCA on CIFAR-100; `+7.93 pp` / `+2.82 pp` on CIFAR-10), while closed-form `HybridDiscCh` adds `+2.23 pp` on 100-class CIFAR-100 (`61.79% → 64.02%`) and `+0.19 pp` on 10-class CIFAR-10 (`83.05% → 83.24%`).

---

## Installation

Requires Python `>= 3.11`, PyTorch `>= 2.2`, NumPy, and SciPy. Triton (`>= 2.2`) is optional and used automatically on supported CUDA GPUs (with PyTorch fallbacks on CPU/Windows). Benchmark dataset loaders optionally use `Pillow` and `pyarrow`.

```bash
git clone https://github.com/Tuafo/marulho.git
cd marulho
pip install -e .
```

Run the standalone 20-test verification suite (CPU-safe, ~5 seconds):

```bash
pytest -v tests/test_marulho.py
# or without pytest:
python tests/test_marulho.py
```

---

## Quickstart

### 1. Vision / Audio Classification (`MarulhoMachine`)

```python
import torch
from marulho import MarulhoMachine

# X_train: [N, 3, 32, 32] (or 224x224, or [N, C, T] for 1D audio), y_train: [N] int64
model = MarulhoMachine(
    modality="vision_2d",
    input_size=32,
    stem_stride=1,
    split_cov_stage=True,
    rich_pyramid=True,
    use_soft_zca=True,
    device="cuda",
)

model.fit_discriminative_hierarchy(X_train, y_train, num_classes=100)
model.fit_classifier(X_train, y_train, num_classes=100, metric_mode="supervised_agop", max_landmarks=16384)

logits = model.predict_logits(X_test, n_views=2)
acc = (logits.argmax(dim=1) == y_test).float().mean().item()

model.save("marulho_cifar100.pt")
reloaded = MarulhoMachine.load("marulho_cifar100.pt", device="cuda")
```

### 2. Analytic Continual Learning (`MarulhoContinualMachine`)

```python
from marulho import MarulhoContinualMachine

# frozen_t0: 0 labeled replay, 0 unlabeled anchors, fp32 packed Gram -> fp64 solve (< 48 MB)
cl = MarulhoContinualMachine(
    modality="vision_2d",
    input_size=32,
    total_classes=100,
    mode="frozen_t0",          # or "progressive_procrustes" (adds 512 unlabeled anchors)
    compact_memory=True,
    device="cuda",
)

for X_t, y_t, (c_lo, c_hi) in task_stream:
    cl.observe_task(X_t, y_t, class_range=(c_lo, c_hi))

logits = cl.predict_logits(X_eval)
print(cl.memory_report())
```

---

## Architecture Pipeline

```text
Input x (2D RGB / 2D Mel-Spectrogram / 1D Audio Sequence)
   │
   ▼
[Stage 0] ColorZCAPatchBank / TemporalZCAPatchBank (multi-scale ZCA whitening + CReLU)
   │
   ▼
[Stages 1–4] MarulhoStage × 4
   ├─ HybridDiscCh (unsupervised PCA channels ⊕ closed-form Disc-SVD channels)
   ├─ Triton fused_channel_moments + fused_lcn_crelu (LCN + concatenated ±ReLU)
   └─ Multi-scale spatial/temporal pyramid pooling
   │
   ▼
[Stage 5] Dedicated Second-Order Covariance Stage (CovStage)
   │
   ▼
[Pre-Kernel] Unsupervised StageSoftZCA (per-stage spectral whitening)
   │
   ▼
[Head] MarulhoMultiKernelHead (single-pass O(N·M) streaming)
   ├─ PerStageAGOPMetric (Residual Power-Weighted AGOP + 128-dim JL class sketch)
   ├─ Triton fused_gemm_multikernel (Centered Depth-2 Cho-Saul + Laplace RBF)
   └─ fp64 symmetric Gram accumulation + fp64 Cholesky ridge solve
```

---

## Benchmark Results

All numbers below come directly from the Colab NVIDIA A100 / L4 logs tracked in [`results/`](results/). For the earlier iterative suites, each log also records pre-set pass/fail targets; see the **Pre-Set Target Audit** below for which stretch targets were missed.

### 1. Matched-Head Closed-Form Baselines & Validation-Locked Evaluation (A100)

Source log: [`paper1_reviewer_controls_a100.json`](results/paper1_reviewer_controls_a100.json) (NVIDIA A100-SXM4-40GB, leak-free `tr_idx`-only landmark sampling, `M=16,384`).

#### 1A. Matched-Head Feature Hierarchy Ladder (Same `MarulhoMultiKernelHead`, Seed 0)

| Feature Extractor | Metric / Head | CIFAR-100 (%) | CIFAR-10 (%) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| RanPAC-style Random CReLU | Isotropic Multi-Kernel | 46.70 | 74.51 | Random projection baseline (29–35 s) |
| RanPAC-style Random CReLU | + Supervised AGOP | 49.49 | 75.12 | Best RanPAC matched-head |
| Single-Layer Coates–Ng ZCA | Isotropic Multi-Kernel | 54.26 | 80.23 | Single-layer whitened patches (27 s) |
| Single-Layer Coates–Ng ZCA | + Supervised AGOP | 52.48 | 79.39 | AGOP slightly hurts 1-layer features |
| Marulho 5-Stage Unsupervised | + Supervised AGOP | 61.79 | 83.05 | **+7.53 / +2.82 pp** over Coates–Ng (54–57 s) |
| Marulho 5-Stage Discriminative (`HybridDiscCh`) | + Supervised AGOP | 64.02 | 83.24 | **+2.23 / +0.19 pp** over Unsupervised (67 s) |

#### 1B. Strictly Validation-Locked Protocol (`--split val` 45K/5K → Single Locked 3-Seed `--split test` + Untouched STL-10)

Sweeping `{stage_weights, gamma, disc_frac}` strictly on CIFAR-100 `--split val` (`45K/5K`) selected the simpler `uniform` stage weights with `gamma=0.5, disc_frac=0.75` (`61.30%` val vs `61.00%` for the earlier `deep_emphasis, gamma=0.45` heuristic). Locking that single configuration and running once across 3 seeds on `--split test` — plus a first-ever run on untouched `96×96` STL-10 — yields:

| Dataset | Regime | Locked Single (2v / TTA-6) | Locked Dual (2v / TTA-6) | Reference Comparators |
| :--- | :--- | :---: | :---: | :--- |
| CIFAR-100 (`50K/10K`, 3-seed) | Full, zero backprop | 63.97 ± 0.30 / 64.25 ± 0.41 | 65.29 ± 0.29 / **65.46 ± 0.26** | Oyallon Scattering 56.8%; ResNet-18 (SGD) ~77.5% |
| CIFAR-10 (`50K/10K`, 3-seed) | Full, zero backprop | 83.61 ± 0.39 / 84.14 ± 0.28 | 84.53 ± 0.16 / **84.81 ± 0.16** | SoftHebb 80.3%; Scattering 82.8%; Thiry et al. (2021) ~88.5%; Myrtle-10 CNTK ~89.8%; ResNet-18 ~95% |
| STL-10 (`96×96`, untouched) | **5K labeled only** (0 unlab) | 75.51 / **76.55** (74 s) | 78.93 / **79.24** | Live 90-ep `ResNet-18` (5K, 88 s): **74.74%**; SoftHebb (100K unlab + 5K, SGD head): **76.2%** |
| STL-10 (`96×96`, untouched) | **16K unlab + 5K labeled** | 78.12 / **78.68** (45 s) | — / **79.93** (fused w/ disc) | Live 90-ep `ResNet-18` (5K): 74.74%; SoftHebb (100K unlab + 5K): 76.2% |

### 2. ImageNet-1K (`ILSVRC/imagenet-1k`, 224×224, 1,000 Classes, 50,000 Val)

Single-pass $O(N \cdot M)$ streaming over `1,272,453` training images (`292` Parquet shards; `2` disjoint shards held out for $\lambda$ selection, `1.06–2.17 pp` val-to-official-val gap). Live `marulho` v0.1.0 A100 log (`git_commit: 21f03a7`): [`imagenet1k_dual_and_4domain_a100.json`](results/imagenet1k_dual_and_4domain_a100.json) (plus archived `M=16,384` single-branch reference in [`vision_ablations_and_acil_a100.json`](results/vision_ablations_and_acil_a100.json)).

| Method | Backprop / SGD | Regime | Top-1 (%) | Top-5 (%) | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| Marulho 5% Low-Data (`M=24,576`, JL-AGOP) | None | 64,058 train (1-pass) | 20.22 | 38.62 | 148 s on A100 (`731 img/s`) |
| Marulho Single `(4,6)` (`M=16,384`) | None | 1.27M train (1-pass) | 26.62 | 50.06 | 13.5 GB peak (archived pre-split) |
| Marulho Branch B `(3,5)` (`M=24,576`, JL-AGOP) | None | 1.27M train (1-pass) | 27.63 | 51.26 | `832 img/s` stream, `714 img/s` eval |
| Marulho Branch A `(4,6)` (`M=24,576`, JL-AGOP) | None | 1.27M train (1-pass) | 28.13 | 51.82 | `830 img/s` stream, `696 img/s` eval |
| Marulho Dual `(4,6)+(3,5)` (`M=24,576`, JL-AGOP) | None | 1.27M train (1-pass) | **28.53** | **52.53** | 33.2 GB peak, `0.0` reload drift |
| SoftHebb (Journé et al., ICLR 2023) | Linear head SGD | 1.28M train | 27.3 | — | Feedback-free Hebbian + SGD head |
| AlexNet (Krizhevsky et al., 2012) | End-to-end SGD | 1.28M train | ~56.5 | ~79.1 | Classic deep backprop reference |
| ResNet-18 (He et al., 2016) | End-to-end SGD | 1.28M train | 69.76 | 89.08 | Deep backprop reference |

### 3. Analytic Continual Learning (`B10 → B25 → B50` Crossover & 4-Domain)

#### 3A. Split-CIFAR-100 Base-Task Size Sweep (`B10`, `B25`, `B50`, Matched `aug_views=4`, `0` Labeled Replay)

Source logs: [`paper1_reviewer_controls_a100.json`](results/paper1_reviewer_controls_a100.json) (all `B25`/`B50`/SimCLR runs with matched `aug_views=4`), [`vision_ablations_and_acil_a100.json`](results/vision_ablations_and_acil_a100.json) (`B10` Supervised `ResNet-18 + ACIL`). Published `B50` references for context: `FeTrIL` ResNet-18 `~58.2%` last CIL, `ACIL` ResNet-32 (`p=8,192`) `~63.4%` last CIL.

| Setting | Method | Backprop | Total State | Total CIL (%) | Base `T0` (%) | Mean New Tasks (%) | TIL (%) | TIL Forg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B10` (10+9×10) | Marulho `frozen_t0` (compact) | None | 48.0 MB | **50.50** | 49.60 | **50.60** | 78.78 | 0.0119 |
| `B10` (10+9×10) | 90-ep Supervised `ResNet-18 + ACIL` | Task-0 SGD | 89.0 MB | 33.91 | 62.80 | 30.70 | 69.05 | 0.0094 |
| `B10` (10+9×10) | 100-ep `SimCLR ResNet-18 + ACIL` | Task-0 SSL | 48.7 MB | 27.38 | 29.40 | 27.16 | 60.88 | 0.0027 |
| `B25` (25+5×15) | Marulho `frozen_t0` (compact) | None | 48.0 MB | **50.35** | 50.68 | **50.24** | 73.11 | 0.0097 |
| `B25` (25+5×15) | 90-ep Supervised `ResNet-18 + ACIL` | Task-0 SGD | 89.0 MB | 47.05 | 75.04 | 37.72 | 75.18 | 0.0027 |
| `B25` (25+5×15) | 100-ep `SimCLR ResNet-18 + ACIL` | Task-0 SSL | 48.7 MB | 28.95 | 31.92 | 27.96 | 54.83 | 0.0018 |
| `B50` (50+5×10) | Marulho `frozen_t0` (compact) | None | 48.0 MB | 50.54 | 49.86 | **51.22** | 75.08 | 0.0084 |
| `B50` (50+5×10) | 90-ep Supervised `ResNet-18 + ACIL` | Task-0 SGD | 89.0 MB | **60.08** | **74.92** | 45.24 | **82.36** | 0.0039 |
| `B50` (50+5×10) | 100-ep `SimCLR ResNet-18 + ACIL` | Task-0 SSL | 48.7 MB | 28.22 | 29.32 | 27.12 | 56.48 | 0.0038 |

In `frozen_t0`, Marulho and `ResNet-18 + ACIL` share the same frozen-backbone analytic ridge mechanism, so low forgetting is built in by construction. The `B10 → B25 → B50` sweep shows the exact trade-off: Marulho's unsupervised spectral features are invariant to base-task size (`50.35–50.54%` CIL) and beat 90-epoch Supervised `ResNet-18 + ACIL` at `B10` (`+16.59 pp`) and `B25` (`+3.30 pp`), whereas at `B50` (half the classes supervised in Task 0) Supervised `ResNet-18 + ACIL` wins total CIL by `+9.54 pp` (`60.08%` vs `50.54%`) while Marulho still transfers `+5.98 pp` better to the 50 unseen incremental classes (`51.22%` vs `45.24%`).

#### 3B. Byte-Matched Replay Baselines & 4-Domain Cross-Domain (`Fashion → SVHN → CIFAR-10 → Tiny-20`)

Source logs: [`continual_byte_matched_l4.json`](results/continual_byte_matched_l4.json), [`imagenet1k_dual_and_4domain_a100.json`](results/imagenet1k_dual_and_4domain_a100.json), [`paper1_reviewer_controls_a100.json`](results/paper1_reviewer_controls_a100.json).

| Benchmark | Method | Backprop | Labeled Replay | Unlabeled Anchors | Total State | CIL Acc (%) | TIL Forg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Split-CIFAR-100 (`B10`) | Marulho `frozen_t0` (65 MB) | None | 0 | 0 | 65.2 MB | 51.56 | 0.0156 |
| Split-CIFAR-100 (`B10`) | Marulho `progressive_procrustes` | None | 0 | 512 | 64.6 MB | 50.22 | 0.0137 |
| Split-CIFAR-100 (`B10`) | `ResNet-18 + DER++-512` | Full SGD | 512 | 0 | 49.0 MB | 21.87 | — |
| Split-CIFAR-100 (`B10`) | `ResNet-18 + DER++-2000` | Full SGD | 2,000 | 0 | 67.1 MB | 37.38 | — |
| 4-Domain *(balanced 5K/1K per domain)* | Marulho `frozen_t0` (compact) | None | 0 | 0 | 46.3 MB | **76.10** | 0.0083 |
| 4-Domain *(balanced 5K/1K per domain)* | Marulho `progressive_procrustes` | None | 0 | 256 | 47.4 MB | 74.64 | 0.0076 |
| 4-Domain *(balanced 5K/1K per domain)* | Task-0 90-ep `ResNet-18 + ACIL` *(matched `aug_views=4`)* | Task-0 SGD | 0 | 0 | 88.1 MB | 51.71 | 0.0024 |
| 4-Domain *(balanced 5K/1K per domain)* | `ResNet-18 + DER++-512` | Full SGD | 512 | 0 | 48.8 MB | 62.54 | — |
| 4-Domain *(balanced 5K/1K per domain)* | `ResNet-18 + DER++-2000` | Full SGD | 2,000 | 0 | 66.5 MB | 70.71 | — |
| 4-Domain *(full unbalanced sets)* | Marulho `frozen_t0` (compact) | None | 0 | 0 | 46.3 MB | **71.28** | 0.0185 |
| 4-Domain *(full unbalanced sets)* | 100-ep `SimCLR ResNet-18 + ACIL` | Task-0 SSL | 0 | 0 | 47.2 MB | 50.86 | 0.0120 |

### 4. Additional Vision and Audio Benchmarks

| Dataset | Regime | Marulho (Zero Backprop) | Reference Comparators |
| :--- | :--- | :--- | :--- |
| Speech Commands-35 (`84.8K/11K`) | Full (Unified 1D+2D, `21f03a7`) | 1D 88.88% (28 s), 2D 89.95% (63 s), **Fused 91.49% (65/35) / 91.63% (55/45)** | EdgeSpike SNN 91.4%; AudioResNet1D (SGD) 94.93% |
| Speech Commands-35 | 5% Low-Data (3-seed) | Fused 80.12% ± 0.37% | AudioResNet1D (SGD) 86.01% |
| CIFAR-100 | 5% (`n=2,500`) | 38.72% (0.87 s head) | From-scratch ResNet-18 19.83% / ViT-Tiny 13.88% |
| ImageNet-20 (224×224) | Full / 5% (3-seed) | Full 74.52% (1-seed) / 5% 54.67% ± 0.73% | Full ResNet-18 80.48% / 5% ResNet-18 36.14% |
| ImageNet-100 (224×224) | Full / 5% | Full 52.00% (1-seed) / 5% 26.72% | 5% ResNet-18 10.56% |

Controlled CIFAR-100 component ablation (`50K/10K`, `M=16,384`, Seed 0, A100, [`vision_ablations_and_acil_a100.json`](results/vision_ablations_and_acil_a100.json)):
`Unsup 5-stage ZCA (61.00%)` → `+ RichPyr + CovStage + StageSoftZCA (61.83%)` → `+ HybridDiscCh (63.20%)` → `+ Wide (4,6) TTA-6 (63.57%)` → `Dual (64.26% ± 0.37% 3-seed; 65.46% ± 0.26% val-locked uniform g=0.5)` → `Triple (64.86%, Seed 0)`.

### 5. Pre-Set Target Audit

None of the four benchmark suites with pre-set stretch targets met every target (`all_gates_pass` is `false` / partial in all four JSON logs):

| Result Log | Passed Checks | Missed Stretch Targets |
| :--- | :---: | :--- |
| [`imagenet1k_dual_and_4domain_a100.json`](results/imagenet1k_dual_and_4domain_a100.json) | 11 / 13 | ImageNet-1K dual Top-1 (`28.53%` vs `29.5%`) & Top-5 (`52.53%` vs `53.0%`) |
| [`vision_ablations_and_acil_a100.json`](results/vision_ablations_and_acil_a100.json) | 7 / 16 | CIFAR-100 single/dual stretch targets, CIFAR-10 dual (`84.08%`), ImageNet-20/100 full, Speech-35 fused, ImageNet-1K single Top-1/5 |
| [`imagenet1k_single_branch_l4.json`](results/imagenet1k_single_branch_l4.json) | 8 / 14 | CIFAR-100 single/dual stretch targets, ImageNet-20 full (`74.28%` vs `74.5%`), 224×224 & IN1K VRAM caps |
| [`continual_byte_matched_l4.json`](results/continual_byte_matched_l4.json) | 7 / 13 | Full-data `aug_views=4` gain (`+0.06 pp`), CIFAR-100 triple mean, 224×224 `< 3 GB` VRAM cap, ImageNet-20/100 & Speech-35 stretch targets |

---

## Reproducing Benchmarks

All benchmark scripts in [`experiments/`](experiments/) are self-contained and share dataset loaders via [`experiments/_datasets.py`](experiments/_datasets.py). Use `--split val` for development/tuning and `--split test` for final evaluation:

```bash
# Matched-head baselines (RanPAC, Coates-Ng), B10/B25/B50 & SimCLR CL, val-locked 3-seed CIFAR + STL-10
python experiments/bench_paper1_reviewer_controls.py --device cuda --preset full

# Controlled CIFAR-100 ablation, CIFAR-10, ImageNet-20/100, Split-CIFAR-100 ResNet-18+ACIL, Leak-Free IN1K
python experiments/bench_vision_ablations_and_acil.py --device cuda --split test --preset full

# JL-Sketched Dual-Scale IN1K, 4-Domain ResNet-18+ACIL, Unified 1D+2D Speech-35
python experiments/bench_imagenet1k_dual_and_4domain.py --device cuda --split test --preset full

# Byte-matched continual learning (48 MB & 65 MB) + 5% low-data vision/audio
python experiments/bench_continual_byte_matched.py --device cuda --split test --preset colab-l4
```

---

## Repository Layout

```text
marulho/
├── machine.py           # MarulhoMachine: unified 1D/2D spectral hierarchy, TTA-6, async stream eval
├── stage.py             # MarulhoStage: HybridDiscCh + LCN-CReLU + multi-scale pyramid + CovStage
├── stems.py             # ColorZCAPatchBank (2D) & TemporalZCAPatchBank (1D) unsupervised stems
├── whitening.py         # StageSoftZCA: unsupervised per-stage hypersphere soft whitening
├── agop.py              # PerStageAGOPMetric (JL-sketched), LowRankRFM, RFMFeatureLearner, AGOPOperator
├── head.py              # MarulhoMultiKernelHead (batch + async streaming Nyström + auto-lambda)
├── continual.py         # MarulhoContinualMachine (frozen_t0 & progressive_procrustes) + Procrustes
├── kernels.py           # Triton GPU kernels (fused_gemm_multikernel, fused_lcn_crelu, fused_channel_moments, sym Gram, AsyncBatchPrefetcher)
├── associator.py        # Streaming fp64 RidgeAssociator, cross-modal CCA, Procrustes
├── sparse_memory.py     # SparseRoutedMemory (O(1) bucketed continual memory)
└── py.typed             # PEP 561 inline typing marker
experiments/             # Self-contained benchmark suites (bench_*.py + _datasets.py)
results/                 # Colab A100/L4 benchmark JSON logs
tests/test_marulho.py    # Standalone 20-test verification suite (CPU & GPU)
DESIGN.md                # Mathematical design, precision notes, and supervision accounting
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Thiago Maceno Rocha Goulart.
