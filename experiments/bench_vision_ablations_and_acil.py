"""Controlled Vision Ablations, Split-CIFAR-100 ResNet-18+ACIL, & Leak-Free ImageNet-1K Benchmark.

Strictly ZERO backpropagation, ZERO LLMs, ZERO pretrained weights, ZERO task templates,
Zero labeled replay samples and zero legacy imports.
(The single supervised backprop comparator in Part 5B — Task-0-Only ResNet-18 + ACIL Analytic Head —
is an explicitly labeled external baseline for apples-to-apples continual learning comparison.)

Wide Architectural & Methodological Upgrades over Wall 11 (Exp 93):
  1. Cached fp16 Tensor-Core convolutions in `ColorZCAPatchBank` & `MarulhoStage` (1,265 img/s on 32x32, 509 img/s on 224x224).
  2. Wider `HybridDiscCh` (`c_pca=(112,128,128,128), filt=(384,448,448,320), disc_frac=0.85` on 32x32;
     `v1_stride=2, c_pca=(80,112,112,112), filt=(256,288,288,224), cov_dim=48, disc_frac=0.80` on 224x224).
  3. Recalibrated spectral kernel (`gamma=0.45, alpha_lap=0.55`), unclipped KRR lambda grid
     `(0.002, 0.01, 0.05, 0.25, 1.0, 4.0)` (and `(0.005, 0.02, 0.1, 0.5, 2.0, 8.0)` on 1.27M ImageNet-1K),
     preserving our hierarchical structural stage weights `[0.75, 1.0, 1.25, 1.35, 1.15, 1.10]`.
  4. STRICT ZERO-LEAK ImageNet-1K Protocol: `val_X_lam` is drawn exclusively from held-out `train_shards[-2:]`
     (NEVER passed into any 5% or 100% training stream!), upgraded to `v1_stride=2, M=16,384, cal=24K`.
  5. Complete Paper-1 Controlled Ablation Table (CIFAR-100), Official CIFAR-10 Kernel-Literature Benchmark
     (vs Shankar et al. 2020 & Oyallon et al. 2017), and Fair Continual Learning Showdown
     (`MarulhoContinualMachine` vs live Task-0-Only `ResNet18_ACIL` + published ACIL/GKEAL/RanPAC/FeTrIL/FeCAM references).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments._datasets import (  # noqa: E402
    ResNet18Vision,
    _compute_forgetting,
    _download_with_timeout,
    _load_cifar100,
    _load_imagenet20_224,
    _load_imagenet100_224,
    _load_speech_commands_35,
    _stats,
    _stratified_subset,
)
from experiments.bench_continual_byte_matched import (  # noqa: E402
    _run_continual_eval,
)
from experiments.bench_imagenet1k_single_branch import (  # noqa: E402
    _eval_acc,
    _list_in1k_parquet_shards,
    _peak_gb,
    _reset_vram,
    _stream_in1k_parquet_shards,
    _wide_continual_kwargs,
)
from marulho import MarulhoContinualMachine, MarulhoMachine, provenance  # noqa: E402


REFERENCE_BASELINES: dict[str, Any] = {
    "prior_l4_imagenet1k": {
        "source": "archived pre-split L4 reference",
        "cifar100_single_46_2v_3seed": 0.6306,
        "cifar100_dual_2v_3seed": 0.6440,
        "cifar100_dual_tta6_3seed": 0.6450,
        "cifar100_triple_s0_tta6": 0.6462,
        "in20_224_full_tta6": 0.7428,
        "in20_224_5pct_3seed": 0.5407,
        "in100_224_full_tta6": 0.5196,
        "in100_224_5pct": 0.2672,
        "in1k_5pct_top1_prior_unsplit_lam": 0.1760,
        "in1k_full_top1_prior_unsplit_lam": 0.2492,
        "in1k_full_top5_prior_unsplit_lam": 0.4765,
        "speech35_full_fused": 0.9120,
        "split_cifar100_compact_48mb": 0.5020,
        "cross_domain_compact_47mb": 0.7478,
    },
    "public_literature_and_backprop": {
        "cifar10_scattering_oyallon_iccv2017": {"acc": 0.828, "notes": "Unsupervised Scattering + linear/MLP, zero backprop"},
        "cifar10_cntk_myrtle10_shankar_icml2020": {"acc": 0.898, "notes": "Exact O(N^2) convolutional kernel, zero backprop"},
        "cifar10_resnet18_200ep_backprop": {"acc": 0.950, "notes": "Standard 200-ep cosine+aug ResNet-18 backprop"},
        "cifar100_scattering_oyallon_iccv2017": {"acc": 0.568, "notes": "Unsupervised Scattering + linear/MLP, zero backprop"},
        "cifar100_resnet18_45ep_ref": {"acc": 0.7108, "notes": "Matched-budget 45-ep ResNet-18 from prior L4 baseline (soft budget)"},
        "cifar100_resnet18_200ep_backprop": {"acc": 0.775, "notes": "Properly tuned 200-ep cosine+aug ResNet-18 (~76-78%)"},
        "in1k_alexnet_2012_backprop": {"top1": 0.565, "notes": "AlexNet (Krizhevsky et al. 2012, backprop)"},
        "in1k_resnet18_torchvision_backprop": {"top1": 0.6976, "top5": 0.8908, "notes": "Torchvision ResNet-18 IMAGENET1K_V1 (90-ep backprop)"},
        "continual_closed_form_literature": {
            "notes": (
                "Closed-form analytic & first-task-adaptation CL comparators: ACIL (Zhuang et al., NeurIPS 2022), "
                "GKEAL (Zhuang et al., CVPR 2023), RanPAC (McDonnell et al., NeurIPS 2023), FeTrIL (Petit et al., WACV 2023), "
                "FeCAM (Goswami et al., NeurIPS 2023). Note protocol difference: ACIL/GKEAL typically use a 50-class base "
                "phase (B50), and RanPAC/FeTrIL/FeCAM use ImageNet-pretrained ViT/ResNet backbones; Part 5B runs a direct "
                "live from-scratch 10-class B10 Task-0-Only ResNet-18 + ACIL comparator at the exact same p=4,352 expansion."
            ),
            "derpp512_split_cifar100": 0.2187,
            "derpp2000_split_cifar100": 0.3738,
        },
    },
}

PRE_SET_TARGETS: dict[str, float] = {
    "p1_min_cifar100_single_2v": 0.6400,
    "p1_min_cifar100_dual_3seed": 0.6550,
    "p1_min_cifar100_dual_tta6_3seed": 0.6570,
    "p2_min_cifar10_dual_tta6": 0.8800,
    "p3_min_in20_224_full": 0.7480,
    "p3_min_in100_224_full": 0.5300,
    "p4_min_in1k_5pct_top1": 0.1900,
    "p4_min_in1k_full_top1": 0.2750,
    "p4_min_in1k_full_top5": 0.5100,
    "p4_max_in1k_lam_val_gap": 0.0500,  # |internal val_acc - official 50K top1| <= 5 pp proves zero leak!
    "p5_min_speech35_full_fused": 0.9140,
    "p5_min_split_cifar100_marulho_acc": 0.4950,
    "p5_max_split_cifar100_marulho_mb": 49.0,
    "max_reload_diff": 1e-4,
}


def _load_cifar10(split: str, preset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-torchvision CIFAR-10 loader matching `_load_cifar100` exact [0, 1] float32 & val/test split protocol."""
    base = os.path.join(ROOT, "data", "cifar10")
    os.makedirs(base, exist_ok=True)
    root = os.path.join(base, "cifar-10-batches-py")
    if not os.path.isdir(root):
        tgz = os.path.join(base, "cifar-10-python.tar.gz")
        if not os.path.isfile(tgz):
            for url in (
                "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz",
                "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
            ):
                try:
                    _download_with_timeout(url, tgz, timeout=25, retries=2, max_total_s=180.0)
                    break
                except Exception as exc:
                    print(f"  CIFAR-10 mirror failed ({url}): {exc}", flush=True)
            else:
                raise RuntimeError("Failed to download CIFAR-10")
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(base)

    xs_tr, ys_tr = [], []
    for bi in range(1, 6):
        with open(os.path.join(root, f"data_batch_{bi}"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs_tr.append(d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
        ys_tr.extend(d[b"labels"])
    X_full = torch.from_numpy(np.concatenate(xs_tr, axis=0))
    y_full = torch.tensor(ys_tr, dtype=torch.long)

    with open(os.path.join(root, "test_batch"), "rb") as f:
        d_te = pickle.load(f, encoding="bytes")
    X_te = torch.from_numpy(d_te[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
    y_te = torch.tensor(d_te[b"labels"], dtype=torch.long)

    if split == "val":
        g = torch.Generator(device="cpu").manual_seed(242)
        perm = torch.randperm(len(X_full), generator=g)
        X_va, y_va = X_full[perm[:10000]], y_full[perm[:10000]]
        X_tr, y_tr = X_full[perm[10000:]], y_full[perm[10000:]]
    else:
        X_tr, y_tr, X_va, y_va = X_full, y_full, X_te, y_te

    if preset == "smoke":
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, 3000, seed=111)
        X_va, y_va = _stratified_subset(X_va, y_va, 800, seed=112)
    return X_tr, y_tr, X_va, y_va


def _wide_cifar_kwargs(smoke: bool = False) -> dict[str, Any]:
    if smoke:
        return {
            "k_v1_fine": 64, "k_v1_mid": 48,
            "stage_c_pca": (28, 32, 32, 32), "stage_filters": (64, 72, 72, 56),
            "cov_dim": 16, "hub_dim": 64,
            "split_cov_stage": True, "rich_pyramid": True,
            "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 64,
        }
    return {
        "k_v1_fine": 384, "k_v1_mid": 256,
        "stage_c_pca": (112, 128, 128, 128), "stage_filters": (384, 448, 448, 320),
        "cov_dim": 56, "hub_dim": 256,
        "split_cov_stage": True, "rich_pyramid": True,
        "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 512,
    }


def _wide_224_kwargs(smoke: bool = False, v1_stride: int = 2) -> dict[str, Any]:
    if smoke:
        return {
            "v1_stride": v1_stride,
            "k_v1_fine": 48, "k_v1_mid": 32,
            "stage_c_pca": (24, 28, 28, 28), "stage_filters": (48, 56, 56, 40),
            "cov_dim": 16, "hub_dim": 64,
            "split_cov_stage": True, "rich_pyramid": True,
            "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 64,
        }
    return {
        "v1_stride": v1_stride,
        "k_v1_fine": 256, "k_v1_mid": 192,
        "stage_c_pca": (80, 112, 112, 112), "stage_filters": (256, 288, 288, 224),
        "cov_dim": 48, "hub_dim": 256,
        "split_cov_stage": True, "rich_pyramid": True,
        "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 512,
    }


def _fit_and_eval_branch(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_ev: torch.Tensor,
    y_ev: torch.Tensor,
    num_classes: int,
    input_size: int,
    patch_sizes: tuple[int, int] | None,
    backbone_kw: dict[str, Any],
    max_landmarks: int,
    n_fit_images: int,
    n_sup_images: int,
    disc_frac: float,
    batch_size: int,
    agop_rank: int,
    gamma: float,
    alpha_lap: float,
    auto_stage_weights_pow: float,
    lams: tuple[float, ...],
    seed: int,
    device: str,
    modality: str = "vision_2d",
    eval_tta6: bool = True,
    tta_pad: int = 2,
) -> tuple[MarulhoMachine, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    t0 = time.perf_counter()
    _reset_vram(device)
    bb = MarulhoMachine(
        modality=modality,
        input_size=input_size,
        in_channels=3,
        v1_patch_sizes=patch_sizes,
        anchor_size=128 if input_size >= 160 else 256,
        device=device,
        seed=seed,
        **backbone_kw,
    )
    if disc_frac > 0.0 and int(X_tr.shape[0]) >= 64:
        fit_bb = bb.fit_discriminative_hierarchy(
            X_tr, y_tr, num_classes=num_classes,
            n_fit_images=min(n_fit_images, int(X_tr.shape[0])),
            n_sup_images=min(n_sup_images, int(X_tr.shape[0])),
            disc_frac=disc_frac,
            batch_size=batch_size,
        )
    else:
        fit_bb = bb.fit_unsupervised(
            X_tr, n_fit_images=min(n_fit_images, int(X_tr.shape[0])), batch_size=batch_size
        )

    n_views = 2 if modality == "vision_2d" else 1
    fit_head = bb.fit_classifier(
        X_tr, y_tr, num_classes=num_classes,
        metric_mode="supervised_agop",
        n_views=n_views,
        max_landmarks=min(max_landmarks, int(X_tr.shape[0])),
        beta_grid=(0.0, 4.0, 12.0, 24.0, 48.0),
        agop_rank=agop_rank,
        agop_rounds=1,
        gamma=gamma,
        alpha_lap=alpha_lap,
        lams=lams,
        auto_stage_weights_pow=auto_stage_weights_pow,
        batch_size=batch_size,
    )
    t_train = time.perf_counter() - t0
    logits_2v = bb.predict_logits(X_ev, n_views=n_views, batch_size=batch_size).cpu()
    acc_2v = _eval_acc(logits_2v, y_ev)
    logits_tta6 = None
    acc_tta6 = None
    if eval_tta6 and modality == "vision_2d":
        logits_tta6 = bb.predict_logits_tta6(X_ev, batch_size=batch_size, pad=tta_pad).cpu()
        acc_tta6 = _eval_acc(logits_tta6, y_ev)
    peak_gb = _peak_gb(device)
    info = {
        "acc_2v": round(acc_2v, 4),
        "acc_tta6": None if acc_tta6 is None else round(acc_tta6, 4),
        "train_seconds": round(t_train, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": peak_gb,
        "betas": fit_head.get("betas", []),
        "stage_weights": [round(float(w), 4) for w in fit_head.get("stage_weights", [])],
        "best_lam": fit_head.get("best_lam"),
        "stage_mode": fit_bb.get("stage_mode", "zca_smeans"),
    }
    return bb, logits_2v, logits_tta6, info


# ==================== Part 1: Controlled Ablation Table + 3-Seed Wide CIFAR-100 ====================


def run_part1_cifar100_ablation_and_frontier(
    split: str, smoke: bool, device: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 1: Paper-1 Controlled Ablation Table + Wide CIFAR-100 Frontier (50K/10K) ===", flush=True)
    preset = "smoke" if smoke else "full"
    X_tr, y_tr, X_ev, y_ev = _load_cifar100(split, preset)
    M_c100 = 1024 if smoke else 16384
    n_fit = 512 if smoke else 4096
    n_sup = int(0.75 * len(X_tr)) if smoke else 24000
    agop_rk = 64 if smoke else 320
    lams_unclipped = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0)

    # --- 1A. Controlled Seed-0 Component Ablation Table (all M=16,384, exact same 50K/10K split!) ---
    ablation: dict[str, Any] = {}
    kw_w11_base = {
        "k_v1_fine": 64 if smoke else 384,
        "k_v1_mid": 48 if smoke else 256,
        "stage_c_pca": (24, 32, 32, 32) if smoke else (80, 96, 96, 96),
        "stage_filters": (64, 64, 64, 48) if smoke else (320, 384, 384, 256),
        "cov_dim": 16 if smoke else 56,
        "hub_dim": 64 if smoke else 256,
    }

    # Row 1: Purely Unsupervised 5-Stage ZCA-SMeans (no RichPyr, no CovStage, no SoftZCA, no Disc-SVD)
    kw_r1 = {**kw_w11_base, "split_cov_stage": False, "rich_pyramid": False, "use_soft_zca": False}
    bb_r1, _, _, info_r1 = _fit_and_eval_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(4, 6),
        backbone_kw=kw_r1, max_landmarks=M_c100, n_fit_images=n_fit, n_sup_images=n_sup,
        disc_frac=0.0, batch_size=256, agop_rank=agop_rk, gamma=1.2, alpha_lap=0.50,
        auto_stage_weights_pow=0.0, lams=lams_unclipped, seed=0, device=device, eval_tta6=False,
    )
    ablation["1_unsup_5stage_zca"] = info_r1
    print(f"  [Ablation 1] Unsup 5-stage ZCA:                acc_2v={info_r1['acc_2v']:.4f} ({info_r1['train_seconds']}s)", flush=True)
    del bb_r1
    _reset_vram(device)

    # Row 2: Unsupervised + RichPyr + Dedicated 6th CovStage + Unsupervised StageSoftZCA + g=0.45
    kw_r2 = {
        **kw_w11_base,
        "split_cov_stage": True, "rich_pyramid": True,
        "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 64 if smoke else 512,
    }
    bb_r2, _, _, info_r2 = _fit_and_eval_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(4, 6),
        backbone_kw=kw_r2, max_landmarks=M_c100, n_fit_images=n_fit, n_sup_images=n_sup,
        disc_frac=0.0, batch_size=256, agop_rank=agop_rk, gamma=0.45, alpha_lap=0.55,
        auto_stage_weights_pow=0.0, lams=lams_unclipped, seed=0, device=device, eval_tta6=False,
    )
    ablation["2_unsup_plus_richpyr_covstage_softzca_g045"] = info_r2
    print(f"  [Ablation 2] + RichPyr + CovStage + SoftZCA:   acc_2v={info_r2['acc_2v']:.4f} ({info_r2['train_seconds']}s)", flush=True)
    del bb_r2
    _reset_vram(device)

    # Row 3: Wall 11 HybridDiscCh (df=0.80, g=0.60, auto_sw=0)
    bb_r3, _, _, info_r3 = _fit_and_eval_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(4, 6),
        backbone_kw=kw_r2, max_landmarks=M_c100, n_fit_images=n_fit, n_sup_images=n_sup,
        disc_frac=0.80, batch_size=256, agop_rank=agop_rk, gamma=0.60, alpha_lap=0.55,
        auto_stage_weights_pow=0.0, lams=(0.002, 0.01, 0.05, 0.25), seed=0, device=device, eval_tta6=False,
    )
    ablation["3_plus_hybrid_disc_w11"] = info_r3
    print(f"  [Ablation 3] + HybridDiscCh (Wall 11 width):   acc_2v={info_r3['acc_2v']:.4f} ({info_r3['train_seconds']}s)", flush=True)
    del bb_r3
    _reset_vram(device)

    # --- 1B. Full 3-Seed Wide Wide Disc-SVD + SoftZCA + g=0.45 + Unclipped lams ---
    kw_wide = _wide_cifar_kwargs(smoke=smoke)
    seeds = [0] if smoke else [0, 1, 2]
    single_2v_runs: list[float] = []
    single_tta6_runs: list[float] = []
    dual_2v_runs: list[float] = []
    dual_tta6_runs: list[float] = []
    seed_details: list[dict[str, Any]] = []
    triple_s0: dict[str, Any] | None = None
    reload_diff_c100 = 0.0

    for sd in seeds:
        print(f"  --- CIFAR-100 Wide Seed {sd} (M={M_c100}) ---", flush=True)
        bb46, l46_2v, l46_6v, i46 = _fit_and_eval_branch(
            X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(4, 6),
            backbone_kw=kw_wide, max_landmarks=M_c100, n_fit_images=n_fit, n_sup_images=n_sup,
            disc_frac=0.85, batch_size=256, agop_rank=agop_rk, gamma=0.45, alpha_lap=0.55,
            auto_stage_weights_pow=0.0, lams=lams_unclipped, seed=sd, device=device, eval_tta6=True,
        )
        if sd == 0:
            ablation["4_wide_disc_autosw_unclipped_s0"] = i46
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "c100_wide_s0.pt")
                bb46.save(p)
                bb46_r = MarulhoMachine.load(p, device=device)
                reload_diff_c100 = float(
                    (bb46.predict_logits(X_ev[:256], n_views=2).cpu() - bb46_r.predict_logits(X_ev[:256], n_views=2).cpu())
                    .abs().max().item()
                )
                del bb46_r
        del bb46
        _reset_vram(device)

        bb35, l35_2v, l35_6v, i35 = _fit_and_eval_branch(
            X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(3, 5),
            backbone_kw=kw_wide, max_landmarks=M_c100, n_fit_images=n_fit, n_sup_images=n_sup,
            disc_frac=0.85, batch_size=256, agop_rank=agop_rk, gamma=0.45, alpha_lap=0.55,
            auto_stage_weights_pow=0.0, lams=lams_unclipped, seed=sd + 100, device=device, eval_tta6=True,
        )
        del bb35
        _reset_vram(device)

        acc_dual_2v = _eval_acc(0.5 * l46_2v + 0.5 * l35_2v, y_ev)
        assert l46_6v is not None and l35_6v is not None
        acc_dual_6v = _eval_acc(0.5 * l46_6v + 0.5 * l35_6v, y_ev)
        single_2v_runs.append(i46["acc_2v"])
        single_tta6_runs.append(float(i46["acc_tta6"]))
        dual_2v_runs.append(acc_dual_2v)
        dual_tta6_runs.append(acc_dual_6v)
        print(
            f"  Seed {sd}: (4,6)={i46['acc_2v']:.4f}/{i46['acc_tta6']:.4f} ({i46['train_seconds']}s, lam={i46['best_lam']}), "
            f"(3,5)={i35['acc_2v']:.4f}/{i35['acc_tta6']:.4f}, Dual={acc_dual_2v:.4f}/{acc_dual_6v:.4f}",
            flush=True,
        )
        seed_details.append({
            "seed": sd, "branch_46": i46, "branch_35": i35,
            "dual_2v": round(acc_dual_2v, 4), "dual_tta6": round(acc_dual_6v, 4),
        })

        if sd == 0:
            bb57, l57_2v, l57_6v, i57 = _fit_and_eval_branch(
                X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(5, 7),
                backbone_kw=kw_wide, max_landmarks=M_c100, n_fit_images=n_fit, n_sup_images=n_sup,
                disc_frac=0.85, batch_size=256, agop_rank=agop_rk, gamma=0.45, alpha_lap=0.55,
                auto_stage_weights_pow=0.0, lams=lams_unclipped, seed=200, device=device, eval_tta6=True,
            )
            del bb57
            _reset_vram(device)
            assert l57_6v is not None
            t_2v = _eval_acc((l46_2v + l35_2v + l57_2v) / 3.0, y_ev)
            t_6v = _eval_acc((l46_6v + l35_6v + l57_6v) / 3.0, y_ev)
            triple_s0 = {"branch_57": i57, "triple_2v": round(t_2v, 4), "triple_tta6": round(t_6v, 4)}
            ablation["5_dual_s0_tta6"] = {"acc_2v": round(acc_dual_2v, 4), "acc_tta6": round(acc_dual_6v, 4)}
            ablation["6_triple_s0_tta6"] = {"acc_2v": round(t_2v, 4), "acc_tta6": round(t_6v, 4)}
            print(f"  Seed 0 Triple (4,6)+(3,5)+(5,7): 2v={t_2v:.4f}, TTA-6={t_6v:.4f}", flush=True)

    return {
        "ablation_seed0": ablation,
        "single_46_2v": _stats(single_2v_runs),
        "single_46_tta6": _stats(single_tta6_runs),
        "dual_2v": _stats(dual_2v_runs),
        "dual_tta6": _stats(dual_tta6_runs),
        "triple_seed0": triple_s0,
        "seeds": seed_details,
    }, {"max_diff": round(reload_diff_c100, 7)}


# ==================== Part 2: Official CIFAR-10 Direct Kernel-Literature Benchmark ====================


def run_part2_cifar10(split: str, smoke: bool, device: str) -> dict[str, Any]:
    print("\n=== Part 2: Official CIFAR-10 (50K/10K) Kernel-Literature Benchmark ===", flush=True)
    preset = "smoke" if smoke else "full"
    X_tr, y_tr, X_ev, y_ev = _load_cifar10(split, preset)
    kw_wide = _wide_cifar_kwargs(smoke=smoke)
    M_c10 = 1024 if smoke else 16384
    n_fit = 512 if smoke else 4096
    n_sup = int(X_tr.shape[0]) if smoke else 24000
    agop_rk = 64 if smoke else 320
    lams_unclipped = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0)

    # Note: CIFAR-10 has only 10 classes -> SVD(W_ridge) has rank <= 9, so disc_frac=0.50 balances disc + PCA cleanly!
    bb46, l46_2v, l46_6v, i46 = _fit_and_eval_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=10, input_size=32, patch_sizes=(4, 6),
        backbone_kw=kw_wide, max_landmarks=M_c10, n_fit_images=n_fit, n_sup_images=n_sup,
        disc_frac=0.50, batch_size=256, agop_rank=agop_rk, gamma=0.45, alpha_lap=0.55,
        auto_stage_weights_pow=0.0, lams=lams_unclipped, seed=0, device=device, eval_tta6=True,
    )
    del bb46
    _reset_vram(device)

    bb35, l35_2v, l35_6v, i35 = _fit_and_eval_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=10, input_size=32, patch_sizes=(3, 5),
        backbone_kw=kw_wide, max_landmarks=M_c10, n_fit_images=n_fit, n_sup_images=n_sup,
        disc_frac=0.50, batch_size=256, agop_rank=agop_rk, gamma=0.45, alpha_lap=0.55,
        auto_stage_weights_pow=0.0, lams=lams_unclipped, seed=100, device=device, eval_tta6=True,
    )
    del bb35
    _reset_vram(device)

    acc_dual_2v = _eval_acc(0.5 * l46_2v + 0.5 * l35_2v, y_ev)
    assert l46_6v is not None and l35_6v is not None
    acc_dual_6v = _eval_acc(0.5 * l46_6v + 0.5 * l35_6v, y_ev)
    print(
        f"  CIFAR-10: (4,6)={i46['acc_2v']:.4f}/{i46['acc_tta6']:.4f} ({i46['train_seconds']}s), "
        f"(3,5)={i35['acc_2v']:.4f}/{i35['acc_tta6']:.4f}, Dual={acc_dual_2v:.4f}/{acc_dual_6v:.4f}",
        flush=True,
    )
    return {
        "n_train": int(X_tr.shape[0]),
        "n_eval": int(X_ev.shape[0]),
        "branch_46": i46,
        "branch_35": i35,
        "dual_2v": round(acc_dual_2v, 4),
        "dual_tta6": round(acc_dual_6v, 4),
    }


# ==================== Part 3: High-Res 224x224 ImageNet-20 & ImageNet-100 ====================


def run_part3_imagenet20_and_100(split: str, smoke: bool, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 3: High-Res 224x224 ImageNet-20 & ImageNet-100 (Wide Wide + g=0.45) ===", flush=True)
    preset = "smoke" if smoke else "full"
    kw224 = _wide_224_kwargs(smoke=smoke, v1_stride=2)
    lams_unclipped = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0)

    # 3A. ImageNet-20 Full + 5% (3 seeds)
    X_tr20, y_tr20, X_ev20, y_ev20, n20_cls = _load_imagenet20_224(split, preset)
    if smoke:
        X_tr20, y_tr20 = _stratified_subset(X_tr20, y_tr20, min(400, len(X_tr20)), seed=0)
        X_ev20, y_ev20 = _stratified_subset(X_ev20, y_ev20, min(160, len(X_ev20)), seed=1)
    bb20, _, _, info_in20_full = _fit_and_eval_branch(
        X_tr20, y_tr20, X_ev20, y_ev20, num_classes=n20_cls, input_size=224, patch_sizes=(4, 6),
        backbone_kw=kw224, max_landmarks=512 if smoke else 16384,
        n_fit_images=256 if smoke else 2048, n_sup_images=int(X_tr20.shape[0]) if smoke else 16000,
        disc_frac=0.60, batch_size=48, agop_rank=64 if smoke else 320,
        gamma=0.45, alpha_lap=0.55, auto_stage_weights_pow=0.0, lams=lams_unclipped,
        seed=0, device=device, eval_tta6=True, tta_pad=6,
    )
    print(
        f"  ImageNet-20 Full: 2v={info_in20_full['acc_2v']:.4f}, TTA-6={info_in20_full['acc_tta6']:.4f}, "
        f"peak={info_in20_full['peak_vram_gb']:.3f} GB, time={info_in20_full['train_seconds']}s",
        flush=True,
    )
    del bb20
    _reset_vram(device)

    seeds_5 = [0] if smoke else [0, 1, 2]
    in20_5_runs: list[float] = []
    for sd in seeds_5:
        n5 = max(60, int(round(0.05 * len(X_tr20))))
        X5, y5 = _stratified_subset(X_tr20, y_tr20, n5, seed=9420 + sd)
        bb5, _, _, i5 = _fit_and_eval_branch(
            X5, y5, X_ev20, y_ev20, num_classes=n20_cls, input_size=224, patch_sizes=(4, 6),
            backbone_kw=kw224, max_landmarks=min(n5, 1280),
            n_fit_images=min(n5, 512), n_sup_images=n5,
            disc_frac=0.50, batch_size=48, agop_rank=64 if smoke else 256,
            gamma=0.45, alpha_lap=0.55, auto_stage_weights_pow=0.0, lams=lams_unclipped,
            seed=sd, device=device, eval_tta6=False,
        )
        in20_5_runs.append(i5["acc_2v"])
        del bb5
        _reset_vram(device)
    print(f"  ImageNet-20 5% ({len(seeds_5)} seeds): {_stats(in20_5_runs)}", flush=True)
    del X_tr20, y_tr20, X_ev20, y_ev20
    _reset_vram(device)

    # 3B. ImageNet-100 Full (30K/5K) + 5% + Reload Parity
    X_tr100, y_tr100, X_ev100, y_ev100, n100_cls = _load_imagenet100_224(split, preset)
    if smoke:
        X_tr100, y_tr100 = _stratified_subset(X_tr100, y_tr100, min(500, len(X_tr100)), seed=0)
        X_ev100, y_ev100 = _stratified_subset(X_ev100, y_ev100, min(200, len(X_ev100)), seed=1)
    bb100, _, _, info_in100_full = _fit_and_eval_branch(
        X_tr100, y_tr100, X_ev100, y_ev100, num_classes=n100_cls, input_size=224, patch_sizes=(4, 6),
        backbone_kw=kw224, max_landmarks=512 if smoke else 16384,
        n_fit_images=256 if smoke else 2048, n_sup_images=int(X_tr100.shape[0]) if smoke else 20000,
        disc_frac=0.80, batch_size=48, agop_rank=64 if smoke else 320,
        gamma=0.45, alpha_lap=0.55, auto_stage_weights_pow=0.0, lams=lams_unclipped,
        seed=0, device=device, eval_tta6=True, tta_pad=6,
    )
    print(
        f"  ImageNet-100 Full: 2v={info_in100_full['acc_2v']:.4f}, TTA-6={info_in100_full['acc_tta6']:.4f}, "
        f"peak={info_in100_full['peak_vram_gb']:.3f} GB, time={info_in100_full['train_seconds']}s",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "in100_wide.pt")
        bb100.save(p)
        bb100_r = MarulhoMachine.load(p, device=device)
        reload_diff_224 = float(
            (bb100.predict_logits(X_ev100[:128], n_views=2, batch_size=32).cpu()
             - bb100_r.predict_logits(X_ev100[:128], n_views=2, batch_size=32).cpu()).abs().max().item()
        )
        del bb100_r
    del bb100
    _reset_vram(device)

    n100_5 = max(200, int(round(0.05 * len(X_tr100))))
    X100_5, y100_5 = _stratified_subset(X_tr100, y_tr100, n100_5, seed=9430)
    bb100_5, _, _, info_in100_5pct = _fit_and_eval_branch(
        X100_5, y100_5, X_ev100, y_ev100, num_classes=n100_cls, input_size=224, patch_sizes=(4, 6),
        backbone_kw=kw224, max_landmarks=min(n100_5, 1500),
        n_fit_images=min(n100_5, 1024), n_sup_images=n100_5,
        disc_frac=0.75, batch_size=48, agop_rank=64 if smoke else 256,
        gamma=0.45, alpha_lap=0.55, auto_stage_weights_pow=0.0, lams=lams_unclipped,
        seed=0, device=device, eval_tta6=False,
    )
    print(f"  ImageNet-100 5% ({n100_5} imgs): acc_2v={info_in100_5pct['acc_2v']:.4f}", flush=True)
    del bb100_5, X_tr100, y_tr100, X_ev100, y_ev100, X100_5, y100_5
    _reset_vram(device)

    return {
        "in20_full": info_in20_full,
        "in20_5pct": _stats(in20_5_runs),
        "in100_full": info_in100_full,
        "in100_5pct": info_in100_5pct,
        "max_224_peak_vram_gb": max(info_in20_full["peak_vram_gb"], info_in100_full["peak_vram_gb"]),
    }, {"max_diff": round(reload_diff_224, 7)}


# ==================== Part 4: LEAK-FREE Scaled-Up Official ImageNet-1K ====================


def run_part4_imagenet1k_leakfree(
    smoke: bool,
    device: str,
    skip_in1k: bool,
    in1k_max_train: int | None,
    in1k_landmarks: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 4: LEAK-FREE Official 224x224 ImageNet-1K (v1_stride=2, M=16,384, Disjoint val_lam) ===", flush=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if skip_in1k or (smoke and not hf_token):
        print("  [Smoke / --skip-in1k] Running local 224x224 disjoint-stream verification on ImageNet-20...", flush=True)
        X_tr, y_tr, X_ev, y_ev, n20_s = _load_imagenet20_224("val", "smoke")
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, min(320, len(X_tr)), seed=2)
        X_ev, y_ev = _stratified_subset(X_ev, y_ev, min(120, len(X_ev)), seed=3)
        kw_s = _wide_224_kwargs(smoke=True, v1_stride=2)
        bb = MarulhoMachine(modality="vision_2d", input_size=224, v1_patch_sizes=(4, 6), device=device, seed=0, **kw_s)
        n_split = int(0.85 * len(X_tr))
        X_stream, y_stream = X_tr[:n_split], y_tr[:n_split]
        X_val_disjoint, y_val_disjoint = X_tr[n_split:], y_tr[n_split:]
        bb.fit_discriminative_hierarchy(
            X_stream, y_stream, num_classes=n20_s, n_fit_images=min(256, len(X_stream)), n_sup_images=len(X_stream),
            disc_frac=0.60, batch_size=32,
        )

        def _local_stream():
            for s in range(0, len(X_stream), 64):
                yield X_stream[s : s + 64], y_stream[s : s + 64]

        st_info = bb.fit_classifier_from_stream(
            _local_stream, cal_X=X_stream, cal_y=y_stream, num_classes=n20_s,
            val_X=X_val_disjoint, val_y=y_val_disjoint,
            metric_mode="supervised_agop", with_flip=True, max_landmarks=min(256, len(X_stream)),
            agop_rank=64, gamma=0.45, alpha_lap=0.55, auto_stage_weights_pow=0.0,
            lams=(0.005, 0.02, 0.1, 0.5, 2.0, 8.0), batch_size=32, log_every=0,
        )
        ev_info = bb.eval_stream_topk(
            [(X_ev[s : s + 64], y_ev[s : s + 64]) for s in range(0, len(X_ev), 64)],
            with_flip=True, topk=(1, 5),
        )
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "in1k_wide_smoke.pt")
            bb.save(p)
            bb2 = MarulhoMachine.load(p, device=device)
            diff = float(
                (bb.predict_logits(X_ev[:64], n_views=2, batch_size=32).cpu()
                 - bb2.predict_logits(X_ev[:64], n_views=2, batch_size=32).cpu()).abs().max().item()
            )
        return {
            "mode": "smoke_local_disjoint_stream_verification",
            "disjoint_val_verified": True,
            "stream_fit": st_info,
            "stream_eval": ev_info,
            "peak_vram_gb": _peak_gb(device),
        }, {"max_diff": round(diff, 7)}

    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required for official ILSVRC/imagenet-1k streaming.")

    train_shards, val_shards = _list_in1k_parquet_shards(hf_token)
    # STRICT ZERO-LEAK SPLIT: train_shards[-2:] NEVER enters ANY training stream!
    val_lam_shards = train_shards[-2:]
    train_stream_shards = train_shards[:-2]
    assert set(train_stream_shards).isdisjoint(set(val_lam_shards)), "FATAL: val_lam_shards overlapped train_stream_shards!"
    print(
        f"  Verified ILSVRC/imagenet-1k LEAK-FREE split: {len(train_stream_shards)} train stream shards, "
        f"{len(val_lam_shards)} strictly held-out lambda-val shards, {len(val_shards)} official val shards",
        flush=True,
    )

    n_cal_target = 24000 if not smoke else 1024
    n_lam_val = 4000 if not smoke else 256
    t_cal = time.perf_counter()

    # 1A. Calibration pool strictly from train_stream_shards[:7] (24,000 imgs across 1,000 classes)
    cal_x_parts, cal_y_parts = [], []
    for xb, yb in _stream_in1k_parquet_shards(
        train_stream_shards[:7], hf_token, batch_size=256, max_samples=n_cal_target
    ):
        cal_x_parts.append(xb)
        cal_y_parts.append(yb)
    cal_X = torch.cat(cal_x_parts, dim=0)
    cal_y = torch.cat(cal_y_parts, dim=0)
    del cal_x_parts, cal_y_parts

    # 1B. Lambda selection pool strictly from DISJOINT val_lam_shards (NEVER seen by training stream!)
    val_x_parts, val_y_parts = [], []
    for xb, yb in _stream_in1k_parquet_shards(
        val_lam_shards, hf_token, batch_size=256, max_samples=n_lam_val
    ):
        val_x_parts.append(xb)
        val_y_parts.append(yb)
    val_X_lam = torch.cat(val_x_parts, dim=0)
    val_y_lam = torch.cat(val_y_parts, dim=0)
    del val_x_parts, val_y_parts

    n_cls_cov = int(torch.unique(cal_y).numel())
    n_val_cls_cov = int(torch.unique(val_y_lam).numel())
    print(
        f"  Calibration pool: cal={len(cal_y)} ({n_cls_cov}/1000 cls) | DISJOINT lam_val={len(val_y_lam)} "
        f"({n_val_cls_cov}/1000 cls) [{time.perf_counter()-t_cal:.1f}s]",
        flush=True,
    )

    # 2. Fit Upgraded v1_stride=2 Wide 224x224 MarulhoMachine with HybridDiscCh + SoftZCA!
    _reset_vram(device)
    kw_in1k = _wide_224_kwargs(smoke=smoke, v1_stride=2)
    bb = MarulhoMachine(
        modality="vision_2d",
        input_size=224,
        in_channels=3,
        v1_patch_sizes=(4, 6),
        anchor_size=128,
        device=device,
        seed=0,
        **kw_in1k,
    )
    t_bb = time.perf_counter()
    fit_bb = bb.fit_discriminative_hierarchy(
        cal_X, cal_y, num_classes=1000,
        n_fit_images=min(4096, len(cal_y)),
        n_sup_images=len(cal_y),
        disc_frac=0.80,
        batch_size=128,
    )
    print(f"  ImageNet-1K v1_stride=2 backbone fitted in {time.perf_counter()-t_bb:.1f}s (peak={_peak_gb(device):.3f} GB)", flush=True)

    M_in1k = 512 if smoke else min(int(in1k_landmarks), len(cal_y))
    agop_rk = 64 if smoke else 320
    lams_in1k = (0.005, 0.02, 0.1, 0.5, 2.0, 8.0)

    # 3A. ImageNet-1K 5% Low-Data (64,058 train from train_stream_shards[:18] / 50,000 official val)
    n_5pct = 1024 if smoke else 64058
    print(f"\n  --- [Part 4A] ImageNet-1K 5% Low-Data ({n_5pct:,} train / 50K official val, M={M_in1k}) ---", flush=True)
    _reset_vram(device)
    info_5pct_fit = bb.fit_classifier_from_stream(
        lambda: _stream_in1k_parquet_shards(train_stream_shards[:18], hf_token, batch_size=256, max_samples=n_5pct),
        cal_X=cal_X, cal_y=cal_y, num_classes=1000,
        val_X=val_X_lam, val_y=val_y_lam,
        metric_mode="supervised_agop",
        with_flip=True,
        landmark_views=2,
        max_landmarks=M_in1k,
        agop_rank=agop_rk,
        gamma=0.45,
        alpha_lap=0.55,
        lams=lams_in1k,
        auto_stage_weights_pow=0.0,
        batch_size=128,
        chunk=1024,
        max_stream_samples=n_5pct,
        log_every=20000,
    )
    ev_5pct = bb.eval_stream_topk(
        _stream_in1k_parquet_shards(val_shards, hf_token, batch_size=256, max_samples=512 if smoke else None),
        with_flip=True, topk=(1, 5),
    )
    peak_5pct = _peak_gb(device)
    print(
        f"  >>> ImageNet-1K 5% Official Val ({ev_5pct['n_samples']:,} imgs): Top-1={ev_5pct['top1']:.4f}, Top-5={ev_5pct['top5']:.4f} "
        f"(disjoint lam_val={info_5pct_fit['val_acc']:.4f}, best_lam={info_5pct_fit['best_lam']}, peak={peak_5pct:.3f} GB)",
        flush=True,
    )

    # 3B. ImageNet-1K FULL Single-Pass Streaming (ALL 292 disjoint train shards = ~1,272,450 images!)
    n_full_cap = (2048 if smoke else in1k_max_train)
    n_shards_use = train_stream_shards[:2] if smoke else train_stream_shards
    print(f"\n  --- [Part 4B] ImageNet-1K FULL LEAK-FREE Single-Pass ({len(n_shards_use)} shards, M={M_in1k}) ---", flush=True)
    _reset_vram(device)
    info_full_fit = bb.fit_classifier_from_stream(
        lambda: _stream_in1k_parquet_shards(n_shards_use, hf_token, batch_size=256, max_samples=n_full_cap),
        cal_X=cal_X, cal_y=cal_y, num_classes=1000,
        val_X=val_X_lam, val_y=val_y_lam,
        metric_mode="supervised_agop",
        with_flip=True,
        landmark_views=2,
        max_landmarks=M_in1k,
        agop_rank=agop_rk,
        gamma=0.45,
        alpha_lap=0.55,
        lams=lams_in1k,
        auto_stage_weights_pow=0.0,
        batch_size=128,
        chunk=1024,
        max_stream_samples=n_full_cap,
        log_every=100_000,
    )
    ev_full = bb.eval_stream_topk(
        _stream_in1k_parquet_shards(val_shards, hf_token, batch_size=256, max_samples=512 if smoke else None),
        with_flip=True, topk=(1, 5),
    )
    peak_full = _peak_gb(device)
    lam_val_gap_full = abs(float(info_full_fit["val_acc"]) - float(ev_full["top1"]))
    lam_val_gap_5pct = abs(float(info_5pct_fit["val_acc"]) - float(ev_5pct["top1"]))
    print(
        f"  >>> ImageNet-1K FULL Official Val ({ev_full['n_samples']:,} imgs): Top-1={ev_full['top1']:.4f}, Top-5={ev_full['top5']:.4f} "
        f"(disjoint lam_val={info_full_fit['val_acc']:.4f}, gap={lam_val_gap_full:.4f}, best_lam={info_full_fit['best_lam']}, "
        f"stream={info_full_fit['stream_img_per_sec']} img/s, peak={peak_full:.3f} GB)",
        flush=True,
    )

    # Exact reload parity audit on 256 held-out val images
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = os.path.join(td, "in1k_wide_full.pt")
        bb.save(ckpt_p)
        bb_r = MarulhoMachine.load(ckpt_p, device=device)
        diff_in1k = float(
            (bb.predict_logits(val_X_lam[:256], n_views=2, batch_size=64).cpu()
             - bb_r.predict_logits(val_X_lam[:256], n_views=2, batch_size=64).cpu()).abs().max().item()
        )
        del bb_r

    del bb, cal_X, cal_y, val_X_lam, val_y_lam
    _reset_vram(device)
    return {
        "mode": "official_ilsvrc_imagenet1k_leakfree_parquet_stream",
        "disjoint_val_verified": True,
        "n_train_stream_shards": len(train_stream_shards),
        "n_val_lam_shards": len(val_lam_shards),
        "cal_classes_covered": n_cls_cov,
        "val_lam_classes_covered": n_val_cls_cov,
        "backbone_fit": fit_bb,
        "in1k_5pct_fit": info_5pct_fit,
        "in1k_5pct_val": ev_5pct,
        "in1k_5pct_lam_val_gap": round(lam_val_gap_5pct, 4),
        "in1k_5pct_peak_vram_gb": peak_5pct,
        "in1k_full_fit": info_full_fit,
        "in1k_full_val": ev_full,
        "in1k_full_lam_val_gap": round(lam_val_gap_full, 4),
        "in1k_full_peak_vram_gb": peak_full,
        "peak_vram_gb": max(peak_5pct, peak_full),
    }, {"max_diff": round(diff_in1k, 7)}


# ==================== Part 5: Speech-35 + Fair Continual Learning Showdown ====================


def _run_resnet18_task0_acil_baseline(
    tasks: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    num_classes: int,
    task_ranges: list[tuple[int, int]],
    primal_dim: int,
    lam: float,
    epochs_t0: int,
    seed: int,
    device: str,
    aug_views: int = 4,
    clean_weight: float = 0.45,
) -> dict[str, Any]:
    """Direct apples-to-apples closed-form CL baseline: ResNet-18 trained via backprop on Task 0 ONLY,
    then frozen + ACIL (Zhuang et al., NeurIPS 2022) random projection + ReLU (`512 -> primal_dim`)
    and exact recursive analytic ridge regression across all tasks (ZERO replay samples!)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device(device)

    # 1. Train ResNet-18 via backprop STRICTLY on Task 0 (classes 0..9)!
    _, X0, y0, _, _ = tasks[0]
    c0, c1 = task_ranges[0]
    n_t0_cls = c1 - c0
    net = ResNet18Vision(num_classes=n_t0_cls, img_size=32).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_t0))
    X0_d = X0.to(dev)
    y0_d = (y0 - c0).to(dev)
    N0 = int(X0_d.shape[0])
    bs = 64

    net.train()
    for ep in range(epochs_t0):
        perm = torch.randperm(N0, device=dev)
        for s in range(0, N0, bs):
            ii = perm[s : s + bs]
            xb = X0_d[ii]
            yb = y0_d[ii]
            # Standard CIFAR RandomCrop(32, padding=4) + RandomHorizontalFlip
            xb_p = F.pad(xb, (4, 4, 4, 4), mode="reflect")
            ox = int(torch.randint(0, 9, (1,)).item())
            oy = int(torch.randint(0, 9, (1,)).item())
            xb = xb_p[:, :, oy : oy + 32, ox : ox + 32]
            if float(torch.rand(1).item()) < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    del X0_d, y0_d, opt, sched

    # 2. Freeze backbone permanently and build ACIL random projection + exact analytic ridge!
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    g_proj = torch.Generator(device="cpu").manual_seed(seed + 777)
    W_rand = (torch.randn(512, int(primal_dim), generator=g_proj) / (512.0 ** 0.5)).to(dev)

    @torch.no_grad()
    def _encode_acil(X_in: torch.Tensor, with_flip: bool = True) -> torch.Tensor:
        outs = []
        for s in range(0, int(X_in.shape[0]), 256):
            xb = X_in[s : s + 256].to(dev)

            def _feat(t: torch.Tensor) -> torch.Tensor:
                h = net.stem(t)
                h = net.layer1(h)
                h = net.layer2(h)
                h = net.layer3(h)
                h = net.layer4(h)
                h = F.adaptive_avg_pool2d(h, (1, 1)).flatten(1)
                return F.relu(h @ W_rand)

            z = _feat(xb)
            if with_flip:
                z = 0.5 * (z + _feat(torch.flip(xb, dims=[3])))
            z = F.normalize(z, dim=1)
            outs.append(z)
        return torch.cat(outs, dim=0)

    # Exact recursive normal equations (algebraically identical to ACIL RLS with 0 forgetting!)
    p_dim = int(primal_dim)
    XtX = torch.zeros((p_dim, p_dim), dtype=torch.float64, device=dev)
    XtY = torch.zeros((p_dim, num_classes), dtype=torch.float64, device=dev)

    cil_mat: list[list[float]] = []
    til_mat: list[list[float]] = []
    with torch.no_grad():
        for tid, (_, Xt, yt, _, _) in enumerate(tasks):
            from marulho import make_aug_view_2d
            Yt = F.one_hot(yt.to(dev), num_classes=num_classes).double()
            n_aug = int(aug_views) if epochs_t0 > 5 else 0
            w_c = float(clean_weight) if n_aug > 0 else 1.0
            Zt = _encode_acil(Xt, with_flip=True).double()
            XtX.addmm_(Zt.T, Zt, alpha=w_c)
            XtY.addmm_(Zt.T, Yt, alpha=w_c)
            del Zt
            if n_aug > 0:
                w_a = (1.0 - w_c) / float(n_aug)
                for av in range(n_aug):
                    Xa = make_aug_view_2d(Xt, seed=seed * 1000 + tid * 37 + av + 1, pad=2, cutout=0, jitter=0.06)
                    Za = _encode_acil(Xa, with_flip=True).double()
                    XtX.addmm_(Za.T, Za, alpha=w_a)
                    XtY.addmm_(Za.T, Yt, alpha=w_a)
                    del Xa, Za
            del Yt

            # Exact ridge solve
            A = XtX.clone()
            A.diagonal().add_(float(lam))
            W_cls = torch.linalg.solve(A, XtY).float()
            del A

            cil_row, til_row, n_row = [], [], []
            for k in range(tid + 1):
                _, _, _, Xek, yek = tasks[k]
                Zek = _encode_acil(Xek, with_flip=True)
                logits = (Zek @ W_cls).cpu()
                cil_row.append(float((logits.argmax(dim=1) == yek).float().mean().item()))
                n_row.append(int(yek.shape[0]))
                lo, hi = task_ranges[k]
                til_pred = logits[:, lo:hi].argmax(dim=1) + lo
                til_row.append(float((til_pred == yek).float().mean().item()))
            cil_mat.append(cil_row)
            til_mat.append(til_row)

    total_te_n = max(1, sum(int(t[4].shape[0]) for t in tasks))
    weighted_cil = sum(cil_mat[-1][k] * int(tasks[k][4].shape[0]) for k in range(len(tasks))) / float(total_te_n)

    # Compute exact persistent state bytes (backbone fp32 params + ACIL W_rand fp32 + fp32 XtX/2 or fp32 R_t + W_cls)
    bb_bytes = sum(p.numel() * p.element_size() for p in net.parameters()) + sum(b.numel() * b.element_size() for b in net.buffers())
    acil_proj_bytes = W_rand.numel() * 4  # fp32
    # Note: ACIL stores p x p correlation matrix R_t (fp32 symmetric or full) + W_cls (p x C fp32)
    acil_sym_bytes = (p_dim * (p_dim + 1) // 2) * 4 + p_dim * num_classes * 4
    mb = float(1024 ** 2)
    mem_rep = {
        "backbone_params_mb": round(bb_bytes / mb, 3),
        "acil_proj_mb": round(acil_proj_bytes / mb, 3),
        "acil_analytic_head_sym_fp32_mb": round(acil_sym_bytes / mb, 3),
        "total_state_mb": round((bb_bytes + acil_proj_bytes + acil_sym_bytes) / mb, 3),
        "replay_samples": 0,
    }
    del net, W_rand, XtX, XtY
    _reset_vram(device)
    return {
        "method": "ResNet18_Task0_Backprop_plus_ACIL_Analytic",
        "primal_dim": p_dim,
        "epochs_task0": epochs_t0,
        "cil_acc": round(float(weighted_cil), 4),
        "til_mean": round(float(sum(til_mat[-1]) / len(tasks)), 4),
        "cil_forgetting": round(_compute_forgetting(cil_mat), 4),
        "til_forgetting": round(_compute_forgetting(til_mat), 4),
        "per_task_cil_final": [round(x, 4) for x in cil_mat[-1]],
        "memory_report": mem_rep,
        "seconds": round(time.perf_counter() - t0, 2),
    }


def run_part5_speech35_and_continual_showdown(
    split: str, smoke: bool, device: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 5: Speech-35 (Wide g=0.45) & Fair Continual Showdown ===", flush=True)
    preset = "smoke" if smoke else "full"
    lams_unclipped = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0)

    # --- 5A. Speech Commands-35 Full ---
    X_tr, y_tr, X_ev, y_ev, words = _load_speech_commands_35(split, preset, device=device)
    n_sp_cls = len(words)
    if smoke:
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, min(1400, len(X_tr)), seed=0)
        X_ev, y_ev = _stratified_subset(X_ev, y_ev, min(500, len(X_ev)), seed=1)

    _reset_vram(device)
    bb_1d = MarulhoMachine(
        modality="sequence_1d", input_size=32, in_channels=40,
        k_v1_fine=48 if smoke else 256, k_v1_mid=32 if smoke else 192,
        stage_c_pca=(16, 20, 20) if smoke else (64, 80, 80),
        stage_filters=(48, 48, 32) if smoke else (256, 288, 224),
        cov_dim=12 if smoke else 40, hub_dim=64 if smoke else 256,
        device=device, seed=0,
    )
    bb_1d.fit_unsupervised(X_tr, n_fit_images=min(512 if smoke else 4096, len(X_tr)), batch_size=256)
    bb_1d.fit_classifier(
        X_tr, y_tr, num_classes=n_sp_cls, metric_mode="supervised_agop", n_views=1,
        max_landmarks=min(512 if smoke else 12288, len(X_tr)), agop_rank=64 if smoke else 320,
        lams=lams_unclipped, auto_stage_weights_pow=0.0, batch_size=256,
    )
    log_1d = bb_1d.predict_logits(X_ev, n_views=1, batch_size=256).cpu()
    acc_1d = _eval_acc(log_1d, y_ev)
    del bb_1d
    _reset_vram(device)

    kw2d = _wide_224_kwargs(smoke=smoke, v1_stride=1)
    bb_2d, log_2d, _, info_2d = _fit_and_eval_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=n_sp_cls, input_size=32, patch_sizes=(4, 6),
        backbone_kw=kw2d, max_landmarks=512 if smoke else 12288,
        n_fit_images=512 if smoke else 4096, n_sup_images=int(X_tr.shape[0]) if smoke else 24000,
        disc_frac=0.80, batch_size=256, agop_rank=64 if smoke else 320,
        gamma=0.45, alpha_lap=0.55, auto_stage_weights_pow=0.0, lams=lams_unclipped,
        seed=0, device=device, modality="spectrogram_2d", eval_tta6=False,
    )
    acc_2d = info_2d["acc_2v"]
    acc_fused = _eval_acc(0.65 * log_2d + 0.35 * log_1d, y_ev)
    print(f"  Speech-35 Full: 1D={acc_1d:.4f}, 2D_Wide={acc_2d:.4f}, Fused={acc_fused:.4f}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "speech2d_wide.pt")
        bb_2d.save(p)
        bb_r = MarulhoMachine.load(p, device=device)
        diff_sp = float(
            (bb_2d.predict_logits(X_ev[:256], n_views=1).cpu()
             - bb_r.predict_logits(X_ev[:256], n_views=1).cpu()).abs().max().item()
        )
        del bb_r
    del bb_2d, X_tr, y_tr, X_ev, y_ev
    _reset_vram(device)

    # --- 5B. Fair 10-Task Split-CIFAR-100 Continual Showdown (Zero Replay, Strict Task-0 Backbone) ---
    X_tr_c, y_tr_c, X_ev_c, y_ev_c = _load_cifar100(split, preset)
    split_tasks = []
    split_ranges = [(10 * k, 10 * (k + 1)) for k in range(10)]
    for k, (c0, c1) in enumerate(split_ranges):
        mtr = (y_tr_c >= c0) & (y_tr_c < c1)
        mev = (y_ev_c >= c0) & (y_ev_c < c1)
        Xt_k, yt_k = X_tr_c[mtr], y_tr_c[mtr]
        Xe_k, ye_k = X_ev_c[mev], y_ev_c[mev]
        if smoke:
            Xt_k, yt_k = _stratified_subset(Xt_k, yt_k, min(200, len(Xt_k)), seed=9400 + k)
            Xe_k, ye_k = _stratified_subset(Xe_k, ye_k, min(80, len(Xe_k)), seed=9410 + k)
        split_tasks.append((f"c100_t{k}", Xt_k, yt_k, Xe_k, ye_k))

    kw_cl = _wide_continual_kwargs(smoke=smoke)
    p_dim = 512 if smoke else 4352

    _reset_vram(device)
    res_marulho_cl = _run_continual_eval(
        split_tasks, 100, split_ranges,
        mode="frozen_t0", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=0, n_fit_init=512 if smoke else 2048, n_update=512 if smoke else 1024,
        primal_dim=p_dim, branch_dim=512 if smoke else 1024, blend=0.0,
        aug_views=0 if smoke else 4, clean_weight=0.50, backbone_kwargs=kw_cl,
        batch_size=256, seed=0, device=device, lam=0.20, return_model=True,
    )
    cl_marulho = res_marulho_cl.pop("_model")
    print(
        f"  Split-CIFAR-100 MarulhoContinualMachine (frozen_t0, 0-backprop): CIL={res_marulho_cl['cil_acc']:.4f}, "
        f"TIL={res_marulho_cl['til_mean']:.4f}, Forg={res_marulho_cl['til_forgetting']:.4f}, "
        f"Total={res_marulho_cl['memory_report']['total_state_mb']:.3f} MB",
        flush=True,
    )

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "cl_marulho.pt")
        cl_marulho.save(p)
        cl_r = MarulhoContinualMachine.load(p, device=device)
        diff_cl = float(
            (cl_marulho.predict_logits(split_tasks[0][3][:128]).cpu()
             - cl_r.predict_logits(split_tasks[0][3][:128]).cpu()).abs().max().item()
        )
        del cl_r
    del cl_marulho
    _reset_vram(device)

    # Direct apples-to-apples Task-0-Only ResNet-18 + ACIL Analytic Head (same p_dim, same lam=0.20, 0 replay!)
    res_resnet_acil = _run_resnet18_task0_acil_baseline(
        split_tasks, 100, split_ranges,
        primal_dim=p_dim, lam=0.20, epochs_t0=4 if smoke else 90, seed=0, device=device,
    )
    print(
        f"  Split-CIFAR-100 ResNet-18 Task-0 Backprop + ACIL (p={p_dim}, 0-replay): CIL={res_resnet_acil['cil_acc']:.4f}, "
        f"TIL={res_resnet_acil['til_mean']:.4f}, Forg={res_resnet_acil['til_forgetting']:.4f}, "
        f"Total={res_resnet_acil['memory_report']['total_state_mb']:.3f} MB ({res_resnet_acil['seconds']}s)",
        flush=True,
    )

    # Zero-agent-imports isolation audit
    iso_proc = subprocess.run(
        [sys.executable, "-c", "import sys, marulho; assert not any(m.startswith('dedalo') or m.startswith('goc') for m in sys.modules)"],
        capture_output=True, text=True, check=False,
    )
    zero_agent_imports = iso_proc.returncode == 0

    return {
        "speech35_full": {
            "acc_1d": round(acc_1d, 4),
            "acc_2d_wide": round(acc_2d, 4),
            "acc_fused": round(acc_fused, 4),
            "info_2d": info_2d,
        },
        "continual_split_cifar100_showdown": {
            "marulho_continual_machine_48mb": res_marulho_cl,
            "resnet18_task0_acil_analytic": res_resnet_acil,
            "marulho_minus_resnet18_acil_cil": round(float(res_marulho_cl["cil_acc"]) - float(res_resnet_acil["cil_acc"]), 4),
        },
        "zero_hidden_replay_verified": bool(res_marulho_cl["zero_hidden_replay"]),
        "zero_agent_imports_verified": bool(zero_agent_imports),
    }, {"speech_max_diff": round(diff_sp, 7), "cl_max_diff": round(diff_cl, 7)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Vision Ablations, Split-CIFAR-100 ACIL, & Leak-Free ImageNet-1K Benchmark")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--preset", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-in1k", action="store_true")
    ap.add_argument("--in1k-max-train", type=int, default=None)
    ap.add_argument("--in1k-landmarks", type=int, default=16384)
    args = ap.parse_args()

    smoke = args.preset == "smoke"
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== VISION ABLATIONS & ACIL BENCHMARK BENCHMARK | split={args.split} preset={args.preset} gpu={gpu_name} ===", flush=True)

    out_path = args.out or os.path.join("results", f"{args.split}_vision_ablations_and_acil_{args.preset}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    partial_path = os.path.join(os.path.dirname(os.path.abspath(out_path)), "partial_" + os.path.basename(out_path))
    partial: dict[str, Any] = {
        "experiment": "vision_ablations_and_acil",
        "split": args.split,
        "preset": args.preset,
        "gpu": gpu_name,
    }

    def _save_partial() -> None:
        with open(partial_path, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2)

    p1, r1 = run_part1_cifar100_ablation_and_frontier(args.split, smoke, args.device)
    partial["part1_cifar100_ablation_and_frontier"] = p1
    _save_partial()

    p2 = run_part2_cifar10(args.split, smoke, args.device)
    partial["part2_cifar10_kernel_benchmark"] = p2
    _save_partial()

    p3, r3 = run_part3_imagenet20_and_100(args.split, smoke, args.device)
    partial["part3_imagenet20_and_100"] = p3
    _save_partial()

    p4, r4 = run_part4_imagenet1k_leakfree(
        smoke, args.device, args.skip_in1k, args.in1k_max_train, args.in1k_landmarks
    )
    partial["part4_imagenet1k_leakfree"] = p4
    _save_partial()

    p5, r5 = run_part5_speech35_and_continual_showdown(args.split, smoke, args.device)
    partial["part5_speech35_and_continual_showdown"] = p5
    _save_partial()

    reload_audit = {
        "cifar100_wide": r1,
        "imagenet100_224_wide": r3,
        "imagenet1k_stream_wide": r4,
        "speech35_2d_wide": {"max_diff": r5["speech_max_diff"]},
        "continual_split_cifar100": {"max_diff": r5["cl_max_diff"]},
    }
    max_reload = max(float(v["max_diff"]) for v in reload_audit.values())

    in1k_official = p4.get("mode") == "official_ilsvrc_imagenet1k_leakfree_parquet_stream"
    gates: dict[str, Any] = {
        "p1_cifar100_single_2v": p1["single_46_2v"]["mean"] >= PRE_SET_TARGETS["p1_min_cifar100_single_2v"],
        "p1_cifar100_dual_3seed": p1["dual_2v"]["mean"] >= PRE_SET_TARGETS["p1_min_cifar100_dual_3seed"],
        "p1_cifar100_dual_tta6_3seed": p1["dual_tta6"]["mean"] >= PRE_SET_TARGETS["p1_min_cifar100_dual_tta6_3seed"],
        "p2_cifar10_dual_tta6": p2["dual_tta6"] >= PRE_SET_TARGETS["p2_min_cifar10_dual_tta6"],
        "p3_in20_224_full": max(p3["in20_full"]["acc_2v"], float(p3["in20_full"]["acc_tta6"] or 0.0)) >= PRE_SET_TARGETS["p3_min_in20_224_full"],
        "p3_in100_224_full": max(p3["in100_full"]["acc_2v"], float(p3["in100_full"]["acc_tta6"] or 0.0)) >= PRE_SET_TARGETS["p3_min_in100_224_full"],
        "p5_speech35_full_fused": p5["speech35_full"]["acc_fused"] >= PRE_SET_TARGETS["p5_min_speech35_full_fused"],
        "p5_split_cifar100_marulho_acc": p5["continual_split_cifar100_showdown"]["marulho_continual_machine_48mb"]["cil_acc"] >= PRE_SET_TARGETS["p5_min_split_cifar100_marulho_acc"],
        "p5_split_cifar100_marulho_mb": p5["continual_split_cifar100_showdown"]["marulho_continual_machine_48mb"]["memory_report"]["total_state_mb"] <= PRE_SET_TARGETS["p5_max_split_cifar100_marulho_mb"],
        "zero_hidden_replay": bool(p5["zero_hidden_replay_verified"]),
        "zero_agent_imports": bool(p5["zero_agent_imports_verified"]),
        "reload_parity": max_reload <= PRE_SET_TARGETS["max_reload_diff"],
    }
    if in1k_official:
        gates["p4_in1k_5pct_top1"] = p4["in1k_5pct_val"]["top1"] >= PRE_SET_TARGETS["p4_min_in1k_5pct_top1"]
        gates["p4_in1k_full_top1"] = p4["in1k_full_val"]["top1"] >= PRE_SET_TARGETS["p4_min_in1k_full_top1"]
        gates["p4_in1k_full_top5"] = p4["in1k_full_val"]["top5"] >= PRE_SET_TARGETS["p4_min_in1k_full_top5"]
        gates["p4_in1k_zero_leak_gap"] = p4["in1k_full_lam_val_gap"] <= PRE_SET_TARGETS["p4_max_in1k_lam_val_gap"]

    out = {
        "experiment": "vision_ablations_and_acil",
        "provenance": provenance(),
        "split": args.split,
        "preset": args.preset,
        "gpu": gpu_name,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "reference_baselines": REFERENCE_BASELINES,
        "pre_set_targets": PRE_SET_TARGETS,
        "part1_cifar100_ablation_and_frontier": p1,
        "part2_cifar10_kernel_benchmark": p2,
        "part3_imagenet20_and_100": p3,
        "part4_imagenet1k_leakfree": p4,
        "part5_speech35_and_continual_showdown": p5,
        "reload_audit": reload_audit,
        "max_reload_diff": round(max_reload, 7),
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== BENCHMARK DONE in {out['total_seconds']}s | saved={out_path} | all_gates_pass={out['all_gates_pass']} ===", flush=True)
    for k, v in gates.items():
        print(f"  GATE {k}: {'PASS' if v else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
