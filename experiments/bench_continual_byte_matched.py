"""Byte-Matched Continual Learning (48 MB / 65 MB), 5% Low-Data Vision/Audio, & Reload Audits.

Strictly zero backpropagation, zero LLMs, zero pretrained weights, zero task templates,
with zero labeled replay samples across all continual paths:

  Part 1 (CIFAR-100 50K/10K — Wide Augmented-View Gram Streaming Frontier):
    - Uses full Wall 9 Wide ZCA architecture (`384/256/(80,96,96,96)/(320,384,384,256), cov_dim=48`).
    - 1A Seed-0 Controlled Ablation (shared backbone & shared AGOP metric):
      `(4,6)` Clean (aug_views=0, M=16,384) -> `(4,6)` Aug-Gram (aug_views=4, cw=0.35, pad=2, jitter=0.06)
      -> Dual `(4,6)+(3,5)` Aug -> Triple `(4,6)+(3,5)+(2,4)` Aug (all evaluated with clean tta2).
    - 1B 3-Seed Multi-Scale Frontier (`(4,6)`, Dual `(4,6)+(3,5)`, Triple `(4,6)+(3,5)+(2,4)` at M=16,384).
  Part 2 (High-Res 224x224 Wide ImageNet-20 & ImageNet-100 <= 3.00 GB Peak VRAM Audit):
    - Full Wall 9 Wide 224 architecture (`256/192/(64,80,80,80)/(256,288,288,224), cov_dim=40`) with
      batched fp16 landmarks + 10K-row high-D AGOP cap + in-place fp64 Gram/Cholesky + single-buffer
      aug Gram streaming (`aug_views=4, cw=0.40, pad=8, M=8,192`) across ImageNet-20 & ImageNet-100.
  Part 3 (Speech Commands-35 — Wide 2D SpecAugment Gram Streaming & < 55 MB Compact Continual Audio):
    - Full Speech-35 (`input_size=32`): `sequence_1d (in_channels=40)` + Wide `spectrogram_2d` Clean
      + SpecAug (`aug_views=4, cw=0.50`, shared backbone & AGOP metric) + Fused `2D(SpecAug)+1D`,
      plus 3-seed `5%` low-data audio and 7-Task Wide Compact Continual Audio (`<= 55.0 MB`).
  Part 4 (Strictly Byte-Matched Zero-Replay Wide Continual Vision):
    - Full Wall 9 Wide continual backbone (`256/192/(64,64,64,64)/(224,256,256,192), cov_dim=40, hub_dim=128`)
      with `compact_memory=True` (seed-regenerated `stage_proj_spec`, pruned fp16 trunk/branches/hub_proj,
      packed upper-triangle `G_triu`) + online aug Gram streaming (`aug_views=4, cw=0.50`).
    - 4A 10-Task Split-CIFAR-100 strictly under `DER++-512` (49.0 MB) & `DER++-2000` (67.1 MB).
    - 4B 3-Seed 4-Domain Cross-Domain strictly under `DER++-512` (48.8 MB).
  Part 5 (Exact Reload Parity <= 1e-4 & Zero-Hidden-Replay Audit across all Wall 10 modules).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments._datasets import (  # noqa: E402
    _compute_forgetting,
    _load_cifar100,
    _load_fashion_mnist_rgb,
    _load_imagenet20_224,
    _load_imagenet100_224,
    _load_speech_commands_35,
    _load_svhn,
    _load_tiny_imagenet,
    _stats,
    _stratified_subset,
)
from marulho import MarulhoContinualMachine, MarulhoMachine, provenance  # noqa: E402

REFERENCE_BASELINES: dict[str, Any] = {
    "prior_l4_baseline": {
        "source": "archived pre-split L4 reference",
        "cifar100_sup_agop_2v_3seed": 0.5887,
        "cifar100_sup_agop_4v_3seed": 0.5857,
        "cifar100_resnet18_45ep_exp88": 0.7108,
        "split_cifar100_frozen_t0": 0.4932,
        "split_cifar100_progressive": 0.4804,
        "split_cifar100_derpp512": 0.2187,
        "split_cifar100_derpp512_mb": 49.0,
        "split_cifar100_derpp2000": 0.3738,
        "split_cifar100_derpp2000_mb": 67.1,
        "cross_domain_progressive_3seed": 0.7316,
        "cross_domain_derpp512_3seed": 0.6254,
        "cross_domain_derpp512_mb": 48.8,
        "cross_domain_derpp2000_3seed": 0.7071,
        "cross_domain_derpp2000_mb": 66.5,
        "imagenet20_sup4v": 0.7066,
        "imagenet20_resnet18_full": 0.8048,
        "imagenet20_5pct_marulho_3seed": 0.5007,
        "imagenet20_5pct_resnet18_3seed": 0.3614,
        "imagenet100_sup2v": 0.4426,
        "imagenet100_5pct_marulho": 0.2372,
        "imagenet100_5pct_resnet18": 0.1056,
        "imagenet_224_peak_vram_gb": 4.124,
        "speech35_marulho_sup_agop": 0.8507,
        "speech35_audio_resnet1d_full": 0.9493,
        "speech35_5pct_marulho_3seed": 0.7420,
        "speech35_5pct_audio_resnet1d_3seed": 0.8601,
        "speech35_continual_7task_frozen_t0": 0.7702,
        "speech35_continual_7task_prog": 0.7382,
        "speech35_continual_cnn_derpp512": 0.8093,
        "speech35_continual_cnn_derpp2000": 0.8895,
    },
}

PRE_SET_TARGETS = {
    "p1_min_aug_gain_over_clean": 0.008,
    "p1_min_triple_3seed_mean": 0.640,
    "p2_max_224_peak_vram_gb": 3.00,
    "p2_min_imagenet20_acc": 0.725,
    "p2_min_imagenet100_acc": 0.470,
    "p3_min_speech35_fused_acc": 0.895,
    "p3_max_speech_compact_mb": 55.0,
    "p4_max_compact_under_derpp512_mb": 49.0,
    "p4_max_compact_under_derpp2000_mb": 67.1,
    "p4_min_compact_split_cifar100_acc": 0.490,
    "p4_min_compact_cross_domain_acc": 0.730,
    "max_reload_diff": 1e-4,
}


def _eval_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == y).float().mean().item())


def _peak_gb(device: str) -> float:
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / float(1024 ** 3), 3)
    return 0.0


def _reset_vram(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _wide_cifar_kwargs() -> dict[str, Any]:
    """Exact Wall 9 Wide CIFAR-100 backbone."""
    return {
        "k_v1_fine": 384,
        "k_v1_mid": 256,
        "stage_c_pca": (80, 96, 96, 96),
        "stage_filters": (320, 384, 384, 256),
        "cov_dim": 48,
        "hub_dim": 256,
    }


def _wide_224_kwargs() -> dict[str, Any]:
    """Exact Wall 9 Wide 224x224 & Speech-35 2D backbone."""
    return {
        "k_v1_fine": 256,
        "k_v1_mid": 192,
        "stage_c_pca": (64, 80, 80, 80),
        "stage_filters": (256, 288, 288, 224),
        "cov_dim": 40,
        "hub_dim": 256,
    }


def _wide_continual_kwargs() -> dict[str, Any]:
    """Exact Wall 9 Wide Continual backbone with compact hub_dim=128."""
    return {
        "k_v1_fine": 256,
        "k_v1_mid": 192,
        "stage_c_pca": (64, 64, 64, 64),
        "stage_filters": (224, 256, 256, 192),
        "cov_dim": 40,
        "hub_dim": 128,
    }


def _fit_wide_vision_branch(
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
    n_views: int,
    aug_views: int,
    clean_weight: float,
    aug_pad: int,
    aug_cutout: int,
    aug_jitter: float,
    batch_size: int,
    agop_rank: int,
    seed: int,
    device: str,
    bb_reuse: MarulhoMachine | None = None,
    prefit_metric: Any | None = None,
) -> tuple[MarulhoMachine, torch.Tensor, dict[str, Any]]:
    t0 = time.perf_counter()
    _reset_vram(device)
    if bb_reuse is None:
        bb = MarulhoMachine(
            modality="vision_2d",
            input_size=input_size,
            in_channels=3,
            v1_patch_sizes=patch_sizes,
            stage_mode="zca_smeans",
            anchor_size=128 if input_size >= 160 else 256,
            device=device,
            seed=seed,
            **backbone_kw,
        )
        bb.fit_unsupervised(X_tr, n_fit_images=min(n_fit_images, int(X_tr.shape[0])), batch_size=batch_size)
    else:
        bb = bb_reuse
    fit_info = bb.fit_classifier(
        X_tr,
        y_tr,
        num_classes=num_classes,
        metric_mode="supervised_agop",
        n_views=n_views,
        max_landmarks=min(max_landmarks, int(X_tr.shape[0])),
        agop_rank=agop_rank,
        agop_rounds=1,
        batch_size=batch_size,
        aug_views=aug_views,
        clean_weight=clean_weight,
        aug_pad=aug_pad,
        aug_cutout=aug_cutout,
        aug_jitter=aug_jitter,
        prefit_metric=prefit_metric,
    )
    logits = bb.predict_logits(X_ev, n_views=n_views, batch_size=batch_size).cpu()
    acc = _eval_acc(logits, y_ev)
    info = {
        "acc": round(acc, 4),
        "val_acc": round(float(fit_info.get("val_acc", 0.0)), 4),
        "peak_vram_gb": _peak_gb(device),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_landmarks": int(fit_info["n_landmarks"]),
        "best_lam": float(fit_info["best_lam"]),
        "betas": [round(float(b), 2) for b in fit_info.get("betas", [])],
        "aug_views": int(aug_views),
    }
    return bb, logits, info


def _run_continual_eval(
    tasks: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    total_classes: int,
    task_ranges: list[tuple[int, int]],
    mode: str,
    modality: str,
    input_size: int,
    in_channels: int,
    anchor_size: int,
    n_fit_init: int,
    n_update: int,
    primal_dim: int,
    branch_dim: int,
    blend: float,
    aug_views: int,
    clean_weight: float,
    backbone_kwargs: dict[str, Any],
    batch_size: int,
    seed: int,
    device: str,
    evolve_tids: set[int] | None = None,
    lam: float = 0.20,
    res_weight: float = 0.60,
    width_scale: float = 0.60,
    return_model: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    clf = MarulhoContinualMachine(
        modality=modality,
        input_size=input_size,
        in_channels=in_channels,
        stage_mode="zca_smeans",
        total_classes=total_classes,
        mode=mode,
        anchor_size=anchor_size,
        n_fit_init=n_fit_init,
        n_update=n_update,
        primal_dim=primal_dim,
        branch_dim=branch_dim,
        blend=blend,
        procrustes_rank=64,
        branch_weight=0.90,
        width_scale=width_scale,
        res_weight=res_weight,
        lam=lam,
        batch_size=batch_size,
        seed=seed,
        device=device,
        backbone_kwargs=backbone_kwargs,
        compact_memory=True,
        aug_views=aug_views,
        clean_weight=clean_weight,
    )
    til_history: list[list[float]] = []
    for tid, (_, Xtr, ytr, _, _) in enumerate(tasks):
        ev_flag = None if evolve_tids is None else (tid in evolve_tids)
        clf.observe_task(Xtr, ytr, class_range=task_ranges[tid], evolve=ev_flag)
        til_row = []
        for k in range(tid + 1):
            c0, c1 = task_ranges[k]
            _, _, _, Xev_k, yev_k = tasks[k]
            lg_k = clf.predict_logits(Xev_k)[:, c0:c1]
            til_row.append(_eval_acc(lg_k, yev_k - c0))
        til_history.append(til_row)

    X_all_ev = torch.cat([t[3] for t in tasks], dim=0)
    y_all_ev = torch.cat([t[4] for t in tasks], dim=0)
    lg_all = clf.predict_logits(X_all_ev)
    cil_acc = _eval_acc(lg_all, y_all_ev)
    per_task = {}
    til_accs = []
    for k, (tname, _, _, Xev_k, yev_k) in enumerate(tasks):
        c0, c1 = task_ranges[k]
        m = (y_all_ev >= c0) & (y_all_ev < c1)
        per_task[tname] = round(_eval_acc(lg_all[m], y_all_ev[m]), 4)
        til_accs.append(_eval_acc(lg_all[m, c0:c1], yev_k - c0))

    rep = clf.memory_report()
    no_hidden = not hasattr(clf, "stored_tr_chunks")
    out: dict[str, Any] = {
        "mode": mode,
        "compact_memory": True,
        "aug_views": int(aug_views),
        "primal_dim": int(primal_dim),
        "anchor_size": int(anchor_size),
        "width_scale": float(width_scale),
        "cil_acc": round(cil_acc, 4),
        "til_mean": round(sum(til_accs) / float(len(til_accs)), 4),
        "til_forgetting": round(_compute_forgetting(til_history), 4),
        "per_task_cil": per_task,
        "memory_report": rep,
        "zero_hidden_replay": bool(
            no_hidden
            and rep["labeled_replay_samples"] == 0
            and rep.get("unlabeled_basis_samples", 0) == 0
            and rep["random_proj_mb"] == 0.0
        ),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    if return_model:
        out["_model"] = clf
    else:
        del clf
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def run_benchmark(device: str, split: str, preset: str) -> dict[str, Any]:
    t_start = time.perf_counter()
    if preset == "smoke":
        cfg = {
            "c100_tr": 3000,
            "c100_ev": 800,
            "c100_m": 1280,
            "c100_fit": 1024,
            "agop_rank": 192,
            "aug_views_vis": 2,
            "p1_seeds": (0,),
            "in20_tr": 600,
            "in20_ev": 200,
            "in20_m": 512,
            "in20_fit": 400,
            "in100_tr": 1000,
            "in100_ev": 300,
            "in100_m": 640,
            "in100_fit": 500,
            "aug_views_224": 2,
            "low_seeds": (0,),
            "sp35_tr": 3000,
            "sp35_ev": 700,
            "sp35_m_1d": 1024,
            "sp35_m_2d": 1024,
            "sp35_fit": 1024,
            "aug_views_aud": 2,
            "cl_c100_per_cls": 60,
            "cl_c100_ev_per_cls": 20,
            "cl_xd_tr": 600,
            "cl_xd_ev": 150,
            "cl_xd_seeds": (0,),
            "cl_aud_tr": 350,
            "cl_aud_ev": 80,
            "cl_fit": 512,
            "cl_upd": 512,
            "cl_aug": 2,
        }
    else:
        cfg = {
            "c100_tr": 50000,
            "c100_ev": 10000,
            "c100_m": 16384,
            "c100_fit": 4096,
            "agop_rank": 320,
            "aug_views_vis": 4,
            "p1_seeds": (0, 1, 2),
            "in20_tr": 20000,
            "in20_ev": 5000,
            "in20_m": 8192,
            "in20_fit": 3072,
            "in100_tr": 60000,
            "in100_ev": 10000,
            "in100_m": 8192,
            "in100_fit": 3072,
            "aug_views_224": 4,
            "low_seeds": (0, 1, 2),
            "sp35_tr": 90000,
            "sp35_ev": 15000,
            "sp35_m_1d": 8192,
            "sp35_m_2d": 12288,
            "sp35_fit": 4096,
            "aug_views_aud": 4,
            "cl_c100_per_cls": 500,
            "cl_c100_ev_per_cls": 100,
            "cl_xd_tr": 5000,
            "cl_xd_ev": 1000,
            "cl_xd_seeds": (0, 1, 2),
            "cl_aud_tr": 15000,
            "cl_aud_ev": 2500,
            "cl_fit": 2048,
            "cl_upd": 1536,
            "cl_aug": 4,
        }

    refs = dict(REFERENCE_BASELINES)

    results: dict[str, Any] = {
        "experiment": "continual_byte_matched",
        "provenance": provenance(),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else "cpu",
        "split": split,
        "preset": preset,
        "config": cfg,
        "pre_set_targets": PRE_SET_TARGETS,
        "reference_baselines": refs,
    }

    # =========================================================================
    # PART 1: CIFAR-100 (50K/10K) Wide Augmented-View Gram Streaming Frontier
    # =========================================================================
    print("\n=== PART 1: CIFAR-100 Wide Augmented-View Gram Streaming Frontier ===", flush=True)
    Xc_tr, yc_tr, Xc_ev, yc_ev = _load_cifar100(split, preset)
    if int(Xc_tr.shape[0]) > cfg["c100_tr"]:
        Xc_tr, yc_tr = _stratified_subset(Xc_tr, yc_tr, cfg["c100_tr"], seed=9201)
    if int(Xc_ev.shape[0]) > cfg["c100_ev"]:
        Xc_ev, yc_ev = _stratified_subset(Xc_ev, yc_ev, cfg["c100_ev"], seed=9202)

    # 1A Controlled Ablation on Seed 0: identical backbone + identical prefit AGOP metric
    bb_46_s0, lg_46_clean_s0, info_46_clean_s0 = _fit_wide_vision_branch(
        Xc_tr, yc_tr, Xc_ev, yc_ev, 100, 32, (4, 6), _wide_cifar_kwargs(), cfg["c100_m"], cfg["c100_fit"],
        n_views=2, aug_views=0, clean_weight=1.0, aug_pad=2, aug_cutout=0, aug_jitter=0.06,
        batch_size=256, agop_rank=cfg["agop_rank"], seed=0, device=device,
    )
    m46_s0 = bb_46_s0.head.metric if bb_46_s0.head is not None else None
    print(f"  [Part 1A] s0 Wide (4,6) clean: {info_46_clean_s0['acc']:.4f} ({info_46_clean_s0['elapsed_s']}s)", flush=True)

    bb_46_s0, lg_46_aug_s0, info_46_aug_s0 = _fit_wide_vision_branch(
        Xc_tr, yc_tr, Xc_ev, yc_ev, 100, 32, (4, 6), _wide_cifar_kwargs(), cfg["c100_m"], cfg["c100_fit"],
        n_views=2, aug_views=cfg["aug_views_vis"], clean_weight=0.35, aug_pad=2, aug_cutout=0, aug_jitter=0.06,
        batch_size=256, agop_rank=cfg["agop_rank"], seed=0, device=device,
        bb_reuse=bb_46_s0, prefit_metric=m46_s0,
    )
    print(f"  [Part 1A] s0 Wide (4,6) aug(V={cfg['aug_views_vis']}, cw=0.35): {info_46_aug_s0['acc']:.4f} ({info_46_aug_s0['elapsed_s']}s)", flush=True)
    del m46_s0

    # Immediate Part 5 vision reload parity audit before freeing p5_bb_vis
    p5_reload: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        pv = os.path.join(td, "p5_bb_vis.pt")
        bb_46_s0.save(pv)
        bb_v2 = MarulhoMachine.load(pv, device=device)
        diff_v = float((lg_46_aug_s0 - bb_v2.predict_logits(Xc_ev, n_views=2, batch_size=256).cpu()).abs().max().item())
        p5_reload["vision_2d_aug_max_diff"] = round(diff_v, 7)
        del bb_v2
    del bb_46_s0
    _reset_vram(device)

    single_accs: list[float] = [info_46_aug_s0["acc"]]
    dual_accs: list[float] = []
    triple_accs: list[float] = []
    seed_rows: list[dict[str, Any]] = []

    for sd in cfg["p1_seeds"]:
        if sd == 0:
            lg46 = lg_46_aug_s0
            i46 = info_46_aug_s0
        else:
            bb46_s, lg46, i46 = _fit_wide_vision_branch(
                Xc_tr, yc_tr, Xc_ev, yc_ev, 100, 32, (4, 6), _wide_cifar_kwargs(), cfg["c100_m"], cfg["c100_fit"],
                n_views=2, aug_views=cfg["aug_views_vis"], clean_weight=0.35, aug_pad=2, aug_cutout=0, aug_jitter=0.06,
                batch_size=256, agop_rank=cfg["agop_rank"], seed=sd, device=device,
            )
            single_accs.append(i46["acc"])
            del bb46_s
            _reset_vram(device)

        bb35_s, lg35, i35 = _fit_wide_vision_branch(
            Xc_tr, yc_tr, Xc_ev, yc_ev, 100, 32, (3, 5), _wide_cifar_kwargs(), cfg["c100_m"], cfg["c100_fit"],
            n_views=2, aug_views=cfg["aug_views_vis"], clean_weight=0.35, aug_pad=2, aug_cutout=0, aug_jitter=0.06,
            batch_size=256, agop_rank=cfg["agop_rank"], seed=sd + 10, device=device,
        )
        del bb35_s
        _reset_vram(device)

        bb24_s, lg24, i24 = _fit_wide_vision_branch(
            Xc_tr, yc_tr, Xc_ev, yc_ev, 100, 32, (2, 4), _wide_cifar_kwargs(), cfg["c100_m"], cfg["c100_fit"],
            n_views=2, aug_views=cfg["aug_views_vis"], clean_weight=0.35, aug_pad=2, aug_cutout=0, aug_jitter=0.06,
            batch_size=256, agop_rank=cfg["agop_rank"], seed=sd + 20, device=device,
        )
        del bb24_s
        _reset_vram(device)

        acc_dual = _eval_acc(0.5 * (lg46 + lg35), yc_ev)
        acc_triple = _eval_acc((lg46 + lg35 + lg24) / 3.0, yc_ev)
        dual_accs.append(acc_dual)
        triple_accs.append(acc_triple)
        seed_rows.append({
            "seed": sd,
            "single_46": i46,
            "branch_35": i35,
            "branch_24": i24,
            "dual_46_35_acc": round(acc_dual, 4),
            "triple_46_35_24_acc": round(acc_triple, 4),
        })
        print(f"  [Part 1B] seed={sd}: Wide(4,6)={i46['acc']:.4f}, Dual={acc_dual:.4f}, Triple={acc_triple:.4f}", flush=True)

    aug_gain_s0 = round(info_46_aug_s0["acc"] - info_46_clean_s0["acc"], 4)
    results["part1_cifar100_frontier"] = {
        "n_train": int(Xc_tr.shape[0]),
        "n_eval": int(Xc_ev.shape[0]),
        "ablation_seed0": {
            "wide_zca_46_clean": info_46_clean_s0,
            "wide_zca_46_aug": info_46_aug_s0,
            "aug_gain_over_clean": aug_gain_s0,
            "dual_46_35_aug_acc": round(dual_accs[0], 4),
            "triple_46_35_24_aug_acc": round(triple_accs[0], 4),
        },
        "three_seed_runs": seed_rows,
        "single_46_aug_3seed": _stats(single_accs),
        "dual_46_35_aug_3seed": _stats(dual_accs),
        "triple_46_35_24_aug_3seed": _stats(triple_accs),
    }
    del lg_46_clean_s0, lg_46_aug_s0, Xc_tr, yc_tr, Xc_ev, yc_ev
    _reset_vram(device)

    # =========================================================================
    # PART 2: 224x224 Wide ImageNet-20 & ImageNet-100 (<= 3.00 GB Peak VRAM)
    # =========================================================================
    print("\n=== PART 2: 224x224 Wide ImageNet-20 & ImageNet-100 (<= 3.00 GB Peak VRAM) ===", flush=True)
    X20_tr, y20_tr, X20_ev, y20_ev, nc20 = _load_imagenet20_224(split, preset)
    if int(X20_tr.shape[0]) > cfg["in20_tr"]:
        X20_tr, y20_tr = _stratified_subset(X20_tr, y20_tr, cfg["in20_tr"], seed=9210)
    if int(X20_ev.shape[0]) > cfg["in20_ev"]:
        X20_ev, y20_ev = _stratified_subset(X20_ev, y20_ev, cfg["in20_ev"], seed=9211)

    bb20, _, info20_2v = _fit_wide_vision_branch(
        X20_tr, y20_tr, X20_ev, y20_ev, nc20, 224, None, _wide_224_kwargs(), cfg["in20_m"], cfg["in20_fit"],
        n_views=2, aug_views=cfg["aug_views_224"], clean_weight=0.40, aug_pad=8, aug_cutout=0, aug_jitter=0.06,
        batch_size=48, agop_rank=cfg["agop_rank"], seed=0, device=device,
    )
    m20 = bb20.head.metric if bb20.head is not None else None
    print(f"  [Part 2] ImageNet-20 Wide Sup2v+Aug: acc={info20_2v['acc']:.4f}, vram={info20_2v['peak_vram_gb']:.3f} GB", flush=True)

    _, _, info20_4v = _fit_wide_vision_branch(
        X20_tr, y20_tr, X20_ev, y20_ev, nc20, 224, None, _wide_224_kwargs(), cfg["in20_m"], cfg["in20_fit"],
        n_views=4, aug_views=cfg["aug_views_224"], clean_weight=0.40, aug_pad=8, aug_cutout=0, aug_jitter=0.06,
        batch_size=48, agop_rank=cfg["agop_rank"], seed=0, device=device,
        bb_reuse=bb20, prefit_metric=m20,
    )
    print(f"  [Part 2] ImageNet-20 Wide Sup4v+Aug: acc={info20_4v['acc']:.4f}, vram={info20_4v['peak_vram_gb']:.3f} GB", flush=True)
    del bb20, m20
    _reset_vram(device)

    low20_accs = []
    low20_vrams = []
    n_low20 = max(60, int(round(0.05 * int(X20_tr.shape[0]))))
    for sd in cfg["low_seeds"]:
        Xs, ys = _stratified_subset(X20_tr, y20_tr, n_low20, seed=9220 + sd)
        bb_l, _, info_l = _fit_wide_vision_branch(
            Xs, ys, X20_ev, y20_ev, nc20, 224, None, _wide_224_kwargs(), min(cfg["in20_m"], n_low20), cfg["in20_fit"],
            n_views=4, aug_views=min(4, cfg["aug_views_224"]), clean_weight=0.40, aug_pad=8, aug_cutout=0, aug_jitter=0.06,
            batch_size=48, agop_rank=min(256, cfg["agop_rank"]), seed=sd, device=device,
        )
        low20_accs.append(info_l["acc"])
        low20_vrams.append(info_l["peak_vram_gb"])
        del bb_l
        _reset_vram(device)
    print(f"  [Part 2] ImageNet-20 5% Wide: {_stats(low20_accs)['mean']:.4f}", flush=True)
    del X20_tr, y20_tr, X20_ev, y20_ev
    _reset_vram(device)

    X100_tr, y100_tr, X100_ev, y100_ev, nc100 = _load_imagenet100_224(split, preset)
    if int(X100_tr.shape[0]) > cfg["in100_tr"]:
        X100_tr, y100_tr = _stratified_subset(X100_tr, y100_tr, cfg["in100_tr"], seed=9230)
    if int(X100_ev.shape[0]) > cfg["in100_ev"]:
        X100_ev, y100_ev = _stratified_subset(X100_ev, y100_ev, cfg["in100_ev"], seed=9231)

    bb100, _, info100_2v = _fit_wide_vision_branch(
        X100_tr, y100_tr, X100_ev, y100_ev, nc100, 224, None, _wide_224_kwargs(), cfg["in100_m"], cfg["in100_fit"],
        n_views=2, aug_views=cfg["aug_views_224"], clean_weight=0.40, aug_pad=8, aug_cutout=0, aug_jitter=0.06,
        batch_size=48, agop_rank=cfg["agop_rank"], seed=0, device=device,
    )
    print(f"  [Part 2] ImageNet-100 Wide Sup2v+Aug: acc={info100_2v['acc']:.4f}, vram={info100_2v['peak_vram_gb']:.3f} GB", flush=True)
    del bb100
    _reset_vram(device)

    n_low100 = max(200, int(round(0.05 * int(X100_tr.shape[0]))))
    X100_l, y100_l = _stratified_subset(X100_tr, y100_tr, n_low100, seed=9240)
    bb100_l, _, info100_5pct = _fit_wide_vision_branch(
        X100_l, y100_l, X100_ev, y100_ev, nc100, 224, None, _wide_224_kwargs(), min(cfg["in100_m"], n_low100), cfg["in100_fit"],
        n_views=4, aug_views=min(4, cfg["aug_views_224"]), clean_weight=0.40, aug_pad=8, aug_cutout=0, aug_jitter=0.06,
        batch_size=48, agop_rank=min(256, cfg["agop_rank"]), seed=0, device=device,
    )
    print(f"  [Part 2] ImageNet-100 5%+Aug: acc={info100_5pct['acc']:.4f}, vram={info100_5pct['peak_vram_gb']:.3f} GB", flush=True)
    del bb100_l, X100_tr, y100_tr, X100_ev, y100_ev, X100_l, y100_l
    _reset_vram(device)

    peak_224_max = max(
        info20_2v["peak_vram_gb"],
        info20_4v["peak_vram_gb"],
        max(low20_vrams),
        info100_2v["peak_vram_gb"],
        info100_5pct["peak_vram_gb"],
    )
    results["part2_imagenet_224"] = {
        "imagenet20_sup2v_aug": info20_2v,
        "imagenet20_sup4v_aug": info20_4v,
        "imagenet20_5pct_aug_3seed": _stats(low20_accs),
        "imagenet100_sup2v_aug": info100_2v,
        "imagenet100_5pct_aug": info100_5pct,
        "max_peak_vram_gb": round(peak_224_max, 3),
    }

    # =========================================================================
    # PART 3: Speech Commands-35 (Wide 2D SpecAugment + <55 MB Compact CL)
    # =========================================================================
    print("\n=== PART 3: Speech Commands-35 Wide SpecAugment & Compact Continual Audio ===", flush=True)
    Xsp_tr, ysp_tr, Xsp_ev, ysp_ev, sp_words = _load_speech_commands_35(split, preset, device=device)
    n_sp_cls = len(sp_words)
    if int(Xsp_tr.shape[0]) > cfg["sp35_tr"]:
        Xsp_tr, ysp_tr = _stratified_subset(Xsp_tr, ysp_tr, cfg["sp35_tr"], seed=9250)
    if int(Xsp_ev.shape[0]) > cfg["sp35_ev"]:
        Xsp_ev, ysp_ev = _stratified_subset(Xsp_ev, ysp_ev, cfg["sp35_ev"], seed=9251)

    # 3A Exact Wall 9 1D sequence_1d Baseline (input_size=32, in_channels=40)
    _reset_vram(device)
    t_sp = time.perf_counter()
    bb_1d = MarulhoMachine(
        modality="sequence_1d", input_size=32, in_channels=40, stage_mode="zca_smeans",
        anchor_size=256, device=device, seed=0,
    )
    bb_1d.fit_unsupervised(Xsp_tr, n_fit_images=min(cfg["sp35_fit"], int(Xsp_tr.shape[0])), batch_size=256)
    f1d = bb_1d.fit_classifier(
        Xsp_tr, ysp_tr, n_sp_cls, metric_mode="supervised_agop", n_views=1,
        max_landmarks=min(cfg["sp35_m_1d"], int(Xsp_tr.shape[0])), agop_rank=min(256, cfg["agop_rank"]), batch_size=256,
    )
    lg_sp_1d = bb_1d.predict_logits(Xsp_ev, n_views=1, batch_size=256).cpu()
    info_sp_1d = {"acc": round(_eval_acc(lg_sp_1d, ysp_ev), 4), "elapsed_s": round(time.perf_counter() - t_sp, 1), "n_landmarks": int(f1d["n_landmarks"])}
    del bb_1d
    _reset_vram(device)

    # 3B Exact Wall 9 Wide 2D spectrogram_2d (input_size=32, 256/192) Clean + SpecAug (shared backbone + AGOP metric)
    t_sp = time.perf_counter()
    bb_2d = MarulhoMachine(
        modality="spectrogram_2d", input_size=32, in_channels=3, stage_mode="zca_smeans",
        anchor_size=256, device=device, seed=0, **_wide_224_kwargs(),
    )
    bb_2d.fit_unsupervised(Xsp_tr, n_fit_images=min(cfg["sp35_fit"], int(Xsp_tr.shape[0])), batch_size=256)
    f2d_cl = bb_2d.fit_classifier(
        Xsp_tr, ysp_tr, n_sp_cls, metric_mode="supervised_agop", n_views=1,
        max_landmarks=min(cfg["sp35_m_2d"], int(Xsp_tr.shape[0])), agop_rank=cfg["agop_rank"], batch_size=256,
        aug_views=0,
    )
    m_sp2d = bb_2d.head.metric if bb_2d.head is not None else None
    lg_sp_2d_cl = bb_2d.predict_logits(Xsp_ev, n_views=1, batch_size=256).cpu()
    info_sp_2d_cl = {"acc": round(_eval_acc(lg_sp_2d_cl, ysp_ev), 4), "elapsed_s": round(time.perf_counter() - t_sp, 1), "n_landmarks": int(f2d_cl["n_landmarks"])}

    t_sp = time.perf_counter()
    f2d_aug = bb_2d.fit_classifier(
        Xsp_tr, ysp_tr, n_sp_cls, metric_mode="supervised_agop", n_views=1,
        max_landmarks=min(cfg["sp35_m_2d"], int(Xsp_tr.shape[0])), agop_rank=cfg["agop_rank"], batch_size=256,
        aug_views=cfg["aug_views_aud"], clean_weight=0.50, prefit_metric=m_sp2d,
    )
    lg_sp_2d_aug = bb_2d.predict_logits(Xsp_ev, n_views=1, batch_size=256).cpu()
    info_sp_2d_aug = {"acc": round(_eval_acc(lg_sp_2d_aug, ysp_ev), 4), "elapsed_s": round(time.perf_counter() - t_sp, 1), "n_landmarks": int(f2d_aug["n_landmarks"])}
    fused_sp_acc = _eval_acc(0.70 * lg_sp_2d_aug + 0.30 * lg_sp_1d, ysp_ev)
    print(f"  [Part 3] Speech-35 Wide: 1D={info_sp_1d['acc']:.4f}, 2D_clean={info_sp_2d_cl['acc']:.4f}, 2D_SpecAug={info_sp_2d_aug['acc']:.4f}, Fused={fused_sp_acc:.4f}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        pa = os.path.join(td, "p5_bb_aud.pt")
        bb_2d.save(pa)
        bb_a2 = MarulhoMachine.load(pa, device=device)
        diff_a = float((lg_sp_2d_aug - bb_a2.predict_logits(Xsp_ev, n_views=1, batch_size=256).cpu()).abs().max().item())
        p5_reload["spectrogram_2d_specaug_max_diff"] = round(diff_a, 7)
        del bb_a2
    del bb_2d, m_sp2d, lg_sp_1d, lg_sp_2d_cl, lg_sp_2d_aug
    _reset_vram(device)

    # 3C 3-Seed 5% Low-Data Audio
    n_low_sp = max(n_sp_cls * 4, int(round(0.05 * int(Xsp_tr.shape[0]))))
    low_sp_2d, low_sp_fused = [], []
    for sd in cfg["low_seeds"]:
        Xs, ys = _stratified_subset(Xsp_tr, ysp_tr, n_low_sp, seed=9260 + sd)
        b1 = MarulhoMachine(modality="sequence_1d", input_size=32, in_channels=40, stage_mode="zca_smeans", anchor_size=128, device=device, seed=sd)
        b1.fit_unsupervised(Xs, n_fit_images=min(2048, n_low_sp), batch_size=256)
        b1.fit_classifier(Xs, ys, n_sp_cls, metric_mode="supervised_agop", n_views=1, max_landmarks=min(4096, n_low_sp), agop_rank=min(256, cfg["agop_rank"]), batch_size=256)
        l1 = b1.predict_logits(Xsp_ev, n_views=1, batch_size=256).cpu()
        b2 = MarulhoMachine(modality="spectrogram_2d", input_size=32, in_channels=3, stage_mode="zca_smeans", anchor_size=128, device=device, seed=sd, **_wide_224_kwargs())
        b2.fit_unsupervised(Xs, n_fit_images=min(2048, n_low_sp), batch_size=256)
        b2.fit_classifier(Xs, ys, n_sp_cls, metric_mode="supervised_agop", n_views=1, max_landmarks=min(4096, n_low_sp), agop_rank=min(256, cfg["agop_rank"]), batch_size=256, aug_views=min(4, cfg["aug_views_aud"]), clean_weight=0.50)
        l2 = b2.predict_logits(Xsp_ev, n_views=1, batch_size=256).cpu()
        low_sp_2d.append(_eval_acc(l2, ysp_ev))
        low_sp_fused.append(_eval_acc(0.70 * l2 + 0.30 * l1, ysp_ev))
        del b1, b2
        _reset_vram(device)

    # 3D 7-Task Wide Compact Continual Audio (<= 55.0 MB, input_size=32)
    aud_tasks = []
    cls_per_t = max(1, n_sp_cls // 7)
    aud_ranges = [(k * cls_per_t, n_sp_cls if k == 6 else (k + 1) * cls_per_t) for k in range(7)]
    for k, (c0, c1) in enumerate(aud_ranges):
        mtr = (ysp_tr >= c0) & (ysp_tr < c1)
        mev = (ysp_ev >= c0) & (ysp_ev < c1)
        Xt_k, yt_k = Xsp_tr[mtr], ysp_tr[mtr]
        Xe_k, ye_k = Xsp_ev[mev], ysp_ev[mev]
        if int(Xt_k.shape[0]) > cfg["cl_aud_tr"]:
            Xt_k, yt_k = _stratified_subset(Xt_k, yt_k, cfg["cl_aud_tr"], seed=9270 + k)
        if int(Xe_k.shape[0]) > cfg["cl_aud_ev"]:
            Xe_k, ye_k = _stratified_subset(Xe_k, ye_k, cfg["cl_aud_ev"], seed=9280 + k)
        aud_tasks.append((f"aud_t{k}", Xt_k, yt_k, Xe_k, ye_k))

    cl_aud_frozen = _run_continual_eval(
        aud_tasks, n_sp_cls, aud_ranges, mode="frozen_t0", modality="spectrogram_2d", input_size=32, in_channels=3,
        anchor_size=0, n_fit_init=cfg["cl_fit"], n_update=cfg["cl_upd"], primal_dim=4608, branch_dim=1024, blend=0.0,
        aug_views=cfg["cl_aug"], clean_weight=0.50, backbone_kwargs=_wide_continual_kwargs(),
        batch_size=256, seed=7, device=device, lam=0.20,
    )
    cl_aud_prog = _run_continual_eval(
        aud_tasks, n_sp_cls, aud_ranges, mode="progressive_procrustes", modality="spectrogram_2d", input_size=32, in_channels=3,
        anchor_size=256, n_fit_init=cfg["cl_fit"], n_update=cfg["cl_upd"], primal_dim=3200, branch_dim=1024, blend=0.25,
        aug_views=cfg["cl_aug"], clean_weight=0.50, backbone_kwargs=_wide_continual_kwargs(),
        batch_size=256, seed=7, device=device, evolve_tids={2, 4, 6}, lam=0.20, width_scale=0.45,
    )
    print(
        f"  [Part 3D] Wide Compact Continual Audio: frozen={cl_aud_frozen['cil_acc']:.4f} ({cl_aud_frozen['memory_report']['total_state_mb']:.2f} MB), "
        f"prog={cl_aud_prog['cil_acc']:.4f} ({cl_aud_prog['memory_report']['total_state_mb']:.2f} MB)",
        flush=True,
    )
    del Xsp_tr, ysp_tr, Xsp_ev, ysp_ev, aud_tasks
    _reset_vram(device)

    results["part3_speech_35"] = {
        "sequence_1d": info_sp_1d,
        "spectrogram_2d_clean": info_sp_2d_cl,
        "spectrogram_2d_specaug": info_sp_2d_aug,
        "fused_2d_specaug_1d_acc": round(fused_sp_acc, 4),
        "five_pct_low_data_2d_specaug_3seed": _stats(low_sp_2d),
        "five_pct_low_data_fused_3seed": _stats(low_sp_fused),
        "continual_7task_compact_frozen_t0": cl_aud_frozen,
        "continual_7task_compact_prog": cl_aud_prog,
    }

    # =========================================================================
    # PART 4: Strictly Byte-Matched Zero-Replay Wide Continual Vision
    # =========================================================================
    print("\n=== PART 4: Byte-Matched Zero-Replay Wide Continual Vision ===", flush=True)
    Xc_tr, yc_tr, Xc_ev, yc_ev = _load_cifar100(split, preset)
    split_tasks = []
    split_ranges = [(10 * k, 10 * (k + 1)) for k in range(10)]
    for k, (c0, c1) in enumerate(split_ranges):
        mtr = (yc_tr >= c0) & (yc_tr < c1)
        mev = (yc_ev >= c0) & (yc_ev < c1)
        Xt_k, yt_k = _stratified_subset(Xc_tr[mtr], yc_tr[mtr], min(10 * cfg["cl_c100_per_cls"], int(mtr.sum())), seed=9300 + k)
        Xe_k, ye_k = _stratified_subset(Xc_ev[mev], yc_ev[mev], min(10 * cfg["cl_c100_ev_per_cls"], int(mev.sum())), seed=9310 + k)
        split_tasks.append((f"c100_t{k}", Xt_k, yt_k, Xe_k, ye_k))

    cl_sc100_49 = _run_continual_eval(
        split_tasks, 100, split_ranges, mode="frozen_t0", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=0, n_fit_init=cfg["cl_fit"], n_update=cfg["cl_upd"], primal_dim=4352, branch_dim=1024, blend=0.0,
        aug_views=cfg["cl_aug"], clean_weight=0.50, backbone_kwargs=_wide_continual_kwargs(),
        batch_size=256, seed=7, device=device, lam=0.20, return_model=True,
    )
    m_sc_frozen = cl_sc100_49.pop("_model")
    X_ev_p5 = torch.cat([t[3][:40] for t in split_tasks], dim=0)
    with tempfile.TemporaryDirectory() as td:
        p_f = os.path.join(td, "clf_cmp_frozen.pt")
        lg_f1 = m_sc_frozen.predict_logits(X_ev_p5)
        m_sc_frozen.save(p_f)
        mf2 = MarulhoContinualMachine.load(p_f, device=device)
        p5_reload["continual_compact_frozen_max_diff"] = round(float((lg_f1 - mf2.predict_logits(X_ev_p5)).abs().max().item()), 7)
        del mf2
    del m_sc_frozen

    cl_sc100_67 = _run_continual_eval(
        split_tasks, 100, split_ranges, mode="frozen_t0", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=0, n_fit_init=cfg["cl_fit"], n_update=cfg["cl_upd"], primal_dim=5248, branch_dim=1024, blend=0.0,
        aug_views=cfg["cl_aug"], clean_weight=0.50, backbone_kwargs=_wide_continual_kwargs(),
        batch_size=256, seed=7, device=device, lam=0.20,
    )
    cl_sc100_prog = _run_continual_eval(
        split_tasks, 100, split_ranges, mode="progressive_procrustes", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=256, n_fit_init=cfg["cl_fit"], n_update=cfg["cl_upd"], primal_dim=4096, branch_dim=1024, blend=0.18,
        aug_views=cfg["cl_aug"], clean_weight=0.50, backbone_kwargs=_wide_continual_kwargs(),
        batch_size=256, seed=7, device=device, evolve_tids={3, 7}, lam=0.20, width_scale=0.60, return_model=True,
    )
    m_sc_prog = cl_sc100_prog.pop("_model")
    with tempfile.TemporaryDirectory() as td:
        p_p = os.path.join(td, "clf_cmp_prog.pt")
        lg_p1 = m_sc_prog.predict_logits(X_ev_p5)
        m_sc_prog.save(p_p)
        mp2 = MarulhoContinualMachine.load(p_p, device=device)
        p5_reload["continual_compact_prog_max_diff"] = round(float((lg_p1 - mp2.predict_logits(X_ev_p5)).abs().max().item()), 7)
        del mp2
    del m_sc_prog, split_tasks, X_ev_p5

    print(
        f"  [Part 4A] Wide Split-CIFAR-100: <=49MB={cl_sc100_49['cil_acc']:.4f} ({cl_sc100_49['memory_report']['total_state_mb']:.2f} MB), "
        f"<=67MB={cl_sc100_67['cil_acc']:.4f} ({cl_sc100_67['memory_report']['total_state_mb']:.2f} MB), "
        f"Prog={cl_sc100_prog['cil_acc']:.4f} ({cl_sc100_prog['memory_report']['total_state_mb']:.2f} MB)",
        flush=True,
    )

    # 4B 3-Seed 4-Domain Cross-Domain (Fashion-MNIST -> SVHN -> CIFAR100-10 -> TinyImg-10)
    Xfm_tr, yfm_tr, Xfm_ev, yfm_ev = _load_fashion_mnist_rgb(split, preset)
    Xsv_tr, ysv_tr, Xsv_ev, ysv_ev = _load_svhn(split, preset)
    Xti_tr, yti_tr, Xti_ev, yti_ev = _load_tiny_imagenet(split, preset)

    xd_prog_runs, xd_frozen_runs = [], []
    for sd in cfg["cl_xd_seeds"]:
        t0_tr, y0_tr = _stratified_subset(Xfm_tr, yfm_tr, cfg["cl_xd_tr"], seed=9400 + sd)
        t0_ev, y0_ev = _stratified_subset(Xfm_ev, yfm_ev, cfg["cl_xd_ev"], seed=9410 + sd)
        t1_tr, y1_tr = _stratified_subset(Xsv_tr, ysv_tr, cfg["cl_xd_tr"], seed=9420 + sd)
        t1_ev, y1_ev = _stratified_subset(Xsv_ev, ysv_ev, cfg["cl_xd_ev"], seed=9430 + sd)
        mc2_tr, mc2_ev = yc_tr < 10, yc_ev < 10
        t2_tr, y2_tr = _stratified_subset(Xc_tr[mc2_tr], yc_tr[mc2_tr], min(cfg["cl_xd_tr"], int(mc2_tr.sum())), seed=9440 + sd)
        t2_ev, y2_ev = _stratified_subset(Xc_ev[mc2_ev], yc_ev[mc2_ev], min(cfg["cl_xd_ev"], int(mc2_ev.sum())), seed=9450 + sd)
        mt3_tr, mt3_ev = yti_tr < 10, yti_ev < 10
        X3_tr_32 = torch.nn.functional.interpolate(Xti_tr[mt3_tr], size=(32, 32), mode="bilinear", align_corners=False)
        X3_ev_32 = torch.nn.functional.interpolate(Xti_ev[mt3_ev], size=(32, 32), mode="bilinear", align_corners=False)
        t3_tr, y3_tr = _stratified_subset(X3_tr_32, yti_tr[mt3_tr], min(cfg["cl_xd_tr"], int(mt3_tr.sum())), seed=9460 + sd)
        t3_ev, y3_ev = _stratified_subset(X3_ev_32, yti_ev[mt3_ev], min(cfg["cl_xd_ev"], int(mt3_ev.sum())), seed=9470 + sd)

        xd_tasks = [
            ("fashion_mnist", t0_tr, y0_tr, t0_ev, y0_ev),
            ("svhn", t1_tr, y1_tr + 10, t1_ev, y1_ev + 10),
            ("cifar100_sub10", t2_tr, y2_tr + 20, t2_ev, y2_ev + 20),
            ("tinyimg_sub10", t3_tr, y3_tr + 30, t3_ev, y3_ev + 30),
        ]
        xd_ranges = [(0, 10), (10, 20), (20, 30), (30, 40)]

        rp = _run_continual_eval(
            xd_tasks, 40, xd_ranges, mode="progressive_procrustes", modality="vision_2d", input_size=32, in_channels=3,
            anchor_size=256, n_fit_init=cfg["cl_fit"], n_update=cfg["cl_upd"], primal_dim=2816, branch_dim=1024, blend=0.25,
            aug_views=cfg["cl_aug"], clean_weight=0.50, backbone_kwargs=_wide_continual_kwargs(),
            batch_size=256, seed=7 + sd, device=device, evolve_tids={1, 2, 3}, lam=0.20, width_scale=0.45,
        )
        rf = _run_continual_eval(
            xd_tasks, 40, xd_ranges, mode="frozen_t0", modality="vision_2d", input_size=32, in_channels=3,
            anchor_size=0, n_fit_init=cfg["cl_fit"], n_update=cfg["cl_upd"], primal_dim=4352, branch_dim=1024, blend=0.0,
            aug_views=cfg["cl_aug"], clean_weight=0.50, backbone_kwargs=_wide_continual_kwargs(),
            batch_size=256, seed=7 + sd, device=device, lam=0.20,
        )
        xd_prog_runs.append(rp)
        xd_frozen_runs.append(rf)
        print(f"  [Part 4B] seed={sd}: Wide prog={rp['cil_acc']:.4f} ({rp['memory_report']['total_state_mb']:.2f} MB), frozen={rf['cil_acc']:.4f} ({rf['memory_report']['total_state_mb']:.2f} MB)", flush=True)

    del Xc_tr, yc_tr, Xc_ev, yc_ev, Xfm_tr, yfm_tr, Xfm_ev, yfm_ev, Xsv_tr, ysv_tr, Xsv_ev, ysv_ev, Xti_tr, yti_tr, Xti_ev, yti_ev
    _reset_vram(device)

    results["part4_bytematched_continual_vision"] = {
        "split_cifar100_10task": {
            "compact_under_derpp512": cl_sc100_49,
            "compact_under_derpp2000": cl_sc100_67,
            "compact_prog_under_derpp2000": cl_sc100_prog,
        },
        "cross_domain_4task_3seed": {
            "compact_prog_under_derpp512_runs": xd_prog_runs,
            "compact_prog_under_derpp512_stats": _stats([r["cil_acc"] for r in xd_prog_runs]),
            "compact_prog_max_mb": round(max(r["memory_report"]["total_state_mb"] for r in xd_prog_runs), 3),
            "compact_frozen_under_derpp512_runs": xd_frozen_runs,
            "compact_frozen_under_derpp512_stats": _stats([r["cil_acc"] for r in xd_frozen_runs]),
            "compact_frozen_max_mb": round(max(r["memory_report"]["total_state_mb"] for r in xd_frozen_runs), 3),
        },
    }

    # =========================================================================
    # PART 5: Reload Parity & Zero-Hidden-Replay Audit + Gates
    # =========================================================================
    max_reload = max(p5_reload.values())
    zero_replay_ok = all([
        cl_aud_frozen["zero_hidden_replay"],
        cl_aud_prog["zero_hidden_replay"],
        cl_sc100_49["zero_hidden_replay"],
        cl_sc100_67["zero_hidden_replay"],
        cl_sc100_prog["zero_hidden_replay"],
        all(r["zero_hidden_replay"] for r in xd_prog_runs),
        all(r["zero_hidden_replay"] for r in xd_frozen_runs),
    ])
    results["part5_reload_and_zero_replay_audit"] = {
        "reload_diffs": p5_reload,
        "max_reload_diff": round(max_reload, 7),
        "p5_reload_parity_exact": bool(max_reload <= PRE_SET_TARGETS["max_reload_diff"]),
        "zero_hidden_replay_verified": bool(zero_replay_ok),
    }

    xd_prog_mean = results["part4_bytematched_continual_vision"]["cross_domain_4task_3seed"]["compact_prog_under_derpp512_stats"]["mean"]
    xd_prog_mb = results["part4_bytematched_continual_vision"]["cross_domain_4task_3seed"]["compact_prog_max_mb"]
    xd_frozen_mb = results["part4_bytematched_continual_vision"]["cross_domain_4task_3seed"]["compact_frozen_max_mb"]
    triple_mean = results["part1_cifar100_frontier"]["triple_46_35_24_aug_3seed"]["mean"]
    in20_best = max(info20_2v["acc"], info20_4v["acc"])
    speech_cl_max_mb = max(cl_aud_frozen["memory_report"]["total_state_mb"], cl_aud_prog["memory_report"]["total_state_mb"])

    gates = {
        "zero_hidden_replay_verified": bool(zero_replay_ok),
        "p1_aug_gain_over_clean": bool(aug_gain_s0 >= PRE_SET_TARGETS["p1_min_aug_gain_over_clean"]),
        "p1_triple_3seed_mean": bool(triple_mean >= PRE_SET_TARGETS["p1_min_triple_3seed_mean"]),
        "p2_224_peak_vram_le_3gb": bool(peak_224_max <= PRE_SET_TARGETS["p2_max_224_peak_vram_gb"]),
        "p2_imagenet20_acc": bool(in20_best >= PRE_SET_TARGETS["p2_min_imagenet20_acc"]),
        "p2_imagenet100_acc": bool(info100_2v["acc"] >= PRE_SET_TARGETS["p2_min_imagenet100_acc"]),
        "p3_speech35_fused_acc": bool(fused_sp_acc >= PRE_SET_TARGETS["p3_min_speech35_fused_acc"]),
        "p3_speech_compact_mb": bool(speech_cl_max_mb <= PRE_SET_TARGETS["p3_max_speech_compact_mb"]),
        "p4_compact_under_derpp512_mb": bool(
            cl_sc100_49["memory_report"]["total_state_mb"] <= PRE_SET_TARGETS["p4_max_compact_under_derpp512_mb"]
            and xd_prog_mb <= 48.8
            and xd_frozen_mb <= 48.8
        ),
        "p4_compact_under_derpp2000_mb": bool(
            cl_sc100_67["memory_report"]["total_state_mb"] <= PRE_SET_TARGETS["p4_max_compact_under_derpp2000_mb"]
            and cl_sc100_prog["memory_report"]["total_state_mb"] <= PRE_SET_TARGETS["p4_max_compact_under_derpp2000_mb"]
        ),
        "p4_compact_split_cifar100_acc": bool(cl_sc100_49["cil_acc"] >= PRE_SET_TARGETS["p4_min_compact_split_cifar100_acc"]),
        "p4_compact_cross_domain_acc": bool(xd_prog_mean >= PRE_SET_TARGETS["p4_min_compact_cross_domain_acc"]),
        "p5_reload_parity_exact": bool(max_reload <= PRE_SET_TARGETS["max_reload_diff"]),
    }

    results["headline"] = {
        "cifar100_46_clean_s0": info_46_clean_s0["acc"],
        "cifar100_46_aug_s0": info_46_aug_s0["acc"],
        "cifar100_aug_gain_s0": aug_gain_s0,
        "cifar100_dual_3seed_mean": results["part1_cifar100_frontier"]["dual_46_35_aug_3seed"]["mean"],
        "cifar100_triple_3seed_mean": triple_mean,
        "imagenet20_best_acc": round(in20_best, 4),
        "imagenet100_acc": info100_2v["acc"],
        "imagenet_224_max_peak_vram_gb": round(peak_224_max, 3),
        "speech35_1d_acc": info_sp_1d["acc"],
        "speech35_2d_clean": info_sp_2d_cl["acc"],
        "speech35_2d_specaug": info_sp_2d_aug["acc"],
        "speech35_fused_acc": round(fused_sp_acc, 4),
        "speech35_cl_compact_frozen_acc": cl_aud_frozen["cil_acc"],
        "speech35_cl_compact_frozen_mb": cl_aud_frozen["memory_report"]["total_state_mb"],
        "speech35_cl_compact_prog_acc": cl_aud_prog["cil_acc"],
        "speech35_cl_compact_prog_mb": cl_aud_prog["memory_report"]["total_state_mb"],
        "split_cifar100_compact_49mb_acc": cl_sc100_49["cil_acc"],
        "split_cifar100_compact_49mb_total_mb": cl_sc100_49["memory_report"]["total_state_mb"],
        "split_cifar100_compact_67mb_acc": cl_sc100_67["cil_acc"],
        "split_cifar100_compact_67mb_total_mb": cl_sc100_67["memory_report"]["total_state_mb"],
        "split_cifar100_compact_prog_acc": cl_sc100_prog["cil_acc"],
        "split_cifar100_compact_prog_total_mb": cl_sc100_prog["memory_report"]["total_state_mb"],
        "cross_domain_compact_prog_3seed_mean": xd_prog_mean,
        "cross_domain_compact_prog_max_mb": xd_prog_mb,
        "cross_domain_compact_frozen_3seed_mean": results["part4_bytematched_continual_vision"]["cross_domain_4task_3seed"]["compact_frozen_under_derpp512_stats"]["mean"],
        "cross_domain_compact_frozen_max_mb": xd_frozen_mb,
        "max_reload_diff": round(max_reload, 7),
        "total_elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    results["gates"] = gates
    results["all_gates_passed"] = bool(all(gates.values()))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--preset", choices=("smoke", "colab-l4"), default="smoke")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "continual_byte_matched_run.json"))
    args = parser.parse_args()

    out = run_benchmark(device=args.device, split=args.split, preset=args.preset)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== CONTINUAL BYTE-MATCHED HEADLINE ===", flush=True)
    print(json.dumps(out["headline"], indent=2), flush=True)
    print("=== CONTINUAL BYTE-MATCHED TARGETS ===", flush=True)
    print(json.dumps(out["gates"], indent=2), flush=True)
    print(f"Saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
