"""Dual-Scale JL-AGOP ImageNet-1K, 4-Domain Continual Showdown, & Unified 1D+2D Speech-35 Benchmark.

Strictly ZERO backpropagation, ZERO LLMs, ZERO pretrained weights, ZERO task templates,
Zero labeled replay samples and zero legacy imports.
(The Task-0-Only ResNet-18 + ACIL comparator in Part 2 is an explicitly labeled backprop baseline.)

Closes the final 3 Paper-1 milestones on top of Wide (Exp 94):
  Part 1: Speech Commands-35 (84.8K/11K) with Unified 1D + 2D `HybridDiscCh + SplitCov + StageSoftZCA`
          (removes the 2D-only special case in `fit_discriminative_hierarchy`; targets > 91.4% EdgeSpike SNN SOTA!).
  Part 2: Complete Fair Zero-Replay Continual Showdown on 4-Domain Cross-Domain (`Fashion -> SVHN -> CIFAR-10 -> Tiny-20`)
          comparing `MarulhoContinualMachine` (`progressive_procrustes` & `frozen_t0`, < 48 MB, 0 replay) head-to-head
          against a live 90-epoch Task-0-Only backprop `ResNet-18 + ACIL` analytic head (same p=4,352, 0 replay)!
  Part 3: LEAK-FREE Dual-Scale `(4,6) + (3,5)` Official 224x224 ImageNet-1K (`ILSVRC/imagenet-1k`, 1.27M train / 50K val)
          fixing all 3 Exp 94 bottlenecks:
            (a) Unbiased 1,000-Class Johnson-Lindenstrauss Sketched AGOP (`Q_jl [1000, 128]`, `agop_max_landmarks=6144`, `cal=32K`)
            (b) Unclipped lower `lams_in1k = (0.0002, 0.001, 0.005, 0.02, 0.1, 0.5)`
            (c) Higher capacity `M = 24,576` (auto-capped to 16,384 on <32 GB GPUs) + Dual-Scale `(4,6)+(3,5)` streaming!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments._datasets import (  # noqa: E402
    _load_cifar100,
    _load_fashion_mnist_rgb,
    _load_imagenet20_224,
    _load_speech_commands_35,
    _load_svhn,
    _load_tiny_imagenet,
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
from experiments.bench_vision_ablations_and_acil import (  # noqa: E402
    _fit_and_eval_branch,
    _run_resnet18_task0_acil_baseline,
    _wide_224_kwargs,
)
from marulho import MarulhoContinualMachine, MarulhoMachine, provenance  # noqa: E402


REFERENCE_BASELINES: dict[str, Any] = {
    "prior_a100_ablations": {
        "source": "archived pre-split A100 reference",
        "speech35_1d_unsup": 0.8721,
        "speech35_2d_wide": 0.8992,
        "speech35_fused": 0.9110,
        "in1k_5pct_top1": 0.1910,
        "in1k_5pct_top5": 0.3740,
        "in1k_full_single_top1": 0.2662,
        "in1k_full_single_top5": 0.5006,
        "split_cifar100_marulho_48mb": 0.5019,
        "split_cifar100_resnet18_t0_acil_89mb": 0.3391,
    },
    "public_literature": {
        "in1k_softhebb_iclr2023": {"top1": 0.2730, "notes": "SoftHebb (ICLR 2023) — unsupervised Hebbian convs + multi-epoch SGD linear readout"},
        "in1k_alexnet_2012_backprop": {"top1": 0.5650, "notes": "AlexNet (NeurIPS 2012, full backprop)"},
        "in1k_resnet18_torchvision_backprop": {"top1": 0.6976, "top5": 0.8908, "notes": "Torchvision ResNet-18 (90-ep backprop)"},
        "speech35_edgespike_snn_sota": {"acc": 0.9140, "notes": "Published neuromorphic SNN benchmark on Speech Commands-35"},
        "cross_domain_derpp512": {"cil": 0.6254, "mb": 48.8},
        "cross_domain_derpp2000": {"cil": 0.7071, "mb": 66.5},
    },
}

PRE_SET_TARGETS: dict[str, float] = {
    "p1_min_speech35_1d_disc": 0.8780,
    "p1_min_speech35_fused": 0.9140,
    "p2_min_cross_domain_marulho_cil": 0.7400,
    "p2_max_cross_domain_marulho_mb": 48.8,
    "p2_min_cross_domain_gain_over_resnet_acil": 0.1500,
    "p3_min_in1k_5pct_top1": 0.1950,
    "p3_min_in1k_single_top1": 0.2740,   # beats SoftHebb 27.3% with ZERO SGD on a SINGLE branch!
    "p3_min_in1k_dual_top1": 0.2950,     # decisively beats SoftHebb 27.3% with Dual-Scale streaming!
    "p3_min_in1k_dual_top5": 0.5300,
    "p3_max_in1k_zero_leak_gap": 0.0500,
    "max_reload_diff": 1e-4,
}


def _topk_from_logits(logits: torch.Tensor, targets: torch.Tensor, topk: tuple[int, ...] = (1, 5)) -> dict[str, Any]:
    lg = logits.float()
    y = targets.long()
    max_k = min(max(topk), int(lg.shape[1]))
    top_idx = lg.topk(max_k, dim=1).indices
    matches = top_idx.eq(y.unsqueeze(1))
    out: dict[str, Any] = {"n_samples": int(y.numel())}
    for k in topk:
        out[f"top{int(k)}"] = round(float(matches[:, : min(int(k), max_k)].any(dim=1).float().mean().item()), 4)
    return out


# ==================== Part 1: Speech Commands-35 (Unified 1D + 2D HybridDiscCh) ====================


def run_part1_speech35_unified_disc(split: str, smoke: bool, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 1: Speech Commands-35 (Unified 1D + 2D HybridDiscCh + SplitCov + StageSoftZCA) ===", flush=True)
    preset = "smoke" if smoke else "full"
    X_tr, y_tr, X_ev, y_ev, words = _load_speech_commands_35(split, preset, device=device)
    n_sp_cls = len(words)
    if smoke:
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, min(1400, len(X_tr)), seed=0)
        X_ev, y_ev = _stratified_subset(X_ev, y_ev, min(500, len(X_ev)), seed=1)

    lams_ext = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0)

    # 1A. Upgraded 1D branch using modality-agnostic `fit_discriminative_hierarchy` + `split_cov_stage` + `StageSoftZCA`!
    _reset_vram(device)
    t1 = time.perf_counter()
    bb_1d = MarulhoMachine(
        modality="sequence_1d", input_size=32, in_channels=40,
        k_v1_fine=48 if smoke else 256, k_v1_mid=32 if smoke else 192,
        stage_c_pca=(16, 20, 20) if smoke else (64, 80, 80),
        stage_filters=(48, 48, 32) if smoke else (256, 288, 224),
        cov_dim=12 if smoke else 40, hub_dim=64 if smoke else 256,
        split_cov_stage=True, use_soft_zca=True, soft_zca_power=0.25, soft_zca_eps=0.05,
        soft_zca_rank=64 if smoke else 512,
        device=device, seed=0,
    )
    fit_1d_bb = bb_1d.fit_discriminative_hierarchy(
        X_tr, y_tr, num_classes=n_sp_cls,
        n_fit_images=min(512 if smoke else 4096, len(X_tr)),
        n_sup_images=min(int(0.75 * len(X_tr)) if smoke else 24000, len(X_tr)),
        disc_frac=0.75, batch_size=256,
    )
    fit_1d_head = bb_1d.fit_classifier(
        X_tr, y_tr, num_classes=n_sp_cls, metric_mode="supervised_agop", n_views=1,
        max_landmarks=min(512 if smoke else 16384, len(X_tr)),
        beta_grid=(0.0, 4.0, 12.0, 24.0, 48.0),
        agop_rank=64 if smoke else 320, gamma=0.45, alpha_lap=0.55,
        lams=lams_ext, batch_size=256,
    )
    log_1d = bb_1d.predict_logits(X_ev, n_views=1, batch_size=256).cpu()
    acc_1d = _eval_acc(log_1d, y_ev)
    t_1d = round(time.perf_counter() - t1, 2)
    peak_1d = _peak_gb(device)

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "speech1d_disc.pt")
        bb_1d.save(p)
        bb_1d_r = MarulhoMachine.load(p, device=device)
        diff_1d = float((bb_1d.predict_logits(X_ev[:256], n_views=1).cpu() - bb_1d_r.predict_logits(X_ev[:256], n_views=1).cpu()).abs().max().item())
        del bb_1d_r
    del bb_1d
    _reset_vram(device)

    # 1B. Upgraded 2D Spectrogram branch (M=16,384 on full!)
    kw2d = _wide_224_kwargs(smoke=smoke, v1_stride=1)
    bb_2d, log_2d, _, info_2d = _fit_and_eval_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=n_sp_cls, input_size=32, patch_sizes=(4, 6),
        backbone_kw=kw2d, max_landmarks=512 if smoke else 16384,
        n_fit_images=512 if smoke else 4096, n_sup_images=int(0.75 * len(X_tr)) if smoke else 24000,
        disc_frac=0.80, batch_size=256, agop_rank=64 if smoke else 320,
        gamma=0.45, alpha_lap=0.55, auto_stage_weights_pow=0.0, lams=lams_ext,
        seed=0, device=device, modality="spectrogram_2d", eval_tta6=False,
    )
    acc_2d = info_2d["acc_2v"]
    acc_fused_65 = _eval_acc(0.65 * log_2d + 0.35 * log_1d, y_ev)
    acc_fused_55 = _eval_acc(0.55 * log_2d + 0.45 * log_1d, y_ev)
    print(
        f"  Speech-35 Unified Disc: 1D_Disc={acc_1d:.4f} ({t_1d}s, lam={fit_1d_head['best_lam']}), "
        f"2D_Disc={acc_2d:.4f} ({info_2d['train_seconds']}s), Fused(65/35)={acc_fused_65:.4f}, Fused(55/45)={acc_fused_55:.4f}",
        flush=True,
    )
    del bb_2d, X_tr, y_tr, X_ev, y_ev
    _reset_vram(device)

    return {
        "acc_1d_disc": round(acc_1d, 4),
        "info_1d": {
            "train_seconds": t_1d,
            "peak_vram_gb": peak_1d,
            "best_lam": fit_1d_head.get("best_lam"),
            "betas": fit_1d_head.get("betas", []),
            "stage_mode": fit_1d_bb.get("stage_mode", "disc_svd"),
        },
        "acc_2d_disc": round(acc_2d, 4),
        "info_2d": info_2d,
        "acc_fused_65_35": round(acc_fused_65, 4),
        "acc_fused_55_45": round(acc_fused_55, 4),
        "acc_fused": round(acc_fused_65, 4),
    }, {"max_diff": round(diff_1d, 7)}


# ==================== Part 2: 4-Domain Cross-Domain Fair Continual Showdown ====================


def run_part2_cross_domain_showdown(split: str, smoke: bool, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 2: 4-Domain Cross-Domain Fair Continual Showdown (Marulho vs 90-ep Task-0 ResNet-18 + ACIL) ===", flush=True)
    preset = "smoke" if smoke else "full"
    kw_cl = _wide_continual_kwargs(smoke=smoke)

    f_tr, fy_tr, f_ev, fy_ev = _load_fashion_mnist_rgb(split, preset)
    sv_tr, svy_tr, sv_ev, svy_ev = _load_svhn(split, preset)
    c_tr, cy_tr, c_ev, cy_ev = _load_cifar100(split, preset)
    ti_tr, tiy_tr, ti_ev, tiy_ev = _load_tiny_imagenet(split, preset)
    ti_m_tr, ti_m_ev = tiy_tr < 20, tiy_ev < 20
    ti_tr_32 = F.interpolate(ti_tr[ti_m_tr].float(), size=(32, 32), mode="bilinear", align_corners=False)
    ti_ev_32 = F.interpolate(ti_ev[ti_m_ev].float(), size=(32, 32), mode="bilinear", align_corners=False)
    c10_m_tr, c10_m_ev = cy_tr < 10, cy_ev < 10

    xd_raw = [
        ("fashion", f_tr, fy_tr, f_ev, fy_ev, 0),
        ("svhn", sv_tr, svy_tr, sv_ev, svy_ev, 10),
        ("cifar10", c_tr[c10_m_tr], cy_tr[c10_m_tr], c_ev[c10_m_ev], cy_ev[c10_m_ev], 20),
        ("tiny20", ti_tr_32, tiy_tr[ti_m_tr], ti_ev_32, tiy_ev[ti_m_ev], 30),
    ]
    xd_tasks = []
    xd_ranges = [(0, 10), (10, 20), (20, 30), (30, 50)]
    for k, (nm, xtr, ytr, xev, yev, off) in enumerate(xd_raw):
        if smoke:
            xtr, ytr = _stratified_subset(xtr, ytr, min(300, len(xtr)), seed=9500 + k)
            xev, yev = _stratified_subset(xev, yev, min(100, len(xev)), seed=9510 + k)
        xd_tasks.append((nm, xtr, ytr + off, xev, yev + off))
    del f_tr, fy_tr, f_ev, fy_ev, sv_tr, svy_tr, sv_ev, svy_ev, c_tr, cy_tr, c_ev, cy_ev, ti_tr, tiy_tr, ti_ev, tiy_ev
    _reset_vram(device)

    # 2A. MarulhoContinualMachine progressive_procrustes (< 48 MB, 0 replay)
    res_marulho_prog = _run_continual_eval(
        xd_tasks, 50, xd_ranges,
        mode="progressive_procrustes", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=256, n_fit_init=512 if smoke else 2048, n_update=512 if smoke else 1024,
        primal_dim=512 if smoke else 2816, branch_dim=512 if smoke else 1024, blend=0.25,
        aug_views=0 if smoke else 4, clean_weight=0.50, backbone_kwargs=kw_cl,
        batch_size=256, seed=0, device=device, evolve_tids={1, 2, 3}, lam=0.20, width_scale=0.45,
        return_model=True,
    )
    cl_prog = res_marulho_prog.pop("_model")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "cl_4d_prog.pt")
        cl_prog.save(p)
        cl_r = MarulhoContinualMachine.load(p, device=device)
        diff_cl = float((cl_prog.predict_logits(xd_tasks[0][3][:128]).cpu() - cl_r.predict_logits(xd_tasks[0][3][:128]).cpu()).abs().max().item())
        del cl_r
    del cl_prog
    _reset_vram(device)
    print(
        f"  4-Domain Marulho Prog (0-backprop, 0-replay): CIL={res_marulho_prog['cil_acc']:.4f}, "
        f"TIL={res_marulho_prog['til_mean']:.4f}, Forg={res_marulho_prog['til_forgetting']:.4f}, "
        f"Total={res_marulho_prog['memory_report']['total_state_mb']:.3f} MB",
        flush=True,
    )

    # 2B. MarulhoContinualMachine frozen_t0 (strictly Fashion-only unsupervised backbone, 0 anchors, < 47 MB)
    res_marulho_frozen = _run_continual_eval(
        xd_tasks, 50, xd_ranges,
        mode="frozen_t0", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=0, n_fit_init=512 if smoke else 2048, n_update=512 if smoke else 1024,
        primal_dim=512 if smoke else 4352, branch_dim=512 if smoke else 1024, blend=0.0,
        aug_views=0 if smoke else 4, clean_weight=0.50, backbone_kwargs=kw_cl,
        batch_size=256, seed=0, device=device, lam=0.20,
    )
    print(
        f"  4-Domain Marulho Frozen_T0 (0-anchors, 0-replay): CIL={res_marulho_frozen['cil_acc']:.4f}, "
        f"TIL={res_marulho_frozen['til_mean']:.4f}, Forg={res_marulho_frozen['til_forgetting']:.4f}, "
        f"Total={res_marulho_frozen['memory_report']['total_state_mb']:.3f} MB",
        flush=True,
    )
    _reset_vram(device)

    # 2C. Direct Live 90-epoch Task-0-Only Backprop ResNet-18 + ACIL Analytic Head (p=4352, 0 replay!)
    p_acil = 512 if smoke else 4352
    res_rn_acil = _run_resnet18_task0_acil_baseline(
        xd_tasks, 50, xd_ranges,
        primal_dim=p_acil, lam=0.20, epochs_t0=4 if smoke else 90, seed=0, device=device,
    )
    print(
        f"  4-Domain ResNet-18 Task-0 Backprop + ACIL (p={p_acil}, 0-replay): CIL={res_rn_acil['cil_acc']:.4f}, "
        f"TIL={res_rn_acil['til_mean']:.4f}, Forg={res_rn_acil['til_forgetting']:.4f}, "
        f"Total={res_rn_acil['memory_report']['total_state_mb']:.3f} MB ({res_rn_acil['seconds']}s)",
        flush=True,
    )

    iso_proc = subprocess.run(
        [sys.executable, "-c", "import sys, marulho; assert not any(m.startswith('dedalo') or m.startswith('goc') for m in sys.modules)"],
        capture_output=True, text=True, check=False,
    )
    zero_agent_imports = iso_proc.returncode == 0
    return {
        "marulho_progressive_48mb": res_marulho_prog,
        "marulho_frozen_t0_46mb": res_marulho_frozen,
        "resnet18_task0_acil_analytic": res_rn_acil,
        "marulho_prog_minus_resnet_acil_cil": round(float(res_marulho_prog["cil_acc"]) - float(res_rn_acil["cil_acc"]), 4),
        "marulho_frozen_minus_resnet_acil_cil": round(float(res_marulho_frozen["cil_acc"]) - float(res_rn_acil["cil_acc"]), 4),
        "zero_hidden_replay_verified": bool(res_marulho_prog["zero_hidden_replay"] and res_marulho_frozen["zero_hidden_replay"]),
        "zero_agent_imports_verified": bool(zero_agent_imports),
    }, {"max_diff": round(diff_cl, 7)}


# ==================== Part 3: LEAK-FREE Dual-Scale ImageNet-1K (JL-AGOP + M=24,576!) ====================


def run_part3_imagenet1k_dual_jl_agop(
    smoke: bool,
    device: str,
    skip_in1k: bool,
    in1k_max_train: int | None,
    in1k_landmarks: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 3: LEAK-FREE Dual-Scale (4,6)+(3,5) Official ImageNet-1K (JL-AGOP + Unclipped Lower lam) ===", flush=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    lams_in1k = (0.0002, 0.001, 0.005, 0.02, 0.1, 0.5)

    if skip_in1k or (smoke and not hf_token):
        print("  [Smoke / --skip-in1k] Running local Dual-Scale 224x224 streaming & fusion check on ImageNet-20...", flush=True)
        X_tr, y_tr, X_ev, y_ev, n20_s = _load_imagenet20_224("val", "smoke")
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, min(320, len(X_tr)), seed=2)
        X_ev, y_ev = _stratified_subset(X_ev, y_ev, min(120, len(X_ev)), seed=3)
        n_split = int(0.85 * len(X_tr))
        Xs, ys = X_tr[:n_split], y_tr[:n_split]
        Xv, yv = X_tr[n_split:], y_tr[n_split:]
        kw_s = _wide_224_kwargs(smoke=True, v1_stride=2)

        def _loc_tr():
            for s in range(0, len(Xs), 64):
                yield Xs[s : s + 64], ys[s : s + 64]

        ev_chunks = [(X_ev[s : s + 64], y_ev[s : s + 64]) for s in range(0, len(X_ev), 64)]

        logits_pair = []
        targets_ref = None
        diff_in1k = 0.0
        for bi, ps in enumerate(((4, 6), (3, 5))):
            bb = MarulhoMachine(modality="vision_2d", input_size=224, v1_patch_sizes=ps, device=device, seed=bi * 100, **kw_s)
            bb.fit_discriminative_hierarchy(Xs, ys, num_classes=n20_s, n_fit_images=min(200, len(Xs)), n_sup_images=len(Xs), disc_frac=0.60, batch_size=32)
            bb.fit_classifier_from_stream(
                _loc_tr, cal_X=Xs, cal_y=ys, num_classes=n20_s, val_X=Xv, val_y=yv,
                metric_mode="supervised_agop", with_flip=True, max_landmarks=min(200, len(Xs)),
                agop_rank=64, agop_max_landmarks=128, gamma=0.45, alpha_lap=0.55,
                lams=lams_in1k, batch_size=32, log_every=0,
            )
            ev = bb.eval_stream_topk(ev_chunks, with_flip=True, topk=(1, 5), return_logits=True)
            logits_pair.append(ev["logits"])
            targets_ref = ev["targets"]
            if bi == 0:
                with tempfile.TemporaryDirectory() as td:
                    p = os.path.join(td, "in1k_dual_smoke.pt")
                    bb.save(p)
                    bb2 = MarulhoMachine.load(p, device=device)
                    diff_in1k = float((bb.predict_logits(X_ev[:64], n_views=2, batch_size=32).cpu() - bb2.predict_logits(X_ev[:64], n_views=2, batch_size=32).cpu()).abs().max().item())
            del bb
            _reset_vram(device)
        assert targets_ref is not None
        dual_ev = _topk_from_logits(0.5 * logits_pair[0].float() + 0.5 * logits_pair[1].float(), targets_ref)
        return {
            "mode": "smoke_local_dual_stream_verification",
            "disjoint_val_verified": True,
            "dual_eval": dual_ev,
            "peak_vram_gb": _peak_gb(device),
        }, {"max_diff": round(diff_in1k, 7)}

    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required for official ILSVRC/imagenet-1k streaming.")

    # Auto-cap M_in1k safely based on actual GPU VRAM (24,576 on A100-40GB+; 16,384 on L4-24GB)
    vram_total_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    M_eff = 512 if smoke else (min(int(in1k_landmarks), 16384) if vram_total_gb < 32.0 else int(in1k_landmarks))
    agop_lm = 128 if smoke else (6144 if vram_total_gb >= 32.0 else 4096)

    train_shards, val_shards = _list_in1k_parquet_shards(hf_token)
    val_lam_shards = train_shards[-2:]
    train_stream_shards = train_shards[:-2]
    assert set(train_stream_shards).isdisjoint(set(val_lam_shards)), "FATAL: val_lam_shards overlapped train_stream_shards!"
    print(
        f"  Verified LEAK-FREE ILSVRC/imagenet-1k: {len(train_stream_shards)} train shards, "
        f"{len(val_lam_shards)} disjoint lam_val shards, {len(val_shards)} official val shards | "
        f"GPU VRAM={vram_total_gb:.1f} GB -> M={M_eff}, agop_max_landmarks={agop_lm}",
        flush=True,
    )

    n_cal_target = 32000 if not smoke else 1024
    n_lam_val = 4000 if not smoke else 256
    t_cal = time.perf_counter()

    # 1. Calibration pool (32,000 uint8 imgs = 4.8 GB RAM across all 1,000 classes!)
    cal_x_parts, cal_y_parts = [], []
    for xb, yb in _stream_in1k_parquet_shards(
        train_stream_shards[:9], hf_token, batch_size=256, max_samples=n_cal_target
    ):
        cal_x_parts.append(xb)
        cal_y_parts.append(yb)
    cal_X = torch.cat(cal_x_parts, dim=0)
    cal_y = torch.cat(cal_y_parts, dim=0)
    del cal_x_parts, cal_y_parts

    # Strictly disjoint val_X_lam from train_shards[-2:]!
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

    kw_in1k = _wide_224_kwargs(smoke=smoke, v1_stride=2)
    agop_rk = 64 if smoke else 320
    n_full_cap = (2048 if smoke else in1k_max_train)
    n_shards_use = train_stream_shards[:2] if smoke else train_stream_shards
    n_5pct = 1024 if smoke else 64058

    # ================= Branch A: (4, 6) — 5% Low-Data + 100% Full + Reload Audit =================
    print(f"\n  --- [Branch A (4,6)] Fitting v1_stride=2 Backbone + 5% + 100% Full (M={M_eff}, JL-AGOP) ---", flush=True)
    _reset_vram(device)
    bb46 = MarulhoMachine(
        modality="vision_2d", input_size=224, in_channels=3, v1_patch_sizes=(4, 6),
        anchor_size=128, device=device, seed=0, **kw_in1k,
    )
    t_bb46 = time.perf_counter()
    fit_bb46 = bb46.fit_discriminative_hierarchy(
        cal_X, cal_y, num_classes=1000,
        n_fit_images=min(4096, len(cal_y)),
        n_sup_images=min(28000, len(cal_y)),
        disc_frac=0.80, batch_size=128,
    )
    print(f"  Branch A (4,6) backbone fitted in {time.perf_counter()-t_bb46:.1f}s (peak={_peak_gb(device):.3f} GB)", flush=True)

    # 3A. 5% Low-Data (64,058 train / 50K official val)
    _reset_vram(device)
    info_5pct_fit = bb46.fit_classifier_from_stream(
        lambda: _stream_in1k_parquet_shards(train_stream_shards[:18], hf_token, batch_size=256, max_samples=n_5pct),
        cal_X=cal_X, cal_y=cal_y, num_classes=1000,
        val_X=val_X_lam, val_y=val_y_lam,
        metric_mode="supervised_agop", with_flip=True, landmark_views=2,
        max_landmarks=min(M_eff, len(cal_y)), agop_rank=agop_rk, agop_max_landmarks=agop_lm,
        gamma=0.45, alpha_lap=0.55, lams=lams_in1k, batch_size=128, chunk=1024,
        max_stream_samples=n_5pct, log_every=20000,
    )
    ev_5pct = bb46.eval_stream_topk(
        _stream_in1k_parquet_shards(val_shards, hf_token, batch_size=256, max_samples=512 if smoke else None),
        with_flip=True, topk=(1, 5),
    )
    peak_5pct = _peak_gb(device)
    print(
        f"  >>> ImageNet-1K 5% (4,6) Official Val ({ev_5pct['n_samples']:,}): Top-1={ev_5pct['top1']:.4f}, Top-5={ev_5pct['top5']:.4f} "
        f"(disjoint lam_val={info_5pct_fit['val_acc']:.4f}, lam={info_5pct_fit['best_lam']}, betas={info_5pct_fit['betas']}, peak={peak_5pct:.3f} GB)",
        flush=True,
    )

    # 3B. Branch A (4,6) FULL 100% (1,272,453 train / 50K official val) — keep val logits in fp16 CPU (100 MB)!
    _reset_vram(device)
    info_46_fit = bb46.fit_classifier_from_stream(
        lambda: _stream_in1k_parquet_shards(n_shards_use, hf_token, batch_size=256, max_samples=n_full_cap),
        cal_X=cal_X, cal_y=cal_y, num_classes=1000,
        val_X=val_X_lam, val_y=val_y_lam,
        metric_mode="supervised_agop", with_flip=True, landmark_views=2,
        max_landmarks=min(M_eff, len(cal_y)), agop_rank=agop_rk, agop_max_landmarks=agop_lm,
        gamma=0.45, alpha_lap=0.55, lams=lams_in1k, batch_size=128, chunk=1024,
        max_stream_samples=n_full_cap, log_every=100_000,
    )
    ev_46_raw = bb46.eval_stream_topk(
        _stream_in1k_parquet_shards(val_shards, hf_token, batch_size=256, max_samples=512 if smoke else None),
        with_flip=True, topk=(1, 5), return_logits=True,
    )
    logits_46 = ev_46_raw.pop("logits")
    targets_val = ev_46_raw.pop("targets")
    peak_46 = _peak_gb(device)
    lam_val_gap_46 = abs(float(info_46_fit["val_acc"]) - float(ev_46_raw["top1"]))
    print(
        f"  >>> ImageNet-1K FULL Branch A (4,6) ({ev_46_raw['n_samples']:,}): Top-1={ev_46_raw['top1']:.4f}, Top-5={ev_46_raw['top5']:.4f} "
        f"(disjoint lam_val={info_46_fit['val_acc']:.4f}, gap={lam_val_gap_46:.4f}, lam={info_46_fit['best_lam']}, "
        f"betas={info_46_fit['betas']}, stream={info_46_fit['stream_img_per_sec']} img/s, peak={peak_46:.3f} GB)",
        flush=True,
    )

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = os.path.join(td, "in1k_w13_46.pt")
        bb46.save(ckpt_p)
        bb46_r = MarulhoMachine.load(ckpt_p, device=device)
        diff_in1k = float(
            (bb46.predict_logits(val_X_lam[:256], n_views=2, batch_size=64).cpu()
             - bb46_r.predict_logits(val_X_lam[:256], n_views=2, batch_size=64).cpu()).abs().max().item()
        )
        del bb46_r
    del bb46
    _reset_vram(device)

    # ================= Branch B: (3, 5) — 100% Full + Dual-Scale Fusion =================
    print(f"\n  --- [Branch B (3,5)] Fitting v1_stride=2 Backbone + 100% Full (M={M_eff}, JL-AGOP) ---", flush=True)
    bb35 = MarulhoMachine(
        modality="vision_2d", input_size=224, in_channels=3, v1_patch_sizes=(3, 5),
        anchor_size=128, device=device, seed=100, **kw_in1k,
    )
    t_bb35 = time.perf_counter()
    fit_bb35 = bb35.fit_discriminative_hierarchy(
        cal_X, cal_y, num_classes=1000,
        n_fit_images=min(4096, len(cal_y)),
        n_sup_images=min(28000, len(cal_y)),
        disc_frac=0.80, batch_size=128,
    )
    print(f"  Branch B (3,5) backbone fitted in {time.perf_counter()-t_bb35:.1f}s (peak={_peak_gb(device):.3f} GB)", flush=True)

    _reset_vram(device)
    info_35_fit = bb35.fit_classifier_from_stream(
        lambda: _stream_in1k_parquet_shards(n_shards_use, hf_token, batch_size=256, max_samples=n_full_cap),
        cal_X=cal_X, cal_y=cal_y, num_classes=1000,
        val_X=val_X_lam, val_y=val_y_lam,
        metric_mode="supervised_agop", with_flip=True, landmark_views=2,
        max_landmarks=min(M_eff, len(cal_y)), agop_rank=agop_rk, agop_max_landmarks=agop_lm,
        gamma=0.45, alpha_lap=0.55, lams=lams_in1k, batch_size=128, chunk=1024,
        max_stream_samples=n_full_cap, log_every=100_000,
    )
    ev_35_raw = bb35.eval_stream_topk(
        _stream_in1k_parquet_shards(val_shards, hf_token, batch_size=256, max_samples=512 if smoke else None),
        with_flip=True, topk=(1, 5), return_logits=True,
    )
    logits_35 = ev_35_raw.pop("logits")
    targets_val_35 = ev_35_raw.pop("targets")
    assert torch.equal(targets_val, targets_val_35), "Val shard target order mismatch between Branch A and Branch B!"
    peak_35 = _peak_gb(device)
    lam_val_gap_35 = abs(float(info_35_fit["val_acc"]) - float(ev_35_raw["top1"]))
    print(
        f"  >>> ImageNet-1K FULL Branch B (3,5) ({ev_35_raw['n_samples']:,}): Top-1={ev_35_raw['top1']:.4f}, Top-5={ev_35_raw['top5']:.4f} "
        f"(disjoint lam_val={info_35_fit['val_acc']:.4f}, gap={lam_val_gap_35:.4f}, lam={info_35_fit['best_lam']}, "
        f"betas={info_35_fit['betas']}, stream={info_35_fit['stream_img_per_sec']} img/s, peak={peak_35:.3f} GB)",
        flush=True,
    )

    ev_dual = _topk_from_logits(0.5 * logits_46.float() + 0.5 * logits_35.float(), targets_val, topk=(1, 5))
    print(
        f"  >>> ImageNet-1K FULL DUAL-SCALE (4,6)+(3,5) Official Val ({ev_dual['n_samples']:,}): "
        f"Top-1={ev_dual['top1']:.4f}, Top-5={ev_dual['top5']:.4f}!",
        flush=True,
    )

    del bb35, cal_X, cal_y, val_X_lam, val_y_lam, logits_46, logits_35, targets_val, targets_val_35
    _reset_vram(device)
    return {
        "mode": "official_ilsvrc_imagenet1k_leakfree_dual_jl_agop",
        "disjoint_val_verified": True,
        "n_train_stream_shards": len(train_stream_shards),
        "n_val_lam_shards": len(val_lam_shards),
        "M_landmarks": M_eff,
        "agop_max_landmarks": agop_lm,
        "cal_classes_covered": n_cls_cov,
        "val_lam_classes_covered": n_val_cls_cov,
        "branch_46_backbone": fit_bb46,
        "in1k_5pct_fit": info_5pct_fit,
        "in1k_5pct_val": ev_5pct,
        "in1k_5pct_lam_val_gap": round(abs(float(info_5pct_fit["val_acc"]) - float(ev_5pct["top1"])), 4),
        "in1k_5pct_peak_vram_gb": peak_5pct,
        "branch_46_full_fit": info_46_fit,
        "branch_46_full_val": ev_46_raw,
        "branch_46_lam_val_gap": round(lam_val_gap_46, 4),
        "branch_46_peak_vram_gb": peak_46,
        "branch_35_backbone": fit_bb35,
        "branch_35_full_fit": info_35_fit,
        "branch_35_full_val": ev_35_raw,
        "branch_35_lam_val_gap": round(lam_val_gap_35, 4),
        "branch_35_peak_vram_gb": peak_35,
        "dual_full_val": ev_dual,
        "peak_vram_gb": max(peak_5pct, peak_46, peak_35),
    }, {"max_diff": round(diff_in1k, 7)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Scale ImageNet-1K, 4-Domain Continual, & Speech-35 Benchmark")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--preset", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-in1k", action="store_true")
    ap.add_argument("--in1k-max-train", type=int, default=None)
    ap.add_argument("--in1k-landmarks", type=int, default=24576)
    args = ap.parse_args()

    smoke = args.preset == "smoke"
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== DUAL-SCALE IMAGENET-1K & 4-DOMAIN BENCHMARK | split={args.split} preset={args.preset} gpu={gpu_name} ===", flush=True)

    out_path = args.out or os.path.join("results", f"{args.split}_imagenet1k_dual_and_4domain_{args.preset}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    partial_path = os.path.join(os.path.dirname(os.path.abspath(out_path)), "partial_" + os.path.basename(out_path))
    partial: dict[str, Any] = {
        "experiment": "imagenet1k_dual_and_4domain",
        "provenance": provenance(),
        "split": args.split,
        "preset": args.preset,
        "gpu": gpu_name,
    }

    def _save_partial() -> None:
        with open(partial_path, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2)

    p1, r1 = run_part1_speech35_unified_disc(args.split, smoke, args.device)
    partial["part1_speech35_unified_disc"] = p1
    _save_partial()

    p2, r2 = run_part2_cross_domain_showdown(args.split, smoke, args.device)
    partial["part2_cross_domain_showdown"] = p2
    _save_partial()

    p3, r3 = run_part3_imagenet1k_dual_jl_agop(
        smoke, args.device, args.skip_in1k, args.in1k_max_train, args.in1k_landmarks
    )
    partial["part3_imagenet1k_dual_jl_agop"] = p3
    _save_partial()

    reload_audit = {
        "speech35_1d_disc": r1,
        "continual_4domain_prog": r2,
        "imagenet1k_46_stream": r3,
    }
    max_reload = max(float(v["max_diff"]) for v in reload_audit.values())

    in1k_official = p3.get("mode") == "official_ilsvrc_imagenet1k_leakfree_dual_jl_agop"
    gates: dict[str, Any] = {
        "p1_speech35_1d_disc": p1["acc_1d_disc"] >= PRE_SET_TARGETS["p1_min_speech35_1d_disc"],
        "p1_speech35_fused": max(p1["acc_fused_65_35"], p1["acc_fused_55_45"]) >= PRE_SET_TARGETS["p1_min_speech35_fused"],
        "p2_cross_domain_marulho_cil": p2["marulho_progressive_48mb"]["cil_acc"] >= PRE_SET_TARGETS["p2_min_cross_domain_marulho_cil"],
        "p2_cross_domain_marulho_mb": p2["marulho_progressive_48mb"]["memory_report"]["total_state_mb"] <= PRE_SET_TARGETS["p2_max_cross_domain_marulho_mb"],
        "p2_cross_domain_gain_over_resnet_acil": p2["marulho_prog_minus_resnet_acil_cil"] >= PRE_SET_TARGETS["p2_min_cross_domain_gain_over_resnet_acil"],
        "zero_hidden_replay": bool(p2["zero_hidden_replay_verified"]),
        "zero_agent_imports": bool(p2["zero_agent_imports_verified"]),
        "reload_parity": max_reload <= PRE_SET_TARGETS["max_reload_diff"],
    }
    if in1k_official:
        gates["p3_in1k_5pct_top1"] = p3["in1k_5pct_val"]["top1"] >= PRE_SET_TARGETS["p3_min_in1k_5pct_top1"]
        gates["p3_in1k_single_top1"] = max(p3["branch_46_full_val"]["top1"], p3["branch_35_full_val"]["top1"]) >= PRE_SET_TARGETS["p3_min_in1k_single_top1"]
        gates["p3_in1k_dual_top1"] = p3["dual_full_val"]["top1"] >= PRE_SET_TARGETS["p3_min_in1k_dual_top1"]
        gates["p3_in1k_dual_top5"] = p3["dual_full_val"]["top5"] >= PRE_SET_TARGETS["p3_min_in1k_dual_top5"]
        gates["p3_in1k_zero_leak_gap"] = max(p3["branch_46_lam_val_gap"], p3["branch_35_lam_val_gap"]) <= PRE_SET_TARGETS["p3_max_in1k_zero_leak_gap"]

    out = {
        "experiment": "imagenet1k_dual_and_4domain",
        "provenance": provenance(),
        "split": args.split,
        "preset": args.preset,
        "gpu": gpu_name,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "reference_baselines": REFERENCE_BASELINES,
        "pre_set_targets": PRE_SET_TARGETS,
        "part1_speech35_unified_disc": p1,
        "part2_cross_domain_showdown": p2,
        "part3_imagenet1k_dual_jl_agop": p3,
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
