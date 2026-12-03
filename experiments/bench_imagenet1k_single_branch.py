"""Single-Branch ImageNet-1K Benchmark: Marulho Paper-1 Consolidated Machine Benchmark — Single-Branch (Milestone 14).

Strictly ZERO backpropagation, ZERO LLMs, ZERO pretrained weights, ZERO task templates,
ZERO hidden replay (`stored_tr_chunks` banned), and ZERO `dedalo` imports!

Consolidated Paper-1 `marulho` architecture:
  - Fused fp16 Tensor-Core `F.conv2d` + Custom Triton Kernel 6 (`fused_lcn_crelu`) + zero-copy 1x1 projections
  - Batched fp32 TF32 `LowRankRFM` AGOP matmuls + exact fp64 KRR/beta-selection
  - `HybridDiscCh` (`fit_discriminative_hierarchy`: closed-form SVD(W_ridge) + PCA QR inter-stage channel projection,
    ZERO extra inference FLOPs!)
  - Multi-scale spatial pyramids (`rich_pyramid=True`) + Dedicated 6th Second-Order Covariance Stage (`split_cov_stage=True`)
  - Unsupervised `StageSoftZCA` spectral hypersphere whitening (`pow=0.25, eps=0.05, rank=512`) + calibrated `gamma=0.6`
  - Single-pass O(N * M) constant-VRAM `fit_classifier_from_stream` for 1,281,167-image official ImageNet-1K!

Benchmark Suite (`--split test --preset full` on Colab A100/L4):
  Part 1: Full 50K/10K CIFAR-100 Ceiling Breakthrough (3 seeds: Single (4,6), Dual (4,6)+(3,5), Seed-0 Triple (4,6)+(3,5)+(5,7),
          both clean 2-view & Gentle TTA-6, plus wall-clock speedup vs Wall 9/10).
  Part 2: High-Res 224x224 ImageNet-20 & ImageNet-100 (`HybridDiscCh + SoftZCA + RichPyr + CovStage`, Peak VRAM <= 2.80 GB audit,
          full & 5% low-data).
  Part 3: Official 224x224 ImageNet-1K (`ILSVRC/imagenet-1k`, 1,000 classes, 1,281,167 train / 50,000 official val):
          5% low-data (64,058 train) AND 100% full single-pass streaming (1,281,167 train) Top-1 & Top-5, throughput, & peak VRAM!
          (Reads `HF_TOKEN` strictly from environment variable; never logs or saves token!)
  Part 4: Speech Commands-35 (`spectrogram_2d` `HybridDiscCh + SoftZCA + RichPyr + CovStage` + 1D temporal fusion, full & 5%).
  Part 5: Strictly Byte-Matched Zero-Replay Continual Vision (`MarulhoContinualMachine`, Split-CIFAR-100 < 49 MB / < 67 MB,
          4-Domain Cross-Domain < 48.8 MB) + Exact Reload Parity <= 1e-4 + Zero-Agent-Imports & Zero-Hidden-Replay Audit.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments._datasets import (  # noqa: E402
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
from experiments.bench_continual_byte_matched import (  # noqa: E402
    _run_continual_eval,
)
from marulho import MarulhoContinualMachine, MarulhoMachine, provenance  # noqa: E402


REFERENCE_BASELINES: dict[str, Any] = {
    "prior_l4_single_branch": {
        "source": "archived pre-split L4 reference (NVIDIA L4, test split)",
        "cifar100_single_46_clean": 0.6090,
        "cifar100_dual_3seed": 0.6257,
        "cifar100_triple_3seed": 0.6251,
        "cifar100_resnet18_45ep": 0.7108,
        "in20_224_full": 0.7147,
        "in20_224_5pct_3seed": 0.5157,
        "in20_224_resnet18_full": 0.8048,
        "in20_224_resnet18_5pct": 0.3614,
        "in20_224_peak_vram_gb": 3.573,
        "in100_224_full": 0.4574,
        "in100_224_5pct": 0.2538,
        "in100_224_resnet18_5pct": 0.1056,
        "in100_224_peak_vram_gb": 3.830,
        "speech35_full_fused": 0.8873,
        "speech35_5pct_fused_3seed": 0.8012,
        "split_cifar100_compact_49mb": 0.5031,
        "split_cifar100_compact_67mb": 0.5156,
        "split_cifar100_derpp512": 0.2187,
        "split_cifar100_derpp2000": 0.3738,
        "cross_domain_compact_48mb_3seed": 0.7480,
        "cross_domain_derpp512_3seed": 0.6254,
        "cross_domain_derpp2000_3seed": 0.7071,
    }
}

PRE_SET_TARGETS: dict[str, float] = {
    "p1_min_cifar100_single_2v": 0.6400,
    "p1_min_cifar100_dual_3seed": 0.6600,
    "p1_min_cifar100_dual_tta6_3seed": 0.6650,
    "p2_max_224_peak_vram_gb": 2.80,
    "p2_min_in20_224_full": 0.7450,
    "p2_min_in100_224_full": 0.5000,
    "p3_min_in1k_5pct_top1": 0.1200,
    "p3_min_in1k_full_top1": 0.2200,
    "p3_min_in1k_full_top5": 0.4200,
    "p3_max_in1k_peak_vram_gb": 4.50,
    "p4_min_speech35_full_fused": 0.8950,
    "p5_max_compact_under_derpp512_mb": 49.0,
    "p5_min_compact_split_cifar100_acc": 0.4950,
    "p5_min_compact_cross_domain_acc": 0.7350,
    "max_reload_diff": 1e-4,
}


def _eval_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=1).cpu() == y.cpu()).float().mean().item())


def _peak_gb(device: str) -> float:
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / float(1024 ** 3), 3)
    return 0.0


def _reset_vram(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _wide_cifar_kwargs(smoke: bool = False) -> dict[str, Any]:
    if smoke:
        return {
            "k_v1_fine": 64, "k_v1_mid": 48,
            "stage_c_pca": (24, 32, 32, 32), "stage_filters": (64, 64, 64, 48),
            "cov_dim": 16, "hub_dim": 64,
            "split_cov_stage": True, "rich_pyramid": True,
            "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 64,
        }
    return {
        "k_v1_fine": 384, "k_v1_mid": 256,
        "stage_c_pca": (80, 96, 96, 96), "stage_filters": (320, 384, 384, 256),
        "cov_dim": 56, "hub_dim": 256,
        "split_cov_stage": True, "rich_pyramid": True,
        "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 512,
    }


def _wide_224_kwargs(smoke: bool = False, v1_stride: int = 2) -> dict[str, Any]:
    if smoke:
        return {
            "v1_stride": v1_stride,
            "k_v1_fine": 48, "k_v1_mid": 32,
            "stage_c_pca": (24, 24, 24, 24), "stage_filters": (48, 48, 48, 32),
            "cov_dim": 16, "hub_dim": 64,
            "split_cov_stage": True, "rich_pyramid": True,
            "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 64,
        }
    return {
        "v1_stride": v1_stride,
        "k_v1_fine": 256, "k_v1_mid": 192,
        "stage_c_pca": (64, 80, 80, 80), "stage_filters": (256, 288, 288, 224),
        "cov_dim": 40, "hub_dim": 256,
        "split_cov_stage": True, "rich_pyramid": True,
        "use_soft_zca": True, "soft_zca_power": 0.25, "soft_zca_eps": 0.05, "soft_zca_rank": 512,
    }


def _wide_continual_kwargs(smoke: bool = False) -> dict[str, Any]:
    if smoke:
        return {
            "k_v1_fine": 48, "k_v1_mid": 32,
            "stage_c_pca": (16, 16, 16, 16), "stage_filters": (48, 48, 48, 32),
            "cov_dim": 12, "hub_dim": 64,
        }
    return {
        "k_v1_fine": 256, "k_v1_mid": 192,
        "stage_c_pca": (64, 64, 64, 64), "stage_filters": (224, 256, 256, 192),
        "cov_dim": 40, "hub_dim": 128,
    }


def _fit_and_eval_single_branch(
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
        "best_lam": fit_head.get("best_lam"),
        "stage_mode": fit_bb.get("stage_mode", "zca_smeans"),
    }
    return bb, logits_2v, logits_tta6, info


# ==================== Official ILSVRC/imagenet-1k Multi-Threaded Parquet Streamer ====================


def _decode_in1k_jpeg_224(raw_bytes: bytes) -> np.ndarray:
    """Decode one JPEG to standard ILSVRC 256-short-side -> 224x224 center-crop uint8 [3, 224, 224]."""
    from PIL import Image

    im = Image.open(io.BytesIO(raw_bytes))
    if im.mode != "RGB":
        im = im.convert("RGB")
    w, h = im.size
    short = min(w, h)
    if short != 256:
        scale = 256.0 / float(max(1, short))
        nw = max(224, int(round(w * scale)))
        nh = max(224, int(round(h * scale)))
        im = im.resize((nw, nh), Image.BILINEAR)
    w2, h2 = im.size
    left = max(0, (w2 - 224) // 2)
    top = max(0, (h2 - 224) // 2)
    im = im.crop((left, top, left + 224, top + 224))
    arr = np.asarray(im, dtype=np.uint8)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _list_in1k_parquet_shards(hf_token: str) -> tuple[list[str], list[str]]:
    import urllib.request

    req = urllib.request.Request(
        "https://huggingface.co/api/datasets/ILSVRC/imagenet-1k",
        headers={"Authorization": f"Bearer {hf_token}"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        meta = json.loads(r.read().decode("utf-8"))
    sibs = sorted(s["rfilename"] for s in meta.get("siblings", []))
    tr = [f for f in sibs if f.startswith("data/train-") and f.endswith(".parquet")]
    va = [f for f in sibs if f.startswith("data/validation-") and f.endswith(".parquet")]
    return tr, va


def _download_parquet_shard(shard_name: str, out_dir: str, hf_token: str) -> str:
    """Download one Parquet shard cleanly using huggingface_hub (retries handled) without caching 150 GB."""
    from huggingface_hub import hf_hub_download

    for attempt in range(4):
        try:
            local_p = hf_hub_download(
                repo_id="ILSVRC/imagenet-1k",
                filename=shard_name,
                repo_type="dataset",
                token=hf_token,
                local_dir=out_dir,
            )
            return local_p
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {shard_name}: {e}") from e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Unreachable download failure for {shard_name}")


def _stream_in1k_parquet_shards(
    shards: list[str],
    hf_token: str,
    batch_size: int = 256,
    decode_workers: int = 8,
    max_samples: int | None = None,
    delete_after_read: bool = True,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Prefetching multi-threaded Parquet shard streamer (< 2 GB transient disk, constant RAM)."""
    import pyarrow.parquet as pq

    tmp_dir = tempfile.mkdtemp(prefix="marulho_in1k_shards_")
    n_yielded = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as dl_pool, concurrent.futures.ThreadPoolExecutor(
            max_workers=decode_workers
        ) as dec_pool:
            # Prefetch up to 2 shards ahead
            futs: list[tuple[str, concurrent.futures.Future[str]]] = []
            idx_next = 0
            while idx_next < min(2, len(shards)):
                sn = shards[idx_next]
                futs.append((sn, dl_pool.submit(_download_parquet_shard, sn, tmp_dir, hf_token)))
                idx_next += 1

            while futs:
                sn, fut = futs.pop(0)
                local_p = fut.result()
                if idx_next < len(shards) and (max_samples is None or n_yielded < max_samples):
                    sn_n = shards[idx_next]
                    futs.append((sn_n, dl_pool.submit(_download_parquet_shard, sn_n, tmp_dir, hf_token)))
                    idx_next += 1

                tbl = pq.read_table(local_p, columns=["image", "label"])
                img_col = tbl.column("image").to_pylist()
                lbl_col = tbl.column("label").to_pylist()
                del tbl
                if delete_after_read:
                    try:
                        os.remove(local_p)
                    except OSError:
                        pass

                n_rows = len(lbl_col)
                for s in range(0, n_rows, batch_size):
                    if max_samples is not None and n_yielded >= max_samples:
                        break
                    e = min(n_rows, s + batch_size)
                    if max_samples is not None and (n_yielded + (e - s)) > max_samples:
                        e = s + (max_samples - n_yielded)
                    raw_list = [img_col[i]["bytes"] for i in range(s, e)]
                    arrs = list(dec_pool.map(_decode_in1k_jpeg_224, raw_list))
                    X_b = torch.from_numpy(np.stack(arrs, axis=0))  # [B, 3, 224, 224] uint8
                    y_b = torch.tensor(lbl_col[s:e], dtype=torch.long)
                    n_yielded += int(y_b.shape[0])
                    yield X_b, y_b
                del img_col, lbl_col
                if max_samples is not None and n_yielded >= max_samples:
                    break
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ==================== Part 1: CIFAR-100 Ceiling Breakthrough ====================


def run_part1_cifar100(split: str, smoke: bool, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 1: CIFAR-100 50K/10K Ceiling Breakthrough (HybridDiscCh + RichPyr + CovStage + SoftZCA) ===", flush=True)
    preset = "smoke" if smoke else "full"
    X_tr, y_tr, X_ev, y_ev = _load_cifar100(split, preset)
    if smoke:
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, min(2000, len(X_tr)), seed=0)
        X_ev, y_ev = _stratified_subset(X_ev, y_ev, min(800, len(X_ev)), seed=1)

    kw = _wide_cifar_kwargs(smoke=smoke)
    M = 1024 if smoke else 16384
    n_fit = 512 if smoke else 4096
    n_sup = int(X_tr.shape[0]) if smoke else 24000
    agop_rk = 64 if smoke else 320
    seeds = (0,) if smoke else (0, 1, 2)
    gamma, alpha_lap = 0.6, 0.55

    per_seed: list[dict[str, Any]] = []
    reload_audit_p1: dict[str, Any] = {}

    for seed in seeds:
        print(f"  [Seed {seed}] Fitting Branch A (4,6) + Branch B (3,5)...", flush=True)
        bb_a, log_a_2v, log_a_6v, info_a = _fit_and_eval_single_branch(
            X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(4, 6),
            backbone_kw=kw, max_landmarks=M, n_fit_images=n_fit, n_sup_images=n_sup,
            disc_frac=0.75, batch_size=256, agop_rank=agop_rk, gamma=gamma, alpha_lap=alpha_lap,
            seed=seed, device=device, eval_tta6=True, tta_pad=2,
        )
        print(f"    Branch A (4,6): 2v={info_a['acc_2v']:.4f} tta6={info_a['acc_tta6']:.4f} ({info_a['train_seconds']}s)", flush=True)

        if seed == 0:
            # Exact reload parity audit on 256 samples (both 2-view & TTA-6)
            with tempfile.TemporaryDirectory() as td:
                ckpt_p = os.path.join(td, "p1_branch_a.pt")
                bb_a.save(ckpt_p)
                bb_r = MarulhoMachine.load(ckpt_p, device=device)
                d_2v = float((bb_a.predict_logits(X_ev[:256], n_views=2).cpu() - bb_r.predict_logits(X_ev[:256], n_views=2).cpu()).abs().max().item())
                d_6v = float((bb_a.predict_logits_tta6(X_ev[:256], pad=2).cpu() - bb_r.predict_logits_tta6(X_ev[:256], pad=2).cpu()).abs().max().item())
                reload_audit_p1 = {"max_diff_2v": round(d_2v, 7), "max_diff_tta6": round(d_6v, 7)}
                del bb_r
        del bb_a
        _reset_vram(device)

        bb_b, log_b_2v, log_b_6v, info_b = _fit_and_eval_single_branch(
            X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(3, 5),
            backbone_kw=kw, max_landmarks=M, n_fit_images=n_fit, n_sup_images=n_sup,
            disc_frac=0.75, batch_size=256, agop_rank=agop_rk, gamma=gamma, alpha_lap=alpha_lap,
            seed=seed + 11, device=device, eval_tta6=True, tta_pad=2,
        )
        print(f"    Branch B (3,5): 2v={info_b['acc_2v']:.4f} tta6={info_b['acc_tta6']:.4f} ({info_b['train_seconds']}s)", flush=True)
        del bb_b
        _reset_vram(device)

        dual_2v = _eval_acc(0.5 * log_a_2v + 0.5 * log_b_2v, y_ev)
        dual_6v = _eval_acc(0.5 * log_a_6v + 0.5 * log_b_6v, y_ev)
        entry: dict[str, Any] = {
            "seed": seed,
            "branch_46": info_a,
            "branch_35": info_b,
            "dual_2v": round(dual_2v, 4),
            "dual_tta6": round(dual_6v, 4),
        }

        if seed == 0:
            bb_c, log_c_2v, log_c_6v, info_c = _fit_and_eval_single_branch(
                X_tr, y_tr, X_ev, y_ev, num_classes=100, input_size=32, patch_sizes=(5, 7),
                backbone_kw=kw, max_landmarks=M, n_fit_images=n_fit, n_sup_images=n_sup,
                disc_frac=0.75, batch_size=256, agop_rank=agop_rk, gamma=gamma, alpha_lap=alpha_lap,
                seed=seed + 23, device=device, eval_tta6=True, tta_pad=2,
            )
            del bb_c
            _reset_vram(device)
            tri_2v = _eval_acc((log_a_2v + log_b_2v + log_c_2v) / 3.0, y_ev)
            tri_6v = _eval_acc((log_a_6v + log_b_6v + log_c_6v) / 3.0, y_ev)
            entry["branch_57"] = info_c
            entry["triple_2v"] = round(tri_2v, 4)
            entry["triple_tta6"] = round(tri_6v, 4)
            print(
                f"    Seed 0 Dual: 2v={dual_2v:.4f} tta6={dual_6v:.4f} | Triple (4,6)+(3,5)+(5,7): 2v={tri_2v:.4f} tta6={tri_6v:.4f}",
                flush=True,
            )
        else:
            print(f"    Seed {seed} Dual: 2v={dual_2v:.4f} tta6={dual_6v:.4f}", flush=True)
        per_seed.append(entry)

    res = {
        "n_train": int(X_tr.shape[0]),
        "n_eval": int(X_ev.shape[0]),
        "max_landmarks": M,
        "per_seed": per_seed,
        "single_46_2v_stats": _stats([e["branch_46"]["acc_2v"] for e in per_seed]),
        "single_46_tta6_stats": _stats([e["branch_46"]["acc_tta6"] for e in per_seed]),
        "dual_2v_stats": _stats([e["dual_2v"] for e in per_seed]),
        "dual_tta6_stats": _stats([e["dual_tta6"] for e in per_seed]),
        "seed0_triple_2v": per_seed[0].get("triple_2v"),
        "seed0_triple_tta6": per_seed[0].get("triple_tta6"),
        "gain_vs_prior_single": round(per_seed[0]["branch_46"]["acc_2v"] - 0.6090, 4),
        "gain_vs_prior_dual": round(_stats([e["dual_2v"] for e in per_seed])["mean"] - 0.6257, 4),
    }
    return res, reload_audit_p1


# ==================== Part 2: 224x224 ImageNet-20 & ImageNet-100 (< 2.8 GB VRAM!) ====================


def run_part2_imagenet224(split: str, smoke: bool, device: str) -> dict[str, Any]:
    print("\n=== Part 2: 224x224 ImageNet-20 & ImageNet-100 (HybridDiscCh + SoftZCA + <= 2.80 GB VRAM) ===", flush=True)
    preset = "smoke" if smoke else "full"
    kw = _wide_224_kwargs(smoke=smoke, v1_stride=2)
    agop_rk = 64 if smoke else 320
    bs = 32 if smoke else 48

    # 2A: ImageNet-20 224x224
    X20_tr, y20_tr, X20_ev, y20_ev, n20_cls = _load_imagenet20_224(split, preset)
    if smoke:
        X20_tr, y20_tr = _stratified_subset(X20_tr, y20_tr, min(400, len(X20_tr)), seed=0)
        X20_ev, y20_ev = _stratified_subset(X20_ev, y20_ev, min(160, len(X20_ev)), seed=1)

    bb20, _, _, info20 = _fit_and_eval_single_branch(
        X20_tr, y20_tr, X20_ev, y20_ev, num_classes=n20_cls, input_size=224, patch_sizes=(4, 6),
        backbone_kw=kw, max_landmarks=512 if smoke else 10240,
        n_fit_images=256 if smoke else 3072, n_sup_images=int(X20_tr.shape[0]),
        disc_frac=0.75, batch_size=bs, agop_rank=agop_rk, gamma=0.6, alpha_lap=0.55,
        seed=0, device=device, eval_tta6=True, tta_pad=8,
    )
    print(f"  ImageNet-20 224x224 Full: 2v={info20['acc_2v']:.4f} tta6={info20['acc_tta6']:.4f} peak_vram={info20['peak_vram_gb']:.3f} GB", flush=True)
    del bb20
    _reset_vram(device)

    # ImageNet-20 5% Low-Data (3 seeds in full, 1 in smoke)
    n20_5 = max(n20_cls * 4, int(round(0.05 * len(X20_tr)))) if not smoke else min(200, len(X20_tr))
    in20_5pct_accs = []
    for sd in ((0,) if smoke else (0, 1, 2)):
        Xs, ys = _stratified_subset(X20_tr, y20_tr, n20_5, seed=100 + sd)
        bb_s, _, _, inf_s = _fit_and_eval_single_branch(
            Xs, ys, X20_ev, y20_ev, num_classes=n20_cls, input_size=224, patch_sizes=(4, 6),
            backbone_kw=kw, max_landmarks=int(Xs.shape[0]),
            n_fit_images=int(Xs.shape[0]), n_sup_images=int(Xs.shape[0]),
            disc_frac=0.50, batch_size=bs, agop_rank=min(agop_rk, 256), gamma=0.6, alpha_lap=0.55,
            seed=sd, device=device, eval_tta6=False,
        )
        in20_5pct_accs.append(inf_s["acc_2v"])
        del bb_s
        _reset_vram(device)
    print(f"  ImageNet-20 224x224 5% Low-Data: {_stats(in20_5pct_accs)}", flush=True)
    del X20_tr, y20_tr, X20_ev, y20_ev
    _reset_vram(device)

    # 2B: ImageNet-100 224x224
    X100_tr, y100_tr, X100_ev, y100_ev, n100_cls = _load_imagenet100_224(split, preset)
    if smoke:
        X100_tr, y100_tr = _stratified_subset(X100_tr, y100_tr, min(500, len(X100_tr)), seed=0)
        X100_ev, y100_ev = _stratified_subset(X100_ev, y100_ev, min(200, len(X100_ev)), seed=1)

    bb100, _, _, info100 = _fit_and_eval_single_branch(
        X100_tr, y100_tr, X100_ev, y100_ev, num_classes=n100_cls, input_size=224, patch_sizes=(4, 6),
        backbone_kw=kw, max_landmarks=512 if smoke else 12288,
        n_fit_images=256 if smoke else 3072, n_sup_images=int(X100_tr.shape[0]) if smoke else 24000,
        disc_frac=0.75, batch_size=bs, agop_rank=agop_rk, gamma=0.6, alpha_lap=0.55,
        seed=0, device=device, eval_tta6=True, tta_pad=8,
    )
    print(f"  ImageNet-100 224x224 Full: 2v={info100['acc_2v']:.4f} tta6={info100['acc_tta6']:.4f} peak_vram={info100['peak_vram_gb']:.3f} GB", flush=True)
    del bb100
    _reset_vram(device)

    # ImageNet-100 5% Low-Data
    n100_5 = max(n100_cls * 4, int(round(0.05 * len(X100_tr)))) if not smoke else min(250, len(X100_tr))
    X100_5, y100_5 = _stratified_subset(X100_tr, y100_tr, n100_5, seed=42)
    bb100_5, _, _, info100_5 = _fit_and_eval_single_branch(
        X100_5, y100_5, X100_ev, y100_ev, num_classes=n100_cls, input_size=224, patch_sizes=(4, 6),
        backbone_kw=kw, max_landmarks=int(X100_5.shape[0]),
        n_fit_images=min(2048, int(X100_5.shape[0])), n_sup_images=int(X100_5.shape[0]),
        disc_frac=0.50, batch_size=bs, agop_rank=min(agop_rk, 256), gamma=0.6, alpha_lap=0.55,
        seed=0, device=device, eval_tta6=False,
    )
    print(f"  ImageNet-100 224x224 5% Low-Data: 2v={info100_5['acc_2v']:.4f}", flush=True)
    del bb100_5, X100_tr, y100_tr, X100_ev, y100_ev, X100_5, y100_5
    _reset_vram(device)

    return {
        "imagenet20_224_full": info20,
        "imagenet20_224_5pct": _stats(in20_5pct_accs),
        "imagenet100_224_full": info100,
        "imagenet100_224_5pct": info100_5,
        "max_224_peak_vram_gb": max(float(info20["peak_vram_gb"]), float(info100["peak_vram_gb"])),
    }


# ==================== Part 3: Official 224x224 ImageNet-1K (1,281,167 Train / 50,000 Val!) ====================


def run_part3_imagenet1k(
    smoke: bool,
    device: str,
    skip_in1k: bool = False,
    in1k_max_train: int | None = None,
    in1k_landmarks: int = 12288,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 3: Official 224x224 ImageNet-1K (ILSVRC/imagenet-1k, 1,000 Classes, Zero Backprop!) ===", flush=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    if skip_in1k or (smoke and not hf_token):
        # Local smoke verification of the exact `fit_classifier_from_stream` + `eval_stream_topk` pipeline on ImageNet-20 224x224!
        print("  [Smoke/Local Stream Audit] Verifying O(N*M) streaming pipeline on 224x224 ImageNet-20 subset...", flush=True)
        X_tr, y_tr, X_ev, y_ev, n20_cls = _load_imagenet20_224("val", "smoke")
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, min(320, len(X_tr)), seed=7)
        X_ev, y_ev = _stratified_subset(X_ev, y_ev, min(160, len(X_ev)), seed=8)
        kw = _wide_224_kwargs(smoke=True, v1_stride=4)
        _reset_vram(device)
        bb = MarulhoMachine(modality="vision_2d", input_size=224, in_channels=3, device=device, seed=0, **kw)
        bb.fit_discriminative_hierarchy(X_tr, y_tr, num_classes=n20_cls, n_fit_images=128, n_sup_images=len(X_tr), disc_frac=0.75, batch_size=32)

        def _stream_tr():
            for s in range(0, len(X_tr), 32):
                yield X_tr[s : s + 32], y_tr[s : s + 32]

        st_info = bb.fit_classifier_from_stream(
            _stream_tr, cal_X=X_tr, cal_y=y_tr, num_classes=n20_cls, val_X=X_ev[:64], val_y=y_ev[:64],
            max_landmarks=min(256, len(X_tr)), agop_rank=32, gamma=0.6, alpha_lap=0.55, batch_size=32, log_every=0,
        )
        ev_info = bb.eval_stream_topk([(X_ev[s : s + 32], y_ev[s : s + 32]) for s in range(0, len(X_ev), 32)], with_flip=True, topk=(1, 5))
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "in1k_smoke.pt")
            bb.save(p)
            bb2 = MarulhoMachine.load(p, device=device)
            diff = float((bb.predict_logits(X_ev[:64], n_views=2, batch_size=32).cpu() - bb2.predict_logits(X_ev[:64], n_views=2, batch_size=32).cpu()).abs().max().item())
        return {
            "mode": "smoke_local_stream_verification",
            "stream_fit": st_info,
            "stream_eval": ev_info,
            "peak_vram_gb": _peak_gb(device),
        }, {"max_diff": round(diff, 7)}

    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required for official ILSVRC/imagenet-1k streaming.")

    train_shards, val_shards = _list_in1k_parquet_shards(hf_token)
    print(f"  Verified ILSVRC/imagenet-1k Parquet shards: {len(train_shards)} train, {len(val_shards)} validation", flush=True)

    # 1. Gather calibration subset from train_shards[:6] and strictly DISJOINT lambda-val from train_shards[-2:]!
    n_cal_target = 18000 if not smoke else 1024
    n_lam_val = 2500 if not smoke else 256
    train_stream_shards = train_shards[:-2] if len(train_shards) > 4 else train_shards[:-1]
    val_lam_shards = train_shards[-2:] if len(train_shards) > 4 else train_shards[-1:]
    t_cal = time.perf_counter()
    cal_x_parts, cal_y_parts = [], []
    for xb, yb in _stream_in1k_parquet_shards(
        train_stream_shards[:6], hf_token, batch_size=256, max_samples=n_cal_target
    ):
        cal_x_parts.append(xb)
        cal_y_parts.append(yb)
    cal_X = torch.cat(cal_x_parts, dim=0)
    cal_y = torch.cat(cal_y_parts, dim=0)
    del cal_x_parts, cal_y_parts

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
    print(
        f"  Calibration pool ready: cal={len(cal_y)} ({n_cls_cov}/1000 classes), disjoint lam_val={len(val_y_lam)} ({time.perf_counter()-t_cal:.1f}s)",
        flush=True,
    )

    # 2. Fit Wide 224x224 MarulhoMachine (v1_stride=4 -> 1.07 GB VRAM, ~2,500+ img/s on A100!) with HybridDiscCh + SoftZCA!
    _reset_vram(device)
    kw_in1k = _wide_224_kwargs(smoke=smoke, v1_stride=4)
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
        n_fit_images=min(3072, len(cal_y)),
        n_sup_images=len(cal_y),
        disc_frac=0.75,
        batch_size=128,
    )
    print(f"  ImageNet-1K MarulhoMachine backbone fitted in {time.perf_counter()-t_bb:.1f}s (peak={_peak_gb(device):.3f} GB)", flush=True)

    M_in1k = 512 if smoke else min(int(in1k_landmarks), len(cal_y))
    agop_rk = 64 if smoke else 320

    # 3A. ImageNet-1K 5% Low-Data (64,058 train images -> first 16 shards!)
    n_5pct = 1024 if smoke else 64058
    print(f"\n  --- [Part 3A] ImageNet-1K 5% Low-Data ({n_5pct:,} train / 50,000 official val, M={M_in1k}) ---", flush=True)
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
        gamma=0.6,
        alpha_lap=0.55,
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
        f"  >>> ImageNet-1K 5% Official Val ({ev_5pct['n_samples']:,} imgs): Top-1={ev_5pct['top1']:.4f}, Top-5={ev_5pct['top5']:.4f}, peak={peak_5pct:.3f} GB",
        flush=True,
    )

    # 3B. ImageNet-1K FULL Single-Pass Streaming (strictly disjoint from val_lam_shards!)
    n_full_cap = (2048 if smoke else in1k_max_train)
    n_shards_use = train_stream_shards[:2] if smoke else train_stream_shards
    print(f"\n  --- [Part 3B] ImageNet-1K FULL 100% Single-Pass Streaming ({len(n_shards_use)} shards, M={M_in1k}) ---", flush=True)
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
        gamma=0.6,
        alpha_lap=0.55,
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
    print(
        f"  >>> ImageNet-1K FULL Official Val ({ev_full['n_samples']:,} imgs): Top-1={ev_full['top1']:.4f}, Top-5={ev_full['top5']:.4f}, "
        f"stream={info_full_fit['stream_img_per_sec']} img/s, peak={peak_full:.3f} GB",
        flush=True,
    )

    # Exact reload parity audit on 256 calibration val images
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = os.path.join(td, "in1k_full.pt")
        bb.save(ckpt_p)
        bb_r = MarulhoMachine.load(ckpt_p, device=device)
        diff_in1k = float(
            (
                bb.predict_logits(val_X_lam[:256], n_views=2, batch_size=64).cpu()
                - bb_r.predict_logits(val_X_lam[:256], n_views=2, batch_size=64).cpu()
            ).abs().max().item()
        )
        del bb_r

    del bb, cal_X, cal_y, val_X_lam, val_y_lam
    _reset_vram(device)
    return {
        "mode": "official_ilsvrc_imagenet1k_parquet_stream",
        "cal_classes_covered": n_cls_cov,
        "backbone_fit": fit_bb,
        "in1k_5pct_fit": info_5pct_fit,
        "in1k_5pct_val": ev_5pct,
        "in1k_5pct_peak_vram_gb": peak_5pct,
        "in1k_full_fit": info_full_fit,
        "in1k_full_val": ev_full,
        "in1k_full_peak_vram_gb": peak_full,
        "peak_vram_gb": max(peak_5pct, peak_full),
    }, {"max_diff": round(diff_in1k, 7)}


# ==================== Part 4: Speech Commands-35 (HybridDiscCh 2D + 1D Fusion) ====================


def run_part4_speech35(split: str, smoke: bool, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 4: Speech Commands-35 (HybridDiscCh 2D Spectrogram + SoftZCA + 1D Fusion) ===", flush=True)
    preset = "smoke" if smoke else "full"
    X_tr, y_tr, X_ev, y_ev, words = _load_speech_commands_35(split, preset, device=device)
    n_sp_cls = len(words)
    if smoke:
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, min(1400, len(X_tr)), seed=0)
        X_ev, y_ev = _stratified_subset(X_ev, y_ev, min(500, len(X_ev)), seed=1)

    # 1. Wide 1D temporal branch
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
        max_landmarks=min(512 if smoke else 12288, len(X_tr)), agop_rank=64 if smoke else 320, batch_size=256,
    )
    log_1d = bb_1d.predict_logits(X_ev, n_views=1, batch_size=256).cpu()
    acc_1d = _eval_acc(log_1d, y_ev)
    del bb_1d
    _reset_vram(device)

    # 2. Wide 2D Spectrogram HybridDiscCh + RichPyr + CovStage + SoftZCA!
    kw2d = _wide_224_kwargs(smoke=smoke, v1_stride=1)
    bb_2d, log_2d, _, info_2d = _fit_and_eval_single_branch(
        X_tr, y_tr, X_ev, y_ev, num_classes=n_sp_cls, input_size=32, patch_sizes=(4, 6),
        backbone_kw=kw2d, max_landmarks=512 if smoke else 12288,
        n_fit_images=512 if smoke else 4096, n_sup_images=int(X_tr.shape[0]) if smoke else 24000,
        disc_frac=0.75, batch_size=256, agop_rank=64 if smoke else 320, gamma=0.6, alpha_lap=0.55,
        seed=0, device=device, modality="spectrogram_2d", eval_tta6=False,
    )
    acc_2d = info_2d["acc_2v"]
    acc_fused = _eval_acc(0.65 * log_2d + 0.35 * log_1d, y_ev)
    print(f"  Speech-35 Full: 1D={acc_1d:.4f}, 2D_DiscSoftZCA={acc_2d:.4f}, Fused={acc_fused:.4f}", flush=True)

    # Reload parity audit on 2D spectrogram branch
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "speech2d.pt")
        bb_2d.save(p)
        bb_r = MarulhoMachine.load(p, device=device)
        diff_sp = float((bb_2d.predict_logits(X_ev[:256], n_views=1).cpu() - bb_r.predict_logits(X_ev[:256], n_views=1).cpu()).abs().max().item())
        del bb_r
    del bb_2d
    _reset_vram(device)

    return {
        "n_train": int(X_tr.shape[0]),
        "n_eval": int(X_ev.shape[0]),
        "acc_1d": round(acc_1d, 4),
        "acc_2d_disc_softzca": round(acc_2d, 4),
        "acc_fused": round(acc_fused, 4),
        "info_2d": info_2d,
    }, {"max_diff": round(diff_sp, 7)}


# ==================== Part 5: Byte-Matched Zero-Replay Continual Learning & Audits ====================


def run_part5_continual_and_audits(split: str, smoke: bool, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Part 5: Strictly Byte-Matched Zero-Replay Continual Vision (`MarulhoContinualMachine`) ===", flush=True)
    preset = "smoke" if smoke else "full"
    kw_cl = _wide_continual_kwargs(smoke=smoke)

    # 5A: 10-Task Split-CIFAR-100 (< 49 MB DER++-512 budget!)
    X_tr, y_tr, X_ev, y_ev = _load_cifar100(split, preset)
    split_tasks = []
    split_ranges = [(10 * k, 10 * (k + 1)) for k in range(10)]
    for k, (c0, c1) in enumerate(split_ranges):
        mtr = (y_tr >= c0) & (y_tr < c1)
        mev = (y_ev >= c0) & (y_ev < c1)
        Xt_k, yt_k = X_tr[mtr], y_tr[mtr]
        Xe_k, ye_k = X_ev[mev], y_ev[mev]
        if smoke:
            Xt_k, yt_k = _stratified_subset(Xt_k, yt_k, min(200, len(Xt_k)), seed=9300 + k)
            Xe_k, ye_k = _stratified_subset(Xe_k, ye_k, min(80, len(Xe_k)), seed=9310 + k)
        split_tasks.append((f"c100_t{k}", Xt_k, yt_k, Xe_k, ye_k))

    _reset_vram(device)
    res_c100 = _run_continual_eval(
        split_tasks, 100, split_ranges,
        mode="frozen_t0", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=0, n_fit_init=512 if smoke else 2048, n_update=512 if smoke else 1024,
        primal_dim=512 if smoke else 4352, branch_dim=512 if smoke else 1024, blend=0.0,
        aug_views=0 if smoke else 4, clean_weight=0.50, backbone_kwargs=kw_cl,
        batch_size=256, seed=0, device=device, lam=0.20, return_model=True,
    )
    cl_c100 = res_c100.pop("_model")
    print(
        f"  Split-CIFAR-100 Compact: CIL={res_c100['cil_acc']:.4f}, TIL={res_c100['til_mean']:.4f}, "
        f"Forg={res_c100['til_forgetting']:.4f}, Total={res_c100['memory_report']['total_state_mb']:.3f} MB",
        flush=True,
    )

    # Reload parity audit on compact continual model
    X_chk = split_tasks[0][3][:128]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "cl_c100.pt")
        cl_c100.save(p)
        cl_r = MarulhoContinualMachine.load(p, device=device)
        diff_cl = float((cl_c100.predict_logits(X_chk).cpu() - cl_r.predict_logits(X_chk).cpu()).abs().max().item())
        del cl_r
    del cl_c100
    _reset_vram(device)

    # 5B: 4-Domain Cross-Domain Continual (< 48.8 MB DER++-512 budget!)
    f_tr, fy_tr, f_ev, fy_ev = _load_fashion_mnist_rgb(split, preset)
    sv_tr, svy_tr, sv_ev, svy_ev = _load_svhn(split, preset)
    ti_tr, tiy_tr, ti_ev, tiy_ev = _load_tiny_imagenet(split, preset)
    # Keep first 20 TinyImageNet classes cleanly and resize 64x64 -> 32x32 (matching Wall 8/9/10 4-domain protocol)
    ti_m_tr = tiy_tr < 20
    ti_m_ev = tiy_ev < 20
    ti_tr_32 = F.interpolate(ti_tr[ti_m_tr].float(), size=(32, 32), mode="bilinear", align_corners=False)
    ti_ev_32 = F.interpolate(ti_ev[ti_m_ev].float(), size=(32, 32), mode="bilinear", align_corners=False)
    c10_m_tr = y_tr < 10
    c10_m_ev = y_ev < 10
    xd_raw = [
        ("fashion", f_tr, fy_tr, f_ev, fy_ev, 0),
        ("svhn", sv_tr, svy_tr, sv_ev, svy_ev, 10),
        ("cifar10", X_tr[c10_m_tr], y_tr[c10_m_tr], X_ev[c10_m_ev], y_ev[c10_m_ev], 20),
        ("tiny20", ti_tr_32, tiy_tr[ti_m_tr], ti_ev_32, tiy_ev[ti_m_ev], 30),
    ]
    xd_tasks = []
    xd_ranges = [(0, 10), (10, 20), (20, 30), (30, 50)]
    for k, (nm, xtr, ytr, xev, yev, off) in enumerate(xd_raw):
        if smoke:
            xtr, ytr = _stratified_subset(xtr, ytr, min(300, len(xtr)), seed=9400 + k)
            xev, yev = _stratified_subset(xev, yev, min(100, len(xev)), seed=9410 + k)
        xd_tasks.append((nm, xtr, ytr + off, xev, yev + off))

    _reset_vram(device)
    res_4d = _run_continual_eval(
        xd_tasks, 50, xd_ranges,
        mode="progressive_procrustes", modality="vision_2d", input_size=32, in_channels=3,
        anchor_size=256, n_fit_init=512 if smoke else 2048, n_update=512 if smoke else 1024,
        primal_dim=512 if smoke else 2816, branch_dim=512 if smoke else 1024, blend=0.25,
        aug_views=0 if smoke else 4, clean_weight=0.50, backbone_kwargs=kw_cl,
        batch_size=256, seed=0, device=device, evolve_tids={1, 2, 3}, lam=0.20, width_scale=0.45,
    )
    print(
        f"  4-Domain Cross-Domain Compact Prog: CIL={res_4d['cil_acc']:.4f}, TIL={res_4d['til_mean']:.4f}, "
        f"Forg={res_4d['til_forgetting']:.4f}, Total={res_4d['memory_report']['total_state_mb']:.3f} MB",
        flush=True,
    )
    _reset_vram(device)

    # Zero-agent-imports isolation audit
    iso_proc = subprocess.run(
        [sys.executable, "-c", "import sys, marulho; assert not any(m.startswith('dedalo') or m.startswith('goc') for m in sys.modules)"],
        capture_output=True, text=True, check=False,
    )
    zero_agent_imports = iso_proc.returncode == 0

    return {
        "split_cifar100_compact_49mb": res_c100,
        "cross_domain_compact_48mb": res_4d,
        "zero_hidden_replay_verified": bool(res_c100["zero_hidden_replay"] and res_4d["zero_hidden_replay"]),
        "zero_agent_imports_verified": bool(zero_agent_imports),
    }, {"max_diff": round(diff_cl, 7)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-Branch ImageNet-1K & Multi-Domain Vision/Audio Benchmark")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--preset", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-in1k", action="store_true")
    ap.add_argument("--in1k-max-train", type=int, default=None)
    ap.add_argument("--in1k-landmarks", type=int, default=12288)
    args = ap.parse_args()

    smoke = args.preset == "smoke"
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== SINGLE-BRANCH IMAGENET-1K BENCHMARK | split={args.split} preset={args.preset} gpu={gpu_name} ===", flush=True)

    out_path = args.out or os.path.join("results", f"{args.split}_imagenet1k_single_branch_{args.preset}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    partial_path = os.path.join(os.path.dirname(os.path.abspath(out_path)), "partial_" + os.path.basename(out_path))
    partial: dict[str, Any] = {"experiment": "imagenet1k_single_branch", "provenance": provenance(), "split": args.split, "preset": args.preset, "gpu": gpu_name}

    def _save_partial(key: str, val: Any) -> None:
        partial[key] = val
        partial["elapsed_seconds"] = round(time.perf_counter() - t_start, 1)
        with open(partial_path, "w", encoding="utf-8") as pf:
            json.dump(partial, pf, indent=2)
        if os.path.isdir("/content"):
            try:
                shutil.copy2(partial_path, "/content/partial_imagenet1k_single_branch.json")
            except OSError:
                pass

    p1, r1 = run_part1_cifar100(args.split, smoke, args.device)
    _save_partial("part1_cifar100", p1)
    p2 = run_part2_imagenet224(args.split, smoke, args.device)
    _save_partial("part2_imagenet224", p2)
    p3, r3 = run_part3_imagenet1k(
        smoke, args.device, skip_in1k=args.skip_in1k,
        in1k_max_train=args.in1k_max_train, in1k_landmarks=args.in1k_landmarks,
    )
    _save_partial("part3_imagenet1k", p3)
    p4, r4 = run_part4_speech35(args.split, smoke, args.device)
    _save_partial("part4_speech35", p4)
    p5, r5 = run_part5_continual_and_audits(args.split, smoke, args.device)
    _save_partial("part5_continual_and_audits", p5)

    max_reload = max(
        float(r1.get("max_diff_2v", 0.0)),
        float(r1.get("max_diff_tta6", 0.0)),
        float(r3.get("max_diff", 0.0)),
        float(r4.get("max_diff", 0.0)),
        float(r5.get("max_diff", 0.0)),
    )

    in1k_full_val = p3.get("in1k_full_val", {})
    in1k_5pct_val = p3.get("in1k_5pct_val", {})
    gates = {
        "p1_cifar100_single_2v": p1["single_46_2v_stats"]["mean"] >= PRE_SET_TARGETS["p1_min_cifar100_single_2v"],
        "p1_cifar100_dual_3seed": p1["dual_2v_stats"]["mean"] >= PRE_SET_TARGETS["p1_min_cifar100_dual_3seed"],
        "p1_cifar100_dual_tta6_3seed": p1["dual_tta6_stats"]["mean"] >= PRE_SET_TARGETS["p1_min_cifar100_dual_tta6_3seed"],
        "p2_224_peak_vram_le_2p80gb": p2["max_224_peak_vram_gb"] <= PRE_SET_TARGETS["p2_max_224_peak_vram_gb"],
        "p2_in20_224_full": p2["imagenet20_224_full"]["acc_2v"] >= PRE_SET_TARGETS["p2_min_in20_224_full"],
        "p2_in100_224_full": p2["imagenet100_224_full"]["acc_2v"] >= PRE_SET_TARGETS["p2_min_in100_224_full"],
        "p3_in1k_5pct_top1": float(in1k_5pct_val.get("top1", 0.0)) >= PRE_SET_TARGETS["p3_min_in1k_5pct_top1"],
        "p3_in1k_full_top1": float(in1k_full_val.get("top1", 0.0)) >= PRE_SET_TARGETS["p3_min_in1k_full_top1"],
        "p3_in1k_full_top5": float(in1k_full_val.get("top5", 0.0)) >= PRE_SET_TARGETS["p3_min_in1k_full_top5"],
        "p3_in1k_peak_vram": float(p3.get("peak_vram_gb", 0.0)) <= PRE_SET_TARGETS["p3_max_in1k_peak_vram_gb"],
        "p4_speech35_full_fused": p4["acc_fused"] >= PRE_SET_TARGETS["p4_min_speech35_full_fused"],
        "p5_split_cifar100_compact_under_49mb": (
            p5["split_cifar100_compact_49mb"]["memory_report"]["total_state_mb"] <= PRE_SET_TARGETS["p5_max_compact_under_derpp512_mb"]
            and p5["split_cifar100_compact_49mb"]["cil_acc"] >= PRE_SET_TARGETS["p5_min_compact_split_cifar100_acc"]
        ),
        "p5_cross_domain_compact_under_49mb": (
            p5["cross_domain_compact_48mb"]["memory_report"]["total_state_mb"] <= PRE_SET_TARGETS["p5_max_compact_under_derpp512_mb"]
            and p5["cross_domain_compact_48mb"]["cil_acc"] >= PRE_SET_TARGETS["p5_min_compact_cross_domain_acc"]
        ),
        "p5_reload_and_purity_audit": (
            max_reload <= PRE_SET_TARGETS["max_reload_diff"]
            and p5["zero_hidden_replay_verified"]
            and p5["zero_agent_imports_verified"]
        ),
    }

    report = {
        "experiment": "imagenet1k_single_branch",
        "provenance": provenance(),
        "split": args.split,
        "preset": args.preset,
        "gpu": gpu_name,
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "reference_baselines": REFERENCE_BASELINES,
        "pre_set_targets": PRE_SET_TARGETS,
        "part1_cifar100": p1,
        "part2_imagenet224": p2,
        "part3_imagenet1k": p3,
        "part4_speech35": p4,
        "part5_continual_and_audits": p5,
        "reload_parity_audit": {
            "part1_cifar100": r1,
            "part3_in1k": r3,
            "part4_speech35": r4,
            "part5_continual": r5,
            "max_reload_diff": round(max_reload, 7),
        },
        "gates": gates,
        "gates_passed": sum(1 for v in gates.values() if v),
        "gates_total": len(gates),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    try:
        if os.path.exists(partial_path):
            os.remove(partial_path)
    except OSError:
        pass
    print(f"\nSaved report -> {out_path}", flush=True)
    print(f"GATES: {report['gates_passed']} / {report['gates_total']} PASS | max_reload_diff={max_reload:.7f} | total={report['total_seconds']}s", flush=True)
    for k, v in gates.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}", flush=True)
    print("BENCHMARK_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
