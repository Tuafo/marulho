"""Reviewer-Requested Paper-1 Controls Benchmark (`bench_paper1_reviewer_controls.py`).

Directly addresses the three empirical controls required to lock Paper 1:
  Part 1 — Matched-Head Closed-Form Baselines (CIFAR-100 & CIFAR-10):
      Evaluates (a) RanPAC-style random CReLU features, (b) Single-layer Coates-Ng ZCA,
      (c) 5-stage Unsupervised Marulho, and (d) 5-stage Discriminative Marulho — ALL plugged
      into the EXACT same `MarulhoMultiKernelHead` (leak-free `tr_idx`-only landmarks).
  Part 2 — Stronger Continual Learning Comparators (`B50`, Self-Supervised SimCLR Task-0, Byte-Matched):
      (a) Split-CIFAR-100 `B50` (50 base classes + 5x10 incremental, matching ACIL/RanPAC):
          Supervised 90-ep ResNet-18+ACIL vs Self-Supervised 100-ep SimCLR ResNet-18+ACIL
          vs `MarulhoContinualMachine(frozen_t0)` (both unsupervised Task-0 and discriminative Task-0).
      (b) Split-CIFAR-100 `B10` (5k Task-0 images) & 4-Domain Cross-Domain:
          Self-Supervised 100-ep SimCLR ResNet-18+ACIL (both full ~89 MB and compact < 48 MB)
          vs `MarulhoContinualMachine(frozen_t0)` (< 48 MB).
  Part 3 — Strictly Validation-Locked Protocol (`val` sweep -> single locked 3-seed `test` run):
      Selects `gamma`, `stage_weights`, and `disc_frac` strictly on a 45K/5K validation split
      (never touching `X_test`), then evaluates the locked configuration once across 3 seeds
      on untouched `X_test` for CIFAR-100 and CIFAR-10.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments._datasets import (
    ResNet18Vision,
    _compute_forgetting,
    _download_with_timeout,
    _load_cifar100,
    _load_fashion_mnist_rgb,
    _load_svhn,
    _load_tiny_imagenet,
    _stats,
)
from experiments.bench_continual_byte_matched import _run_continual_eval
from experiments.bench_imagenet1k_single_branch import _peak_gb, _reset_vram, _wide_continual_kwargs
from experiments.bench_vision_ablations_and_acil import _load_cifar10, _run_resnet18_task0_acil_baseline
from marulho import (
    ColorZCAPatchBank,
    MarulhoContinualMachine,
    MarulhoMachine,
    MarulhoMultiKernelHead,
    fused_row_l2_normalize,
    make_aug_view_2d,
    provenance,
)
from marulho.agop import _stratified_val_split
from marulho.stems import opponent_color_pyramid


def _eval_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=1).cpu() == y.cpu().long()).float().mean().item())


def _load_stl10(
    root: str = "data/stl10",
    max_unlabeled: int = 16000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Download & load official Stanford STL-10 (96x96 RGB: 5K train, 8K test, + unlabeled subset)."""
    import tarfile
    import numpy as np

    os.makedirs(root, exist_ok=True)
    bin_dir = os.path.join(root, "stl10_binary")
    if not os.path.exists(os.path.join(bin_dir, "train_X.bin")):
        tgz = os.path.join(root, "stl10_binary.tar.gz")
        if not os.path.exists(tgz):
            _download_with_timeout("https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz", tgz, timeout=30, retries=3, max_total_s=300.0)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(root)

    def _read_imgs(path: str, limit: int | None = None) -> torch.Tensor:
        count = -1 if limit is None else int(limit) * 3 * 96 * 96
        raw = np.fromfile(path, dtype=np.uint8, count=count)
        arr = raw.reshape(-1, 3, 96, 96).transpose(0, 1, 3, 2).copy()  # Stanford STL-10 is column-major!
        return torch.from_numpy(arr)  # uint8 [N, 3, 96, 96]

    def _read_lbls(path: str) -> torch.Tensor:
        return torch.from_numpy(np.fromfile(path, dtype=np.uint8).astype(np.int64) - 1)  # 1..10 -> 0..9

    X_tr = _read_imgs(os.path.join(bin_dir, "train_X.bin"))
    y_tr = _read_lbls(os.path.join(bin_dir, "train_y.bin"))
    X_te = _read_imgs(os.path.join(bin_dir, "test_X.bin"))
    y_te = _read_lbls(os.path.join(bin_dir, "test_y.bin"))
    X_un = _read_imgs(os.path.join(bin_dir, "unlabeled_X.bin"), limit=max_unlabeled)
    return X_tr, y_tr, X_te, y_te, X_un


def _train_eval_resnet18_supervised(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    num_classes: int,
    img_size: int,
    device: str,
    epochs: int = 90,
    seed: int = 0,
) -> dict[str, Any]:
    """Train from-scratch ResNet-18 with standard crop/flip augmentation + cosine LR."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device(device)
    net = ResNet18Vision(num_classes=num_classes, img_size=img_size).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    X_f = X_tr.float()
    if float(X_f[: min(32, len(X_f))].max().item()) > 1.5:
        X_f = X_f / 255.0
    X_te_f = X_te.float()
    if float(X_te_f[: min(32, len(X_te_f))].max().item()) > 1.5:
        X_te_f = X_te_f / 255.0
    n = int(X_f.shape[0])
    bs = min(128, max(32, n))
    pad = max(4, img_size // 8)
    H, W = int(X_f.shape[2]), int(X_f.shape[3])

    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            xb = X_f[idx].to(dev)
            yb = y_tr[idx].to(dev, dtype=torch.long)
            xp = F.pad(xb, (pad, pad, pad, pad), mode="reflect")
            dy = torch.randint(0, 2 * pad + 1, (len(idx),), device=dev)
            dx = torch.randint(0, 2 * pad + 1, (len(idx),), device=dev)
            ys = torch.arange(H, device=dev).view(1, H, 1) + dy.view(-1, 1, 1)
            xs = torch.arange(W, device=dev).view(1, 1, W) + dx.view(-1, 1, 1)
            bi = torch.arange(len(idx), device=dev).view(-1, 1, 1)
            xa = xp[bi, :, ys, xs].permute(0, 3, 1, 2).contiguous()
            fl = torch.rand((len(idx),), device=dev) < 0.5
            if bool(fl.any()):
                xa[fl] = torch.flip(xa[fl], dims=[3])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(net(xa), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

    net.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, int(X_te_f.shape[0]), 256):
            xb = X_te_f[s : s + 256].to(dev)
            lg = 0.5 * (net(xb) + net(torch.flip(xb, dims=[3])))
            preds.append(lg.argmax(dim=1).cpu())
    acc = float((torch.cat(preds) == y_te.cpu().long()).float().mean().item())
    return {"acc": round(acc, 4), "epochs": epochs, "seconds": round(time.perf_counter() - t0, 1)}


# ==================== Part 1 Helpers: RanPAC-style Random Features & Single-Layer Coates-Ng ====================


class _RandomPatchCReLUEncoder:
    """RanPAC-style zero-learning random Gaussian patch projection + CReLU spatial pyramid."""

    def __init__(self, n_filters: int = 384, patch_size: int = 6, device: str = "cuda", seed: int = 0) -> None:
        self.device = torch.device(device)
        g = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        w = torch.randn((int(n_filters), 3, int(patch_size), int(patch_size)), generator=g)
        w = w / w.flatten(1).norm(dim=1).clamp(min=1e-6).view(-1, 1, 1, 1)
        self.w = w.to(self.device)
        self.ps = int(patch_size)

    @torch.no_grad()
    def encode_stages(self, X: torch.Tensor, batch_size: int = 256, with_flip: bool = True) -> dict[str, list[torch.Tensor]]:
        def _enc_one(xb: torch.Tensor) -> torch.Tensor:
            xf = xb.to(self.device, dtype=torch.float32)
            if float(xf.max().item()) > 1.5:
                xf = xf / 255.0
            # Local patch mean/var contrast norm + random conv + CReLU + 4x4 pyramid
            xm = xf.mean(dim=1, keepdim=True)
            x2m = (xf * xf).mean(dim=1, keepdim=True)
            mu = F.avg_pool2d(xm, kernel_size=self.ps, stride=1)
            inv_std = (F.avg_pool2d(x2m, kernel_size=self.ps, stride=1) - mu * mu).clamp(min=0.0).add(0.01).rsqrt()
            w_sum = self.w.sum(dim=(1, 2, 3)).view(1, -1, 1, 1)
            z = (F.conv2d(xf, self.w, stride=1) - w_sum * mu) * inv_std
            act = torch.cat([F.relu(z - 0.25), F.relu(-z - 0.25)], dim=1)
            p4 = (0.5 * F.adaptive_avg_pool2d(act, (4, 4)) + 0.5 * F.adaptive_max_pool2d(act, (4, 4))).flatten(1)
            p2 = (0.5 * F.adaptive_avg_pool2d(act, (2, 2)) + 0.5 * F.adaptive_max_pool2d(act, (2, 2))).flatten(1)
            p1 = (0.5 * F.adaptive_avg_pool2d(act, (1, 1)) + 0.5 * F.adaptive_max_pool2d(act, (1, 1))).flatten(1)
            feat = torch.cat([p4, p2, p1], dim=1).clamp(min=0.0).sqrt()
            return fused_row_l2_normalize(feat).cpu()

        origs, flips = [], []
        for s in range(0, int(X.shape[0]), batch_size):
            xb = X[s : s + batch_size]
            origs.append(_enc_one(xb))
            if with_flip:
                flips.append(_enc_one(torch.flip(xb, dims=[3])))
        out: dict[str, list[torch.Tensor]] = {"orig": [torch.cat(origs, dim=0)]}
        if with_flip:
            out["flip"] = [torch.cat(flips, dim=0)]
        return out


class _CoatesNgSingleLayerEncoder:
    """Single-layer unsupervised Coates-Ng ZCA patch bank (multi-scale 4x4 + 6x6) + spatial pyramid."""

    def __init__(self, k_fine: int = 256, k_mid: int = 256, device: str = "cuda", seed: int = 0) -> None:
        self.device = torch.device(device)
        self.bank_fine = ColorZCAPatchBank(patch_size=4, n_filters=k_fine, alpha=0.25, zca_eps=0.08, seed=seed, device=device)
        self.bank_mid = ColorZCAPatchBank(patch_size=6, n_filters=k_mid, alpha=0.25, zca_eps=0.08, seed=seed + 1, device=device)

    @torch.no_grad()
    def fit(self, X: torch.Tensor, n_patches: int = 80_000) -> None:
        xf = X.float()
        if float(xf[: min(32, len(xf))].max().item()) > 1.5:
            xf = xf / 255.0
        self.bank_fine.fit(xf, n_patches=n_patches, iters=15)
        self.bank_mid.fit(xf, n_patches=n_patches, iters=15)

    @torch.no_grad()
    def encode_stages(self, X: torch.Tensor, batch_size: int = 256, with_flip: bool = True) -> dict[str, list[torch.Tensor]]:
        def _enc_one(xb: torch.Tensor) -> torch.Tensor:
            xf = xb.to(self.device, dtype=torch.float32)
            if float(xf.max().item()) > 1.5:
                xf = xf / 255.0
            af = self.bank_fine.dense_act(xf, stride=1)
            f4 = (0.5 * F.adaptive_avg_pool2d(af, (4, 4)) + 0.5 * F.adaptive_max_pool2d(af, (4, 4))).flatten(1)
            del af
            am = self.bank_mid.dense_act(xf, stride=1)
            m4 = (0.5 * F.adaptive_avg_pool2d(am, (4, 4)) + 0.5 * F.adaptive_max_pool2d(am, (4, 4))).flatten(1)
            del am
            pf = fused_row_l2_normalize(f4.float().clamp(min=0.0).sqrt())
            pm = fused_row_l2_normalize(m4.float().clamp(min=0.0).sqrt())
            gg = fused_row_l2_normalize(opponent_color_pyramid(xf))
            return fused_row_l2_normalize(torch.cat([pf, 0.85 * pm, 0.45 * gg], dim=1)).cpu()

        origs, flips = [], []
        for s in range(0, int(X.shape[0]), batch_size):
            xb = X[s : s + batch_size]
            origs.append(_enc_one(xb))
            if with_flip:
                flips.append(_enc_one(torch.flip(xb, dims=[3])))
        out: dict[str, list[torch.Tensor]] = {"orig": [torch.cat(origs, dim=0)]}
        if with_flip:
            out["flip"] = [torch.cat(flips, dim=0)]
        return out


def _part1_matched_head_baselines(
    X_tr_c100: torch.Tensor,
    y_tr_c100: torch.Tensor,
    X_te_c100: torch.Tensor,
    y_te_c100: torch.Tensor,
    X_tr_c10: torch.Tensor,
    y_tr_c10: torch.Tensor,
    X_te_c10: torch.Tensor,
    y_te_c10: torch.Tensor,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    print("\n================ PART 1: MATCHED-HEAD SIMPLE BASELINES (CIFAR-100 & CIFAR-10) ================", flush=True)
    M = 256 if smoke else 16384
    lams = (0.0005, 0.002, 0.01, 0.05, 0.25, 1.0)
    gamma = 0.50
    alpha_lap = 0.55
    n_patches = 4000 if smoke else 80000
    k_rf = 64 if smoke else 384
    k_cn = 48 if smoke else 256
    out: dict[str, Any] = {}

    for ds_name, X_tr, y_tr, X_te, y_te, n_cls in (
        ("cifar100", X_tr_c100, y_tr_c100, X_te_c100, y_te_c100, 100),
        ("cifar10", X_tr_c10, y_tr_c10, X_te_c10, y_te_c10, 10),
    ):
        ds_res: dict[str, Any] = {}
        # (a) RanPAC-style random features + same MarulhoMultiKernelHead
        t0 = time.perf_counter()
        rf = _RandomPatchCReLUEncoder(n_filters=k_rf, patch_size=6, device=device, seed=0)
        st_tr = rf.encode_stages(X_tr, batch_size=256, with_flip=True)
        st_te = rf.encode_stages(X_te, batch_size=256, with_flip=True)
        for mode in ("isotropic", "supervised_agop"):
            hd = MarulhoMultiKernelHead(
                gamma=gamma, alpha_lap=alpha_lap, metric_mode=mode,
                agop_rank=64 if smoke else 256, beta_grid=(0.0, 2.0, 6.0, 12.0, 24.0),
                device=device, seed=0,
            )
            info = hd.fit(st_tr["orig"], y_tr, n_cls, Z_tr_flip=st_tr["flip"], max_landmarks=M, lams=lams)
            acc = _eval_acc(hd.predict_logits(st_te["orig"], Z_flip=st_te["flip"]), y_te)
            ds_res[f"ranpac_random_feat_{mode}"] = {"acc": round(acc, 4), "best_lam": info["best_lam"], "betas": info["betas"]}
        ds_res["ranpac_seconds"] = round(time.perf_counter() - t0, 1)
        del st_tr, st_te

        # (b) Single-layer Coates-Ng ZCA + same MarulhoMultiKernelHead
        t0 = time.perf_counter()
        cn = _CoatesNgSingleLayerEncoder(k_fine=k_cn, k_mid=k_cn, device=device, seed=0)
        cn.fit(X_tr, n_patches=n_patches)
        st_tr = cn.encode_stages(X_tr, batch_size=256, with_flip=True)
        st_te = cn.encode_stages(X_te, batch_size=256, with_flip=True)
        for mode in ("isotropic", "supervised_agop"):
            hd = MarulhoMultiKernelHead(
                gamma=gamma, alpha_lap=alpha_lap, metric_mode=mode,
                agop_rank=64 if smoke else 256, beta_grid=(0.0, 2.0, 6.0, 12.0, 24.0),
                device=device, seed=0,
            )
            info = hd.fit(st_tr["orig"], y_tr, n_cls, Z_tr_flip=st_tr["flip"], max_landmarks=M, lams=lams)
            acc = _eval_acc(hd.predict_logits(st_te["orig"], Z_flip=st_te["flip"]), y_te)
            ds_res[f"coates_ng_1layer_{mode}"] = {"acc": round(acc, 4), "best_lam": info["best_lam"], "betas": info["betas"]}
        ds_res["coates_ng_seconds"] = round(time.perf_counter() - t0, 1)
        del st_tr, st_te

        # (c) 5-stage Unsupervised Marulho vs (d) 5-stage Discriminative Marulho (same head)
        m_kw = dict(
            modality="vision_2d", input_size=32, stem_stride=1,
            stem_filters_fine=32 if smoke else 160, stem_filters_mid=24 if smoke else 112,
            stage_c_pca=(16, 16, 16, 16) if smoke else (64, 72, 72, 64),
            stage_filters=(32, 32, 32, 24) if smoke else (256, 288, 288, 224),
            cov_dim=12 if smoke else 40, hub_dim=64 if smoke else 512,
            split_cov_stage=True, rich_pyramid=True, use_soft_zca=True,
            soft_zca_rank=32 if smoke else 512, device=device, seed=0,
        )
        t0 = time.perf_counter()
        m_unsup = MarulhoMachine(**m_kw)
        m_unsup.fit_unsupervised(X_tr, n_fit_images=min(len(X_tr), 256 if smoke else 12000), batch_size=256)
        m_unsup.fit_classifier(
            X_tr, y_tr, n_cls, metric_mode="supervised_agop", n_views=2, max_landmarks=M,
            agop_rank=64 if smoke else 320, gamma=gamma, alpha_lap=alpha_lap, lams=lams, batch_size=256,
        )
        acc_unsup = _eval_acc(m_unsup.predict_logits(X_te, n_views=2, batch_size=256), y_te)
        ds_res["marulho_5stage_unsup_agop"] = {"acc": round(acc_unsup, 4), "seconds": round(time.perf_counter() - t0, 1)}
        del m_unsup

        t0 = time.perf_counter()
        m_disc = MarulhoMachine(**m_kw)
        m_disc.fit_discriminative_hierarchy(
            X_tr, y_tr, n_cls, n_fit_images=min(len(X_tr), 256 if smoke else 12000),
            n_sup_images=min(len(X_tr), 256 if smoke else 24000), disc_frac=0.75, batch_size=256,
        )
        m_disc.fit_classifier(
            X_tr, y_tr, n_cls, metric_mode="supervised_agop", n_views=2, max_landmarks=M,
            agop_rank=64 if smoke else 320, gamma=gamma, alpha_lap=alpha_lap, lams=lams, batch_size=256,
        )
        acc_disc = _eval_acc(m_disc.predict_logits(X_te, n_views=2, batch_size=256), y_te)
        ds_res["marulho_5stage_disc_agop"] = {"acc": round(acc_disc, 4), "seconds": round(time.perf_counter() - t0, 1)}
        del m_disc

        print(
            f"  [{ds_name}] RanPAC-Iso={ds_res['ranpac_random_feat_isotropic']['acc']:.4f} "
            f"RanPAC-AGOP={ds_res['ranpac_random_feat_supervised_agop']['acc']:.4f} | "
            f"CoatesNg-Iso={ds_res['coates_ng_1layer_isotropic']['acc']:.4f} "
            f"CoatesNg-AGOP={ds_res['coates_ng_1layer_supervised_agop']['acc']:.4f} | "
            f"Marulho-Unsup={acc_unsup:.4f} | Marulho-Disc={acc_disc:.4f}",
            flush=True,
        )
        out[ds_name] = ds_res
    return out


# ==================== Part 2 Helpers: Self-Supervised SimCLR Task-0 ResNet-18 + ACIL & B50 ====================


def _simclr_aug_gpu(xb: torch.Tensor) -> torch.Tensor:
    """Fast GPU SimCLR view augmentation (random resized crop-ish pad+crop, hflip, color jitter, grayscale)."""
    B, C, H, W = xb.shape
    dev = xb.device
    p = max(2, H // 8)
    xp = F.pad(xb, (p, p, p, p), mode="reflect")
    dy = torch.randint(0, 2 * p + 1, (B,), device=dev)
    dx = torch.randint(0, 2 * p + 1, (B,), device=dev)
    # Vectorized affine grid crop
    ys = torch.arange(H, device=dev).view(1, H, 1) + dy.view(B, 1, 1)
    xs = torch.arange(W, device=dev).view(1, 1, W) + dx.view(B, 1, 1)
    b_idx = torch.arange(B, device=dev).view(B, 1, 1)
    out = xp[b_idx, :, ys, xs].permute(0, 3, 1, 2).contiguous()
    # Horizontal flip (p=0.5)
    fl = torch.rand((B,), device=dev) < 0.5
    if bool(fl.any()):
        out[fl] = torch.flip(out[fl], dims=[3])
    # Color jitter (brightness, contrast, channel gain)
    bright = (torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.25
    contrast = 1.0 + (torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.30
    gain = 1.0 + (torch.rand((B, C, 1, 1), device=dev) * 2.0 - 1.0) * 0.20
    mu = out.mean(dim=(2, 3), keepdim=True)
    out = ((out - mu) * contrast + mu + bright) * gain
    # Random grayscale (p=0.2)
    gs = torch.rand((B, 1, 1, 1), device=dev) < 0.2
    gray = out.mean(dim=1, keepdim=True).expand_as(out)
    out = torch.where(gs, gray, out)
    return out.clamp(0.0, 1.0)


def _run_simclr_task0_acil_baseline(
    tasks: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    total_classes: int,
    task_ranges: list[tuple[int, int]],
    device: str,
    seed: int = 0,
    epochs_t0: int = 100,
    primal_dim: int = 4352,
    compact_bytes: bool = False,
) -> dict[str, Any]:
    """Train a self-supervised SimCLR ResNet-18 ONLY on Task-0 images (0 labels!), freeze it, and run analytic ACIL."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device(device)
    _, X0_tr, _, _, _ = tasks[0]

    net = ResNet18Vision(num_classes=total_classes, img_size=32).to(dev)
    proj_head = nn.Sequential(
        nn.Linear(512, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Linear(512, 128),
    ).to(dev)

    opt = torch.optim.SGD(
        list(net.parameters()) + list(proj_head.parameters()),
        lr=0.3, momentum=0.9, weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_t0))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    X0_f = X0_tr.float()
    if float(X0_f[: min(32, len(X0_f))].max().item()) > 1.5:
        X0_f = X0_f / 255.0
    n0 = int(X0_f.shape[0])
    bs = min(256, max(32, n0))
    temp = 0.2

    net.train()
    proj_head.train()
    for _ in range(epochs_t0):
        perm = torch.randperm(n0)
        for s in range(0, n0, bs):
            idx = perm[s : s + bs]
            if int(idx.numel()) < 8:
                continue
            xb = X0_f[idx].to(dev)
            v1 = _simclr_aug_gpu(xb)
            v2 = _simclr_aug_gpu(xb)
            v_both = torch.cat([v1, v2], dim=0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                # Extract 512-d penultimate features
                h = net.stem(v_both)
                h = net.layer1(h)
                h = net.layer2(h)
                h = net.layer3(h)
                h = net.layer4(h)
                h = F.adaptive_avg_pool2d(h, (1, 1)).flatten(1)
                z = F.normalize(proj_head(h), dim=1)
                B_cur = int(xb.shape[0])
                sim = (z @ z.T) / temp
                sim.fill_diagonal_(-1e4)
                targets = torch.cat([torch.arange(B_cur, 2 * B_cur, device=dev), torch.arange(0, B_cur, device=dev)])
                loss = F.cross_entropy(sim, targets)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

    del proj_head, opt, sched, scaler
    net.eval()

    # Exact same analytic CReLU ACIL head as _run_resnet18_task0_acil_baseline
    half_p = primal_dim // 2
    g = torch.Generator(device="cpu").manual_seed(seed + 777)
    W_rand = (torch.randn((512, half_p), generator=g) / math.sqrt(512.0)).to(dev)

    @torch.no_grad()
    def _encode_acil(X_in: torch.Tensor) -> torch.Tensor:
        xf = X_in.float()
        if float(xf[: min(32, len(xf))].max().item()) > 1.5:
            xf = xf / 255.0
        parts = []
        for s in range(0, int(xf.shape[0]), 256):
            xb = xf[s : s + 256].to(dev)
            h1 = F.adaptive_avg_pool2d(net.layer4(net.layer3(net.layer2(net.layer1(net.stem(xb))))), (1, 1)).flatten(1)
            h1 = F.normalize(h1, dim=1)
            z1 = h1 @ W_rand
            p1 = torch.cat([F.relu(z1), F.relu(-z1)], dim=1)
            xb_f = torch.flip(xb, dims=[3])
            h2 = F.adaptive_avg_pool2d(net.layer4(net.layer3(net.layer2(net.layer1(net.stem(xb_f))))), (1, 1)).flatten(1)
            h2 = F.normalize(h2, dim=1)
            z2 = h2 @ W_rand
            p2 = torch.cat([F.relu(z2), F.relu(-z2)], dim=1)
            parts.append(F.normalize(0.5 * (p1 + p2), dim=1))
        return torch.cat(parts, dim=0)

    p_eff = 2 * half_p
    G = torch.zeros((p_eff, p_eff), dtype=torch.float32 if compact_bytes else torch.float64, device=dev)
    B_mat = torch.zeros((p_eff, total_classes), dtype=torch.float32 if compact_bytes else torch.float64, device=dev)
    til_hist: list[list[float]] = []

    for tid, (_, Xt_tr, yt_tr, _, _) in enumerate(tasks):
        Y_oh = F.one_hot(yt_tr.to(dev, dtype=torch.long), num_classes=total_classes).to(G.dtype)
        n_aug = 0 if epochs_t0 <= 5 else 4
        w_clean = 0.45 if n_aug > 0 else 1.0
        Phi_c = _encode_acil(Xt_tr).to(G.dtype)
        G.addmm_(Phi_c.T, Phi_c, alpha=w_clean)
        B_mat.addmm_(Phi_c.T, Y_oh, alpha=w_clean)
        if n_aug > 0:
            w_a = (1.0 - w_clean) / float(n_aug)
            for av in range(n_aug):
                Xa = make_aug_view_2d(Xt_tr, seed=seed * 1000 + tid * 37 + av + 1, pad=2, cutout=0, jitter=0.06)
                Phi_a = _encode_acil(Xa).to(G.dtype)
                G.addmm_(Phi_a.T, Phi_a, alpha=w_a)
                B_mat.addmm_(Phi_a.T, Y_oh, alpha=w_a)

        A = G.double().clone()
        A.diagonal().add_(1.0)
        W_sol = torch.linalg.solve(A, B_mat.double()).float()
        row_til = []
        for j in range(tid + 1):
            _, _, _, Xj_te, yj_te = tasks[j]
            c0, c1 = task_ranges[j]
            lg = (_encode_acil(Xj_te) @ W_sol).cpu()
            preds = lg[:, c0:c1].argmax(dim=1) + c0
            row_til.append(float((preds == yj_te.cpu().long()).float().mean().item()))
        til_hist.append(row_til)

    # Final CIL & per-task accuracies
    A = G.double().clone()
    A.diagonal().add_(1.0)
    W_sol = torch.linalg.solve(A, B_mat.double()).float()
    per_task_cil: dict[str, float] = {}
    all_ok, all_n = 0, 0
    for nm, _, _, Xj_te, yj_te in tasks:
        lg = (_encode_acil(Xj_te) @ W_sol).cpu()
        ok = int((lg.argmax(dim=1) == yj_te.cpu().long()).sum().item())
        per_task_cil[nm] = round(ok / max(1, len(yj_te)), 4)
        all_ok += ok
        all_n += len(yj_te)

    # Honest state byte accounting (compact mode packs fp16 backbone + triu fp32 Gram + seed-regen W_rand)
    bb_bytes = sum(p.numel() * (2 if compact_bytes else p.element_size()) for p in net.parameters())
    bb_bytes += sum(b.numel() * (2 if compact_bytes else b.element_size()) for b in net.buffers())
    g_bytes = (p_eff * (p_eff + 1) // 2) * 4 if compact_bytes else G.numel() * G.element_size()
    b_bytes = B_mat.numel() * B_mat.element_size()
    w_bytes = W_sol.numel() * W_sol.element_size()
    proj_bytes = 0 if compact_bytes else W_rand.numel() * W_rand.element_size()
    tot_mb = (bb_bytes + g_bytes + b_bytes + w_bytes + proj_bytes) / float(1024 ** 2)

    return {
        "cil_acc": round(all_ok / max(1, all_n), 4),
        "til_mean": round(sum(til_hist[-1]) / max(1, len(til_hist[-1])), 4),
        "til_forgetting": round(_compute_forgetting(til_hist), 4),
        "per_task_cil": per_task_cil,
        "total_state_mb": round(tot_mb, 3),
        "primal_dim": p_eff,
        "epochs_t0": epochs_t0,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def _part2_stronger_continual_comparators(
    X_tr_c100: torch.Tensor,
    y_tr_c100: torch.Tensor,
    X_te_c100: torch.Tensor,
    y_te_c100: torch.Tensor,
    X_tr_c10: torch.Tensor,
    y_tr_c10: torch.Tensor,
    X_te_c10: torch.Tensor,
    y_te_c10: torch.Tensor,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    print("\n================ PART 2: B50 & SELF-SUPERVISED SIMCLR CONTINUAL COMPARATORS ================", flush=True)
    ep_sup = 3 if smoke else 90
    ep_ssl = 3 if smoke else 100
    bb_kw = dict(
        v1_stride=1, k_v1_fine=32, k_v1_mid=24,
        stage_c_pca=(16, 16, 16, 16), stage_filters=(32, 32, 32, 24),
        cov_dim=12, hub_dim=64,
    ) if smoke else _wide_continual_kwargs()
    p_dim = 512 if smoke else 4352
    out: dict[str, Any] = {}

    def _run_marulho_cl(tasks_in, total_cls, ranges_in, n_fit_init):
        return _run_continual_eval(
            tasks=tasks_in, total_classes=total_cls, task_ranges=ranges_in,
            mode="frozen_t0", modality="vision_2d", input_size=32, in_channels=3,
            anchor_size=0, n_fit_init=n_fit_init, n_update=0,
            primal_dim=p_dim, branch_dim=0, blend=0.0, aug_views=0 if smoke else 4,
            clean_weight=0.45, backbone_kwargs=bb_kw, batch_size=256, seed=0, device=device,
        )

    # --- 2A. Split-CIFAR-100 B50 (50 base classes + 5x10 incremental) ---
    b50_ranges = [(0, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 100)]
    tasks_b50 = []
    for ti, (c0, c1) in enumerate(b50_ranges):
        mtr = (y_tr_c100 >= c0) & (y_tr_c100 < c1)
        mte = (y_te_c100 >= c0) & (y_te_c100 < c1)
        tasks_b50.append((f"T{ti}_{c0}_{c1}", X_tr_c100[mtr], y_tr_c100[mtr], X_te_c100[mte], y_te_c100[mte]))

    b50_res: dict[str, Any] = {}
    b50_res["marulho_frozen_t0_unsup_48mb"] = _run_marulho_cl(tasks_b50, 100, b50_ranges, n_fit_init=256 if smoke else 5000)
    b50_res["resnet18_sup_t0_acil"] = _run_resnet18_task0_acil_baseline(
        tasks_b50, num_classes=100, task_ranges=b50_ranges, primal_dim=p_dim, lam=1.0, epochs_t0=ep_sup, seed=0, device=device,
    )
    b50_res["resnet18_simclr_t0_acil_full"] = _run_simclr_task0_acil_baseline(
        tasks_b50, total_classes=100, task_ranges=b50_ranges, device=device, seed=0, epochs_t0=ep_ssl, primal_dim=p_dim, compact_bytes=False,
    )
    b50_res["resnet18_simclr_t0_acil_48mb"] = _run_simclr_task0_acil_baseline(
        tasks_b50, total_classes=100, task_ranges=b50_ranges, device=device, seed=0, epochs_t0=ep_ssl, primal_dim=min(p_dim, 3584), compact_bytes=True,
    )
    print(
        f"  [Split-CIFAR-100 B50] Marulho(frozen_t0, {b50_res['marulho_frozen_t0_unsup_48mb']['memory_report']['total_state_mb']}MB)="
        f"{b50_res['marulho_frozen_t0_unsup_48mb']['cil_acc']:.4f} | "
        f"Sup-ResNet18+ACIL={b50_res['resnet18_sup_t0_acil']['cil_acc']:.4f} | "
        f"SimCLR-ResNet18+ACIL(full)={b50_res['resnet18_simclr_t0_acil_full']['cil_acc']:.4f} | "
        f"SimCLR-ResNet18+ACIL(compact {b50_res['resnet18_simclr_t0_acil_48mb']['total_state_mb']}MB)="
        f"{b50_res['resnet18_simclr_t0_acil_48mb']['cil_acc']:.4f}",
        flush=True,
    )
    out["split_cifar100_b50"] = b50_res

    # --- 2A-mid. Split-CIFAR-100 B25 (25 base classes + 5x15 incremental) ---
    b25_ranges = [(0, 25), (25, 40), (40, 55), (55, 70), (70, 85), (85, 100)]
    tasks_b25 = []
    for ti, (c0, c1) in enumerate(b25_ranges):
        mtr = (y_tr_c100 >= c0) & (y_tr_c100 < c1)
        mte = (y_te_c100 >= c0) & (y_te_c100 < c1)
        tasks_b25.append((f"T{ti}_{c0}_{c1}", X_tr_c100[mtr], y_tr_c100[mtr], X_te_c100[mte], y_te_c100[mte]))
    b25_res: dict[str, Any] = {
        "marulho_frozen_t0_unsup_48mb": _run_marulho_cl(tasks_b25, 100, b25_ranges, n_fit_init=128 if smoke else 4000),
        "resnet18_sup_t0_acil": _run_resnet18_task0_acil_baseline(
            tasks_b25, num_classes=100, task_ranges=b25_ranges, primal_dim=p_dim, lam=1.0, epochs_t0=ep_sup, seed=0, device=device,
        ),
        "resnet18_simclr_t0_acil_48mb": _run_simclr_task0_acil_baseline(
            tasks_b25, total_classes=100, task_ranges=b25_ranges, device=device, seed=0, epochs_t0=ep_ssl, primal_dim=min(p_dim, 3584), compact_bytes=True,
        ),
    }
    print(
        f"  [Split-CIFAR-100 B25] Marulho(frozen_t0)="
        f"{b25_res['marulho_frozen_t0_unsup_48mb']['cil_acc']:.4f} | "
        f"Sup-ResNet18+ACIL={b25_res['resnet18_sup_t0_acil']['cil_acc']:.4f} | "
        f"SimCLR-ResNet18+ACIL(compact)={b25_res['resnet18_simclr_t0_acil_48mb']['cil_acc']:.4f}",
        flush=True,
    )
    out["split_cifar100_b25"] = b25_res

    # --- 2B. Split-CIFAR-100 B10 (10 base classes, 5k images) — SimCLR ResNet-18 + ACIL ---
    b10_ranges = [(ti * 10, (ti + 1) * 10) for ti in range(10)]
    tasks_b10 = []
    for ti, (c0, c1) in enumerate(b10_ranges):
        mtr = (y_tr_c100 >= c0) & (y_tr_c100 < c1)
        mte = (y_te_c100 >= c0) & (y_te_c100 < c1)
        tasks_b10.append((f"T{ti}", X_tr_c100[mtr], y_tr_c100[mtr], X_te_c100[mte], y_te_c100[mte]))
    b10_res: dict[str, Any] = {
        "marulho_frozen_t0_unsup_48mb": _run_marulho_cl(tasks_b10, 100, b10_ranges, n_fit_init=60 if smoke else 2500),
        "resnet18_simclr_t0_acil_full": _run_simclr_task0_acil_baseline(
            tasks_b10, total_classes=100, task_ranges=b10_ranges, device=device, seed=0, epochs_t0=ep_ssl, primal_dim=p_dim, compact_bytes=False,
        ),
        "resnet18_simclr_t0_acil_48mb": _run_simclr_task0_acil_baseline(
            tasks_b10, total_classes=100, task_ranges=b10_ranges, device=device, seed=0, epochs_t0=ep_ssl, primal_dim=min(p_dim, 3584), compact_bytes=True,
        ),
    }
    print(
        f"  [Split-CIFAR-100 B10] Marulho(frozen_t0)="
        f"{b10_res['marulho_frozen_t0_unsup_48mb']['cil_acc']:.4f} | "
        f"SimCLR-ResNet18+ACIL(full)={b10_res['resnet18_simclr_t0_acil_full']['cil_acc']:.4f} | "
        f"SimCLR-ResNet18+ACIL(compact)={b10_res['resnet18_simclr_t0_acil_48mb']['cil_acc']:.4f}",
        flush=True,
    )
    out["split_cifar100_b10"] = b10_res

    # --- 2C. 4-Domain Cross-Domain (Fashion -> SVHN -> CIFAR-10 -> Tiny-20) — SimCLR ResNet-18 + ACIL ---
    if not smoke:
        X_fa_tr, y_fa_tr, X_fa_te, y_fa_te = _load_fashion_mnist_rgb("test", "full")
        X_sv_tr, y_sv_tr, X_sv_te, y_sv_te = _load_svhn("test", "full")
        X_ti_all_tr, y_ti_all_tr, X_ti_all_te, y_ti_all_te = _load_tiny_imagenet("test", "full")
        m_ti_tr = y_ti_all_tr < 20
        m_ti_te = y_ti_all_te < 20
        X_ti_tr_f = X_ti_all_tr[m_ti_tr].float()
        if float(X_ti_tr_f[: min(32, len(X_ti_tr_f))].max().item()) > 1.5:
            X_ti_tr_f = X_ti_tr_f / 255.0
        X_ti_te_f = X_ti_all_te[m_ti_te].float()
        if float(X_ti_te_f[: min(32, len(X_ti_te_f))].max().item()) > 1.5:
            X_ti_te_f = X_ti_te_f / 255.0
        X_ti_tr = F.interpolate(X_ti_tr_f, size=(32, 32), mode="bilinear", align_corners=False)
        X_ti_te = F.interpolate(X_ti_te_f, size=(32, 32), mode="bilinear", align_corners=False)
        y_ti_tr = y_ti_all_tr[m_ti_tr]
        y_ti_te = y_ti_all_te[m_ti_te]
        del X_ti_all_tr, X_ti_all_te, X_ti_tr_f, X_ti_te_f
        d4_ranges = [(0, 10), (10, 20), (20, 30), (30, 50)]
        tasks_4d = [
            ("Fashion", X_fa_tr, y_fa_tr, X_fa_te, y_fa_te),
            ("SVHN", X_sv_tr, y_sv_tr + 10, X_sv_te, y_sv_te + 10),
            ("CIFAR10", X_tr_c10, y_tr_c10 + 20, X_te_c10, y_te_c10 + 20),
            ("Tiny20", X_ti_tr, y_ti_tr + 30, X_ti_te, y_ti_te + 30),
        ]
        d4_res = {
            "marulho_frozen_t0_unsup_48mb": _run_marulho_cl(tasks_4d, 50, d4_ranges, n_fit_init=2500),
            "resnet18_simclr_t0_acil_full": _run_simclr_task0_acil_baseline(
                tasks_4d, total_classes=50, task_ranges=d4_ranges, device=device, seed=0, epochs_t0=ep_ssl, primal_dim=p_dim, compact_bytes=False,
            ),
            "resnet18_simclr_t0_acil_48mb": _run_simclr_task0_acil_baseline(
                tasks_4d, total_classes=50, task_ranges=d4_ranges, device=device, seed=0, epochs_t0=ep_ssl, primal_dim=min(p_dim, 3584), compact_bytes=True,
            ),
        }
        print(
            f"  [4-Domain Cross-Domain] Marulho(frozen_t0)="
            f"{d4_res['marulho_frozen_t0_unsup_48mb']['cil_acc']:.4f} | "
            f"SimCLR-ResNet18+ACIL(full)={d4_res['resnet18_simclr_t0_acil_full']['cil_acc']:.4f} | "
            f"SimCLR-ResNet18+ACIL(compact)={d4_res['resnet18_simclr_t0_acil_48mb']['cil_acc']:.4f}",
            flush=True,
        )
        out["cross_domain_4d"] = d4_res
    return out


# ==================== Part 3: Strictly Validation-Locked Design -> Single Locked 3-Seed Test Run ====================


def _part3_val_locked_protocol(
    X_tr_c100: torch.Tensor,
    y_tr_c100: torch.Tensor,
    X_te_c100: torch.Tensor,
    y_te_c100: torch.Tensor,
    X_tr_c10: torch.Tensor,
    y_tr_c10: torch.Tensor,
    X_te_c10: torch.Tensor,
    y_te_c10: torch.Tensor,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    print("\n================ PART 3: VALIDATION-LOCKED DESIGN -> SINGLE LOCKED 3-SEED TEST ================", flush=True)
    # 1. Hold out 10% stratified validation set from CIFAR-100 TRAIN ONLY (X_te_c100 NEVER touched here!)
    tr_idx, va_idx = _stratified_val_split(y_tr_c100, val_frac=0.10, seed=2026)
    X_sub_tr, y_sub_tr = X_tr_c100[tr_idx], y_tr_c100[tr_idx]
    X_sub_va, y_sub_va = X_tr_c100[va_idx], y_tr_c100[va_idx]

    M_val = 256 if smoke else 8192
    M_test = 256 if smoke else 16384
    lams = (0.0005, 0.002, 0.01, 0.05, 0.25, 1.0)
    weight_presets = {
        "uniform": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        "deep_emphasis": (0.75, 1.00, 1.25, 1.35, 1.15, 1.10),
    }
    candidates = [
        {"name": "uniform_g050_d075", "stage_weights_name": "uniform", "gamma": 0.50, "disc_frac": 0.75},
        {"name": "deep_g045_d075", "stage_weights_name": "deep_emphasis", "gamma": 0.45, "disc_frac": 0.75},
        {"name": "deep_g060_d075", "stage_weights_name": "deep_emphasis", "gamma": 0.60, "disc_frac": 0.75},
        {"name": "deep_g050_d050", "stage_weights_name": "deep_emphasis", "gamma": 0.50, "disc_frac": 0.50},
    ]
    if smoke:
        candidates = candidates[:2]

    val_table = []
    best_cfg = candidates[0]
    best_val_acc = -1.0
    for cfg in candidates:
        m = MarulhoMachine(
            modality="vision_2d", input_size=32, stem_stride=1,
            stem_filters_fine=32 if smoke else 160, stem_filters_mid=24 if smoke else 112,
            stage_c_pca=(16, 16, 16, 16) if smoke else (64, 72, 72, 64),
            stage_filters=(32, 32, 32, 24) if smoke else (256, 288, 288, 224),
            stage_weights=weight_presets[cfg["stage_weights_name"]],
            cov_dim=12 if smoke else 40, hub_dim=64 if smoke else 512,
            split_cov_stage=True, rich_pyramid=True, use_soft_zca=True,
            soft_zca_rank=32 if smoke else 512, device=device, seed=0,
        )
        m.fit_discriminative_hierarchy(
            X_sub_tr, y_sub_tr, 100,
            n_fit_images=min(len(X_sub_tr), 256 if smoke else 12000),
            n_sup_images=min(len(X_sub_tr), 256 if smoke else 24000),
            disc_frac=cfg["disc_frac"], batch_size=256,
        )
        m.fit_classifier(
            X_sub_tr, y_sub_tr, 100, metric_mode="supervised_agop", n_views=2, max_landmarks=M_val,
            agop_rank=64 if smoke else 320, gamma=cfg["gamma"], alpha_lap=0.55, lams=lams, batch_size=256,
        )
        vacc = _eval_acc(m.predict_logits(X_sub_va, n_views=2, batch_size=256), y_sub_va)
        val_table.append({**cfg, "val_acc": round(vacc, 4)})
        print(f"  [VAL-ONLY] {cfg['name']}: val_acc={vacc:.4f}", flush=True)
        if vacc > best_val_acc:
            best_val_acc = vacc
            best_cfg = cfg
        del m

    # 2. LOCK winning configuration and evaluate ONCE across 3 seeds on untouched X_test (CIFAR-100 & CIFAR-10)
    print(f"  --> LOCKED from val_holdout: {best_cfg} (val_acc={best_val_acc:.4f})", flush=True)
    locked_weights = weight_presets[best_cfg["stage_weights_name"]]
    seeds = [0] if smoke else [0, 1, 2]
    locked_results: dict[str, Any] = {}

    for ds_name, X_tr, y_tr, X_te, y_te, n_cls in (
        ("cifar100", X_tr_c100, y_tr_c100, X_te_c100, y_te_c100, 100),
        ("cifar10", X_tr_c10, y_tr_c10, X_te_c10, y_te_c10, 10),
    ):
        accs_2v, accs_tta6, accs_dual_2v, accs_dual_tta6 = [], [], [], []
        for sd in seeds:
            # Branch A (4,6)
            mA = MarulhoMachine(
                modality="vision_2d", input_size=32, stem_stride=1, stem_patch_sizes=(4, 6),
                stem_filters_fine=32 if smoke else 160, stem_filters_mid=24 if smoke else 112,
                stage_c_pca=(16, 16, 16, 16) if smoke else (64, 72, 72, 64),
                stage_filters=(32, 32, 32, 24) if smoke else (256, 288, 288, 224),
                stage_weights=locked_weights, cov_dim=12 if smoke else 40, hub_dim=64 if smoke else 512,
                split_cov_stage=True, rich_pyramid=True, use_soft_zca=True,
                soft_zca_rank=32 if smoke else 512, device=device, seed=sd,
            )
            mA.fit_discriminative_hierarchy(
                X_tr, y_tr, n_cls,
                n_fit_images=min(len(X_tr), 256 if smoke else 12000),
                n_sup_images=min(len(X_tr), 256 if smoke else 24000),
                disc_frac=best_cfg["disc_frac"], batch_size=256,
            )
            mA.fit_classifier(
                X_tr, y_tr, n_cls, metric_mode="supervised_agop", n_views=2, max_landmarks=M_test,
                agop_rank=64 if smoke else 320, gamma=best_cfg["gamma"], alpha_lap=0.55, lams=lams, batch_size=256,
            )
            lgA_2v = mA.predict_logits(X_te, n_views=2, batch_size=256)
            lgA_6v = mA.predict_logits_tta6(X_te, batch_size=256, pad=2)
            del mA

            # Branch B (3,5)
            mB = MarulhoMachine(
                modality="vision_2d", input_size=32, stem_stride=1, stem_patch_sizes=(3, 5),
                stem_filters_fine=32 if smoke else 160, stem_filters_mid=24 if smoke else 112,
                stage_c_pca=(16, 16, 16, 16) if smoke else (64, 72, 72, 64),
                stage_filters=(32, 32, 32, 24) if smoke else (256, 288, 288, 224),
                stage_weights=locked_weights, cov_dim=12 if smoke else 40, hub_dim=64 if smoke else 512,
                split_cov_stage=True, rich_pyramid=True, use_soft_zca=True,
                soft_zca_rank=32 if smoke else 512, device=device, seed=sd + 100,
            )
            mB.fit_discriminative_hierarchy(
                X_tr, y_tr, n_cls,
                n_fit_images=min(len(X_tr), 256 if smoke else 12000),
                n_sup_images=min(len(X_tr), 256 if smoke else 24000),
                disc_frac=best_cfg["disc_frac"], batch_size=256,
            )
            mB.fit_classifier(
                X_tr, y_tr, n_cls, metric_mode="supervised_agop", n_views=2, max_landmarks=M_test,
                agop_rank=64 if smoke else 320, gamma=best_cfg["gamma"], alpha_lap=0.55, lams=lams, batch_size=256,
            )
            lgB_2v = mB.predict_logits(X_te, n_views=2, batch_size=256)
            lgB_6v = mB.predict_logits_tta6(X_te, batch_size=256, pad=2)
            del mB

            a2 = _eval_acc(lgA_2v, y_te)
            a6 = _eval_acc(lgA_6v, y_te)
            d2 = _eval_acc(0.5 * (lgA_2v + lgB_2v), y_te)
            d6 = _eval_acc(0.5 * (lgA_6v + lgB_6v), y_te)
            accs_2v.append(a2)
            accs_tta6.append(a6)
            accs_dual_2v.append(d2)
            accs_dual_tta6.append(d6)
            print(f"  [LOCKED TEST {ds_name} seed={sd}] Single2v={a2:.4f} SingleTTA6={a6:.4f} | Dual2v={d2:.4f} DualTTA6={d6:.4f}", flush=True)

        locked_results[ds_name] = {
            "seeds": seeds,
            "single_2v": _stats(accs_2v),
            "single_tta6": _stats(accs_tta6),
            "dual_2v": _stats(accs_dual_2v),
            "dual_tta6": _stats(accs_dual_tta6),
        }

    # 3. Untouched External Dataset Test: Official 96x96 STL-10 (5K labeled + 16K unlabeled, NEVER tuned on!)
    stl_res: dict[str, Any] = {}
    if smoke:
        g_s = torch.Generator().manual_seed(99)
        X_s_tr, y_s_tr = torch.rand(120, 3, 96, 96, generator=g_s), torch.arange(120) % 10
        X_s_te, y_s_te = torch.rand(60, 3, 96, 96, generator=g_s), torch.arange(60) % 10
        X_s_un = torch.rand(120, 3, 96, 96, generator=g_s)
    else:
        X_s_tr, y_s_tr, X_s_te, y_s_te, X_s_un = _load_stl10(max_unlabeled=16000)

    stl_kw = dict(
        modality="vision_2d", input_size=96, stem_stride=2,
        stem_filters_fine=32 if smoke else 160, stem_filters_mid=24 if smoke else 112,
        stage_c_pca=(16, 16, 16, 16) if smoke else (64, 72, 72, 64),
        stage_filters=(32, 32, 32, 24) if smoke else (256, 288, 288, 224),
        stage_weights=locked_weights, cov_dim=12 if smoke else 40, hub_dim=64 if smoke else 512,
        split_cov_stage=True, rich_pyramid=True, use_soft_zca=True,
        soft_zca_rank=32 if smoke else 512, device=device,
    )
    M_stl = min(len(X_s_tr), 100 if smoke else 5000)

    # (a) Strictly 5K labeled only (Branch A (4,6) + Branch B (3,5) with locked CIFAR-val config)
    t0_s = time.perf_counter()
    mS_A = MarulhoMachine(stem_patch_sizes=(4, 6), seed=0, **stl_kw)
    mS_A.fit_discriminative_hierarchy(X_s_tr, y_s_tr, 10, n_fit_images=len(X_s_tr), n_sup_images=len(X_s_tr), disc_frac=best_cfg["disc_frac"], batch_size=128)
    mS_A.fit_classifier(X_s_tr, y_s_tr, 10, metric_mode="supervised_agop", n_views=2, max_landmarks=M_stl, agop_rank=64 if smoke else 320, gamma=best_cfg["gamma"], alpha_lap=0.55, lams=lams, batch_size=128)
    lgSA_2v = mS_A.predict_logits(X_s_te, n_views=2, batch_size=128)
    lgSA_6v = mS_A.predict_logits_tta6(X_s_te, batch_size=128, pad=4)
    del mS_A

    mS_B = MarulhoMachine(stem_patch_sizes=(3, 5), seed=100, **stl_kw)
    mS_B.fit_discriminative_hierarchy(X_s_tr, y_s_tr, 10, n_fit_images=len(X_s_tr), n_sup_images=len(X_s_tr), disc_frac=best_cfg["disc_frac"], batch_size=128)
    mS_B.fit_classifier(X_s_tr, y_s_tr, 10, metric_mode="supervised_agop", n_views=2, max_landmarks=M_stl, agop_rank=64 if smoke else 320, gamma=best_cfg["gamma"], alpha_lap=0.55, lams=lams, batch_size=128)
    lgSB_2v = mS_B.predict_logits(X_s_te, n_views=2, batch_size=128)
    lgSB_6v = mS_B.predict_logits_tta6(X_s_te, batch_size=128, pad=4)
    del mS_B
    stl_res["marulho_locked_5k_only"] = {
        "single_2v": round(_eval_acc(lgSA_2v, y_s_te), 4),
        "single_tta6": round(_eval_acc(lgSA_6v, y_s_te), 4),
        "dual_2v": round(_eval_acc(0.5 * (lgSA_2v + lgSB_2v), y_s_te), 4),
        "dual_tta6": round(_eval_acc(0.5 * (lgSA_6v + lgSB_6v), y_s_te), 4),
        "seconds": round(time.perf_counter() - t0_s, 1),
    }

    # (b) Semi-supervised STL-10 (unlabeled 16K + 5K for unsupervised ZCA/SoftZCA, 5K labeled for classifier — matches SoftHebb protocol!)
    t0_u = time.perf_counter()
    X_un_all = torch.cat([X_s_tr, X_s_un], dim=0)
    mU_A = MarulhoMachine(stem_patch_sizes=(4, 6), seed=0, **stl_kw)
    mU_A.fit_unsupervised(X_un_all, n_fit_images=min(len(X_un_all), 200 if smoke else 16000), batch_size=128)
    mU_A.fit_classifier(X_s_tr, y_s_tr, 10, metric_mode="supervised_agop", n_views=2, max_landmarks=M_stl, agop_rank=64 if smoke else 320, gamma=best_cfg["gamma"], alpha_lap=0.55, lams=lams, batch_size=128)
    lgUA_2v = mU_A.predict_logits(X_s_te, n_views=2, batch_size=128)
    lgUA_6v = mU_A.predict_logits_tta6(X_s_te, batch_size=128, pad=4)
    del mU_A
    stl_res["marulho_locked_unsup16k_plus_5k"] = {
        "single_2v": round(_eval_acc(lgUA_2v, y_s_te), 4),
        "single_tta6": round(_eval_acc(lgUA_6v, y_s_te), 4),
        "dual_fused_with_disc_tta6": round(_eval_acc((lgSA_6v + lgSB_6v + lgUA_6v) / 3.0, y_s_te), 4),
        "seconds": round(time.perf_counter() - t0_u, 1),
    }

    # (c) Live from-scratch 90-epoch ResNet-18 on the exact same 5K labeled STL-10 images
    stl_res["resnet18_from_scratch_5k"] = _train_eval_resnet18_supervised(
        X_s_tr, y_s_tr, X_s_te, y_s_te, num_classes=10, img_size=96, device=device, epochs=3 if smoke else 90, seed=0,
    )
    print(
        f"  [UNTOUCHED STL-10 96x96] Marulho-5K DualTTA6={stl_res['marulho_locked_5k_only']['dual_tta6']:.4f} | "
        f"Unsup16K+5K TTA6={stl_res['marulho_locked_unsup16k_plus_5k']['single_tta6']:.4f} "
        f"(Fused={stl_res['marulho_locked_unsup16k_plus_5k']['dual_fused_with_disc_tta6']:.4f}) | "
        f"ResNet-18(5K)={stl_res['resnet18_from_scratch_5k']['acc']:.4f}",
        flush=True,
    )
    return {
        "val_sweep_cifar100": val_table,
        "locked_config": best_cfg,
        "locked_test_3seed": locked_results,
        "untouched_stl10_96x96": stl_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper-1 Reviewer Controls Benchmark")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preset", default="full", choices=["smoke", "full"])
    ap.add_argument("--out", default="results/paper1_reviewer_controls_a100.json")
    args = ap.parse_args()

    dev = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    smoke = args.preset == "smoke"
    t0 = time.perf_counter()

    if smoke:
        g = torch.Generator().manual_seed(0)
        X_tr_c100 = torch.rand(600, 3, 32, 32, generator=g)
        y_tr_c100 = torch.arange(600) % 100
        X_te_c100 = torch.rand(200, 3, 32, 32, generator=g)
        y_te_c100 = torch.arange(200) % 100
        X_tr_c10 = torch.rand(400, 3, 32, 32, generator=g)
        y_tr_c10 = torch.arange(400) % 10
        X_te_c10 = torch.rand(100, 3, 32, 32, generator=g)
        y_te_c10 = torch.arange(100) % 10
    else:
        X_tr_c100, y_tr_c100, X_te_c100, y_te_c100 = _load_cifar100("test", "full")
        X_tr_c10, y_tr_c10, X_te_c10, y_te_c10 = _load_cifar10("test", "full")

    _reset_vram(dev)
    res = {
        "experiment": "paper1_reviewer_controls",
        "provenance": provenance(),
        "preset": args.preset,
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "part1_matched_head_baselines": _part1_matched_head_baselines(
            X_tr_c100, y_tr_c100, X_te_c100, y_te_c100,
            X_tr_c10, y_tr_c10, X_te_c10, y_te_c10,
            device=dev, smoke=smoke,
        ),
        "part2_stronger_continual": _part2_stronger_continual_comparators(
            X_tr_c100, y_tr_c100, X_te_c100, y_te_c100,
            X_tr_c10, y_tr_c10, X_te_c10, y_te_c10,
            device=dev, smoke=smoke,
        ),
        "part3_val_locked_protocol": _part3_val_locked_protocol(
            X_tr_c100, y_tr_c100, X_te_c100, y_te_c100,
            X_tr_c10, y_tr_c10, X_te_c10, y_te_c10,
            device=dev, smoke=smoke,
        ),
        "peak_vram_gb": round(_peak_gb(dev), 3),
        "total_seconds": round(time.perf_counter() - t0, 1),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nSaved {args.out} in {res['total_seconds']}s (peak VRAM {res['peak_vram_gb']} GB).", flush=True)


if __name__ == "__main__":
    main()
