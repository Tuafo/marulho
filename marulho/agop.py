"""Analytical Recursive Feature Machines (RFM) & Per-Stage AGOP Metric Learning.

Strictly zero backpropagation and zero pretrained weights:
  - `RFMFeatureLearner`: Exact dense-matrix analytical AGOP feature learner for small/medium D.
  - `LowRankRFM`: Matrix-free O(D * r) randomized range-finder AGOP with Nystrom kernel ridge.
  - `AGOPOperator`: Unified adaptive AGOP operator selecting dense RFM or LowRankRFM.
  - `PerStageAGOPMetric`: Residual power-weighted per-stage AGOP warping with unbiased 128-dim
    Johnson-Lindenstrauss class sketching and cached beta-grid delta projections.
  - Deterministic multi-view and augmentation helpers (`make_aligned_view_pair`,
    `make_multiview_pair`, `make_deterministic_views`, `make_aug_view_2d`, `make_specaug_view`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from marulho.kernels import (
    fast_gram_accum,
    fused_gemm_multikernel,
    fused_residual_agop_warp,
    fused_row_l2_normalize,
)
from marulho.stems import resolve_device



def _stratified_val_split(y: torch.Tensor, val_frac: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(y.shape[0])
    y_cpu = y.detach().cpu().long()
    classes = torch.unique(y_cpu, sorted=True)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    val_parts: list[torch.Tensor] = []
    tr_parts: list[torch.Tensor] = []
    for c in classes.tolist():
        idx = torch.nonzero(y_cpu == c, as_tuple=False).squeeze(1)
        perm = idx[torch.randperm(int(idx.numel()), generator=g)]
        k_val = max(1, int(round(float(idx.numel()) * float(val_frac))))
        if k_val >= int(idx.numel()):
            k_val = max(0, int(idx.numel()) - 1)
        if k_val > 0:
            val_parts.append(perm[:k_val])
        tr_parts.append(perm[k_val:])
    val_idx = torch.cat(val_parts) if val_parts else torch.empty(0, dtype=torch.long)
    tr_idx = torch.cat(tr_parts) if tr_parts else torch.arange(n, dtype=torch.long)
    if val_idx.numel() == 0 and n >= 4:
        perm = torch.randperm(n, generator=g)
        k = max(2, int(round(n * float(val_frac))))
        val_idx, tr_idx = perm[:k], perm[k:]
    return tr_idx, val_idx


def _make_seed_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        return torch.Generator(device=device).manual_seed(int(seed))
    except Exception:
        return torch.Generator(device="cpu").manual_seed(int(seed))


@torch.no_grad()
def make_aligned_view_pair(X: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Create a spatially-aligned photometric+noise view pair [N, C, H, W] (no flip/shift)."""
    dev = X.device
    X_f = X.detach().float()
    if X_f.numel() > 0 and float(X_f.max().item()) > 1.5:
        X_f = X_f / 255.0
    N, C, _, _ = X_f.shape
    if N == 0:
        return X_f

    gen = _make_seed_generator(dev, seed)
    gdev = gen.device
    bright = (torch.rand((N, 1, 1, 1), generator=gen, device=gdev).to(dev) * 2.0 - 1.0) * 0.10
    contrast = 1.0 + (torch.rand((N, 1, 1, 1), generator=gen, device=gdev).to(dev) * 2.0 - 1.0) * 0.14
    ch_gain = 1.0 + (torch.rand((N, C, 1, 1), generator=gen, device=gdev).to(dev) * 2.0 - 1.0) * 0.10
    noise = 0.03 * torch.randn(X_f.shape, generator=gen, device=gdev).to(dev)

    mean_img = X_f.mean(dim=(2, 3), keepdim=True)
    out = (X_f - mean_img) * contrast + mean_img + bright
    return (out * ch_gain + noise).clamp(0.0, 1.0)


@torch.no_grad()
def make_multiview_pair(X: torch.Tensor, seed: int = 0, crop_buckets: int = 12) -> torch.Tensor:
    """Create a deterministic mild multi-view partner batch [N, C, H, W] natively on `X.device`."""
    dev = X.device
    X_f = X.detach().float()
    if X_f.numel() > 0 and float(X_f.max().item()) > 1.5:
        X_f = X_f / 255.0
    N, C, H, W = X_f.shape
    if N == 0:
        return X_f

    gen = _make_seed_generator(dev, seed)
    gdev = gen.device
    out = X_f.clone()

    if H >= 6 and W >= 6:
        K = min(max(1, int(crop_buckets)), N)
        bucket_ids = torch.randint(0, K, (N,), generator=gen, device=gdev).to(dev)
        scales = 0.80 + 0.16 * torch.rand((K,), generator=gen, device="cpu" if gdev.type == "cpu" else gdev)
        off_y = torch.rand((K,), generator=gen, device="cpu" if gdev.type == "cpu" else gdev)
        off_x = torch.rand((K,), generator=gen, device="cpu" if gdev.type == "cpu" else gdev)
        scales_list = scales.tolist()
        off_y_list = off_y.tolist()
        off_x_list = off_x.tolist()
        for b in range(K):
            sel = torch.nonzero(bucket_ids == b, as_tuple=False).squeeze(1)
            if int(sel.numel()) == 0:
                continue
            ch = max(4, min(H, int(round(float(scales_list[b]) * H))))
            cw = max(4, min(W, int(round(float(scales_list[b]) * W))))
            top = int(round(float(off_y_list[b]) * max(0, H - ch)))
            left = int(round(float(off_x_list[b]) * max(0, W - cw)))
            cropped = X_f[sel, :, top : top + ch, left : left + cw]
            out[sel] = F.interpolate(cropped, size=(H, W), mode="bilinear", align_corners=False)

    flips = torch.rand((N,), generator=gen, device=gdev).to(dev) < 0.5
    if bool(flips.any().item()):
        out[flips] = torch.flip(out[flips], dims=[3])

    bright = (torch.rand((N, 1, 1, 1), generator=gen, device=gdev).to(dev) * 2.0 - 1.0) * 0.10
    contrast = 1.0 + (torch.rand((N, 1, 1, 1), generator=gen, device=gdev).to(dev) * 2.0 - 1.0) * 0.12
    ch_gain = 1.0 + (torch.rand((N, C, 1, 1), generator=gen, device=gdev).to(dev) * 2.0 - 1.0) * 0.10
    mean_img = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mean_img) * contrast + mean_img + bright
    return (out * ch_gain).clamp(0.0, 1.0)


@torch.no_grad()
def make_deterministic_views(X: torch.Tensor, n_views: int = 4) -> list[torch.Tensor]:
    """Build 1, 2, or 4 deterministic spatial views ([orig], +flip, +center_zoom, +flip(center_zoom))."""
    nv = int(n_views)
    if nv <= 1:
        return [X]
    views = [X, torch.flip(X, dims=[3])]
    if nv <= 2:
        return views
    _, _, H, W = X.shape
    pad_h = max(1, int(round(0.06 * H))) if H >= 8 else 0
    pad_w = max(1, int(round(0.06 * W))) if W >= 8 else 0
    if pad_h > 0 and pad_w > 0 and (H - 2 * pad_h) >= 4 and (W - 2 * pad_w) >= 4:
        crop = X[:, :, pad_h : H - pad_h, pad_w : W - pad_w]
        X_zoom = F.interpolate(crop, size=(H, W), mode="bilinear", align_corners=False)
    else:
        X_zoom = X
    views.extend([X_zoom, torch.flip(X_zoom, dims=[3])])
    return views[:nv]


@torch.no_grad()
def make_aug_view_2d(
    X: torch.Tensor,
    seed: int,
    pad: int = 2,
    cutout: int = 0,
    jitter: float = 0.06,
) -> torch.Tensor:
    """Create one deterministic mild 2D image augmentation batch [N, C, H, W] on X.device."""
    dev = X.device
    X_f = X.detach().float()
    if X_f.numel() > 0 and float(X_f.max().item()) > 1.5:
        X_f = X_f / 255.0
    N, C, H, W = X_f.shape
    if N == 0:
        return X_f
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    p = min(int(pad), max(0, min(H, W) // 4))
    if p > 0:
        X_pad = F.pad(X_f, (p, p, p, p), mode="reflect")
        dy = torch.randint(0, 2 * p + 1, (N,), generator=g)
        dx = torch.randint(0, 2 * p + 1, (N,), generator=g)
        out = torch.empty_like(X_f, dtype=torch.float32)
        for yy in range(2 * p + 1):
            my = dy == yy
            if not bool(my.any()):
                continue
            for xx in range(2 * p + 1):
                m = my & (dx == xx)
                if bool(m.any()):
                    out[m] = X_pad[m, :, yy : yy + H, xx : xx + W]
    else:
        out = X_f.clone()

    flips = torch.rand((N,), generator=g) < 0.5
    if bool(flips.any()):
        out[flips] = torch.flip(out[flips], dims=[3])

    j = float(jitter)
    if j > 0.0:
        bright = (torch.rand((N, 1, 1, 1), generator=g).to(dev) * 2.0 - 1.0) * j
        contrast = 1.0 + (torch.rand((N, 1, 1, 1), generator=g).to(dev) * 2.0 - 1.0) * j
        ch_gain = 1.0 + (torch.rand((N, C, 1, 1), generator=g).to(dev) * 2.0 - 1.0) * (0.8 * j)
        mu = out.mean(dim=(2, 3), keepdim=True)
        out = ((out - mu) * contrast + mu + bright) * ch_gain
    out = out.clamp(0.0, 1.0)

    c_sz = int(cutout)
    if c_sz > 0 and H >= 8 and W >= 8:
        cy = torch.randint(0, H, (N,), generator=g)
        cx = torch.randint(0, W, (N,), generator=g)
        half = c_sz // 2
        y_grid = torch.arange(H, device=dev).view(1, H, 1)
        x_grid = torch.arange(W, device=dev).view(1, 1, W)
        y0 = (cy - half).clamp(min=0).to(dev).view(N, 1, 1)
        y1 = (cy + c_sz - half).clamp(max=H).to(dev).view(N, 1, 1)
        x0 = (cx - half).clamp(min=0).to(dev).view(N, 1, 1)
        x1 = (cx + c_sz - half).clamp(max=W).to(dev).view(N, 1, 1)
        mask = ~((y_grid >= y0) & (y_grid < y1) & (x_grid >= x0) & (x_grid < x1))
        out = out * mask.unsqueeze(1).float()
    return out


@torch.no_grad()
def make_specaug_view(
    X_mel: torch.Tensor,
    seed: int,
    max_shift: int = 2,
    max_f_mask: int = 5,
    max_t_mask: int = 4,
    noise_std: float = 0.03,
) -> torch.Tensor:
    """Create one deterministic SpecAugment-style 2D spectrogram augmentation batch."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    out = X_mel.detach().float().clone()
    if out.ndim != 3:
        return out
    N, Freq, Time = out.shape
    if N == 0:
        return out
    if int(max_shift) > 0 and Time > 4:
        shifts = torch.randint(-int(max_shift), int(max_shift) + 1, (N,), generator=g)
        for sh in range(-int(max_shift), int(max_shift) + 1):
            if sh == 0:
                continue
            m = shifts == sh
            if bool(m.any()):
                out[m] = torch.roll(out[m], shifts=sh, dims=2)
    fm_hi = min(int(max_f_mask), max(2, Freq // 4))
    tm_hi = min(int(max_t_mask), max(2, Time // 4))
    f0 = torch.randint(0, max(1, Freq - fm_hi), (N,), generator=g)
    fw = torch.randint(1, max(2, fm_hi), (N,), generator=g)
    t0 = torch.randint(0, max(1, Time - tm_hi), (N,), generator=g)
    tw = torch.randint(1, max(2, tm_hi), (N,), generator=g)
    for i in range(N):
        out[i, f0[i] : f0[i] + fw[i], :] = 0.0
        out[i, :, t0[i] : t0[i] + tw[i]] = 0.0
    if float(noise_std) > 0.0:
        out = out + float(noise_std) * torch.randn(out.shape, generator=g, device="cpu").to(out.device)
    return out


def _single_stage_mk(
    X: torch.Tensor,
    L: torch.Tensor,
    gamma: float,
    alpha_lap: float,
) -> torch.Tensor:
    dt = torch.float16 if (L.device.type == "cuda" and L.dtype == torch.float16) else torch.float32
    return fused_gemm_multikernel(X.to(L.device, dtype=dt), L, gamma=gamma, alpha_lap=alpha_lap, scale=1.0)


def _solve_krr_fp64(
    KtK: torch.Tensor,
    KtY: torch.Tensor,
    K_ll: torch.Tensor,
    lam: float,
    inplace: bool = False,
) -> torch.Tensor:
    if inplace:
        KtK.add_(K_ll, alpha=float(lam))
        KtK.diagonal().add_(1e-4)
        L_chol, info = torch.linalg.cholesky_ex(KtK)
        if int(info.item()) == 0:
            return torch.cholesky_solve(KtY, L_chol).float()
        KtK.diagonal().add_(1e-3)
        return torch.linalg.solve(KtK, KtY).float()
    A = KtK + float(lam) * K_ll
    A.diagonal().add_(1e-4)
    L_chol, info = torch.linalg.cholesky_ex(A)
    if int(info.item()) == 0:
        del A
        return torch.cholesky_solve(KtY, L_chol).float()
    A.diagonal().add_(1e-3)
    return torch.linalg.solve(A, KtY).float()


@torch.no_grad()
def _select_best_lam_cpu_kva(
    KtK_full: torch.Tensor,
    KtY_tr: torch.Tensor,
    K_ll_dev: torch.Tensor,
    K_va_cpu: torch.Tensor,
    ym_tr_dev: torch.Tensor,
    y_va_dev: torch.Tensor,
    lams: tuple[float, ...],
    eval_chunk: int = 2048,
) -> tuple[float, float]:
    """Tune KRR lambda without holding full K_va or KtK_va on GPU."""
    best_lam = float(lams[0])
    best_val_acc = -1.0
    nv = int(K_va_cpu.shape[0])
    dev = KtK_full.device
    if dev.type == "cuda" and int(KtK_full.shape[0]) >= 12288:
        torch.cuda.empty_cache()
    for cand_lam in lams:
        a_try = _solve_krr_fp64(KtK_full, KtY_tr, K_ll_dev, lam=float(cand_lam), inplace=False)
        correct = 0
        for s in range(0, nv, int(eval_chunk)):
            e = min(nv, s + int(eval_chunk))
            preds = (K_va_cpu[s:e].to(dev) @ a_try + ym_tr_dev).argmax(dim=1)
            correct += int((preds == y_va_dev[s:e]).sum().item())
        acc = float(correct) / float(max(1, nv))
        if acc > best_val_acc:
            best_val_acc = acc
            best_lam = float(cand_lam)
    return best_lam, best_val_acc


@torch.no_grad()
def _accum_kva_cpu_into_gram(
    KtK_full: torch.Tensor,
    K_va_cpu: torch.Tensor,
    chunk: int = 2048,
) -> None:
    """Stream CPU validation kernel blocks back into GPU fp64 KtK_full."""
    nv = int(K_va_cpu.shape[0])
    dev = KtK_full.device
    for s in range(0, nv, int(chunk)):
        e = min(nv, s + int(chunk))
        fast_gram_accum(KtK_full, K_va_cpu[s:e].to(dev))


class RFMFeatureLearner:
    """Zero-Backprop Recursive Feature Machine (AGOP) over full or diagonal Mahalanobis metrics."""

    def __init__(
        self,
        d_in: int,
        mode: str = "auto",
        kernel: str = "gaussian",
        gamma: float = 0.0,
        adaptive_bandwidth: bool = True,
        reg: float = 1e-3,
        n_iters: int = 5,
        max_landmarks: int = 2048,
        agop_batch_size: int = 256,
        ridge_floor: float = 1e-4,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        self.d_in = int(d_in)
        if mode == "auto":
            self.mode = "full" if self.d_in <= 1024 else "diag"
        elif mode in ("full", "diag"):
            self.mode = mode
        else:
            raise ValueError(f"Unsupported RFM mode: {mode!r}")

        if kernel not in ("gaussian", "laplace"):
            raise ValueError(f"Unsupported RFM kernel: {kernel!r}")
        self.kernel = str(kernel)
        self.gamma_init = float(gamma)
        self.gamma = float(gamma) if gamma > 0.0 else 1.0
        self.adaptive_bandwidth = bool(adaptive_bandwidth) if gamma <= 0.0 else False
        self.reg = float(reg)
        self.n_iters = int(n_iters)
        self.max_landmarks = int(max_landmarks)
        self.agop_batch_size = int(agop_batch_size)
        self.ridge_floor = float(ridge_floor)
        self.seed = int(seed)

        dev_str = str(device)
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            dev_str = "cpu"
        self.device = torch.device(dev_str)

        self.M: torch.Tensor | None = None
        self.M_sqrt: torch.Tensor | None = None
        self.m_diag: torch.Tensor | None = None
        self.m_sqrt: torch.Tensor | None = None
        self._init_metric()

        self.landmarks: torch.Tensor | None = None
        self.alpha: torch.Tensor | None = None
        self.y_mean: torch.Tensor | None = None
        self.history: list[dict[str, float]] = []

    def _init_metric(self) -> None:
        if self.mode == "full":
            self.M = torch.eye(self.d_in, dtype=torch.float32, device=self.device)
            self.M_sqrt = torch.eye(self.d_in, dtype=torch.float32, device=self.device)
            self.m_diag = None
            self.m_sqrt = None
        else:
            self.m_diag = torch.ones(self.d_in, dtype=torch.float32, device=self.device)
            self.m_sqrt = torch.ones(self.d_in, dtype=torch.float32, device=self.device)
            self.M = None
            self.M_sqrt = None

    @torch.no_grad()
    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Project raw inputs `[N, d_in]` into the learned Mahalanobis feature space."""
        Xf = X.to(self.device, dtype=torch.float32)
        if self.mode == "full":
            assert self.M_sqrt is not None
            return Xf @ self.M_sqrt
        assert self.m_sqrt is not None
        return Xf * self.m_sqrt

    @torch.no_grad()
    def _mahalanobis_kernel(self, X: torch.Tensor, Z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute pairwise Mahalanobis distances and Gaussian or Laplace RBF kernel."""
        Xt = self.transform(X)
        Zt = self.transform(Z)
        x2 = (Xt * Xt).sum(dim=1, keepdim=True)
        z2 = (Zt * Zt).sum(dim=1, keepdim=True).T
        dist2 = (x2 + z2 - 2.0 * (Xt @ Zt.T)).clamp(min=0.0)
        dist = torch.sqrt(dist2 + 1e-8)
        if self.kernel == "gaussian":
            K = torch.exp(-0.5 * (self.gamma * self.gamma) * dist2)
        else:
            K = torch.exp(-self.gamma * dist)
        return dist, K

    @torch.no_grad()
    def _calibrate_gamma(self, X: torch.Tensor) -> float:
        n = min(512, int(X.shape[0]))
        if n < 2:
            return 1.0
        sub = self.transform(X[:n])
        x2 = (sub * sub).sum(dim=1, keepdim=True)
        d2 = (x2 + x2.T - 2.0 * (sub @ sub.T)).clamp(min=0.0)
        tri = torch.triu_indices(n, n, offset=1, device=self.device)
        dists = torch.sqrt(d2[tri[0], tri[1]] + 1e-8)
        med = float(torch.median(dists).item())
        return 1.0 / max(med, 1e-3)

    @torch.no_grad()
    def _solve_kernel_ridge(
        self,
        X: torch.Tensor,
        Y_c: torch.Tensor,
        Z: torch.Tensor,
        exact: bool,
    ) -> torch.Tensor:
        """Solve closed-form Kernel Ridge (exact Cholesky or chunked Nyström ridge) in fp64."""
        m = int(Z.shape[0])
        if exact:
            _, K = self._mahalanobis_kernel(X, Z)
            A = K.double()
            A.diagonal().add_(self.reg)
            B = Y_c.double()
            L, info = torch.linalg.cholesky_ex(A)
            if int(info.item()) == 0:
                return torch.cholesky_solve(B, L).float()
            A.diagonal().add_(1e-4)
            return torch.linalg.solve(A, B).float()

        _, K_zz = self._mahalanobis_kernel(Z, Z)
        KtK = torch.zeros((m, m), dtype=torch.float64, device=self.device)
        KtY = torch.zeros((m, int(Y_c.shape[1])), dtype=torch.float64, device=self.device)
        N = int(X.shape[0])
        chunk = 2048
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            _, K_b = self._mahalanobis_kernel(X[s:e], Z)
            fast_gram_accum(KtK, K_b)
            fast_gram_accum(KtY, K_b, Y_c[s:e])
        A = KtK + self.reg * K_zz.double()
        A.diagonal().add_(1e-5)
        L, info = torch.linalg.cholesky_ex(A)
        if int(info.item()) == 0:
            return torch.cholesky_solve(KtY, L).float()
        A.diagonal().add_(1e-4)
        return torch.linalg.solve(A, KtY).float()

    @torch.no_grad()
    def _update_agop(self, X: torch.Tensor, Z: torch.Tensor, alpha: torch.Tensor) -> None:
        """Compute analytical AGOP `(1/N) sum_i J_f(x_i)^T J_f(x_i)` and update Mahalanobis metric M."""
        N = int(X.shape[0])
        C = int(alpha.shape[1])
        if C > 32:
            # Compress multi-output gradients via SVD of alpha so high-dimensional targets stay fast & exact
            U_a, S_a, _ = torch.linalg.svd(alpha.float(), full_matrices=False)
            k_eff = min(32, int(S_a.shape[0]))
            alpha_eff = U_a[:, :k_eff] * S_a[:k_eff].unsqueeze(0)
        else:
            alpha_eff = alpha.float()
        C_eff = int(alpha_eff.shape[1])

        if self.mode == "full":
            assert self.M is not None
            agop = torch.zeros((self.d_in, self.d_in), dtype=torch.float64, device=self.device)
        else:
            assert self.m_diag is not None
            agop_diag = torch.zeros(self.d_in, dtype=torch.float64, device=self.device)

        # Sample up to 2048 rows deterministically for AGOP estimation when N is large
        if N > 2048:
            gen = torch.Generator(device="cpu").manual_seed(self.seed + len(self.history))
            idx_ag = torch.randperm(N, generator=gen)[:2048].to(self.device)
            X_ag = X[idx_ag]
        else:
            X_ag = X
        N_ag = int(X_ag.shape[0])

        for s in range(0, N_ag, self.agop_batch_size):
            e = min(N_ag, s + self.agop_batch_size)
            Xb = X_ag[s:e]
            dist, K = self._mahalanobis_kernel(Xb, Z)
            if self.kernel == "gaussian":
                G = -(self.gamma * self.gamma) * K
            else:
                G = torch.where(dist > 1e-5, -self.gamma * K / dist, torch.zeros_like(K))
            for c in range(C_eff):
                ga_c = G * alpha_eff[:, c].unsqueeze(0)
                raw_grad = ga_c.sum(dim=1, keepdim=True) * Xb - ga_c @ Z
                if self.mode == "full":
                    grad = raw_grad @ self.M  # type: ignore[operator]
                    agop.add_((grad.T @ grad).double())
                else:
                    grad = raw_grad * self.m_diag  # type: ignore[operator]
                    agop_diag.add_(grad.pow(2).sum(dim=0).double())

        if self.mode == "full":
            agop = 0.5 * (agop + agop.T) / max(1, N_ag)
            evals, evecs = torch.linalg.eigh(agop)
            evals = evals.clamp(min=0.0)
            max_ev = float(evals.max().item())
            if max_ev > 1e-12:
                evals = evals / max_ev
            else:
                evals = torch.ones(self.d_in, dtype=torch.float64, device=self.device)
            evals = ((1.0 - self.ridge_floor) * evals + self.ridge_floor).clamp(min=1e-9)
            self.M = ((evecs * evals.unsqueeze(0)) @ evecs.T).float()
            self.M_sqrt = ((evecs * torch.sqrt(evals).unsqueeze(0)) @ evecs.T).float()
        else:
            agop_diag = agop_diag / max(1, N_ag)
            mean_v = float(agop_diag.mean().item())
            if mean_v > 1e-12:
                agop_diag = agop_diag / mean_v
            else:
                agop_diag = torch.ones(self.d_in, dtype=torch.float64, device=self.device)
            diag_floor = max(self.ridge_floor, 0.05)
            m_new = ((1.0 - diag_floor) * agop_diag + diag_floor).clamp(min=1e-6)
            self.m_diag = m_new.float()
            self.m_sqrt = torch.sqrt(self.m_diag)

    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        X_val: torch.Tensor | None = None,
        Y_val: torch.Tensor | None = None,
        reset_metric: bool = True,
    ) -> dict[str, Any]:
        """Fit Kernel Ridge + `n_iters` closed-form AGOP feature learning iterations."""
        Xf = X.to(self.device, dtype=torch.float32)
        Yf = Y.to(self.device, dtype=torch.float32)
        if Yf.ndim == 1:
            Yf = Yf.unsqueeze(1)
        N = int(Xf.shape[0])
        if N == 0:
            raise RuntimeError("Cannot fit RFMFeatureLearner on empty data.")

        if reset_metric:
            self._init_metric()
        self.history = []

        self.y_mean = Yf.mean(dim=0, keepdim=True)
        Y_c = Yf - self.y_mean

        exact = N <= self.max_landmarks
        if exact:
            Z = Xf
        else:
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            perm = torch.randperm(N, generator=gen)[: self.max_landmarks].to(self.device)
            Z = Xf[perm]
        self.landmarks = Z

        if self.gamma_init <= 0.0:
            self.gamma = self._calibrate_gamma(Z)
        else:
            self.gamma = self.gamma_init

        has_val = X_val is not None and Y_val is not None and int(X_val.shape[0]) > 0
        if has_val:
            assert X_val is not None and Y_val is not None
            Xvf = X_val.to(self.device, dtype=torch.float32)
            Yvf = Y_val.to(self.device, dtype=torch.float32)
            if Yvf.ndim == 1:
                Yvf = Yvf.unsqueeze(1)
        else:
            Xvf, Yvf = None, None

        best_val_mse = float("inf")
        best_state: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float] | None = None

        for it in range(self.n_iters + 1):
            if self.gamma_init <= 0.0 and (it == 0 or self.adaptive_bandwidth):
                self.gamma = self._calibrate_gamma(Z)
            alpha = self._solve_kernel_ridge(Xf, Y_c, Z, exact=exact)
            self.alpha = alpha
            pred_tr = self.predict(Xf)
            tr_mse = float(((pred_tr - Yf) ** 2).mean().item())
            rec: dict[str, float] = {"iter": float(it), "train_mse": tr_mse, "gamma": round(self.gamma, 5)}

            if has_val and Xvf is not None and Yvf is not None:
                pred_va = self.predict(Xvf)
                va_mse = float(((pred_va - Yvf) ** 2).mean().item())
                rec["val_mse"] = va_mse
                if va_mse <= best_val_mse:
                    best_val_mse = va_mse
                    if self.mode == "full":
                        best_state = (alpha.clone(), self.M.clone() if self.M is not None else None, self.M_sqrt.clone() if self.M_sqrt is not None else None, float(self.gamma))
                    else:
                        best_state = (alpha.clone(), self.m_diag.clone() if self.m_diag is not None else None, self.m_sqrt.clone() if self.m_sqrt is not None else None, float(self.gamma))
            self.history.append(rec)

            if it < self.n_iters:
                self._update_agop(Xf, Z, alpha)

        if best_state is not None:
            self.alpha = best_state[0]
            if self.mode == "full":
                self.M, self.M_sqrt = best_state[1], best_state[2]
            else:
                self.m_diag, self.m_sqrt = best_state[1], best_state[2]
            self.gamma = best_state[3]

        out: dict[str, Any] = {
            "mode": self.mode,
            "n_samples": N,
            "n_landmarks": int(Z.shape[0]),
            "gamma": round(self.gamma, 5),
            "iter0_train_mse": self.history[0]["train_mse"],
            "final_train_mse": self.history[-1]["train_mse"],
            "history": list(self.history),
        }
        if has_val:
            out["iter0_val_mse"] = self.history[0]["val_mse"]
            out["best_val_mse"] = best_val_mse
            out["mse_reduction_ratio"] = self.history[0]["val_mse"] / max(best_val_mse, 1e-12)
        return out

    @torch.no_grad()
    def predict(self, X: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        """Predict outputs `[N, C]` for inputs `X` in bounded memory."""
        if self.landmarks is None or self.alpha is None or self.y_mean is None:
            raise RuntimeError("RFMFeatureLearner must be fitted before calling predict().")
        N = int(X.shape[0])
        C = int(self.alpha.shape[1])
        out = torch.empty((N, C), dtype=torch.float32, device=self.device)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            _, K = self._mahalanobis_kernel(X[s:e].to(self.device, dtype=torch.float32), self.landmarks)
            out[s:e] = K @ self.alpha + self.y_mean
        return out

    @torch.no_grad()
    def top_subspace(self, k: int) -> torch.Tensor:
        """Return top-`k` orthonormal eigenvectors `[d_in, k]` (full) or top-`k` indices `[k]` (diag)."""
        if self.mode == "full":
            assert self.M is not None
            _, evecs = torch.linalg.eigh(self.M)
            return evecs[:, -k:].flip(dims=[1])
        assert self.m_diag is not None
        return torch.topk(self.m_diag, k=min(k, self.d_in)).indices

    def state_dict(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "mode": self.mode,
            "kernel": self.kernel,
            "gamma_init": self.gamma_init,
            "gamma": self.gamma,
            "adaptive_bandwidth": self.adaptive_bandwidth,
            "reg": self.reg,
            "n_iters": self.n_iters,
            "max_landmarks": self.max_landmarks,
            "agop_batch_size": self.agop_batch_size,
            "ridge_floor": self.ridge_floor,
            "seed": self.seed,
            "M": self.M.cpu() if self.M is not None else None,
            "M_sqrt": self.M_sqrt.cpu() if self.M_sqrt is not None else None,
            "m_diag": self.m_diag.cpu() if self.m_diag is not None else None,
            "m_sqrt": self.m_sqrt.cpu() if self.m_sqrt is not None else None,
            "landmarks": self.landmarks.cpu() if self.landmarks is not None else None,
            "alpha": self.alpha.cpu() if self.alpha is not None else None,
            "y_mean": self.y_mean.cpu() if self.y_mean is not None else None,
            "history": self.history,
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.d_in = int(st["d_in"])
        self.mode = str(st["mode"])
        self.kernel = str(st.get("kernel", "gaussian"))
        self.gamma_init = float(st["gamma_init"])
        self.gamma = float(st["gamma"])
        self.adaptive_bandwidth = bool(st.get("adaptive_bandwidth", self.gamma_init <= 0.0))
        self.reg = float(st["reg"])
        self.n_iters = int(st["n_iters"])
        self.max_landmarks = int(st["max_landmarks"])
        self.agop_batch_size = int(st["agop_batch_size"])
        self.ridge_floor = float(st["ridge_floor"])
        self.seed = int(st["seed"])
        self.M = st["M"].to(self.device) if st["M"] is not None else None
        self.M_sqrt = st["M_sqrt"].to(self.device) if st["M_sqrt"] is not None else None
        self.m_diag = st["m_diag"].to(self.device) if st["m_diag"] is not None else None
        self.m_sqrt = st["m_sqrt"].to(self.device) if st["m_sqrt"] is not None else None
        self.landmarks = st["landmarks"].to(self.device) if st["landmarks"] is not None else None
        self.alpha = st["alpha"].to(self.device) if st["alpha"] is not None else None
        self.y_mean = st["y_mean"].to(self.device) if st["y_mean"] is not None else None
        self.history = list(st.get("history", []))

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cuda") -> "RFMFeatureLearner":
        st = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(
            d_in=int(st["d_in"]),
            mode=str(st["mode"]),
            kernel=str(st.get("kernel", "gaussian")),
            gamma=float(st["gamma_init"]),
            adaptive_bandwidth=bool(st.get("adaptive_bandwidth", True)),
            reg=float(st["reg"]),
            n_iters=int(st["n_iters"]),
            max_landmarks=int(st["max_landmarks"]),
            agop_batch_size=int(st["agop_batch_size"]),
            ridge_floor=float(st["ridge_floor"]),
            device=device,
            seed=int(st["seed"]),
        )
        obj.load_state_dict(st)
        return obj


class LowRankRFM:
    """Zero-Backprop Low-Rank + Diagonal-Floor AGOP Recursive Feature Machine in O(d * r)."""

    def __init__(
        self,
        d_in: int,
        rank: int = 128,
        kernel: str = "laplace",
        gamma: float = 0.0,
        adaptive_bandwidth: bool = True,
        reg: float = 1e-3,
        n_iters: int = 4,
        max_landmarks: int = 3072,
        agop_batch_size: int = 512,
        ridge_floor: float = 1e-4,
        oversample: int = 24,
        power_iters: int = 2,
        agop_max_samples: int = 2048,
        agop_max_outputs: int = 24,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        if kernel not in ("gaussian", "laplace"):
            raise ValueError(f"Unsupported kernel: {kernel!r}")
        self.d_in = int(d_in)
        self.rank = min(int(rank), self.d_in)
        self.kernel = str(kernel)
        self.gamma_init = float(gamma)
        self.gamma = float(gamma) if gamma > 0.0 else 1.0
        self.adaptive_bandwidth = bool(adaptive_bandwidth) if gamma <= 0.0 else False
        self.reg = float(reg)
        self.n_iters = int(n_iters)
        self.max_landmarks = int(max_landmarks)
        self.agop_batch_size = int(agop_batch_size)
        self.ridge_floor = float(ridge_floor)
        self.oversample = int(oversample)
        self.power_iters = int(power_iters)
        self.agop_max_samples = max(1, int(agop_max_samples))
        self.agop_max_outputs = max(1, int(agop_max_outputs))
        self.seed = int(seed)

        dev_str = str(device)
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            dev_str = "cpu"
        self.device = torch.device(dev_str)

        self.U: torch.Tensor | None = None
        self.evals: torch.Tensor | None = None
        self.P: torch.Tensor | None = None  # U * sqrt(evals), where evals in [0, 1 - ridge_floor]
        self._init_metric()

        self.landmarks: torch.Tensor | None = None
        self.alpha: torch.Tensor | None = None
        self.y_mean: torch.Tensor | None = None
        self.history: list[dict[str, float]] = []

    def _init_metric(self) -> None:
        # Initial metric M = I = 0 * U U^T + 1.0 * I, represented identically via P=None
        self.U = None
        self.evals = None
        self.P = None

    @torch.no_grad()
    def _apply_M(self, V: torch.Tensor) -> torch.Tensor:
        """Apply M = U diag(evals) U^T + ridge_floor * I (or I at init) to V [d, k]."""
        if self.U is None or self.evals is None:
            return V
        ut_v = self.U.T @ V
        return self.U @ (self.evals.unsqueeze(1) * ut_v) + self.ridge_floor * V

    @torch.no_grad()
    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Project inputs [N, d_in] into the [rank + tail] or low-rank weighted subspace."""
        Xf = X.to(self.device, dtype=torch.float32)
        if self.P is None:
            return Xf
        return Xf @ self.P

    @torch.no_grad()
    def _mahalanobis_kernel(
        self,
        X: torch.Tensor,
        Z: torch.Tensor,
        X_P: torch.Tensor | None = None,
        Z_P: torch.Tensor | None = None,
        x2_raw: torch.Tensor | None = None,
        z2_raw: torch.Tensor | None = None,
        x2_P: torch.Tensor | None = None,
        z2_P: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact d_M(x, z)^2 = ||P^T(x-z)||^2 + floor * ||x-z||^2 and RBF kernel."""
        Xf = X.to(self.device, dtype=torch.float32)
        Zf = Z.to(self.device, dtype=torch.float32)
        xr2 = (Xf * Xf).sum(dim=1, keepdim=True) if x2_raw is None else x2_raw
        zr2 = (Zf * Zf).sum(dim=1, keepdim=True).T if z2_raw is None else z2_raw
        raw_d2 = (xr2 + zr2 - 2.0 * (Xf @ Zf.T)).clamp(min=0.0)

        if self.P is None:
            dist2 = raw_d2
        else:
            Xp = Xf @ self.P if X_P is None else X_P
            Zp = Zf @ self.P if Z_P is None else Z_P
            xp2 = (Xp * Xp).sum(dim=1, keepdim=True) if x2_P is None else x2_P
            zp2 = (Zp * Zp).sum(dim=1, keepdim=True).T if z2_P is None else z2_P
            proj_d2 = (xp2 + zp2 - 2.0 * (Xp @ Zp.T)).clamp(min=0.0)
            dist2 = proj_d2 + self.ridge_floor * raw_d2

        dist = torch.sqrt(dist2 + 1e-8)
        if self.kernel == "gaussian":
            K = torch.exp(-0.5 * (self.gamma * self.gamma) * dist2)
        else:
            K = torch.exp(-self.gamma * dist)
        return dist, K

    @torch.no_grad()
    def _calibrate_gamma(self, Z: torch.Tensor) -> float:
        n = min(512, int(Z.shape[0]))
        if n < 2:
            return 1.0
        sub = Z[:n].to(self.device, dtype=torch.float32)
        dist, _ = self._mahalanobis_kernel(sub, sub)
        tri = torch.triu_indices(n, n, offset=1, device=self.device)
        med = float(torch.median(dist[tri[0], tri[1]]).item())
        return 1.0 / max(med, 1e-3)

    @torch.no_grad()
    def _solve_kernel_ridge(
        self,
        Xf: torch.Tensor,
        Y_c: torch.Tensor,
        Z: torch.Tensor,
        exact: bool,
        chunk: int = 4096,
    ) -> torch.Tensor:
        """Fast TF32 chunked accumulation + exact fp64 m x m Cholesky solve."""
        m = int(Z.shape[0])
        if exact:
            _, K = self._mahalanobis_kernel(Xf, Z)
            A = K.double()
            A.diagonal().add_(self.reg)
            B = Y_c.double()
            L, info = torch.linalg.cholesky_ex(A)
            if int(info.item()) == 0:
                return torch.cholesky_solve(B, L).float()
            A.diagonal().add_(1e-4)
            return torch.linalg.solve(A, B).float()

        Z_P = None if self.P is None else Z @ self.P
        z2_raw = (Z * Z).sum(dim=1, keepdim=True).T
        z2_P = None if Z_P is None else (Z_P * Z_P).sum(dim=1, keepdim=True).T
        _, K_zz = self._mahalanobis_kernel(Z, Z, X_P=Z_P, Z_P=Z_P, x2_raw=z2_raw.T, z2_raw=z2_raw, x2_P=None if z2_P is None else z2_P.T, z2_P=z2_P)

        KtK = torch.zeros((m, m), dtype=torch.float64, device=self.device)
        KtY = torch.zeros((m, int(Y_c.shape[1])), dtype=torch.float64, device=self.device)
        N = int(Xf.shape[0])
        for s in range(0, N, int(chunk)):
            e = min(N, s + int(chunk))
            _, K_b = self._mahalanobis_kernel(Xf[s:e], Z, Z_P=Z_P, z2_raw=z2_raw, z2_P=z2_P)
            fast_gram_accum(KtK, K_b)
            fast_gram_accum(KtY, K_b, Y_c[s:e])
        A = KtK + self.reg * K_zz.double()
        A.diagonal().add_(1e-5)
        L, info = torch.linalg.cholesky_ex(A)
        if int(info.item()) == 0:
            return torch.cholesky_solve(KtY, L).float()
        A.diagonal().add_(1e-4)
        return torch.linalg.solve(A, KtY).float()

    @torch.no_grad()
    def _update_agop_lowrank(self, Xf: torch.Tensor, Z: torch.Tensor, alpha: torch.Tensor) -> None:
        """Matrix-free exact/randomized AGOP top-r eigenspace update in O(d * r) memory."""
        N = int(Xf.shape[0])
        m = int(Z.shape[0])
        if int(alpha.shape[1]) > self.agop_max_outputs:
            U_a, S_a, _ = torch.linalg.svd(alpha.float(), full_matrices=False)
            k_eff = min(self.agop_max_outputs, int(S_a.shape[0]))
            alpha_eff = U_a[:, :k_eff] * S_a[:k_eff].unsqueeze(0)
        else:
            alpha_eff = alpha.float()
        C_eff = int(alpha_eff.shape[1])

        N_max_ag = self.agop_max_samples
        if N > N_max_ag:
            gen = torch.Generator(device="cpu").manual_seed(self.seed + len(self.history))
            idx_ag = torch.randperm(N, generator=gen)[:N_max_ag].to(self.device)
            X_ag = Xf[idx_ag]
        else:
            X_ag = Xf
        N_ag = int(X_ag.shape[0])

        # Precompute [N_ag, m] kernel gradient matrix G cleanly in bounded chunks
        Z_P = None if self.P is None else Z @ self.P
        z2_raw = (Z * Z).sum(dim=1, keepdim=True).T
        z2_P = None if Z_P is None else (Z_P * Z_P).sum(dim=1, keepdim=True).T
        G_batches: list[torch.Tensor] = []
        for s in range(0, N_ag, self.agop_batch_size):
            e = min(N_ag, s + self.agop_batch_size)
            dist, K = self._mahalanobis_kernel(X_ag[s:e], Z, Z_P=Z_P, z2_raw=z2_raw, z2_P=z2_P)
            if self.kernel == "gaussian":
                G_b = -(self.gamma * self.gamma) * K
            else:
                G_b = torch.where(dist > 1e-5, -self.gamma * K / dist, torch.zeros_like(K))
            G_batches.append(G_b)
        G_full = torch.cat(G_batches, dim=0)  # [N_ag, m]
        S_full = G_full @ alpha_eff  # [N_ag, C_eff]

        use_batched_agop = self.device.type == "cuda" and C_eff >= 4 and N_ag >= 128
        if use_batched_agop:
            # Keep exact fp32 (TF32 Tensor Cores on Ampere+): bfloat16's 7-bit mantissa loses precision in
            # the difference h_blk = s_blk * X_Om - G @ (a_blk * Z_Om), whereas batched fp32 is exact and 3x faster!
            G_mm = G_full.contiguous()
            G_mm_t = G_mm.T.contiguous()

        def _agop_matmul(Omega: torch.Tensor) -> torch.Tensor:
            k_col = int(Omega.shape[1])
            M_Om = self._apply_M(Omega)  # [d_in, k_col]
            X_Om = X_ag @ M_Om  # [N_ag, k_col]
            Z_Om = Z @ M_Om  # [m, k_col]

            W_X = torch.zeros((N_ag, k_col), dtype=torch.float32, device=self.device)
            W_Z = torch.zeros((m, k_col), dtype=torch.float32, device=self.device)
            if use_batched_agop:
                b_c = max(1, min(C_eff, max(1, 2048 // max(1, k_col))))
                for c0 in range(0, C_eff, b_c):
                    c1 = min(C_eff, c0 + b_c)
                    bc = c1 - c0
                    a_blk = alpha_eff[:, c0:c1]  # [m, bc]
                    s_blk = S_full[:, c0:c1]     # [N_ag, bc]
                    rhs1 = (a_blk.unsqueeze(2) * Z_Om.unsqueeze(1)).reshape(m, bc * k_col)
                    g_rhs1 = (G_mm @ rhs1).reshape(N_ag, bc, k_col)
                    h_blk = s_blk.unsqueeze(2) * X_Om.unsqueeze(1) - g_rhs1  # [N_ag, bc, k_col]
                    W_X.add_((s_blk.unsqueeze(2) * h_blk).sum(dim=1))
                    h_flat = h_blk.reshape(N_ag, bc * k_col)
                    gt_h = (G_mm_t @ h_flat).reshape(m, bc, k_col)
                    W_Z.add_((a_blk.unsqueeze(2) * gt_h).sum(dim=1))
            else:
                for c in range(C_eff):
                    s_c = S_full[:, c : c + 1]
                    a_c = alpha_eff[:, c : c + 1]
                    h_c = s_c * X_Om - G_full @ (a_c * Z_Om)  # [N_ag, k_col]
                    W_X.add_(s_c * h_c)
                    W_Z.add_(a_c * (G_full.T @ h_c))
            raw_out = (X_ag.T @ W_X - Z.T @ W_Z) / float(max(1, N_ag))
            return self._apply_M(raw_out)

        k_proj = min(self.d_in, self.rank + self.oversample)
        if k_proj >= self.d_in:
            # Exact dense matrix without sampling noise when d_in is small
            Om = torch.eye(self.d_in, dtype=torch.float32, device=self.device)
            agop_mat = _agop_matmul(Om)
            agop_mat = 0.5 * (agop_mat + agop_mat.T)
            evals, evecs = torch.linalg.eigh(agop_mat.double())
            r_eff = min(self.rank, self.d_in)
            top_ev = evals[-r_eff:].flip(dims=[0]).clamp(min=0.0)
            top_U = evecs[:, -r_eff:].flip(dims=[1]).float()
        else:
            gen_r = torch.Generator(device="cpu").manual_seed(self.seed + 700 + len(self.history))
            if self.U is not None and int(self.U.shape[0]) == self.d_in and int(self.U.shape[1]) > 0:
                r_prev = min(int(self.U.shape[1]), k_proj)
                n_rand = k_proj - r_prev
                if n_rand > 0:
                    Om_rand = torch.randn((self.d_in, n_rand), generator=gen_r, dtype=torch.float32).to(self.device)
                    Om, _ = torch.linalg.qr(torch.cat([self.U[:, :r_prev], Om_rand], dim=1), mode="reduced")
                else:
                    Om = self.U[:, :k_proj]
            else:
                Om = torch.randn((self.d_in, k_proj), generator=gen_r, dtype=torch.float32).to(self.device)
            Y = _agop_matmul(Om)
            Q, _ = torch.linalg.qr(Y, mode="reduced")
            for _ in range(self.power_iters):
                Y = _agop_matmul(Q)
                Q, _ = torch.linalg.qr(Y, mode="reduced")
            AQ = _agop_matmul(Q)
            B = Q.T @ AQ
            B = 0.5 * (B + B.T)
            evals_b, evecs_b = torch.linalg.eigh(B.double())
            r_eff = min(self.rank, int(Q.shape[1]))
            top_ev = evals_b[-r_eff:].flip(dims=[0]).clamp(min=0.0)
            top_U = (Q @ evecs_b[:, -r_eff:].flip(dims=[1]).float())
            top_U, _ = torch.linalg.qr(top_U, mode="reduced")

        max_ev = float(top_ev.max().item()) if top_ev.numel() > 0 else 0.0
        if max_ev > 1e-12:
            norm_ev = ((1.0 - self.ridge_floor) * (top_ev / max_ev)).float()
        else:
            norm_ev = torch.zeros_like(top_ev, dtype=torch.float32)

        self.U = top_U.contiguous()
        self.evals = norm_ev.contiguous()
        self.P = (self.U * torch.sqrt(self.evals.clamp(min=0.0)).unsqueeze(0)).contiguous()

    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        X_val: torch.Tensor | None = None,
        Y_val: torch.Tensor | None = None,
        reset_metric: bool = True,
    ) -> dict[str, Any]:
        """Fit Nystrom/exact Kernel Ridge + `n_iters` low-rank AGOP updates."""
        Xf = X.to(self.device, dtype=torch.float32)
        Yf = Y.to(self.device, dtype=torch.float32)
        if Yf.ndim == 1:
            Yf = Yf.unsqueeze(1)
        N = int(Xf.shape[0])
        if N == 0:
            raise RuntimeError("Cannot fit LowRankRFM on empty dataset.")

        if reset_metric:
            self._init_metric()
        self.history = []

        self.y_mean = Yf.mean(dim=0, keepdim=True)
        Y_c = Yf - self.y_mean

        exact = N <= self.max_landmarks
        if exact:
            Z = Xf
        else:
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            perm = torch.randperm(N, generator=gen)[: self.max_landmarks].to(self.device)
            Z = Xf[perm]
        self.landmarks = Z

        has_val = X_val is not None and Y_val is not None and int(X_val.shape[0]) > 0
        if has_val:
            assert X_val is not None and Y_val is not None
            Xvf = X_val.to(self.device, dtype=torch.float32)
            Yvf = Y_val.to(self.device, dtype=torch.float32)
            if Yvf.ndim == 1:
                Yvf = Yvf.unsqueeze(1)
        else:
            Xvf, Yvf = None, None

        best_val_mse = float("inf")
        best_state: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, float] | None = None

        for it in range(self.n_iters + 1):
            if self.gamma_init <= 0.0 and (it == 0 or self.adaptive_bandwidth):
                self.gamma = self._calibrate_gamma(Z)
            elif it == 0:
                self.gamma = self.gamma_init

            alpha = self._solve_kernel_ridge(Xf, Y_c, Z, exact=exact)
            self.alpha = alpha
            pred_tr = self.predict(Xf)
            tr_mse = float((pred_tr - Yf).pow(2).mean().item())
            rec: dict[str, float] = {"iter": float(it), "train_mse": tr_mse, "gamma": round(self.gamma, 5)}

            if has_val and Xvf is not None and Yvf is not None:
                pred_va = self.predict(Xvf)
                va_mse = float((pred_va - Yvf).pow(2).mean().item())
                rec["val_mse"] = va_mse
                if va_mse <= best_val_mse:
                    best_val_mse = va_mse
                    best_state = (
                        alpha.clone(),
                        None if self.U is None else self.U.clone(),
                        None if self.evals is None else self.evals.clone(),
                        None if self.P is None else self.P.clone(),
                        float(self.gamma),
                    )
            self.history.append(rec)

            if it < self.n_iters:
                self._update_agop_lowrank(Xf, Z, alpha)

        if best_state is not None:
            self.alpha, self.U, self.evals, self.P, self.gamma = best_state

        return {
            "history": self.history,
            "best_val_mse": best_val_mse if has_val else self.history[-1]["train_mse"],
            "gamma": self.gamma,
        }

    @torch.no_grad()
    def predict(self, X: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        if self.landmarks is None or self.alpha is None or self.y_mean is None:
            raise RuntimeError("LowRankRFM must be fitted before calling predict().")
        N = int(X.shape[0])
        C = int(self.alpha.shape[1])
        Z_P = None if self.P is None else self.landmarks @ self.P
        z2_raw = (self.landmarks * self.landmarks).sum(dim=1, keepdim=True).T
        z2_P = None if Z_P is None else (Z_P * Z_P).sum(dim=1, keepdim=True).T

        out = torch.empty((N, C), dtype=torch.float32, device=self.device)
        for s in range(0, N, int(chunk)):
            e = min(N, s + int(chunk))
            _, K_b = self._mahalanobis_kernel(X[s:e], self.landmarks, Z_P=Z_P, z2_raw=z2_raw, z2_P=z2_P)
            out[s:e] = K_b @ self.alpha + self.y_mean
        return out

    @torch.no_grad()
    def full_metric_matrix(self) -> torch.Tensor:
        """Materialize full `[d_in, d_in]` metric tensor (for small-d diagnostics/tests only)."""
        eye = torch.eye(self.d_in, dtype=torch.float32, device=self.device)
        if self.U is None or self.evals is None:
            return eye
        return (self.U * self.evals.unsqueeze(0)) @ self.U.T + self.ridge_floor * eye

    def state_dict(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "rank": self.rank,
            "kernel": self.kernel,
            "gamma_init": self.gamma_init,
            "gamma": self.gamma,
            "adaptive_bandwidth": self.adaptive_bandwidth,
            "reg": self.reg,
            "n_iters": self.n_iters,
            "max_landmarks": self.max_landmarks,
            "agop_batch_size": self.agop_batch_size,
            "ridge_floor": self.ridge_floor,
            "oversample": self.oversample,
            "power_iters": self.power_iters,
            "agop_max_samples": self.agop_max_samples,
            "agop_max_outputs": self.agop_max_outputs,
            "seed": self.seed,
            "U": None if self.U is None else self.U.detach().cpu().clone(),
            "evals": None if self.evals is None else self.evals.detach().cpu().clone(),
            "P": None if self.P is None else self.P.detach().cpu().clone(),
            "landmarks": None if self.landmarks is None else self.landmarks.detach().cpu().clone(),
            "alpha": None if self.alpha is None else self.alpha.detach().cpu().clone(),
            "y_mean": None if self.y_mean is None else self.y_mean.detach().cpu().clone(),
            "history": list(self.history),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.d_in = int(st["d_in"])
        self.rank = int(st["rank"])
        self.kernel = str(st["kernel"])
        self.gamma_init = float(st["gamma_init"])
        self.gamma = float(st["gamma"])
        self.adaptive_bandwidth = bool(st["adaptive_bandwidth"])
        self.reg = float(st["reg"])
        self.n_iters = int(st["n_iters"])
        self.max_landmarks = int(st["max_landmarks"])
        self.agop_batch_size = int(st["agop_batch_size"])
        self.ridge_floor = float(st["ridge_floor"])
        self.oversample = int(st["oversample"])
        self.power_iters = int(st["power_iters"])
        self.agop_max_samples = int(st.get("agop_max_samples", 2048))
        self.agop_max_outputs = int(st.get("agop_max_outputs", 24))
        self.seed = int(st["seed"])
        self.U = None if st.get("U") is None else st["U"].to(self.device).clone()
        self.evals = None if st.get("evals") is None else st["evals"].to(self.device).clone()
        self.P = None if st.get("P") is None else st["P"].to(self.device).clone()
        self.landmarks = None if st.get("landmarks") is None else st["landmarks"].to(self.device).clone()
        self.alpha = None if st.get("alpha") is None else st["alpha"].to(self.device).clone()
        self.y_mean = None if st.get("y_mean") is None else st["y_mean"].to(self.device).clone()
        self.history = list(st.get("history", []))

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cuda") -> "LowRankRFM":
        st = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(
            d_in=int(st["d_in"]),
            rank=int(st["rank"]),
            kernel=str(st["kernel"]),
            gamma=float(st["gamma_init"]),
            adaptive_bandwidth=bool(st["adaptive_bandwidth"]),
            reg=float(st["reg"]),
            n_iters=int(st["n_iters"]),
            max_landmarks=int(st["max_landmarks"]),
            agop_batch_size=int(st["agop_batch_size"]),
            ridge_floor=float(st["ridge_floor"]),
            oversample=int(st["oversample"]),
            power_iters=int(st["power_iters"]),
            device=device,
            seed=int(st["seed"]),
        )
        obj.load_state_dict(st)
        return obj


class AGOPOperator:
    """Unified zero-backprop AGOP operator (exact fp64 RFM or matrix-free O(d*r) LowRankRFM)."""

    def __init__(
        self,
        d_in: int,
        rank: int = 256,
        exact_threshold: int = 512,
        kernel: str = "laplace",
        reg: float = 0.15,
        n_iters: int = 2,
        max_landmarks: int = 3072,
        agop_max_samples: int = 2048,
        agop_max_outputs: int = 100,
        power: float = 0.50,
        default_beta: float = 0.0,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        self.d_in = int(d_in)
        self.rank = min(int(rank), self.d_in)
        self.exact_threshold = int(exact_threshold)
        self.kernel = str(kernel)
        self.reg = float(reg)
        self.n_iters = int(n_iters)
        self.max_landmarks = int(max_landmarks)
        self.agop_max_samples = int(agop_max_samples)
        self.agop_max_outputs = int(agop_max_outputs)
        self.power = float(power)
        self.default_beta = float(default_beta)
        self.seed = int(seed)
        self.device = resolve_device(device)

        self.U: torch.Tensor | None = None
        self.evals: torch.Tensor | None = None
        self._U_scaled: torch.Tensor | None = None
        self.backend_used: str = "none"

    def _rebuild_cache(self) -> None:
        if self.U is None or self.evals is None or int(self.evals.numel()) == 0:
            self._U_scaled = None
            return
        ev = self.evals.clamp(min=0.0).double()
        ev_max = float(ev.max().item())
        if ev_max <= 1e-12:
            self._U_scaled = None
            return
        sc = (ev / ev_max).pow(0.5 * float(self.power)).float().to(self.device)
        self._U_scaled = (self.U.to(self.device, dtype=torch.float32) * sc.unsqueeze(0)).contiguous()

    @torch.no_grad()
    def fit(self, X: torch.Tensor, Y: torch.Tensor, reset_metric: bool = True) -> dict[str, Any]:
        N = int(X.shape[0])
        if reset_metric:
            self.U = None
            self.evals = None
            self._U_scaled = None

        Xf = X.to(self.device, dtype=torch.float32)
        Yf = Y.to(self.device, dtype=torch.float32)
        if self.d_in <= self.exact_threshold and N <= 4096:
            rfm = RFMFeatureLearner(
                d_in=self.d_in,
                mode="full",
                kernel=self.kernel,
                reg=self.reg,
                n_iters=self.n_iters,
                max_landmarks=min(self.max_landmarks, N),
                agop_batch_size=min(256, N),
                ridge_floor=0.05,
                device=self.device,
                seed=self.seed,
            )
            rfm.fit(Xf, Yf, reset_metric=True)
            assert rfm.M is not None
            ev, ec = torch.linalg.eigh(rfm.M.double())
            r = min(self.rank, self.d_in)
            ev_top = ev[-r:].flip(dims=[0]).clamp(min=0.0).float()
            U_top = ec[:, -r:].flip(dims=[1]).float().contiguous()
            self.U = U_top.to(self.device)
            self.evals = ev_top.to(self.device)
            self.backend_used = "exact_full"
        else:
            lr = LowRankRFM(
                d_in=self.d_in,
                rank=self.rank,
                kernel=self.kernel,
                reg=self.reg,
                n_iters=self.n_iters,
                max_landmarks=min(self.max_landmarks, N),
                agop_max_samples=min(self.agop_max_samples, N),
                agop_max_outputs=min(self.agop_max_outputs, int(Yf.shape[1]) if Yf.ndim == 2 else 1),
                ridge_floor=0.05,
                oversample=24,
                power_iters=2,
                device=self.device,
                seed=self.seed,
            )
            lr.fit(Xf, Yf, reset_metric=True)
            self.U = None if lr.U is None else lr.U.detach().to(self.device).clone()
            self.evals = None if lr.evals is None else lr.evals.detach().to(self.device).clone()
            self.backend_used = "lowrank"
        self._rebuild_cache()
        return {"backend": self.backend_used, "rank": 0 if self.U is None else int(self.U.shape[1])}

    @torch.no_grad()
    def fit_incremental(self, X_new: torch.Tensor, Y_new: torch.Tensor, decay: float = 0.80) -> dict[str, Any]:
        """Merge a fresh top-r AGOP estimate with the existing metric in O(d * r^2) without old data."""
        op_new = AGOPOperator(
            d_in=self.d_in,
            rank=self.rank,
            exact_threshold=self.exact_threshold,
            kernel=self.kernel,
            reg=self.reg,
            n_iters=self.n_iters,
            max_landmarks=self.max_landmarks,
            agop_max_samples=self.agop_max_samples,
            agop_max_outputs=self.agop_max_outputs,
            power=self.power,
            default_beta=self.default_beta,
            device=self.device,
            seed=self.seed + 7,
        )
        stat = op_new.fit(X_new, Y_new, reset_metric=True)
        if self.U is None or self.evals is None or op_new.U is None or op_new.evals is None:
            if op_new.U is not None and op_new.evals is not None:
                self.U = op_new.U
                self.evals = op_new.evals
                self._rebuild_cache()
            return stat

        w_old = float(decay)
        w_new = 1.0 - w_old
        ev_o = self.evals.clamp(min=0.0).double()
        ev_n = op_new.evals.clamp(min=0.0).double()
        ev_o = ev_o / max(1e-12, float(ev_o.max().item()))
        ev_n = ev_n / max(1e-12, float(ev_n.max().item()))

        A_old = self.U.double() * torch.sqrt(ev_o * w_old).unsqueeze(0)
        A_new = op_new.U.double() * torch.sqrt(ev_n * w_new).unsqueeze(0)
        A_cat = torch.cat([A_old, A_new], dim=1)
        U_m, S_m, _ = torch.linalg.svd(A_cat, full_matrices=False)
        r = min(self.rank, int(U_m.shape[1]))
        self.U = U_m[:, :r].float().contiguous().to(self.device)
        self.evals = S_m[:r].pow(2).float().contiguous().to(self.device)
        self._rebuild_cache()
        return {"backend": f"{stat['backend']}_incremental", "rank": r}

    @torch.no_grad()
    def warp(self, Z: torch.Tensor, beta: float | None = None) -> torch.Tensor:
        b = self.default_beta if beta is None else float(beta)
        return fused_residual_agop_warp(Z.to(self.device, dtype=torch.float32), self._U_scaled, b)

    @torch.no_grad()
    def rotate_basis(self, rot: dict[str, Any]) -> None:
        if self.U is None:
            return
        from marulho.continual import apply_subspace_procrustes
        # Row vectors transform via x' = x R -> U' = R^T U -> column transpose applies R^T
        U_rot = apply_subspace_procrustes(self.U.T, rot, l2_normalize=False, transpose=True).T.contiguous()
        self.U = U_rot.to(self.device)
        self._rebuild_cache()

    def state_dict(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "rank": self.rank,
            "exact_threshold": self.exact_threshold,
            "kernel": self.kernel,
            "reg": self.reg,
            "n_iters": self.n_iters,
            "max_landmarks": self.max_landmarks,
            "agop_max_samples": self.agop_max_samples,
            "agop_max_outputs": self.agop_max_outputs,
            "power": self.power,
            "default_beta": self.default_beta,
            "seed": self.seed,
            "backend_used": self.backend_used,
            "U": None if self.U is None else self.U.detach().cpu().clone(),
            "evals": None if self.evals is None else self.evals.detach().cpu().clone(),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.d_in = int(st["d_in"])
        self.rank = int(st["rank"])
        self.exact_threshold = int(st.get("exact_threshold", 512))
        self.kernel = str(st.get("kernel", "laplace"))
        self.reg = float(st.get("reg", 0.15))
        self.n_iters = int(st.get("n_iters", 2))
        self.max_landmarks = int(st.get("max_landmarks", 3072))
        self.agop_max_samples = int(st.get("agop_max_samples", 2048))
        self.agop_max_outputs = int(st.get("agop_max_outputs", 100))
        self.power = float(st.get("power", 0.50))
        self.default_beta = float(st.get("default_beta", 0.0))
        self.seed = int(st.get("seed", 0))
        self.backend_used = str(st.get("backend_used", "none"))
        u = st.get("U")
        ev = st.get("evals")
        self.U = None if u is None else u.to(self.device, dtype=torch.float32).clone()
        self.evals = None if ev is None else ev.to(self.device, dtype=torch.float32).clone()
        self._rebuild_cache()


class PerStageAGOPMetric:
    """Per-stage low-rank residual power-weighted AGOP transform in exact fp64 & O(N * D_s * r_s)."""

    def __init__(self, power: float = 0.50, device: str | torch.device = "cuda", seed: int = 0) -> None:
        dev_str = str(device)
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            dev_str = "cpu"
        self.device = torch.device(dev_str)
        self.power = float(power)
        self.seed = int(seed)
        self.U_list: list[torch.Tensor | None] = []
        self.evals_list: list[torch.Tensor | None] = []
        self._U_scaled: list[torch.Tensor | None] = []
        self.betas: list[float] = []
        self.stage_val_accs: list[float] = []

    def _rebuild_warp_cache(self) -> None:
        self._U_scaled = []
        for s in range(len(self.U_list)):
            U_s = self.U_list[s]
            ev_s = self.evals_list[s] if s < len(self.evals_list) else None
            if U_s is None or ev_s is None or int(ev_s.numel()) == 0:
                self._U_scaled.append(None)
                continue
            ev_pos = ev_s.clamp(min=0.0).double()
            ev_max = float(ev_pos.max().item())
            if ev_max <= 1e-12:
                self._U_scaled.append(None)
                continue
            scale_vec = (ev_pos / ev_max).pow(0.5 * float(self.power)).float().to(self.device)
            self._U_scaled.append((U_s.to(self.device, dtype=torch.float32) * scale_vec.unsqueeze(0)).contiguous())

    @property
    def n_stages(self) -> int:
        return len(self.betas)

    @property
    def floors(self) -> list[float]:
        """Backwards-compatible alias reporting per-stage residual betas."""
        return list(self.betas)

    @torch.no_grad()
    def warp_stage(
        self,
        Z_s: torch.Tensor,
        stage_idx: int,
        beta_override: float | None = None,
    ) -> torch.Tensor:
        """Apply cached fp32 z <- norm(z + beta_s * (z @ U_scaled) @ U_scaled^T) onto the unit sphere."""
        Zf = Z_s.to(self.device, dtype=torch.float32)
        if stage_idx >= len(self.U_list) or self.U_list[stage_idx] is None or self.evals_list[stage_idx] is None:
            return fused_row_l2_normalize(Zf)
        beta = float(self.betas[stage_idx] if beta_override is None else beta_override)
        if beta <= 1e-6:
            return fused_row_l2_normalize(Zf)
        if stage_idx >= len(self._U_scaled) or len(self._U_scaled) != len(self.U_list):
            self._rebuild_warp_cache()
        U_sc = self._U_scaled[stage_idx] if stage_idx < len(self._U_scaled) else None
        return fused_residual_agop_warp(Zf, U_sc, beta)

    @torch.no_grad()
    def warp_stage_list(self, Z_list: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.warp_stage(Z_list[s], s) for s in range(len(Z_list))]

    @torch.no_grad()
    def fit_unsupervised(
        self,
        Z_A_list: list[torch.Tensor],
        Z_B_list: list[torch.Tensor],
        rank: int = 192,
        n_iters: int = 2,
        max_landmarks: int = 1536,
        beta_grid: tuple[float, ...] = (0.0, 0.5, 1.5, 3.0),
        default_beta: float = 0.5,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Learn per-stage residual AGOP strictly from unlabeled multi-view pairs (View-A -> View-B)."""
        n_s = len(Z_A_list)
        N = int(Z_A_list[0].shape[0])
        g = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        perm = torch.randperm(N, generator=g)
        n_tr = max(2, min(N - 1, int(round(0.85 * N)))) if N >= 4 else N
        tr_idx = perm[:n_tr]
        va_idx = perm[n_tr:] if N >= 4 else perm

        self.U_list = []
        self.evals_list = []
        self._U_scaled = []
        self.betas = []
        self.stage_val_accs = []
        stage_r2: list[float] = []

        for s in range(n_s):
            Za = fused_row_l2_normalize(Z_A_list[s][tr_idx].to(self.device, dtype=torch.float32))
            Zb = fused_row_l2_normalize(Z_B_list[s][tr_idx].to(self.device, dtype=torch.float32))
            D_s = int(Za.shape[1])

            zb_mu = Zb.mean(dim=0, keepdim=True)
            Zc = Zb - zb_mu
            q_tgt = min(64, D_s, max(2, n_tr - 2))
            if D_s <= 1024:
                cov = (Zc.T @ Zc).double() / float(max(1, n_tr))
                ev, ec = torch.linalg.eigh(cov)
                ev_t = ev[-q_tgt:].clamp(min=0.0).float()
                ec_t = ec[:, -q_tgt:].float()
                eps_y = 0.15 * float(ev.clamp(min=0.0).mean().clamp(min=1e-6).item())
            else:
                torch.manual_seed(int(seed) + 100 * s + 3)
                _, S_y, V_y = torch.svd_lowrank(Zc, q=q_tgt, niter=2)
                ev_t = (S_y.pow(2) / float(max(1, n_tr))).clamp(min=0.0).float()
                ec_t = V_y.float()
                eps_y = 0.15 * float(ev_t.mean().clamp(min=1e-6).item())
            Y_tgt = (Zc @ ec_t) * (ev_t + eps_y).rsqrt().unsqueeze(0)

            rfm = LowRankRFM(
                d_in=D_s,
                rank=min(int(rank), D_s),
                kernel="laplace",
                reg=0.15,
                n_iters=int(n_iters),
                max_landmarks=min(int(max_landmarks), n_tr),
                agop_max_samples=min(1536, n_tr),
                agop_max_outputs=min(64, q_tgt),
                ridge_floor=0.05,
                oversample=24,
                power_iters=2,
                device=self.device,
                seed=int(seed) + 100 * s,
            )
            rfm.fit(Za, Y_tgt, reset_metric=True)
            U_s = None if rfm.U is None else rfm.U.detach().clone()
            ev_s = None if rfm.evals is None else rfm.evals.detach().clone()
            self.U_list.append(U_s)
            self.evals_list.append(ev_s)
            self._rebuild_warp_cache()

            Za_va = Z_A_list[s][va_idx].to(self.device, dtype=torch.float32)
            Zb_va = Z_B_list[s][va_idx].to(self.device, dtype=torch.float32)
            self.betas.append(float(default_beta))
            best_b = float(beta_grid[0])
            best_ret = -1.0
            nv = int(Za_va.shape[0])
            targets = torch.arange(nv, device=self.device)
            for b in beta_grid:
                wa = self.warp_stage(Za_va, s, beta_override=float(b))
                wb = self.warp_stage(Zb_va, s, beta_override=float(b))
                ret = float(((wa @ wb.T).argmax(dim=1) == targets).float().mean().item())
                if ret > best_ret + 1e-6:
                    best_ret = ret
                    best_b = float(b)
            self.betas[s] = best_b
            self.stage_val_accs.append(best_ret)

            Za_va_n = fused_row_l2_normalize(Za_va)
            Yb_va = (Zb_va - zb_mu) @ ec_t * (ev_t + eps_y).rsqrt().unsqueeze(0)
            pred_va = rfm.predict(Za_va_n)
            sst = float((Yb_va - Yb_va.mean(dim=0, keepdim=True)).pow(2).sum().clamp(min=1e-8).item())
            sse = float((pred_va - Yb_va).pow(2).sum().item())
            stage_r2.append(1.0 - sse / sst)
            del Za, Zb, Zc, Y_tgt, rfm

        return {"betas": list(self.betas), "val_ret": list(self.stage_val_accs), "val_r2": stage_r2}

    @torch.no_grad()
    def _eval_single_stage_beta(
        self,
        Z_tr_w: torch.Tensor,
        Z_va_w: torch.Tensor,
        Y_tr_c: torch.Tensor,
        y_va_dev: torch.Tensor,
        ym_tr_dev: torch.Tensor,
        Z_tr_flip_w: torch.Tensor | None = None,
        Z_va_flip_w: torch.Tensor | None = None,
        max_val_landmarks: int = 2048,
        gamma: float = 1.2,
        alpha_lap: float = 0.50,
        chunk: int = 2048,
    ) -> float:
        N_tr = int(Z_tr_w.shape[0])
        M = min(int(max_val_landmarks), N_tr)
        g = torch.Generator(device="cpu").manual_seed(self.seed + 31)
        l_idx = torch.randperm(N_tr, generator=g)[:M].to(self.device)
        use_fp16 = self.device.type == "cuda"
        L = Z_tr_w[l_idx].half() if use_fp16 else Z_tr_w[l_idx]
        L_f = None if Z_tr_flip_w is None else (Z_tr_flip_w[l_idx].half() if use_fp16 else Z_tr_flip_w[l_idx])

        def _k_blk(Xq: torch.Tensor, Xq_f: torch.Tensor | None) -> torch.Tensor:
            K = _single_stage_mk(Xq, L, gamma, alpha_lap)
            if Xq_f is not None:
                K = 0.5 * (K + _single_stage_mk(Xq_f, L, gamma, alpha_lap))
            if L_f is not None:
                Kf = _single_stage_mk(Xq, L_f, gamma, alpha_lap)
                if Xq_f is not None:
                    Kf = 0.5 * (Kf + _single_stage_mk(Xq_f, L_f, gamma, alpha_lap))
                K = 0.5 * (K + Kf)
            return K

        K_ll = _k_blk(Z_tr_w[l_idx], None if Z_tr_flip_w is None else Z_tr_flip_w[l_idx]).double()
        KtK = torch.zeros((M, M), dtype=torch.float64, device=self.device)
        KtY = torch.zeros((M, int(Y_tr_c.shape[1])), dtype=torch.float64, device=self.device)
        for s in range(0, N_tr, int(chunk)):
            e = min(N_tr, s + int(chunk))
            Kb = _k_blk(Z_tr_w[s:e], None if Z_tr_flip_w is None else Z_tr_flip_w[s:e])
            fast_gram_accum(KtK, Kb)
            fast_gram_accum(KtY, Kb, Y_tr_c[s:e])

        nv = int(Z_va_w.shape[0])
        K_va_chunks = []
        for s in range(0, nv, int(chunk)):
            e = min(nv, s + int(chunk))
            K_va_chunks.append(_k_blk(Z_va_w[s:e], None if Z_va_flip_w is None else Z_va_flip_w[s:e]))
        K_va = torch.cat(K_va_chunks, dim=0)

        best_acc = -1.0
        for lam in (0.005, 0.02, 0.10, 0.50):
            alpha = _solve_krr_fp64(KtK, KtY, K_ll, lam=float(lam))
            acc = float(((K_va @ alpha + ym_tr_dev).argmax(dim=1) == y_va_dev).float().mean().item())
            if acc > best_acc:
                best_acc = acc
        return best_acc

    @torch.no_grad()
    def fit_supervised(
        self,
        Z_tr_list: list[torch.Tensor],
        y_tr: torch.Tensor,
        num_classes: int,
        tr_idx: torch.Tensor,
        val_idx: torch.Tensor,
        Z_tr_flip_list: list[torch.Tensor] | None = None,
        rank: int = 256,
        n_iters: int = 2,
        max_landmarks: int = 3072,
        agop_max_samples: int = 2048,
        max_fit_rows: int = 25000,
        max_beta_rows: int = 8192,
        beta_grid: tuple[float, ...] = (0.0, 2.0, 6.0, 12.0, 24.0),
        gamma: float = 1.2,
        alpha_lap: float = 0.50,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Fit per-stage supervised LowRankRFM strictly on `tr_idx` & tune residual beta_s on `val_idx`."""
        y_cpu = y_tr.detach().cpu().long()
        tr_fit = tr_idx
        if int(tr_idx.numel()) > int(max_fit_rows):
            g_sub = torch.Generator(device="cpu").manual_seed(int(seed) + 71)
            tr_fit = tr_idx[torch.randperm(int(tr_idx.numel()), generator=g_sub)[: int(max_fit_rows)]]
        Y_oh = F.one_hot(y_cpu, num_classes=int(num_classes)).float()
        ym_tr = Y_oh[tr_fit].mean(dim=0, keepdim=True).to(self.device)
        Y_tr_c = Y_oh[tr_fit].to(self.device) - ym_tr
        y_va_dev = y_cpu[val_idx].to(self.device)
        has_va = int(val_idx.numel()) > 0
        if int(tr_fit.numel()) > int(max_beta_rows):
            g_b = torch.Generator(device="cpu").manual_seed(int(seed) + 89)
            beta_sel = torch.randperm(int(tr_fit.numel()), generator=g_b)[: int(max_beta_rows)]
            Y_beta_c = Y_tr_c[beta_sel]
        else:
            beta_sel = None
            Y_beta_c = Y_tr_c

        self.U_list = []
        self.evals_list = []
        self._U_scaled = []
        self.betas = []
        self.stage_val_accs = []

        for s in range(len(Z_tr_list)):
            d_raw = int(Z_tr_list[s].shape[1])
            stage_fit = tr_fit
            Y_fit_c = Y_tr_c
            if d_raw > 4000 and int(tr_fit.numel()) > 10000:
                g_rfm = torch.Generator(device="cpu").manual_seed(int(seed) + 313 + s)
                perm_rfm = torch.randperm(int(tr_fit.numel()), generator=g_rfm)[:10000]
                stage_fit = tr_fit[perm_rfm]
                Y_fit_c = Y_tr_c[perm_rfm]
            X_fit = fused_row_l2_normalize(Z_tr_list[s][stage_fit].to(self.device, dtype=torch.float32))
            if Z_tr_flip_list is not None:
                nf = int(stage_fit.numel())
                for cs in range(0, nf, 4096):
                    ce = min(nf, cs + 4096)
                    zf_b = fused_row_l2_normalize(Z_tr_flip_list[s][stage_fit[cs:ce]].to(self.device, dtype=torch.float32))
                    X_fit[cs:ce] = fused_row_l2_normalize(0.5 * (X_fit[cs:ce] + zf_b))
                    del zf_b
            D_s = int(X_fit.shape[1])

            # Unbiased Johnson-Lindenstrauss orthonormal class sketch when num_classes > 128
            # so ALL classes (e.g., all 1,000 ImageNet-1K classes) drive AGOP equally instead of slicing [:100].
            if int(num_classes) > 128:
                g_jl = torch.Generator(device="cpu").manual_seed(int(seed) + 701 + s)
                R_jl = torch.randn((int(num_classes), 128), generator=g_jl, dtype=torch.float32)
                Q_jl, _ = torch.linalg.qr(R_jl, mode="reduced")
                Y_rfm_in = (Y_fit_c @ Q_jl.to(self.device)) * math.sqrt(float(num_classes) / 128.0)
                out_cap = 128
            else:
                Y_rfm_in = Y_fit_c
                out_cap = int(num_classes)

            rfm = LowRankRFM(
                d_in=D_s,
                rank=min(int(rank), D_s),
                kernel="laplace",
                reg=0.15,
                n_iters=int(n_iters),
                max_landmarks=min(int(max_landmarks), int(X_fit.shape[0])),
                agop_max_samples=min(int(agop_max_samples), int(X_fit.shape[0])),
                agop_max_outputs=out_cap,
                ridge_floor=0.05,
                oversample=24,
                power_iters=2,
                device=self.device,
                seed=int(seed) + 100 * s,
            )
            rfm.fit(X_fit, Y_rfm_in, reset_metric=True)
            U_s = None if rfm.U is None else rfm.U.detach().clone()
            ev_s = None if rfm.evals is None else rfm.evals.detach().clone()
            self.U_list.append(U_s)
            self.evals_list.append(ev_s)
            self.betas.append(0.0)
            self._rebuild_warp_cache()
            del X_fit, rfm
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            if has_va:
                beta_idx = tr_fit if beta_sel is None else tr_fit[beta_sel]
                Zt_b = fused_row_l2_normalize(Z_tr_list[s][beta_idx].to(self.device, dtype=torch.float32))
                Ztf_b = None if Z_tr_flip_list is None else fused_row_l2_normalize(Z_tr_flip_list[s][beta_idx].to(self.device, dtype=torch.float32))
                Zv = Z_tr_list[s][val_idx].to(self.device, dtype=torch.float32)
                Zvf = None if Z_tr_flip_list is None else Z_tr_flip_list[s][val_idx].to(self.device, dtype=torch.float32)
                Zv_n = fused_row_l2_normalize(Zv)
                Zvf_n = None if Zvf is None else fused_row_l2_normalize(Zvf)
                Us_s = self._U_scaled[s] if s < len(self._U_scaled) else None
                if Us_s is not None:
                    Us_f = Us_s.to(self.device, dtype=torch.float32)
                    d_t = (Zt_b @ Us_f) @ Us_f.T
                    d_v = (Zv_n @ Us_f) @ Us_f.T
                    d_tf = None if Ztf_b is None else ((Ztf_b @ Us_f) @ Us_f.T)
                    d_vf = None if Zvf_n is None else ((Zvf_n @ Us_f) @ Us_f.T)
                else:
                    d_t = d_v = d_tf = d_vf = None
                best_b = float(beta_grid[0])
                best_acc = -1.0
                for b in beta_grid:
                    bf = float(b)
                    if d_t is None or bf <= 1e-6:
                        Ztw = Zt_b
                        Zvw = Zv_n
                        Ztfw = Ztf_b
                        Zvfw = Zvf_n
                    else:
                        Ztw = fused_row_l2_normalize(Zt_b + bf * d_t)
                        Zvw = fused_row_l2_normalize(Zv_n + bf * d_v)
                        Ztfw = None if (Ztf_b is None or d_tf is None) else fused_row_l2_normalize(Ztf_b + bf * d_tf)
                        Zvfw = None if (Zvf_n is None or d_vf is None) else fused_row_l2_normalize(Zvf_n + bf * d_vf)
                    acc = self._eval_single_stage_beta(
                        Ztw, Zvw, Y_beta_c, y_va_dev, ym_tr,
                        Z_tr_flip_w=Ztfw, Z_va_flip_w=Zvfw,
                        gamma=gamma, alpha_lap=alpha_lap,
                    )
                    if acc > best_acc + 1e-6:
                        best_acc = acc
                        best_b = float(b)
                self.betas[s] = best_b
                self.stage_val_accs.append(best_acc)
                del Zt_b, Ztf_b, Zv, Zvf, Zv_n, Zvf_n, d_t, d_v, d_tf, d_vf
            else:
                self.betas[s] = 6.0
                self.stage_val_accs.append(0.0)

        return {"betas": list(self.betas), "stage_val_accs": list(self.stage_val_accs)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "power": self.power,
            "seed": self.seed,
            "betas": list(self.betas),
            "stage_val_accs": list(self.stage_val_accs),
            "U_list": [None if u is None else u.detach().cpu().clone() for u in self.U_list],
            "evals_list": [None if e is None else e.detach().cpu().clone() for e in self.evals_list],
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.power = float(st.get("power", 0.50))
        self.seed = int(st.get("seed", 0))
        self.betas = [float(x) for x in st.get("betas", st.get("floors", []))]
        self.stage_val_accs = [float(x) for x in st.get("stage_val_accs", [])]
        self.U_list = [None if u is None else u.to(self.device, dtype=torch.float32).clone() for u in st.get("U_list", [])]
        self.evals_list = [None if e is None else e.to(self.device, dtype=torch.float32).clone() for e in st.get("evals_list", [])]
        self._rebuild_warp_cache()
