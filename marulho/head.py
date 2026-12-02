"""Unified Per-Stage AGOP + Additive Triton Multi-Kernel Ridge Head (`MarulhoMultiKernelHead`).

Consolidates batch fitting, encoder-driven multi-view/augmented fitting, and single-pass
O(N * M) streaming Nystrom fitting into one class with:
  - Pre-concatenated multi-view landmark caching (`_L_cat_stages`) to eliminate per-batch copies.
  - Upper-triangle symmetric `fp64` Gram accumulation (`fast_sym_gram_accum` + `symmetrize_triu_`)
    with zero temporary `[M, M]` VRAM allocation.
  - Exact sparse one-hot `K^T Y` accumulation (`fast_gram_accum_onehot`).
  - Single-pass calibration encoding shared between AGOP metric fitting and landmark selection.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from marulho.agop import (
    PerStageAGOPMetric,
    _accum_kva_cpu_into_gram,
    _select_best_lam_cpu_kva,
    _solve_krr_fp64,
    _stratified_val_split,
    make_aug_view_2d,
    make_deterministic_views,
    make_specaug_view,
)
from marulho.continual import apply_subspace_procrustes
from marulho.kernels import (
    AsyncBatchPrefetcher,
    fast_gram_accum,
    fast_gram_accum_onehot,
    fast_sym_gram_accum,
    fused_gemm_multikernel,
    fused_row_l2_normalize,
    symmetrize_triu_,
)
from marulho.stems import resolve_device


class MarulhoMultiKernelHead:
    """Unified Per-Stage AGOP + Additive Triton Multi-Kernel Ridge Head."""

    def __init__(
        self,
        gamma: float = 1.2,
        alpha_lap: float = 0.50,
        lam: float = 0.02,
        stage_weights: tuple[float, ...] | None = None,
        metric_mode: str = "supervised_agop",
        agop_rank: int = 256,
        agop_iters: int = 2,
        agop_max_landmarks: int = 3072,
        agop_power: float = 0.50,
        beta_grid: tuple[float, ...] = (0.0, 2.0, 6.0, 12.0, 24.0),
        agop_rounds: int = 1,
        auto_stage_weights_pow: float = 0.0,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        if metric_mode not in ("isotropic", "unsupervised_agop", "supervised_agop"):
            raise ValueError(f"Unsupported metric_mode: {metric_mode!r}")
        self.gamma = float(gamma)
        self.alpha_lap = float(alpha_lap)
        self.lam = float(lam)
        self.base_stage_weights = None if stage_weights is None else tuple(float(w) for w in stage_weights)
        self.stage_weights = self.base_stage_weights
        self.metric_mode = str(metric_mode)
        self.agop_rank = int(agop_rank)
        self.agop_iters = int(agop_iters)
        self.agop_max_landmarks = int(agop_max_landmarks)
        self.agop_power = float(agop_power)
        self.beta_grid = tuple(float(b) for b in beta_grid)
        self.agop_rounds = max(1, int(agop_rounds))
        self.auto_stage_weights_pow = max(0.0, float(auto_stage_weights_pow))
        self.seed = int(seed)
        self.device = resolve_device(device)

        self.metric = PerStageAGOPMetric(power=self.agop_power, device=self.device, seed=self.seed)
        self.landmarks_views: list[list[torch.Tensor]] | None = None
        self._L_cat_stages: list[torch.Tensor] | None = None
        self.y_mean: torch.Tensor | None = None
        self.alpha: torch.Tensor | None = None
        self.num_classes: int = 0
        self.fitted_n_views: int = 1

        self.KtK: torch.Tensor | None = None
        self.KtY: torch.Tensor | None = None
        self.n_obs: int = 0

    def _set_landmarks_views(self, lv: list[list[torch.Tensor]] | None) -> None:
        self.landmarks_views = lv
        if lv is None or len(lv) == 0 or len(lv[0]) == 0:
            self._L_cat_stages = None
        elif len(lv) == 1:
            self._L_cat_stages = [t.contiguous() for t in lv[0]]
        else:
            n_stages = len(lv[0])
            self._L_cat_stages = [torch.cat([v[s] for v in lv], dim=0).contiguous() for s in range(n_stages)]


    @property
    def landmarks(self) -> list[torch.Tensor] | None:
        return None if self.landmarks_views is None else self.landmarks_views[0]

    @staticmethod
    def _as_list(Z: torch.Tensor | list[torch.Tensor]) -> list[torch.Tensor]:
        return list(Z) if isinstance(Z, (list, tuple)) else [Z]

    def _effective_weights(self, n_stages: int) -> list[float]:
        if self.stage_weights is None or len(self.stage_weights) < n_stages:
            return [1.0] * n_stages
        return [float(self.stage_weights[i]) for i in range(n_stages)]

    @torch.no_grad()
    def _warp_views(self, view_stage_lists: list[list[torch.Tensor]]) -> list[list[torch.Tensor]]:
        use_fp16 = self.device.type == "cuda"
        out_dt = torch.float16 if use_fp16 else torch.float32
        warped: list[list[torch.Tensor]] = []
        for v_stages in view_stage_lists:
            ws = []
            for s, t in enumerate(v_stages):
                if self.metric_mode == "isotropic" or s >= self.metric.n_stages:
                    wt = fused_row_l2_normalize(t.to(self.device, dtype=torch.float32))
                else:
                    wt = self.metric.warp_stage(t, s)
                ws.append(wt.to(out_dt))
            warped.append(ws)
        return warped

    @torch.no_grad()
    def _stage_kernel_list(
        self,
        X_views: list[list[torch.Tensor]],
        L_views: list[list[torch.Tensor]],
    ) -> list[torch.Tensor]:
        n_stages = len(L_views[0])
        vx = len(X_views)
        vl = len(L_views)
        B = int(X_views[0][0].shape[0])
        M = int(L_views[0][0].shape[0])
        denom = float(max(1, vx * vl))
        out: list[torch.Tensor] = []
        if vx * vl > 1 and (vx * B * vl * M) <= 64_000_000:
            for s in range(n_stages):
                X_cat = torch.cat([xv[s] for xv in X_views], dim=0)
                if L_views is self.landmarks_views and self._L_cat_stages is not None and s < len(self._L_cat_stages):
                    L_cat = self._L_cat_stages[s]
                else:
                    L_cat = torch.cat([lv[s] for lv in L_views], dim=0)
                K_cat = fused_gemm_multikernel(X_cat, L_cat, gamma=self.gamma, alpha_lap=self.alpha_lap, scale=1.0)
                out.append(K_cat.view(vx, B, vl, M).mean(dim=(0, 2)))
            return out
        for s in range(n_stages):
            acc_s: torch.Tensor | None = None
            for xv in X_views:
                xs = xv[s]
                for lv in L_views:
                    Ks = fused_gemm_multikernel(xs, lv[s], gamma=self.gamma, alpha_lap=self.alpha_lap, scale=1.0)
                    acc_s = Ks if acc_s is None else (acc_s + Ks)
            assert acc_s is not None
            out.append(acc_s / denom)
        return out

    @torch.no_grad()
    def _combine_stage_kernels(self, k_stages: list[torch.Tensor], weights: list[float] | None = None) -> torch.Tensor:
        wts = self._effective_weights(len(k_stages)) if weights is None else list(weights)
        w_tot = max(1e-8, sum(wts))
        acc: torch.Tensor | None = None
        for i, Ki in enumerate(k_stages):
            if wts[i] <= 0.0:
                continue
            acc = (wts[i] * Ki) if acc is None else (acc + wts[i] * Ki)
        assert acc is not None
        return acc / w_tot

    @torch.no_grad()
    def _combined_kernel_block(
        self,
        X_views: list[list[torch.Tensor]],
        L_views: list[list[torch.Tensor]],
        weights: list[float] | None = None,
    ) -> torch.Tensor:
        """Compute weighted multi-stage multi-view kernel block in-place using one output buffer."""
        n_stages = len(L_views[0])
        wts = self._effective_weights(n_stages) if weights is None else list(weights)
        w_tot = max(1e-8, sum(wts))
        vx = len(X_views)
        vl = len(L_views)
        B = int(X_views[0][0].shape[0])
        M = int(L_views[0][0].shape[0])
        denom = float(max(1, vx * vl))
        fast_cat = (vx * vl > 1) and ((vx * B * vl * M) <= 64_000_000)

        acc: torch.Tensor | None = None
        for s in range(n_stages):
            ws = float(wts[s])
            if ws <= 0.0:
                continue
            scale_s = ws / w_tot
            if fast_cat:
                X_cat = torch.cat([xv[s] for xv in X_views], dim=0)
                if L_views is self.landmarks_views and self._L_cat_stages is not None and s < len(self._L_cat_stages):
                    L_cat = self._L_cat_stages[s]
                else:
                    L_cat = torch.cat([lv[s] for lv in L_views], dim=0)
                K_cat = fused_gemm_multikernel(X_cat, L_cat, gamma=self.gamma, alpha_lap=self.alpha_lap, scale=1.0)
                Ks = K_cat.view(vx, B, vl, M).mean(dim=(0, 2))
                del X_cat, L_cat, K_cat
            else:
                acc_s: torch.Tensor | None = None
                for xv in X_views:
                    xs = xv[s]
                    for lv in L_views:
                        Ks_v = fused_gemm_multikernel(xs, lv[s], gamma=self.gamma, alpha_lap=self.alpha_lap, scale=1.0)
                        if acc_s is None:
                            acc_s = Ks_v
                        else:
                            acc_s.add_(Ks_v)
                            del Ks_v
                assert acc_s is not None
                Ks = acc_s.div_(denom)
            if acc is None:
                acc = Ks.mul_(scale_s)
            else:
                acc.add_(Ks, alpha=scale_s)
                del Ks
        assert acc is not None
        return acc

    @torch.no_grad()
    def _build_kll_cpu(self, L_views: list[list[torch.Tensor]], chunk: int = 2048) -> torch.Tensor:
        """Assemble landmark Gram matrix K_ll on CPU in bounded row chunks."""
        M = int(L_views[0][0].shape[0])
        n_stages = len(L_views[0])
        c_sz = min(max(256, int(chunk)), 2048)
        K_ll_cpu = torch.empty((M, M), dtype=torch.float64, device="cpu")
        for s in range(0, M, c_sz):
            e = min(M, s + c_sz)
            row_views = [[lv[st][s:e] for st in range(n_stages)] for lv in L_views]
            K_ll_cpu[s:e] = self._combined_kernel_block(row_views, L_views).double().cpu()
        return K_ll_cpu

    @torch.no_grad()
    def _apply_auto_stage_weights(self) -> None:
        """Optionally reweight additive kernel stages by per-stage AGOP validation accuracy: w_s = max(0.25, (acc_s/max)^p)."""
        if self.auto_stage_weights_pow <= 0.0 or self.metric is None:
            return
        accs = [float(a) for a in getattr(self.metric, "stage_val_accs", [])]
        if not accs or max(accs) <= 1e-6:
            return
        mx = max(accs)
        p = float(self.auto_stage_weights_pow)
        self.stage_weights = tuple(max(0.25, (a / mx) ** p) for a in accs)

    @torch.no_grad()
    def fit(
        self,
        Z_tr: torch.Tensor | list[torch.Tensor],
        y_tr: torch.Tensor,
        num_classes: int,
        Z_tr_flip: torch.Tensor | list[torch.Tensor] | None = None,
        unlab_metric: PerStageAGOPMetric | None = None,
        max_landmarks: int = 8192,
        val_frac: float = 0.1,
        lams: tuple[float, ...] = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0),
        chunk: int = 2048,
    ) -> dict[str, Any]:
        y_cpu = y_tr.detach().cpu().long()
        z_list = self._as_list(Z_tr)
        zf_list = None if Z_tr_flip is None else self._as_list(Z_tr_flip)
        self.num_classes = int(num_classes)
        tr_idx, val_idx = _stratified_val_split(y_cpu, val_frac=float(val_frac), seed=self.seed + 5)

        prefit: PerStageAGOPMetric | None = None
        if self.metric_mode == "supervised_agop":
            cur_z = z_list
            cur_zf = zf_list
            for rnd in range(self.agop_rounds):
                m_rnd = PerStageAGOPMetric(power=self.agop_power, device=self.device, seed=self.seed + 13 + 7 * rnd)
                m_rnd.fit_supervised(
                    cur_z,
                    y_cpu,
                    self.num_classes,
                    tr_idx,
                    val_idx,
                    Z_tr_flip_list=cur_zf,
                    rank=self.agop_rank,
                    n_iters=self.agop_iters,
                    max_landmarks=min(self.agop_max_landmarks, int(tr_idx.numel())),
                    beta_grid=self.beta_grid,
                    gamma=self.gamma,
                    alpha_lap=self.alpha_lap,
                    seed=self.seed + 13 + 7 * rnd,
                )
                prefit = m_rnd
                if rnd + 1 < self.agop_rounds:
                    cur_z = [m_rnd.warp_stage(t, s).cpu() for s, t in enumerate(cur_z)]
                    cur_zf = None if cur_zf is None else [m_rnd.warp_stage(t, s).cpu() for s, t in enumerate(cur_zf)]
            self.metric = prefit  # type: ignore[assignment]
        elif self.metric_mode == "unsupervised_agop" and unlab_metric is not None:
            self.metric = unlab_metric
        return self._finish_fit_with_metric(
            z_list, y_cpu, zf_list, tr_idx, val_idx, max_landmarks=max_landmarks, lams=lams, chunk=chunk
        )

    @torch.no_grad()
    def _finish_fit_with_metric(
        self,
        z_list: list[torch.Tensor],
        y_cpu: torch.Tensor,
        zf_list: list[torch.Tensor] | None,
        tr_idx: torch.Tensor,
        val_idx: torch.Tensor,
        max_landmarks: int,
        lams: tuple[float, ...],
        chunk: int,
    ) -> dict[str, Any]:
        self._apply_auto_stage_weights()
        N = int(z_list[0].shape[0])
        self.fitted_n_views = 2 if zf_list is not None else 1
        M = min(int(max_landmarks), int(tr_idx.numel()) if int(tr_idx.numel()) > 0 else N)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        if int(tr_idx.numel()) > 0:
            l_idx = tr_idx[torch.randperm(int(tr_idx.numel()), generator=g)[:M]]
        else:
            l_idx = torch.randperm(N, generator=g)[:M]
        raw_l_views = [[t[l_idx] for t in z_list]]
        if zf_list is not None:
            raw_l_views.append([t[l_idx] for t in zf_list])
        self._set_landmarks_views(self._warp_views(raw_l_views))
        del raw_l_views
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        K_ll_cpu = self._build_kll_cpu(self.landmarks_views, chunk=chunk)
        Y_oh = F.one_hot(y_cpu, num_classes=self.num_classes).float()
        ym_tr = Y_oh[tr_idx].mean(dim=0, keepdim=True) if int(tr_idx.numel()) > 0 else Y_oh.mean(dim=0, keepdim=True)
        ym_full = Y_oh.mean(dim=0, keepdim=True)
        KtK_full = torch.zeros((M, M), dtype=torch.float64, device=self.device)
        KtY_tr = torch.zeros((M, self.num_classes), dtype=torch.float64, device=self.device)
        KtY_full = torch.zeros((M, self.num_classes), dtype=torch.float64, device=self.device)

        def _row_views(idxs: torch.Tensor) -> list[list[torch.Tensor]]:
            vs = [[t[idxs] for t in z_list]]
            if zf_list is not None:
                vs.append([t[idxs] for t in zf_list])
            return self._warp_views(vs)

        nt = int(tr_idx.numel())
        for s in range(0, nt, int(chunk)):
            e = min(nt, s + int(chunk))
            ii = tr_idx[s:e]
            Kb = self._combined_kernel_block(_row_views(ii), self.landmarks_views)
            fast_sym_gram_accum(KtK_full, Kb)
            fast_gram_accum(KtY_tr, Kb, (Y_oh[ii] - ym_tr).to(self.device))
            fast_gram_accum(KtY_full, Kb, (Y_oh[ii] - ym_full).to(self.device))

        best_lam = float(lams[0])
        best_val_acc = -1.0
        nv = int(val_idx.numel())
        K_va_cpu: torch.Tensor | None = None
        if nv > 0:
            K_va_blocks = []
            for s in range(0, nv, int(chunk)):
                e = min(nv, s + int(chunk))
                ii = val_idx[s:e]
                Kb = self._combined_kernel_block(_row_views(ii), self.landmarks_views)
                K_va_blocks.append(Kb.cpu())
                fast_gram_accum(KtY_full, Kb, (Y_oh[ii] - ym_full).to(self.device))
            K_va_cpu = torch.cat(K_va_blocks, dim=0)
            del K_va_blocks

        symmetrize_triu_(KtK_full)
        K_ll_dev = K_ll_cpu.to(self.device)
        if K_va_cpu is not None:
            ym_tr_dev = ym_tr.to(self.device)
            y_va_dev = y_cpu[val_idx].to(self.device)
            best_lam, best_val_acc = _select_best_lam_cpu_kva(
                KtK_full, KtY_tr, K_ll_dev, K_va_cpu, ym_tr_dev, y_va_dev, lams, eval_chunk=max(1024, int(chunk))
            )
            del ym_tr_dev, y_va_dev
            _accum_kva_cpu_into_gram(KtK_full, K_va_cpu, chunk=max(1024, int(chunk)))
            del K_va_cpu

        self.lam = best_lam
        self.y_mean = ym_full.to(self.device, dtype=torch.float32)
        self.n_obs = N
        self.alpha = _solve_krr_fp64(KtK_full, KtY_full, K_ll_dev, lam=self.lam, inplace=True)
        self.KtK = None
        self.KtY = None
        del KtK_full, KtY_tr, KtY_full, K_ll_dev, K_ll_cpu
        return {
            "n_landmarks": M,
            "best_lam": best_lam,
            "val_acc": best_val_acc,
            "metric_mode": self.metric_mode,
            "betas": list(self.metric.betas),
            "stage_weights": list(self.stage_weights) if self.stage_weights is not None else [],
        }

    def _fit_supervised_agop_on_encoder(
        self,
        backbone: Any,
        X_tr: torch.Tensor,
        y_cpu: torch.Tensor,
        num_classes: int,
        tr_idx: torch.Tensor,
        val_idx: torch.Tensor,
        n_views: int,
        encode_batch: int,
        mod_eff: str,
        max_agop_samples: int = 15000,
    ) -> PerStageAGOPMetric:
        """Fit a per-stage supervised AGOP metric on a bounded training subset."""
        g_ag = torch.Generator(device="cpu").manual_seed(self.seed + 29)
        n_sup_ag = min(int(max_agop_samples), int(tr_idx.numel()))
        sup_perm = (
            tr_idx
            if int(tr_idx.numel()) <= n_sup_ag
            else tr_idx[torch.randperm(int(tr_idx.numel()), generator=g_ag)[:n_sup_ag]]
        )
        sup_plus = torch.cat([sup_perm, val_idx], dim=0)
        use_flip = (int(n_views) >= 2) and (mod_eff == "vision_2d")
        st_sub = backbone.encode_stages(X_tr[sup_plus], batch_size=encode_batch, with_flip=use_flip)
        y_sub = y_cpu[sup_plus]
        sub_tr = torch.arange(n_sup_ag)
        sub_va = torch.arange(n_sup_ag, int(sup_plus.numel()))
        m_sup = PerStageAGOPMetric(power=self.agop_power, device=self.device, seed=self.seed + 13)
        m_sup.fit_supervised(
            st_sub["orig"],
            y_sub,
            int(num_classes),
            sub_tr,
            sub_va,
            Z_tr_flip_list=st_sub.get("flip"),
            rank=self.agop_rank,
            n_iters=self.agop_iters,
            max_landmarks=min(self.agop_max_landmarks, n_sup_ag),
            beta_grid=self.beta_grid,
            gamma=self.gamma,
            alpha_lap=self.alpha_lap,
            seed=self.seed + 13,
        )
        del st_sub
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return m_sup

    def fit_from_encoder(
        self,
        backbone: Any,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        num_classes: int,
        n_views: int = 2,
        landmark_views: int = 2,
        unlab_metric: PerStageAGOPMetric | None = None,
        prefit_metric: PerStageAGOPMetric | None = None,
        max_landmarks: int = 12288,
        val_frac: float = 0.1,
        lams: tuple[float, ...] = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0),
        encode_batch: int = 256,
        chunk: int = 1024,
        aug_views: int = 0,
        clean_weight: float = 0.35,
        aug_modality: str | None = None,
        aug_pad: int = 2,
        aug_cutout: int = 0,
        aug_jitter: float = 0.06,
    ) -> dict[str, Any]:
        if prefit_metric is None and self.metric_mode == "supervised_agop":
            y_cpu = y_tr.detach().cpu().long()
            tr_idx, val_idx = _stratified_val_split(y_cpu, val_frac=float(val_frac), seed=self.seed + 5)
            mod_eff = str(getattr(backbone, "modality", "vision_2d") if aug_modality is None else aug_modality)
            prefit_metric = self._fit_supervised_agop_on_encoder(
                backbone, X_tr, y_cpu, num_classes, tr_idx, val_idx,
                n_views=n_views, encode_batch=encode_batch, mod_eff=mod_eff,
            )
        if prefit_metric is not None and self.auto_stage_weights_pow > 0.0:
            self.metric = prefit_metric
            self._apply_auto_stage_weights()
        info = self._fit_from_encoder_core(
            backbone=backbone,
            X_tr=X_tr,
            y_tr=y_tr,
            num_classes=num_classes,
            n_views=n_views,
            landmark_views=landmark_views,
            unlab_metric=unlab_metric,
            prefit_metric=prefit_metric,
            max_landmarks=max_landmarks,
            val_frac=val_frac,
            lams=lams,
            encode_batch=encode_batch,
            chunk=chunk,
            aug_views=aug_views,
            clean_weight=clean_weight,
            aug_modality=aug_modality,
            aug_pad=aug_pad,
            aug_cutout=aug_cutout,
            aug_jitter=aug_jitter,
        )
        info["stage_weights"] = list(self.stage_weights) if self.stage_weights is not None else []
        return info

    def _fit_from_encoder_core(
        self,
        backbone: Any,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        num_classes: int,
        n_views: int = 4,
        landmark_views: int = 2,
        unlab_metric: PerStageAGOPMetric | None = None,
        prefit_metric: PerStageAGOPMetric | None = None,
        max_landmarks: int = 12288,
        val_frac: float = 0.1,
        lams: tuple[float, ...] = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0),
        encode_batch: int = 256,
        chunk: int = 1024,
        aug_views: int = 0,
        clean_weight: float = 0.35,
        aug_modality: str | None = None,
        aug_pad: int = 2,
        aug_cutout: int = 0,
        aug_jitter: float = 0.06,
    ) -> dict[str, Any]:
        """Memory-lean streaming multi-view & virtual-tangent-kernel fit directly from backbone."""
        y_cpu = y_tr.detach().cpu().long()
        N = int(X_tr.shape[0])
        self.num_classes = int(num_classes)
        self.fitted_n_views = int(n_views)
        M = min(int(max_landmarks), N)
        mod_eff = str(getattr(backbone, "modality", "vision_2d") if aug_modality is None else aug_modality)
        nv_l = min(int(landmark_views), int(n_views)) if mod_eff == "vision_2d" else 1

        tr_idx, val_idx = _stratified_val_split(y_cpu, val_frac=float(val_frac), seed=self.seed + 5)

        if prefit_metric is not None:
            self.metric = prefit_metric
        elif self.metric_mode == "unsupervised_agop" and unlab_metric is not None:
            self.metric = unlab_metric
        elif self.metric_mode == "supervised_agop":
            self.metric = self._fit_supervised_agop_on_encoder(
                backbone, X_tr, y_cpu, num_classes, tr_idx, val_idx,
                n_views=n_views, encode_batch=encode_batch, mod_eff=mod_eff,
            )

        def _enc_orig(imgs: torch.Tensor) -> list[torch.Tensor]:
            if hasattr(backbone, "encode_stages_gpu"):
                parts: list[list[torch.Tensor]] | None = None
                nb = int(imgs.shape[0])
                for bs in range(0, nb, int(encode_batch)):
                    be = min(nb, bs + int(encode_batch))
                    st_b = backbone.encode_stages_gpu(imgs[bs:be].to(self.device), with_flip=False)["orig"]
                    if parts is None:
                        parts = [[t] for t in st_b]
                    else:
                        for si, t in enumerate(st_b):
                            parts[si].append(t)
                assert parts is not None
                return [torch.cat(p, dim=0) for p in parts]
            return backbone.encode_stages(imgs, batch_size=encode_batch, with_flip=False)["orig"]

        def _warp_imgs_direct(imgs: torch.Tensor) -> list[torch.Tensor]:
            """Encode & warp in batches directly to fp16/fp32 without holding raw fp32 stages."""
            out_dt = torch.float16 if self.device.type == "cuda" else torch.float32
            nb = int(imgs.shape[0])
            w_parts: list[list[torch.Tensor]] | None = None
            for bs in range(0, nb, int(encode_batch)):
                be = min(nb, bs + int(encode_batch))
                if hasattr(backbone, "encode_stages_gpu"):
                    st_b = backbone.encode_stages_gpu(imgs[bs:be].to(self.device), with_flip=False)["orig"]
                else:
                    st_b = backbone.encode_stages(imgs[bs:be], batch_size=encode_batch, with_flip=False)["orig"]
                w_b = self._warp_views([st_b])[0]
                if w_parts is None:
                    w_parts = [[t.to(out_dt)] for t in w_b]
                else:
                    for si, t in enumerate(w_b):
                        w_parts[si].append(t.to(out_dt))
                del st_b, w_b
            assert w_parts is not None
            return [torch.cat(p, dim=0).contiguous() for p in w_parts]

        M = min(int(max_landmarks), int(tr_idx.numel()) if int(tr_idx.numel()) > 0 else N)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        if int(tr_idx.numel()) > 0:
            l_idx = tr_idx[torch.randperm(int(tr_idx.numel()), generator=g)[:M]]
        else:
            l_idx = torch.randperm(N, generator=g)[:M]
        X_l = X_tr[l_idx]
        l_src_views = make_deterministic_views(X_l, n_views=nv_l) if mod_eff == "vision_2d" else [X_l]
        self._set_landmarks_views([_warp_imgs_direct(xv) for xv in l_src_views])
        del l_src_views, X_l
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        K_ll_cpu = self._build_kll_cpu(self.landmarks_views, chunk=chunk)

        Y_oh = F.one_hot(y_cpu, num_classes=self.num_classes).float()
        ym_tr = Y_oh[tr_idx].mean(dim=0, keepdim=True) if int(tr_idx.numel()) > 0 else Y_oh.mean(dim=0, keepdim=True)
        ym_full = Y_oh.mean(dim=0, keepdim=True)

        KtK_full = torch.zeros((M, M), dtype=torch.float64, device=self.device)
        KtY_tr = torch.zeros((M, self.num_classes), dtype=torch.float64, device=self.device)
        KtY_full = torch.zeros((M, self.num_classes), dtype=torch.float64, device=self.device)

        def _encode_warp_chunk(X_chunk: torch.Tensor) -> list[list[torch.Tensor]]:
            src_vs = make_deterministic_views(X_chunk, n_views=int(n_views)) if mod_eff == "vision_2d" else [X_chunk]
            vs = [_enc_orig(xv) for xv in src_vs]
            return self._warp_views(vs)

        nt = int(tr_idx.numel())
        n_aug = max(0, int(aug_views))
        cw = max(0.05, min(1.0, float(clean_weight)))
        if n_aug == 0:
            for s in range(0, nt, int(chunk)):
                e = min(nt, s + int(chunk))
                ii = tr_idx[s:e]
                xv = _encode_warp_chunk(X_tr[ii])
                Kb = self._combined_kernel_block(xv, self.landmarks_views)
                fast_gram_accum(KtK_full, Kb)
                fast_gram_accum(KtY_tr, Kb, (Y_oh[ii] - ym_tr).to(self.device))
                fast_gram_accum(KtY_full, Kb, (Y_oh[ii] - ym_full).to(self.device))
        else:
            # Clean views expectation weighted by cw + aug views expectation weighted by (1 - cw)
            for s in range(0, nt, int(chunk)):
                e = min(nt, s + int(chunk))
                ii = tr_idx[s:e]
                xv = _encode_warp_chunk(X_tr[ii])
                Kb = self._combined_kernel_block(xv, self.landmarks_views)
                fast_gram_accum(KtK_full, Kb)
                fast_gram_accum(KtY_tr, Kb, (Y_oh[ii] - ym_tr).to(self.device))
                fast_gram_accum(KtY_full, Kb, (Y_oh[ii] - ym_full).to(self.device))
            KtK_full.mul_(cw)
            KtY_tr.mul_(cw)
            KtY_full.mul_(cw)

            aug_s = math.sqrt(max(0.0, 1.0 - cw) / float(n_aug))
            for av in range(n_aug):
                aug_seed = self.seed + 7919 + 131 * av
                for s in range(0, nt, int(chunk)):
                    e = min(nt, s + int(chunk))
                    ii = tr_idx[s:e]
                    xb_dev = X_tr[ii].to(self.device)
                    if mod_eff == "vision_2d":
                        xa = make_aug_view_2d(xb_dev, seed=aug_seed + s, pad=aug_pad, cutout=aug_cutout, jitter=aug_jitter)
                    elif mod_eff == "spectrogram_2d":
                        xa = make_specaug_view(xb_dev, seed=aug_seed + s)
                    else:
                        xa = xb_dev
                    xv_a = self._warp_views([_enc_orig(xa)])
                    Kb_a = self._combined_kernel_block(xv_a, self.landmarks_views)
                    Kb_a.mul_(aug_s)
                    fast_gram_accum(KtK_full, Kb_a)
                    fast_gram_accum(KtY_tr, Kb_a, (Y_oh[ii] - ym_tr).to(self.device) * aug_s)
                    fast_gram_accum(KtY_full, Kb_a, (Y_oh[ii] - ym_full).to(self.device) * aug_s)
                    del xb_dev, xa, xv_a, Kb_a
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        best_lam = float(lams[0])
        best_val_acc = -1.0
        nv = int(val_idx.numel())
        K_va_cpu: torch.Tensor | None = None
        if nv > 0:
            K_va_blocks = []
            for s in range(0, nv, int(chunk)):
                e = min(nv, s + int(chunk))
                ii = val_idx[s:e]
                xv = _encode_warp_chunk(X_tr[ii])
                Kb = self._combined_kernel_block(xv, self.landmarks_views)
                K_va_blocks.append(Kb.cpu())
                fast_gram_accum(KtY_full, Kb, (Y_oh[ii] - ym_full).to(self.device))
            K_va_cpu = torch.cat(K_va_blocks, dim=0)
            del K_va_blocks

        K_ll_dev = K_ll_cpu.to(self.device)
        if K_va_cpu is not None:
            ym_tr_dev = ym_tr.to(self.device)
            y_va_dev = y_cpu[val_idx].to(self.device)
            best_lam, best_val_acc = _select_best_lam_cpu_kva(
                KtK_full, KtY_tr, K_ll_dev, K_va_cpu, ym_tr_dev, y_va_dev, lams, eval_chunk=max(1024, int(chunk))
            )
            del ym_tr_dev, y_va_dev
            _accum_kva_cpu_into_gram(KtK_full, K_va_cpu, chunk=max(1024, int(chunk)))
            del K_va_cpu

        self.lam = best_lam
        self.y_mean = ym_full.to(self.device, dtype=torch.float32)
        self.n_obs = N
        self.alpha = _solve_krr_fp64(KtK_full, KtY_full, K_ll_dev, lam=self.lam, inplace=True)
        self.KtK = None
        self.KtY = None
        del KtK_full, KtY_tr, KtY_full, K_ll_dev, K_ll_cpu
        return {
            "n_landmarks": M,
            "n_views": int(n_views),
            "aug_views": n_aug,
            "best_lam": best_lam,
            "val_acc": best_val_acc,
            "metric_mode": self.metric_mode,
            "betas": list(self.metric.betas),
        }

    def fit_from_stream(
        self,
        backbone: Any,
        stream_iter_fn: Any,
        cal_X: torch.Tensor,
        cal_y: torch.Tensor,
        num_classes: int,
        val_X: torch.Tensor | None = None,
        val_y: torch.Tensor | None = None,
        with_flip: bool = True,
        landmark_views: int = 2,
        max_landmarks: int = 12288,
        lams: tuple[float, ...] = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0),
        encode_batch: int = 128,
        chunk: int = 1024,
        max_stream_samples: int | None = None,
        log_every: int = 100_000,
        prefetch: bool = True,
    ) -> dict[str, Any]:
        """Single-pass O(N * M) constant-VRAM streaming Nystrom Multi-Kernel fit for large datasets.

        1. Uses bounded calibration subset `(cal_X, cal_y)` to fit `PerStageAGOPMetric` and select `M` landmarks.
        2. Streams arbitrary-length `stream_iter_fn()` yielding `(X_batch, y_batch)` in one pass into
           fp64 `KtK [M, M]` and `KtY [M, C]` via `fused_gemm_multikernel` and `fast_gram_accum`.
        3. Tunes `lam` on held-out `(val_X, val_y)` (or calibration split) and solves fp64 Cholesky ridge.
        """
        t0 = time.perf_counter()
        self.num_classes = int(num_classes)
        mod_eff = str(getattr(backbone, "modality", "vision_2d"))
        use_flip = bool(with_flip) and (mod_eff == "vision_2d")
        use_lm_flip = use_flip and (int(landmark_views) >= 2)
        self.fitted_n_views = 2 if use_lm_flip else 1

        y_cal_cpu = cal_y.detach().cpu().long()
        n_cal = int(cal_X.shape[0])

        # 1. Encode calibration subset ONCE and reuse across AGOP fitting & landmark selection
        M = min(int(max_landmarks), n_cal)
        g_lm = torch.Generator(device="cpu").manual_seed(self.seed)
        l_idx = torch.randperm(n_cal, generator=g_lm)[:M]

        if self.metric_mode == "supervised_agop":
            tr_c, va_c = _stratified_val_split(y_cal_cpu, val_frac=0.1, seed=self.seed + 5)
            ag_cap = max(15000, 4 * int(self.agop_max_landmarks))
            n_sup_ag = min(ag_cap, int(tr_c.numel()))
            g_ag = torch.Generator(device="cpu").manual_seed(self.seed + 29)
            sup_perm = tr_c if int(tr_c.numel()) <= ag_cap else tr_c[torch.randperm(int(tr_c.numel()), generator=g_ag)[:n_sup_ag]]
            sup_plus = torch.cat([sup_perm, va_c], dim=0)

            # Encode the union of AGOP + landmark indices in ONE single backbone pass!
            need_idx, inv_all = torch.unique(torch.cat([sup_plus, l_idx], dim=0), return_inverse=True)
            sup_local = inv_all[: int(sup_plus.numel())]
            lm_local = inv_all[int(sup_plus.numel()) :]
            st_union = backbone.encode_stages(cal_X[need_idx], batch_size=encode_batch, with_flip=(use_flip or use_lm_flip))
            orig_sup = [t[sup_local] for t in st_union["orig"]]
            flip_sup = [t[sup_local] for t in st_union["flip"]] if (use_flip and "flip" in st_union) else None

            m_sup = PerStageAGOPMetric(power=self.agop_power, device=self.device, seed=self.seed + 13)
            m_sup.fit_supervised(
                orig_sup,
                y_cal_cpu[sup_plus],
                self.num_classes,
                torch.arange(n_sup_ag),
                torch.arange(n_sup_ag, int(sup_plus.numel())),
                Z_tr_flip_list=flip_sup,
                rank=self.agop_rank,
                n_iters=self.agop_iters,
                max_landmarks=min(self.agop_max_landmarks, n_sup_ag),
                max_beta_rows=min(max(8192, 2 * int(self.agop_max_landmarks)), n_sup_ag),
                beta_grid=self.beta_grid,
                gamma=self.gamma,
                alpha_lap=self.alpha_lap,
                seed=self.seed + 13,
            )
            self.metric = m_sup
            self._apply_auto_stage_weights()
            del orig_sup, flip_sup

            raw_lm_views = [[t[lm_local] for t in st_union["orig"]]]
            if use_lm_flip and "flip" in st_union:
                raw_lm_views.append([t[lm_local] for t in st_union["flip"]])
            del st_union
        else:
            st_lm = backbone.encode_stages(cal_X[l_idx], batch_size=encode_batch, with_flip=use_lm_flip)
            raw_lm_views = [st_lm["orig"]]
            if use_lm_flip and "flip" in st_lm:
                raw_lm_views.append(st_lm["flip"])
            del st_lm

        self._set_landmarks_views(self._warp_views(raw_lm_views))
        del raw_lm_views
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        K_ll_cpu = self._build_kll_cpu(self.landmarks_views, chunk=chunk)

        # 3. Single-pass O(N * M) streaming Gram accumulation into exact fp64 KtK & KtY
        KtK = torch.zeros((M, M), dtype=torch.float64, device=self.device)
        KtY = torch.zeros((M, self.num_classes), dtype=torch.float64, device=self.device)
        K_sum = torch.zeros((M,), dtype=torch.float64, device=self.device)
        Y_sum = torch.zeros((self.num_classes,), dtype=torch.float64, device=self.device)
        n_seen = 0
        next_log = int(log_every)
        t_stream = time.perf_counter()

        for X_b, y_b in AsyncBatchPrefetcher(stream_iter_fn(), self.device, prefetch_batches=2, enabled=prefetch):
            if max_stream_samples is not None and n_seen >= int(max_stream_samples):
                break
            if max_stream_samples is not None and (n_seen + int(X_b.shape[0])) > int(max_stream_samples):
                keep = int(max_stream_samples) - n_seen
                X_b = X_b[:keep]
                y_b = y_b[:keep]
            nb = int(X_b.shape[0])
            if nb == 0:
                continue
            y_long = y_b.to(self.device, dtype=torch.long)
            enc = backbone.encode_stages_gpu(X_b, with_flip=use_flip)
            r_views = [enc["orig"]]
            if use_flip and "flip" in enc:
                r_views.append(enc["flip"])
            w_views = self._warp_views(r_views)
            Kb = self._combined_kernel_block(w_views, self.landmarks_views)
            fast_sym_gram_accum(KtK, Kb)
            fast_gram_accum_onehot(KtY, Kb, y_long)
            K_sum.add_(Kb.double().sum(dim=0))
            Y_sum.index_add_(0, y_long, torch.ones((nb,), device=self.device, dtype=torch.float64))
            n_seen += nb
            del enc, r_views, w_views, Kb
            if log_every > 0 and n_seen >= next_log:
                dt_s = max(1e-3, time.perf_counter() - t_stream)
                print(
                    f"    [StreamNystrom] seen={n_seen:,} ({n_seen / dt_s:.1f} img/s, elapsed={dt_s:.1f}s)",
                    flush=True,
                )
                next_log += int(log_every)

        if n_seen == 0:
            raise RuntimeError("fit_from_stream received 0 samples from stream_iter_fn.")
        symmetrize_triu_(KtK)

        # Exact centering identity: Kt(Y - ym) = KtY - K_sum[:, None] @ ym[None, :]
        ym_full = (Y_sum / float(n_seen)).unsqueeze(0)  # [1, C] fp64
        KtY.sub_(K_sum.unsqueeze(1) @ ym_full)
        self.y_mean = ym_full.to(self.device, dtype=torch.float32)
        self.n_obs = int(n_seen)

        # 4. Tune lambda on held-out val_X/val_y (if provided) without modifying KtK until final solve
        best_lam = float(lams[0])
        best_val_acc = -1.0
        K_ll_dev = K_ll_cpu.to(self.device)
        if val_X is not None and val_y is not None and int(val_X.shape[0]) > 0:
            nv = int(val_X.shape[0])
            K_va_blocks = []
            for s in range(0, nv, int(encode_batch)):
                e = min(nv, s + int(encode_batch))
                enc = backbone.encode_stages_gpu(val_X[s:e], with_flip=use_flip)
                rv = [enc["orig"]]
                if use_flip and "flip" in enc:
                    rv.append(enc["flip"])
                wv = self._warp_views(rv)
                K_va_blocks.append(self._combined_kernel_block(wv, self.landmarks_views).cpu())
                del enc, rv, wv
            K_va_cpu = torch.cat(K_va_blocks, dim=0)
            del K_va_blocks
            y_va_dev = val_y.to(self.device, dtype=torch.long)
            best_lam, best_val_acc = _select_best_lam_cpu_kva(
                KtK, KtY, K_ll_dev, K_va_cpu, self.y_mean, y_va_dev, lams, eval_chunk=max(1024, int(chunk))
            )
            del K_va_cpu, y_va_dev

        self.lam = best_lam
        self.alpha = _solve_krr_fp64(KtK, KtY, K_ll_dev, lam=self.lam, inplace=True)
        self.KtK = None
        self.KtY = None
        del KtK, KtY, K_ll_dev, K_ll_cpu
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        total_s = time.perf_counter() - t0
        return {
            "n_stream_samples": int(n_seen),
            "n_landmarks": int(M),
            "best_lam": float(best_lam),
            "val_acc": float(best_val_acc),
            "betas": list(self.metric.betas) if self.metric is not None else [],
            "stage_weights": list(self.stage_weights) if self.stage_weights is not None else [],
            "total_seconds": round(total_s, 2),
            "stream_img_per_sec": round(n_seen / max(1e-3, time.perf_counter() - t_stream), 1),
        }

    @torch.no_grad()
    def rotate_landmarks_orthogonal(self, rot_list: list[dict[str, Any]]) -> None:
        """Rotate cached landmarks & per-stage AGOP eigenvectors cleanly to a new backbone basis."""
        use_fp16 = self.device.type == "cuda"
        out_dt = torch.float16 if use_fp16 else torch.float32
        if self.landmarks_views is not None:
            rotated_views: list[list[torch.Tensor]] = []
            for v_idx in range(len(self.landmarks_views)):
                v_rot: list[torch.Tensor] = []
                for s, L_s in enumerate(self.landmarks_views[v_idx]):
                    if s < len(rot_list):
                        L_rot = apply_subspace_procrustes(L_s, rot_list[s], l2_normalize=True, transpose=False)
                        v_rot.append(L_rot.to(self.device, dtype=out_dt))
                    else:
                        v_rot.append(L_s)
                rotated_views.append(v_rot)
            # Rebuild `_L_cat_stages` cache so multi-view kernels use the rotated landmarks.
            self._set_landmarks_views(rotated_views)

        if self.metric is not None and self.metric.U_list:
            for s in range(min(len(self.metric.U_list), len(rot_list))):
                U_s = self.metric.U_list[s]
                if U_s is not None:
                    U_rot = apply_subspace_procrustes(U_s.T, rot_list[s], l2_normalize=False, transpose=True).T.contiguous()
                    self.metric.U_list[s] = U_rot.to(self.device, dtype=torch.float32)
            self.metric._rebuild_warp_cache()

    def state_dict(self) -> dict[str, Any]:
        st = self._base_state_dict()
        st["beta_grid"] = list(self.beta_grid)
        st["agop_rounds"] = self.agop_rounds
        st["auto_stage_weights_pow"] = float(self.auto_stage_weights_pow)
        return st

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self._base_load_state_dict(st)
        self.beta_grid = tuple(float(b) for b in st.get("beta_grid", (0.0, 4.0, 12.0, 24.0, 48.0)))
        self.agop_rounds = max(1, int(st.get("agop_rounds", 1)))
        self.auto_stage_weights_pow = max(0.0, float(st.get("auto_stage_weights_pow", 0.0)))

    def init_landmarks(
        self,
        L: torch.Tensor | list[torch.Tensor],
        num_classes: int,
        lam: float | None = None,
        L_flip: torch.Tensor | list[torch.Tensor] | None = None,
        metric: PerStageAGOPMetric | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        if lam is not None:
            self.lam = float(lam)
        if metric is not None:
            self.metric = metric
        raw_l = [self._as_list(L)]
        if L_flip is not None:
            raw_l.append(self._as_list(L_flip))
        self.fitted_n_views = len(raw_l)
        self.landmarks_views = self._warp_views(raw_l)
        M = int(self.landmarks_views[0][0].shape[0])
        self.KtK = torch.zeros((M, M), dtype=torch.float64, device=self.device)
        self.KtY = torch.zeros((M, self.num_classes), dtype=torch.float64, device=self.device)
        self.n_obs = 0
        self.y_mean = torch.zeros((1, self.num_classes), dtype=torch.float32, device=self.device)
        self.alpha = None

    @torch.no_grad()
    def observe_stream(
        self,
        Z: torch.Tensor | list[torch.Tensor],
        y: torch.Tensor,
        Z_flip: torch.Tensor | list[torch.Tensor] | None = None,
        chunk: int = 2048,
        exact_fp64: bool = False,
    ) -> None:
        assert self.landmarks_views is not None and self.KtK is not None and self.KtY is not None
        y_cpu = y.detach().cpu().long()
        z_list = self._as_list(Z)
        zf_list = None if Z_flip is None else self._as_list(Z_flip)
        N = int(z_list[0].shape[0])
        Y_oh = F.one_hot(y_cpu, num_classes=self.num_classes).float()
        for s in range(0, N, int(chunk)):
            e = min(N, s + int(chunk))
            raw_v = [[t[s:e] for t in z_list]]
            if zf_list is not None:
                raw_v.append([t[s:e] for t in zf_list])
            xv = self._warp_views(raw_v)
            Kb = self._combined_kernel_block(xv, self.landmarks_views)
            if exact_fp64:
                Kb64 = Kb.double()
                self.KtK.add_(Kb64.T @ Kb64)
                self.KtY.add_(Kb64.T @ Y_oh[s:e].to(self.device, dtype=torch.float64))
            else:
                fast_gram_accum(self.KtK, Kb)
                fast_gram_accum(self.KtY, Kb, Y_oh[s:e].to(self.device))
        self.n_obs += N

    @torch.no_grad()
    def solve_stream(self, lam: float | None = None) -> torch.Tensor:
        assert self.landmarks_views is not None and self.KtK is not None and self.KtY is not None
        use_lam = self.lam if lam is None else float(lam)
        K_ll = self._combine_stage_kernels(self._stage_kernel_list(self.landmarks_views, self.landmarks_views)).double()
        self.alpha = _solve_krr_fp64(self.KtK, self.KtY, K_ll, lam=use_lam)
        return self.alpha

    @torch.no_grad()
    def predict_logits(
        self,
        Z: torch.Tensor | list[torch.Tensor],
        Z_flip: torch.Tensor | list[torch.Tensor] | None = None,
        chunk: int = 2048,
    ) -> torch.Tensor:
        if self.landmarks_views is None or self.alpha is None:
            raise RuntimeError("MarulhoMultiKernelHead must be fitted before predict_logits().")
        z_list = self._as_list(Z)
        zf_list = None if Z_flip is None else self._as_list(Z_flip)
        N = int(z_list[0].shape[0])
        out = torch.empty((N, self.num_classes), dtype=torch.float32, device="cpu")
        ym = 0.0 if self.y_mean is None else self.y_mean
        for s in range(0, N, int(chunk)):
            e = min(N, s + int(chunk))
            raw_v = [[t[s:e] for t in z_list]]
            if zf_list is not None:
                raw_v.append([t[s:e] for t in zf_list])
            xv = self._warp_views(raw_v)
            Kb = self._combined_kernel_block(xv, self.landmarks_views)
            out[s:e] = (Kb @ self.alpha + ym).cpu()
        return out

    @torch.no_grad()
    def predict_from_encoder(
        self,
        backbone: Any,
        X: torch.Tensor,
        n_views: int | None = None,
        encode_batch: int = 256,
        chunk: int = 1024,
    ) -> torch.Tensor:
        if self.landmarks_views is None or self.alpha is None:
            raise RuntimeError("MarulhoMultiKernelHead must be fitted before predict_from_encoder().")
        nv = self.fitted_n_views if n_views is None else int(n_views)
        N = int(X.shape[0])
        out = torch.empty((N, self.num_classes), dtype=torch.float32, device="cpu")
        ym = 0.0 if self.y_mean is None else self.y_mean
        for s in range(0, N, int(chunk)):
            e = min(N, s + int(chunk))
            raw_v = []
            for xv_img in make_deterministic_views(X[s:e], n_views=nv):
                if hasattr(backbone, "encode_stages_gpu"):
                    parts: list[list[torch.Tensor]] | None = None
                    nb = int(xv_img.shape[0])
                    for bs in range(0, nb, int(encode_batch)):
                        be = min(nb, bs + int(encode_batch))
                        st_b = backbone.encode_stages_gpu(xv_img[bs:be].to(self.device), with_flip=False)["orig"]
                        if parts is None:
                            parts = [[t] for t in st_b]
                        else:
                            for si, t in enumerate(st_b):
                                parts[si].append(t)
                    assert parts is not None
                    raw_v.append([torch.cat(p, dim=0) for p in parts])
                else:
                    raw_v.append(backbone.encode_stages(xv_img, batch_size=encode_batch, with_flip=False)["orig"])
            xv = self._warp_views(raw_v)
            Kb = self._combined_kernel_block(xv, self.landmarks_views)
            out[s:e] = (Kb @ self.alpha + ym).cpu()
        return out

    def _base_state_dict(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "alpha_lap": self.alpha_lap,
            "lam": self.lam,
            "base_stage_weights": None if self.base_stage_weights is None else list(self.base_stage_weights),
            "stage_weights": None if self.stage_weights is None else list(self.stage_weights),
            "metric_mode": self.metric_mode,
            "agop_rank": self.agop_rank,
            "agop_iters": self.agop_iters,
            "agop_max_landmarks": self.agop_max_landmarks,
            "agop_power": self.agop_power,
            "seed": self.seed,
            "num_classes": self.num_classes,
            "fitted_n_views": self.fitted_n_views,
            "n_obs": self.n_obs,
            "metric": self.metric.state_dict(),
            "landmarks_views": (
                None
                if self.landmarks_views is None
                else [[t.detach().cpu().clone() for t in vs] for vs in self.landmarks_views]
            ),
            "alpha": None if self.alpha is None else self.alpha.detach().cpu().clone(),
            "y_mean": None if self.y_mean is None else self.y_mean.detach().cpu().clone(),
            "KtK": None if self.KtK is None else self.KtK.detach().cpu().clone(),
            "KtY": None if self.KtY is None else self.KtY.detach().cpu().clone(),
        }

    def _base_load_state_dict(self, st: dict[str, Any]) -> None:
        self.gamma = float(st["gamma"])
        self.alpha_lap = float(st["alpha_lap"])
        self.lam = float(st["lam"])
        bw = st.get("base_stage_weights")
        sw = st.get("stage_weights")
        self.base_stage_weights = None if bw is None else tuple(float(x) for x in bw)
        self.stage_weights = None if sw is None else tuple(float(x) for x in sw)
        self.metric_mode = str(st.get("metric_mode", "supervised_agop"))
        self.agop_rank = int(st.get("agop_rank", 256))
        self.agop_iters = int(st.get("agop_iters", 2))
        self.agop_max_landmarks = int(st.get("agop_max_landmarks", 3072))
        self.agop_power = float(st.get("agop_power", 0.50))
        self.seed = int(st.get("seed", 0))
        self.num_classes = int(st["num_classes"])
        self.fitted_n_views = int(st.get("fitted_n_views", 1))
        self.n_obs = int(st.get("n_obs", 0))

        self.metric.load_state_dict(st.get("metric", {}))
        dt = torch.float16 if self.device.type == "cuda" else torch.float32
        lv = st.get("landmarks_views")
        self._set_landmarks_views(
            None
            if lv is None
            else [[t.to(self.device, dtype=dt).clone() for t in vs] for vs in lv]
        )
        a = st.get("alpha")
        self.alpha = None if a is None else a.to(self.device, dtype=torch.float32).clone()
        ym = st.get("y_mean")
        self.y_mean = None if ym is None else ym.to(self.device, dtype=torch.float32).clone()
        ktk = st.get("KtK")
        self.KtK = None if ktk is None else ktk.to(self.device, dtype=torch.float64).clone()
        kty = st.get("KtY")
        self.KtY = None if kty is None else kty.to(self.device, dtype=torch.float64).clone()
