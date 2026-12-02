"""Unified zero-backpropagation closed-form spectral operator machine (`MarulhoMachine`).

Supports 2D RGB vision (`32x32`..`224x224`), 2D mel-spectrograms, and 1D audio/sequences:
  Color/Temporal ZCA Stem -> MarulhoStage (HybridDiscCh + LCN-CReLU + CovStage)
  -> Unsupervised StageSoftZCA -> MarulhoMultiKernelHead (Per-Stage JL-AGOP + Triton Multi-Kernel).
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from marulho.agop import PerStageAGOPMetric, make_multiview_pair
from marulho.associator import RidgeAssociator
from marulho.continual import apply_subspace_procrustes, rotate_ridge_orthogonal, subspace_orthogonal_procrustes
from marulho.head import MarulhoMultiKernelHead
from marulho.kernels import AsyncBatchPrefetcher, fast_gram_accum, fused_row_l2_normalize
from marulho.stage import MarulhoStage
from marulho.stems import (
    ColorZCAPatchBank,
    TemporalZCAPatchBank,
    fit_spherical_smeans as _fit_spherical_smeans,
    opponent_color_pyramid,
    resolve_device,
)
from marulho.whitening import StageSoftZCA


class MarulhoMachine:
    """Consolidated Zero-Backprop Multi-Resolution 2D Vision & 1D Sequence/Audio Backbone."""

    def __init__(
        self,
        modality: str = "vision_2d",
        input_size: int = 32,
        in_channels: int = 3,
        stem_stride: int | None = None,
        stem_patch_sizes: tuple[int, int] | None = None,
        stage_mode: str = "zca_smeans",
        stem_filters_fine: int = 96,
        stem_filters_mid: int = 64,
        # Deprecated aliases retained for script compatibility
        v1_stride: int | None = None,
        v1_patch_sizes: tuple[int, int] | None = None,
        k_v1_fine: int | None = None,
        k_v1_mid: int | None = None,
        stage_c_pca: tuple[int, ...] = (40, 48, 48, 48),
        stage_filters: tuple[int, ...] = (144, 160, 160, 128),
        stage_weights: tuple[float, ...] | None = None,
        cov_dim: int = 32,
        agop_rank: int = 48,
        agop_blend: float = 0.35,
        hub_dim: int = 512,
        anchor_size: int = 256,
        flip_invariant: bool = True,
        split_cov_stage: bool = False,
        rich_pyramid: bool = False,
        use_soft_zca: bool = False,
        soft_zca_power: float = 0.25,
        soft_zca_eps: float = 0.05,
        soft_zca_rank: int = 512,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        if modality not in ("vision_2d", "sequence_1d", "spectrogram_2d"):
            raise ValueError(f"Unsupported modality: {modality!r}")
        if stage_mode not in ("zca_smeans", "prototype_agop", "local_sup_agop", "conv_agop"):
            raise ValueError(f"Unsupported stage_mode: {stage_mode!r}")

        self.modality = str(modality)
        self.input_size = int(input_size)
        self.in_channels = int(in_channels)
        is_2d = self.modality in ("vision_2d", "spectrogram_2d")
        eff_stride = stem_stride if stem_stride is not None else v1_stride
        eff_ps = stem_patch_sizes if stem_patch_sizes is not None else v1_patch_sizes
        eff_k_fine = stem_filters_fine if k_v1_fine is None else k_v1_fine
        eff_k_mid = stem_filters_mid if k_v1_mid is None else k_v1_mid

        if eff_stride is None:
            if self.modality == "vision_2d":
                self.v1_stride = 4 if self.input_size >= 112 else (2 if self.input_size >= 80 else 1)
            elif self.modality == "spectrogram_2d":
                self.v1_stride = 1
            else:
                self.v1_stride = 2 if self.input_size >= 96 else 1
        else:
            self.v1_stride = max(1, int(eff_stride))
        self.stem_stride = self.v1_stride

        if eff_ps is None:
            self.v1_patch_sizes: tuple[int, int] = (4, 6) if is_2d else (5, 9)
        else:
            self.v1_patch_sizes = (int(eff_ps[0]), int(eff_ps[1]))
        self.stem_patch_sizes = self.v1_patch_sizes

        self.stage_mode = str(stage_mode)
        self.k_v1_fine = int(eff_k_fine)
        self.k_v1_mid = int(eff_k_mid)
        self.stem_filters_fine = self.k_v1_fine
        self.stem_filters_mid = self.k_v1_mid
        self.stage_c_pca = tuple(int(x) for x in stage_c_pca)
        self.stage_filters = tuple(int(x) for x in stage_filters)
        self.cov_dim = int(cov_dim)
        self.agop_rank = int(agop_rank)
        self.agop_blend = float(agop_blend)
        self.hub_dim = int(hub_dim)
        self.anchor_size = int(anchor_size)
        self.flip_invariant = bool(flip_invariant) and (self.modality == "vision_2d")
        self.split_cov_stage = bool(split_cov_stage)
        self.rich_pyramid = bool(rich_pyramid) and is_2d
        self.use_soft_zca = bool(use_soft_zca)
        self.soft_zca_power = float(soft_zca_power)
        self.soft_zca_eps = float(soft_zca_eps)
        self.soft_zca_rank = int(soft_zca_rank)
        self.seed = int(seed)
        self.device = resolve_device(device)

        if is_2d:
            if stage_weights is None:
                if self.split_cov_stage and self.cov_dim > 0:
                    # Empirically chosen depth profile: downweight high-variance local stem (0.75)
                    # and emphasize mid/deep spatial pyramid stages (1.25, 1.35) + covariance stage (1.10).
                    self.stage_weights: tuple[float, ...] = (0.75, 1.00, 1.25, 1.35, 1.15, 1.10)
                else:
                    self.stage_weights = (1.0, 1.0, 0.95, 0.90, 0.35)
            else:
                self.stage_weights = tuple(float(w) for w in stage_weights)
            allow_flip = self.modality == "vision_2d"
            self.bank_fine: Any = ColorZCAPatchBank(
                patch_size=self.v1_patch_sizes[0],
                n_filters=self.k_v1_fine,
                alpha=0.25,
                zca_eps=0.08,
                allow_flip=allow_flip,
                seed=self.seed,
                device=self.device,
            )
            self.bank_mid: Any = ColorZCAPatchBank(
                patch_size=self.v1_patch_sizes[1],
                n_filters=self.k_v1_mid,
                alpha=0.25,
                zca_eps=0.08,
                allow_flip=allow_flip,
                seed=self.seed + 17,
                device=self.device,
            )
            pyr_s0 = (4, 2) if self.rich_pyramid else (3,)
            pyr_s1 = (3, 1) if self.rich_pyramid else (3,)
            pyr_s2 = (2, 1) if self.rich_pyramid else (2,)
            pyr_s3 = (2, 1)
            self.stages: list[MarulhoStage] = [
                MarulhoStage(
                    in_channels=2 * self.k_v1_fine,
                    c_pca=self.stage_c_pca[0],
                    n_filters=self.stage_filters[0],
                    out_grid=12,
                    spatial_dims=2,
                    stage_mode=self.stage_mode,
                    cov_dim=self.cov_dim,
                    pyramid_grids=pyr_s0,
                    agop_rank=self.agop_rank,
                    agop_blend=self.agop_blend,
                    device=self.device,
                    seed=self.seed + 100,
                ),
                MarulhoStage(
                    in_channels=2 * self.stage_filters[0] + 2 * self.k_v1_mid,
                    c_pca=self.stage_c_pca[1],
                    n_filters=self.stage_filters[1],
                    out_grid=8,
                    spatial_dims=2,
                    stage_mode=self.stage_mode,
                    cov_dim=self.cov_dim,
                    pyramid_grids=pyr_s1,
                    agop_rank=self.agop_rank,
                    agop_blend=self.agop_blend,
                    device=self.device,
                    seed=self.seed + 200,
                ),
                MarulhoStage(
                    in_channels=2 * self.stage_filters[1] + 2 * self.k_v1_mid,
                    c_pca=self.stage_c_pca[2],
                    n_filters=self.stage_filters[2],
                    out_grid=4,
                    spatial_dims=2,
                    stage_mode=self.stage_mode,
                    cov_dim=self.cov_dim,
                    pyramid_grids=pyr_s2,
                    agop_rank=self.agop_rank,
                    agop_blend=self.agop_blend,
                    device=self.device,
                    seed=self.seed + 300,
                ),
                MarulhoStage(
                    in_channels=2 * self.stage_filters[2],
                    c_pca=self.stage_c_pca[3],
                    n_filters=self.stage_filters[3],
                    out_grid=2,
                    spatial_dims=2,
                    stage_mode=self.stage_mode,
                    cov_dim=0,
                    pyramid_grids=pyr_s3,
                    agop_rank=self.agop_rank,
                    agop_blend=self.agop_blend,
                    device=self.device,
                    seed=self.seed + 400,
                ),
            ]
        else:
            if stage_weights is None:
                if self.split_cov_stage and self.cov_dim > 0:
                    self.stage_weights = (0.75, 1.00, 1.25, 1.35, 1.10)
                else:
                    self.stage_weights = (1.0, 1.0, 0.95, 0.90)
            else:
                self.stage_weights = tuple(float(w) for w in stage_weights)
            c_pca_1d = tuple(self.stage_c_pca[:3]) if len(self.stage_c_pca) >= 3 else (32, 36, 36)
            filt_1d = tuple(self.stage_filters[:3]) if len(self.stage_filters) >= 3 else (96, 112, 96)
            self.bank_fine = TemporalZCAPatchBank(
                in_channels=self.in_channels,
                patch_size=self.v1_patch_sizes[0],
                n_filters=self.k_v1_fine,
                alpha=0.25,
                zca_eps=0.08,
                seed=self.seed,
                device=self.device,
            )
            self.bank_mid = TemporalZCAPatchBank(
                in_channels=self.in_channels,
                patch_size=self.v1_patch_sizes[1],
                n_filters=self.k_v1_mid,
                alpha=0.25,
                zca_eps=0.08,
                seed=self.seed + 17,
                device=self.device,
            )
            self.stages = [
                MarulhoStage(
                    in_channels=2 * self.k_v1_fine,
                    c_pca=c_pca_1d[0],
                    n_filters=filt_1d[0],
                    out_grid=16,
                    spatial_dims=1,
                    stage_mode=self.stage_mode,
                    cov_dim=self.cov_dim,
                    pyramid_grids=(6,),
                    agop_rank=self.agop_rank,
                    agop_blend=self.agop_blend,
                    device=self.device,
                    seed=self.seed + 100,
                ),
                MarulhoStage(
                    in_channels=2 * filt_1d[0] + 2 * self.k_v1_mid,
                    c_pca=c_pca_1d[1],
                    n_filters=filt_1d[1],
                    out_grid=8,
                    spatial_dims=1,
                    stage_mode=self.stage_mode,
                    cov_dim=self.cov_dim,
                    pyramid_grids=(4,),
                    agop_rank=self.agop_rank,
                    agop_blend=self.agop_blend,
                    device=self.device,
                    seed=self.seed + 200,
                ),
                MarulhoStage(
                    in_channels=2 * filt_1d[1] + 2 * self.k_v1_mid,
                    c_pca=c_pca_1d[2],
                    n_filters=filt_1d[2],
                    out_grid=4,
                    spatial_dims=1,
                    stage_mode=self.stage_mode,
                    cov_dim=0,
                    pyramid_grids=(2, 1),
                    agop_rank=self.agop_rank,
                    agop_blend=self.agop_blend,
                    device=self.device,
                    seed=self.seed + 300,
                ),
            ]

        self.hub_mu: torch.Tensor | None = None
        self.hub_proj: torch.Tensor | None = None
        self.feat_dim: int = 0
        self.anchor_buffer: torch.Tensor | None = None
        self.anchor_total_seen: int = 0
        self.unlab_agop_metric: PerStageAGOPMetric | None = None
        self.soft_zca: StageSoftZCA | None = None
        self.head: MarulhoMultiKernelHead | None = None
        self.num_classes: int = 0
        self.fit_stats: dict[str, Any] = {}
        self.residual_branches: list[MarulhoMachine] = []
        self.branch_weights: list[float] = []

    @property
    def _is_2d(self) -> bool:
        return self.modality in ("vision_2d", "spectrogram_2d")

    @property
    def _base_n_stage_outputs(self) -> int:
        extra_cov = 1 if (self.split_cov_stage and self.cov_dim > 0) else 0
        return 1 + len(self.stages) + extra_cov

    @property
    def n_stage_outputs(self) -> int:
        return self._base_n_stage_outputs + sum(br.n_stage_outputs for br in self.residual_branches)

    def effective_stage_weights(self) -> tuple[float, ...]:
        wts = list(self.stage_weights)
        for br, bw in zip(self.residual_branches, self.branch_weights):
            for sw in br.effective_stage_weights():
                wts.append(float(bw) * float(sw))
        return tuple(wts)

    def _format_input_tensor(self, xf: torch.Tensor) -> torch.Tensor:
        if self.modality == "vision_2d":
            if xf.numel() > 0 and float(xf.max().item()) > 1.5:
                xf = xf / 255.0
            return xf
        if self.modality == "spectrogram_2d":
            if xf.ndim == 3:
                dt = F.pad(xf[:, :, 1:] - xf[:, :, :-1], (1, 0))
                df = F.pad(xf[:, 1:, :] - xf[:, :-1, :], (0, 0, 1, 0))
                return torch.stack([xf, dt, df], dim=1).contiguous()
            return xf
        if xf.ndim == 2:
            return xf.unsqueeze(1)
        return xf

    def _sanitize_cpu_inputs(self, X: torch.Tensor) -> torch.Tensor:
        return self._format_input_tensor(X.detach().cpu().float())

    def _prepare_inputs(self, X: torch.Tensor) -> torch.Tensor:
        return self._format_input_tensor(X.to(self.device, dtype=torch.float32))

    @torch.no_grad()
    def _stem(self, xb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._is_2d:
            af = self.bank_fine.dense_act(xb, stride=self.v1_stride)
            c16 = 0.5 * F.adaptive_avg_pool2d(af, (16, 16)) + 0.5 * F.adaptive_max_pool2d(af, (16, 16))
            f4 = (0.5 * F.adaptive_avg_pool2d(af, (4, 4)) + 0.5 * F.adaptive_max_pool2d(af, (4, 4))).flatten(1)
            del af

            am = self.bank_mid.dense_act(xb, stride=self.v1_stride)
            m12 = 0.5 * F.adaptive_avg_pool2d(am, (12, 12)) + 0.5 * F.adaptive_max_pool2d(am, (12, 12))
            m8 = 0.5 * F.adaptive_avg_pool2d(am, (8, 8)) + 0.5 * F.adaptive_max_pool2d(am, (8, 8))
            m4 = (0.5 * F.adaptive_avg_pool2d(am, (4, 4)) + 0.5 * F.adaptive_max_pool2d(am, (4, 4))).flatten(1)
            del am

            p_f = fused_row_l2_normalize(f4.float().clamp(min=0.0).sqrt())
            p_m = fused_row_l2_normalize(m4.float().clamp(min=0.0).sqrt())
            if self.modality == "vision_2d":
                g_glob = fused_row_l2_normalize(opponent_color_pyramid(xb))
            else:
                g_glob = fused_row_l2_normalize(
                    torch.cat(
                        [
                            F.adaptive_avg_pool2d(xb, (4, 4)).flatten(1),
                            F.adaptive_avg_pool2d(xb * xb, (2, 2)).flatten(1),
                        ],
                        dim=1,
                    )
                )
            phi_0 = fused_row_l2_normalize(torch.cat([p_f, 0.85 * p_m, 0.45 * g_glob], dim=1))
            return c16, m12, m8, phi_0

        af = self.bank_fine.dense_act(xb, stride=self.v1_stride)
        c24 = 0.5 * F.adaptive_avg_pool1d(af, 24) + 0.5 * F.adaptive_max_pool1d(af, 24)
        f8 = (0.5 * F.adaptive_avg_pool1d(af, 8) + 0.5 * F.adaptive_max_pool1d(af, 8)).flatten(1)
        del af

        am = self.bank_mid.dense_act(xb, stride=self.v1_stride)
        m16 = 0.5 * F.adaptive_avg_pool1d(am, 16) + 0.5 * F.adaptive_max_pool1d(am, 16)
        m8 = (0.5 * F.adaptive_avg_pool1d(am, 8) + 0.5 * F.adaptive_max_pool1d(am, 8)).flatten(1)
        del am

        p_f = fused_row_l2_normalize(f8.clamp(min=0.0).sqrt())
        p_m = fused_row_l2_normalize(m8.clamp(min=0.0).sqrt())
        g_spec = fused_row_l2_normalize(
            torch.cat(
                [
                    F.adaptive_avg_pool1d(xb, 8).flatten(1),
                    F.adaptive_avg_pool1d(xb * xb, 4).flatten(1),
                ],
                dim=1,
            )
        )
        phi_0 = fused_row_l2_normalize(torch.cat([p_f, 0.85 * p_m, 0.45 * g_spec], dim=1))
        return c24, m16, torch.empty(0, device=xb.device), phi_0

    @torch.no_grad()
    def _forward_raw_stages(self, xb: torch.Tensor, apply_soft_zca: bool = True) -> list[torch.Tensor]:
        s0, sk1, sk2, phi_0 = self._stem(xb)
        if self._is_2d:
            f1, phi_1, a1 = self.stages[0].forward(s0, return_act=True)
            f2, phi_2, a2 = self.stages[1].forward(torch.cat([f1, sk1], dim=1), return_act=True)
            f3, phi_3, a3 = self.stages[2].forward(torch.cat([f2, sk2], dim=1), return_act=True)
            _, phi_last = self.stages[3].forward(f3)
            cov_parts: list[torch.Tensor] = []
            for stg, act in ((self.stages[0], a1), (self.stages[1], a2), (self.stages[2], a3)):
                cv = stg.compute_cov(act)
                if cv is not None:
                    cov_parts.append(cv)
            if self.split_cov_stage and self.cov_dim > 0 and cov_parts:
                phi_cov = fused_row_l2_normalize(cov_parts[0] if len(cov_parts) == 1 else torch.cat(cov_parts, dim=1))
                out = [phi_0, phi_1, phi_2, phi_3, phi_last, phi_cov]
            else:
                p_end = [phi_last] + [0.85 * cv for cv in cov_parts]
                phi_4 = fused_row_l2_normalize(p_end[0] if len(p_end) == 1 else torch.cat(p_end, dim=1))
                out = [phi_0, phi_1, phi_2, phi_3, phi_4]
        else:
            f1, phi_1, a1 = self.stages[0].forward(s0, return_act=True)
            f2, phi_2, a2 = self.stages[1].forward(torch.cat([f1, sk1], dim=1), return_act=True)
            _, phi_last = self.stages[2].forward(f2)
            cov_parts_1d: list[torch.Tensor] = []
            for stg, act in ((self.stages[0], a1), (self.stages[1], a2)):
                cv = stg.compute_cov(act)
                if cv is not None:
                    cov_parts_1d.append(cv)
            if self.split_cov_stage and self.cov_dim > 0 and cov_parts_1d:
                phi_cov = fused_row_l2_normalize(cov_parts_1d[0] if len(cov_parts_1d) == 1 else torch.cat(cov_parts_1d, dim=1))
                out = [phi_0, phi_1, phi_2, phi_last, phi_cov]
            else:
                p_end = [phi_last] + [0.85 * cv for cv in cov_parts_1d]
                phi_3 = fused_row_l2_normalize(p_end[0] if len(p_end) == 1 else torch.cat(p_end, dim=1))
                out = [phi_0, phi_1, phi_2, phi_3]

        if apply_soft_zca and self.soft_zca is not None and self.soft_zca.is_fitted:
            out = self.soft_zca.transform_list(out)
        return out

    def _fit_hub_projector(self, X_sub: torch.Tensor, batch_size: int = 256, fixed_dim: int | None = None) -> None:
        N = int(X_sub.shape[0])
        cats = []
        wts = self.effective_stage_weights()
        for s in range(0, N, int(batch_size)):
            e = min(N, s + int(batch_size))
            phis = self.encode_stages_gpu(X_sub[s:e], with_flip=False)["orig"]
            w_phis = [float(wts[k]) * phis[k] for k in range(len(phis))]
            cats.append(fused_row_l2_normalize(torch.cat(w_phis, dim=1)).cpu())
        X_cat = torch.cat(cats, dim=0).to(self.device)
        del cats
        self.hub_mu = X_cat.mean(dim=0, keepdim=True)
        q_hub = int(fixed_dim) if fixed_dim is not None else min(self.hub_dim, int(X_cat.shape[1]), max(4, int(X_cat.shape[0]) - 2))
        torch.manual_seed(self.seed + 505)
        _, _, V_h = torch.svd_lowrank(X_cat - self.hub_mu, q=q_hub, niter=2)
        self.hub_proj = V_h.float().contiguous()
        self.feat_dim = int(q_hub)
        del X_cat

    def _update_anchor_buffer(self, X_src: torch.Tensor) -> None:
        g = torch.Generator(device="cpu").manual_seed(self.seed + 711 + self.anchor_total_seen)
        N = int(X_src.shape[0])
        k_keep = min(self.anchor_size, N)
        idx = torch.randperm(N, generator=g)[:k_keep]
        X_new_anc = self._sanitize_cpu_inputs(X_src[idx])
        if self.anchor_buffer is None:
            self.anchor_buffer = X_new_anc.contiguous()
            self.anchor_total_seen = N
        else:
            old_seen = self.anchor_total_seen
            self.anchor_total_seen += N
            comb = torch.cat([self.anchor_buffer, X_new_anc], dim=0)
            k_final = min(self.anchor_size, int(comb.shape[0]))
            # Proportional reservoir split across cumulative data seen so prior tasks never decay away
            frac_old = float(old_seen) / float(max(1, old_seen + N))
            n_old = max(1, min(int(self.anchor_buffer.shape[0]), int(round(k_final * frac_old))))
            n_new = max(1, min(int(X_new_anc.shape[0]), k_final - n_old))
            old_sel = torch.randperm(int(self.anchor_buffer.shape[0]), generator=g)[:n_old]
            new_sel = torch.randperm(int(X_new_anc.shape[0]), generator=g)[:n_new]
            self.anchor_buffer = torch.cat([self.anchor_buffer[old_sel], X_new_anc[new_sel]], dim=0).contiguous()

    @torch.no_grad()
    def _build_prototype_targets(
        self,
        X_sub: torch.Tensor,
        n_prototypes: int = 64,
        batch_size: int = 256,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        """Compute unsupervised soft prototype cluster assignments from multi-view global descriptors."""
        N = int(X_sub.shape[0])
        descs = []
        X_mv = make_multiview_pair(X_sub, seed=self.seed + 401 + seed_offset) if self.modality == "vision_2d" else X_sub
        for s in range(0, N, int(batch_size)):
            e = min(N, s + int(batch_size))
            _, _, _, phi0 = self._stem(self._prepare_inputs(X_sub[s:e]))
            if self.modality == "vision_2d":
                _, _, _, phi0_b = self._stem(self._prepare_inputs(X_mv[s:e]))
                d = fused_row_l2_normalize(0.5 * (phi0 + phi0_b))
            else:
                d = phi0
            descs.append(d)
        Z0 = fused_row_l2_normalize(torch.cat(descs, dim=0))
        K_p = min(int(n_prototypes), max(2, N // 4))
        C_proto = _fit_spherical_smeans(Z0, k_filters=K_p, seed=self.seed + 511 + seed_offset, iters=12)
        sims = Z0 @ C_proto.T
        temp = 0.12
        return F.softmax(sims / temp, dim=1).cpu()

    @torch.no_grad()
    def _fit_hierarchy(
        self,
        X_sub: torch.Tensor,
        targets: torch.Tensor | None,
        batch_size: int = 256,
        n_prototypes: int = 64,
    ) -> list[dict[str, float]]:
        N = int(X_sub.shape[0])
        self.bank_fine.fit(X_sub, n_patches=min(75000, max(4000, N * 32)), iters=10)
        self.bank_mid.fit(X_sub, n_patches=min(55000, max(4000, N * 24)), iters=10)

        if targets is None and self.stage_mode == "prototype_agop":
            targets = self._build_prototype_targets(X_sub, n_prototypes=n_prototypes, batch_size=batch_size)

        s0_l, sk1_l, sk2_l = [], [], []
        for s in range(0, N, int(batch_size)):
            e = min(N, s + int(batch_size))
            s0, sk1, sk2, _ = self._stem(self._prepare_inputs(X_sub[s:e]))
            s0_l.append(s0.cpu())
            sk1_l.append(sk1.cpu())
            if self._is_2d:
                sk2_l.append(sk2.cpu())
        f_cur = torch.cat(s0_l, dim=0)
        sk1_cpu = torch.cat(sk1_l, dim=0)
        sk2_cpu = torch.cat(sk2_l, dim=0) if self._is_2d else None
        del s0_l, sk1_l, sk2_l

        stage_stats: list[dict[str, float]] = []
        skips: list[torch.Tensor | None] = (
            [sk1_cpu, sk2_cpu, None] if self._is_2d else [sk1_cpu, None]
        )
        for si, stg in enumerate(self.stages):
            st = stg.fit(f_cur, batch_size=batch_size, targets=targets)
            stage_stats.append({"stage": float(si + 1), **st})
            if si + 1 < len(self.stages):
                next_parts = []
                sk = skips[si]
                for s in range(0, N, int(batch_size)):
                    e = min(N, s + int(batch_size))
                    fb, _ = stg.forward(f_cur[s:e].to(self.device))
                    if sk is not None:
                        fb = torch.cat([fb, sk[s:e].to(self.device)], dim=1)
                    next_parts.append(fb.cpu())
                f_cur = torch.cat(next_parts, dim=0)
                del next_parts
            # Refine prototype targets mid-hierarchy if prototype_agop is active
            if self.stage_mode == "prototype_agop" and si == 1 and self._is_2d:
                # Combine Stage 2 pooled features to produce sharper mid-level semantic prototypes
                p2_l = []
                for s in range(0, N, int(batch_size)):
                    e = min(N, s + int(batch_size))
                    s0_b, sk1_b, _, _ = self._stem(self._prepare_inputs(X_sub[s:e]))
                    f1_b, _ = self.stages[0].forward(s0_b)
                    _, phi2_b = self.stages[1].forward(torch.cat([f1_b, sk1_b], dim=1))
                    p2_l.append(phi2_b)
                Z2 = fused_row_l2_normalize(torch.cat(p2_l, dim=0))
                K_p = min(int(n_prototypes), max(2, N // 4))
                C_p2 = _fit_spherical_smeans(Z2, k_filters=K_p, seed=self.seed + 599, iters=12)
                targets = F.softmax((Z2 @ C_p2.T) / 0.12, dim=1).cpu()
                del p2_l, Z2
        del f_cur, sk1_cpu, sk2_cpu
        return stage_stats

    @torch.no_grad()
    def fit_unsupervised(
        self,
        X_unlab: torch.Tensor,
        n_fit_images: int = 3072,
        n_prototypes: int = 64,
        batch_size: int = 256,
        fit_unlab_metric: bool = False,
    ) -> dict[str, Any]:
        """Fit full V1/A1 + Stage 1..K hierarchy + Hub SVD + Anchor buffer strictly from unlabeled inputs."""
        n_tot = int(X_unlab.shape[0])
        n_sub = min(int(n_fit_images), n_tot)
        g = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        idx = torch.randperm(n_tot, generator=g)[:n_sub]
        X_sub = self._sanitize_cpu_inputs(X_unlab[idx])

        stage_stats = self._fit_hierarchy(
            X_sub, targets=None, batch_size=batch_size, n_prototypes=n_prototypes
        )
        self._fit_hub_projector(X_sub, batch_size=batch_size)
        self._update_anchor_buffer(X_sub)

        if self.use_soft_zca:
            self.fit_soft_zca(X_unlab, batch_size=batch_size, with_flip=self.flip_invariant)

        if fit_unlab_metric and self.modality == "vision_2d":
            X_v2 = make_multiview_pair(X_sub, seed=self.seed + 907)
            st_a = self.encode_stages(X_sub, batch_size=batch_size, with_flip=False)["orig"]
            st_b = self.encode_stages(X_v2, batch_size=batch_size, with_flip=False)["orig"]
            metric = PerStageAGOPMetric(device=self.device, seed=self.seed + 611)
            metric.fit_unsupervised(st_a, st_b, rank=192, n_iters=2, max_landmarks=min(1536, n_sub))
            self.unlab_agop_metric = metric
            del X_v2, st_a, st_b
        else:
            self.unlab_agop_metric = None

        self.fit_stats = {
            "modality": self.modality,
            "stage_mode": self.stage_mode,
            "n_fit_images": n_sub,
            "v1_stride": self.v1_stride,
            "feat_dim": self.feat_dim,
            "stages": stage_stats,
        }
        return dict(self.fit_stats)

    @torch.no_grad()
    def _fit_supervised_hierarchy(
        self,
        mode: str,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        num_classes: int,
        n_fit_images: int = 4096,
        batch_size: int = 256,
    ) -> dict[str, Any]:
        self.stage_mode = str(mode)
        for stg in self.stages:
            stg.stage_mode = str(mode)
        n_tot = int(X_tr.shape[0])
        n_sub = min(int(n_fit_images), n_tot)
        g = torch.Generator(device="cpu").manual_seed(self.seed + 11)
        idx = torch.randperm(n_tot, generator=g)[:n_sub]
        X_sub = self._sanitize_cpu_inputs(X_tr[idx])
        y_sub = y_tr[idx].detach().cpu().long()
        Y_oh = F.one_hot(y_sub, num_classes=int(num_classes)).float()

        stage_stats = self._fit_hierarchy(X_sub, targets=Y_oh, batch_size=batch_size)
        self._fit_hub_projector(X_sub, batch_size=batch_size)
        self._update_anchor_buffer(X_sub)

        if self.use_soft_zca:
            self.fit_soft_zca(X_tr, batch_size=batch_size, with_flip=self.flip_invariant)
        self.num_classes = int(num_classes)
        self.fit_stats = {
            "modality": self.modality,
            "stage_mode": self.stage_mode,
            "n_fit_images": n_sub,
            "v1_stride": self.v1_stride,
            "feat_dim": self.feat_dim,
            "stages": stage_stats,
        }
        return dict(self.fit_stats)

    @torch.no_grad()
    def fit_local_supervised(
        self,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        num_classes: int,
        n_fit_images: int = 4096,
        batch_size: int = 256,
    ) -> dict[str, Any]:
        """Path B zero-backprop inner-stage discriminative AGOP backbone fitting."""
        return self._fit_supervised_hierarchy(
            "local_sup_agop", X_tr, y_tr, num_classes, n_fit_images=n_fit_images, batch_size=batch_size
        )

    @torch.no_grad()
    def fit_conv_agop(
        self,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        num_classes: int,
        n_fit_images: int = 4096,
        batch_size: int = 256,
    ) -> dict[str, Any]:
        """Exact closed-form Whole-Image Convolutional AGOP channel-subspace backbone fitting."""
        return self._fit_supervised_hierarchy(
            "conv_agop", X_tr, y_tr, num_classes, n_fit_images=n_fit_images, batch_size=batch_size
        )

    @torch.no_grad()
    def fit_soft_zca(
        self,
        X_unlab: torch.Tensor,
        max_samples: int = 12000,
        batch_size: int = 256,
        with_flip: bool | None = None,
    ) -> dict[str, Any]:
        """Fit unsupervised per-stage low-rank Soft-ZCA hypersphere whitening strictly on raw stage outputs."""
        self.soft_zca = None  # disable while gathering raw stage features
        N = int(X_unlab.shape[0])
        n_use = min(int(max_samples), N)
        g = torch.Generator(device="cpu").manual_seed(self.seed + 823)
        idx = torch.randperm(N, generator=g)[:n_use] if n_use < N else torch.arange(N)
        do_flip = (self.flip_invariant if with_flip is None else bool(with_flip)) and (self.modality == "vision_2d")
        high_res = self.modality == "vision_2d" and self.input_size >= 112
        enc_b = min(int(batch_size), 64) if high_res else int(batch_size)
        st = self.encode_stages(X_unlab[idx], batch_size=enc_b, with_flip=do_flip, include_branches=False)
        sz = StageSoftZCA(
            power=self.soft_zca_power,
            eps=self.soft_zca_eps,
            rank=self.soft_zca_rank,
            max_fit_samples=max_samples,
            device=self.device,
            seed=self.seed + 829,
        )
        info = sz.fit(st["orig"], Z_flip_list=st.get("flip"))
        self.soft_zca = sz
        del st
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return info

    @torch.no_grad()
    def fit_discriminative_hierarchy(
        self,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        num_classes: int,
        n_fit_images: int = 3072,
        n_sup_images: int = 16384,
        disc_frac: float = 0.75,
        batch_size: int = 256,
    ) -> dict[str, Any]:
        """Hybrid supervised Disc-SVD + unsupervised PCA inter-stage channel projection (zero backprop, zero extra inference FLOPs).

        For each stage s = 0..K-1:
          1. Computes unsupervised PCA directions `U_pca` over `n_fit_images` spatial maps.
          2. Streams `n_sup_images` labeled samples through stages 0..s-1, pools 2x2 avg+max maps,
             accumulates exact fp64 `Z^T Z` & `Z^T Y` via `fast_gram_accum`, solves closed-form Ridge `W_sol`,
             and extracts top `q_disc = round(disc_frac * q_c)` discriminative channel directions via SVD(W_sol).
          3. Orthonormalizes `[U_pca[:, :q_pca], U_disc]` via QR into the exact same `[C_in, q_c]` `ch_pca` matrix,
             then fits exact Patch-ZCA + spherical s-means++ + channel covariance stats.
        """
        t0 = time.perf_counter()
        self.soft_zca = None
        self.num_classes = int(num_classes)
        n_tot = int(X_tr.shape[0])
        g = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        n_v1 = min(int(n_fit_images), n_tot)
        idx_v1 = torch.randperm(n_tot, generator=g)[:n_v1] if n_v1 < n_tot else torch.arange(n_tot)
        X_sub = self._sanitize_cpu_inputs(X_tr[idx_v1])

        ns = min(int(n_sup_images), n_tot)
        idx_sup = torch.randperm(n_tot, generator=g)[:ns] if ns < n_tot else torch.arange(n_tot)
        y_sup = y_tr.detach().cpu().long()[idx_sup]
        Y_oh = F.one_hot(y_sup, num_classes=self.num_classes).float()
        Y_c = (Y_oh - Y_oh.mean(dim=0, keepdim=True)).to(self.device)

        high_res = self.modality == "vision_2d" and self.input_size >= 112
        enc_b = min(int(batch_size), 64) if high_res else int(batch_size)

        self.bank_fine.fit(X_sub, n_patches=min(75000, max(4000, n_v1 * 32)), iters=10)
        self.bank_mid.fit(X_sub, n_patches=min(55000, max(4000, n_v1 * 24)), iters=10)

        def _enc_to(xb_cpu: torch.Tensor, si: int) -> torch.Tensor:
            xb = self._prepare_inputs(xb_cpu)
            s0, sk1, sk2, _ = self._stem(xb)
            if si == 0:
                return s0
            f1, _ = self.stages[0].forward(s0)
            del s0
            if si == 1:
                return torch.cat([f1, sk1], dim=1)
            f2, _ = self.stages[1].forward(torch.cat([f1, sk1], dim=1))
            del f1, sk1
            if not self._is_2d:
                return f2
            if si == 2:
                return torch.cat([f2, sk2], dim=1)
            f3, _ = self.stages[2].forward(torch.cat([f2, sk2], dim=1))
            del f2, sk2
            return f3

        stage_stats: list[dict[str, float]] = []
        for si, stg in enumerate(self.stages):
            ts = time.perf_counter()
            f_sub_l = [_enc_to(X_sub[s : min(n_v1, s + enc_b)], si).cpu().half() for s in range(0, n_v1, enc_b)]
            F_sub = torch.cat(f_sub_l, dim=0)
            del f_sub_l

            C_in = int(F_sub.shape[1])
            q_c = min(stg.c_pca, C_in)
            q_disc = min(q_c, max(0, int(round(q_c * float(disc_frac)))))
            q_pca = q_c - q_disc

            g_cpu = torch.Generator(device="cpu").manual_seed(stg.seed + 3)
            flat = (
                F_sub.float().permute(0, 2, 3, 1).reshape(-1, C_in)
                if self._is_2d
                else F_sub.float().permute(0, 2, 1).reshape(-1, C_in)
            )
            n_pix = min(40000, int(flat.shape[0]))
            Xc = flat[torch.randperm(int(flat.shape[0]), generator=g_cpu)[:n_pix]].to(self.device, dtype=torch.float64)
            mu_c = Xc.mean(dim=0)
            cov_c = (Xc.T @ Xc) / float(max(1, n_pix)) - mu_c.unsqueeze(1) @ mu_c.unsqueeze(0)
            cov_c = 0.5 * (cov_c + cov_c.T)
            _, evc = torch.linalg.eigh(cov_c)
            U_pca = evc[:, -q_c:].flip(dims=[1]).float()
            del Xc, flat

            if q_disc > 0 and ns >= 32:
                ZtZ = torch.zeros((4 * C_in, 4 * C_in), dtype=torch.float64, device=self.device)
                ZtY = torch.zeros((4 * C_in, self.num_classes), dtype=torch.float64, device=self.device)
                for s in range(0, ns, enc_b):
                    e = min(ns, s + enc_b)
                    fin = _enc_to(X_tr[idx_sup[s:e]], si).float()
                    if self._is_2d:
                        zp = (0.5 * F.adaptive_avg_pool2d(fin, (2, 2)) + 0.5 * F.adaptive_max_pool2d(fin, (2, 2))).flatten(1)
                    else:
                        zp = (0.5 * F.adaptive_avg_pool1d(fin, 4) + 0.5 * F.adaptive_max_pool1d(fin, 4)).flatten(1)
                    zp = fused_row_l2_normalize(zp.clamp(min=0.0).sqrt())
                    fast_gram_accum(ZtZ, zp)
                    fast_gram_accum(ZtY, zp, Y_c[s:e])
                    del fin, zp
                ZtZ = 0.5 * (ZtZ + ZtZ.T)
                ZtZ.diagonal().add_(max(1e-2, 0.25 * float(ZtZ.diagonal().mean().item())))
                L_c, info = torch.linalg.cholesky_ex(ZtZ)
                W_sol = (torch.cholesky_solve(ZtY, L_c) if int(info.item()) == 0 else torch.linalg.solve(ZtZ, ZtY)).float()
                del ZtZ, ZtY
                W_ch = W_sol.reshape(C_in, 4 * self.num_classes)
                if 4 * self.num_classes > 800:
                    torch.manual_seed(stg.seed + 53)
                    U_d, _, _ = torch.svd_lowrank(W_ch, q=min(q_disc + 16, C_in, 4 * self.num_classes), niter=2)
                else:
                    U_d, _, _ = torch.linalg.svd(W_ch, full_matrices=False)
                U_disc = U_d[:, :q_disc]
                del W_sol, W_ch, U_d
                if q_pca > 0:
                    Q_hyb, _ = torch.linalg.qr(torch.cat([U_pca[:, :q_pca], U_disc], dim=1), mode="reduced")
                else:
                    Q_hyb = U_disc
                if int(Q_hyb.shape[1]) < q_c:
                    Q_hyb = U_pca
            else:
                Q_hyb = U_pca

            stg.in_channels = C_in
            stg.q_c = q_c
            stg.ch_mu = mu_c.float().contiguous()
            stg.ch_pca = Q_hyb[:, :q_c].float().contiguous()

            stg._fit_patch_bank_and_cov(
                F_sub.float(), batch_size=enc_b, gen=g_cpu, targets=None, save_pat_stats=False
            )
            del F_sub
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            stage_stats.append({
                "stage": float(si + 1),
                "c_in": float(C_in),
                "q_pca": float(q_pca),
                "q_disc": float(q_disc),
                "fit_s": round(time.perf_counter() - ts, 2),
            })

        self._fit_hub_projector(X_sub, batch_size=enc_b)
        self._update_anchor_buffer(X_sub)
        if self.use_soft_zca:
            self.fit_soft_zca(X_tr, batch_size=enc_b, with_flip=self.flip_invariant)

        self.fit_stats = {
            "modality": self.modality,
            "stage_mode": "disc_svd",
            "disc_frac": float(disc_frac),
            "n_fit_images": n_v1,
            "n_sup_images": ns,
            "v1_stride": self.v1_stride,
            "feat_dim": self.feat_dim,
            "stages": stage_stats,
            "total_seconds": round(time.perf_counter() - t0, 2),
        }
        return dict(self.fit_stats)

    @torch.no_grad()
    def encode_stages_gpu(
        self,
        X_batch: torch.Tensor,
        with_flip: bool = False,
        include_branches: bool = True,
    ) -> dict[str, list[torch.Tensor]]:
        """Encode one batch directly into GPU fp32 stage tensors (zero CPU bounce)."""
        if self.bank_fine.w_eff is None or self.stages[-1].w_eff is None:
            raise RuntimeError("Call fit_unsupervised() or fit_local_supervised() before encoding.")
        xb = self._prepare_inputs(X_batch)
        if with_flip and self.modality == "vision_2d":
            B = int(xb.shape[0])
            # Fuse orig + flip into a single [2B, C, H, W] GPU pass on <=96x96 inputs (keeps 224x224 VRAM bounded)
            if int(xb.shape[2]) <= 96 and (B * int(xb.shape[2]) * int(xb.shape[3])) <= (256 * 64 * 64):
                x2 = torch.cat([xb, torch.flip(xb, dims=[3])], dim=0)
                both = self._forward_raw_stages(x2)
                if include_branches:
                    for br in self.residual_branches:
                        both.extend(br._forward_raw_stages(x2))
                return {"orig": [t[:B] for t in both], "flip": [t[B:] for t in both]}
            orig = self._forward_raw_stages(xb)
            if include_branches:
                for br in self.residual_branches:
                    orig.extend(br._forward_raw_stages(xb))
            xb_f = torch.flip(xb, dims=[3])
            fl = self._forward_raw_stages(xb_f)
            if include_branches:
                for br in self.residual_branches:
                    fl.extend(br._forward_raw_stages(xb_f))
            return {"orig": orig, "flip": fl}
        orig = self._forward_raw_stages(xb)
        if include_branches:
            for br in self.residual_branches:
                orig.extend(br._forward_raw_stages(xb))
        return {"orig": orig}

    @torch.no_grad()
    def encode_stages(
        self,
        X: torch.Tensor,
        batch_size: int = 256,
        with_flip: bool | None = None,
        include_branches: bool = True,
    ) -> dict[str, list[torch.Tensor]]:
        if self.bank_fine.w_eff is None or self.stages[-1].w_eff is None:
            raise RuntimeError("Call fit_unsupervised() or fit_local_supervised() before encoding.")
        do_flip = (self.flip_invariant if with_flip is None else bool(with_flip)) and (self.modality == "vision_2d")
        n_s = self.n_stage_outputs if include_branches else self._base_n_stage_outputs
        N = int(X.shape[0])
        out_dt = torch.float16 if self.device.type == "cuda" else torch.float32
        orig_lists: list[list[torch.Tensor]] = [[] for _ in range(n_s)]
        flip_lists: list[list[torch.Tensor]] = [[] for _ in range(n_s)]
        for s in range(0, N, int(batch_size)):
            e = min(N, s + int(batch_size))
            res = self.encode_stages_gpu(X[s:e], with_flip=do_flip, include_branches=include_branches)
            for k in range(n_s):
                orig_lists[k].append(res["orig"][k].to(out_dt).cpu())
            if do_flip and "flip" in res:
                for k in range(n_s):
                    flip_lists[k].append(res["flip"][k].to(out_dt).cpu())
        out: dict[str, list[torch.Tensor]] = {"orig": [torch.cat(lst, dim=0) for lst in orig_lists]}
        if do_flip:
            out["flip"] = [torch.cat(lst, dim=0) for lst in flip_lists]
        return out

    @torch.no_grad()
    def encode_hub(
        self,
        X: torch.Tensor,
        batch_size: int = 256,
        return_v1: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert self.hub_mu is not None and self.hub_proj is not None
        N = int(X.shape[0])
        do_flip = self.flip_invariant
        wts = self.effective_stage_weights()
        chunks = []
        v1_chunks = []
        for s in range(0, N, int(batch_size)):
            e = min(N, s + int(batch_size))
            res = self.encode_stages_gpu(X[s:e], with_flip=do_flip)
            cat_o = fused_row_l2_normalize(torch.cat([float(wts[k]) * res["orig"][k] for k in range(len(wts))], dim=1))
            if "flip" in res:
                cat_f = fused_row_l2_normalize(torch.cat([float(wts[k]) * res["flip"][k] for k in range(len(wts))], dim=1))
                cat = fused_row_l2_normalize(0.5 * (cat_o + cat_f))
            else:
                cat = cat_o
            chunks.append(fused_row_l2_normalize((cat - self.hub_mu.float()) @ self.hub_proj.float()).cpu())
            if return_v1:
                v0 = res["orig"][0]
                if "flip" in res:
                    v0 = fused_row_l2_normalize(0.5 * (v0 + res["flip"][0]))
                v1_chunks.append(v0.cpu())
        fused = torch.cat(chunks, dim=0)
        if return_v1:
            return torch.cat(v1_chunks, dim=0), fused
        return fused

    @torch.no_grad()
    def encode_features(
        self,
        rgb_imgs: torch.Tensor,
        batch_size: int = 256,
        return_v1: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Convenience alias for `encode_hub()`."""
        return self.encode_hub(rgb_imgs, batch_size=batch_size, return_v1=return_v1)

    def prune_for_inference(self) -> None:
        """Drop training-only ZCA/Cov buffers and compress static backbone weights to fp16."""
        self.anchor_buffer = None
        for bank in (self.bank_fine, self.bank_mid):
            if bank.w_eff is not None:
                bank.w_eff = bank.w_eff.to(torch.float16)
        for stg in self.stages:
            stg.prune_for_inference()
        if self.hub_proj is not None:
            self.hub_proj = self.hub_proj.to(torch.float16)
        for br in self.residual_branches:
            br.prune_for_inference()

    @torch.no_grad()
    def fit_classifier(
        self,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        num_classes: int,
        metric_mode: str = "supervised_agop",
        n_views: int = 2,
        max_landmarks: int = 8192,
        beta_grid: tuple[float, ...] = (0.0, 2.0, 6.0, 12.0, 24.0),
        agop_rank: int = 256,
        agop_rounds: int = 1,
        gamma: float = 1.2,
        alpha_lap: float = 0.50,
        lams: tuple[float, ...] = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0),
        val_frac: float = 0.1,
        batch_size: int = 256,
        aug_views: int = 0,
        clean_weight: float = 0.35,
        aug_pad: int = 2,
        aug_cutout: int = 0,
        aug_jitter: float = 0.06,
        prefit_metric: PerStageAGOPMetric | None = None,
        auto_stage_weights_pow: float = 0.0,
    ) -> dict[str, Any]:
        self.num_classes = int(num_classes)
        nv = int(n_views) if self.modality == "vision_2d" else 1
        high_res = self.modality == "vision_2d" and self.input_size >= 112
        enc_b = min(int(batch_size), 48) if high_res else int(batch_size)
        head_chunk = 512 if high_res else (1024 if (nv > 2 or int(aug_views) > 0) else 2048)
        head = MarulhoMultiKernelHead(
            gamma=gamma,
            alpha_lap=alpha_lap,
            stage_weights=self.effective_stage_weights(),
            metric_mode=metric_mode,
            agop_rank=agop_rank,
            agop_rounds=agop_rounds,
            beta_grid=beta_grid,
            auto_stage_weights_pow=auto_stage_weights_pow,
            device=self.device,
            seed=self.seed + 31,
        )
        if nv <= 2 and int(aug_views) <= 0 and prefit_metric is None:
            st_tr = self.encode_stages(X_tr, batch_size=enc_b, with_flip=(nv >= 2))
            info = head.fit(
                st_tr["orig"],
                y_tr,
                self.num_classes,
                Z_tr_flip=st_tr.get("flip"),
                unlab_metric=self.unlab_agop_metric,
                max_landmarks=max_landmarks,
                val_frac=val_frac,
                lams=lams,
                chunk=head_chunk,
            )
            del st_tr
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            info = head.fit_from_encoder(
                self,
                X_tr,
                y_tr,
                self.num_classes,
                n_views=nv,
                landmark_views=min(2, nv),
                unlab_metric=self.unlab_agop_metric,
                prefit_metric=prefit_metric,
                max_landmarks=max_landmarks,
                val_frac=val_frac,
                lams=lams,
                encode_batch=enc_b,
                chunk=head_chunk,
                aug_views=int(aug_views),
                clean_weight=float(clean_weight),
                aug_modality=self.modality,
                aug_pad=int(aug_pad),
                aug_cutout=int(aug_cutout),
                aug_jitter=float(aug_jitter),
            )
        self.head = head
        return info

    @torch.no_grad()
    def predict_logits(
        self,
        X: torch.Tensor,
        n_views: int | None = None,
        batch_size: int = 256,
        is_features: bool = False,
    ) -> torch.Tensor:
        del is_features  # backwards-compatible signature for caller compatibility
        if self.head is None:
            raise RuntimeError("Call fit_classifier() before predict_logits().")
        nv = (self.head.fitted_n_views if n_views is None else int(n_views)) if self.modality == "vision_2d" else 1
        high_res = self.modality == "vision_2d" and self.input_size >= 112
        enc_b = min(int(batch_size), 48) if high_res else int(batch_size)
        head_chunk = 512 if high_res else (1024 if nv > 2 else 2048)
        if nv <= 2:
            st = self.encode_stages(X, batch_size=enc_b, with_flip=(nv >= 2))
            return self.head.predict_logits(st["orig"], Z_flip=st.get("flip"), chunk=head_chunk)
        return self.head.predict_from_encoder(self, X, n_views=nv, encode_batch=enc_b, chunk=head_chunk)

    @torch.no_grad()
    def predict_logits_tta6(
        self,
        X: torch.Tensor,
        batch_size: int = 256,
        pad: int = 2,
    ) -> torch.Tensor:
        """GPU-streamed 6-view deterministic TTA (orig, flip, +4 reflect-padded crops; 0.25/0.25/0.125x4)."""
        if self.head is None:
            raise RuntimeError("Call fit_classifier() before predict_logits_tta6().")
        if self.modality != "vision_2d":
            return self.predict_logits(X, n_views=1, batch_size=batch_size)
        assert self.head.landmarks_views is not None and self.head.alpha is not None
        N = int(X.shape[0])
        H, W = int(X.shape[2]), int(X.shape[3])
        p = max(1, int(pad))
        sh = max(1, p // 2)
        high_res = self.input_size >= 112
        enc_b = min(int(batch_size), 48) if high_res else int(batch_size)
        out = torch.empty((N, self.head.num_classes), dtype=torch.float32, device="cpu")
        ym = 0.0 if self.head.y_mean is None else self.head.y_mean
        weights = (0.25, 0.25, 0.125, 0.125, 0.125, 0.125)

        for s in range(0, N, enc_b):
            e = min(N, s + enc_b)
            xb = self._prepare_inputs(X[s:e])
            xb_pad = F.pad(xb, (p, p, p, p), mode="reflect")
            views_gpu = (
                xb,
                torch.flip(xb, dims=[3]),
                xb_pad[:, :, p - sh : p - sh + H, p - sh : p - sh + W],
                xb_pad[:, :, p + sh : p + sh + H, p + sh : p + sh + W],
                torch.flip(xb_pad[:, :, p - sh : p - sh + H, p + sh : p + sh + W], dims=[3]),
                torch.flip(xb_pad[:, :, p + sh : p + sh + H, p - sh : p - sh + W], dims=[3]),
            )
            B_cur = e - s
            if (B_cur * H * W * 6) <= (256 * 64 * 64):
                x6 = torch.cat(views_gpu, dim=0)
                st6 = self._forward_raw_stages(x6)
                for br in self.residual_branches:
                    st6.extend(br._forward_raw_stages(x6))
                wv6 = self.head._warp_views([st6])
                Kb6 = self.head._combined_kernel_block(wv6, self.head.landmarks_views)
                lg6 = (Kb6 @ self.head.alpha + ym).view(6, B_cur, self.head.num_classes)
                w_t = torch.tensor(weights, device=lg6.device, dtype=lg6.dtype).view(6, 1, 1)
                out[s:e] = (lg6 * w_t).sum(dim=0).cpu()
                del x6, st6, wv6, Kb6, lg6
            else:
                acc_b: torch.Tensor | None = None
                for ci, xv in enumerate(views_gpu):
                    st_v = self._forward_raw_stages(xv)
                    for br in self.residual_branches:
                        st_v.extend(br._forward_raw_stages(xv))
                    wv = self.head._warp_views([st_v])
                    Kb = self.head._combined_kernel_block(wv, self.head.landmarks_views)
                    lb = Kb @ self.head.alpha + ym
                    acc_b = (weights[ci] * lb) if acc_b is None else (acc_b + weights[ci] * lb)
                    del st_v, wv, Kb, lb
                assert acc_b is not None
                out[s:e] = acc_b.cpu()
                del acc_b
            del xb, xb_pad, views_gpu
        return out

    @torch.no_grad()
    def fit_classifier_from_stream(
        self,
        stream_iter_fn: Any,
        cal_X: torch.Tensor,
        cal_y: torch.Tensor,
        num_classes: int,
        val_X: torch.Tensor | None = None,
        val_y: torch.Tensor | None = None,
        metric_mode: str = "supervised_agop",
        with_flip: bool = True,
        landmark_views: int = 2,
        max_landmarks: int = 12288,
        beta_grid: tuple[float, ...] = (0.0, 4.0, 12.0, 24.0, 48.0),
        agop_rank: int = 320,
        agop_max_landmarks: int = 3072,
        gamma: float = 0.6,
        alpha_lap: float = 0.55,
        lams: tuple[float, ...] = (0.002, 0.01, 0.05, 0.25, 1.0, 4.0),
        batch_size: int = 128,
        chunk: int = 1024,
        max_stream_samples: int | None = None,
        log_every: int = 100_000,
        auto_stage_weights_pow: float = 0.0,
        prefetch: bool = True,
    ) -> dict[str, Any]:
        """Single-pass O(N * M) streaming Nystrom Multi-Kernel classifier training for 1M+ datasets (ImageNet-1K)."""
        self.num_classes = int(num_classes)
        head = MarulhoMultiKernelHead(
            gamma=gamma,
            alpha_lap=alpha_lap,
            stage_weights=self.effective_stage_weights(),
            metric_mode=metric_mode,
            agop_rank=agop_rank,
            agop_max_landmarks=int(agop_max_landmarks),
            agop_rounds=1,
            beta_grid=beta_grid,
            auto_stage_weights_pow=auto_stage_weights_pow,
            device=self.device,
            seed=self.seed + 31,
        )
        info = head.fit_from_stream(
            self,
            stream_iter_fn=stream_iter_fn,
            cal_X=cal_X,
            cal_y=cal_y,
            num_classes=self.num_classes,
            val_X=val_X,
            val_y=val_y,
            with_flip=with_flip,
            landmark_views=landmark_views,
            max_landmarks=max_landmarks,
            lams=lams,
            encode_batch=batch_size,
            chunk=chunk,
            max_stream_samples=max_stream_samples,
            log_every=log_every,
            prefetch=prefetch,
        )
        self.head = head
        return info

    @torch.no_grad()
    def eval_stream_topk(
        self,
        stream_iter: Any,
        with_flip: bool = True,
        topk: tuple[int, ...] = (1, 5),
        max_samples: int | None = None,
        return_logits: bool = False,
        prefetch: bool = True,
    ) -> dict[str, Any]:
        """Evaluate Top-1 / Top-5 accuracy over an arbitrary streaming `(X_batch, y_batch)` iterator."""
        if self.head is None or self.head.landmarks_views is None or self.head.alpha is None:
            raise RuntimeError("Call fit_classifier() or fit_classifier_from_stream() before eval_stream_topk().")
        t0 = time.perf_counter()
        use_flip = bool(with_flip) and (self.modality == "vision_2d")
        max_k = max(int(k) for k in topk)
        correct_k = {int(k): 0 for k in topk}
        n_seen = 0
        logit_chunks: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []
        ym = 0.0 if self.head.y_mean is None else self.head.y_mean
        for X_b, y_b in AsyncBatchPrefetcher(stream_iter, self.device, prefetch_batches=2, enabled=prefetch):
            if max_samples is not None and n_seen >= int(max_samples):
                break
            if max_samples is not None and (n_seen + int(X_b.shape[0])) > int(max_samples):
                keep = int(max_samples) - n_seen
                X_b = X_b[:keep]
                y_b = y_b[:keep]
            nb = int(X_b.shape[0])
            if nb == 0:
                continue
            enc = self.encode_stages_gpu(X_b, with_flip=use_flip)
            raw_v = [enc["orig"]]
            if use_flip and "flip" in enc:
                raw_v.append(enc["flip"])
            wv = self.head._warp_views(raw_v)
            Kb = self.head._combined_kernel_block(wv, self.head.landmarks_views)
            logits_gpu = Kb @ self.head.alpha + ym
            if return_logits:
                logit_chunks.append(logits_gpu.detach().cpu().half())
                target_chunks.append(y_b.detach().cpu().long())
            y_dev = y_b.to(logits_gpu.device, dtype=torch.long)
            k_eff = min(max_k, int(logits_gpu.shape[1]))
            top_idx = logits_gpu.topk(k_eff, dim=1).indices
            matches = top_idx.eq(y_dev.unsqueeze(1))
            for k in topk:
                correct_k[int(k)] += int(matches[:, : min(int(k), k_eff)].any(dim=1).sum().item())
            n_seen += nb
            del enc, raw_v, wv, Kb, logits_gpu, top_idx
        dt = max(1e-6, time.perf_counter() - t0)
        res: dict[str, Any] = {
            "n_samples": int(n_seen),
            "eval_seconds": round(dt, 2),
            "img_per_sec": round(n_seen / dt, 1),
        }
        for k in topk:
            res[f"top{int(k)}"] = round(float(correct_k[int(k)]) / float(max(1, n_seen)), 4)
        if return_logits and logit_chunks:
            res["logits"] = torch.cat(logit_chunks, dim=0)
            res["targets"] = torch.cat(target_chunks, dim=0)
        return res

    @torch.no_grad()
    def evolve_on_task(
        self,
        X_task: torch.Tensor,
        head: MarulhoMultiKernelHead | None = None,
        memory: Any | None = None,
        primal_ridge: RidgeAssociator | None = None,
        n_update_samples: int = 1024,
        blend: float = 0.35,
        batch_size: int = 256,
        procrustes_rank: int | None = 256,
    ) -> dict[str, Any]:
        """Path A: Evolve inner backbone stages continually and apply Subspace Orthogonal Procrustes.

        Aligns any attached `MarulhoMultiKernelHead` (landmarks + AGOP metric) and `SparseRoutedMemory`
        into the newly evolved basis B_{t+1} without touching Task 0..t raw data and zero backprop.
        """
        t0 = time.perf_counter()
        if self.anchor_buffer is None:
            self._update_anchor_buffer(X_task)
        assert self.anchor_buffer is not None

        Z_old_st = self.encode_stages(self.anchor_buffer, batch_size=batch_size, with_flip=False)["orig"]
        Z_old = [t.to(self.device, dtype=torch.float32) for t in Z_old_st]
        H_old = (
            self.encode_hub(self.anchor_buffer, batch_size=batch_size).to(self.device)
            if self.hub_proj is not None
            else None
        )

        # Sample task subset and propagate through stages, evolving each stage cleanly
        N_tot = int(X_task.shape[0])
        n_sub = min(int(n_update_samples), N_tot)
        g = torch.Generator(device="cpu").manual_seed(self.seed + 307 + self.anchor_total_seen)
        idx = torch.randperm(N_tot, generator=g)[:n_sub]
        X_sub = self._sanitize_cpu_inputs(X_task[idx])

        s0_l, sk1_l, sk2_l = [], [], []
        for s in range(0, n_sub, int(batch_size)):
            e = min(n_sub, s + int(batch_size))
            s0, sk1, sk2, _ = self._stem(self._prepare_inputs(X_sub[s:e]))
            s0_l.append(s0.cpu())
            sk1_l.append(sk1.cpu())
            if self._is_2d:
                sk2_l.append(sk2.cpu())
        f_cur = torch.cat(s0_l, dim=0)
        sk1_cpu = torch.cat(sk1_l, dim=0)
        sk2_cpu = torch.cat(sk2_l, dim=0) if self._is_2d else None
        del s0_l, sk1_l, sk2_l

        skips: list[torch.Tensor | None] = (
            [sk1_cpu, sk2_cpu, None] if self._is_2d else [sk1_cpu, None]
        )
        for si, stg in enumerate(self.stages):
            stg.update_continual(f_cur, blend=blend, batch_size=batch_size)
            if si + 1 < len(self.stages):
                next_parts = []
                sk = skips[si]
                for s in range(0, n_sub, int(batch_size)):
                    e = min(n_sub, s + int(batch_size))
                    fb, _ = stg.forward(f_cur[s:e].to(self.device))
                    if sk is not None:
                        fb = torch.cat([fb, sk[s:e].to(self.device)], dim=1)
                    next_parts.append(fb.cpu())
                f_cur = torch.cat(next_parts, dim=0)
                del next_parts
        del f_cur, sk1_cpu, sk2_cpu

        Z_new_st = self.encode_stages(self.anchor_buffer, batch_size=batch_size, with_flip=False)["orig"]
        Z_new = [t.to(self.device, dtype=torch.float32) for t in Z_new_st]
        rot_stages = [
            subspace_orthogonal_procrustes(Z_old[s], Z_new[s], max_rank=procrustes_rank)
            for s in range(len(Z_old))
        ]

        active_head = head if head is not None else self.head
        if active_head is not None and hasattr(active_head, "rotate_landmarks_orthogonal"):
            active_head.rotate_landmarks_orthogonal(rot_stages)

        hub_cos_before = 1.0
        hub_cos_after = 1.0
        if H_old is not None and self.hub_proj is not None:
            H_new = self.encode_hub(self.anchor_buffer, batch_size=batch_size).to(self.device)
            rot_hub = subspace_orthogonal_procrustes(H_old, H_new, max_rank=procrustes_rank)
            hub_cos_before = float(rot_hub["cos_before"])
            hub_cos_after = float(rot_hub["cos_after"])
            if memory is not None and hasattr(memory, "apply_orthogonal_rotation"):
                memory.apply_orthogonal_rotation(rot_hub)
            if primal_ridge is not None:
                rotate_ridge_orthogonal(primal_ridge, rot_hub)

        self._update_anchor_buffer(X_sub)
        return {
            "rot_stages": len(rot_stages),
            "stage_cos_before": [round(float(r["cos_before"]), 5) for r in rot_stages],
            "stage_cos_after": [round(float(r["cos_after"]), 5) for r in rot_stages],
            "hub_cos_before": round(hub_cos_before, 5),
            "hub_cos_after": round(hub_cos_after, 5),
            "evolve_seconds": round(time.perf_counter() - t0, 3),
        }

    @torch.no_grad()
    def evolve_progressive(
        self,
        X_task: torch.Tensor,
        memory: Any | None = None,
        primal_ridge: RidgeAssociator | None = None,
        n_fit_samples: int = 1536,
        branch_weight: float = 0.70,
        width_scale: float = 0.50,
        batch_size: int = 256,
        procrustes_rank: int | None = 256,
    ) -> dict[str, Any]:
        """Path A Progressive Evolution: add a compact residual branch on `X_task` & Procrustes-align Hub."""
        t0 = time.perf_counter()
        if self.anchor_buffer is None:
            self._update_anchor_buffer(X_task)
        assert self.anchor_buffer is not None
        fixed_hub_dim = self.feat_dim

        H_old = (
            self.encode_hub(self.anchor_buffer, batch_size=batch_size).to(self.device)
            if self.hub_proj is not None
            else None
        )

        # Build compact residual child backbone (full V1 + Stages 1..K for novel domain statistics)
        br = MarulhoMachine(
            modality=self.modality,
            input_size=self.input_size,
            in_channels=self.in_channels,
            v1_stride=self.v1_stride,
            v1_patch_sizes=self.v1_patch_sizes,
            stage_mode="zca_smeans",
            k_v1_fine=max(8, int(round(float(width_scale) * self.k_v1_fine))),
            k_v1_mid=max(8, int(round(float(width_scale) * self.k_v1_mid))),
            stage_c_pca=tuple(max(6, int(round(float(width_scale) * c))) for c in self.stage_c_pca),
            stage_filters=tuple(max(8, int(round(float(width_scale) * f))) for f in self.stage_filters),
            stage_weights=self.stage_weights,
            cov_dim=max(0, int(round(float(width_scale) * self.cov_dim))) if self.cov_dim > 0 else 0,
            agop_rank=self.agop_rank,
            agop_blend=self.agop_blend,
            hub_dim=self.hub_dim,
            anchor_size=64,
            flip_invariant=self.flip_invariant,
            device=self.device,
            seed=self.seed + 1000 * (len(self.residual_branches) + 1),
        )
        br.fit_unsupervised(X_task, n_fit_images=min(int(n_fit_samples), int(X_task.shape[0])), batch_size=batch_size)
        self.residual_branches.append(br)
        self.branch_weights.append(float(branch_weight))

        # Re-fit Hub projector across prior anchor buffer + fresh task subset keeping feat_dim fixed
        N_tot = int(X_task.shape[0])
        n_sub = min(int(n_fit_samples), N_tot)
        g = torch.Generator(device="cpu").manual_seed(self.seed + 733 + len(self.residual_branches))
        X_sub = self._sanitize_cpu_inputs(X_task[torch.randperm(N_tot, generator=g)[:n_sub]])
        anc_mix = torch.cat([self.anchor_buffer, X_sub[: min(256, int(X_sub.shape[0]))]], dim=0)
        self._fit_hub_projector(anc_mix, batch_size=batch_size, fixed_dim=(fixed_hub_dim if fixed_hub_dim > 0 else None))

        hub_cos_before = 1.0
        hub_cos_after = 1.0
        rot_hub: dict[str, Any] | None = None
        if H_old is not None and self.hub_proj is not None:
            H_new = self.encode_hub(self.anchor_buffer, batch_size=batch_size).to(self.device)
            rot_hub = subspace_orthogonal_procrustes(H_old, H_new, max_rank=procrustes_rank)
            hub_cos_before = float(rot_hub["cos_before"])
            hub_cos_after = float(rot_hub["cos_after"])
            if memory is not None and hasattr(memory, "apply_orthogonal_rotation"):
                memory.apply_orthogonal_rotation(rot_hub)
            if primal_ridge is not None:
                rotate_ridge_orthogonal(primal_ridge, rot_hub)

        self._update_anchor_buffer(X_sub)
        return {
            "n_branches": len(self.residual_branches),
            "n_stage_outputs": self.n_stage_outputs,
            "hub_cos_before": round(hub_cos_before, 5),
            "hub_cos_after": round(hub_cos_after, 5),
            "rot_hub": rot_hub,
            "evolve_seconds": round(time.perf_counter() - t0, 3),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "input_size": self.input_size,
            "in_channels": self.in_channels,
            "v1_stride": self.v1_stride,
            "v1_patch_sizes": list(self.v1_patch_sizes),
            "stage_mode": self.stage_mode,
            "k_v1_fine": self.k_v1_fine,
            "k_v1_mid": self.k_v1_mid,
            "stage_c_pca": list(self.stage_c_pca),
            "stage_filters": list(self.stage_filters),
            "stage_weights": list(self.stage_weights),
            "cov_dim": self.cov_dim,
            "agop_rank": self.agop_rank,
            "agop_blend": self.agop_blend,
            "hub_dim": self.hub_dim,
            "anchor_size": self.anchor_size,
            "flip_invariant": self.flip_invariant,
            "split_cov_stage": self.split_cov_stage,
            "rich_pyramid": self.rich_pyramid,
            "use_soft_zca": self.use_soft_zca,
            "soft_zca_power": self.soft_zca_power,
            "soft_zca_eps": self.soft_zca_eps,
            "soft_zca_rank": self.soft_zca_rank,
            "seed": self.seed,
            "feat_dim": self.feat_dim,
            "num_classes": self.num_classes,
            "anchor_total_seen": self.anchor_total_seen,
            "fit_stats": dict(self.fit_stats),
            "bank_fine": self.bank_fine.state_dict(),
            "bank_mid": self.bank_mid.state_dict(),
            "stages": [stg.state_dict() for stg in self.stages],
            "hub_mu": None if self.hub_mu is None else self.hub_mu.detach().cpu().clone(),
            "hub_proj": None if self.hub_proj is None else self.hub_proj.detach().cpu().clone(),
            "anchor_buffer": None if self.anchor_buffer is None else self.anchor_buffer.detach().cpu().clone(),
            "unlab_agop_metric": None if self.unlab_agop_metric is None else self.unlab_agop_metric.state_dict(),
            "soft_zca": None if self.soft_zca is None else self.soft_zca.state_dict(),
            "head": None if self.head is None else self.head.state_dict(),
            "residual_branches": [br.state_dict() for br in self.residual_branches],
            "branch_weights": list(self.branch_weights),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.feat_dim = int(st.get("feat_dim", 0))
        self.num_classes = int(st.get("num_classes", 0))
        self.anchor_total_seen = int(st.get("anchor_total_seen", 0))
        self.fit_stats = dict(st.get("fit_stats", {}))
        self.stage_mode = str(st.get("stage_mode", self.stage_mode))
        self.v1_stride = int(st.get("v1_stride", self.v1_stride))
        self.bank_fine.load_state_dict(st["bank_fine"])
        self.bank_mid.load_state_dict(st["bank_mid"])
        for stg, sst in zip(self.stages, st["stages"]):
            stg.load_state_dict(sst)
        hm = st.get("hub_mu")
        hp = st.get("hub_proj")
        ab = st.get("anchor_buffer")
        self.hub_mu = None if hm is None else hm.to(self.device).clone()
        self.hub_proj = None if hp is None else hp.to(self.device).clone()
        self.anchor_buffer = None if ab is None else ab.detach().cpu().clone()
        um = st.get("unlab_agop_metric")
        if um is not None:
            m = PerStageAGOPMetric(device=self.device, seed=self.seed + 611)
            m.load_state_dict(um)
            self.unlab_agop_metric = m
        else:
            self.unlab_agop_metric = None
        sz = st.get("soft_zca")
        if sz is not None:
            s_obj = StageSoftZCA(device=self.device, seed=self.seed + 829)
            s_obj.load_state_dict(sz)
            self.soft_zca = s_obj
        else:
            self.soft_zca = None
        hd = st.get("head")
        if hd is not None:
            h = MarulhoMultiKernelHead(device=self.device, seed=self.seed + 31)
            h.load_state_dict(hd)
            self.head = h
        else:
            self.head = None
        self.residual_branches = [
            self._from_state_dict(br_st, device=self.device)
            for br_st in st.get("residual_branches", [])
        ]
        self.branch_weights = [float(w) for w in st.get("branch_weights", [])]

    @classmethod
    def _from_state_dict(cls, st: dict[str, Any], device: str | torch.device = "cuda") -> "MarulhoMachine":
        obj = cls(
            modality=str(st["modality"]),
            input_size=int(st["input_size"]),
            in_channels=int(st["in_channels"]),
            v1_stride=int(st["v1_stride"]),
            v1_patch_sizes=tuple(int(x) for x in st["v1_patch_sizes"]) if "v1_patch_sizes" in st else None,
            stage_mode=str(st["stage_mode"]),
            k_v1_fine=int(st["k_v1_fine"]),
            k_v1_mid=int(st["k_v1_mid"]),
            stage_c_pca=tuple(int(x) for x in st["stage_c_pca"]),
            stage_filters=tuple(int(x) for x in st["stage_filters"]),
            stage_weights=tuple(float(x) for x in st["stage_weights"]),
            cov_dim=int(st["cov_dim"]),
            agop_rank=int(st["agop_rank"]),
            agop_blend=float(st.get("agop_blend", 0.35)),
            hub_dim=int(st["hub_dim"]),
            anchor_size=int(st["anchor_size"]),
            flip_invariant=bool(st["flip_invariant"]),
            split_cov_stage=bool(st.get("split_cov_stage", False)),
            rich_pyramid=bool(st.get("rich_pyramid", False)),
            use_soft_zca=bool(st.get("use_soft_zca", False)),
            soft_zca_power=float(st.get("soft_zca_power", 0.25)),
            soft_zca_eps=float(st.get("soft_zca_eps", 0.05)),
            soft_zca_rank=int(st.get("soft_zca_rank", 512)),
            device=device,
            seed=int(st["seed"]),
        )
        obj.load_state_dict(st)
        return obj

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cuda") -> "MarulhoMachine":
        st = torch.load(path, map_location="cpu", weights_only=True)
        return cls._from_state_dict(st, device=device)
