"""Unified 1D/2D closed-form spectral convolutional stage (`MarulhoStage`).

Combines channel projection (unsupervised PCA, discriminative HybridDiscCh SVD, or
patch-level AGOP), zero-unfold LCN + polarity-split CReLU, multi-scale spatial/temporal
pyramid pooling, and Hellinger signed-sqrt channel covariance pooling.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from marulho.agop import AGOPOperator
from marulho.kernels import fused_channel_moments, fused_lcn_crelu, fused_row_l2_normalize
from marulho.stems import contrast_norm, fit_spherical_smeans, resolve_device



def _hellinger_triu_cov(
    feat_map: torch.Tensor,
    cov_mu: torch.Tensor,
    cov_proj: torch.Tensor,
    tri_r: torch.Tensor,
    tri_c: torch.Tensor,
) -> torch.Tensor:
    """Compute Hellinger signed-sqrt normalized upper-triangular channel covariance of [B, C, H, W] via zero-copy 1x1 conv."""
    B, C_in, H, W = feat_map.shape
    d_cov = int(cov_proj.shape[1])
    w1 = cov_proj.float().T.reshape(d_cov, C_in, 1, 1)
    b1 = -(cov_mu.float().reshape(-1) @ cov_proj.float())
    if feat_map.is_cuda:
        proj = F.conv2d(feat_map.half(), w1.half(), bias=b1.half()).flatten(2).float()  # [B, d_cov, HW]
    else:
        proj = F.conv2d(feat_map.float(), w1, bias=b1).flatten(2)  # [B, d_cov, HW]
    hw = max(1, H * W)
    cov = torch.bmm(proj, proj.transpose(1, 2)) / float(hw)
    tri = cov[:, tri_r, tri_c]
    return fused_row_l2_normalize(torch.sign(tri) * torch.sqrt(tri.abs() + 1e-8))


def _apply_superpatch_1d(
    m_dev: torch.Tensor,
    ch_mu: torch.Tensor,
    ch_pca: torch.Tensor,
    w_eff: torch.Tensor,
    b_eff: torch.Tensor,
    super_ks: int,
    alpha: float,
) -> torch.Tensor:
    """Zero-unfold fused F.conv1d LCN + CReLU: `[B, C, L] -> [B, 2*K, oL]`."""
    proj = torch.matmul(m_dev.permute(0, 2, 1) - ch_mu.float(), ch_pca.float()).permute(0, 2, 1).contiguous()
    if int(proj.shape[2]) < super_ks:
        proj = F.interpolate(proj, size=super_ks, mode="linear", align_corners=False)
    C_p = int(proj.shape[1])
    K = int(w_eff.shape[0])
    w3 = w_eff.float().reshape(K, C_p, super_ks)
    w_sum = w3.sum(dim=(1, 2)).contiguous()
    pm, p2m = fused_channel_moments(proj)
    mu = F.avg_pool1d(pm, kernel_size=super_ks, stride=1)
    var = (F.avg_pool1d(p2m, kernel_size=super_ks, stride=1) - mu * mu).clamp(min=0.0)
    inv_std = (var + 0.01).rsqrt()
    conv_out = F.conv1d(proj, w3, stride=1)
    return fused_lcn_crelu(conv_out, mu, inv_std, w_sum, b_eff.float(), alpha)


def _hellinger_triu_cov_1d(
    feat_map: torch.Tensor,
    cov_mu: torch.Tensor,
    cov_proj: torch.Tensor,
    tri_r: torch.Tensor,
    tri_c: torch.Tensor,
) -> torch.Tensor:
    B, _, L = feat_map.shape
    proj = torch.matmul(feat_map.permute(0, 2, 1) - cov_mu, cov_proj)
    cov = torch.bmm(proj.transpose(1, 2), proj) / float(max(1, L))
    tri = cov[:, tri_r, tri_c]
    return fused_row_l2_normalize(torch.sign(tri) * torch.sqrt(tri.abs() + 1e-8))


class MarulhoStage:
    """Unified zero-unfold LCN + Patch-ZCA + optional inner AGOP + spherical s-means++ stage (2D or 1D)."""

    def __init__(
        self,
        in_channels: int,
        c_pca: int = 40,
        n_filters: int = 144,
        out_grid: int = 12,
        spatial_dims: int = 2,
        stage_mode: str = "zca_smeans",
        alpha: float = 0.25,
        zca_eps: float = 0.1,
        cov_dim: int = 32,
        pyramid_grids: tuple[int, ...] = (3,),
        agop_rank: int = 48,
        agop_blend: float = 0.35,
        proto_patches: int = 48000,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        if spatial_dims not in (1, 2):
            raise ValueError(f"Unsupported spatial_dims: {spatial_dims!r}")
        if stage_mode not in ("zca_smeans", "prototype_agop", "local_sup_agop", "conv_agop"):
            raise ValueError(f"Unsupported stage_mode: {stage_mode!r}")

        self.in_channels = int(in_channels)
        self.c_pca = int(c_pca)
        self.n_filters = int(n_filters)
        self.out_grid = int(out_grid)
        self.spatial_dims = int(spatial_dims)
        self.super_ks = 2 if self.spatial_dims == 2 else 3
        self.stage_mode = str(stage_mode)
        self.alpha = float(alpha)
        self.zca_eps = float(zca_eps)
        self.cov_dim = int(cov_dim)
        self.pyramid_grids = tuple(int(g) for g in pyramid_grids)
        self.agop_rank = int(agop_rank)
        self.agop_blend = float(agop_blend)
        self.proto_patches = int(proto_patches)
        self.seed = int(seed)
        self.device = resolve_device(device)

        self.q_c: int = 0
        self.ch_n: float = 0.0
        self.ch_sum: torch.Tensor | None = None
        self.ch_xtx: torch.Tensor | None = None
        self.pat_n: float = 0.0
        self.pat_sum: torch.Tensor | None = None
        self.pat_xtx: torch.Tensor | None = None

        self.ch_mu: torch.Tensor | None = None
        self.ch_pca: torch.Tensor | None = None
        self.mu_p: torch.Tensor | None = None
        self.W_zca: torch.Tensor | None = None
        self.W_total: torch.Tensor | None = None
        self.D: torch.Tensor | None = None
        self.w_eff: torch.Tensor | None = None
        self.b_eff: torch.Tensor | None = None

        self.cov_mu: torch.Tensor | None = None
        self.cov_proj: torch.Tensor | None = None
        self._tri_r: torch.Tensor | None = None
        self._tri_c: torch.Tensor | None = None
        self.stage_stats: dict[str, float] = {}
        self.out_dim: int = 0

    def _project_channels_cpu(self, F_src: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        assert self.ch_mu is not None and self.ch_pca is not None
        chunks = []
        N = int(F_src.shape[0])
        for s in range(0, N, int(batch_size)):
            e = min(N, s + int(batch_size))
            mb = F_src[s:e].to(self.device, dtype=torch.float32)
            if self.spatial_dims == 2:
                proj = torch.matmul(mb.permute(0, 2, 3, 1) - self.ch_mu, self.ch_pca).permute(0, 3, 1, 2)
            else:
                proj = torch.matmul(mb.permute(0, 2, 1) - self.ch_mu, self.ch_pca).permute(0, 2, 1)
            chunks.append(proj.cpu())
        out = torch.cat(chunks, dim=0)
        if self.spatial_dims == 2:
            if int(out.shape[2]) < 2 or int(out.shape[3]) < 2:
                out = F.interpolate(out, size=(max(2, int(out.shape[2])), max(2, int(out.shape[3]))), mode="bilinear", align_corners=False)
        else:
            if int(out.shape[2]) < self.super_ks:
                out = F.interpolate(out, size=self.super_ks, mode="linear", align_corners=False)
        return out

    def _extract_patches(
        self,
        Fp_cpu: torch.Tensor,
        batch_size: int,
        max_patches: int,
        gen: torch.Generator,
        return_img_ids: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        N = int(Fp_cpu.shape[0])
        q_c = int(Fp_cpu.shape[1])
        ks = self.super_ks
        d_x = q_c * (ks * ks if self.spatial_dims == 2 else ks)
        sp_list = []
        id_list = []
        for s in range(0, N, int(batch_size)):
            e = min(N, s + int(batch_size))
            mb = Fp_cpu[s:e].to(self.device)
            if self.spatial_dims == 2:
                sp = F.unfold(mb, kernel_size=ks, stride=1).transpose(1, 2)  # [B, L, d_x]
            else:
                sp = F.unfold(mb.unsqueeze(-1), kernel_size=(ks, 1), stride=(1, 1)).transpose(1, 2)  # [B, L, d_x]
            n_loc = int(sp.shape[1])
            sp_list.append(sp.reshape(-1, d_x).cpu())
            if return_img_ids:
                ids = torch.arange(s, e, dtype=torch.long)[:, None].expand(e - s, n_loc).reshape(-1)
                id_list.append(ids)
        P_all = torch.cat(sp_list, dim=0)
        del sp_list
        ids_all = torch.cat(id_list, dim=0) if return_img_ids else None
        if return_img_ids:
            del id_list
        n_tot = int(P_all.shape[0])
        if n_tot > max_patches:
            pi = torch.randperm(n_tot, generator=gen)[:max_patches]
            P_out = P_all[pi].to(self.device, dtype=torch.float32)
            ids_out = None if ids_all is None else ids_all[pi].to(self.device)
        else:
            P_out = P_all.to(self.device, dtype=torch.float32)
            ids_out = None if ids_all is None else ids_all.to(self.device)
        del P_all, ids_all
        return P_out, ids_out

    def _fit_cov_stats(self, F_sub: torch.Tensor, batch_size: int, gen: torch.Generator) -> None:
        if self.cov_dim <= 0:
            self.cov_mu = None
            self.cov_proj = None
            self._tri_r = None
            self._tri_c = None
            return
        N_sub = int(F_sub.shape[0])
        act_list = []
        for s in range(0, min(N_sub, 1024), int(batch_size)):
            e = min(min(N_sub, 1024), s + int(batch_size))
            act_list.append(self._conv_act(F_sub[s:e]).cpu())
        act_all = torch.cat(act_list, dim=0)
        del act_list
        n_act_ch = int(act_all.shape[1])
        flat_a = (
            act_all.permute(0, 2, 3, 1).reshape(-1, n_act_ch)
            if self.spatial_dims == 2
            else act_all.permute(0, 2, 1).reshape(-1, n_act_ch)
        )
        n_ac = min(20000, int(flat_a.shape[0]))
        ai = torch.randperm(int(flat_a.shape[0]), generator=gen)[:n_ac]
        Xa = flat_a[ai].to(self.device, dtype=torch.float64)
        mu_a = Xa.mean(dim=0, keepdim=True)
        Xaz = Xa - mu_a
        cov_a = (Xaz.T @ Xaz) / float(max(1, n_ac))
        cov_a = 0.5 * (cov_a + cov_a.T)
        _, ev_a = torch.linalg.eigh(cov_a)
        d_cov = min(self.cov_dim, n_act_ch)
        self.cov_mu = mu_a.squeeze(0).float().contiguous()
        self.cov_proj = ev_a[:, -d_cov:].flip(dims=[1]).float().contiguous()
        tri = torch.triu_indices(d_cov, d_cov, offset=0, device=self.device)
        self._tri_r = tri[0]
        self._tri_c = tri[1]
        del act_all, flat_a, Xa, Xaz, cov_a

    @torch.no_grad()
    def _conv_act(self, F_in: torch.Tensor) -> torch.Tensor:
        assert self.ch_mu is not None and self.ch_pca is not None and self.w_eff is not None and self.b_eff is not None
        x = F_in.to(self.device)
        if self.spatial_dims == 2:
            if int(x.shape[2]) < self.super_ks or int(x.shape[3]) < self.super_ks:
                x = F.interpolate(
                    x.float(),
                    size=(max(self.super_ks, int(x.shape[2])), max(self.super_ks, int(x.shape[3]))),
                    mode="bilinear",
                    align_corners=False,
                )
            use_fp16 = bool(x.is_cuda)
            key = (
                self.ch_mu.data_ptr(), self.ch_mu._version,
                self.ch_pca.data_ptr(), self.ch_pca._version,
                self.w_eff.data_ptr(), self.w_eff._version,
                self.b_eff.data_ptr(), self.b_eff._version,
                self.super_ks, x.device, use_fp16,
            )
            cache = getattr(self, "_stage_conv_cache", None)
            if cache is None or cache[0] != key:
                C_in, C_p = int(self.ch_pca.shape[0]), int(self.ch_pca.shape[1])
                ch_w1_f = self.ch_pca.to(x.device, dtype=torch.float32).T.reshape(C_p, C_in, 1, 1)
                ch_b1_f = -(self.ch_mu.to(x.device, dtype=torch.float32).reshape(-1) @ self.ch_pca.to(x.device, dtype=torch.float32))
                K = int(self.w_eff.shape[0])
                w4_f = self.w_eff.to(x.device, dtype=torch.float32).reshape(K, C_p, self.super_ks, self.super_ks)
                w_sum = w4_f.sum(dim=(1, 2, 3)).contiguous()
                b_f = self.b_eff.to(x.device, dtype=torch.float32).contiguous()
                if use_fp16:
                    cache = (key, ch_w1_f.half().contiguous(), ch_b1_f.half().contiguous(), w4_f.half().contiguous(), w_sum, b_f)
                else:
                    cache = (key, ch_w1_f.contiguous(), ch_b1_f.contiguous(), w4_f.contiguous(), w_sum, b_f)
                self._stage_conv_cache = cache
            _, ch_w1, ch_b1, w4_run, w_sum, b_f = cache
            if use_fp16:
                proj = F.conv2d(x.half(), ch_w1, bias=ch_b1)
            else:
                proj = F.conv2d(x.float(), ch_w1, bias=ch_b1)
            pm, p2m = fused_channel_moments(proj)
            mu = F.avg_pool2d(pm, kernel_size=self.super_ks, stride=1)
            var = (F.avg_pool2d(p2m, kernel_size=self.super_ks, stride=1) - mu * mu).clamp(min=0.0)
            inv_std = (var + 0.01).rsqrt()
            conv_out = F.conv2d(proj, w4_run, stride=1)
            del proj
            return fused_lcn_crelu(conv_out, mu, inv_std, w_sum, b_f, self.alpha)
        return _apply_superpatch_1d(
            x.float(), self.ch_mu.float(), self.ch_pca.float(), self.w_eff.float(), self.b_eff.float(), super_ks=self.super_ks, alpha=self.alpha
        )

    @torch.no_grad()
    def compute_cov(self, act_map: torch.Tensor) -> torch.Tensor | None:
        if self.cov_mu is None or self.cov_proj is None or self._tri_r is None or self._tri_c is None:
            return None
        if self.spatial_dims == 2:
            return _hellinger_triu_cov(act_map, self.cov_mu.float(), self.cov_proj.float(), self._tri_r.long(), self._tri_c.long())
        return _hellinger_triu_cov_1d(act_map, self.cov_mu.float(), self.cov_proj.float(), self._tri_r.long(), self._tri_c.long())

    def prune_for_inference(self) -> None:
        """Drop training-only Cov/ZCA matrices and compress static inference projections to fp16."""
        self.ch_sum = None
        self.ch_xtx = None
        self.pat_sum = None
        self.pat_xtx = None
        self.W_zca = None
        self.W_total = None
        self.D = None
        if self.ch_pca is not None:
            self.ch_pca = self.ch_pca.to(torch.float16)
        if self.w_eff is not None:
            self.w_eff = self.w_eff.to(torch.float16)
        if self.cov_proj is not None:
            self.cov_proj = self.cov_proj.to(torch.float16)
        if self._tri_r is not None:
            self._tri_r = self._tri_r.to(torch.int16)
        if self._tri_c is not None:
            self._tri_c = self._tri_c.to(torch.int16)

    @torch.no_grad()
    def _compute_conv_agop_channel_proj(
        self,
        F_sub: torch.Tensor,
        targets: torch.Tensor,
        cov_c: torch.Tensor,
        q_c: int,
        gen: torch.Generator,
        batch_size: int = 256,
    ) -> tuple[torch.Tensor, float]:
        """Exact Whole-Image Convolutional AGOP (Radhakrishnan Science 2024) channel subspace."""
        N = int(F_sub.shape[0])
        C_in = int(F_sub.shape[1])
        ns = min(N, 4096)
        idx = torch.randperm(N, generator=gen)[:ns] if ns < N else torch.arange(N)

        feats: list[torch.Tensor] = []
        g_tot = 1
        for s in range(0, ns, int(batch_size)):
            e = min(ns, s + int(batch_size))
            xb = F_sub[idx[s:e]].to(self.device, dtype=torch.float32)
            if self.spatial_dims == 2:
                g = min(4, int(xb.shape[2]), int(xb.shape[3]))
                g_tot = g * g
                p = F.adaptive_avg_pool2d(xb, (g, g)).flatten(1)
            else:
                g = min(6, int(xb.shape[2]))
                g_tot = g
                p = F.adaptive_avg_pool1d(xb, g).flatten(1)
            feats.append(fused_row_l2_normalize(p))

        X_ag = torch.cat(feats, dim=0)
        del feats
        D = int(X_ag.shape[1])
        Y_raw = targets[idx].to(self.device, dtype=torch.float32)
        Yc = Y_raw - Y_raw.mean(dim=0, keepdim=True)
        lam = 10.0
        if D <= ns:
            G = (X_ag.T @ X_ag).double()
            G = 0.5 * (G + G.T)
            G.diagonal().add_(lam)
            L_c, info = torch.linalg.cholesky_ex(G)
            rhs = (X_ag.T @ Yc).double()
            W_sol = (torch.cholesky_solve(rhs, L_c) if int(info.item()) == 0 else torch.linalg.solve(G, rhs)).float()
        else:
            K = (X_ag @ X_ag.T).double()
            K = 0.5 * (K + K.T)
            K.diagonal().add_(lam)
            L_c, info = torch.linalg.cholesky_ex(K)
            rhs = Yc.double()
            al = (torch.cholesky_solve(rhs, L_c) if int(info.item()) == 0 else torch.linalg.solve(K, rhs)).float()
            W_sol = X_ag.T @ al
        n_cls_eff = max(1, int(Y_raw.shape[1]))
        del X_ag, Y_raw, Yc

        W_sp = W_sol.reshape(C_in, -1).double()
        M_conv = (W_sp @ W_sp.T) / float(max(1, g_tot))
        M_conv = 0.5 * (M_conv + M_conv.T)
        ev_m, ec_m = torch.linalg.eigh(M_conv)
        ev_m = ev_m.clamp(min=0.0)
        ev_max = float(ev_m.max().item())
        if ev_max <= 1e-12:
            _, evc = torch.linalg.eigh(cov_c)
            return evc[:, -q_c:].flip(dims=[1]).float().contiguous(), 1.0

        ev_ratio = float((ev_max / float(ev_m.mean().clamp(min=1e-12).item())))
        gamma_ch = float(self.agop_blend) * min(1.0, float(ns) / float(20 * n_cls_eff))
        sc_m = 1.0 + gamma_ch * (ev_m / ev_max).pow(0.40)
        M_half = (ec_m @ torch.diag(sc_m) @ ec_m.T).double()
        cov_w = M_half @ cov_c.double() @ M_half
        cov_w = 0.5 * (cov_w + cov_w.T)
        _, evc_w = torch.linalg.eigh(cov_w)
        V_top = evc_w[:, -q_c:].flip(dims=[1]).float().contiguous()
        return V_top, ev_ratio

    @torch.no_grad()
    def fit(
        self,
        F_sub: torch.Tensor,
        batch_size: int = 256,
        targets: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Fit Channel PCA / Whole-Image Conv-AGOP + Patch-ZCA + spherical s-means++."""
        N_sub = int(F_sub.shape[0])
        C_in = int(F_sub.shape[1])
        self.in_channels = C_in
        g_cpu = torch.Generator(device="cpu").manual_seed(self.seed + 3)

        # 1. Exact fp64 Channel PCA sufficient statistics
        flat = (
            F_sub.permute(0, 2, 3, 1).reshape(-1, C_in)
            if self.spatial_dims == 2
            else F_sub.permute(0, 2, 1).reshape(-1, C_in)
        )
        n_pix = min(40000, int(flat.shape[0]))
        ci = torch.randperm(int(flat.shape[0]), generator=g_cpu)[:n_pix]
        Xc = flat[ci].to(self.device, dtype=torch.float64)
        self.ch_n = float(n_pix)
        self.ch_sum = Xc.sum(dim=0)
        self.ch_xtx = (Xc.T @ Xc).contiguous()
        mu_c = self.ch_sum / self.ch_n
        cov_c = self.ch_xtx / self.ch_n - mu_c.unsqueeze(1) @ mu_c.unsqueeze(0)
        cov_c = 0.5 * (cov_c + cov_c.T)
        self.q_c = min(self.c_pca, C_in, max(2, n_pix - 1))
        conv_agop_ev_ratio = 1.0
        if self.stage_mode == "conv_agop" and targets is not None:
            self.ch_pca, conv_agop_ev_ratio = self._compute_conv_agop_channel_proj(
                F_sub, targets, cov_c, self.q_c, gen=g_cpu, batch_size=batch_size
            )
        else:
            _, evc = torch.linalg.eigh(cov_c)
            self.ch_pca = evc[:, -self.q_c :].flip(dims=[1]).float().contiguous()
        self.ch_mu = mu_c.float().contiguous()
        del Xc, cov_c, flat

        # 2-5. Shared Patch-ZCA -> optional inner-stage AGOP -> s-means++ -> cov stats
        d_x, agop_ev_ratio = self._fit_patch_bank_and_cov(
            F_sub, batch_size=batch_size, gen=g_cpu, targets=targets, save_pat_stats=True
        )
        self.stage_stats = {
            "d_patch": float(d_x),
            "out_dim": float(self.out_dim),
            "agop_ev_ratio": float(agop_ev_ratio),
            "conv_agop_ev_ratio": float(conv_agop_ev_ratio),
        }
        return dict(self.stage_stats)

    @torch.no_grad()
    def _fit_patch_bank_and_cov(
        self,
        F_sub: torch.Tensor,
        batch_size: int,
        gen: torch.Generator,
        targets: torch.Tensor | None = None,
        save_pat_stats: bool = True,
    ) -> tuple[int, float]:
        """Shared Patch-ZCA -> optional inner-stage AGOP -> spherical s-means++ -> covariance stats."""
        Fp_cpu = self._project_channels_cpu(F_sub, batch_size=batch_size)
        want_ids = targets is not None and self.stage_mode in ("prototype_agop", "local_sup_agop")
        P, img_ids = self._extract_patches(
            Fp_cpu, batch_size=batch_size, max_patches=self.proto_patches, gen=gen, return_img_ids=want_ids
        )
        del Fp_cpu
        P_lcn = contrast_norm(P, eps_var=0.01)
        del P

        P64 = P_lcn.double()
        pat_n = float(int(P64.shape[0]))
        pat_sum = P64.sum(dim=0)
        pat_xtx = (P64.T @ P64).contiguous()
        if save_pat_stats:
            self.pat_n = pat_n
            self.pat_sum = pat_sum
            self.pat_xtx = pat_xtx
        mu_p = (pat_sum / pat_n).unsqueeze(0)
        cov_p = pat_xtx / pat_n - mu_p.T @ mu_p
        cov_p = 0.5 * (cov_p + cov_p.T)
        ev_p, ec_p = torch.linalg.eigh(cov_p)
        W_zca = (ec_p @ torch.diag((ev_p.clamp(min=0.0) + self.zca_eps).rsqrt()) @ ec_p.T).float()
        self.mu_p = mu_p.float().contiguous()
        self.W_zca = W_zca.contiguous()
        del P64, pat_sum, pat_xtx

        Pw = (P_lcn - self.mu_p) @ W_zca
        del P_lcn

        agop_ev_ratio = 1.0
        d_x = int(Pw.shape[1])
        W_total = W_zca
        if want_ids and targets is not None and img_ids is not None and float(self.agop_blend) > 1e-6:
            n_ag = min(4096, int(Pw.shape[0]))
            ag_idx = torch.randperm(int(Pw.shape[0]), generator=gen)[:n_ag].to(self.device)
            X_ag = fused_row_l2_normalize(Pw[ag_idx])
            Y_raw = targets.to(self.device, dtype=torch.float32)[img_ids[ag_idx]]
            Y_ag = Y_raw - Y_raw.mean(dim=0, keepdim=True)
            op = AGOPOperator(
                d_in=d_x,
                rank=min(self.agop_rank, d_x),
                exact_threshold=256,
                kernel="laplace",
                reg=0.15,
                n_iters=2,
                max_landmarks=min(1024, n_ag),
                agop_max_samples=min(1024, n_ag),
                agop_max_outputs=min(64, int(Y_ag.shape[1])),
                power=0.50,
                device=self.device,
                seed=self.seed + 23,
            )
            op.fit(X_ag, Y_ag, reset_metric=True)
            if op.U is not None and op.evals is not None and float(op.evals.max().item()) > 1e-12:
                ev_n = (op.evals.clamp(min=0.0) / op.evals.max()).pow(0.5)
                agop_ev_ratio = float((op.evals.max() / op.evals.mean().clamp(min=1e-8)).item())
                U_ag = op.U
                W_warp = torch.eye(d_x, device=self.device, dtype=torch.float32) + float(self.agop_blend) * (
                    (U_ag * ev_n.unsqueeze(0)) @ U_ag.T
                )
                Pw = Pw @ W_warp
                W_total = W_zca @ W_warp
            del X_ag, Y_raw, Y_ag, op

        Pu = fused_row_l2_normalize(Pw)
        del Pw
        self.D = fit_spherical_smeans(Pu, k_filters=self.n_filters, seed=self.seed + 19, iters=18).contiguous()
        del Pu
        self.W_total = W_total.contiguous()
        self.w_eff = (self.D @ self.W_total.T).contiguous()
        self.b_eff = -(self.w_eff @ self.mu_p.squeeze(0)).contiguous()

        self._fit_cov_stats(F_sub, batch_size=batch_size, gen=gen)
        p_mult = sum((g * g if self.spatial_dims == 2 else g) for g in self.pyramid_grids)
        self.out_dim = 2 * self.n_filters * p_mult
        return d_x, agop_ev_ratio

    @torch.no_grad()
    def update_continual(
        self,
        F_new: torch.Tensor,
        blend: float = 0.35,
        batch_size: int = 256,
    ) -> dict[str, float]:
        """Incrementally update Channel PCA, Patch-ZCA, and spherical prototypes on a new task/domain."""
        if self.ch_pca is None or self.D is None or self.ch_n <= 0:
            return self.fit(F_new, batch_size=batch_size)

        N_new = int(F_new.shape[0])
        C_in = int(F_new.shape[1])
        b = min(0.95, max(0.05, float(blend)))
        g_cpu = torch.Generator(device="cpu").manual_seed(self.seed + 97 + N_new)

        # 1. Exact weighted sufficient-stat merge for Channel PCA (retains fixed rank q_c)
        assert self.ch_sum is not None and self.ch_xtx is not None
        flat = (
            F_new.permute(0, 2, 3, 1).reshape(-1, C_in)
            if self.spatial_dims == 2
            else F_new.permute(0, 2, 1).reshape(-1, C_in)
        )
        n_pix = min(20000, int(flat.shape[0]))
        ci = torch.randperm(int(flat.shape[0]), generator=g_cpu)[:n_pix]
        Xc = flat[ci].to(self.device, dtype=torch.float64)
        w_old_c = min(self.ch_n, float(n_pix) * (1.0 - b) / b)
        s_scale = w_old_c / max(1.0, self.ch_n)
        self.ch_n = w_old_c + float(n_pix)
        self.ch_sum = self.ch_sum * s_scale + Xc.sum(dim=0)
        self.ch_xtx = self.ch_xtx * s_scale + (Xc.T @ Xc)
        mu_c = self.ch_sum / self.ch_n
        cov_c = self.ch_xtx / self.ch_n - mu_c.unsqueeze(1) @ mu_c.unsqueeze(0)
        cov_c = 0.5 * (cov_c + cov_c.T)
        _, evc = torch.linalg.eigh(cov_c)
        new_pca = evc[:, -self.q_c :].flip(dims=[1]).float().contiguous()
        # Keep eigenvector signs consistent with previous basis
        signs = torch.where((new_pca * self.ch_pca).sum(dim=0) < 0.0, -1.0, 1.0)
        self.ch_pca = (new_pca * signs.unsqueeze(0)).contiguous()
        self.ch_mu = mu_c.float().contiguous()
        del Xc, cov_c, flat

        # 2. Extract new patches -> LCN -> update Patch-ZCA stats -> warm-updated spherical prototypes
        Fp_cpu = self._project_channels_cpu(F_new, batch_size=batch_size)
        P, _ = self._extract_patches(
            Fp_cpu, batch_size=batch_size, max_patches=min(self.proto_patches, 24000), gen=g_cpu, return_img_ids=False
        )
        del Fp_cpu
        P_lcn = contrast_norm(P, eps_var=0.01)
        del P
        P64 = P_lcn.double()
        n_p = int(P64.shape[0])
        assert self.pat_sum is not None and self.pat_xtx is not None
        w_old_p = min(self.pat_n, float(n_p) * (1.0 - b) / b)
        p_scale = w_old_p / max(1.0, self.pat_n)
        self.pat_n = w_old_p + float(n_p)
        self.pat_sum = self.pat_sum * p_scale + P64.sum(dim=0)
        self.pat_xtx = self.pat_xtx * p_scale + (P64.T @ P64)
        mu_p = (self.pat_sum / self.pat_n).unsqueeze(0)
        cov_p = self.pat_xtx / self.pat_n - mu_p.T @ mu_p
        cov_p = 0.5 * (cov_p + cov_p.T)
        ev_p, ec_p = torch.linalg.eigh(cov_p)
        W_zca = (ec_p @ torch.diag((ev_p.clamp(min=0.0) + self.zca_eps).rsqrt()) @ ec_p.T).float()
        self.mu_p = mu_p.float().contiguous()
        self.W_zca = W_zca.contiguous()
        del P64

        Pw_new = (P_lcn - self.mu_p) @ W_zca
        del P_lcn
        Pu_new = fused_row_l2_normalize(Pw_new)
        del Pw_new

        # Perform spherical k-means assignment steps seeded directly from existing prototypes `self.D`
        D_cur = fused_row_l2_normalize(self.D.to(self.device, dtype=torch.float32))
        K_filt = int(D_cur.shape[0])
        for _ in range(4):
            # Nearest prototype in [N_p, K] via chunked dot product
            sums = torch.zeros_like(D_cur)
            for s in range(0, int(Pu_new.shape[0]), 4096):
                e = min(int(Pu_new.shape[0]), s + 4096)
                pb = Pu_new[s:e]
                assign = (pb @ D_cur.T).argmax(dim=1)
                sums.index_add_(0, assign, pb)
            D_new_step = fused_row_l2_normalize((1.0 - b) * D_cur + b * fused_row_l2_normalize(sums))
            # Keep empty clusters anchored cleanly at D_cur
            counts = sums.abs().sum(dim=1) > 1e-6
            D_cur = torch.where(counts.unsqueeze(1), D_new_step, D_cur)
        self.D = D_cur.contiguous()
        del Pu_new

        self.W_total = self.W_zca
        self.w_eff = (self.D @ self.W_total.T).contiguous()
        self.b_eff = -(self.w_eff @ self.mu_p.squeeze(0)).contiguous()
        return {"blend": b, "n_new": float(N_new), "k_filters": float(K_filt)}

    @torch.no_grad()
    def forward(self, F_in: torch.Tensor, return_act: bool = False) -> tuple[torch.Tensor, ...]:
        act = self._conv_act(F_in)
        if self.spatial_dims == 2:
            f_next = 0.5 * F.adaptive_avg_pool2d(act, (self.out_grid, self.out_grid)) + 0.5 * F.adaptive_max_pool2d(
                act, (self.out_grid, self.out_grid)
            )
            pyr = [
                (0.5 * F.adaptive_avg_pool2d(act, (g, g)) + 0.5 * F.adaptive_max_pool2d(act, (g, g))).flatten(1)
                for g in self.pyramid_grids
            ]
        else:
            f_next = 0.5 * F.adaptive_avg_pool1d(act, self.out_grid) + 0.5 * F.adaptive_max_pool1d(act, self.out_grid)
            pyr = [
                (0.5 * F.adaptive_avg_pool1d(act, g) + 0.5 * F.adaptive_max_pool1d(act, g)).flatten(1)
                for g in self.pyramid_grids
            ]
        raw = pyr[0] if len(pyr) == 1 else torch.cat(pyr, dim=1)
        phi = fused_row_l2_normalize(raw.float().clamp(min=0.0).sqrt())
        if return_act:
            return f_next, phi, act
        return f_next, phi

    def state_dict(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "c_pca": self.c_pca,
            "n_filters": self.n_filters,
            "out_grid": self.out_grid,
            "spatial_dims": self.spatial_dims,
            "stage_mode": self.stage_mode,
            "alpha": self.alpha,
            "zca_eps": self.zca_eps,
            "cov_dim": self.cov_dim,
            "pyramid_grids": list(self.pyramid_grids),
            "agop_rank": self.agop_rank,
            "agop_blend": self.agop_blend,
            "proto_patches": self.proto_patches,
            "seed": self.seed,
            "q_c": self.q_c,
            "out_dim": self.out_dim,
            "stage_stats": dict(self.stage_stats),
            "ch_n": self.ch_n,
            "ch_sum": None if self.ch_sum is None else self.ch_sum.detach().cpu().clone(),
            "ch_xtx": None if self.ch_xtx is None else self.ch_xtx.detach().cpu().clone(),
            "pat_n": self.pat_n,
            "pat_sum": None if self.pat_sum is None else self.pat_sum.detach().cpu().clone(),
            "pat_xtx": None if self.pat_xtx is None else self.pat_xtx.detach().cpu().clone(),
            "ch_mu": None if self.ch_mu is None else self.ch_mu.detach().cpu().clone(),
            "ch_pca": None if self.ch_pca is None else self.ch_pca.detach().cpu().clone(),
            "mu_p": None if self.mu_p is None else self.mu_p.detach().cpu().clone(),
            "W_zca": None if self.W_zca is None else self.W_zca.detach().cpu().clone(),
            "W_total": None if self.W_total is None else self.W_total.detach().cpu().clone(),
            "D": None if self.D is None else self.D.detach().cpu().clone(),
            "w_eff": None if self.w_eff is None else self.w_eff.detach().cpu().clone(),
            "b_eff": None if self.b_eff is None else self.b_eff.detach().cpu().clone(),
            "cov_mu": None if self.cov_mu is None else self.cov_mu.detach().cpu().clone(),
            "cov_proj": None if self.cov_proj is None else self.cov_proj.detach().cpu().clone(),
            "_tri_r": None if self._tri_r is None else self._tri_r.detach().cpu().clone(),
            "_tri_c": None if self._tri_c is None else self._tri_c.detach().cpu().clone(),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.in_channels = int(st["in_channels"])
        self.c_pca = int(st["c_pca"])
        self.n_filters = int(st["n_filters"])
        self.out_grid = int(st["out_grid"])
        self.spatial_dims = int(st.get("spatial_dims", 2))
        self.super_ks = 2 if self.spatial_dims == 2 else 3
        self.stage_mode = str(st.get("stage_mode", "zca_smeans"))
        self.alpha = float(st["alpha"])
        self.zca_eps = float(st["zca_eps"])
        self.cov_dim = int(st["cov_dim"])
        self.pyramid_grids = tuple(int(x) for x in st["pyramid_grids"])
        self.agop_rank = int(st["agop_rank"])
        self.agop_blend = float(st.get("agop_blend", 0.35))
        self.proto_patches = int(st.get("proto_patches", 48000))
        self.seed = int(st["seed"])
        self.q_c = int(st.get("q_c", 0))
        self.out_dim = int(st.get("out_dim", 0))
        self.stage_stats = dict(st.get("stage_stats", {}))
        self.ch_n = float(st.get("ch_n", 0.0))
        self.pat_n = float(st.get("pat_n", 0.0))

        def _d(k: str, dtype: torch.dtype | None = None) -> torch.Tensor | None:
            v = st.get(k)
            if v is None:
                return None
            return v.to(self.device).clone() if dtype is None else v.to(self.device, dtype=dtype).clone()

        self.ch_sum = _d("ch_sum", torch.float64)
        self.ch_xtx = _d("ch_xtx", torch.float64)
        self.pat_sum = _d("pat_sum", torch.float64)
        self.pat_xtx = _d("pat_xtx", torch.float64)
        self.ch_mu = _d("ch_mu")
        self.ch_pca = _d("ch_pca")
        self.mu_p = _d("mu_p")
        self.W_zca = _d("W_zca")
        self.W_total = _d("W_total")
        self.D = _d("D")
        self.w_eff = _d("w_eff")
        self.b_eff = _d("b_eff")
        self.cov_mu = _d("cov_mu")
        self.cov_proj = _d("cov_proj")
        self._tri_r = _d("_tri_r")
        self._tri_c = _d("_tri_c")
