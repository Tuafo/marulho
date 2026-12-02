"""Unsupervised per-stage Soft-ZCA hypersphere whitening (`StageSoftZCA`).

Maps non-negative CReLU stage descriptors onto the centered unit hypersphere via
low-rank spectral soft whitening:

    z_c = z - mu_s
    z_w = z_c + ((z_c @ V_s) * scale_s) @ V_s^T
    z_out = L2Norm(z_w)

Strictly zero backpropagation and zero labels (pure unsupervised SVD on stage outputs).
"""

from __future__ import annotations

from typing import Any

import torch

from marulho.kernels import fused_row_l2_normalize
from marulho.stems import resolve_device


class StageSoftZCA:
    """Unsupervised per-stage low-rank Soft-ZCA hypersphere whitening (exact 0.0 reload parity)."""

    def __init__(
        self,
        power: float = 0.25,
        eps: float = 0.05,
        rank: int = 512,
        max_fit_samples: int = 16384,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        self.device = resolve_device(device)
        self.power = float(power)
        self.eps = float(eps)
        self.rank = int(rank)
        self.max_fit_samples = int(max_fit_samples)
        self.seed = int(seed)

        self.mu_list: list[torch.Tensor] = []
        self.V_list: list[torch.Tensor] = []
        self.scales_list: list[torch.Tensor] = []
        self._has_warp: list[bool] = []
        self.is_fitted: bool = False

    @property
    def n_stages(self) -> int:
        return len(self.mu_list)

    @torch.no_grad()
    def fit(
        self,
        Z_list: list[torch.Tensor],
        Z_flip_list: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Fit per-stage unsupervised low-rank Soft-ZCA whitening strictly on training stage outputs."""
        self.mu_list = []
        self.V_list = []
        self.scales_list = []
        self._has_warp = []
        ranks_used: list[int] = []

        N = int(Z_list[0].shape[0])
        g = torch.Generator(device="cpu").manual_seed(self.seed + 37)
        sel = torch.randperm(N, generator=g)[: self.max_fit_samples] if N > self.max_fit_samples else None

        for s_idx, z in enumerate(Z_list):
            zb = z if sel is None else z[sel]
            if Z_flip_list is not None and s_idx < len(Z_flip_list):
                zf = Z_flip_list[s_idx] if sel is None else Z_flip_list[s_idx][sel]
                n_cap = min(int(zb.shape[0]), 12000)
                zs = torch.cat([zb[:n_cap].float(), zf[:n_cap].float()], dim=0).to(self.device)
            else:
                zs = zb.to(self.device, dtype=torch.float32)

            mu = zs.mean(dim=0, keepdim=True)
            zc = zs - mu
            D_s = int(zs.shape[1])
            r_eff = min(self.rank, max(1, D_s - 1), max(1, int(zs.shape[0]) - 2))
            if r_eff >= 1 and float(zc.abs().max().item()) > 1e-8:
                torch.manual_seed(self.seed + 101 * s_idx)
                _, S, V = torch.svd_lowrank(zc, q=r_eff, niter=2)
                # Quantize V to fp16->fp32 so state_dict() fp16 storage achieves exact 0.0 reload diff
                V = V.half().float()
                ev = (S * S) / float(max(1, int(zs.shape[0])))
                ev_n = ev / ev.mean().clamp(min=1e-8)
                base_s = (1.0 + self.eps) ** (-self.power)
                scales = ((ev_n + self.eps).pow(-self.power) / base_s) - 1.0
                active = bool(float(scales.abs().max().item()) > 1e-8)
            else:
                V = torch.zeros((D_s, 1), device=self.device, dtype=torch.float32)
                scales = torch.zeros((1,), device=self.device, dtype=torch.float32)
                r_eff = 0
                active = False

            self.mu_list.append(mu.float().contiguous())
            self.V_list.append(V.float().contiguous())
            self.scales_list.append(scales.float().contiguous())
            self._has_warp.append(active)
            ranks_used.append(r_eff)
            del zs, zc

        self.is_fitted = True
        return {"n_stages": len(self.mu_list), "ranks": ranks_used, "power": self.power, "eps": self.eps}

    @torch.no_grad()
    def transform_stage(self, Z_s: torch.Tensor, stage_idx: int) -> torch.Tensor:
        """Apply Soft-ZCA + L2-normalization to stage `stage_idx` with zero CPU-GPU syncs."""
        Zf = Z_s.to(self.device, dtype=torch.float32)
        if not self.is_fitted or stage_idx >= len(self.mu_list):
            return fused_row_l2_normalize(Zf)
        zb = Zf - self.mu_list[stage_idx]
        if self._has_warp[stage_idx]:
            V = self.V_list[stage_idx]
            sc = self.scales_list[stage_idx]
            zb = zb + ((zb @ V) * sc.unsqueeze(0)) @ V.T
        return fused_row_l2_normalize(zb)

    @torch.no_grad()
    def transform_list(self, Z_list: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.transform_stage(Z_list[s], s) for s in range(len(Z_list))]

    @torch.no_grad()
    def transform_cpu_list(self, Z_list: list[torch.Tensor], chunk: int = 4096) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for s_idx, z in enumerate(Z_list):
            N = int(z.shape[0])
            res = torch.empty_like(z)
            for s in range(0, N, int(chunk)):
                e = min(N, s + int(chunk))
                res[s:e] = self.transform_stage(z[s:e], s_idx).to(dtype=z.dtype).cpu()
            out.append(res)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "power": self.power,
            "eps": self.eps,
            "rank": self.rank,
            "max_fit_samples": self.max_fit_samples,
            "seed": self.seed,
            "is_fitted": self.is_fitted,
            "mu_list": [m.detach().cpu().float().clone() for m in self.mu_list],
            "V_list": [v.detach().cpu().half().clone() for v in self.V_list],
            "scales_list": [s.detach().cpu().float().clone() for s in self.scales_list],
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.power = float(st.get("power", 0.25))
        self.eps = float(st.get("eps", 0.05))
        self.rank = int(st.get("rank", 512))
        self.max_fit_samples = int(st.get("max_fit_samples", 16384))
        self.seed = int(st.get("seed", 0))
        self.is_fitted = bool(st.get("is_fitted", False))
        self.mu_list = [m.to(self.device, dtype=torch.float32).clone() for m in st.get("mu_list", [])]
        self.V_list = [v.to(self.device, dtype=torch.float32).clone() for v in st.get("V_list", [])]
        self.scales_list = [s.to(self.device, dtype=torch.float32).clone() for s in st.get("scales_list", [])]
        self._has_warp = [
            bool(int(v.shape[1]) > 0 and float(sc.abs().max().item()) > 1e-8)
            for v, sc in zip(self.V_list, self.scales_list)
        ]
