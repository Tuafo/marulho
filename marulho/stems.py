"""Unsupervised zero-backpropagation ZCA patch stems (2D vision/spectrogram & 1D sequence)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from marulho.kernels import fused_channel_moments, fused_lcn_crelu, fused_row_l2_normalize


def resolve_device(device: str | torch.device) -> torch.device:
    dev_str = str(device)
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        dev_str = "cpu"
    return torch.device(dev_str)


def contrast_norm(patches: torch.Tensor, eps_var: float = 0.05) -> torch.Tensor:
    """Local contrast normalization per patch `[M, P]` (zero mean, unit variance with floor)."""
    p = patches - patches.mean(dim=-1, keepdim=True)
    return p / (p.var(dim=-1, keepdim=True, unbiased=False) + eps_var).sqrt()


def opponent_color_pyramid(xb: torch.Tensor) -> torch.Tensor:
    """Global opponent-color first- and second-order spatial pyramid for 3-channel RGB images."""
    opp = torch.stack(
        [
            xb[:, 0] - xb[:, 1],
            0.5 * (xb[:, 0] + xb[:, 1]) - xb[:, 2],
            (xb[:, 0] + xb[:, 1] + xb[:, 2]) / 3.0,
        ],
        dim=1,
    )
    return torch.cat(
        [
            F.adaptive_avg_pool2d(opp, (4, 4)).flatten(1),
            F.adaptive_avg_pool2d(opp * opp, (2, 2)).flatten(1),
        ],
        dim=1,
    )


@torch.no_grad()
def fit_spherical_smeans(
    Pu: torch.Tensor,
    k_filters: int,
    seed: int,
    iters: int = 18,
) -> torch.Tensor:
    """Distortion-aware spherical k-means++ with tangent-plane splitting of starved clusters."""
    dev = Pu.device
    N, D = Pu.shape
    g = torch.Generator(device=dev).manual_seed(seed + 7)

    n_sub = min(N, max(8192, k_filters * 4))
    sub = Pu[torch.randperm(N, generator=g, device=dev)[:n_sub]]
    C = torch.empty((k_filters, D), dtype=torch.float32, device=dev)
    c0 = int(torch.randint(0, n_sub, (1,), generator=g, device=dev).item())
    C[0] = sub[c0]
    min_d = (1.0 - (sub @ C[0])).clamp(min=0.0)
    filled = 1
    while filled < k_filters:
        probs = min_d.pow(2)
        tot = float(probs.sum().item())
        step = min(16, k_filters - filled)
        if tot <= 1e-12:
            pick = torch.randint(0, n_sub, (step,), generator=g, device=dev)
        else:
            pick = torch.multinomial(probs / tot, num_samples=step, replacement=False, generator=g)
        C[filled : filled + step] = sub[pick]
        new_d = (1.0 - (sub @ C[filled : filled + step].T)).clamp(min=0.0).amin(dim=1)
        min_d = torch.minimum(min_d, new_d)
        filled += step
    del sub, min_d

    for it in range(iters):
        new_C = torch.zeros_like(C)
        cnts = torch.zeros(k_filters, dtype=torch.long, device=dev)
        dist_sum = torch.zeros(k_filters, dtype=torch.float32, device=dev)
        for s in range(0, N, 16384):
            e = min(N, s + 16384)
            xb = Pu[s:e]
            sims = xb @ C.T
            best_sim, asgn = sims.max(dim=-1)
            new_C.index_add_(0, asgn, xb)
            cnts += torch.bincount(asgn, minlength=k_filters)
            dist_sum.index_add_(0, asgn, (1.0 - best_sim).clamp(min=0.0))

        C_upd = (new_C + 0.5 * C) / (new_C + 0.5 * C).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        if it < iters - 2:
            mean_cnt = float(N) / float(k_filters)
            starved = (cnts < max(1, int(0.05 * mean_cnt))).nonzero(as_tuple=True)[0]
            if len(starved):
                donor_scores = dist_sum.clone()
                donor_scores[starved] = -1.0
                n_rev = min(len(starved), int((donor_scores > 0).sum().item()))
                if n_rev > 0:
                    donors = torch.topk(donor_scores, k=n_rev).indices
                    u = torch.randn((n_rev, D), generator=g, device=dev)
                    d_vec = C_upd[donors]
                    u_tan = u - (u * d_vec).sum(dim=-1, keepdim=True) * d_vec
                    u_tan = u_tan / u_tan.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    C_upd[donors] = F.normalize(d_vec + 0.08 * u_tan, dim=-1)
                    C_upd[starved[:n_rev]] = F.normalize(d_vec - 0.08 * u_tan, dim=-1)
                if len(starved) > n_rev:
                    rem = starved[n_rev:]
                    C_upd[rem] = Pu[torch.randint(0, N, (len(rem),), generator=g, device=dev)]
        C = C_upd
    return C


class ColorZCAPatchBank:
    """Unsupervised 2D ZCA-whitened patch stem for RGB images or 2D spectrograms `[N, C, H, W]`."""

    def __init__(
        self,
        patch_size: int = 6,
        n_filters: int = 512,
        alpha: float = 0.25,
        zca_eps: float = 0.1,
        allow_flip: bool = True,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.patch_size = int(patch_size)
        self.n_filters = int(n_filters)
        self.alpha = float(alpha)
        self.zca_eps = float(zca_eps)
        self.allow_flip = bool(allow_flip)
        self.seed = int(seed)
        self.device = resolve_device(device)
        self.w_eff: torch.Tensor | None = None
        self.b_eff: torch.Tensor | None = None

    @torch.no_grad()
    def fit(self, rgb_imgs: torch.Tensor, n_patches: int = 120_000, iters: int = 15) -> "ColorZCAPatchBank":
        dev = self.device
        imgs_t = rgb_imgs if isinstance(rgb_imgs, torch.Tensor) else torch.from_numpy(rgb_imgs)
        N, C, H, W = imgs_t.shape
        ps = self.patch_size
        gen = torch.Generator(device="cpu").manual_seed(int(self.seed) + 101)
        idx = torch.randint(0, N, (int(n_patches),), generator=gen)
        ry = torch.randint(0, H - ps + 1, (int(n_patches),), generator=gen)
        rx = torch.randint(0, W - ps + 1, (int(n_patches),), generator=gen)
        flips = (
            (torch.rand((int(n_patches),), generator=gen) < 0.5)
            if self.allow_flip
            else torch.zeros((int(n_patches),), dtype=torch.bool)
        )

        dy = torch.arange(ps, dtype=torch.long)[None, :, None]
        dx = torch.arange(ps, dtype=torch.long)[None, None, :]
        src_cpu = imgs_t.detach().cpu().float()
        P_cpu = torch.empty((int(n_patches), C * ps * ps), dtype=torch.float32)
        for s in range(0, int(n_patches), 16384):
            e = min(int(n_patches), s + 16384)
            ni = idx[s:e, None, None]
            yi = ry[s:e, None, None] + dy
            xi = rx[s:e, None, None] + dx
            chunk_p = src_cpu[ni, :, yi, xi].permute(0, 3, 1, 2).contiguous()
            fl_mask = flips[s:e]
            if bool(fl_mask.any().item()):
                chunk_p[fl_mask] = torch.flip(chunk_p[fl_mask], dims=[3])
            P_cpu[s:e] = chunk_p.reshape(e - s, C * ps * ps)
        del src_cpu

        P = P_cpu.to(dev)
        del P_cpu
        pc = P - P.mean(dim=-1, keepdim=True)
        P = pc / (pc.var(dim=-1, keepdim=True, unbiased=False) + 0.01).sqrt()
        P64 = P.double()
        mu64 = P64.mean(dim=0, keepdim=True)
        Pz64 = P64 - mu64
        cov = (Pz64.T @ Pz64) / float(len(Pz64))
        cov = 0.5 * (cov + cov.T)
        ev, ec = torch.linalg.eigh(cov)
        W_zca = (ec @ torch.diag((ev.clamp(min=0.0) + self.zca_eps).rsqrt()) @ ec.T).float()
        mu = mu64.float()
        Pz = P - mu
        Pw = Pz @ W_zca
        Pu = Pw / Pw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        D = fit_spherical_smeans(Pu, k_filters=self.n_filters, seed=self.seed, iters=iters)

        self.w_eff = (D @ W_zca.T).contiguous()
        self.b_eff = -(self.w_eff @ mu.squeeze(0)).contiguous()
        del P, P64, Pz64, pc, Pz, Pw, Pu
        return self

    @torch.no_grad()
    def dense_act(self, x_dev: torch.Tensor, stride: int = 1) -> torch.Tensor:
        """Zero-unfold fused fp16 F.conv2d + single-pass Triton channel-moments & LCN-CReLU."""
        assert self.w_eff is not None and self.b_eff is not None
        ps = self.patch_size
        st = max(1, int(stride))
        C = int(x_dev.shape[1])
        use_fp16 = bool(x_dev.is_cuda)
        key = (
            self.w_eff.data_ptr(), self.w_eff._version,
            self.b_eff.data_ptr(), self.b_eff._version,
            C, x_dev.device, use_fp16,
        )
        cache = getattr(self, "_conv_cache", None)
        if cache is None or cache[0] != key:
            w4_f = self.w_eff.to(x_dev.device, dtype=torch.float32).reshape(self.n_filters, C, ps, ps)
            w_sum = w4_f.sum(dim=(1, 2, 3)).contiguous()
            b_f = self.b_eff.to(x_dev.device, dtype=torch.float32).contiguous()
            w4_run = w4_f.half().contiguous() if use_fp16 else w4_f.contiguous()
            cache = (key, w4_run, w_sum, b_f)
            self._conv_cache = cache
        _, w4_run, w_sum, b_f = cache

        x_in = x_dev.half() if (use_fp16 and x_dev.dtype != torch.float16) else (x_dev.float() if (not use_fp16 and x_dev.dtype != torch.float32) else x_dev)
        xm, x2m = fused_channel_moments(x_in)
        mu = F.avg_pool2d(xm, kernel_size=ps, stride=st)
        var = (F.avg_pool2d(x2m, kernel_size=ps, stride=st) - mu * mu).clamp(min=0.0)
        inv_std = (var + 0.01).rsqrt()
        conv_out = F.conv2d(x_in, w4_run, stride=st)
        return fused_lcn_crelu(conv_out, mu, inv_std, w_sum, b_f, self.alpha)

    def state_dict(self) -> dict[str, Any]:
        return {
            "patch_size": int(self.patch_size),
            "n_filters": int(self.n_filters),
            "alpha": float(self.alpha),
            "zca_eps": float(self.zca_eps),
            "allow_flip": bool(self.allow_flip),
            "seed": int(self.seed),
            "w_eff": None if self.w_eff is None else self.w_eff.detach().cpu().clone(),
            "b_eff": None if self.b_eff is None else self.b_eff.detach().cpu().clone(),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.patch_size = int(st["patch_size"])
        self.n_filters = int(st["n_filters"])
        self.alpha = float(st["alpha"])
        self.zca_eps = float(st["zca_eps"])
        self.allow_flip = bool(st.get("allow_flip", True))
        self.seed = int(st["seed"])
        dev = getattr(self, "device", "cpu")
        self.w_eff = None if st.get("w_eff") is None else st["w_eff"].to(dev).clone()
        self.b_eff = None if st.get("b_eff") is None else st["b_eff"].to(dev).clone()


class TemporalZCAPatchBank:
    """Unsupervised 1D ZCA temporal patch stem for audio/sequence tensors `[N, C, L]`."""

    def __init__(
        self,
        in_channels: int,
        patch_size: int = 5,
        n_filters: int = 64,
        alpha: float = 0.25,
        zca_eps: float = 0.08,
        seed: int = 0,
        device: str | torch.device = "cuda",
    ) -> None:
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.n_filters = int(n_filters)
        self.alpha = float(alpha)
        self.zca_eps = float(zca_eps)
        self.seed = int(seed)
        self.device = resolve_device(device)
        self.w_eff: torch.Tensor | None = None
        self.b_eff: torch.Tensor | None = None

    @torch.no_grad()
    def fit(self, seqs: torch.Tensor, n_patches: int = 40_000, iters: int = 12) -> "TemporalZCAPatchBank":
        dev = self.device
        X = seqs.detach().cpu().float()
        N, C, L = X.shape
        self.in_channels = int(C)
        ps = self.patch_size
        if L < ps:
            X = F.interpolate(X, size=ps, mode="linear", align_corners=False)
            L = ps
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 101)
        idx = torch.randint(0, N, (int(n_patches),), generator=gen)
        rt = torch.randint(0, L - ps + 1, (int(n_patches),), generator=gen)
        dt = torch.arange(ps, dtype=torch.long)[None, :]
        P_cpu = torch.empty((int(n_patches), C * ps), dtype=torch.float32)
        for s in range(0, int(n_patches), 16384):
            e = min(int(n_patches), s + 16384)
            ni = idx[s:e, None]
            ti = rt[s:e, None] + dt
            chunk_p = X[ni, :, ti].permute(0, 2, 1).contiguous()
            P_cpu[s:e] = chunk_p.reshape(e - s, C * ps)
        del X
        P = contrast_norm(P_cpu.to(dev), eps_var=0.01)
        del P_cpu
        P64 = P.double()
        mu64 = P64.mean(dim=0, keepdim=True)
        Pz64 = P64 - mu64
        cov = (Pz64.T @ Pz64) / float(max(1, int(Pz64.shape[0])))
        cov = 0.5 * (cov + cov.T)
        ev, ec = torch.linalg.eigh(cov)
        W_zca = (ec @ torch.diag((ev.clamp(min=0.0) + self.zca_eps).rsqrt()) @ ec.T).float()
        mu = mu64.float()
        Pz = P - mu
        Pu = fused_row_l2_normalize(Pz @ W_zca)
        D = fit_spherical_smeans(Pu, k_filters=self.n_filters, seed=self.seed, iters=iters)
        self.w_eff = (D @ W_zca.T).contiguous()
        self.b_eff = -(self.w_eff @ mu.squeeze(0)).contiguous()
        del P, P64, Pz64, Pz, Pu
        return self

    @torch.no_grad()
    def dense_act(self, x_dev: torch.Tensor, stride: int = 1) -> torch.Tensor:
        assert self.w_eff is not None and self.b_eff is not None
        ps = self.patch_size
        st = max(1, int(stride))
        if int(x_dev.shape[2]) < ps:
            x_dev = F.interpolate(x_dev, size=ps, mode="linear", align_corners=False)
        C = int(x_dev.shape[1])
        w3 = self.w_eff.float().reshape(self.n_filters, C, ps)
        w_sum = w3.sum(dim=(1, 2)).contiguous()
        xm, x2m = fused_channel_moments(x_dev.float())
        mu = F.avg_pool1d(xm, kernel_size=ps, stride=st)
        var = (F.avg_pool1d(x2m, kernel_size=ps, stride=st) - mu * mu).clamp(min=0.0)
        inv_std = (var + 0.01).rsqrt()
        conv_out = F.conv1d(x_dev.float(), w3, stride=st)
        return fused_lcn_crelu(conv_out, mu, inv_std, w_sum, self.b_eff.float(), self.alpha)

    def state_dict(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "patch_size": self.patch_size,
            "n_filters": self.n_filters,
            "alpha": self.alpha,
            "zca_eps": self.zca_eps,
            "seed": self.seed,
            "w_eff": None if self.w_eff is None else self.w_eff.detach().cpu().clone(),
            "b_eff": None if self.b_eff is None else self.b_eff.detach().cpu().clone(),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.in_channels = int(st["in_channels"])
        self.patch_size = int(st["patch_size"])
        self.n_filters = int(st["n_filters"])
        self.alpha = float(st["alpha"])
        self.zca_eps = float(st["zca_eps"])
        self.seed = int(st["seed"])
        w = st.get("w_eff")
        b = st.get("b_eff")
        self.w_eff = None if w is None else w.to(self.device).clone()
        self.b_eff = None if b is None else b.to(self.device).clone()
