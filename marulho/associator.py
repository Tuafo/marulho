"""Exact streaming decorrelated Hebbian cross-predictor (`RidgeAssociator`), CCA, and Procrustes.

Learns a linear map X -> Y purely from exact second-order sufficient statistics
(sums of X, Y, X^T X, X^T Y) with zero backpropagation and zero catastrophic forgetting.
"""

from __future__ import annotations

from typing import Any

import torch


class RidgeAssociator:
    """Exact streaming decorrelated Hebbian associator: Y_hat = (X - mu_x) W + mu_y."""

    def __init__(self, d_in: int, d_out: int, lam: float = 1.0, device: str | torch.device = "cpu"):
        self.d_in, self.d_out, self.lam = d_in, d_out, float(lam)
        self.device = torch.device(device)
        self.reset()

    def reset(self) -> None:
        self.n: float = 0.0
        self.sum_x = torch.zeros(self.d_in, dtype=torch.float64, device=self.device)
        self.sum_y = torch.zeros(self.d_out, dtype=torch.float64, device=self.device)
        self.xtx = torch.zeros((self.d_in, self.d_in), dtype=torch.float64, device=self.device)
        self.xty = torch.zeros((self.d_in, self.d_out), dtype=torch.float64, device=self.device)
        self._W: torch.Tensor | None = None
        self._mx: torch.Tensor | None = None
        self._my: torch.Tensor | None = None

    @torch.no_grad()
    def observe(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        weight: torch.Tensor | None = None,
        chunk: int = 4096,
    ) -> None:
        """Accumulate sufficient statistics for paired observations (x [N, d_in], y [N, d_out]) in bounded memory."""
        N = x.shape[0]
        use_fp32_gemm = self.device.type == "cuda"
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            if use_fp32_gemm:
                xb = x[s:e].to(self.device, dtype=torch.float32)
                yb = y[s:e].to(self.device, dtype=torch.float32)
                if weight is not None:
                    wb = weight[s:e].to(self.device, dtype=torch.float32)
                    self.n += float(wb.double().sum().item())
                    xw = xb * wb[:, None]
                    self.sum_x.add_(xw.sum(dim=0, dtype=torch.float64))
                    self.sum_y.add_((yb * wb[:, None]).sum(dim=0, dtype=torch.float64))
                    self.xtx.add_((xw.T @ xb).double())
                    self.xty.add_((xw.T @ yb).double())
                else:
                    self.n += float(e - s)
                    self.sum_x.add_(xb.sum(dim=0, dtype=torch.float64))
                    self.sum_y.add_(yb.sum(dim=0, dtype=torch.float64))
                    self.xtx.add_((xb.T @ xb).double())
                    self.xty.add_((xb.T @ yb).double())
            else:
                xd = x[s:e].to(self.device, dtype=torch.float64)
                yd = y[s:e].to(self.device, dtype=torch.float64)
                if weight is not None:
                    wd = weight[s:e].to(self.device, dtype=torch.float64)
                    self.n += float(wd.sum().item())
                    xw = xd * wd[:, None]
                    self.sum_x.add_(xw.sum(dim=0))
                    self.sum_y.add_((yd * wd[:, None]).sum(dim=0))
                    self.xtx.add_(xw.T @ xd)
                    self.xty.add_(xw.T @ yd)
                else:
                    self.n += float(e - s)
                    self.sum_x.add_(xd.sum(dim=0))
                    self.sum_y.add_(yd.sum(dim=0))
                    self.xtx.add_(xd.T @ xd)
                    self.xty.add_(xd.T @ yd)
        self._W = None

    @torch.no_grad()
    def solve(self, lam: float | None = None) -> None:
        """Solve the centered normal equations (Cov_xx + lam * diag_scale * I) W = Cov_xy."""
        if self.n <= 0:
            raise RuntimeError("Cannot solve RidgeAssociator before observing any episodes.")
        reg = self.lam if lam is None else float(lam)
        mx = self.sum_x / self.n
        my = self.sum_y / self.n
        cxx = self.xtx - self.n * torch.outer(mx, mx)
        cxy = self.xty - self.n * torch.outer(mx, my)
        diag_scale = float(torch.diagonal(cxx).mean().clamp(min=1e-6).item())
        eye = torch.eye(self.d_in, dtype=torch.float64, device=self.device)
        A64 = cxx + (reg * diag_scale) * eye
        if self.device.type == "cuda":
            L32, info = torch.linalg.cholesky_ex(A64.float())
            if int(info.item()) == 0:
                W = torch.cholesky_solve(cxy.float(), L32)
            else:
                L64 = torch.linalg.cholesky(A64)
                W = torch.cholesky_solve(cxy, L64).float()
        else:
            L64 = torch.linalg.cholesky(A64)
            W = torch.cholesky_solve(cxy, L64).float()
        self._W = W
        self._mx = mx.float()
        self._my = my.float()

    @property
    def W(self) -> torch.Tensor:
        if self._W is None:
            self.solve()
        assert self._W is not None
        return self._W

    @property
    def b(self) -> torch.Tensor:
        if self._W is None:
            self.solve()
        assert self._W is not None and self._mx is not None and self._my is not None
        return self._my - self._mx @ self._W

    @torch.no_grad()
    def predict(self, x: torch.Tensor, centered: bool = True, chunk: int = 8192) -> torch.Tensor:
        """Predict evoked representation for x [N, d_in] in bounded memory."""
        if self._W is None:
            self.solve()
        if x.ndim == 2 and x.shape[0] > chunk:
            out = torch.empty((x.shape[0], self.d_out), dtype=torch.float32, device=self.device)
            for s in range(0, x.shape[0], chunk):
                e = min(x.shape[0], s + chunk)
                xb = x[s:e].to(self.device, dtype=torch.float32)
                yb = (xb - self._mx) @ self._W
                out[s:e] = yb if centered else yb + self._my
            return out
        xf = x.to(self.device, dtype=torch.float32)
        out = (xf - self._mx) @ self._W
        return out if centered else out + self._my

    @property
    def mean_y(self) -> torch.Tensor:
        if self._my is None:
            self.solve()
        return self._my


@torch.no_grad()
def cross_modal_cca(
    a2v: RidgeAssociator,
    v2a: RidgeAssociator,
    rank: int | None = None,
    corr_thresh: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Regularized Cross-Modal Canonical Correlation Analysis from Level-1 sufficient statistics.

    Uses ONLY the unsupervised cross-modal second-order statistics already accumulated in `a2v` (A -> V)
    and `v2a` (V -> A): zero labels, zero backpropagation.
    Projects both modalities into the shared whitened semantic simplex where within-class speaker and
    handwriting nuisance variance vanishes (canonical correlation ~= 0) and all E shared concepts sit
    as equidistant vertices in R^{E-1}.

    Returns:
        P_a   : [d_a, r] projection matrix for modality A: z_a = (a - mu_a) @ P_a
        P_v   : [d_v, r] projection matrix for modality V: z_v = (v - mu_v) @ P_v
        corrs : [min(d_a, d_v)] full canonical correlation spectrum in descending order
        mu_a  : [d_a] float32 mean of A
        mu_v  : [d_v] float32 mean of V
    """
    if a2v.n <= 0 or v2a.n <= 0:
        raise RuntimeError("Both a2v and v2a must observe paired episodes before CCA.")
    dev = a2v.device
    mu_a = a2v.sum_x / a2v.n
    mu_v = a2v.sum_y / a2v.n
    c_aa = a2v.xtx - a2v.n * torch.outer(mu_a, mu_a)
    c_av = a2v.xty - a2v.n * torch.outer(mu_a, mu_v)
    c_vv = v2a.xtx - v2a.n * torch.outer(mu_v, mu_v)

    reg_a = a2v.lam * float(torch.diagonal(c_aa).mean().clamp(min=1e-6).item())
    reg_v = v2a.lam * float(torch.diagonal(c_vv).mean().clamp(min=1e-6).item())
    A_reg = c_aa + reg_a * torch.eye(a2v.d_in, dtype=torch.float64, device=dev)
    V_reg = c_vv + reg_v * torch.eye(v2a.d_in, dtype=torch.float64, device=dev)

    if dev.type == "cuda":
        La, info_a = torch.linalg.cholesky_ex(A_reg.float())
        if int(info_a.item()) != 0:
            La = torch.linalg.cholesky(A_reg).float()
        Lv, info_v = torch.linalg.cholesky_ex(V_reg.float())
        if int(info_v.item()) != 0:
            Lv = torch.linalg.cholesky(V_reg).float()
        tmp = torch.linalg.solve_triangular(La, c_av.float(), upper=False)
        K = torch.linalg.solve_triangular(Lv, tmp.T, upper=False).T
    else:
        La = torch.linalg.cholesky(A_reg)
        Lv = torch.linalg.cholesky(V_reg)
        tmp = torch.linalg.solve_triangular(La, c_av, upper=False)
        K = torch.linalg.solve_triangular(Lv, tmp.T, upper=False).T.float()
        La, Lv = La.float(), Lv.float()

    U, S, Vh = torch.linalg.svd(K, full_matrices=False)
    if rank is None:
        # Automatic spectral-gap rank discovery: find the sharpest drop S[k] / S[k+1] above the noise floor
        s_cpu = S.detach().cpu()
        max_k = min(32, len(s_cpu) - 1)
        valid = [k for k in range(max_k) if float(s_cpu[k].item()) > corr_thresh]
        if valid:
            best_k = max(valid, key=lambda k: float(s_cpu[k].item()) / max(float(s_cpu[k + 1].item()), 1e-6))
            r = best_k + 1
        else:
            r = 1
    else:
        r = int(rank)

    # Scale by sqrt(n) so canonical coordinates have O(1) unit variance per axis
    scale = float(a2v.n) ** 0.5
    P_a = torch.linalg.solve_triangular(La.T, U[:, :r], upper=True) * scale
    P_v = torch.linalg.solve_triangular(Lv.T, Vh[:r, :].T, upper=True) * scale
    return P_a.float(), P_v.float(), S.float(), mu_a.float(), mu_v.float()


@torch.no_grad()
def procrustes_align(
    X_src: torch.Tensor,
    X_tgt: torch.Tensor,
    center: bool = True,
    allow_scale: bool = True,
    rank: int | None = None,
) -> dict[str, Any]:
    """Closed-form orthogonal Procrustes + global scale (Plato's Key) via exact SVD.

    Maps frozen source keys X_src [N, d_s] into target space X_tgt [N, d_t] with zero gradients
    while preserving Euclidean/cosine geometry up to global scalar `scale`.
    """
    dev = X_src.device
    Xs = X_src.to(dev, dtype=torch.float32)
    Yt = X_tgt.to(dev, dtype=torch.float32)
    d_src, d_tgt = int(Xs.shape[1]), int(Yt.shape[1])

    if center:
        mu_src = Xs.mean(dim=0)
        mu_tgt = Yt.mean(dim=0)
        Xc = Xs - mu_src
        Yc = Yt - mu_tgt
    else:
        mu_src = torch.zeros(d_src, dtype=torch.float32, device=dev)
        mu_tgt = torch.zeros(d_tgt, dtype=torch.float32, device=dev)
        Xc, Yc = Xs, Yt

    P_src: torch.Tensor | None = None
    P_tgt: torch.Tensor | None = None
    if rank is not None and int(rank) < min(d_src, d_tgt):
        q = max(1, min(int(rank), int(Xc.shape[0]), d_src, d_tgt))
        torch.manual_seed(0)
        _, _, V_s = torch.svd_lowrank(Xc, q=q, niter=2)
        torch.manual_seed(0)
        _, _, V_t = torch.svd_lowrank(Yc, q=q, niter=2)
        P_src = V_s.float()
        P_tgt = V_t.float()
        A = Xc @ P_src
        B = Yc @ P_tgt
    else:
        A, B = Xc, Yc

    U, S, Vh = torch.linalg.svd(A.double().T @ B.double(), full_matrices=False)
    R = (U @ Vh).float()
    if allow_scale:
        denom = float(A.double().pow(2).sum().clamp(min=1e-12).item())
        scale = float(S.sum().item()) / denom
    else:
        scale = 1.0

    return {
        "R": R.detach(),
        "scale": float(scale),
        "mu_src": mu_src.detach(),
        "mu_tgt": mu_tgt.detach(),
        "P_src": None if P_src is None else P_src.detach(),
        "P_tgt": None if P_tgt is None else P_tgt.detach(),
        "center": bool(center),
        "d_src": d_src,
        "d_tgt": d_tgt,
    }


@torch.no_grad()
def apply_procrustes(X: torch.Tensor, mapping: dict[str, Any]) -> torch.Tensor:
    """Apply closed-form Procrustes + global scale transform to X [N, d_src]."""
    dev = X.device
    Xf = X.float()
    if bool(mapping.get("center", True)):
        Xc = Xf - mapping["mu_src"].to(dev, dtype=torch.float32)
    else:
        Xc = Xf
    P_src = mapping.get("P_src")
    if P_src is not None:
        Xc = Xc @ P_src.to(dev, dtype=torch.float32)
    out = (Xc @ mapping["R"].to(dev, dtype=torch.float32)) * float(mapping["scale"])
    P_tgt = mapping.get("P_tgt")
    if P_tgt is not None:
        out = out @ P_tgt.to(dev, dtype=torch.float32).T
    if bool(mapping.get("center", True)):
        out = out + mapping["mu_tgt"].to(dev, dtype=torch.float32)
    return out
