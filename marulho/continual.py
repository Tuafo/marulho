"""Memory-accounted analytic continual learning and Subspace Orthogonal Procrustes.

Provides:
  - `subspace_orthogonal_procrustes`, `apply_subspace_procrustes`, `rotate_ridge_orthogonal`:
    Rank-safe orthogonal Procrustes R = I + Q (R_k - I) Q^T in O(D * k) preserving inner products
    and ridge sufficient statistics across basis updates.
  - `MarulhoContinualMachine`: Incremental learner (`frozen_t0` with 0 replay samples and 0 anchors;
    `progressive_procrustes` with 0 labeled replay samples and a bounded unlabeled `anchor_buffer`
    for Procrustes alignment and residual-branch background negatives). Accumulates and packs the
    primal Gram matrix `G` in `fp32` (staying under 48 MB total state) and upcasts to `fp64` for
    the final ridge solve.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from marulho.agop import _stratified_val_split, make_aug_view_2d, make_specaug_view
from marulho.associator import RidgeAssociator
from marulho.kernels import fused_row_l2_normalize
from marulho.sparse_memory import SparseRoutedMemory
from marulho.stems import resolve_device



@torch.no_grad()
def subspace_orthogonal_procrustes(
    Z_old: torch.Tensor,
    Z_new: torch.Tensor,
    max_rank: int | None = None,
) -> dict[str, Any]:
    """Compute rank-safe orthogonal Procrustes R = I + Q (R_k - I) Q^T in O(D * k).

    Restricts rotation strictly to the active subspace spanned by `[Z_old^T, Z_new^T]`,
    leaving all unseen orthogonal directions strictly untouched while preserving all
    inner products and L2 norms identically (`R^T R = I`).
    """
    dev = Z_old.device
    Zo = fused_row_l2_normalize(Z_old.float()).double()
    Zn = fused_row_l2_normalize(Z_new.to(dev, dtype=torch.float32)).double()
    D = int(Zo.shape[1])

    M_cat = torch.cat([Zo.T, Zn.T], dim=1)  # [D, 2*N]
    U_q, S_q, _ = torch.linalg.svd(M_cat, full_matrices=False)
    s_top = float(S_q[0].item()) if int(S_q.numel()) > 0 else 0.0
    k_eff = max(1, int((S_q > (1e-10 * max(1e-12, s_top))).sum().item()))
    if max_rank is not None:
        k_eff = min(k_eff, max(1, int(max_rank)))
    k_eff = min(k_eff, D, int(U_q.shape[1]))
    Q = U_q[:, :k_eff].contiguous()

    A = Zo @ Q
    B = Zn @ Q
    U_p, _, Vt_p = torch.linalg.svd(A.T @ B, full_matrices=False)
    R_k = (U_p @ Vt_p).contiguous()

    rot: dict[str, Any] = {
        "Q": Q.float(),
        "R_k": R_k.float(),
        "rank": int(k_eff),
        "d_in": int(D),
    }
    cos_before = float((Zo * Zn).sum(dim=1).mean().item())
    Zo_rot = apply_subspace_procrustes(Zo.float(), rot, l2_normalize=True)
    cos_after = float((Zo_rot * Zn.float()).sum(dim=1).mean().item())
    rot["cos_before"] = cos_before
    rot["cos_after"] = cos_after
    return rot


@torch.no_grad()
def apply_subspace_procrustes(
    X: torch.Tensor,
    rot: dict[str, Any],
    l2_normalize: bool = True,
    transpose: bool = False,
) -> torch.Tensor:
    """Apply `x -> x + ((x @ Q) @ (R_k - I)) @ Q^T` (or `R^T` when `transpose=True`)."""
    squeeze = X.ndim == 1
    Xb = (X.unsqueeze(0) if squeeze else X).float()
    dev = Xb.device
    Q = rot["Q"].to(dev, dtype=torch.float32)
    Rk = rot["R_k"].to(dev, dtype=torch.float32)
    if transpose:
        Rk = Rk.T
    eye = torch.eye(int(Q.shape[1]), device=dev, dtype=torch.float32)
    out = Xb + ((Xb @ Q) @ (Rk - eye)) @ Q.T
    if l2_normalize:
        out = fused_row_l2_normalize(out)
    return out.squeeze(0) if squeeze else out


@torch.no_grad()
def rotate_ridge_orthogonal(assoc: RidgeAssociator, rot: dict[str, Any]) -> None:
    """Rotate streaming fp64 sufficient statistics of a `RidgeAssociator` by subspace Procrustes `rot`.

    Preserves exact streaming-vs-batch equivalence across orthogonal basis transitions `x' = x R`:
      sum_x' = sum_x R,  xty' = R^T xty,  xtx' = R^T xtx R.
    """
    dev = assoc.device
    Q = rot["Q"].to(dev, dtype=torch.float64)
    Rk = rot["R_k"].to(dev, dtype=torch.float64)
    k = int(Q.shape[1])
    eye = torch.eye(k, device=dev, dtype=torch.float64)
    dR = Rk - eye
    dRt = Rk.T - eye

    sx = assoc.sum_x.to(dev, dtype=torch.float64).unsqueeze(0)
    assoc.sum_x = (sx + ((sx @ Q) @ dR) @ Q.T).squeeze(0).contiguous()

    xty = assoc.xty.to(dev, dtype=torch.float64)
    assoc.xty = (xty + Q @ (dRt @ (Q.T @ xty))).contiguous()

    xtx = assoc.xtx.to(dev, dtype=torch.float64)
    T = xtx + Q @ (dRt @ (Q.T @ xtx))
    xtx_rot = T + ((T @ Q) @ dR) @ Q.T
    assoc.xtx = (0.5 * (xtx_rot + xtx_rot.T)).contiguous()

    if assoc.n > 0 and assoc._W is not None:
        assoc.solve()



def _ridge_to_state(r: RidgeAssociator | None) -> dict[str, Any] | None:
    if r is None:
        return None
    return {
        "d_in": int(r.d_in),
        "d_out": int(r.d_out),
        "lam": float(r.lam),
        "n": float(r.n),
        "sum_x": r.sum_x.detach().cpu().clone(),
        "sum_y": r.sum_y.detach().cpu().clone(),
        "xtx": r.xtx.detach().cpu().clone(),
        "xty": r.xty.detach().cpu().clone(),
        "_W": None if r._W is None else r._W.detach().cpu().clone(),
        "_mx": None if r._mx is None else r._mx.detach().cpu().clone(),
        "_my": None if r._my is None else r._my.detach().cpu().clone(),
    }


def _ridge_from_state(st: dict[str, Any] | None, device: torch.device) -> RidgeAssociator | None:
    if st is None:
        return None
    r = RidgeAssociator(d_in=int(st["d_in"]), d_out=int(st["d_out"]), lam=float(st["lam"]), device=device)
    r.n = float(st["n"])
    r.sum_x = st["sum_x"].to(device, dtype=torch.float64).clone()
    r.sum_y = st["sum_y"].to(device, dtype=torch.float64).clone()
    r.xtx = st["xtx"].to(device, dtype=torch.float64).clone()
    r.xty = st["xty"].to(device, dtype=torch.float64).clone()
    r._W = None if st.get("_W") is None else st["_W"].to(device).clone()
    r._mx = None if st.get("_mx") is None else st["_mx"].to(device).clone()
    r._my = None if st.get("_my") is None else st["_my"].to(device).clone()
    return r


def _count_tensor_bytes(obj: Any) -> int:
    """Recursively count exact byte footprint of all tensors inside nested containers."""
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, (list, tuple)):
        return sum(_count_tensor_bytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_count_tensor_bytes(v) for v in obj.values())
    return 0


class MarulhoContinualMachine:
    """Analytic continual classifier with optional progressive Procrustes adaptation.

    Stores no labeled past-task training samples. In `frozen_t0` mode, the backbone is fixed
    after Task 0 with 0 unlabeled anchors. In `progressive_procrustes` mode, a bounded
    `anchor_buffer` of unlabeled past inputs (e.g. 512 images) is retained for Subspace
    Orthogonal Procrustes alignment and residual-branch background negatives. Uses
    seed-regenerated per-stage `CReLU` primal projections with `fp32` packed Gram accumulation
    `(G, B)` and `fp64` Cholesky ridge solves.
    """

    VALID_MODES = (
        "frozen_t0",
        "inplace_no_procrustes",
        "inplace_procrustes",
        "progressive_procrustes",
    )

    def __init__(
        self,
        modality: str = "vision_2d",
        input_size: int = 32,
        in_channels: int = 3,
        stage_mode: str = "zca_smeans",
        total_classes: int = 100,
        mode: str = "progressive_procrustes",
        anchor_size: int = 512,
        n_fit_init: int = 2048,
        n_update: int = 1536,
        primal_dim: int = 4096,
        branch_dim: int = 1024,
        blend: float = 0.25,
        procrustes_rank: int = 64,
        branch_weight: float = 0.90,
        width_scale: float = 0.60,
        res_weight: float = 0.60,
        lam: float = 0.20,
        batch_size: int = 256,
        seed: int = 7,
        device: str | torch.device = "cuda",
        backbone_kwargs: dict[str, Any] | None = None,
        compact_memory: bool = False,
        aug_views: int = 0,
        clean_weight: float = 0.50,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported continual mode {mode!r}; expected one of {self.VALID_MODES}.")
        dev_str = str(device)
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            dev_str = "cpu"
        self.device = torch.device(dev_str)
        self.modality = str(modality)
        self.input_size = int(input_size)
        self.in_channels = int(in_channels)
        self.stage_mode = str(stage_mode)
        self.total_classes = int(total_classes)
        self.mode = str(mode)
        self.anchor_size = 0 if self.mode == "frozen_t0" else int(anchor_size)
        self.n_fit_init = int(n_fit_init)
        self.n_update = int(n_update)
        self.primal_dim = int(primal_dim)
        self.branch_dim = int(branch_dim)
        self.blend = float(blend)
        self.procrustes_rank = int(procrustes_rank)
        self.branch_weight = float(branch_weight)
        self.width_scale = float(width_scale)
        self.res_weight = float(res_weight)
        self.lam = float(lam)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.compact_memory = bool(compact_memory)
        self.aug_views = max(0, int(aug_views))
        self.clean_weight = max(0.05, min(1.0, float(clean_weight)))

        from marulho.machine import MarulhoMachine
        self.backbone = MarulhoMachine(
            modality=self.modality,
            input_size=self.input_size,
            in_channels=self.in_channels,
            stage_mode=self.stage_mode,
            anchor_size=self.anchor_size,
            device=self.device,
            seed=self.seed,
            **(backbone_kwargs or {}),
        )
        self.primal_ridge: RidgeAssociator | None = None
        self.memory: SparseRoutedMemory | None = None
        self.stage_projs: list[torch.Tensor] | None = None
        self.stage_proj_spec: list[tuple[int, int, int]] | None = None
        self.G: torch.Tensor | None = None
        self.G_triu: torch.Tensor | None = None
        self.G_dim: int = 0
        self.B: torch.Tensor | None = None
        self.W_sol: torch.Tensor | None = None
        self.res_experts: list[dict[str, Any]] = []
        self.procrustes_logs: list[dict[str, Any]] = []
        self.tasks_seen: int = 0

    def _use_flip(self) -> bool:
        return self.modality == "vision_2d"

    @staticmethod
    def _build_proj_spec(
        bb: MarulhoMachine,
        target_dim: int,
        seed: int,
        X_probe: torch.Tensor,
    ) -> list[tuple[int, int, int]]:
        st = bb.encode_stages(X_probe[: min(4, int(X_probe.shape[0]))], batch_size=4, with_flip=False, include_branches=False)["orig"]
        wts = bb.stage_weights
        wsum = float(sum(wts))
        half = max(64, int(target_dim) // 2)
        ps = [max(32, int(round(half * float(w) / max(1e-8, wsum)))) for w in wts]
        return [(int(t_s.shape[1]), int(p_s), int(seed) + 1009 * si) for si, (t_s, p_s) in enumerate(zip(st, ps))]

    def _materialize_projs(self, spec: list[tuple[int, int, int]]) -> list[torch.Tensor]:
        out_dt = torch.float16 if self.device.type == "cuda" else torch.float32
        projs: list[torch.Tensor] = []
        for d_s, p_s, sd_s in spec:
            g = torch.Generator(device="cpu").manual_seed(int(sd_s))
            W = torch.randn((int(d_s), int(p_s)), generator=g) / math.sqrt(float(max(1, int(d_s))))
            projs.append(W.to(self.device, dtype=out_dt))
        return projs

    def _init_stage_projs(
        self,
        bb: MarulhoMachine,
        target_dim: int,
        seed: int,
        X_probe: torch.Tensor,
    ) -> list[torch.Tensor]:
        return self._materialize_projs(self._build_proj_spec(bb, target_dim, seed, X_probe))

    def _pack_G_triu(self, G: torch.Tensor) -> torch.Tensor:
        p = int(G.shape[0])
        r, c = torch.triu_indices(p, p, offset=0, device=G.device)
        return G[r, c].to(dtype=torch.float32).contiguous()

    def _unpack_G_triu(self, g_triu: torch.Tensor, p: int) -> torch.Tensor:
        G = torch.zeros((p, p), dtype=torch.float32, device=self.device)
        r, c = torch.triu_indices(p, p, offset=0, device=self.device)
        v = g_triu.to(self.device, dtype=torch.float32)
        G[r, c] = v
        G[c, r] = v
        return G

    @torch.no_grad()
    def _encode_crelu(
        self,
        bb: MarulhoMachine,
        projs: list[torch.Tensor] | None,
        X: torch.Tensor,
        proj_spec: list[tuple[int, int, int]] | None = None,
    ) -> torch.Tensor:
        if projs is None:
            assert proj_spec is not None
            projs = self._materialize_projs(proj_spec)
        N = int(X.shape[0])
        if N == 0:
            p_tot = 2 * sum(int(W.shape[1]) for W in projs)
            return torch.empty((0, p_tot), dtype=torch.float32, device=self.device)
        with_flip = self._use_flip()
        wts = bb.stage_weights
        projs_f = [W.to(self.device, dtype=torch.float32) for W in projs]
        chunk_sz = min(1024, max(self.batch_size, 512))
        outs: list[torch.Tensor] = []
        for s in range(0, N, chunk_sz):
            e = min(N, s + chunk_sz)
            st = bb.encode_stages(X[s:e], batch_size=self.batch_size, with_flip=with_flip, include_branches=False)
            parts: list[torch.Tensor] = []
            has_flip = with_flip and ("flip" in st)
            for si, (W, w) in enumerate(zip(projs_f, wts)):
                z1 = st["orig"][si].to(self.device, dtype=torch.float32) @ W
                p = torch.cat([F.relu(z1), F.relu(-z1)], dim=1)
                if has_flip:
                    z2 = st["flip"][si].to(self.device, dtype=torch.float32) @ W
                    p = 0.5 * (p + torch.cat([F.relu(z2), F.relu(-z2)], dim=1))
                parts.append(math.sqrt(float(w)) * p)
            outs.append(F.normalize(torch.cat(parts, dim=1), p=2, dim=1))
        return torch.cat(outs, dim=0)

    @staticmethod
    def _solve_ridge_fp64(G: torch.Tensor, B: torch.Tensor, lam: float) -> torch.Tensor:
        A = G.double().clone()
        A.diagonal().add_(float(lam))
        L, info = torch.linalg.cholesky_ex(A)
        B64 = B.double()
        if int(info.item()) == 0:
            return torch.cholesky_solve(B64, L).float()
        return torch.linalg.solve(A, B64).float()

    @torch.no_grad()
    def observe_task(
        self,
        X_tr: torch.Tensor,
        y_tr: torch.Tensor,
        class_range: tuple[int, int] | None = None,
        evolve: bool | None = None,
    ) -> dict[str, Any]:
        """Observe one task via zero-sample-storage CReLU primal streaming and optional evolution."""
        tid = self.tasks_seen
        nt = int(X_tr.shape[0])
        y_cpu = y_tr.detach().cpu().long()
        if class_range is None:
            c0 = int(y_cpu.min().item()) if int(y_cpu.numel()) > 0 else 0
            c1 = int(y_cpu.max().item()) + 1 if int(y_cpu.numel()) > 0 else self.total_classes
        else:
            c0, c1 = int(class_range[0]), int(class_range[1])

        if tid == 0:
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
            self.backbone.fit_unsupervised(X_tr, n_fit_images=min(self.n_fit_init, nt), batch_size=self.batch_size)
            if self.anchor_size <= 0:
                self.backbone.anchor_buffer = None
            self.primal_ridge = RidgeAssociator(d_in=self.backbone.feat_dim, d_out=self.total_classes, lam=0.05, device=self.device)
            self.memory = SparseRoutedMemory(d_key=self.backbone.feat_dim, d_val=0, n_buckets=16, max_buckets=256, device=self.device, seed=self.seed)
            if self.compact_memory and self.mode != "inplace_procrustes":
                self.stage_proj_spec = self._build_proj_spec(self.backbone, self.primal_dim, seed=self.seed + 42, X_probe=X_tr)
                self.stage_projs = None
                p_eff = 2 * sum(int(p_s) for _, p_s, _ in self.stage_proj_spec)
                if self.mode == "frozen_t0":
                    self.backbone.prune_for_inference()
                elif self.mode == "progressive_procrustes":
                    anc_keep = self.backbone.anchor_buffer
                    self.backbone.prune_for_inference()
                    self.backbone.anchor_buffer = anc_keep
            else:
                self.stage_projs = self._init_stage_projs(self.backbone, self.primal_dim, seed=self.seed + 42, X_probe=X_tr)
                self.stage_proj_spec = None
                p_eff = 2 * sum(int(W.shape[1]) for W in self.stage_projs)
            self.G_dim = p_eff
            if self.compact_memory:
                self.G = None
                self.G_triu = torch.zeros((p_eff * (p_eff + 1)) // 2, dtype=torch.float32, device=self.device)
            else:
                self.G = torch.zeros((p_eff, p_eff), dtype=torch.float32, device=self.device)
                self.G_triu = None
            self.B = torch.zeros((p_eff, self.total_classes), dtype=torch.float32, device=self.device)
        else:
            do_evolve = (self.mode != "frozen_t0") if evolve is None else bool(evolve)
            if do_evolve and self.mode == "progressive_procrustes":
                assert self.backbone.anchor_buffer is not None
                X_bg = self.backbone.anchor_buffer.clone()
                prog = self.backbone.evolve_progressive(
                    X_tr,
                    memory=self.memory,
                    primal_ridge=self.primal_ridge,
                    n_fit_samples=self.n_update,
                    branch_weight=self.branch_weight,
                    width_scale=self.width_scale,
                    batch_size=self.batch_size,
                    procrustes_rank=self.procrustes_rank,
                )
                br = self.backbone.residual_branches[-1]
                br_idx = len(self.backbone.residual_branches) - 1
                nc_local = max(2, c1 - c0)
                n_pos = nt
                n_bg = int(X_bg.shape[0])
                w_bg = math.sqrt(float(n_pos) / float(max(1, n_bg)))
                Y_pos = F.one_hot((y_cpu - c0).clamp(0, nc_local - 1), num_classes=nc_local).to(self.device, dtype=torch.float64)

                if self.compact_memory:
                    spec_b = self._build_proj_spec(br, self.branch_dim, seed=self.seed + 300 + tid, X_probe=X_tr)
                    projs_b = self._materialize_projs(spec_b)
                    br.prune_for_inference()
                    if self.backbone.hub_proj is not None:
                        self.backbone.hub_proj = self.backbone.hub_proj.to(dtype=torch.float16)
                else:
                    spec_b = None
                    projs_b = self._init_stage_projs(br, self.branch_dim, seed=self.seed + 300 + tid, X_probe=X_tr)
                ph_pos = self._encode_crelu(br, projs_b, X_tr)
                ph_bg = self._encode_crelu(br, projs_b, X_bg)
                if self.compact_memory:
                    projs_b_save: list[torch.Tensor] | None = None
                    del projs_b
                else:
                    projs_b_save = projs_b

                lam_b = max(0.25, self.lam)
                g_val = torch.Generator(device="cpu").manual_seed(self.seed + 500 + tid)
                if n_pos >= 10 and n_bg >= 10:
                    pp = torch.randperm(n_pos, generator=g_val)
                    pg = torch.randperm(n_bg, generator=g_val)
                    nv_p = max(1, min(n_pos // 5, n_pos - 1))
                    nv_g = max(1, min(n_bg // 5, n_bg - 1))
                    tr_p_idx = pp[nv_p:].to(self.device)
                    va_p_idx = pp[:nv_p].to(self.device)
                    tr_g_idx = pg[nv_g:].to(self.device)
                    va_g_idx = pg[:nv_g].to(self.device)
                    p_tr, p_va = ph_pos[tr_p_idx], ph_pos[va_p_idx]
                    g_tr, g_va = ph_bg[tr_g_idx], ph_bg[va_g_idx]
                    y_tr_v = Y_pos[tr_p_idx]
                else:
                    p_tr, p_va = ph_pos, ph_pos
                    g_tr, g_va = ph_bg, ph_bg
                    y_tr_v = Y_pos

                w_bg_tr = math.sqrt(float(p_tr.shape[0]) / float(max(1, int(g_tr.shape[0]))))
                p_tr64 = p_tr.double()
                g_tr64 = g_tr.double()
                G_tr = p_tr64.T @ p_tr64 + (w_bg_tr ** 2) * (g_tr64.T @ g_tr64)
                B_tr = p_tr64.T @ y_tr_v
                W_val = self._solve_ridge_fp64(G_tr, B_tr, lam=lam_b)

                pos_val_lg = (p_va @ W_val).cpu()
                bg_val_lg = (g_va @ W_val).cpu()
                bg_mean = bg_val_lg.mean(dim=0, keepdim=True)
                tau90 = float(torch.quantile(bg_val_lg.max(dim=1).values, 0.90).item())
                pos_med = float(torch.quantile(pos_val_lg.max(dim=1).values, 0.50).item())
                margin = pos_med - tau90
                gate_scale = max(0.10, margin)
                eff_weight = float(self.res_weight) * max(0.0, min(1.0, margin / 0.10))

                ph_pos64 = ph_pos.double()
                ph_bg64 = ph_bg.double()
                G_b = ph_pos64.T @ ph_pos64 + (w_bg ** 2) * (ph_bg64.T @ ph_bg64)
                B_b = ph_pos64.T @ Y_pos
                W_b = self._solve_ridge_fp64(G_b, B_b, lam=lam_b)

                self.res_experts.append({
                    "branch_idx": br_idx,
                    "projs": projs_b_save,
                    "proj_spec": spec_b,
                    "W": W_b,
                    "c0": c0,
                    "c1": c1,
                    "bg_mean": bg_mean,
                    "tau90": float(tau90),
                    "gate_scale": float(gate_scale),
                    "margin": round(margin, 4),
                    "eff_weight": round(eff_weight, 4),
                })
                self.procrustes_logs.append({
                    "task": f"t{tid}",
                    "tau90": round(tau90, 4),
                    "pos_med": round(pos_med, 4),
                    "margin": round(margin, 4),
                    "eff_weight": round(eff_weight, 4),
                    **{k: v for k, v in prog.items() if k != "rot_hub"},
                })
                del ph_pos, ph_bg, p_tr, p_va, g_tr, g_va, p_tr64, g_tr64, ph_pos64, ph_bg64, G_tr, B_tr, G_b, B_b, W_val, X_bg

            elif do_evolve and self.mode == "inplace_procrustes":
                assert self.backbone.anchor_buffer is not None and self.primal_ridge is not None
                assert self.stage_projs is not None
                Z_old = [
                    t.to(self.device, dtype=torch.float32)
                    for t in self.backbone.encode_stages(
                        self.backbone.anchor_buffer, batch_size=self.batch_size, with_flip=False, include_branches=False
                    )["orig"]
                ]
                H_old = self.backbone.encode_hub(self.backbone.anchor_buffer, batch_size=self.batch_size).to(self.device)
                n_sub = min(self.n_update, nt)
                g_u = torch.Generator(device="cpu").manual_seed(self.seed + 70 + tid)
                X_sub = X_tr[torch.randperm(nt, generator=g_u)[:n_sub]]
                s0_l, sk1_l, sk2_l = [], [], []
                for s in range(0, n_sub, self.batch_size):
                    e = min(n_sub, s + self.batch_size)
                    s0, sk1, sk2, _ = self.backbone._stem(self.backbone._prepare_inputs(X_sub[s:e]))
                    s0_l.append(s0.cpu())
                    sk1_l.append(sk1.cpu())
                    if self.backbone._is_2d:
                        sk2_l.append(sk2.cpu())
                f_cur = torch.cat(s0_l, dim=0)
                sk1_c = torch.cat(sk1_l, dim=0)
                sk2_c = torch.cat(sk2_l, dim=0) if self.backbone._is_2d else None
                skips: list[torch.Tensor | None] = [sk1_c, sk2_c, None] if self.backbone._is_2d else [sk1_c, None]
                for si, stg in enumerate(self.backbone.stages):
                    stg.update_continual(f_cur, blend=self.blend, batch_size=self.batch_size)
                    if si + 1 < len(self.backbone.stages):
                        nxt = []
                        sk = skips[si]
                        for s in range(0, n_sub, self.batch_size):
                            e = min(n_sub, s + self.batch_size)
                            fb, _ = stg.forward(f_cur[s:e].to(self.device))
                            if sk is not None:
                                fb = torch.cat([fb, sk[s:e].to(self.device)], dim=1)
                            nxt.append(fb.cpu())
                        f_cur = torch.cat(nxt, dim=0)
                del f_cur, sk1_c, sk2_c

                Z_new = [
                    t.to(self.device, dtype=torch.float32)
                    for t in self.backbone.encode_stages(
                        self.backbone.anchor_buffer, batch_size=self.batch_size, with_flip=False, include_branches=False
                    )["orig"]
                ]
                rot_stages = [subspace_orthogonal_procrustes(Z_old[s], Z_new[s], max_rank=self.procrustes_rank) for s in range(len(Z_old))]
                H_new = self.backbone.encode_hub(self.backbone.anchor_buffer, batch_size=self.batch_size).to(self.device)
                rot_hub = subspace_orthogonal_procrustes(H_old, H_new, max_rank=self.procrustes_rank)

                if self.memory is not None:
                    self.memory.apply_orthogonal_rotation(rot_hub)
                rotate_ridge_orthogonal(self.primal_ridge, rot_hub)
                out_dt = torch.float16 if self.device.type == "cuda" else torch.float32
                for s_i in range(len(self.stage_projs)):
                    self.stage_projs[s_i] = apply_subspace_procrustes(
                        self.stage_projs[s_i].float().T, rot_stages[s_i], l2_normalize=False
                    ).T.to(self.device, dtype=out_dt)
                self.backbone._update_anchor_buffer(X_sub)
                self.procrustes_logs.append({
                    "task": f"t{tid}",
                    "hub_cos_before": round(float(rot_hub["cos_before"]), 4),
                    "hub_cos_after": round(float(rot_hub["cos_after"]), 4),
                })

            elif do_evolve and self.mode == "inplace_no_procrustes":
                self.backbone.evolve_on_task(
                    X_tr, head=None, memory=None, primal_ridge=None,
                    n_update_samples=self.n_update, blend=self.blend, batch_size=self.batch_size,
                )

        assert self.primal_ridge is not None and (self.stage_projs is not None or self.stage_proj_spec is not None)
        assert self.B is not None and (self.G is not None or self.G_triu is not None)
        H_t = self.backbone.encode_hub(X_tr, batch_size=self.batch_size)
        Y_t = F.one_hot(y_cpu, num_classes=self.total_classes).float()
        self.primal_ridge.observe(H_t, Y_t)
        self.primal_ridge.solve()

        G_cur = self._unpack_G_triu(self.G_triu, self.G_dim) if self.compact_memory else self.G
        assert G_cur is not None
        active_projs = (
            self._materialize_projs(self.stage_proj_spec) if self.stage_projs is None else self.stage_projs
        )
        n_aug = self.aug_views
        w_clean = self.clean_weight if n_aug > 0 else 1.0
        for s in range(0, nt, 1024):
            e = min(nt, s + 1024)
            ph = self._encode_crelu(self.backbone, active_projs, X_tr[s:e])
            yb = Y_t[s:e].to(self.device, dtype=torch.float32)
            G_cur.addmm_(ph.T, ph, beta=1.0, alpha=w_clean)
            self.B.addmm_(ph.T, yb, beta=1.0, alpha=w_clean)
            del ph
            if n_aug > 0:
                w_a = (1.0 - w_clean) / float(n_aug)
                xb_src = X_tr[s:e]
                for av in range(n_aug):
                    aug_sd = self.seed + 7919 + 131 * tid + 17 * av + s
                    if self.modality == "vision_2d":
                        xa = make_aug_view_2d(xb_src.to(self.device), seed=aug_sd, pad=2, cutout=0, jitter=0.06)
                    elif self.modality == "spectrogram_2d":
                        xa = make_specaug_view(xb_src.to(self.device), seed=aug_sd)
                    else:
                        xa = xb_src
                    ph_a = self._encode_crelu(self.backbone, active_projs, xa)
                    G_cur.addmm_(ph_a.T, ph_a, beta=1.0, alpha=w_a)
                    self.B.addmm_(ph_a.T, yb, beta=1.0, alpha=w_a)
                    del xa, ph_a
        if self.stage_projs is None:
            del active_projs

        self.W_sol = self._solve_ridge_fp64(G_cur, self.B, lam=self.lam)
        if self.compact_memory:
            self.G_triu = self._pack_G_triu(G_cur)
            del G_cur
        self.tasks_seen += 1
        return {
            "tasks_seen": self.tasks_seen,
            "primal_dim": int(self.B.shape[0]),
            "n_experts": len(self.res_experts),
        }

    def memory_report(self) -> dict[str, Any]:
        """Measure byte and sample counts across all stored tensors in this continual learner.

        This class has no labeled replay buffer (`labeled_replay_samples` is 0 by design).
        In `progressive_procrustes` mode, `unlabeled_anchor_samples` reports the exact count
        and byte size of raw unlabeled images stored in `backbone.anchor_buffer`.
        """
        anc_buf = self.backbone.anchor_buffer
        anc_samples = 0 if anc_buf is None else int(anc_buf.shape[0])
        anc_bytes = _count_tensor_bytes(anc_buf)
        bb_bytes = max(0, _count_tensor_bytes(self.backbone.state_dict()) - anc_bytes)
        proj_bytes = _count_tensor_bytes(self.stage_projs) + sum(
            _count_tensor_bytes(exp.get("projs")) for exp in self.res_experts
        )
        exp_head_bytes = sum(_count_tensor_bytes(exp["W"]) + _count_tensor_bytes(exp["bg_mean"]) for exp in self.res_experts)
        head_bytes = _count_tensor_bytes(self.W_sol) + exp_head_bytes
        g_bytes = _count_tensor_bytes(self.G_triu if self.compact_memory else self.G)
        stats_bytes = (
            g_bytes
            + _count_tensor_bytes(self.B)
            + _count_tensor_bytes(_ridge_to_state(self.primal_ridge))
        )
        routed_bytes = _count_tensor_bytes(None if self.memory is None else self.memory.state_dict())
        tot_bytes = bb_bytes + anc_bytes + proj_bytes + stats_bytes + head_bytes + routed_bytes
        mb = float(1024 ** 2)
        return {
            "labeled_replay_samples": 0,
            "labeled_replay_mb": 0.0,
            "unlabeled_anchor_samples": anc_samples,
            "unlabeled_anchor_mb": round(anc_bytes / mb, 3),
            "random_proj_mb": round(proj_bytes / mb, 3),
            "sufficient_stats_mb": round(stats_bytes / mb, 3),
            "backbone_params_mb": round((bb_bytes + head_bytes) / mb, 3),
            "routed_memory_mb": round(routed_bytes / mb, 3),
            "inference_state_mb": round((bb_bytes + head_bytes + proj_bytes) / mb, 3),
            "total_state_mb": round(tot_bytes / mb, 3),
        }

    @torch.no_grad()
    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        if self.W_sol is None or (self.stage_projs is None and self.stage_proj_spec is None):
            raise RuntimeError("Call observe_task() before predict_logits().")
        N = int(X.shape[0])
        active_projs = (
            self._materialize_projs(self.stage_proj_spec) if self.stage_projs is None else self.stage_projs
        )
        base_chunks: list[torch.Tensor] = []
        for s in range(0, N, 1024):
            e = min(N, s + 1024)
            base_chunks.append((self._encode_crelu(self.backbone, active_projs, X[s:e]) @ self.W_sol).cpu())
        if self.stage_projs is None:
            del active_projs
        logits = torch.cat(base_chunks, dim=0)
        if self.res_experts:
            for exp in self.res_experts:
                eff_w = float(exp.get("eff_weight", 0.0))
                if eff_w <= 1e-6:
                    continue
                br = self.backbone.residual_branches[int(exp["branch_idx"])]
                projs_b: list[torch.Tensor] | None = exp.get("projs")
                spec_b: list[tuple[int, int, int]] | None = exp.get("proj_spec")
                act_b = self._materialize_projs(spec_b) if projs_b is None and spec_b is not None else projs_b
                W_b: torch.Tensor = exp["W"]
                c0, c1 = int(exp["c0"]), int(exp["c1"])
                tau90 = float(exp.get("tau90", exp.get("tau95", 0.0)))
                gs = float(exp["gate_scale"])
                bgm = exp["bg_mean"].cpu()
                raw_chunks: list[torch.Tensor] = []
                for s in range(0, N, 1024):
                    e = min(N, s + 1024)
                    raw_chunks.append((self._encode_crelu(br, act_b, X[s:e]) @ W_b).cpu())
                if projs_b is None:
                    del act_b
                raw_br = torch.cat(raw_chunks, dim=0)
                raw_max = raw_br.max(dim=1, keepdim=True).values
                gate = ((raw_max - tau90) / gs).clamp(0.0, 1.0)
                logits[:, c0:c1] += eff_w * gate * (raw_br - bgm)
        return logits

    @torch.no_grad()
    def predict_ridge(self, X: torch.Tensor) -> torch.Tensor:
        if self.primal_ridge is None:
            raise RuntimeError("Call observe_task() before predict_ridge().")
        return self.primal_ridge.predict(self.backbone.encode_hub(X, batch_size=self.batch_size)).cpu()

    def state_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "input_size": self.input_size,
            "in_channels": self.in_channels,
            "stage_mode": self.stage_mode,
            "total_classes": self.total_classes,
            "mode": self.mode,
            "anchor_size": self.anchor_size,
            "n_fit_init": self.n_fit_init,
            "n_update": self.n_update,
            "primal_dim": self.primal_dim,
            "branch_dim": self.branch_dim,
            "blend": self.blend,
            "procrustes_rank": self.procrustes_rank,
            "branch_weight": self.branch_weight,
            "width_scale": self.width_scale,
            "res_weight": self.res_weight,
            "lam": self.lam,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "compact_memory": self.compact_memory,
            "aug_views": self.aug_views,
            "clean_weight": self.clean_weight,
            "tasks_seen": self.tasks_seen,
            "backbone": self.backbone.state_dict(),
            "stage_projs": None if self.stage_projs is None else [W.detach().cpu().clone() for W in self.stage_projs],
            "stage_proj_spec": None if self.stage_proj_spec is None else [list(x) for x in self.stage_proj_spec],
            "G": None if self.G is None else self.G.detach().cpu().clone(),
            "G_triu": None if self.G_triu is None else self.G_triu.detach().cpu().clone(),
            "G_dim": int(self.G_dim),
            "B": None if self.B is None else self.B.detach().cpu().clone(),
            "W_sol": None if self.W_sol is None else self.W_sol.detach().cpu().clone(),
            "primal_ridge": _ridge_to_state(self.primal_ridge),
            "memory": None if self.memory is None else self.memory.state_dict(),
            "res_experts": [
                {
                    "branch_idx": int(exp["branch_idx"]),
                    "projs": None if exp.get("projs") is None else [W.detach().cpu().clone() for W in exp["projs"]],
                    "proj_spec": None if exp.get("proj_spec") is None else [list(x) for x in exp["proj_spec"]],
                    "W": exp["W"].detach().cpu().clone(),
                    "c0": int(exp["c0"]),
                    "c1": int(exp["c1"]),
                    "bg_mean": exp["bg_mean"].detach().cpu().clone(),
                    "tau90": float(exp.get("tau90", exp.get("tau95", 0.0))),
                    "gate_scale": float(exp["gate_scale"]),
                    "margin": float(exp.get("margin", 0.0)),
                    "eff_weight": float(exp.get("eff_weight", self.res_weight)),
                }
                for exp in self.res_experts
            ],
            "procrustes_logs": list(self.procrustes_logs),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        from marulho.machine import MarulhoMachine
        self.compact_memory = bool(st.get("compact_memory", False))
        self.aug_views = int(st.get("aug_views", 0))
        self.clean_weight = float(st.get("clean_weight", 0.50))
        self.tasks_seen = int(st.get("tasks_seen", 0))
        self.backbone = MarulhoMachine._from_state_dict(st["backbone"], device=self.device)
        out_dt = torch.float16 if self.device.type == "cuda" else torch.float32
        sp = st.get("stage_projs")
        self.stage_projs = None if sp is None else [W.to(self.device, dtype=out_dt).clone() for W in sp]
        sps = st.get("stage_proj_spec")
        self.stage_proj_spec = None if sps is None else [(int(a), int(b), int(c)) for a, b, c in sps]
        self.G = None if st.get("G") is None else st["G"].to(self.device, dtype=torch.float32).clone()
        self.G_triu = None if st.get("G_triu") is None else st["G_triu"].to(self.device, dtype=torch.float32).clone()
        self.G_dim = int(st.get("G_dim", 0))
        self.B = None if st.get("B") is None else st["B"].to(self.device, dtype=torch.float32).clone()
        self.W_sol = None if st.get("W_sol") is None else st["W_sol"].to(self.device, dtype=torch.float32).clone()
        self.primal_ridge = _ridge_from_state(st.get("primal_ridge"), device=self.device)
        mem_st = st.get("memory")
        if mem_st is not None:
            m = SparseRoutedMemory(
                d_key=int(mem_st["d_key"]),
                d_val=int(mem_st.get("d_val", 0)),
                n_buckets=int(mem_st.get("n_buckets", 16)),
                max_buckets=int(mem_st.get("max_buckets", 256)),
                device=self.device,
                seed=self.seed,
            )
            m.load_state_dict(mem_st)
            self.memory = m
        else:
            self.memory = None
        self.res_experts = []
        for ex in st.get("res_experts", []):
            ex_p = ex.get("projs")
            ex_ps = ex.get("proj_spec")
            self.res_experts.append({
                "branch_idx": int(ex["branch_idx"]),
                "projs": None if ex_p is None else [W.to(self.device, dtype=out_dt).clone() for W in ex_p],
                "proj_spec": None if ex_ps is None else [(int(a), int(b), int(c)) for a, b, c in ex_ps],
                "W": ex["W"].to(self.device, dtype=torch.float32).clone(),
                "c0": int(ex["c0"]),
                "c1": int(ex["c1"]),
                "bg_mean": ex["bg_mean"].detach().cpu().clone(),
                "tau90": float(ex.get("tau90", ex.get("tau95", 0.0))),
                "gate_scale": float(ex["gate_scale"]),
                "margin": float(ex.get("margin", 0.0)),
                "eff_weight": float(ex.get("eff_weight", self.res_weight)),
            })
        self.procrustes_logs = list(st.get("procrustes_logs", []))

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cuda") -> "MarulhoContinualMachine":
        st = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(
            modality=str(st["modality"]),
            input_size=int(st["input_size"]),
            in_channels=int(st["in_channels"]),
            stage_mode=str(st["stage_mode"]),
            total_classes=int(st["total_classes"]),
            mode=str(st["mode"]),
            anchor_size=int(st["anchor_size"]),
            n_fit_init=int(st["n_fit_init"]),
            n_update=int(st["n_update"]),
            primal_dim=int(st.get("primal_dim", 4096)),
            branch_dim=int(st.get("branch_dim", 1024)),
            blend=float(st["blend"]),
            procrustes_rank=int(st["procrustes_rank"]),
            branch_weight=float(st["branch_weight"]),
            width_scale=float(st["width_scale"]),
            res_weight=float(st["res_weight"]),
            lam=float(st["lam"]),
            batch_size=int(st["batch_size"]),
            seed=int(st["seed"]),
            device=device,
            compact_memory=bool(st.get("compact_memory", False)),
            aug_views=int(st.get("aug_views", 0)),
            clean_weight=float(st.get("clean_weight", 0.50)),
        )
        obj.load_state_dict(st)
        return obj
