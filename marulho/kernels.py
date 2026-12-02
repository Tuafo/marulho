"""Custom Triton GPU kernels and fp64 linear-algebra accumulators for Marulho.

Provides register-fused Triton kernels on CUDA (with PyTorch fallbacks on CPU; Triton uses a
polynomial `acos` approximation with max error < 7e-5):
  - `fused_gemm_multikernel`: L2-swizzled Tensor-Core GEMM `X @ L.T` + fused Centered Depth-2
    Cho-Saul & Laplace RBF epilogue (zero intermediate `[B, M]` cosine allocation).
  - `fused_gemm_depth2_cho_saul` & `fused_depth2_cho_saul`: Fused Depth-2 Cho-Saul arc-cosine kernel.
  - `fused_lcn_crelu`: Single-pass Local Contrast Normalization + polarity-split CReLU.
  - `fused_channel_moments`: Single-pass fp16/fp32 channel mean & second-moment reduction in fp32
    registers (eliminates full `[B, C, *sp]` fp32 cast allocations during 224x224 LCN).
  - `fused_row_l2_normalize` & `fused_residual_agop_warp`: Row-wise hypersphere normalization & warping.
  - `fast_gram_accum`, `fast_sym_gram_accum`, `symmetrize_triu_`, `fast_gram_accum_onehot`:
    Zero-temporary in-place `fp64` Gram accumulators (including upper-triangle symmetric updates
    and sparse one-hot `index_add_` accumulation for `K^T Y`).
"""

from __future__ import annotations

import math
import queue
import threading
from typing import Any, Iterator

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = torch.cuda.is_available()
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

# Exact zero-cosine DC baseline of Depth-2 Cho-Saul: k2(0) = k1(1/pi) = 0.48280719...
_K1_ZERO = 1.0 / math.pi
_K2_ZERO = (math.sqrt(1.0 - _K1_ZERO * _K1_ZERO) + _K1_ZERO * (math.pi - math.acos(_K1_ZERO))) / math.pi
_K2_INV_SPAN = 1.0 / (1.0 - _K2_ZERO)


# ==================== Reference PyTorch Implementations (CPU Fallback) ====================


def ref_depth2_cho_saul(c: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    cc = c.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    k1 = (torch.sqrt((1.0 - cc * cc).clamp(min=0.0)) + cc * (math.pi - torch.acos(cc))) / math.pi
    k1c = k1.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    k2 = (torch.sqrt((1.0 - k1c * k1c).clamp(min=0.0)) + k1c * (math.pi - torch.acos(k1c))) / math.pi
    return k2 * scale


def ref_multikernel(
    c: torch.Tensor,
    gamma: float = 1.6,
    alpha_lap: float = 0.55,
    scale: float = 1.0,
) -> torch.Tensor:
    """Reference PyTorch Centered Depth-2 Cho-Saul + Exponential Laplace RBF mixture."""
    cc = c.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    k1 = (torch.sqrt((1.0 - cc * cc).clamp(min=0.0)) + cc * (math.pi - torch.acos(cc))) / math.pi
    k1c = k1.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    k2 = (torch.sqrt((1.0 - k1c * k1c).clamp(min=0.0)) + k1c * (math.pi - torch.acos(k1c))) / math.pi
    k2_centered = (k2 - _K2_ZERO) * _K2_INV_SPAN
    dist = torch.sqrt((2.0 - 2.0 * cc).clamp(min=1e-7))
    lap_zero = math.exp(-gamma * math.sqrt(2.0))
    lap_centered = (torch.exp(-gamma * dist) - lap_zero) / max(1e-6, 1.0 - lap_zero)
    return ((1.0 - alpha_lap) * k2_centered + alpha_lap * lap_centered) * scale


# ==================== Custom Compiled Triton GPU Kernels ====================

if HAS_TRITON:

    @triton.jit
    def _triton_fast_acos(x):
        ax = tl.abs(x)
        ax = tl.minimum(ax, 1.0)
        p = -0.0187293
        p = p * ax + 0.0742610
        p = p * ax - 0.2121144
        p = p * ax + 1.5707288
        ret = tl.sqrt(tl.maximum(0.0, 1.0 - ax)) * p
        return tl.where(x < 0.0, 3.141592653589793 - ret, ret)

    @triton.jit
    def _triton_depth2_cho_saul_elem(c, scale):
        PI = 3.141592653589793
        INV_PI = 0.3183098861837907
        c1 = tl.maximum(-0.999999, tl.minimum(0.999999, c))
        th1 = _triton_fast_acos(c1)
        k1 = (tl.sqrt(tl.maximum(0.0, 1.0 - c1 * c1)) + c1 * (PI - th1)) * INV_PI
        c2 = tl.maximum(-0.999999, tl.minimum(0.999999, k1))
        th2 = _triton_fast_acos(c2)
        k2 = (tl.sqrt(tl.maximum(0.0, 1.0 - c2 * c2)) + c2 * (PI - th2)) * INV_PI
        return k2 * scale

    @triton.jit
    def _triton_multikernel_elem(c, gamma, alpha_lap, k2_zero, k2_inv_span, lap_zero, inv_lap_span, scale):
        PI = 3.141592653589793
        INV_PI = 0.3183098861837907
        c1 = tl.maximum(-0.999999, tl.minimum(0.999999, c))
        th1 = _triton_fast_acos(c1)
        k1 = (tl.sqrt(tl.maximum(0.0, 1.0 - c1 * c1)) + c1 * (PI - th1)) * INV_PI
        c2 = tl.maximum(-0.999999, tl.minimum(0.999999, k1))
        th2 = _triton_fast_acos(c2)
        k2 = (tl.sqrt(tl.maximum(0.0, 1.0 - c2 * c2)) + c2 * (PI - th2)) * INV_PI
        k2_c = (k2 - k2_zero) * k2_inv_span
        dist = tl.sqrt(tl.maximum(1e-7, 2.0 - 2.0 * c1))
        lap_c = (tl.exp(-gamma * dist) - lap_zero) * inv_lap_span
        return ((1.0 - alpha_lap) * k2_c + alpha_lap * lap_c) * scale

    @triton.jit
    def _fused_depth2_cho_saul_kernel(x_ptr, out_ptr, n_elements, scale, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        c = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, _triton_depth2_cho_saul_elem(c, scale), mask=mask)

    @triton.jit
    def _fused_row_l2_norm_kernel(x_ptr, out_ptr, stride_xm, stride_om, n_cols, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, n_cols, BLOCK_N):
            offs = c0 + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            v = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            acc += v * v
        inv_norm = 1.0 / tl.maximum(1e-6, tl.sqrt(tl.sum(acc, axis=0)))
        for c0 in range(0, n_cols, BLOCK_N):
            offs = c0 + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            v = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + row * stride_om + offs, v * inv_norm, mask=mask)

    @triton.jit
    def _fused_gemm_depth2_cho_saul_kernel(
        A_ptr, B_ptr, C_ptr,
        M_rows, N_cols, K_dim,
        stride_am, stride_ak,
        stride_bn, stride_bk,
        stride_cm, stride_cn,
        scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M_rows, BLOCK_M)
        num_pid_n = tl.cdiv(N_cols, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K_dim, BLOCK_K):
            k_idx = k0 + offs_k
            a = tl.load(
                A_ptr + (offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak),
                mask=(offs_m[:, None] < M_rows) & (k_idx[None, :] < K_dim),
                other=0.0,
            )
            b = tl.load(
                B_ptr + (offs_n[None, :] * stride_bn + k_idx[:, None] * stride_bk),
                mask=(offs_n[None, :] < N_cols) & (k_idx[:, None] < K_dim),
                other=0.0,
            )
            acc += tl.dot(a, b, allow_tf32=True)

        out = _triton_depth2_cho_saul_elem(acc, scale)
        tl.store(
            C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn),
            out,
            mask=(offs_m[:, None] < M_rows) & (offs_n[None, :] < N_cols),
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        ],
        key=["K_dim"],
    )
    @triton.jit
    def _fused_gemm_multikernel_kernel(
        A_ptr, B_ptr, C_ptr,
        M_rows, N_cols, K_dim,
        stride_am, stride_ak,
        stride_bn, stride_bk,
        stride_cm, stride_cn,
        gamma, alpha_lap, k2_zero, k2_inv_span, lap_zero, inv_lap_span, scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M_rows, BLOCK_M)
        num_pid_n = tl.cdiv(N_cols, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K_dim, BLOCK_K):
            k_idx = k0 + offs_k
            a = tl.load(
                A_ptr + (offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak),
                mask=(offs_m[:, None] < M_rows) & (k_idx[None, :] < K_dim),
                other=0.0,
            )
            b = tl.load(
                B_ptr + (offs_n[None, :] * stride_bn + k_idx[:, None] * stride_bk),
                mask=(offs_n[None, :] < N_cols) & (k_idx[:, None] < K_dim),
                other=0.0,
            )
            acc += tl.dot(a, b, allow_tf32=True)

        out = _triton_multikernel_elem(acc, gamma, alpha_lap, k2_zero, k2_inv_span, lap_zero, inv_lap_span, scale)
        tl.store(
            C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn),
            out,
            mask=(offs_m[:, None] < M_rows) & (offs_n[None, :] < N_cols),
        )

    @triton.jit
    def _fused_lcn_crelu_kernel(
        conv_ptr, mu_ptr, inv_std_ptr, w_sum_ptr, b_eff_ptr, out_ptr,
        K, S, alpha, n_total,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_total
        KS = K * S
        b = offs // KS
        rem = offs - b * KS
        k = rem // S
        s = rem - k * S
        ms_idx = b * S + s

        c_val = tl.load(conv_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mu_val = tl.load(mu_ptr + ms_idx, mask=mask, other=0.0).to(tl.float32)
        istd_val = tl.load(inv_std_ptr + ms_idx, mask=mask, other=0.0).to(tl.float32)
        ws_val = tl.load(w_sum_ptr + k, mask=mask, other=0.0).to(tl.float32)
        be_val = tl.load(b_eff_ptr + k, mask=mask, other=0.0).to(tl.float32)

        z = (c_val - ws_val * mu_val) * istd_val + be_val
        pos = tl.maximum(0.0, z - alpha)
        neg = tl.maximum(0.0, -z - alpha)

        out_base = b * (2 * KS) + rem
        tl.store(out_ptr + out_base, pos, mask=mask)
        tl.store(out_ptr + out_base + KS, neg, mask=mask)

    @triton.jit
    def _fused_channel_moments_kernel(
        x_ptr, xm_ptr, x2m_ptr,
        C, S, inv_C,
        BLOCK_S: tl.constexpr,
    ):
        """Single-pass coalesced fp16/fp32 channel reduction: computes mean(x) and mean(x^2) in fp32 registers."""
        b = tl.program_id(0)
        pid_s = tl.program_id(1)
        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        s_mask = s_offs < S
        base = b * C * S + s_offs

        s1 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        s2 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for c in range(0, C):
            v = tl.load(x_ptr + base + c * S, mask=s_mask, other=0.0).to(tl.float32)
            s1 += v
            s2 += v * v

        out_offs = b * S + s_offs
        tl.store(xm_ptr + out_offs, s1 * inv_C, mask=s_mask)
        tl.store(x2m_ptr + out_offs, s2 * inv_C, mask=s_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8),
        ],
        key=["M_rows", "K_dim"],
    )
    @triton.jit
    def _fused_sym_cosine_redundancy_top1_kernel(
        L_ptr, Partial_ptr,
        M_rows, K_dim,
        stride_lm, stride_lk,
        stride_ps, stride_pm,
        SPLIT_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M_rows
        offs_k = tl.arange(0, BLOCK_K)
        n_blocks_total = tl.cdiv(M_rows, BLOCK_N)
        n_blocks_per_split = tl.cdiv(n_blocks_total, SPLIT_N)
        n_start_blk = pid_s * n_blocks_per_split
        n_end_blk = tl.minimum(n_blocks_total, n_start_blk + n_blocks_per_split)
        row_max = tl.full((BLOCK_M,), -2.0, dtype=tl.float32)
        for nb in range(n_start_blk, n_end_blk):
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < M_rows
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K_dim, BLOCK_K):
                k_idx = k0 + offs_k
                a = tl.load(
                    L_ptr + (offs_m[:, None] * stride_lm + k_idx[None, :] * stride_lk),
                    mask=m_mask[:, None] & (k_idx[None, :] < K_dim),
                    other=0.0,
                )
                b = tl.load(
                    L_ptr + (offs_n[None, :] * stride_lm + k_idx[:, None] * stride_lk),
                    mask=n_mask[None, :] & (k_idx[:, None] < K_dim),
                    other=0.0,
                )
                acc += tl.dot(a, b, allow_tf32=True)
            valid = m_mask[:, None] & n_mask[None, :] & (offs_m[:, None] != offs_n[None, :])
            acc = tl.where(valid, acc, -2.0)
            row_max = tl.maximum(row_max, tl.max(acc, axis=1))
        tl.store(Partial_ptr + pid_s * stride_ps + offs_m * stride_pm, row_max, mask=m_mask)


# ==================== Public Fast Dispatch API ====================

_TRITON_OK: bool | None = None


def _check_triton_runtime() -> bool:
    global _TRITON_OK
    if _TRITON_OK is not None:
        return _TRITON_OK
    if not HAS_TRITON:
        _TRITON_OK = False
        return False
    try:
        x = torch.zeros(16, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        _fused_depth2_cho_saul_kernel[(1,)](x, out, 16, 1.0, BLOCK_SIZE=16)
        torch.cuda.synchronize()
        _TRITON_OK = True
    except Exception:
        _TRITON_OK = False
    return _TRITON_OK


def fused_row_l2_normalize(X: torch.Tensor) -> torch.Tensor:
    """Single-pass Triton row-wise L2 normalization on CUDA (PyTorch fallback on CPU)."""
    if X.is_cuda and _check_triton_runtime() and X.ndim == 2:
        Xc = X.contiguous()
        out = torch.empty_like(Xc, dtype=torch.float32)
        B, D = Xc.shape
        _fused_row_l2_norm_kernel[(B,)](Xc, out, Xc.stride(0), out.stride(0), D, BLOCK_N=1024)
        return out
    Xf = X.float()
    return Xf / Xf.norm(dim=1, keepdim=True).clamp(min=1e-6)


@torch.no_grad()
def fused_channel_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(mean_c(x), mean_c(x^2))` as fp32 `[B, 1, *sp]` in ONE pass with ZERO `[B, C, *sp]` fp32 cast."""
    B = int(x.shape[0])
    C = int(x.shape[1])
    sp_dims = x.shape[2:]
    S = 1
    for d in sp_dims:
        S *= int(d)

    if x.is_cuda and _check_triton_runtime() and S >= 16:
        xc = x.contiguous()
        xm = torch.empty((B, 1, *sp_dims), device=x.device, dtype=torch.float32)
        x2m = torch.empty((B, 1, *sp_dims), device=x.device, dtype=torch.float32)
        BLOCK_S = 256
        grid = (B, triton.cdiv(S, BLOCK_S))
        _fused_channel_moments_kernel[grid](xc, xm, x2m, C, S, 1.0 / float(max(1, C)), BLOCK_S=BLOCK_S)
        return xm, x2m

    xf = x.float() if x.dtype != torch.float32 else x
    return xf.mean(dim=1, keepdim=True), (xf * xf).mean(dim=1, keepdim=True)


@torch.no_grad()
def fast_gram_accum(
    dst_fp64: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor | None = None,
    exact_fp64: bool = True,
) -> torch.Tensor:
    """In-place `dst_fp64 += A^T @ B` with ZERO temporary `[M, N]` Gram allocation (`addmm_`)."""
    if not exact_fp64 and dst_fp64.device.type == "cuda":
        Af = A.to(dst_fp64.device, dtype=torch.float32)
        Bf = Af if B is None else B.to(dst_fp64.device, dtype=torch.float32)
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            prod = Af.T @ Bf
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        dst_fp64.add_(prod.double())
        return dst_fp64
    Ad = A.to(dst_fp64.device, dtype=torch.float64)
    Bd = Ad if B is None else B.to(dst_fp64.device, dtype=torch.float64)
    dst_fp64.addmm_(Ad.T, Bd)
    return dst_fp64


@torch.no_grad()
def fast_sym_gram_accum(
    dst_fp64: torch.Tensor,
    A: torch.Tensor,
    block_size: int = 2048,
) -> torch.Tensor:
    """Upper-triangle-only in-place symmetric `fp64` Gram accumulation `dst_fp64[triu] += A^T @ A`.

    For large `M` (e.g. `M = 12,288..24,576`), computes only the upper block triangle (`j >= i`),
    cutting fp64 FLOPs and HBM writes nearly in half with ZERO temporary `[M, M]` allocation.
    Call `symmetrize_triu_(dst_fp64)` once before solving!
    """
    M = int(dst_fp64.shape[0])
    Ad = A.to(dst_fp64.device, dtype=torch.float64)
    if M <= block_size:
        dst_fp64.addmm_(Ad.T, Ad)
        return dst_fp64
    for i in range(0, M, block_size):
        ie = min(M, i + block_size)
        Ai_t = Ad[:, i:ie].T
        for j in range(i, M, block_size):
            je = min(M, j + block_size)
            dst_fp64[i:ie, j:je].addmm_(Ai_t, Ad[:, j:je])
    return dst_fp64


@torch.no_grad()
def symmetrize_triu_(mat: torch.Tensor, block_size: int = 2048) -> torch.Tensor:
    """Mirror upper triangle of a square matrix onto its lower triangle in-place (zero full-matrix copy)."""
    M = int(mat.shape[0])
    for i in range(0, M, block_size):
        ie = min(M, i + block_size)
        # Diagonal block: copy strict upper triangle to lower triangle
        blk = mat[i:ie, i:ie]
        r_idx, c_idx = torch.triu_indices(ie - i, ie - i, offset=1, device=mat.device)
        blk[c_idx, r_idx] = blk[r_idx, c_idx]
        for j in range(ie, M, block_size):
            je = min(M, j + block_size)
            mat[j:je, i:ie].copy_(mat[i:ie, j:je].T)
    return mat


@torch.no_grad()
def fast_gram_accum_onehot(
    dst_fp64: torch.Tensor,
    K_block: torch.Tensor,
    y_long: torch.Tensor,
) -> torch.Tensor:
    """Exact in-place `dst_fp64 += K_block^T @ one_hot(y_long)` via sparse `index_add_` (zero `Y_oh` GEMM)."""
    dst_fp64.index_add_(1, y_long.to(dst_fp64.device, dtype=torch.long), K_block.to(dst_fp64.device, dtype=torch.float64).T)
    return dst_fp64


@torch.no_grad()
def fused_residual_agop_warp(
    Z: torch.Tensor,
    U_scaled: torch.Tensor | None,
    beta: float,
) -> torch.Tensor:
    """Normalize Z onto the unit sphere and apply `norm(z + beta * (z @ U_s) @ U_s^T)` in fp32."""
    Zn = fused_row_l2_normalize(Z.float())
    b = float(beta)
    if U_scaled is None or b <= 1e-6:
        return Zn
    Us = U_scaled.to(Zn.device, dtype=torch.float32)
    Zp = Zn + b * ((Zn @ Us) @ Us.T)
    return fused_row_l2_normalize(Zp)


def fused_depth2_cho_saul(c: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Single-pass fused Triton Depth-2 Cho-Saul kernel on CUDA (PyTorch fallback on CPU)."""
    if c.is_cuda and _check_triton_runtime():
        c_cont = c.contiguous()
        out = torch.empty_like(c_cont, dtype=torch.float32)
        n = c_cont.numel()
        _fused_depth2_cho_saul_kernel[(triton.cdiv(n, 1024),)](c_cont, out, n, float(scale), BLOCK_SIZE=1024)
        return out
    return ref_depth2_cho_saul(c, scale=scale)


def fused_gemm_depth2_cho_saul(X: torch.Tensor, L: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """L2-swizzled Tensor-Core GEMM `X @ L.T` + Depth-2 Cho-Saul epilogue in ONE Triton kernel."""
    B, D = X.shape
    M, D2 = L.shape
    assert D == D2
    if X.is_cuda and L.is_cuda and _check_triton_runtime() and B >= 16 and M >= 16:
        Xc = X.contiguous()
        Lc = L.contiguous()
        if Xc.dtype != Lc.dtype:
            Lc = Lc.to(Xc.dtype)
        out = torch.empty((B, M), device=X.device, dtype=torch.float32)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(B, BM) * triton.cdiv(M, BN),)
        _fused_gemm_depth2_cho_saul_kernel[grid](
            Xc, Lc, out,
            B, M, D,
            Xc.stride(0), Xc.stride(1),
            Lc.stride(0), Lc.stride(1),
            out.stride(0), out.stride(1),
            float(scale),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_SIZE_M=8,
            num_warps=4, num_stages=3,
        )
        return out
    return ref_depth2_cho_saul(X.float() @ L.float().T, scale=scale)


def fused_gemm_multikernel(
    X: torch.Tensor,
    L: torch.Tensor,
    gamma: float = 1.6,
    alpha_lap: float = 0.55,
    scale: float = 1.0,
) -> torch.Tensor:
    """Autotuned L2-swizzled Tensor-Core GEMM `X @ L.T` + Centered Depth-2 Cho-Saul & Laplace RBF."""
    B, D = X.shape
    M, D2 = L.shape
    assert D == D2
    if X.is_cuda and L.is_cuda and _check_triton_runtime() and B >= 16 and M >= 16:
        Xc = X.contiguous()
        Lc = L.contiguous()
        if Xc.dtype != Lc.dtype:
            Lc = Lc.to(Xc.dtype)
        out = torch.empty((B, M), device=X.device, dtype=torch.float32)
        lap_zero = math.exp(-gamma * math.sqrt(2.0))
        inv_lap_span = 1.0 / max(1e-6, 1.0 - lap_zero)
        grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]) * triton.cdiv(M, meta["BLOCK_N"]),)
        _fused_gemm_multikernel_kernel[grid](
            Xc, Lc, out,
            B, M, D,
            Xc.stride(0), Xc.stride(1),
            Lc.stride(0), Lc.stride(1),
            out.stride(0), out.stride(1),
            float(gamma), float(alpha_lap), float(_K2_ZERO), float(_K2_INV_SPAN), float(lap_zero), float(inv_lap_span), float(scale),
        )
        return out
    return ref_multikernel(X.float() @ L.float().T, gamma=gamma, alpha_lap=alpha_lap, scale=scale)


def fused_lcn_crelu(
    conv_out: torch.Tensor,
    mu: torch.Tensor,
    inv_std: torch.Tensor,
    w_sum: torch.Tensor,
    b_eff: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Single-pass LCN + polarity-split CReLU (`[B, K, *sp] -> [B, 2K, *sp]`)."""
    orig_shape = conv_out.shape
    B = int(orig_shape[0])
    K = int(orig_shape[1])
    sp_dims = orig_shape[2:]
    S = 1
    for d in sp_dims:
        S *= int(d)

    if conv_out.is_cuda and _check_triton_runtime() and B * K * S >= 1024:
        c_cont = conv_out.contiguous()
        mu_c = mu.contiguous()
        istd_c = inv_std.contiguous()
        ws_c = w_sum.reshape(K).float().contiguous()
        be_c = b_eff.reshape(K).float().contiguous()
        out = torch.empty((B, 2 * K, *sp_dims), device=conv_out.device, dtype=c_cont.dtype)
        n_total = B * K * S
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_total, BLOCK_SIZE),)
        _fused_lcn_crelu_kernel[grid](
            c_cont, mu_c, istd_c, ws_c, be_c, out,
            K, S, float(alpha), n_total, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

    ws_v = w_sum.reshape(1, K, *([1] * len(sp_dims))).to(dtype=torch.float32)
    be_v = b_eff.reshape(1, K, *([1] * len(sp_dims))).to(dtype=torch.float32)
    z = (conv_out.float() - ws_v * mu.float()) * inv_std.float() + be_v
    out = torch.empty((B, 2 * K, *sp_dims), device=conv_out.device, dtype=conv_out.dtype)
    out[:, :K].copy_(torch.relu(z - float(alpha)))
    out[:, K:].copy_(torch.relu(-z - float(alpha)))
    return out


def fused_sym_cosine_redundancy_top1(L: torch.Tensor) -> torch.Tensor:
    """O(M)-VRAM exact off-diagonal max cosine redundancy `max_{j != i} (L[i] . L[j])`."""
    M, D = L.shape
    if M <= 1:
        return torch.full((M,), -2.0, device=L.device, dtype=torch.float32)
    if L.is_cuda and _check_triton_runtime() and M >= 64 and D >= 32:
        Lh = L.half().contiguous() if (L.dtype != torch.float16 or not L.is_contiguous()) else L
        split_n = 4 if M >= 1024 else 2
        partial = torch.full((split_n, M), -2.0, device=L.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), split_n)
        _fused_sym_cosine_redundancy_top1_kernel[grid](
            Lh, partial, M, D,
            Lh.stride(0), Lh.stride(1),
            partial.stride(0), partial.stride(1),
            SPLIT_N=split_n,
        )
        return partial.max(dim=0).values

    Lf = L.float()
    max_sim = torch.full((M,), -2.0, device=L.device, dtype=torch.float32)
    for s in range(0, M, 1024):
        e = min(M, s + 1024)
        sim_b = Lf[s:e] @ Lf.T
        ar = torch.arange(e - s, device=L.device)
        sim_b[ar, ar + s] = -2.0
        max_sim[s:e] = sim_b.max(dim=1).values
    return max_sim


class AsyncBatchPrefetcher:
    """Overlaps CPU batch decoding/Parquet reads + pinned non-blocking H2D copy behind GPU compute.

    Yields `(X_dev, y_dev)` pairs on `device` while a background daemon thread prefetches up to
    `prefetch_batches` ahead on a dedicated CUDA copy stream. Falls back transparently to
    zero-overhead direct iteration on CPU or when `enabled=False`.
    """

    def __init__(
        self,
        stream_iter: Any,
        device: torch.device,
        prefetch_batches: int = 2,
        enabled: bool = True,
    ) -> None:
        self.stream_iter = stream_iter
        self.device = device
        self.prefetch_batches = max(1, int(prefetch_batches))
        self.enabled = bool(enabled) and (device.type == "cuda")

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if not self.enabled:
            for X_b, y_b in self.stream_iter:
                yield X_b, y_b
            return

        dev = self.device
        copy_stream = torch.cuda.Stream(device=dev)
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_batches)
        stop_ev = threading.Event()
        sentinel = object()

        def _worker() -> None:
            try:
                for X_b, y_b in self.stream_iter:
                    if stop_ev.is_set():
                        break
                    if X_b.device.type == "cpu":
                        if not X_b.is_pinned():
                            X_b = X_b.pin_memory()
                        if y_b.device.type == "cpu" and not y_b.is_pinned():
                            y_b = y_b.pin_memory()
                        with torch.cuda.stream(copy_stream):
                            X_gpu = X_b.to(dev, non_blocking=True)
                            y_gpu = y_b.to(dev, dtype=torch.long, non_blocking=True)
                            ready_ev = copy_stream.record_event()
                    else:
                        X_gpu = X_b.to(dev)
                        y_gpu = y_b.to(dev, dtype=torch.long)
                        ready_ev = None
                    while not stop_ev.is_set():
                        try:
                            q.put((X_gpu, y_gpu, ready_ev), timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                q.put(exc)
            finally:
                try:
                    q.put(sentinel, timeout=0.5)
                except queue.Full:
                    pass

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                X_gpu, y_gpu, ready_ev = item
                if ready_ev is not None:
                    cur = torch.cuda.current_stream(dev)
                    cur.wait_event(ready_ev)
                    X_gpu.record_stream(cur)
                    y_gpu.record_stream(cur)
                yield X_gpu, y_gpu
        finally:
            stop_ev.set()
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=2.0)
