"""Marulho — Zero-Backpropagation Closed-Form Spectral Operator Machine.

Closed-form, zero-backpropagation library for 2D vision, 1D/2D audio, and
analytic continual learning:

  - `MarulhoMachine`: Unified 1D/2D closed-form spectral hierarchy
    (`ColorZCAPatchBank` / `TemporalZCAPatchBank` -> `MarulhoStage` [`HybridDiscCh` + LCN-CReLU
    + `CovStage`] -> `StageSoftZCA` -> `MarulhoMultiKernelHead` [`PerStageAGOPMetric` + Triton]).
  - `MarulhoContinualMachine`: Memory-accounted continual learner (`frozen_t0` /
    `progressive_procrustes`) with Subspace Orthogonal Procrustes alignment.
  - Core primitives: `StageSoftZCA`, `PerStageAGOPMetric`, `LowRankRFM`, `RFMFeatureLearner`,
    `AGOPOperator`, `RidgeAssociator`, `SparseRoutedMemory`, and custom Triton GPU kernels
    (`fused_gemm_multikernel`, `fused_lcn_crelu`, `fused_channel_moments`,
    `fast_sym_gram_accum`, `fast_gram_accum_onehot`, `AsyncBatchPrefetcher`).
"""

__version__ = "0.1.0"


def provenance() -> dict[str, object]:
    """Return runtime and git provenance metadata for benchmark JSON logs."""
    import datetime
    import os
    import platform
    import subprocess
    import torch

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git_commit = None
    git_dirty = None
    git_status_short: list[str] | None = None
    try:
        git_commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        status = (
            subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        git_dirty = bool(status)
        git_status_short = status.splitlines()[:20] if status else []
    except Exception:
        pass
    return {
        "marulho_version": __version__,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_status_short": git_status_short,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

from marulho.agop import (
    AGOPOperator,
    LowRankRFM,
    PerStageAGOPMetric,
    RFMFeatureLearner,
    make_aligned_view_pair,
    make_aug_view_2d,
    make_deterministic_views,
    make_multiview_pair,
    make_specaug_view,
)
from marulho.associator import (
    RidgeAssociator,
    apply_procrustes,
    cross_modal_cca,
    procrustes_align,
)
from marulho.continual import (
    MarulhoContinualMachine,
    apply_subspace_procrustes,
    rotate_ridge_orthogonal,
    subspace_orthogonal_procrustes,
)
from marulho.head import MarulhoMultiKernelHead
from marulho.kernels import (
    AsyncBatchPrefetcher,
    fast_gram_accum,
    fast_gram_accum_onehot,
    fast_sym_gram_accum,
    fused_channel_moments,
    fused_depth2_cho_saul,
    fused_gemm_depth2_cho_saul,
    fused_gemm_multikernel,
    fused_lcn_crelu,
    fused_residual_agop_warp,
    fused_row_l2_normalize,
    fused_sym_cosine_redundancy_top1,
    symmetrize_triu_,
)
from marulho.machine import MarulhoMachine
from marulho.sparse_memory import SparseRoutedMemory
from marulho.stage import MarulhoStage
from marulho.stems import ColorZCAPatchBank, TemporalZCAPatchBank
from marulho.whitening import StageSoftZCA

__all__ = [
    "__version__",
    "AGOPOperator",
    "AsyncBatchPrefetcher",
    "ColorZCAPatchBank",
    "LowRankRFM",
    "MarulhoContinualMachine",
    "MarulhoMachine",
    "MarulhoMultiKernelHead",
    "MarulhoStage",
    "PerStageAGOPMetric",
    "RFMFeatureLearner",
    "RidgeAssociator",
    "SparseRoutedMemory",
    "StageSoftZCA",
    "TemporalZCAPatchBank",
    "apply_procrustes",
    "apply_subspace_procrustes",
    "cross_modal_cca",
    "fast_gram_accum",
    "fast_gram_accum_onehot",
    "fast_sym_gram_accum",
    "fused_channel_moments",
    "fused_depth2_cho_saul",
    "fused_gemm_depth2_cho_saul",
    "fused_gemm_multikernel",
    "fused_lcn_crelu",
    "fused_residual_agop_warp",
    "fused_row_l2_normalize",
    "fused_sym_cosine_redundancy_top1",
    "make_aligned_view_pair",
    "make_aug_view_2d",
    "make_deterministic_views",
    "make_multiview_pair",
    "make_specaug_view",
    "procrustes_align",
    "provenance",
    "rotate_ridge_orthogonal",
    "subspace_orthogonal_procrustes",
    "symmetrize_triu_",
]
