"""Standalone verification suite for Marulho (Paper-1 pure zero-backprop machine)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _synth_rgb(n: int = 80, n_cls: int = 6, size: int = 32, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, 3, size, size, generator=g) * 0.25
    y = torch.arange(n) % n_cls
    step = max(2, (size - 8) // max(1, n_cls))
    for c in range(n_cls):
        m = y == c
        r0 = min(size - 8, 2 + c * step)
        X[m, c % 3, r0 : r0 + 8, r0 : r0 + 8] += 0.70
    return X.clamp(0.0, 1.0), y


def test_package_clean_top_level_import() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import marulho; assert hasattr(marulho, 'MarulhoMachine') and hasattr(marulho, 'MarulhoContinualMachine')"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Top-level import check failed: {proc.stderr}"


def test_online_ridge_exact_equivalence() -> None:
    from marulho import RidgeAssociator

    g = torch.Generator().manual_seed(1)
    X = torch.randn(120, 16, generator=g)
    W_true = torch.randn(16, 6, generator=g)
    Y = X @ W_true + 0.05 * torch.randn(120, 6, generator=g)

    r_batch = RidgeAssociator(16, 6, lam=0.1, device="cpu")
    r_batch.observe(X, Y)
    r_batch.solve()
    r_stream = RidgeAssociator(16, 6, lam=0.1, device="cpu")
    for s in range(0, 120, 20):
        r_stream.observe(X[s : s + 20], Y[s : s + 20])
    r_stream.solve()
    assert float((r_batch.predict(X) - r_stream.predict(X)).abs().max().item()) < 1e-5


def test_procrustes_align_and_subspace_orthogonality() -> None:
    from marulho import apply_procrustes, apply_subspace_procrustes, procrustes_align, subspace_orthogonal_procrustes

    g = torch.Generator().manual_seed(2)
    X = torch.randn(80, 24, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(24, 24, generator=g))
    Y = X @ Q
    m = procrustes_align(X[:50], Y[:50])
    assert float((apply_procrustes(X[50:], m) - Y[50:]).abs().max().item()) < 1e-4

    rot = subspace_orthogonal_procrustes(X[:50], Y[:50], max_rank=24)
    Y_hat = apply_subspace_procrustes(X[50:], rot, l2_normalize=False)
    assert float((Y_hat - Y[50:]).abs().max().item()) < 1e-3


def test_lowrank_rfm_recovers_nonlinear_subspace() -> None:
    from marulho import LowRankRFM

    g = torch.Generator().manual_seed(3)
    Q, _ = torch.linalg.qr(torch.randn(32, 4, generator=g))
    X = torch.randn(600, 32, generator=g)
    Z = X @ Q
    Y = (Z[:, 0] * Z[:, 1] + 0.5 * torch.sin(1.2 * Z[:, 2])).unsqueeze(1)
    rfm = LowRankRFM(d_in=32, rank=8, kernel="laplace", reg=1e-3, n_iters=3, max_landmarks=400, device="cpu", seed=0)
    rfm.fit(X[:500], Y[:500], X_val=X[500:550], Y_val=Y[500:550])
    pred = rfm.predict(X[550:])
    r2 = 1.0 - float((pred - Y[550:]).pow(2).sum().item() / (Y[550:] - Y[550:].mean()).pow(2).sum().clamp(min=1e-8).item())
    rfm_iso = LowRankRFM(d_in=32, rank=8, kernel="laplace", reg=1e-3, n_iters=0, max_landmarks=400, device="cpu", seed=0)
    rfm_iso.fit(X[:500], Y[:500], X_val=X[500:550], Y_val=Y[500:550])
    pred_iso = rfm_iso.predict(X[550:])
    r2_iso = 1.0 - float((pred_iso - Y[550:]).pow(2).sum().item() / (Y[550:] - Y[550:].mean()).pow(2).sum().clamp(min=1e-8).item())
    assert r2 >= 0.70 and r2 > r2_iso + 0.15, f"LowRankRFM R^2={r2:.4f} vs iso={r2_iso:.4f}"


def test_sparse_routed_memory_zero_forgetting_and_reload() -> None:
    from marulho import SparseRoutedMemory

    g = torch.Generator().manual_seed(4)
    K = torch.nn.functional.normalize(torch.randn(200, 32, generator=g), dim=1)
    V = torch.randn(200, 8, generator=g)
    mem = SparseRoutedMemory(d_key=32, d_val=8, n_buckets=8, max_buckets=32, device="cpu", seed=0)
    ids1 = mem.insert(K[:100], V[:100])
    mem.insert(K[100:], V[100:])
    hits = mem.retrieve(K[:20], top_k=1)
    assert all(h[0]["id"] == ids1[i] for i, h in enumerate(hits)), "Recall@1 failed after continual insert"
    pred1 = mem.predict(K[:20])
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "mem.pt")
        mem.save(p)
        mem2 = SparseRoutedMemory.load(p, device="cpu")
        pred2 = mem2.predict(K[:20])
        assert float((pred1 - pred2).abs().max().item()) < 1e-5


def test_fused_lcn_crelu_parity() -> None:
    from marulho import fused_lcn_crelu

    g = torch.Generator().manual_seed(5)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    conv_out = torch.randn(4, 16, 12, 12, generator=g).to(dev)
    mu = torch.randn(4, 1, 12, 12, generator=g).to(dev)
    inv_std = torch.rand(4, 1, 12, 12, generator=g).to(dev) + 0.5
    w_sum = torch.randn(16, generator=g).to(dev)
    b = torch.randn(16, generator=g).to(dev)
    out = fused_lcn_crelu(conv_out, mu, inv_std, w_sum, b, alpha=0.25)
    z = (conv_out.float() - w_sum.view(1, -1, 1, 1) * mu) * inv_std + b.view(1, -1, 1, 1)
    ref = torch.cat([torch.relu(z - 0.25), torch.relu(-z - 0.25)], dim=1)
    assert float((out.float() - ref).abs().max().item()) < 1e-4


def test_marulho_2d_discriminative_soft_zca_tta6_and_reload() -> None:
    from marulho import MarulhoMachine

    X, y = _synth_rgb(n=90, n_cls=6, size=32, seed=11)
    X_tr, y_tr, X_te, y_te = X[:72], y[:72], X[72:], y[72:]
    m = MarulhoMachine(
        modality="vision_2d",
        input_size=32,
        v1_stride=1,
        k_v1_fine=16,
        k_v1_mid=12,
        stage_c_pca=(8, 8, 8, 8),
        stage_filters=(16, 16, 16, 12),
        cov_dim=8,
        hub_dim=24,
        split_cov_stage=True,
        rich_pyramid=True,
        use_soft_zca=True,
        soft_zca_rank=16,
        device="cpu",
        seed=0,
    )
    info = m.fit_discriminative_hierarchy(X_tr, y_tr, num_classes=6, n_fit_images=72, n_sup_images=72, disc_frac=0.75, batch_size=36)
    assert info["stage_mode"] == "disc_svd" and m.n_stage_outputs == 6
    m.fit_classifier(X_tr, y_tr, num_classes=6, metric_mode="supervised_agop", n_views=2, max_landmarks=48, agop_rank=16, gamma=0.45, alpha_lap=0.55, batch_size=36)
    lg_2v = m.predict_logits(X_te, n_views=2, batch_size=18)
    lg_6v = m.predict_logits_tta6(X_te, batch_size=18, pad=2)
    assert float((lg_2v.argmax(1) == y_te).float().mean().item()) >= 0.75

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "marulho_2d.pt")
        m.save(p)
        m2 = MarulhoMachine.load(p, device="cpu")
        assert float((lg_2v - m2.predict_logits(X_te, n_views=2, batch_size=18)).abs().max().item()) <= 1e-4
        assert float((lg_6v - m2.predict_logits_tta6(X_te, batch_size=18, pad=2)).abs().max().item()) <= 1e-4


def test_marulho_1d_discriminative_split_cov_and_reload() -> None:
    from marulho import MarulhoMachine

    g = torch.Generator().manual_seed(12)
    X = torch.randn(72, 12, 32, generator=g) * 0.25
    y = torch.arange(72) % 6
    for c in range(6):
        X[y == c, 2 * c : 2 * c + 2, 4 * c : 4 * c + 8] += 1.5
    X_tr, y_tr, X_te, y_te = X[:54], y[:54], X[54:], y[54:]

    m = MarulhoMachine(
        modality="sequence_1d",
        input_size=32,
        in_channels=12,
        k_v1_fine=16,
        k_v1_mid=12,
        stage_c_pca=(8, 8, 8),
        stage_filters=(16, 16, 12),
        cov_dim=8,
        hub_dim=24,
        split_cov_stage=True,
        use_soft_zca=True,
        soft_zca_rank=16,
        device="cpu",
        seed=0,
    )
    info = m.fit_discriminative_hierarchy(X_tr, y_tr, num_classes=6, n_fit_images=54, n_sup_images=54, disc_frac=0.75, batch_size=27)
    assert info["stage_mode"] == "disc_svd" and m.n_stage_outputs == 5
    m.fit_classifier(X_tr, y_tr, num_classes=6, metric_mode="supervised_agop", n_views=1, max_landmarks=40, agop_rank=16, gamma=0.45, alpha_lap=0.55, batch_size=27)
    lg = m.predict_logits(X_te, n_views=1, batch_size=18)
    assert float((lg.argmax(1) == y_te).float().mean().item()) >= 0.80

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "marulho_1d.pt")
        m.save(p)
        m2 = MarulhoMachine.load(p, device="cpu")
        assert float((lg - m2.predict_logits(X_te, n_views=1, batch_size=18)).abs().max().item()) <= 1e-4


def test_jl_sketched_agop_high_num_classes() -> None:
    from marulho import PerStageAGOPMetric

    g = torch.Generator().manual_seed(13)
    N, D, C_cls = 320, 48, 200
    Z = torch.randn(N, D, generator=g)
    y = torch.arange(N) % C_cls
    for c in range(150, C_cls):
        Z[y == c, (c - 150) % 10] += 3.0
    metric = PerStageAGOPMetric(device="cpu", seed=0)
    info = metric.fit_supervised([Z], y, num_classes=C_cls, tr_idx=torch.arange(260), val_idx=torch.arange(260, N), rank=16, n_iters=1, max_landmarks=128)
    assert len(metric.U_list) == 1 and metric.U_list[0] is not None and torch.isfinite(metric.U_list[0]).all()
    assert len(info["betas"]) == 1


def test_streaming_nystrom_eval_return_logits_and_reload() -> None:
    from marulho import MarulhoMachine

    X, y = _synth_rgb(n=80, n_cls=6, size=32, seed=14)
    X_tr, y_tr, X_va, y_va = X[:60], y[:60], X[60:], y[60:]
    m = MarulhoMachine(
        modality="vision_2d",
        input_size=32,
        v1_stride=1,
        k_v1_fine=16,
        k_v1_mid=12,
        stage_c_pca=(8, 8, 8, 8),
        stage_filters=(16, 16, 16, 12),
        cov_dim=8,
        hub_dim=24,
        split_cov_stage=True,
        use_soft_zca=True,
        soft_zca_rank=16,
        device="cpu",
        seed=0,
    )
    m.fit_unsupervised(X_tr, n_fit_images=60, batch_size=30)

    def _stream():
        for s in range(0, len(X_tr), 15):
            yield X_tr[s : s + 15], y_tr[s : s + 15]

    info = m.fit_classifier_from_stream(
        _stream, cal_X=X_tr, cal_y=y_tr, num_classes=6, val_X=X_va, val_y=y_va,
        metric_mode="isotropic", with_flip=True, max_landmarks=32, gamma=0.45, alpha_lap=0.55,
        lams=(0.01,), batch_size=20, log_every=0,
    )
    assert info["n_stream_samples"] == len(X_tr)
    ev = m.eval_stream_topk([(X_va[:10], y_va[:10]), (X_va[10:], y_va[10:])], with_flip=True, topk=(1, 5), return_logits=True)
    assert ev["n_samples"] == len(X_va) and ev["top5"] >= ev["top1"] >= 0.75
    assert ev["logits"].shape == (len(X_va), 6) and ev["targets"].shape == (len(X_va),)

    lg_pre = m.predict_logits(X_va, n_views=2, batch_size=20)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "stream.pt")
        m.save(p)
        m2 = MarulhoMachine.load(p, device="cpu")
        assert float((lg_pre - m2.predict_logits(X_va, n_views=2, batch_size=20)).abs().max().item()) <= 1e-4


def test_fit_conv_agop_with_soft_zca_no_nameerror() -> None:
    from marulho import MarulhoMachine

    X, y = _synth_rgb(n=48, n_cls=4, size=32, seed=15)
    for method in ("fit_conv_agop", "fit_local_supervised"):
        m = MarulhoMachine(
            modality="vision_2d", input_size=32, v1_stride=1, k_v1_fine=12, k_v1_mid=8,
            stage_c_pca=(6, 6, 6, 6), stage_filters=(12, 12, 12, 8), cov_dim=6, hub_dim=16,
            use_soft_zca=True, soft_zca_rank=12, device="cpu", seed=0,
        )
        getattr(m, method)(X, y, num_classes=4, n_fit_images=48, batch_size=24)
        assert m.soft_zca is not None and bool(m.soft_zca.state_dict())


def test_continual_frozen_t0_task0_only_and_zero_replay_reload() -> None:
    from marulho import MarulhoContinualMachine

    X, y = _synth_rgb(n=72, n_cls=6, size=32, seed=16)
    cl = MarulhoContinualMachine(
        modality="vision_2d",
        input_size=32,
        total_classes=6,
        mode="frozen_t0",
        n_fit_init=24,
        primal_dim=64,
        lam=1.0,
        batch_size=16,
        compact_memory=True,
        backbone_kwargs={
            "v1_stride": 1, "k_v1_fine": 12, "k_v1_mid": 8,
            "stage_c_pca": (6, 6, 6, 6), "stage_filters": (12, 12, 12, 8),
            "cov_dim": 6, "hub_dim": 16,
        },
        device="cpu",
        seed=0,
    )
    m0 = (y == 0) | (y == 1)
    cl.observe_task(X[m0], y[m0], class_range=(0, 2))
    v1_t0 = cl.backbone.bank_fine.w_eff.detach().clone()
    st_t0 = [s.w_eff.detach().clone() for s in cl.backbone.stages if s.w_eff is not None]
    assert cl.backbone.anchor_buffer is None

    for c_lo, c_hi in ((2, 4), (4, 6)):
        mt = (y >= c_lo) & (y < c_hi)
        cl.observe_task(X[mt], y[mt], class_range=(c_lo, c_hi))
        assert torch.equal(cl.backbone.bank_fine.w_eff, v1_t0)
        for s_orig, st_obj in zip(st_t0, [s for s in cl.backbone.stages if s.w_eff is not None]):
            assert torch.equal(st_obj.w_eff, s_orig)

    assert not hasattr(cl, "stored_tr_chunks")
    rep = cl.memory_report()
    assert rep["labeled_replay_samples"] == 0 and rep["unlabeled_anchor_samples"] == 0

    lg = cl.predict_logits(X[:16])
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "cl.pt")
        cl.save(p)
        cl2 = MarulhoContinualMachine.load(p, device="cpu")
        assert float((lg - cl2.predict_logits(X[:16])).abs().max().item()) <= 1e-4


def test_fused_channel_moments_parity() -> None:
    from marulho import fused_channel_moments

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(17)
    x_f = torch.randn(4, 32, 24, 24, generator=g).to(dev)
    for x in ([x_f, x_f.half()] if dev == "cuda" else [x_f]):
        xm, x2m = fused_channel_moments(x)
        xf = x.float()
        ref_m = xf.mean(dim=1, keepdim=True)
        ref_2m = (xf * xf).mean(dim=1, keepdim=True)
        assert float((xm - ref_m).abs().max().item()) < 1e-4
        assert float((x2m - ref_2m).abs().max().item()) < 1e-3


def test_fast_sym_gram_and_onehot_exact_parity() -> None:
    from marulho import fast_gram_accum_onehot, fast_sym_gram_accum, symmetrize_triu_

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(18)
    K1 = torch.randn(64, 150, generator=g).to(dev)
    K2 = torch.randn(48, 150, generator=g).to(dev)
    y1 = torch.randint(0, 20, (64,), generator=g).to(dev)
    y2 = torch.randint(0, 20, (48,), generator=g).to(dev)

    G_sym = torch.zeros((150, 150), dtype=torch.float64, device=dev)
    fast_sym_gram_accum(G_sym, K1, block_size=64)
    fast_sym_gram_accum(G_sym, K2, block_size=64)
    symmetrize_triu_(G_sym, block_size=64)
    G_ref = K1.double().T @ K1.double() + K2.double().T @ K2.double()
    assert float((G_sym - G_ref).abs().max().item()) < 1e-10

    Y_acc = torch.zeros((150, 20), dtype=torch.float64, device=dev)
    fast_gram_accum_onehot(Y_acc, K1, y1)
    fast_gram_accum_onehot(Y_acc, K2, y2)
    Y_ref = (
        K1.double().T @ torch.nn.functional.one_hot(y1, 20).double()
        + K2.double().T @ torch.nn.functional.one_hot(y2, 20).double()
    )
    assert float((Y_acc - Y_ref).abs().max().item()) < 1e-10


def test_modality_neutral_stem_kwargs_and_zero_legacy_exports() -> None:
    import marulho
    from marulho import MarulhoMachine

    assert marulho.__version__ == "0.1.0"
    assert not any("GOC" in sym for sym in marulho.__all__), "Legacy GOC symbol leaked into marulho.__all__"
    assert "HubAndSpokeBridge" not in marulho.__all__
    m = MarulhoMachine(
        modality="vision_2d",
        input_size=32,
        stem_stride=2,
        stem_patch_sizes=(3, 5),
        stem_filters_fine=16,
        stem_filters_mid=12,
        stage_c_pca=(6, 6, 6, 6),
        stage_filters=(12, 12, 12, 8),
        device="cpu",
        seed=0,
    )
    assert m.stem_stride == 2 and m.stem_patch_sizes == (3, 5)
    assert m.stem_filters_fine == 16 and m.stem_filters_mid == 12


def test_async_batch_prefetcher_exact_parity() -> None:
    from marulho import AsyncBatchPrefetcher, MarulhoMachine

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, y = _synth_rgb(n=72, n_cls=6, size=32, seed=19)
    X_tr, y_tr, X_va, y_va = X[:48], y[:48], X[48:], y[48:]

    # Direct prefetcher parity + early-stop cleanliness
    batches = [(X_tr[s : s + 16], y_tr[s : s + 16]) for s in range(0, len(X_tr), 16)]
    got = [(xb.cpu(), yb.cpu()) for xb, yb in AsyncBatchPrefetcher(iter(batches), torch.device(dev), prefetch_batches=2, enabled=True)]
    assert len(got) == len(batches)
    for (xa, ya), (xb, yb) in zip(batches, got):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    # Early break must shut down worker thread cleanly without hanging
    for _xb, _yb in AsyncBatchPrefetcher(iter(batches), torch.device(dev), prefetch_batches=2, enabled=True):
        break

    # End-to-end streaming fit + eval parity: prefetch=True vs prefetch=False
    m = MarulhoMachine(
        modality="vision_2d", input_size=32, stem_stride=1,
        stem_filters_fine=16, stem_filters_mid=12,
        stage_c_pca=(8, 8, 8, 8), stage_filters=(16, 16, 16, 12),
        cov_dim=8, hub_dim=24, split_cov_stage=True, use_soft_zca=True, soft_zca_rank=16,
        device=dev, seed=0,
    )
    m.fit_unsupervised(X_tr, n_fit_images=48, batch_size=24)

    def _st():
        for s in range(0, len(X_tr), 16):
            yield X_tr[s : s + 16], y_tr[s : s + 16]

    m.fit_classifier_from_stream(_st, cal_X=X_tr, cal_y=y_tr, num_classes=6, metric_mode="isotropic", max_landmarks=24, lams=(0.01,), batch_size=24, log_every=0, prefetch=False)
    ev_sync = m.eval_stream_topk([(X_va[:12], y_va[:12]), (X_va[12:], y_va[12:])], return_logits=True, prefetch=False)
    m.fit_classifier_from_stream(_st, cal_X=X_tr, cal_y=y_tr, num_classes=6, metric_mode="isotropic", max_landmarks=24, lams=(0.01,), batch_size=24, log_every=0, prefetch=True)
    ev_async = m.eval_stream_topk([(X_va[:12], y_va[:12]), (X_va[12:], y_va[12:])], return_logits=True, prefetch=True)
    assert float((ev_sync["logits"].float() - ev_async["logits"].float()).abs().max().item()) < 1e-3
    assert ev_sync["top1"] == ev_async["top1"]


def test_benchmark_scripts_import_cleanly() -> None:
    import importlib

    for mod in (
        "experiments._datasets",
        "experiments.bench_continual_byte_matched",
        "experiments.bench_imagenet1k_single_branch",
        "experiments.bench_vision_ablations_and_acil",
        "experiments.bench_imagenet1k_dual_and_4domain",
        "experiments.bench_paper1_reviewer_controls",
    ):
        importlib.import_module(mod)


def test_import_does_not_mutate_tf32_and_provenance() -> None:
    import subprocess
    import marulho

    # Importing marulho in a fresh process must not mutate global TF32 settings
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; "
                "torch.backends.cuda.matmul.allow_tf32 = False; "
                "torch.backends.cudnn.allow_tf32 = False; "
                "import marulho; "
                "assert torch.backends.cuda.matmul.allow_tf32 is False; "
                "assert torch.backends.cudnn.allow_tf32 is False"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"TF32 mutated on import: {proc.stderr}"

    prov = marulho.provenance()
    assert prov["marulho_version"] == marulho.__version__
    assert prov["python_version"] and prov["torch_version"] and prov["timestamp_utc"]


def test_evolve_on_task_with_head_and_multiview_cache() -> None:
    from marulho import MarulhoMachine

    X, y = _synth_rgb(n=72, n_cls=6, size=32, seed=23)
    m = MarulhoMachine(
        modality="vision_2d",
        input_size=32,
        stem_stride=2,
        stem_filters_fine=16,
        stem_filters_mid=12,
        stage_c_pca=(6, 6, 6, 6),
        stage_filters=(12, 12, 12, 8),
        cov_dim=6,
        hub_dim=24,
        anchor_size=24,
        split_cov_stage=True,
        use_soft_zca=False,
        device="cpu",
        seed=0,
    )
    m.fit_unsupervised(X[:48], n_fit_images=48, batch_size=24)
    m.fit_classifier(
        X[:48], y[:48], num_classes=6,
        metric_mode="supervised_agop", n_views=2,
        max_landmarks=24, agop_rank=16,
        lams=(0.05,), batch_size=24,
    )
    assert m.head is not None and m.head.landmarks_views is not None
    assert len(m.head.landmarks_views) == 2

    # Must not raise NameError and must rebuild _L_cat_stages in lockstep with rotated landmarks
    m.evolve_on_task(X[48:], head=m.head, blend=0.25, batch_size=24)
    assert m.head._L_cat_stages is not None
    for s in range(len(m.head.landmarks_views[0])):
        expected_cat = torch.cat([v[s] for v in m.head.landmarks_views], dim=0)
        assert torch.allclose(m.head._L_cat_stages[s].float(), expected_cat.float(), atol=1e-6)
    lg = m.predict_logits(X[48:], n_views=2)
    assert lg.shape == (24, 6) and torch.isfinite(lg).all()


def test_multikernel_parity_against_reference() -> None:
    from marulho.kernels import fused_gemm_multikernel, fused_row_l2_normalize, ref_multikernel

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu").manual_seed(31)
    X = fused_row_l2_normalize(torch.randn((64, 96), generator=g).to(dev))
    L = fused_row_l2_normalize(torch.randn((48, 96), generator=g).to(dev))
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    K_got = fused_gemm_multikernel(X.to(dt), L.to(dt), gamma=0.5, alpha_lap=0.55, scale=1.0)
    K_ref = ref_multikernel(X.float() @ L.float().T, gamma=0.5, alpha_lap=0.55, scale=1.0)
    tol = 2e-3 if dev.type == "cuda" else 1e-5
    assert float((K_got.float() - K_ref.float()).abs().max().item()) < tol


if __name__ == "__main__":
    for fn in (
        test_package_clean_top_level_import,
        test_benchmark_scripts_import_cleanly,
        test_import_does_not_mutate_tf32_and_provenance,
        test_multikernel_parity_against_reference,
        test_online_ridge_exact_equivalence,
        test_procrustes_align_and_subspace_orthogonality,
        test_lowrank_rfm_recovers_nonlinear_subspace,
        test_sparse_routed_memory_zero_forgetting_and_reload,
        test_fused_lcn_crelu_parity,
        test_fused_channel_moments_parity,
        test_fast_sym_gram_and_onehot_exact_parity,
        test_modality_neutral_stem_kwargs_and_zero_legacy_exports,
        test_async_batch_prefetcher_exact_parity,
        test_evolve_on_task_with_head_and_multiview_cache,
        test_marulho_2d_discriminative_soft_zca_tta6_and_reload,
        test_marulho_1d_discriminative_split_cov_and_reload,
        test_jl_sketched_agop_high_num_classes,
        test_streaming_nystrom_eval_return_logits_and_reload,
        test_fit_conv_agop_with_soft_zca_no_nameerror,
        test_continual_frozen_t0_task0_only_and_zero_replay_reload,
    ):
        fn()
        print(f"PASS  {fn.__name__}")
