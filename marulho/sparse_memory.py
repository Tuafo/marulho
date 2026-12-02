"""Sparse O(1)-routed continual memory (`SparseRoutedMemory`) with zero-forgetting bucket isolation.

Breaks the O(M^2) / O(M^3) dense landmark scaling wall:
  1. Routes queries via unit-L2 spherical bucket centroids (optionally transformed by a learned
     RFM Mahalanobis metric), touching only `top_k_buckets` local experts per query.
  2. Grows new buckets dynamically for novel regions (`novelty_thresh`), splits oversized buckets
     via 2-means mitosis (`bucket_cap`), and compacts saturated buckets via O(M)-VRAM cosine
     redundancy (`fused_sym_cosine_redundancy_top1`).
  3. Leaves untouched buckets strictly unmodified on new domain arrivals -> exact `0.0` forgetting.
"""

from __future__ import annotations

from typing import Any

import torch

from marulho.kernels import fused_row_l2_normalize, fused_sym_cosine_redundancy_top1


class SparseRoutedMemory:
    """O(1)-routed spherical bucket memory with lazy per-bucket local Kernel Ridge & RFM metric support."""

    def __init__(
        self,
        d_key: int,
        d_val: int = 0,
        n_buckets: int = 256,
        max_buckets: int = 2048,
        top_k_buckets: int = 4,
        bucket_cap: int = 256,
        novelty_thresh: float = 0.78,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        self.d_key = int(d_key)
        self.d_val = int(d_val)
        self.n_buckets = int(n_buckets)
        self.max_buckets = max(int(max_buckets), int(n_buckets))
        self.top_k_buckets = int(top_k_buckets)
        self.bucket_cap = int(bucket_cap)
        self.novelty_thresh = float(novelty_thresh)
        self.seed = int(seed)

        dev_str = str(device)
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            dev_str = "cpu"
        self.device = torch.device(dev_str)

        # Optional learned metric projection from RFMFeatureLearner (`M_sqrt` [d, d] or `m_sqrt` [d])
        self.feature_sqrt: torch.Tensor | None = None

        self.centroids: torch.Tensor | None = None  # [B_active, d_key] unit-L2 in projected space
        self.bucket_raw_keys: list[torch.Tensor] = []
        self.bucket_proj_keys: list[torch.Tensor] = []
        self.bucket_vals: list[torch.Tensor | None] = []
        self.bucket_ids: list[list[int]] = []
        self.bucket_meta: list[list[Any]] = []
        self.bucket_dirty: list[bool] = []
        self.bucket_ridge_cache: list[tuple[torch.Tensor, torch.Tensor, float] | None] = []

        self.next_item_id: int = 0
        self.total_compactions: int = 0
        self.total_splits: int = 0

    @torch.no_grad()
    def _centroid_sims(self, pq: torch.Tensor) -> torch.Tensor:
        """Compute centroid cosine similarities in float64 to avoid TF32 kernel-switching jitter."""
        assert self.centroids is not None
        return pq.double() @ self.centroids.double().T

    @torch.no_grad()
    def _project_unit(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.to(self.device, dtype=torch.float32)
        if self.feature_sqrt is not None:
            if self.feature_sqrt.ndim == 2:
                Xf = Xf @ self.feature_sqrt
            else:
                Xf = Xf * self.feature_sqrt
        return fused_row_l2_normalize(Xf)

    @torch.no_grad()
    def attach_rfm_metric(self, rfm: Any) -> None:
        """Attach learned `M^{1/2}` / `m^{1/2}` from `RFMFeatureLearner` and re-project stored buckets."""
        if getattr(rfm, "M_sqrt", None) is not None:
            self.feature_sqrt = rfm.M_sqrt.to(self.device, dtype=torch.float32).clone()
        elif getattr(rfm, "m_sqrt", None) is not None:
            self.feature_sqrt = rfm.m_sqrt.to(self.device, dtype=torch.float32).clone()
        else:
            self.feature_sqrt = None

        for b in range(len(self.bucket_raw_keys)):
            if int(self.bucket_raw_keys[b].shape[0]) > 0:
                pk = self._project_unit(self.bucket_raw_keys[b])
                self.bucket_proj_keys[b] = pk
                c = pk.mean(dim=0, keepdim=True)
                self.centroids[b : b + 1] = fused_row_l2_normalize(c)  # type: ignore[index]
            self.bucket_dirty[b] = True
            self.bucket_ridge_cache[b] = None

    @torch.no_grad()
    def apply_orthogonal_rotation(self, R: torch.Tensor | dict[str, Any]) -> None:
        """Rotate stored centroids, keys, and any 2D feature metric by orthogonal R or subspace rot dict."""
        def _rot(X: torch.Tensor) -> torch.Tensor:
            Xf = X.to(self.device, dtype=torch.float32)
            if isinstance(R, dict):
                Q = R["Q"].to(self.device, dtype=torch.float32)
                Rk = R["R_k"].to(self.device, dtype=torch.float32)
                eye = torch.eye(int(Q.shape[1]), device=self.device, dtype=torch.float32)
                return Xf + ((Xf @ Q) @ (Rk - eye)) @ Q.T
            return Xf @ R.to(self.device, dtype=torch.float32)

        if self.centroids is not None and int(self.centroids.shape[0]) > 0:
            self.centroids = fused_row_l2_normalize(_rot(self.centroids))
        for b in range(len(self.bucket_raw_keys)):
            if int(self.bucket_raw_keys[b].shape[0]) > 0:
                self.bucket_raw_keys[b] = _rot(self.bucket_raw_keys[b])
                self.bucket_proj_keys[b] = _rot(self.bucket_proj_keys[b])
                self.bucket_proj_keys[b] = fused_row_l2_normalize(self.bucket_proj_keys[b])
            self.bucket_dirty[b] = True
            self.bucket_ridge_cache[b] = None
        if self.feature_sqrt is not None and self.feature_sqrt.ndim == 2:
            self.feature_sqrt = _rot(_rot(self.feature_sqrt.T).T)

    def _create_bucket(self, centroid_unit: torch.Tensor) -> int:
        b = len(self.bucket_raw_keys)
        c = fused_row_l2_normalize(centroid_unit.reshape(1, self.d_key))
        if self.centroids is None:
            self.centroids = c
        else:
            self.centroids = torch.cat([self.centroids, c], dim=0)
        self.bucket_raw_keys.append(torch.empty((0, self.d_key), dtype=torch.float32, device=self.device))
        self.bucket_proj_keys.append(torch.empty((0, self.d_key), dtype=torch.float32, device=self.device))
        self.bucket_vals.append(None)
        self.bucket_ids.append([])
        self.bucket_meta.append([])
        self.bucket_dirty.append(False)
        self.bucket_ridge_cache.append(None)
        return b

    @torch.no_grad()
    def _seed_novel_centroids(self, proj_keys: torch.Tensor) -> None:
        """Greedily allocate fresh buckets ONLY for genuinely novel regions up to `max_buckets`."""
        N = int(proj_keys.shape[0])
        if N == 0:
            return
        cur_b = 0 if self.centroids is None else int(self.centroids.shape[0])
        if cur_b >= self.max_buckets:
            return
        # Subsample candidate pool for O(1) seeding overhead even on large batches
        step = max(1, N // 512)
        cands = proj_keys[::step]
        if self.centroids is None:
            self._create_bucket(cands[0])
            cur_b = 1
        for i in range(int(cands.shape[0])):
            if cur_b >= self.max_buckets:
                break
            v = cands[i : i + 1]
            sims = (v @ self.centroids.T).max()  # type: ignore[union-attr]
            if float(sims.item()) < self.novelty_thresh:
                self._create_bucket(v)
                cur_b += 1

    @torch.no_grad()
    def _split_or_compact_bucket(self, b: int) -> int | None:
        """Maintain bounded `bucket_cap` via fast 2-means mitosis (or Kernel-5 MDL pruning when saturated)."""
        n_b = int(self.bucket_proj_keys[b].shape[0])
        if n_b <= self.bucket_cap:
            return None
        assert self.centroids is not None
        if int(self.centroids.shape[0]) < self.max_buckets:
            pk = self.bucket_proj_keys[b]
            rk = self.bucket_raw_keys[b]
            vals = self.bucket_vals[b]
            ids = self.bucket_ids[b]
            meta = self.bucket_meta[b]

            # Deterministic 2-means split seeded by farthest pair from item 0
            s0 = pk @ pk[0:1].T
            idx_a = int(s0.argmin().item())
            idx_b = int((pk @ pk[idx_a : idx_a + 1].T).argmin().item())
            c_a = pk[idx_a : idx_a + 1].clone()
            c_b = pk[idx_b : idx_b + 1].clone()
            assign_b = torch.zeros(n_b, dtype=torch.bool, device=self.device)
            for _ in range(5):
                sim_a = (pk @ c_a.T).squeeze(1)
                sim_b = (pk @ c_b.T).squeeze(1)
                assign_b = sim_b > sim_a
                if int(assign_b.sum().item()) == 0 or int(assign_b.sum().item()) == n_b:
                    break
                c_a = fused_row_l2_normalize(pk[~assign_b].mean(dim=0, keepdim=True))
                c_b = fused_row_l2_normalize(pk[assign_b].mean(dim=0, keepdim=True))

            cnt_b = int(assign_b.sum().item())
            if 0 < cnt_b < n_b:
                mask_a = ~assign_b
                idx_list_a = mask_a.nonzero(as_tuple=False).squeeze(1).tolist()
                idx_list_b = assign_b.nonzero(as_tuple=False).squeeze(1).tolist()

                self.centroids[b : b + 1] = c_a
                self.bucket_raw_keys[b] = rk[mask_a]
                self.bucket_proj_keys[b] = pk[mask_a]
                self.bucket_vals[b] = vals[mask_a] if vals is not None else None
                self.bucket_ids[b] = [ids[i] for i in idx_list_a]
                self.bucket_meta[b] = [meta[i] for i in idx_list_a]
                self.bucket_dirty[b] = True
                self.bucket_ridge_cache[b] = None

                nb = self._create_bucket(c_b)
                self.bucket_raw_keys[nb] = rk[assign_b]
                self.bucket_proj_keys[nb] = pk[assign_b]
                self.bucket_vals[nb] = vals[assign_b] if vals is not None else None
                self.bucket_ids[nb] = [ids[i] for i in idx_list_b]
                self.bucket_meta[nb] = [meta[i] for i in idx_list_b]
                self.bucket_dirty[nb] = True
                self.bucket_ridge_cache[nb] = None
                self.total_splits += 1
                return nb

        # Saturated fallback: Kernel-5 symmetric off-diagonal redundancy pruning inside bucket b!
        keep_n = max(16, int(0.85 * self.bucket_cap))
        red = fused_sym_cosine_redundancy_top1(self.bucket_proj_keys[b])
        keep_idx = torch.topk(-red, k=min(keep_n, n_b), sorted=False).indices
        keep_idx_sorted = torch.sort(keep_idx).values
        kl = keep_idx_sorted.tolist()
        self.bucket_raw_keys[b] = self.bucket_raw_keys[b][keep_idx_sorted]
        self.bucket_proj_keys[b] = self.bucket_proj_keys[b][keep_idx_sorted]
        if self.bucket_vals[b] is not None:
            self.bucket_vals[b] = self.bucket_vals[b][keep_idx_sorted]  # type: ignore[index]
        self.bucket_ids[b] = [self.bucket_ids[b][i] for i in kl]
        self.bucket_meta[b] = [self.bucket_meta[b][i] for i in kl]
        self.bucket_dirty[b] = True
        self.bucket_ridge_cache[b] = None
        self.total_compactions += 1
        return None

    @torch.no_grad()
    def insert(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor | None = None,
        metas: list[Any] | None = None,
        item_ids: list[int] | None = None,
    ) -> list[int]:
        """Insert a batch of keys (and optional values/metadata) into routed buckets with zero global rewrite."""
        if int(keys.shape[0]) == 0:
            return []
        rk = keys.to(self.device, dtype=torch.float32)
        pk = self._project_unit(rk)
        N = int(rk.shape[0])

        if vals is not None:
            vf = vals.to(self.device, dtype=torch.float32)
            if vf.ndim == 1:
                vf = vf.unsqueeze(1)
            if self.d_val == 0:
                self.d_val = int(vf.shape[1])
        else:
            vf = None

        if item_ids is None:
            assigned_ids = list(range(self.next_item_id, self.next_item_id + N))
            self.next_item_id += N
        else:
            assigned_ids = list(item_ids)
            if assigned_ids:
                self.next_item_id = max(self.next_item_id, max(assigned_ids) + 1)
        meta_list = list(metas) if metas is not None else [None] * N

        self._seed_novel_centroids(pk)
        assert self.centroids is not None

        # Route all items in chunked GEMM
        assign = torch.empty(N, dtype=torch.long, device=self.device)
        for s in range(0, N, 8192):
            e = min(N, s + 8192)
            assign[s:e] = self._centroid_sims(pk[s:e]).argmax(dim=1)

        touched = torch.unique(assign).tolist()
        for b in touched:
            mask = assign == b
            idxs = mask.nonzero(as_tuple=False).squeeze(1).tolist()
            self.bucket_raw_keys[b] = torch.cat([self.bucket_raw_keys[b], rk[mask]], dim=0)
            self.bucket_proj_keys[b] = torch.cat([self.bucket_proj_keys[b], pk[mask]], dim=0)
            if vf is not None:
                cur_v = self.bucket_vals[b]
                self.bucket_vals[b] = vf[mask] if cur_v is None else torch.cat([cur_v, vf[mask]], dim=0)
            self.bucket_ids[b].extend(assigned_ids[i] for i in idxs)
            self.bucket_meta[b].extend(meta_list[i] for i in idxs)
            self.bucket_dirty[b] = True
            self.bucket_ridge_cache[b] = None

        pending = [b for b in touched if int(self.bucket_proj_keys[b].shape[0]) > self.bucket_cap]
        guard = 0
        while pending and guard < self.max_buckets * 2:
            guard += 1
            b = pending.pop()
            if int(self.bucket_proj_keys[b].shape[0]) <= self.bucket_cap:
                continue
            nb = self._split_or_compact_bucket(b)
            if int(self.bucket_proj_keys[b].shape[0]) > self.bucket_cap:
                pending.append(b)
            if nb is not None and int(self.bucket_proj_keys[nb].shape[0]) > self.bucket_cap:
                pending.append(nb)

        return assigned_ids

    @torch.no_grad()
    def retrieve(
        self,
        queries: torch.Tensor,
        top_k: int = 5,
        probe_buckets: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """O(1)-routed top-k similarity retrieval touching ONLY `probe_buckets` local buckets per query."""
        N_q = int(queries.shape[0])
        if N_q == 0 or self.centroids is None or int(self.centroids.shape[0]) == 0:
            return [[] for _ in range(N_q)]

        pq = self._project_unit(queries)
        n_b = int(self.centroids.shape[0])
        p_b = min(n_b, int(probe_buckets if probe_buckets is not None else self.top_k_buckets))
        top_b = torch.topk(self._centroid_sims(pq), k=p_b, dim=1).indices  # [N_q, p_b]

        # Group queries per touched bucket so each bucket GEMM runs once per unique bucket
        bucket_to_qs: dict[int, list[int]] = {}
        top_b_cpu = top_b.cpu().tolist()
        for qi, blist in enumerate(top_b_cpu):
            for b in blist:
                bucket_to_qs.setdefault(int(b), []).append(qi)

        per_q_cands: list[list[tuple[float, int, int]]] = [[] for _ in range(N_q)]
        for b, q_idxs in bucket_to_qs.items():
            bk = self.bucket_proj_keys[b]
            n_b_items = int(bk.shape[0])
            if n_b_items == 0:
                continue
            qt = pq[torch.tensor(q_idxs, dtype=torch.long, device=self.device)]
            sc_mat = qt @ bk.T  # [len(q_idxs), n_b_items]
            k_loc = min(top_k, n_b_items)
            tv, ti = torch.topk(sc_mat, k=k_loc, dim=1)
            tv_cpu = tv.cpu().tolist()
            ti_cpu = ti.cpu().tolist()
            for row_i, qi in enumerate(q_idxs):
                cands_qi = per_q_cands[qi]
                for s_val, loc_idx in zip(tv_cpu[row_i], ti_cpu[row_i]):
                    cands_qi.append((float(s_val), b, int(loc_idx)))

        results: list[list[dict[str, Any]]] = []
        for qi in range(N_q):
            cand_scores = per_q_cands[qi]
            if not cand_scores:
                results.append([])
                continue
            cand_scores.sort(key=lambda x: -x[0])
            out_q: list[dict[str, Any]] = []
            for s_val, b, loc_idx in cand_scores[:top_k]:
                v_row = self.bucket_vals[b][loc_idx].cpu() if self.bucket_vals[b] is not None else None
                out_q.append({
                    "score": float(s_val),
                    "id": self.bucket_ids[b][loc_idx],
                    "val": v_row,
                    "meta": self.bucket_meta[b][loc_idx],
                    "bucket": b,
                })
            results.append(out_q)
        return results

    @torch.no_grad()
    def _ensure_bucket_ridge(self, b: int, gamma: float, reg: float) -> tuple[torch.Tensor, torch.Tensor] | None:
        vals = self.bucket_vals[b]
        if vals is None or int(vals.shape[0]) == 0:
            return None
        cache = self.bucket_ridge_cache[b]
        if not self.bucket_dirty[b] and cache is not None and abs(cache[2] - gamma) < 1e-6:
            return cache[0], cache[1]
        bk = self.bucket_proj_keys[b]
        # Unit vectors: ||x - z||^2 = 2 - 2*(x . z)
        dist = torch.sqrt((2.0 - 2.0 * (bk @ bk.T)).clamp(min=1e-7))
        K = torch.exp(-gamma * dist).double()
        K.diagonal().add_(reg)
        L, info = torch.linalg.cholesky_ex(K)
        if int(info.item()) == 0:
            alpha = torch.cholesky_solve(vals.double(), L).float()
        else:
            K.diagonal().add_(1e-3)
            alpha = torch.linalg.solve(K, vals.double()).float()
        self.bucket_ridge_cache[b] = (bk, alpha, gamma)
        self.bucket_dirty[b] = False
        return bk, alpha

    @torch.no_grad()
    def predict(self, queries: torch.Tensor, gamma: float = 1.5, reg: float = 1e-2) -> torch.Tensor:
        """O(1)-routed local Kernel Ridge prediction using ONLY the nearest local bucket expert."""
        N_q = int(queries.shape[0])
        if N_q == 0 or self.centroids is None or self.d_val == 0:
            return torch.zeros((N_q, max(1, self.d_val)), dtype=torch.float32, device=self.device)
        pq = self._project_unit(queries)
        assign = self._centroid_sims(pq).argmax(dim=1)
        out = torch.zeros((N_q, self.d_val), dtype=torch.float32, device=self.device)
        for b in torch.unique(assign).tolist():
            mask = assign == b
            solved = self._ensure_bucket_ridge(int(b), gamma=gamma, reg=reg)
            if solved is None:
                continue
            bk, alpha = solved
            q_b = pq[mask]
            dist = torch.sqrt((2.0 - 2.0 * (q_b @ bk.T)).clamp(min=1e-7))
            out[mask] = torch.exp(-gamma * dist) @ alpha
        return out

    def stats(self) -> dict[str, Any]:
        sizes = [int(k.shape[0]) for k in self.bucket_proj_keys]
        total_items = sum(sizes)
        n_b = len(sizes)
        vram_bytes = 0
        if self.centroids is not None:
            vram_bytes += self.centroids.numel() * self.centroids.element_size()
        for rk, pk, v in zip(self.bucket_raw_keys, self.bucket_proj_keys, self.bucket_vals):
            vram_bytes += rk.numel() * rk.element_size() + pk.numel() * pk.element_size()
            if v is not None:
                vram_bytes += v.numel() * v.element_size()
        return {
            "total_items": total_items,
            "active_buckets": n_b,
            "mean_bucket_size": round(total_items / max(1, n_b), 2),
            "max_bucket_size": max(sizes) if sizes else 0,
            "total_splits": self.total_splits,
            "total_compactions": self.total_compactions,
            "memory_mb": round(vram_bytes / (1024.0 * 1024.0), 3),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "d_key": self.d_key,
            "d_val": self.d_val,
            "n_buckets": self.n_buckets,
            "max_buckets": self.max_buckets,
            "top_k_buckets": self.top_k_buckets,
            "bucket_cap": self.bucket_cap,
            "novelty_thresh": self.novelty_thresh,
            "seed": self.seed,
            "feature_sqrt": self.feature_sqrt.cpu() if self.feature_sqrt is not None else None,
            "centroids": self.centroids.cpu() if self.centroids is not None else None,
            "bucket_raw_keys": [t.cpu() for t in self.bucket_raw_keys],
            "bucket_vals": [t.cpu() if t is not None else None for t in self.bucket_vals],
            "bucket_ids": self.bucket_ids,
            "bucket_meta": self.bucket_meta,
            "next_item_id": self.next_item_id,
            "total_compactions": self.total_compactions,
            "total_splits": self.total_splits,
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.d_key = int(st["d_key"])
        self.d_val = int(st["d_val"])
        self.n_buckets = int(st["n_buckets"])
        self.max_buckets = int(st["max_buckets"])
        self.top_k_buckets = int(st["top_k_buckets"])
        self.bucket_cap = int(st["bucket_cap"])
        self.novelty_thresh = float(st["novelty_thresh"])
        self.seed = int(st["seed"])
        self.feature_sqrt = st["feature_sqrt"].to(self.device) if st["feature_sqrt"] is not None else None
        self.centroids = st["centroids"].to(self.device) if st["centroids"] is not None else None
        self.bucket_raw_keys = [t.to(self.device) for t in st["bucket_raw_keys"]]
        self.bucket_proj_keys = [self._project_unit(rk) if int(rk.shape[0]) > 0 else rk for rk in self.bucket_raw_keys]
        self.bucket_vals = [t.to(self.device) if t is not None else None for t in st["bucket_vals"]]
        self.bucket_ids = [list(x) for x in st["bucket_ids"]]
        self.bucket_meta = [list(x) for x in st["bucket_meta"]]
        self.bucket_dirty = [True] * len(self.bucket_raw_keys)
        self.bucket_ridge_cache = [None] * len(self.bucket_raw_keys)
        self.next_item_id = int(st["next_item_id"])
        self.total_compactions = int(st["total_compactions"])
        self.total_splits = int(st["total_splits"])

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cuda") -> "SparseRoutedMemory":
        st = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(
            d_key=int(st["d_key"]),
            d_val=int(st["d_val"]),
            n_buckets=int(st["n_buckets"]),
            max_buckets=int(st["max_buckets"]),
            top_k_buckets=int(st["top_k_buckets"]),
            bucket_cap=int(st["bucket_cap"]),
            novelty_thresh=float(st["novelty_thresh"]),
            device=device,
            seed=int(st["seed"]),
        )
        obj.load_state_dict(st)
        return obj
