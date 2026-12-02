"""Shared dataset loaders, metrics, and ResNet-18 comparator for Marulho benchmarks."""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import pickle
import statistics
import struct
import tarfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from PIL import Image
except Exception:
    Image = None  # type: ignore[assignment]

try:
    import pyarrow.parquet as pq
except Exception:
    pq = None  # type: ignore[assignment]

try:
    import scipy.io
    from scipy.io import wavfile
except Exception:
    scipy = None  # type: ignore[assignment]
    wavfile = None  # type: ignore[assignment]



def _stats(vals: list[float]) -> dict[str, Any]:
    mean_v = float(sum(vals) / max(1, len(vals)))
    std_v = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "runs": [round(float(v), 4) for v in vals],
    }


def _compute_forgetting(acc_mat: list[list[float]]) -> float:
    T = len(acc_mat)
    if T <= 1:
        return 0.0
    forgets = []
    for k in range(T - 1):
        best_prev = max(acc_mat[t][k] for t in range(k, T))
        forgets.append(max(0.0, best_prev - acc_mat[T - 1][k]))
    return float(sum(forgets) / len(forgets))


class _BasicBlock2D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class ResNet18Vision(nn.Module):
    def __init__(self, num_classes: int = 100, img_size: int = 32) -> None:
        super().__init__()
        if img_size >= 112:
            self.stem: nn.Module = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )
        else:
            stem_stride = 2 if img_size >= 64 else 1
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, stride=stem_stride, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.fc = nn.Linear(512, int(num_classes))

    @staticmethod
    def _make_layer(in_c: int, out_c: int, n_blocks: int, stride: int) -> nn.Sequential:
        layers = [_BasicBlock2D(in_c, out_c, stride=stride)]
        for _ in range(1, n_blocks):
            layers.append(_BasicBlock2D(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = F.adaptive_avg_pool2d(h, (1, 1)).flatten(1)
        return self.fc(h)


def _download_with_timeout(url: str, dst: str, timeout: int = 30, retries: int = 3, max_total_s: float = 360.0) -> None:
    tmp = dst + ".part"
    for attempt in range(retries):
        try:
            print(f"Downloading {url} (attempt {attempt + 1}/{retries}) ...", flush=True)
            t_start = time.perf_counter()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                got = 0
                next_log = 64 * 1024 * 1024
                while True:
                    if (time.perf_counter() - t_start) > max_total_s:
                        raise TimeoutError(f"Download exceeded {max_total_s:.0f}s")
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    got += len(buf)
                    if got >= next_log:
                        print(f"  ... {got // (1024 * 1024)} MB", flush=True)
                        next_log += 64 * 1024 * 1024
            os.replace(tmp, dst)
            return
        except Exception as exc:
            print(f"  Download warning ({exc})", flush=True)
            if os.path.isfile(tmp):
                os.remove(tmp)
            if attempt + 1 == retries:
                raise


def _stratified_subset(X: torch.Tensor, y: torch.Tensor, n_keep: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    classes = torch.unique(y, sorted=True).tolist()
    per_c = max(1, int(n_keep) // max(1, len(classes)))
    picks = []
    for c in classes:
        idx = torch.nonzero(y == c, as_tuple=False).squeeze(1)
        perm = idx[torch.randperm(int(idx.numel()), generator=g)]
        picks.append(perm[: min(per_c, int(perm.numel()))])
    sel = torch.cat(picks)
    return X[sel].clone(), y[sel].clone()


def _proc_img_224(raw_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    im = im.crop((left, top, left + side, top + side)).resize((224, 224), Image.Resampling.BILINEAR)
    return np.transpose(np.asarray(im, dtype=np.uint8), (2, 0, 1))


def _load_cifar100(split: str, preset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    base = os.path.join(ROOT, "data", "cifar100")
    os.makedirs(base, exist_ok=True)
    root = os.path.join(base, "cifar-100-python")
    if not os.path.isdir(root):
        tgz = os.path.join(base, "cifar-100-python.tar.gz")
        if not os.path.isfile(tgz):
            for url in (
                "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-100-python.tar.gz",
                "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
            ):
                try:
                    _download_with_timeout(url, tgz, timeout=25, retries=2, max_total_s=180.0)
                    break
                except Exception as exc:
                    print(f"  Mirror failed ({url}): {exc}", flush=True)
            else:
                raise RuntimeError("Failed to download CIFAR-100")
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(base)
    with open(os.path.join(root, "train"), "rb") as f:
        d_tr = pickle.load(f, encoding="bytes")
    X_full = torch.from_numpy(d_tr[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
    y_full = torch.tensor(d_tr[b"fine_labels"], dtype=torch.long)
    with open(os.path.join(root, "test"), "rb") as f:
        d_te = pickle.load(f, encoding="bytes")
    X_te = torch.from_numpy(d_te[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
    y_te = torch.tensor(d_te[b"fine_labels"], dtype=torch.long)

    if split == "val":
        g = torch.Generator(device="cpu").manual_seed(242)
        perm = torch.randperm(len(X_full), generator=g)
        X_va, y_va = X_full[perm[:10000]], y_full[perm[:10000]]
        X_tr, y_tr = X_full[perm[10000:]], y_full[perm[10000:]]
    else:
        X_tr, y_tr, X_va, y_va = X_full, y_full, X_te, y_te

    if preset == "smoke":
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, 4000, seed=101)
        X_va, y_va = _stratified_subset(X_va, y_va, 1000, seed=102)
    return X_tr, y_tr, X_va, y_va


def _load_tiny_imagenet(split: str, preset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    base_dir = os.path.join(ROOT, "data", "tiny_imagenet_200")
    os.makedirs(base_dir, exist_ok=True)
    cache_path = os.path.join(base_dir, "cached_tensors.pt")
    if os.path.isfile(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        X_full, y_full, X_val_off, y_val_off = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
    else:
        z_path = os.path.join(base_dir, "tiny-imagenet-200.zip")
        if not os.path.isfile(z_path):
            _download_with_timeout("http://cs231n.stanford.edu/tiny-imagenet-200.zip", z_path, timeout=30, retries=3, max_total_s=240.0)
        with zipfile.ZipFile(z_path, "r") as zf:
            with zf.open("tiny-imagenet-200/wnids.txt") as f:
                wnids = [line.decode("utf-8").strip() for line in f if line.strip()]
            wnid_to_id = {w: i for i, w in enumerate(wnids)}

            def _dec_item(args: tuple[str, int]) -> tuple[np.ndarray, int]:
                nm, cid = args
                with Image.open(io.BytesIO(zf.read(nm))) as im:
                    return np.transpose(np.asarray(im.convert("RGB"), dtype=np.uint8), (2, 0, 1)), cid

            tr_items, va_items = [], []
            for wi, w in enumerate(wnids):
                pref = f"tiny-imagenet-200/train/{w}/images/"
                for nm in sorted(n for n in zf.namelist() if n.startswith(pref) and n.endswith(".JPEG")):
                    tr_items.append((nm, wi))
            with zf.open("tiny-imagenet-200/val/val_annotations.txt") as f:
                for line in f:
                    parts = line.decode("utf-8").strip().split("\t")
                    if len(parts) >= 2 and parts[1] in wnid_to_id:
                        va_items.append((f"tiny-imagenet-200/val/images/{parts[0]}", wnid_to_id[parts[1]]))

            tr_pairs = [_dec_item(it) for it in tr_items]
            va_pairs = [_dec_item(it) for it in va_items]
            X_full = torch.from_numpy(np.stack([a for a, _ in tr_pairs], axis=0))
            y_full = torch.tensor([c for _, c in tr_pairs], dtype=torch.long)
            X_val_off = torch.from_numpy(np.stack([a for a, _ in va_pairs], axis=0))
            y_val_off = torch.tensor([c for _, c in va_pairs], dtype=torch.long)
            torch.save({"X_tr": X_full, "y_tr": y_full, "X_va": X_val_off, "y_va": y_val_off}, cache_path)

    if split == "val":
        g = torch.Generator(device="cpu").manual_seed(243)
        perm = torch.randperm(len(X_full), generator=g)
        X_va, y_va = X_full[perm[:10000]], y_full[perm[:10000]]
        X_tr, y_tr = X_full[perm[10000:]], y_full[perm[10000:]]
    else:
        X_tr, y_tr, X_va, y_va = X_full, y_full, X_val_off, y_val_off

    if preset == "smoke":
        X_tr, y_tr = _stratified_subset(X_tr, y_tr, 6000, seed=103)
        X_va, y_va = _stratified_subset(X_va, y_va, 2000, seed=104)
    return X_tr.float() / 255.0, y_tr, X_va.float() / 255.0, y_va


def _load_svhn(split: str, preset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    base_dir = os.path.join(ROOT, "data", "svhn")
    os.makedirs(base_dir, exist_ok=True)
    tr_mat = os.path.join(base_dir, "train_32x32.mat")
    te_mat = os.path.join(base_dir, "test_32x32.mat")
    if not os.path.isfile(tr_mat):
        _download_with_timeout("http://ufldl.stanford.edu/housenumbers/train_32x32.mat", tr_mat, timeout=30, retries=3, max_total_s=240.0)
    if not os.path.isfile(te_mat):
        _download_with_timeout("http://ufldl.stanford.edu/housenumbers/test_32x32.mat", te_mat, timeout=30, retries=3, max_total_s=180.0)

    m_tr = scipy.io.loadmat(tr_mat)
    x_tr = torch.from_numpy(np.transpose(m_tr["X"], (3, 2, 0, 1)).astype(np.float32) / 255.0)
    y_tr = torch.from_numpy((m_tr["y"].reshape(-1) % 10).astype(np.int64))
    m_te = scipy.io.loadmat(te_mat)
    x_te = torch.from_numpy(np.transpose(m_te["X"], (3, 2, 0, 1)).astype(np.float32) / 255.0)
    y_te = torch.from_numpy((m_te["y"].reshape(-1) % 10).astype(np.int64))

    if split == "val":
        g = torch.Generator(device="cpu").manual_seed(301)
        perm = torch.randperm(len(x_tr), generator=g)
        X_va, y_va = x_tr[perm[:10000]], y_tr[perm[:10000]]
        X_tr, y_tr = x_tr[perm[10000:]], y_tr[perm[10000:]]
    else:
        X_tr, y_tr, X_va, y_va = x_tr, y_tr, x_te, y_te

    X_tr, y_tr = _stratified_subset(X_tr, y_tr, 2000 if preset == "smoke" else 10000, seed=302)
    X_va, y_va = _stratified_subset(X_va, y_va, 600 if preset == "smoke" else 4000, seed=303)
    return X_tr, y_tr, X_va, y_va


def _load_fashion_mnist_rgb(split: str, preset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    base_dir = os.path.join(ROOT, "data", "fashion_mnist")
    os.makedirs(base_dir, exist_ok=True)
    urls = {
        "train-images-idx3-ubyte.gz": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-labels-idx1-ubyte.gz",
    }
    for fn, u in urls.items():
        p = os.path.join(base_dir, fn)
        if not os.path.isfile(p):
            _download_with_timeout(u, p, timeout=25, retries=2, max_total_s=120.0)

    def _read_idx(path: str) -> np.ndarray:
        with gzip.open(path, "rb") as f:
            magic, n = struct.unpack(">II", f.read(8))
            if magic == 2051:
                r, c = struct.unpack(">II", f.read(8))
                return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r, c)
            return np.frombuffer(f.read(), dtype=np.uint8)

    x_tr = torch.from_numpy(_read_idx(os.path.join(base_dir, "train-images-idx3-ubyte.gz")).astype(np.float32) / 255.0)
    y_tr = torch.from_numpy(_read_idx(os.path.join(base_dir, "train-labels-idx1-ubyte.gz")).copy()).long()
    x_te = torch.from_numpy(_read_idx(os.path.join(base_dir, "t10k-images-idx3-ubyte.gz")).astype(np.float32) / 255.0)
    y_te = torch.from_numpy(_read_idx(os.path.join(base_dir, "t10k-labels-idx1-ubyte.gz")).copy()).long()

    if split == "val":
        X_tr, y_tr, X_ev, y_ev = x_tr[:50000], y_tr[:50000], x_tr[50000:], y_tr[50000:]
    else:
        X_tr, y_tr, X_ev, y_ev = x_tr, y_tr, x_te, y_te

    X_tr, y_tr = _stratified_subset(X_tr, y_tr, 2000 if preset == "smoke" else 10000, seed=401)
    X_ev, y_ev = _stratified_subset(X_ev, y_ev, 600 if preset == "smoke" else 3000, seed=402)
    X_tr32 = F.interpolate(X_tr.unsqueeze(1), size=(32, 32), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    X_ev32 = F.interpolate(X_ev.unsqueeze(1), size=(32, 32), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    return X_tr32, y_tr, X_ev32, y_ev


def _load_imagenet20_224(split: str, preset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    base_dir = os.path.join(ROOT, "data", "imagenet20_224")
    os.makedirs(base_dir, exist_ok=True)
    cache_path = os.path.join(base_dir, "cached_smoke.pt" if preset == "smoke" else "cached_tensors.pt")
    if os.path.isfile(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        X_full_tr, y_full_tr, X_off_va, y_off_va = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
    else:
        packs = [
            ("imagenette2-320.tgz", "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz", 0),
            ("imagewoof2-320.tgz", "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz", 10),
        ]
        tr_by_c: dict[int, list[np.ndarray]] = defaultdict(list)
        va_by_c: dict[int, list[np.ndarray]] = defaultdict(list)
        per_c_tr_cap = 60 if preset == "smoke" else 10_000
        per_c_va_cap = 20 if preset == "smoke" else 10_000

        for fname, url, offset in packs:
            tgz = os.path.join(base_dir, fname)
            if not os.path.isfile(tgz):
                _download_with_timeout(url, tgz, timeout=30, retries=3, max_total_s=300.0)
            print(f"Decoding 224x224 images sequentially from {fname} (preset={preset}) ...", flush=True)
            tr_raw_w: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
            va_raw_w: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
            with tarfile.open(tgz, "r|gz") as tf:
                for m in tf:
                    if not m.isfile() or not m.name.lower().endswith((".jpeg", ".jpg", ".png")):
                        continue
                    parts = m.name.lstrip("./").split("/")
                    if len(parts) < 4 or parts[1] not in ("train", "val"):
                        continue
                    part, w = parts[1], parts[2]
                    if preset == "smoke":
                        if part == "train" and len(tr_raw_w[w]) >= per_c_tr_cap:
                            continue
                        if part == "val" and len(va_raw_w[w]) >= per_c_va_cap:
                            continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    raw = f.read()
                    if part == "train":
                        tr_raw_w[w].append((m.name, raw))
                    else:
                        va_raw_w[w].append((m.name, raw))

            wnids = sorted(set(tr_raw_w.keys()) | set(va_raw_w.keys()))[:10]
            with ThreadPoolExecutor(max_workers=8) as pool:
                for i, w in enumerate(wnids):
                    c = offset + i
                    tr_s = [raw for _, raw in sorted(tr_raw_w[w], key=lambda x: x[0])[:per_c_tr_cap]]
                    va_s = [raw for _, raw in sorted(va_raw_w[w], key=lambda x: x[0])[:per_c_va_cap]]
                    tr_by_c[c].extend(pool.map(_proc_img_224, tr_s))
                    va_by_c[c].extend(pool.map(_proc_img_224, va_s))

        tr_imgs, tr_labs, va_imgs, va_labs = [], [], [], []
        for c in range(20):
            for arr in tr_by_c[c]:
                tr_imgs.append(arr)
                tr_labs.append(c)
            for arr in va_by_c[c]:
                va_imgs.append(arr)
                va_labs.append(c)
        X_full_tr = torch.from_numpy(np.stack(tr_imgs, axis=0))
        y_full_tr = torch.tensor(tr_labs, dtype=torch.long)
        X_off_va = torch.from_numpy(np.stack(va_imgs, axis=0))
        y_off_va = torch.tensor(va_labs, dtype=torch.long)
        torch.save({"X_tr": X_full_tr, "y_tr": y_full_tr, "X_va": X_off_va, "y_va": y_off_va}, cache_path)
        print(f"Cached ImageNet-20 224x224: train={tuple(X_full_tr.shape)}, val={tuple(X_off_va.shape)}", flush=True)

    if split == "val":
        g = torch.Generator(device="cpu").manual_seed(501)
        perm = torch.randperm(len(X_full_tr), generator=g)
        n_va = max(200, len(X_full_tr) // 5)
        X_tr, y_tr = X_full_tr[perm[n_va:]], y_full_tr[perm[n_va:]]
        X_ev, y_ev = X_full_tr[perm[:n_va]], y_full_tr[perm[:n_va]]
    else:
        X_tr, y_tr, X_ev, y_ev = X_full_tr, y_full_tr, X_off_va, y_off_va
    return X_tr, y_tr, X_ev, y_ev, 20


def _load_imagenet100_224(split: str, preset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Load 100-class 224x224 ImageNet-100 from public unauthenticated HuggingFace Parquet (`clane9/imagenet-100`)."""
    base_dir = os.path.join(ROOT, "data", "imagenet100_224")
    os.makedirs(base_dir, exist_ok=True)
    cache_name = "cached_smoke.pt" if preset == "smoke" else "cached_tr30k_va5k.pt"
    cache_path = os.path.join(base_dir, cache_name)

    if os.path.isfile(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        X_tr, y_tr, X_va, y_va = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
    else:
        api_url = "https://datasets-server.huggingface.co/parquet?dataset=clane9/imagenet-100"
        with urllib.request.urlopen(urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
            pfs = json.loads(r.read().decode())["parquet_files"]
        val_shards = [pf for pf in pfs if pf["split"] == "validation"]
        tr_shards = [pf for pf in pfs if pf["split"] == "train"]

        def _decode_pq_rows(pq_path: str, indices: list[int] | None = None) -> tuple[list[np.ndarray], list[int]]:
            tbl = pq.read_table(pq_path, columns=["image", "label"])
            if indices is not None:
                tbl = tbl.take(indices)
            imgs_col = tbl["image"].to_pylist()
            labs_col = tbl["label"].to_pylist()
            raw_bytes = [x["bytes"] if isinstance(x, dict) else x for x in imgs_col]
            with ThreadPoolExecutor(max_workers=8) as pool:
                arrs = list(pool.map(_proc_img_224, raw_bytes))
            return arrs, [int(y) for y in labs_col]

        # Validation shard (5,000 images across all 100 classes, 314 MB)
        v_pq = os.path.join(base_dir, "val_0000.parquet")
        if not os.path.isfile(v_pq):
            _download_with_timeout(val_shards[0]["url"], v_pq, timeout=40, retries=3, max_total_s=300.0)
        va_arrs, va_labs = _decode_pq_rows(v_pq)

        if preset == "smoke":
            # Split the 50/class official validation shard 35/15 -> 3,500 train + 1,500 eval across all 100 classes
            by_c: dict[int, list[np.ndarray]] = defaultdict(list)
            for arr, y in zip(va_arrs, va_labs):
                by_c[y].append(arr)
            tr_a, tr_y, ev_a, ev_y = [], [], [], []
            for c in range(100):
                items = by_c[c]
                for arr in items[:35]:
                    tr_a.append(arr); tr_y.append(c)
                for arr in items[35:]:
                    ev_a.append(arr); ev_y.append(c)
            X_tr = torch.from_numpy(np.stack(tr_a, axis=0))
            y_tr = torch.tensor(tr_y, dtype=torch.long)
            X_va = torch.from_numpy(np.stack(ev_a, axis=0))
            y_va = torch.tensor(ev_y, dtype=torch.long)
        else:
            # Stream all train shards 1-by-1, keeping 300 stratified images per class (30,000 total) and deleting each shard immediately
            per_c_cap = 300
            tr_by_c: dict[int, list[np.ndarray]] = defaultdict(list)
            for si, pf in enumerate(tr_shards):
                if all(len(tr_by_c[c]) >= per_c_cap for c in range(100)):
                    break
                spq = os.path.join(base_dir, f"tr_{si:04d}.parquet")
                _download_with_timeout(pf["url"], spq, timeout=40, retries=3, max_total_s=360.0)
                lbl_tbl = pq.read_table(spq, columns=["label"])["label"].to_pylist()
                take_idx = []
                need_cnt = dict((c, per_c_cap - len(tr_by_c[c])) for c in range(100))
                for idx_r, lbl in enumerate(lbl_tbl):
                    c = int(lbl)
                    if need_cnt.get(c, 0) > 0:
                        take_idx.append(idx_r)
                        need_cnt[c] -= 1
                if take_idx:
                    arrs_s, labs_s = _decode_pq_rows(spq, indices=take_idx)
                    for arr, y in zip(arrs_s, labs_s):
                        tr_by_c[y].append(arr)
                try:
                    os.remove(spq)
                except OSError:
                    pass
                print(f"  ImageNet-100 train shard {si + 1}/{len(tr_shards)}: collected={sum(len(v) for v in tr_by_c.values())}", flush=True)

            tr_a, tr_y = [], []
            for c in range(100):
                for arr in tr_by_c[c]:
                    tr_a.append(arr); tr_y.append(c)
            X_tr = torch.from_numpy(np.stack(tr_a, axis=0))
            y_tr = torch.tensor(tr_y, dtype=torch.long)
            X_va = torch.from_numpy(np.stack(va_arrs, axis=0))
            y_va = torch.tensor(va_labs, dtype=torch.long)
            try:
                os.remove(v_pq)
            except OSError:
                pass
        torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_va": X_va, "y_va": y_va}, cache_path)
        print(f"Cached ImageNet-100 224x224: train={tuple(X_tr.shape)}, val={tuple(X_va.shape)}", flush=True)

    if split == "val" and preset != "smoke":
        g = torch.Generator(device="cpu").manual_seed(601)
        perm = torch.randperm(len(X_tr), generator=g)
        n_ev = min(3000, len(X_tr) // 5)
        return X_tr[perm[n_ev:]], y_tr[perm[n_ev:]], X_tr[perm[:n_ev]], y_tr[perm[:n_ev]], 100
    return X_tr, y_tr, X_va, y_va, 100


def _build_mel_matrix(n_fft: int = 400, sr: int = 16000, n_mels: int = 40) -> torch.Tensor:
    def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(_hz_to_mel(np.array([60.0]))[0], _hz_to_mel(np.array([7600.0]))[0], n_mels + 2)
    bins = np.floor((n_fft + 1) * _mel_to_hz(mels) / sr).astype(int)
    n_freq = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freq), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        c = max(c, l + 1)
        r = max(r, c + 1)
        for k in range(l, min(c, n_freq)):
            fb[m - 1, k] = float(k - l) / float(c - l)
        for k in range(c, min(r, n_freq)):
            fb[m - 1, k] = float(r - k) / float(r - c)
    return torch.from_numpy(fb)


def _waves_to_mel32(waves_cpu: torch.Tensor, mel_fb: torch.Tensor, hann: torch.Tensor, device: str, batch: int = 2048) -> torch.Tensor:
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    fb_d, hw_d = mel_fb.to(dev), hann.to(dev)
    N = int(waves_cpu.shape[0])
    out = torch.empty((N, 40, 32), dtype=torch.float16, device="cpu")
    for s in range(0, N, int(batch)):
        e = min(N, s + int(batch))
        wb = waves_cpu[s:e].to(dev, dtype=torch.float32)
        wb[:, 1:] = wb[:, 1:] - 0.97 * wb[:, :-1]
        stft = torch.stft(wb, n_fft=400, hop_length=160, win_length=400, window=hw_d, center=False, return_complex=True)
        mel = torch.log(torch.matmul(fb_d, stft.abs().pow(2)) + 1e-6)
        mel32 = F.adaptive_avg_pool1d(mel, 32)
        mu = mel32.mean(dim=(1, 2), keepdim=True)
        sd = mel32.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
        out[s:e] = ((mel32 - mu) / sd).half().cpu()
    return out


def _load_speech_commands_35(
    split: str,
    preset: str,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    local_dir = os.path.join(ROOT, "data", "speech_commands")
    sibling_dir = os.path.join(os.path.dirname(ROOT), "twentywatts", "data", "speech_commands")
    os.makedirs(local_dir, exist_ok=True)
    cache_path = os.path.join(local_dir, "cached_mel35_smoke.pt" if preset == "smoke" else "cached_mel35.pt")
    if os.path.isfile(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        X_tr, y_tr, X_va, y_va, X_te, y_te, words = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"], d["X_te"], d["y_te"], d["words"]
    else:
        tgz_candidates = [
            os.path.join(local_dir, "speech_commands_v0.02.tar.gz"),
            os.path.join(sibling_dir, "speech_commands_v0.02.tar.gz"),
        ]
        tgz = next((p for p in tgz_candidates if os.path.isfile(p)), None)
        if tgz is None:
            tgz = tgz_candidates[0]
            _download_with_timeout("http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz", tgz, timeout=30, retries=3, max_total_s=420.0)

        print(f"Streaming Speech Commands v2 from {tgz} (preset={preset}) ...", flush=True)
        mel_fb, hann = _build_mel_matrix(), torch.hann_window(400)
        val_set, test_set, words_found = set(), set(), set()
        with tarfile.open(tgz, "r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                nm = m.name.lstrip("./")
                if nm == "validation_list.txt":
                    f = tf.extractfile(m)
                    if f is not None:
                        val_set = {ln.decode("utf-8").strip() for ln in f if ln.strip()}
                elif nm == "testing_list.txt":
                    f = tf.extractfile(m)
                    if f is not None:
                        test_set = {ln.decode("utf-8").strip() for ln in f if ln.strip()}
                if val_set and test_set:
                    break

        per_w_cap = {"train": 100, "val": 20, "test": 20} if preset == "smoke" else {"train": 999999, "val": 999999, "test": 999999}
        counts: dict[tuple[str, str], int] = defaultdict(int)
        raw_items: dict[str, list[tuple[str, np.ndarray]]] = {"train": [], "val": [], "test": []}
        with tarfile.open(tgz, "r|gz") as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                nm = m.name.lstrip("./")
                parts = nm.split("/")
                if len(parts) != 2 or parts[0].startswith("_"):
                    continue
                word = parts[0]
                sp = "test" if nm in test_set else ("val" if nm in val_set else "train")
                if counts[(sp, word)] >= per_w_cap[sp]:
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    _, wav = wavfile.read(io.BytesIO(f.read()))
                except Exception:
                    continue
                if wav.ndim > 1:
                    wav = wav[:, 0]
                arr = np.zeros(16000, dtype=np.float32)
                n_take = min(16000, len(wav))
                arr[:n_take] = wav[:n_take].astype(np.float32) / 32768.0
                raw_items[sp].append((word, arr))
                counts[(sp, word)] += 1
                words_found.add(word)

        words = sorted(words_found)
        w2i = {w: i for i, w in enumerate(words)}

        def _conv(items: list[tuple[str, np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor]:
            if not items:
                return torch.empty((0, 40, 32), dtype=torch.float16), torch.empty(0, dtype=torch.long)
            w_arr = torch.from_numpy(np.stack([a for _, a in items], axis=0))
            y_arr = torch.tensor([w2i[w] for w, _ in items], dtype=torch.long)
            return _waves_to_mel32(w_arr, mel_fb, hann, device=device), y_arr

        X_tr, y_tr = _conv(raw_items["train"])
        X_va, y_va = _conv(raw_items["val"])
        X_te, y_te = _conv(raw_items["test"])
        del raw_items
        torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_va": X_va, "y_va": y_va, "X_te": X_te, "y_te": y_te, "words": words}, cache_path)
        print(f"Cached Speech Commands ({len(words)} words): tr={len(y_tr)}, va={len(y_va)}, te={len(y_te)}", flush=True)

    if split == "val":
        return X_tr.float(), y_tr, X_va.float(), y_va, words
    return torch.cat([X_tr, X_va], dim=0).float(), torch.cat([y_tr, y_va], dim=0), X_te.float(), y_te, words
