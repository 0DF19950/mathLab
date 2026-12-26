"""Datasets over the arrays produced by scripts/prepare_data.py."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import augment, point_features
from .tokenizer import Vocab


class InkSplit:
    """A memory-mapped split: points + offsets + labels."""

    def __init__(self, cache_dir: str | Path, split: str):
        cache_dir = Path(cache_dir)
        self.path = cache_dir / f"{split}_points.npy"
        self.offsets = np.load(cache_dir / f"{split}_offsets.npy")
        self.labels: list[str] = json.loads((cache_dir / f"{split}_labels.json").read_text())
        self._points = None

    @property
    def points(self) -> np.ndarray:
        if self._points is None:  # opened lazily so it works in DataLoader workers
            self._points = np.load(self.path, mmap_mode="r")
        return self._points

    def __len__(self) -> int:
        return len(self.labels)

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def get(self, i: int) -> tuple[np.ndarray, str]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return np.asarray(self.points[a:b], dtype=np.float32), self.labels[i]

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_points"] = None
        return s


class InkDataset(Dataset):
    """Concatenation of several splits; items are (features, token ids)."""

    def __init__(self, splits: list[InkSplit], vocab: Vocab, train: bool):
        self.splits = splits
        self.vocab = vocab
        self.train = train
        self.index = [(s, i) for s in range(len(splits)) for i in range(len(splits[s]))]
        self._rng = None

    def __len__(self) -> int:
        return len(self.index)

    def lengths(self) -> np.ndarray:
        return np.concatenate([s.lengths() for s in self.splits])

    def __getitem__(self, k: int):
        if self._rng is None:
            self._rng = np.random.default_rng(random.randrange(1 << 30))
        s, i = self.index[k]
        pts, label = self.splits[s].get(i)
        if self.train:
            pts = augment(pts, self._rng)
        return torch.from_numpy(point_features(pts)), torch.tensor(self.vocab.encode(label), dtype=torch.long)


PAD_MULTIPLE = 64


def padded_length(n: int) -> int:
    return max(PAD_MULTIPLE, -(-n // PAD_MULTIPLE) * PAD_MULTIPLE)


def length_bucketed_batches(lengths: np.ndarray, max_points: int, max_batch: int,
                            indices: np.ndarray | None = None, shuffle: bool = True,
                            seed: int = 0, drop_last: bool | None = None) -> list[list[int]]:
    """Groups samples into fixed-shape buckets (padded length x batch size).

    Every bucket has one padded length (a multiple of 64) and one batch size,
    so there are only a handful of distinct tensor shapes. This matters a lot
    on Apple MPS, which recompiles kernels for every new shape.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(lengths)) if indices is None else np.asarray(indices)
    drop_last = shuffle if drop_last is None else drop_last
    buckets: dict[int, list[int]] = {}
    for j in idx:
        buckets.setdefault(padded_length(int(lengths[j])), []).append(int(j))
    batches = []
    for T, items in buckets.items():
        if shuffle:
            items = list(rng.permutation(items))
        bs = max(1, min(max_batch, max_points // T))
        for c in range(0, len(items), bs):
            b = items[c:c + bs]
            if len(b) == bs or not drop_last:
                batches.append(b)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(batch):
    feats, labels = zip(*batch)
    lengths = torch.tensor([f.size(0) for f in feats], dtype=torch.long)
    T = padded_length(int(lengths.max()))
    x = torch.zeros(len(feats), T, feats[0].size(1))
    for k, f in enumerate(feats):
        x[k, : f.size(0)] = f
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    targets = torch.cat(labels) if labels else torch.zeros(0, dtype=torch.long)
    return x, lengths, targets, label_lengths
