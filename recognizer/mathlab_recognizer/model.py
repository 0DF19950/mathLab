"""CTC Transformer for online handwritten math recognition.

Input: a sequence of pen points (x, y, dx, dy, pen_up).
Output: per-frame log-probabilities over LaTeX tokens + CTC blank.

This follows the "CTC Transformer" baseline family from the MathWriting paper
(Gervais et al., 2024), scaled down so it trains on a laptop GPU.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .features import N_FEATURES


class SinusoidalPosition(nn.Module):
    def __init__(self, d: int, max_len: int = 4096):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


class InkCTCModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 6, n_heads: int = 4,
                 ff_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
                           n_heads=n_heads, ff_dim=ff_dim, dropout=dropout)
        self.inp = nn.Sequential(nn.Linear(N_FEATURES, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # Local context, then 2x temporal subsampling.
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1), nn.GELU(),
        )
        self.pos = SinusoidalPosition(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    @staticmethod
    def output_lengths(lengths: torch.Tensor) -> torch.Tensor:
        return (lengths + 1) // 2

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """x: (B, T, F), lengths: (B,). Returns log_probs (B, T', V), out_lengths (B,)."""
        h = self.inp(x)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        out_len = self.output_lengths(lengths)
        mask = torch.arange(h.size(1), device=h.device)[None, :] >= out_len[:, None]
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=mask)
        return self.head(self.norm(h)).log_softmax(-1), out_len


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[tuple[list[int], float]]:
    """Best-path CTC decoding. Returns (token ids, mean max-prob confidence)."""
    probs, best = log_probs.max(-1)
    out = []
    for b in range(best.size(0)):
        n = int(lengths[b])
        seq = best[b, :n].tolist()
        ids, prev = [], -1
        for t in seq:
            if t != prev and t != 0:
                ids.append(t)
            prev = t
        conf = float(probs[b, :n].exp().mean()) if n else 0.0
        out.append((ids, conf))
    return out
