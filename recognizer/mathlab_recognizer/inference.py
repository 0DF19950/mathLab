"""Load a trained checkpoint and recognize whiteboard strokes."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch

from .features import normalize_strokes, point_features
from .model import InkCTCModel, greedy_decode
from .tokenizer import Vocab


class Recognizer:
    """Thread-safe wrapper that reloads the checkpoint when the file changes."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        self.path = Path(checkpoint)
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._mtime = None
        self.model: InkCTCModel | None = None
        self.vocab: Vocab | None = None
        self.info: dict = {}

    def _maybe_reload(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"no checkpoint at {self.path} (train one with scripts/train.py)")
        mtime = self.path.stat().st_mtime
        if mtime == self._mtime:
            return
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        model = InkCTCModel(**ck["config"])
        model.load_state_dict(ck["model"])
        model.to(self.device).eval()
        self.model, self.vocab = model, Vocab(ck["vocab"][2:])
        self.info = {"step": ck.get("step"), "valid_cer": ck.get("valid_cer"), "checkpoint": str(self.path)}
        self._mtime = mtime

    @torch.no_grad()
    def recognize(self, strokes: list[list[list[float]]]) -> dict:
        """strokes: list of strokes, each a list of [x, y] points (screen coords, y down)."""
        with self._lock:
            self._maybe_reload()
            arrays = [np.asarray(s, dtype=np.float64)[:, :2] for s in strokes if len(s) > 0]
            pts = normalize_strokes(arrays)
            if len(pts) < 2:
                return {"latex": "", "confidence": 0.0}
            x = torch.from_numpy(point_features(pts)).unsqueeze(0).to(self.device)
            log_probs, out_len = self.model(x, torch.tensor([len(pts)], device=self.device))
            ids, conf = greedy_decode(log_probs.cpu(), out_len.cpu())[0]
            return {"latex": self.vocab.decode(ids), "confidence": round(conf, 4)}
