"""Evaluate a checkpoint: token CER on the valid or test split.

    python scripts/evaluate.py --checkpoint checkpoints/best.pt --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathlab_recognizer.data import InkDataset, InkSplit, collate, length_bucketed_batches  # noqa: E402
from mathlab_recognizer.model import InkCTCModel  # noqa: E402
from mathlab_recognizer.tokenizer import Vocab  # noqa: E402
from train import evaluate, pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", type=int, default=10, help="print this many examples")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = InkCTCModel(**ck["config"])
    model.load_state_dict(ck["model"])
    model.to(device)
    vocab = Vocab(ck["vocab"][2:])

    split = InkSplit(args.cache, args.split)
    ds = InkDataset([split], vocab, train=False)
    idx = range(min(args.limit, len(ds))) if args.limit else None
    batches = length_bucketed_batches(ds.lengths(), 16384, 128, indices=idx, shuffle=False)
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate)
    cer, pairs = evaluate(model, loader, vocab, device)
    exact = sum(t == p for t, p in pairs) / max(1, len(pairs))
    print(f"{args.split}: {len(pairs)} inks  CER {cer * 100:.2f}%  exact match {exact * 100:.1f}%  "
          f"(checkpoint step {ck.get('step')})")
    for truth, pred in pairs[: args.show]:
        print(f"  {'OK ' if truth == pred else 'ERR'} truth={truth}\n      pred ={pred}")


if __name__ == "__main__":
    main()
