"""Train the CTC Transformer on MathWriting.

    python scripts/train.py --cache data/cache --out checkpoints --max-minutes 120

Training data: train + symbols + a random fraction of synthetic per epoch.
Validation: token CER (greedy decoding) on a fixed subset of `valid`.
The best checkpoint (lowest valid CER) is written to <out>/best.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathlab_recognizer.data import InkDataset, InkSplit, collate, length_bucketed_batches  # noqa: E402
from mathlab_recognizer.metrics import compute_cer  # noqa: E402
from mathlab_recognizer.model import InkCTCModel, greedy_decode  # noqa: E402
from mathlab_recognizer.tokenizer import Vocab  # noqa: E402


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, vocab, device, max_batches=None):
    model.eval()
    pairs = []
    for b, (x, lengths, targets, label_lengths) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        log_probs, out_len = model(x.to(device), lengths.to(device))
        decoded = greedy_decode(log_probs.float().cpu(), out_len.cpu())
        offs = np.concatenate([[0], np.cumsum(label_lengths.numpy())])
        for k, (ids, _) in enumerate(decoded):
            truth = vocab.decode(targets[offs[k]:offs[k + 1]].tolist())
            pairs.append((truth, vocab.decode(ids)))
    model.train()
    return compute_cer(pairs), pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--synthetic-fraction", type=float, default=0.25)
    ap.add_argument("--batch-points", type=int, default=16384, help="max padded points per batch")
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--valid-size", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    print(f"device={device}", flush=True)

    cache = Path(args.cache)
    names = [n for n in ["train", "symbols", "synthetic"] if (cache / f"{n}_labels.json").exists()]
    splits = [InkSplit(cache, n) for n in names]
    valid = InkSplit(cache, "valid")

    vocab_path = out / "vocab.json"
    if vocab_path.exists():
        vocab = Vocab.load(vocab_path)
    else:
        vocab = Vocab.build([lab for s in splits for lab in s.labels])
        vocab.save(vocab_path)
    print(f"splits={names} sizes={[len(s) for s in splits]} vocab={len(vocab)}", flush=True)

    train_ds = InkDataset(splits, vocab, train=True)
    lengths = train_ds.lengths()
    split_of = np.concatenate([np.full(len(s), k) for k, s in enumerate(splits)])
    is_synth = split_of == (names.index("synthetic") if "synthetic" in names else -1)

    valid_ds = InkDataset([valid], vocab, train=False)
    rng = np.random.default_rng(0)
    vidx = rng.choice(len(valid), size=min(args.valid_size, len(valid)), replace=False)
    valid_batches = length_bucketed_batches(valid_ds.lengths(), args.batch_points, args.max_batch,
                                            indices=vidx, shuffle=False)
    valid_loader = DataLoader(valid_ds, batch_sampler=valid_batches, collate_fn=collate, num_workers=0)

    model = InkCTCModel(len(vocab), d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                        ff_dim=args.ff).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    step, best_cer, epoch = 0, float("inf"), 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step, best_cer = ck.get("step", 0), ck.get("valid_cer", float("inf"))
        print(f"resumed from step {step}, best cer {best_cer:.4f}", flush=True)

    # Estimate total steps for the cosine schedule from the time budget after a warm-up measurement.
    est_total = args.max_steps or 60000

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = min(1.0, (s - args.warmup) / max(1, est_total - args.warmup))
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    def save(path, cer):
        torch.save({"model": model.state_dict(), "config": model.config, "vocab": vocab.itos,
                    "step": step, "valid_cer": cer, "opt": opt.state_dict()}, path)

    t0 = time.time()
    deadline = t0 + args.max_minutes * 60
    log = open(out / "train_log.jsonl", "a")
    running, n_running, done = 0.0, 0, False
    timed = False
    start_step = step
    while not done:
        epoch += 1
        keep = ~is_synth | (np.random.default_rng(epoch).random(len(lengths)) < args.synthetic_fraction)
        batches = length_bucketed_batches(lengths, args.batch_points, args.max_batch,
                                          indices=np.nonzero(keep)[0], seed=epoch)
        loader = DataLoader(train_ds, batch_sampler=batches, collate_fn=collate,
                            num_workers=args.workers, prefetch_factor=4 if args.workers else None)
        print(f"epoch {epoch}: {len(batches)} batches", flush=True)
        for x, lens, targets, label_lens in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            log_probs, out_len = model(x.to(device), lens.to(device))
            # CTC on CPU: robust across backends (MPS has no native CTC kernel).
            loss = ctc(log_probs.float().cpu().transpose(0, 1), targets, out_len.cpu(), label_lens)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            running += loss.item()
            n_running += 1

            if not timed and step - start_step == 200 and not args.max_steps:
                # Plan the cosine schedule from the measured speed and the remaining time budget.
                per_step = (time.time() - t0) / (step - start_step)
                est_total = int(step + (deadline - time.time()) / per_step)
                timed = True
                print(f"~{per_step:.3f}s/step -> schedule for {est_total} steps", flush=True)

            if step % 100 == 0:
                print(f"step {step} loss {running / n_running:.3f} lr {lr_at(step):.2e} "
                      f"{(time.time() - t0) / 60:.1f}min", flush=True)
                running, n_running = 0.0, 0

            finish = time.time() > deadline or (args.max_steps and step >= args.max_steps)
            if step % args.eval_every == 0 or finish:
                cer, pairs = evaluate(model, valid_loader, vocab, device)
                print(f"[eval] step {step} valid CER {cer * 100:.2f}%", flush=True)
                for truth, pred in pairs[:3]:
                    print(f"   truth: {truth}\n   pred:  {pred}", flush=True)
                log.write(json.dumps({"step": step, "valid_cer": cer, "minutes": (time.time() - t0) / 60}) + "\n")
                log.flush()
                save(out / "last.pt", cer)
                if cer < best_cer:
                    best_cer = cer
                    save(out / "best.pt", cer)
                    print(f"   new best -> {out / 'best.pt'}", flush=True)
            if finish:
                done = True
                break
    print(f"finished: {step} steps, best valid CER {best_cer * 100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
