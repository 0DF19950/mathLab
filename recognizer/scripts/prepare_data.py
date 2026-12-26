"""Convert MathWriting InkML files into compact, memory-mappable arrays.

    python scripts/prepare_data.py --root ../mathwriting-2024 --out data/cache

For each split this writes
    <split>_points.npy   float16 (N_total, 3)  x, y, pen_up (normalized)
    <split>_offsets.npy  int64   (n_inks + 1,)
    <split>_labels.json  list of normalized LaTeX labels
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathlab_recognizer.features import normalize_strokes  # noqa: E402
from mathlab_recognizer.inkml import read_inkml_file  # noqa: E402

SPLITS = ["train", "valid", "test", "symbols", "synthetic"]


def _process(path: str):
    try:
        ink = read_inkml_file(path)
        pts = normalize_strokes([s[:2].T for s in ink.strokes])
        if len(pts) < 2 or not ink.label:
            return None
        return pts.astype(np.float16), ink.label
    except Exception as e:  # corrupted file: skip it
        print(f"skip {path}: {e}", file=sys.stderr)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../mathwriting-2024")
    ap.add_argument("--out", default="data/cache")
    ap.add_argument("--splits", nargs="*", default=SPLITS)
    ap.add_argument("--limit", type=int, default=0, help="max inks per split (0 = all)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        d = Path(args.root) / split
        if not d.is_dir():
            print(f"[{split}] missing, skipped")
            continue
        files = sorted(str(p) for p in d.glob("*.inkml"))
        if args.limit:
            files = files[: args.limit]
        t0 = time.time()
        pts_list, labels = [], []
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap(_process, files, chunksize=256)):
                if r is not None:
                    pts_list.append(r[0])
                    labels.append(r[1])
                if i % 20000 == 0:
                    print(f"[{split}] {i}/{len(files)} {time.time() - t0:.0f}s", flush=True)
        offsets = np.zeros(len(pts_list) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(p) for p in pts_list])
        np.save(out / f"{split}_points.npy", np.concatenate(pts_list, axis=0))
        np.save(out / f"{split}_offsets.npy", offsets)
        (out / f"{split}_labels.json").write_text(json.dumps(labels, ensure_ascii=False))
        lens = np.diff(offsets)
        print(f"[{split}] done: {len(labels)} inks, points median={np.median(lens):.0f} "
              f"p95={np.percentile(lens, 95):.0f} max={lens.max()} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
