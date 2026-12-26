"""Strip a training checkpoint down to inference weights (fp16, no optimizer).

    python scripts/export_model.py checkpoints/best.pt models/mathlab-ctc-small.pt
"""

import sys
from pathlib import Path

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
out = {
    "model": {k: v.half() if v.is_floating_point() else v for k, v in ck["model"].items()},
    "config": ck["config"],
    "vocab": ck["vocab"],
    "step": ck.get("step"),
    "valid_cer": ck.get("valid_cer"),
}
Path(dst).parent.mkdir(parents=True, exist_ok=True)
torch.save(out, dst)
print(f"wrote {dst} ({Path(dst).stat().st_size / 1e6:.1f} MB), step {out['step']}, valid CER {out['valid_cer']}")
