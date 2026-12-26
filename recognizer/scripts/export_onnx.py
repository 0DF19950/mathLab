"""Export a checkpoint to ONNX for in-browser recognition (onnxruntime-web).

    python scripts/export_onnx.py --checkpoint checkpoints/best.pt --out ../web/public/model

Writes model.onnx (fp32; --quantize for int8), vocab.json
and meta.json, then checks the ONNX output against PyTorch on real inks.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathlab_recognizer.features import normalize_strokes, point_features  # noqa: E402
from mathlab_recognizer.inkml import read_inkml_file  # noqa: E402
from mathlab_recognizer.model import InkCTCModel, greedy_decode  # noqa: E402
from mathlab_recognizer.tokenizer import Vocab  # noqa: E402


class SingleInk(nn.Module):
    """Batch of one, no padding: (1, T, 5) -> log-probs (1, T', V)."""

    def __init__(self, model: InkCTCModel):
        super().__init__()
        self.m = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.m
        h = m.inp(x)
        h = m.conv(h.transpose(1, 2)).transpose(1, 2)
        h = m.pos(h)
        h = m.encoder(h)
        return m.head(m.norm(h)).log_softmax(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--out", default="../web/public/model")
    ap.add_argument("--quantize", action="store_true", help="int8 weights (smaller, but changes ~40%% of outputs)")
    ap.add_argument("--check-dir", default="../mathwriting-2024/test")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = InkCTCModel(**ck["config"])
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    model.eval()
    wrapper = SingleInk(model).eval()
    vocab = Vocab(ck["vocab"][2:])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp32 = out / "model.fp32.onnx"
    dummy = torch.randn(1, 200, 5)
    T = torch.export.Dim("T", min=4, max=1024)
    prog = torch.onnx.export(
        wrapper, (dummy,), input_names=["points"], output_names=["log_probs"],
        dynamic_shapes={"x": {1: T}}, opset_version=18, dynamo=True, external_data=False,
    )
    prog.save(str(fp32))
    final = out / "model.onnx"
    if not args.quantize:
        fp32.replace(final)
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32), str(final), weight_type=QuantType.QInt8)
        fp32.unlink()
    (out / "vocab.json").write_text(json.dumps(ck["vocab"], ensure_ascii=False))
    (out / "meta.json").write_text(json.dumps({"step": ck.get("step"), "valid_cer": ck.get("valid_cer")}))
    print(f"wrote {final} ({final.stat().st_size / 1e6:.1f} MB)")

    # Parity check on real inks: PyTorch vs ONNX Runtime decoded strings.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    files = sorted(glob.glob(f"{args.check_dir}/*.inkml"))[:200]
    same = 0
    for f in files:
        ink = read_inkml_file(f)
        x = point_features(normalize_strokes([s[:2].T for s in ink.strokes]))[None]
        with torch.no_grad():
            lp_t = wrapper(torch.from_numpy(x))
        lp_o = torch.from_numpy(sess.run(None, {"points": x})[0])
        n = torch.tensor([lp_t.size(1)])
        a = vocab.decode(greedy_decode(lp_t, n)[0][0])
        b = vocab.decode(greedy_decode(lp_o, n)[0][0])
        same += a == b
    print(f"parity: {same}/{len(files)} identical decodes (PyTorch vs ONNX)")


if __name__ == "__main__":
    main()
