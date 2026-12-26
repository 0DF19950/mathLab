# Recognizer results

Model shipped in `models/mathlab-ctc-small.pt` (fp16 weights, 10.8 MB) and in
the GitHub Pages demo as `model.onnx` (fp32, 26.3 MB).

| Split | Inks | CER (token level) | Exact match |
|---|---:|---:|---:|
| valid (2,000-ink subset used during training) | 2,000 | **9.72 %** | – |
| test (full) | 7,644 | **10.35 %** | **38.5 %** |

CER is the token edit distance divided by the number of reference tokens, using
the MathWriting reference tokenizer on `normalizedLabel`. Exact match means the
whole predicted LaTeX string equals the reference.

## Training run

- Hardware: MacBook (Apple MPS, 8 GB RAM), batch size up to 16,384 points.
- Data: `train` + `symbols` + 25 % of `synthetic` per epoch (632k inks available).
- Model: 5.4M parameters. 5 input features per point → MLP → 2× subsampling conv
  → 6-layer Transformer encoder (d=256, 4 heads, ff=1024) → CTC over 255 tokens.
- Optimiser: AdamW, lr 1e-3, 1,500 warm-up steps, cosine decay.
- Length: 13,691 steps in about 2 h 20 min of training. The run was resumed once,
  from step 2,000, after the laptop ran out of memory.

Validation CER during training:

| Step | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 | 13,691 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CER | 65.2 % | 23.7 % | 16.9 % | 13.5 % | 11.3 % | 10.2 % | **9.7 %** |

The curve was still falling when the time budget ran out, so a longer run
should help.

## Export checks

- fp16 `.pt` vs full checkpoint: 200/200 identical decodes on test inks.
- ONNX (fp32) vs PyTorch: 200/200 identical decodes. The int8 version
  (`--quantize`) matched only 120/200, so it is not used.
- Browser feature code (TypeScript) vs Python: largest difference 1.2e-7 over 100 inks.
- Speed: about 5 ms per expression in the Python server (CPU), and 30–40 ms in the
  browser (WASM, one thread) after a slower first call.

## Typical mistakes (test split)

| Reference | Prediction |
|---|---|
| `(x-y)/sqrt(2)` | `x-y/sqrt(2)` — dropped brackets |
| `p=(p_{x},p_{y},p_{z})` | `\rho=(p_{x},p_{y},p_{z})` — look-alike symbols |
| `m_{i,j}=x^{i}\cdot x^{j}` | `m_{ij}=x^{i},x^{j}` — small marks |
| `\sqrt{1-\omega^{2}r_{0}^{2}}` | `\sqrt{1-\omega^{2}\mu_{0}^{2}}` |
| `-a^{n}u[-n-1]` | `-a^{n}u[-n-1]` ✓ |
| `(\frac{lnN}{N})\rightarrow0` | `(\frac{lnN}{N})\rightarrow0` ✓ |

CTC emits tokens one by one with no grammar, so long or nested expressions can
come out with unbalanced braces. The card in the whiteboard lets you fix the
LaTeX before converting it.

Reproduce:

```bash
../.venv/bin/python scripts/evaluate.py --checkpoint models/mathlab-ctc-small.pt --split test
```
