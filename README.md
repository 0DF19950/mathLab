# mathLab — real-time whiteboard with handwritten-math recognition

A collaborative whiteboard built on [Excalidraw](https://github.com/excalidraw/excalidraw)
that recognizes handwritten mathematics and turns it into typeset LaTeX. The
recognizer is trained from scratch on Google's
[MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting)
dataset.

**Live demo: https://0df19950.github.io/mathLab/**. It's static, so
handwriting recognition runs entirely in your browser (the same model,
exported to ONNX), and collaboration syncs between tabs of the same browser.
For live collaboration across devices, run the full app (below).

- **Real-time collaboration**: share the room link; everyone sees strokes,
  cursors and selections live. Rooms persist on the server.
- **Math ink**: write an expression with the pen tool. When you pause, the
  strokes are grouped, recognized, and a card appears above them with the
  rendered formula and its LaTeX. Edit the LaTeX if needed, press **Convert**
  (or Enter), and the strokes are replaced by a typeset formula (an SVG image
  that syncs to everyone).
- **Recognize selection**: select any freedraw strokes (yours or a
  collaborator's, or strokes from an earlier session) and click
  **∑ Recognize**. Auto-recognition only looks at strokes you drew in the
  current session, so collaborators' writing never pops up cards for you.
- **Edit later**: select a converted formula to edit its LaTeX and re-render it.

```
 browser (Excalidraw + React)            Node collab server             Python recognizer
 ┌───────────────────────────┐  ws   ┌──────────────────────────┐ HTTP ┌─────────────────────────┐
 │ freedraw strokes ─────────┼──────▶│ rooms, reconcile by       │      │ FastAPI /api/recognize  │
 │ reconcileElements ◀───────┼───────│ element version, persist  │      │ CTC Transformer (5.4M)  │
 │ /api/recognize ───────────┼──────▶│ /api proxy ───────────────┼─────▶│ trained on MathWriting  │
 │ MathJax → SVG image       │       └──────────────────────────┘      └─────────────────────────┘
 └───────────────────────────┘
```

## Quick start

Requirements: Node 20+, Python 3.10+.

```bash
./dev.sh
```

Then open http://localhost:5173. A room id is added to the URL
(`#room=...`); open the same URL in another browser/device on your network to
collaborate (Vite also prints a `Network:` URL).

The recognizer loads `recognizer/checkpoints/best.pt` if you trained one,
otherwise the weights shipped in `recognizer/models/mathlab-ctc-small.pt`.

### Static demo (GitHub Pages)

The demo build swaps the two backends for browser-only ones:
recognition uses `onnxruntime-web` (the ONNX export matches PyTorch exactly on
the test inks checked), and collaboration uses a `BroadcastChannel` +
`localStorage` hub that speaks the server's protocol.

```bash
.venv/bin/pip install -r recognizer/requirements-export.txt   # once
(cd recognizer && ../.venv/bin/python scripts/export_onnx.py --checkpoint checkpoints/best.pt)
./deploy-pages.sh        # builds web/dist-pages and force-pushes it to the gh-pages branch
```

Build switches: `VITE_RECOGNIZER=server|browser|auto` (auto falls back to the
browser if `/api/health` doesn't answer) and `VITE_COLLAB=server|local`.

### Production-style run

```bash
cd web && npm run build          # outputs web/dist, served by the collab server
cd ../server && PORT=3002 node index.js
.venv/bin/python recognizer/scripts/serve.py --port 8000
```

Everything is then served from http://localhost:3002. Set `RECOGNIZER_URL` if
the recognizer runs elsewhere.

## Repository layout

| Path | What |
| --- | --- |
| `web/` | React + Vite app. `App.tsx` (board, auto-recognition), `collab.ts` (Socket.IO sync using Excalidraw's `reconcileElements`), `ink.ts` (freedraw → strokes, stroke clustering), `MathCard.tsx` (KaTeX preview / edit), `mathRender.ts` (MathJax LaTeX → SVG). |
| `server/` | Socket.IO room server: element-version reconciliation (same precedence rules as Excalidraw), file sync, cursor relay, JSON persistence in `server/data/rooms/`, `/api` proxy, static hosting of `web/dist`. |
| `recognizer/` | Data pipeline, model, training, evaluation and the HTTP API. |
| `mathwriting_code_examples.ipynb` | Google's reference notebook for the dataset (Apache 2.0). |

## The recognizer

**Data.** `scripts/prepare_data.py` parses all ~650k InkML files (train,
valid, test, symbols, synthetic) in parallel, normalizes every ink (origin
shift, height ≈ 1), resamples strokes at a fixed spatial step, and stores
everything as memory-mapped arrays (~900 MB, ~6 min on an M3). Labels are the
`normalizedLabel` field, tokenized with the notebook's reference tokenizer
(255-token vocabulary).

**Model.** A CTC Transformer over pen points, the same family as the
MathWriting paper's CTC baseline, scaled down for a laptop:
per-point features `(x, y, dx, dy, pen_up)` → MLP → conv (2× subsampling) →
6-layer pre-norm Transformer encoder (d=256, 4 heads) → CTC over LaTeX tokens.
Timestamps are deliberately not used, because whiteboard strokes don't carry
reliable ones; the same normalization code runs for training and for
whiteboard input.

**Training.** Train + symbols + a random 25 % of synthetic inks per epoch,
random affine augmentation, AdamW with warm-up and cosine decay,
fixed-shape length buckets (important on Apple MPS, which recompiles kernels
for every new tensor shape).

```bash
cd recognizer
../.venv/bin/python scripts/prepare_data.py --root ../mathwriting-2024 --out data/cache
../.venv/bin/python scripts/train.py --cache data/cache --out checkpoints --max-minutes 150
../.venv/bin/python scripts/evaluate.py --checkpoint checkpoints/best.pt --split test
../.venv/bin/python scripts/export_model.py checkpoints/best.pt models/mathlab-ctc-small.pt
```

The API server hot-reloads `best.pt` whenever training writes a better one,
so you can draw on the board while the model trains.

**Results.** The shipped model gets **10.4 % CER** (token level) and **38.5 %
exact match** on the full MathWriting test split (9.7 % validation CER), after
about 2 h 20 min of training on a MacBook. Details are in [`recognizer/RESULTS.md`](recognizer/RESULTS.md). For
reference, the MathWriting paper reports ~4.6 % test CER with a larger CTC
Transformer trained much longer on accelerators; this laptop model is
smaller and trained for a few hours, so expect more mistakes, especially on long
or deeply nested expressions. Training longer (`--max-minutes`), a larger model
(`--d-model 384 --layers 8`) or the full synthetic set (`--synthetic-fraction 1`)
all help.

## Dataset

The MathWriting dataset is **not** in this repository (9+ GB). Download it
and extract it next to this README:

```bash
wget https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz
tar zxf mathwriting-2024.tgz
```

## Licenses

- Code in this repository: MIT (see `LICENSE`).
- MathWriting data is CC BY-NC-SA 4.0; the shipped model weights are trained
  on it and are provided for **non-commercial** use under the same terms.
- Excalidraw (MIT), MathJax (Apache 2.0), KaTeX (MIT).
- `mathwriting_code_examples.ipynb` and the adapted InkML reader/tokenizer:
  Google LLC, Apache 2.0.
