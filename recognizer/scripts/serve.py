"""HTTP API for handwriting recognition.

    python scripts/serve.py --checkpoint checkpoints/best.pt --port 8000

POST /api/recognize  {"strokes": [[[x, y], ...], ...]}
  -> {"latex": "\\frac{a}{b}", "confidence": 0.93, "ms": 12.3}
GET  /api/health
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathlab_recognizer.inference import Recognizer  # noqa: E402


class RecognizeRequest(BaseModel):
    strokes: list[list[list[float]]] = Field(..., max_length=2000)


def build_app(recognizer: Recognizer) -> FastAPI:
    app = FastAPI(title="mathLab recognizer")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health")
    def health():
        try:
            recognizer._maybe_reload()
            return {"ok": True, **recognizer.info}
        except FileNotFoundError as e:
            return {"ok": False, "error": str(e)}

    @app.post("/api/recognize")
    def recognize(req: RecognizeRequest):
        if sum(len(s) for s in req.strokes) > 50000:
            raise HTTPException(413, "too many points")
        t0 = time.perf_counter()
        try:
            result = recognizer.recognize(req.strokes)
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
        result["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result

    return app


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    # Your own training run wins; otherwise use the weights shipped in the repo.
    default_ck = here / "checkpoints" / "best.pt"
    if not default_ck.exists():
        default_ck = here / "models" / "mathlab-ctc-small.pt"
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(default_ck))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    uvicorn.run(build_app(Recognizer(args.checkpoint, args.device)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
