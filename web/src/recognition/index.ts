// Recognizer backends.
//   server  - POST /api/recognize on the Python service (PyTorch)
//   browser - the same model exported to ONNX, run with onnxruntime-web
// VITE_RECOGNIZER = "server" | "browser" | "auto" (default auto: server if it
// answers /api/health, otherwise in the browser).

import type { Stroke } from "../ink";
import { detokenize, greedyDecode, N_FEATURES, normalizeStrokes, pointFeatures } from "./features";

export type RecResult = { latex: string; confidence: number; ms: number };
export type RecInfo = { ok: boolean; backend: "server" | "browser"; step?: number; valid_cer?: number; error?: string };

export interface Recognizer {
  backend: "server" | "browser";
  info(): Promise<RecInfo>;
  recognize(strokes: Stroke[]): Promise<RecResult>;
}

class ServerRecognizer implements Recognizer {
  backend = "server" as const;
  async info(): Promise<RecInfo> {
    try {
      const r = await fetch("/api/health");
      return { backend: this.backend, ...(await r.json()) };
    } catch {
      return { ok: false, backend: this.backend, error: "recognizer offline" };
    }
  }
  async recognize(strokes: Stroke[]): Promise<RecResult> {
    const res = await fetch("/api/recognize", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ strokes }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || data.error || res.statusText);
    return data;
  }
}

class BrowserRecognizer implements Recognizer {
  backend = "browser" as const;
  private loading: Promise<{ session: any; ort: any; itos: string[]; meta: any }> | null = null;
  private base = `${import.meta.env.BASE_URL}model/`;

  private load() {
    this.loading ??= (async () => {
      const ort = await import("onnxruntime-web/wasm"); // CPU-only build: much smaller than the WebGPU one
      ort.env.wasm.numThreads = 1; // GitHub Pages can't send the COOP/COEP headers threads need
      const [session, itos, meta] = await Promise.all([
        ort.InferenceSession.create(`${this.base}model.onnx`, { executionProviders: ["wasm"] }),
        fetch(`${this.base}vocab.json`).then((r) => r.json()),
        fetch(`${this.base}meta.json`).then((r) => r.json()).catch(() => ({})),
      ]);
      return { session, ort, itos, meta };
    })().catch((e) => {
      this.loading = null;
      throw e;
    });
    return this.loading;
  }

  async info(): Promise<RecInfo> {
    try {
      const { meta } = await this.load();
      return { ok: true, backend: this.backend, ...meta };
    } catch (e: any) {
      return { ok: false, backend: this.backend, error: e.message };
    }
  }

  async recognize(strokes: Stroke[]): Promise<RecResult> {
    const t0 = performance.now();
    const { session, ort, itos } = await this.load();
    const pts = normalizeStrokes(strokes);
    if (pts.length < 4) return { latex: "", confidence: 0, ms: 0 };
    const x = new ort.Tensor("float32", pointFeatures(pts), [1, pts.length, N_FEATURES]);
    const out = await session.run({ points: x });
    const lp = out.log_probs;
    const [, T, V] = lp.dims as number[];
    const { ids, confidence } = greedyDecode(lp.data as Float32Array, T, V);
    return { latex: detokenize(ids, itos), confidence, ms: Math.round((performance.now() - t0) * 10) / 10 };
  }
}

export async function createRecognizer(): Promise<Recognizer> {
  const mode = (import.meta.env.VITE_RECOGNIZER ?? "auto") as string;
  if (mode === "browser") return new BrowserRecognizer();
  const server = new ServerRecognizer();
  if (mode === "server") return server;
  const info = await server.info();
  return info.ok ? server : new BrowserRecognizer();
}
