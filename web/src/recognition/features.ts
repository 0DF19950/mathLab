// TypeScript port of recognizer/mathlab_recognizer/features.py.
// It must stay numerically identical to the Python version, since the model
// was trained on what the Python code produces.

export const RESAMPLE_STEP = 0.05;
export const MAX_POINTS = 1024;
export const N_FEATURES = 5;

type XY = [number, number];

/** Points evenly spaced along the polyline (numpy.interp semantics). */
function resampleStroke(xy: XY[], step: number): XY[] {
  if (xy.length < 2) return xy.slice(0, 1);
  const cum = [0];
  for (let i = 1; i < xy.length; i++) {
    cum.push(cum[i - 1] + Math.hypot(xy[i][0] - xy[i - 1][0], xy[i][1] - xy[i - 1][1]));
  }
  const total = cum[cum.length - 1];
  if (total < 1e-9) return xy.slice(0, 1);
  const n = Math.max(2, Math.ceil(total / step) + 1);
  const out: XY[] = [];
  let j = 0;
  for (let k = 0; k < n; k++) {
    const t = n === 1 ? 0 : (total * k) / (n - 1);
    // numpy.interp: right-most segment with cum[j] <= t
    while (j < cum.length - 2 && cum[j + 1] <= t) j++;
    if (t >= total) {
      out.push([xy[xy.length - 1][0], xy[xy.length - 1][1]]);
      continue;
    }
    const span = cum[j + 1] - cum[j];
    const a = span > 0 ? (t - cum[j]) / span : 0;
    out.push([xy[j][0] + a * (xy[j + 1][0] - xy[j][0]), xy[j][1] + a * (xy[j + 1][1] - xy[j][1])]);
  }
  return out;
}

/** strokes: list of [x, y] point lists in drawing order -> rows of (x, y, pen_up). */
export function normalizeStrokes(strokes: XY[][], step = RESAMPLE_STEP, maxPoints = MAX_POINTS): number[][] {
  const clean = strokes.filter((s) => s.length > 0 && s.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y)));
  if (!clean.length) return [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of clean) for (const [x, y] of s) {
    minX = Math.min(minX, x); minY = Math.min(minY, y);
    maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
  }
  const scale = Math.max(maxY - minY, 0.1 * (maxX - minX), 1e-6);
  const norm = clean.map((s) => s.map(([x, y]) => [(x - minX) / scale, (y - minY) / scale] as XY));

  for (;;) {
    const pts: number[][] = [];
    for (const s of norm) {
      const r = resampleStroke(s, step);
      r.forEach(([x, y], i) => pts.push([x, y, i === r.length - 1 ? 1 : 0]));
    }
    if (pts.length <= maxPoints) return pts;
    step *= (pts.length / maxPoints) * 1.05;
  }
}

/** (N, 3) x,y,pen_up -> flat Float32Array of (N, 5) x,y,dx,dy,pen_up. */
export function pointFeatures(pts: number[][]): Float32Array {
  const n = pts.length;
  const f = new Float32Array(n * N_FEATURES);
  const xs = Float32Array.from(pts, (p) => p[0]);
  const ys = Float32Array.from(pts, (p) => p[1]);
  let meanY = 0;
  for (let i = 0; i < n; i++) meanY += ys[i];
  meanY = n ? Math.fround(meanY / n) : 0;
  for (let i = 0; i < n; i++) {
    const o = i * N_FEATURES;
    f[o] = xs[i];
    f[o + 1] = ys[i] - meanY;
    f[o + 2] = i ? xs[i] - xs[i - 1] : 0;
    f[o + 3] = i ? ys[i] - ys[i - 1] : 0;
    f[o + 4] = pts[i][2];
  }
  return f;
}

/** Best-path CTC decoding over log-probs (T, V). Returns ids and mean max-prob. */
export function greedyDecode(logProbs: Float32Array, T: number, V: number): { ids: number[]; confidence: number } {
  const ids: number[] = [];
  let prev = -1;
  let confSum = 0;
  for (let t = 0; t < T; t++) {
    let best = 0;
    let bestLp = -Infinity;
    for (let v = 0; v < V; v++) {
      const lp = logProbs[t * V + v];
      if (lp > bestLp) { bestLp = lp; best = v; }
    }
    confSum += Math.exp(bestLp);
    if (best !== prev && best !== 0) ids.push(best);
    prev = best;
  }
  return { ids, confidence: T ? confSum / T : 0 };
}

/** Token ids -> LaTeX (mirrors tokenizer.detokenize; ids 0/1 are blank/unk). */
export function detokenize(ids: number[], itos: string[]): string {
  let out = "";
  for (const id of ids) {
    if (id <= 1) continue;
    const tok = itos[id];
    if (out && /\\[a-zA-Z]+$/.test(out) && /^[a-zA-Z]/.test(tok)) out += " ";
    out += tok;
  }
  return out;
}
