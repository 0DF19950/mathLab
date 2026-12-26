"""Ink normalization and feature extraction.

The exact same code path is used for MathWriting inks (training) and for
strokes coming from the whiteboard (inference), so the two domains match.

Pipeline
  1. shift to origin, scale so that the ink height is ~1
  2. resample every stroke at a fixed spatial step (removes device/sample-rate
     differences, and the whiteboard has no reliable timestamps)
  3. per-point features: x, y, dx, dy, pen_up
"""

from __future__ import annotations

import numpy as np

RESAMPLE_STEP = 0.05
MAX_POINTS = 1024
N_FEATURES = 5


def _resample_stroke(xy: np.ndarray, step: float) -> np.ndarray:
    """xy: (n, 2). Returns points evenly spaced along the polyline."""
    if len(xy) < 2:
        return xy[:1]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-9:
        return xy[:1]
    n = max(2, int(np.ceil(total / step)) + 1)
    targets = np.linspace(0.0, total, n)
    x = np.interp(targets, cum, xy[:, 0])
    y = np.interp(targets, cum, xy[:, 1])
    return np.stack([x, y], axis=1)


def normalize_strokes(strokes: list[np.ndarray], step: float = RESAMPLE_STEP,
                      max_points: int = MAX_POINTS) -> np.ndarray:
    """strokes: list of point arrays shaped (n, 2+) in drawing order.

    Returns float32 array (N, 3) with columns x, y, pen_up.
    """
    strokes = [np.asarray(s, dtype=np.float64).reshape(-1, np.shape(s)[-1])[:, :2] for s in strokes if len(s)]
    strokes = [s for s in strokes if np.all(np.isfinite(s))]
    if not strokes:
        return np.zeros((0, 3), dtype=np.float32)

    allp = np.concatenate(strokes, axis=0)
    mn = allp.min(axis=0)
    w, h = allp.max(axis=0) - mn
    scale = max(h, 0.1 * w, 1e-6)
    strokes = [(s - mn) / scale for s in strokes]

    while True:
        out = []
        for s in strokes:
            r = _resample_stroke(s, step)
            pen = np.zeros((len(r), 1))
            pen[-1, 0] = 1.0
            out.append(np.concatenate([r, pen], axis=1))
        pts = np.concatenate(out, axis=0)
        if len(pts) <= max_points:
            return pts.astype(np.float32)
        step *= len(pts) / max_points * 1.05


def point_features(pts: np.ndarray) -> np.ndarray:
    """(N, 3) x,y,pen_up -> (N, 5) x,y,dx,dy,pen_up (float32)."""
    pts = np.asarray(pts, dtype=np.float32)
    xy = pts[:, :2]
    d = np.zeros_like(xy)
    if len(xy) > 1:
        d[1:] = xy[1:] - xy[:-1]
    # Centre vertically so the model sees y in roughly [-0.5, 0.5].
    xy = xy - np.array([0.0, xy[:, 1].mean() if len(xy) else 0.0], dtype=np.float32)
    return np.concatenate([xy, d, pts[:, 2:3]], axis=1).astype(np.float32)


def augment(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random affine jitter applied to normalized points (x, y, pen_up)."""
    xy = pts[:, :2].astype(np.float64)
    c = xy.mean(axis=0)
    ang = rng.normal(0, 0.06)
    shear = rng.normal(0, 0.12)
    sx = np.exp(rng.normal(0, 0.12))
    sy = sx * np.exp(rng.normal(0, 0.08))
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    m = rot @ np.array([[sx, shear], [0, sy]])
    xy = (xy - c) @ m.T + c
    xy += rng.normal(0, 0.004, size=xy.shape)
    out = pts.copy().astype(np.float32)
    out[:, :2] = xy
    return out
