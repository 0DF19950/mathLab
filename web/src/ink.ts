// Turning Excalidraw freedraw elements into recognizer input.

import type { ExcalidrawElement, ExcalidrawFreeDrawElement } from "@excalidraw/excalidraw/element/types";

export type Point = [number, number];
export type Stroke = Point[];
export type Box = { x1: number; y1: number; x2: number; y2: number };

export const isFreeDraw = (el: ExcalidrawElement): el is ExcalidrawFreeDrawElement =>
  el.type === "freedraw" && !el.isDeleted;

/** Absolute scene coordinates of a freedraw element's points (rotation applied). */
export function toStroke(el: ExcalidrawFreeDrawElement): Stroke {
  const cx = el.x + el.width / 2;
  const cy = el.y + el.height / 2;
  const cos = Math.cos(el.angle);
  const sin = Math.sin(el.angle);
  return el.points.map(([px, py]) => {
    const x = el.x + px - cx;
    const y = el.y + py - cy;
    return [cx + x * cos - y * sin, cy + x * sin + y * cos] as Point;
  });
}

export function boxOf(els: readonly ExcalidrawElement[]): Box {
  const b = { x1: Infinity, y1: Infinity, x2: -Infinity, y2: -Infinity };
  for (const el of els) {
    b.x1 = Math.min(b.x1, el.x);
    b.y1 = Math.min(b.y1, el.y);
    b.x2 = Math.max(b.x2, el.x + el.width);
    b.y2 = Math.max(b.y2, el.y + el.height);
  }
  return b;
}

const gapBetween = (a: Box, b: Box) =>
  Math.max(0, Math.max(a.x1, b.x1) - Math.min(a.x2, b.x2), Math.max(a.y1, b.y1) - Math.min(a.y2, b.y2));

/**
 * Groups strokes that belong to one expression: starting from `seed`, keep
 * adding strokes whose box is within `gap` of the group's box. The gap scales
 * with handwriting size so small and large writing both cluster sensibly.
 */
export function clusterAround(
  seed: ExcalidrawFreeDrawElement,
  candidates: readonly ExcalidrawFreeDrawElement[],
): ExcalidrawFreeDrawElement[] {
  const heights = candidates.map((c) => Math.max(c.height, c.width * 0.3)).sort((a, b) => a - b);
  const typical = heights[Math.floor(heights.length / 2)] || 40;
  const gap = Math.min(220, Math.max(25, typical * 1.1));

  const group = new Set([seed]);
  let box = boxOf([seed]);
  let grew = true;
  while (grew) {
    grew = false;
    for (const c of candidates) {
      if (group.has(c)) continue;
      if (gapBetween(box, boxOf([c])) <= gap) {
        group.add(c);
        box = boxOf([...group]);
        grew = true;
      }
    }
  }
  // Keep drawing order (scene order == creation order for strokes).
  return candidates.filter((c) => group.has(c));
}
