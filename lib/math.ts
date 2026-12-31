// Shared numeric clamping and bounding-box overlap helpers.

import type { NormalizedBox } from "./types.ts";

export function clampNumber(value: number, min: number, max: number): number {
  return Number.isNaN(value) ? min : Math.min(max, Math.max(min, value));
}

export function clamp01(value: number): number {
  return clampNumber(value, 0, 1);
}

// Scale Wholebody34 confidence threshold smoothly with strictness for high female recall
export function resolveYoloThreshold(strictness: number): number {
  return Math.max(0.18, 0.42 - strictness * 0.24);
}

// Compute Intersection-over-Union from [x1, y1, x2, y2] corners without allocating
export function boxIouCoords(
  a: readonly [number, number, number, number],
  b: readonly [number, number, number, number],
): number {
  const [ax1, ay1, ax2, ay2] = a;
  const [bx1, by1, bx2, by2] = b;
  const inter =
    Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1)) *
    Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export function boxIou(a: NormalizedBox, b: NormalizedBox): number {
  return boxIouCoords(
    [a.x, a.y, a.x + a.width, a.y + a.height],
    [b.x, b.y, b.x + b.width, b.y + b.height],
  );
}
