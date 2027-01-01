// Pure video decision helpers for region coasting, NSFW resets, and negative hysteresis.

import type { DetectionDecision, NormalizedBox } from "./types.ts";

// Preserve region overlays across brief clean misses without reverting to full-frame blur
export function buildCoastedDecision(
  base: DetectionDecision,
  boxes: readonly NormalizedBox[],
): DetectionDecision {
  return {
    ...base,
    shouldBlur: true,
    reason: "face",
    regions: [...boxes],
  };
}

// Full-frame NSFW switches must discard stale region tracks that no longer match the frame
export function shouldDropTracksForFullNsfw(
  decision: DetectionDecision,
): boolean {
  return (
    decision.reason === "nsfw" &&
    !(decision.regions && decision.regions.length > 0)
  );
}

// Scale hysteresis by sampling latency and effective FPS so slow devices clear stale blur promptly
export function resolveNegativeThreshold(
  ewmaLatencyMs: number,
  effectiveFps: number,
): number {
  return ewmaLatencyMs > 300 || effectiveFps < 6 ? 3 : 4;
}
