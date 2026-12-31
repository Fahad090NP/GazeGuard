// Seed immediate video blur from a cached YouTube/poster thumbnail verdict.

import {
  collectVideoPreDetectKeys,
  findVideoPreDetectHit,
} from "./contentMedia.ts";
import { getCachedPagePrediction, probeCachedKeys } from "./contentQueue.ts";
import { seedVideoPreDetection } from "./videoTracker.ts";

function applyHit(video: HTMLVideoElement): boolean {
  const cached = findVideoPreDetectHit(
    video,
    globalThis.location.href,
    getCachedPagePrediction,
  );
  if (!cached) return false;
  seedVideoPreDetection(video, cached);
  return true;
}

// Try page cache first, then probe persistent offscreen cache once per video element
export function startVideoPreDetection(video: HTMLVideoElement): void {
  if (applyHit(video) || video.dataset["ggPreDetected"] === "1") return;
  video.dataset["ggPreDetected"] = "1";
  probeCachedKeys(collectVideoPreDetectKeys(video, globalThis.location.href))
    .then(() => {
      if (video.isConnected) applyHit(video);
    })
    .catch((error: unknown) => {
      console.warn("content: pre-detection cache probe failed", error);
    });
}
