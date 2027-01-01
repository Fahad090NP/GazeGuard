// Seed immediate video blur from a cached thumbnail or DRM/poster fallback verdict.

import { applyDecision } from "./blurController.ts";
import {
  collectVideoPreDetectKeys,
  findVideoPreDetectHit,
  getImageCacheKey,
} from "./contentMedia.ts";
import {
  getCachedPagePrediction,
  probeCachedKeys,
  sendAnalyzeRequest,
} from "./contentQueue.ts";
import { isSkippableUrl } from "./domScanner.ts";
import type { GazeGuardSettings } from "./types.ts";
import {
  canApplyPosterDecision,
  seedVideoPreDetection,
} from "./videoTracker.ts";
import { findSiblingPosterUrl } from "./videoTracks.ts";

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

// Try page cache first, then probe persistent offscreen cache once per source URL
export function startVideoPreDetection(video: HTMLVideoElement): void {
  const probeKey = `${globalThis.location.href}|${video.currentSrc || video.src}`;
  if (applyHit(video) || video.dataset["ggPreDetected"] === probeKey) return;
  video.dataset["ggPreDetected"] = probeKey;
  probeCachedKeys(collectVideoPreDetectKeys(video, globalThis.location.href))
    .then(() => {
      if (video.isConnected) applyHit(video);
    })
    .catch((error: unknown) => {
      console.warn("content: pre-detection cache probe failed", error);
    });
}

// Fall back to the video poster or YouTube's cued thumbnail when frame capture is blocked
export function analyzeTaintedPoster(
  video: HTMLVideoElement,
  settings: GazeGuardSettings,
): void {
  if (!settings.blurImages) return;
  const poster = isSkippableUrl(video.poster)
    ? findSiblingPosterUrl(video)
    : video.poster;
  if (!poster || isSkippableUrl(poster)) return;

  // Fail closed on poster analysis errors so blocked capture never exposes unfiltered frames
  sendAnalyzeRequest({
    type: "analyzeMedia",
    key: getImageCacheKey(poster),
    mediaKind: "image",
    src: poster,
    priority: "video",
  })
    .then((res) => {
      if (!video.isConnected || !canApplyPosterDecision(video)) return;
      applyDecision(video, res.decision, res.raw, res.stagesRun);
    })
    .catch((error: unknown) => {
      console.warn("content: tainted poster analysis failed", error);
      if (!video.isConnected || !canApplyPosterDecision(video)) return;
      applyDecision(video, {
        shouldBlur: true,
        reason: "error",
        confidence: 0,
      });
    });
}
