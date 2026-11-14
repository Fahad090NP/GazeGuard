// Per-video frame sampling and temporal hysteresis controller.

import { applyDecision, clearBlur } from "./blurController.ts";
import {
  VIDEO_NEGATIVE_THRESHOLD,
  VIDEO_POSITIVE_THRESHOLD,
} from "./constants.ts";
import { captureVideoFrameDataUrl } from "./mediaProcessor.ts";
import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "./types.ts";

export type AnalyzeFn = (
  request: AnalyzeMediaRequest,
) => Promise<AnalyzeMediaResponse>;

export interface TrackVideoOptions {
  video: HTMLVideoElement;
  visible: boolean;
  getSettings: () => GazeGuardSettings;
  isSiteActive: () => boolean;
  analyze: AnalyzeFn;
}

// Track per-video sampling state without mutating DOM attributes
interface VideoState {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  visible: boolean;
  inFlight: boolean;
  lastSampleMs: number;
  positiveStreak: number;
  negativeStreak: number;
  disposed: boolean;
}

const trackers = new WeakMap<HTMLVideoElement, VideoState>();

function applyTemporalDecision(
  state: VideoState,
  shouldBlurFrame: boolean,
  response: AnalyzeMediaResponse,
): void {
  if (shouldBlurFrame) {
    state.positiveStreak++;
    state.negativeStreak = 0;
    if (state.positiveStreak >= VIDEO_POSITIVE_THRESHOLD) {
      applyDecision(state.video, response.decision, response.raw);
    }
    return;
  }

  state.negativeStreak++;
  state.positiveStreak = 0;
  if (state.negativeStreak >= VIDEO_NEGATIVE_THRESHOLD) {
    applyDecision(state.video, response.decision, response.raw);
  }
}

// Schedule the next video frame check using requestVideoFrameCallback when supported
function scheduleNextFrame(
  state: VideoState,
  options: Omit<TrackVideoOptions, "video" | "visible">,
): void {
  if (state.disposed || !state.video.isConnected) {
    state.disposed = true;
    return;
  }

  const tick = (): void => {
    void processTick(state, options);
  };

  if ("requestVideoFrameCallback" in state.video) {
    state.video.requestVideoFrameCallback(tick);
  } else {
    requestAnimationFrame(tick);
  }
}

async function sampleVideoFrame(
  state: VideoState,
  analyze: AnalyzeFn,
  now: number,
): Promise<void> {
  const dataUrl = captureVideoFrameDataUrl(
    state.video,
    state.canvas,
    state.ctx,
  );
  if (!dataUrl) return;

  state.inFlight = true;
  state.lastSampleMs = now;
  try {
    const response = await analyze({
      type: "analyzeMedia",
      key: `video:${String(Math.round(now))}`,
      mediaKind: "video",
      src: state.video.currentSrc || "",
      dataUrl,
    });
    if (response.ok) {
      applyTemporalDecision(state, response.decision.shouldBlur, response);
    }
  } finally {
    state.inFlight = false;
  }
}

async function processTick(
  state: VideoState,
  options: Omit<TrackVideoOptions, "video" | "visible">,
): Promise<void> {
  if (state.disposed || !state.video.isConnected) {
    state.disposed = true;
    return;
  }

  const settings = options.getSettings();
  if (!options.isSiteActive() || !settings.blurVideos) {
    clearBlur(state.video);
    scheduleNextFrame(state, options);
    return;
  }

  const now = performance.now();
  const minIntervalMs = 1000 / Math.max(1, settings.maxVideoFps);
  const canSample =
    state.visible &&
    !state.video.paused &&
    !state.video.ended &&
    !state.inFlight &&
    now - state.lastSampleMs >= minIntervalMs;

  if (canSample) {
    await sampleVideoFrame(state, options.analyze, now);
  }

  scheduleNextFrame(state, options);
}

// Start or update visibility for a video element without mutating its DOM attributes
export function trackVideoElement(options: TrackVideoOptions): void {
  const existing = trackers.get(options.video);
  if (existing) {
    existing.visible = options.visible;
    return;
  }

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const state: VideoState = {
    video: options.video,
    canvas,
    ctx,
    visible: options.visible,
    inFlight: false,
    lastSampleMs: 0,
    positiveStreak: 0,
    negativeStreak: 0,
    disposed: false,
  };

  // Initialize per-video offscreen canvas and start frame monitoring
  trackers.set(options.video, state);
  scheduleNextFrame(state, {
    getSettings: options.getSettings,
    isSiteActive: options.isSiteActive,
    analyze: options.analyze,
  });
}
