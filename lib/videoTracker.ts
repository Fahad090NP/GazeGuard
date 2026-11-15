// Per-video throttled frame sampling and temporal hysteresis controller.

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

type VideoLoopOptions = Omit<TrackVideoOptions, "video" | "visible">;

const IDLE_CHECK_MS = 1000;

// Track per-video sampling state without mutating DOM attributes
interface VideoState {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  options: VideoLoopOptions;
  visible: boolean;
  inFlight: boolean;
  lastSampleMs: number;
  positiveStreak: number;
  negativeStreak: number;
  disposed: boolean;
  timer: ReturnType<typeof setTimeout> | undefined;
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

function clearScheduledTick(state: VideoState): void {
  if (state.timer === undefined) return;
  clearTimeout(state.timer);
  state.timer = undefined;
}

// Schedule a single timer per video instead of waking on every rendered frame
function scheduleTick(state: VideoState, delayMs: number): void {
  clearScheduledTick(state);
  if (state.disposed) return;
  state.timer = setTimeout(
    () => {
      state.timer = undefined;
      void processTick(state);
    },
    Math.max(0, delayMs),
  );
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

async function processTick(state: VideoState): Promise<void> {
  const { video, options } = state;
  if (state.disposed || !video.isConnected) {
    state.disposed = true;
    clearScheduledTick(state);
    return;
  }

  const settings = options.getSettings();
  if (!options.isSiteActive() || !settings.blurVideos) {
    clearBlur(video);
    scheduleTick(state, IDLE_CHECK_MS);
    return;
  }

  // Paused or off-screen videos only need an occasional settings re-check
  if (!state.visible || video.paused || video.ended) {
    scheduleTick(state, IDLE_CHECK_MS);
    return;
  }

  const intervalMs = 1000 / Math.max(1, settings.maxVideoFps);
  if (state.inFlight) {
    scheduleTick(state, intervalMs);
    return;
  }

  const waitMs = state.lastSampleMs + intervalMs - performance.now();
  if (waitMs > 0) {
    scheduleTick(state, waitMs);
    return;
  }

  await sampleVideoFrame(state, options.analyze, performance.now());
  scheduleTick(state, intervalMs);
}

// Start or update visibility for a video element without mutating its DOM attributes
export function trackVideoElement(options: TrackVideoOptions): void {
  const existing = trackers.get(options.video);
  if (existing) {
    existing.visible = options.visible;
    if (options.visible && existing.timer === undefined) {
      scheduleTick(existing, 0);
    }
    return;
  }

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const state: VideoState = {
    video: options.video,
    canvas,
    ctx,
    options: {
      getSettings: options.getSettings,
      isSiteActive: options.isSiteActive,
      analyze: options.analyze,
    },
    visible: options.visible,
    inFlight: false,
    lastSampleMs: 0,
    positiveStreak: 0,
    negativeStreak: 0,
    disposed: false,
    timer: undefined,
  };

  // Initialize per-video offscreen canvas and start the throttled frame loop
  trackers.set(options.video, state);
  scheduleTick(state, 0);
}
