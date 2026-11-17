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
  initialSampled: boolean;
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
      state.initialSampled = true;
      applyTemporalDecision(state, response.decision.shouldBlur, response);
    }
  } finally {
    state.inFlight = false;
  }
}

interface TickPlan {
  nextDelay: number;
  shouldSample: boolean;
}

// Decide whether this tick samples and when the next tick should run
function planTick(state: VideoState, settings: GazeGuardSettings): TickPlan {
  const video = state.video;
  const inactive = !state.visible || video.ended || video.readyState < 2;
  if (inactive || (video.paused && state.initialSampled)) {
    return { nextDelay: IDLE_CHECK_MS, shouldSample: false };
  }

  const intervalMs = 1000 / Math.max(1, settings.maxVideoFps);
  if (state.inFlight) return { nextDelay: intervalMs, shouldSample: false };

  const waitMs = state.lastSampleMs + intervalMs - performance.now();
  if (waitMs > 0) return { nextDelay: waitMs, shouldSample: false };
  return { nextDelay: intervalMs, shouldSample: true };
}

async function processTick(state: VideoState): Promise<void> {
  let nextDelay = IDLE_CHECK_MS;
  try {
    const { video, options } = state;
    if (state.disposed || !video.isConnected) {
      state.disposed = true;
      return;
    }

    const settings = options.getSettings();
    if (!options.isSiteActive() || !settings.blurVideos) {
      clearBlur(video);
      return;
    }

    const plan = planTick(state, settings);
    nextDelay = plan.nextDelay;
    if (plan.shouldSample) {
      await sampleVideoFrame(state, options.analyze, performance.now());
    }
  } catch (error) {
    console.warn("[GazeGuard] Video tick failed:", error);
  } finally {
    // Always keep the loop alive, even after a transient capture or IPC failure
    scheduleTick(state, nextDelay);
  }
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
    initialSampled: false,
    disposed: false,
    timer: undefined,
  };

  // Sample freshly decoded or seeked frames immediately even while paused
  const invalidatePausedSample = (): void => {
    state.initialSampled = false;
    if (state.visible) scheduleTick(state, 0);
  };
  options.video.addEventListener("loadeddata", invalidatePausedSample);
  options.video.addEventListener("seeked", invalidatePausedSample);

  // Initialize per-video offscreen canvas and start the throttled frame loop
  trackers.set(options.video, state);
  scheduleTick(state, 0);
}
