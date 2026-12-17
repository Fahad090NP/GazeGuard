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
  NormalizedBox,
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

export interface VideoTrack {
  box: NormalizedBox;
  missed: number;
}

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
  tracks: VideoTrack[];
}

const trackers = new WeakMap<HTMLVideoElement, VideoState>();
const TRACK_MATCH_IOU = 0.25;
const TRACK_MAX_MISSED = 2;
const TRACK_EMA_ALPHA = 0.65;

function boxIou(a: NormalizedBox, b: NormalizedBox): number {
  const ix1 = Math.max(a.x, b.x);
  const iy1 = Math.max(a.y, b.y);
  const ix2 = Math.min(a.x + a.width, b.x + b.width);
  const iy2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

// Expand region slightly so hair and clothing edges stay covered during motion
function padBox(box: NormalizedBox): NormalizedBox {
  const padX = box.width * 0.04;
  const padY = box.height * 0.03;
  const x = Math.max(0, box.x - padX);
  const y = Math.max(0, box.y - padY);
  return {
    x,
    y,
    width: Math.min(1 - x, box.width + padX * 2),
    height: Math.min(1 - y, box.height + padY * 2),
  };
}

function smoothBox(prev: NormalizedBox, next: NormalizedBox): NormalizedBox {
  const a = TRACK_EMA_ALPHA;
  const b = 1 - a;
  return {
    x: a * next.x + b * prev.x,
    y: a * next.y + b * prev.y,
    width: a * next.width + b * prev.width,
    height: a * next.height + b * prev.height,
  };
}

function findBestTrackMatch(
  prevTracks: readonly VideoTrack[],
  matchedPrev: ReadonlySet<number>,
  target: NormalizedBox,
): number {
  let bestIdx = -1;
  let bestIou = TRACK_MATCH_IOU;
  for (const [idx, track] of prevTracks.entries()) {
    if (matchedPrev.has(idx)) continue;
    const score = boxIou(track.box, target);
    if (score >= bestIou) {
      bestIou = score;
      bestIdx = idx;
    }
  }
  return bestIdx;
}

// Match incoming regions to active tracks via IoU and smooth coordinates to prevent flicker
export function updateVideoTracks(
  prevTracks: readonly VideoTrack[],
  regions: readonly NormalizedBox[],
): VideoTrack[] {
  const matchedPrev = new Set<number>();
  const nextTracks: VideoTrack[] = [];

  for (const rawRegion of regions) {
    const padded = padBox(rawRegion);
    const bestIdx = findBestTrackMatch(prevTracks, matchedPrev, padded);
    const matched = bestIdx >= 0 ? prevTracks.at(bestIdx) : undefined;
    if (matched) {
      matchedPrev.add(bestIdx);
      nextTracks.push({ box: smoothBox(matched.box, padded), missed: 0 });
    } else {
      nextTracks.push({ box: padded, missed: 0 });
    }
  }

  // Retain unmatched tracks briefly so transient frame drops do not flicker
  for (const [idx, track] of prevTracks.entries()) {
    if (!matchedPrev.has(idx) && track.missed < TRACK_MAX_MISSED) {
      nextTracks.push({ box: track.box, missed: track.missed + 1 });
    }
  }
  return nextTracks;
}

function applyTemporalDecision(
  state: VideoState,
  shouldBlurFrame: boolean,
  response: AnalyzeMediaResponse,
): void {
  if (shouldBlurFrame) {
    state.positiveStreak++;
    state.negativeStreak = 0;
    const regions = response.decision.regions;
    if (regions && regions.length > 0) {
      state.tracks = updateVideoTracks(state.tracks, regions);
    }
    if (state.positiveStreak >= VIDEO_POSITIVE_THRESHOLD) {
      const decision =
        state.tracks.length > 0 && regions && regions.length > 0
          ? { ...response.decision, regions: state.tracks.map((t) => t.box) }
          : response.decision;
      applyDecision(state.video, decision, response.raw);
    }
    return;
  }

  state.negativeStreak++;
  state.positiveStreak = 0;
  if (state.negativeStreak >= VIDEO_NEGATIVE_THRESHOLD) {
    state.tracks = [];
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
    tracks: [],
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
