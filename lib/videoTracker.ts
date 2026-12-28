// Per-video throttled frame sampling, frame-diff skipping, and temporal hysteresis controller.

import { applyDecision, clearBlur } from "./blurController.ts";
import {
  VIDEO_NEGATIVE_THRESHOLD,
  VIDEO_POSITIVE_THRESHOLD,
} from "./constants.ts";
import {
  captureFrameSignature,
  captureVideoFrameDataUrl,
  computeFrameDiff,
  FRAME_SIGNATURE_LENGTH,
} from "./mediaProcessor.ts";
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
const TAINT_BACKOFF_MS = 5000;
const FRAME_DIFF_SKIP_THRESHOLD = 4.5;
const FRAME_RECHECK_INTERVAL_MS = 1500;
const TRACK_MATCH_IOU = 0.25;
const TRACK_MAX_MISSED = 2;
const TRACK_EMA_ALPHA = 0.65;

export interface VideoTrack {
  box: NormalizedBox;
  missed: number;
}

// Track per-video sampling, frame-diff signature, and temporal state without DOM mutations
interface VideoState {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  sigCtx: CanvasRenderingContext2D;
  prevSig: Uint8Array;
  currSig: Uint8Array;
  hasPrevSig: boolean;
  lastAnalyzedMs: number;
  lastResponse: AnalyzeMediaResponse | undefined;
  options: VideoLoopOptions;
  visible: boolean;
  inFlight: boolean;
  lastSampleMs: number;
  positiveStreak: number;
  negativeStreak: number;
  captureFailures: number;
  initialSampled: boolean;
  timer: ReturnType<typeof setTimeout> | undefined;
  tracks: VideoTrack[];
}

const trackers = new WeakMap<HTMLVideoElement, VideoState>();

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
  if (!state.video.isConnected) return;
  state.timer = setTimeout(
    () => {
      state.timer = undefined;
      void processTick(state);
    },
    Math.max(0, delayMs),
  );
}

// Skip IPC and ML when a static/unchanged frame matches the previous analyzed fingerprint
function canSkipUnchangedFrame(state: VideoState, now: number): boolean {
  if (
    !state.lastResponse ||
    !state.hasPrevSig ||
    now - state.lastAnalyzedMs >= FRAME_RECHECK_INTERVAL_MS
  ) {
    return false;
  }
  const captured = captureFrameSignature(
    state.video,
    state.sigCtx,
    state.currSig,
  );
  if (!captured) return false;
  return (
    computeFrameDiff(state.prevSig, state.currSig) < FRAME_DIFF_SKIP_THRESHOLD
  );
}

async function sampleVideoFrame(
  state: VideoState,
  analyze: AnalyzeFn,
  now: number,
): Promise<void> {
  if (canSkipUnchangedFrame(state, now)) {
    state.lastSampleMs = now;
    return;
  }

  const dataUrl = captureVideoFrameDataUrl(
    state.video,
    state.canvas,
    state.ctx,
  );
  if (!dataUrl) {
    state.captureFailures += 1;
    state.lastSampleMs = now;
    return;
  }

  state.captureFailures = 0;
  state.hasPrevSig = captureFrameSignature(
    state.video,
    state.sigCtx,
    state.prevSig,
  );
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
      state.lastAnalyzedMs = now;
      state.lastResponse = response;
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

  // Back off polling on tainted/DRM videos that repeatedly fail canvas capture
  const baseInterval = 1000 / Math.max(1, settings.maxVideoFps);
  const intervalMs =
    state.captureFailures >= 3 ? TAINT_BACKOFF_MS : baseInterval;
  if (state.inFlight) return { nextDelay: intervalMs, shouldSample: false };

  const waitMs = state.lastSampleMs + intervalMs - performance.now();
  if (waitMs > 0) return { nextDelay: waitMs, shouldSample: false };
  return { nextDelay: intervalMs, shouldSample: true };
}

async function processTick(state: VideoState): Promise<void> {
  let nextDelay = IDLE_CHECK_MS;
  try {
    const { video, options } = state;
    if (!video.isConnected) return;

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
    // Pause silently while detached and resume automatically if SPA reparents the element
    scheduleTick(state, nextDelay);
  }
}

// Check whether a video already has live frame tracking so poster scans never overwrite it
export function isVideoActivelyTracked(video: HTMLVideoElement): boolean {
  const state = trackers.get(video);
  return Boolean(state && (state.initialSampled || !video.paused));
}

function createSignatureContext(): CanvasRenderingContext2D | undefined {
  const sigCanvas = document.createElement("canvas");
  sigCanvas.width = 16;
  sigCanvas.height = 16;
  return sigCanvas.getContext("2d", { willReadFrequently: true }) ?? undefined;
}

// Start or resume tracking for a video element without mutating its DOM attributes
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
  const sigCtx = createSignatureContext();
  if (!ctx || !sigCtx) return;

  const state: VideoState = {
    video: options.video,
    canvas,
    ctx,
    sigCtx,
    prevSig: new Uint8Array(FRAME_SIGNATURE_LENGTH),
    currSig: new Uint8Array(FRAME_SIGNATURE_LENGTH),
    hasPrevSig: false,
    lastAnalyzedMs: 0,
    lastResponse: undefined,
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
    captureFailures: 0,
    initialSampled: false,
    timer: undefined,
    tracks: [],
  };

  // Sample immediately on playback start, frame load, or seek without waiting for idle polling
  const triggerImmediateSample = (): void => {
    state.initialSampled = false;
    state.hasPrevSig = false;
    state.captureFailures = 0;
    if (state.visible && state.video.isConnected) {
      scheduleTick(state, 0);
    }
  };
  options.video.addEventListener("loadeddata", triggerImmediateSample);
  options.video.addEventListener("seeked", triggerImmediateSample);
  options.video.addEventListener("play", triggerImmediateSample);
  options.video.addEventListener("playing", triggerImmediateSample);

  trackers.set(options.video, state);
  scheduleTick(state, 0);
}
