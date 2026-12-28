// Per-video rVFC sampling, adaptive pacing, single-readback diffing, loop cache, and hysteresis.

import {
  applyDecision,
  clearBlur,
  markPendingBlur,
  resetElementBlurState,
} from "./blurController.ts";
import { evaluatePrediction } from "./classifier.ts";
import {
  INFERENCE_TIMEOUT_MS,
  VIDEO_NEGATIVE_THRESHOLD,
  VIDEO_POSITIVE_THRESHOLD,
} from "./constants.ts";
import { boxIou } from "./math.ts";
import {
  captureFrameSignature,
  captureVideoFrameAsync,
  computeFrameDiff,
  FRAME_SIGNATURE_LENGTH,
} from "./mediaProcessor.ts";
import {
  type CachedPrediction,
  isCachedPredictionSufficient,
} from "./predictionStore.ts";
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
  onTaintedPoster?: (video: HTMLVideoElement) => void;
}

type VideoLoopOptions = Omit<TrackVideoOptions, "video" | "visible">;

// Sampling intervals, frame-diff thresholds, loop caching, and IoU smoothing constants
const IDLE_CHECK_MS = 1000;
const FRAME_DIFF_SKIP_THRESHOLD = 4.5;
const FRAME_RECHECK_INTERVAL_MS = 1500;
const TRACK_RECHECK_INTERVAL_MS = 1000;
const TRACK_MATCH_IOU = 0.25;
const TRACK_STABLE_IOU = 0.55;
const TRACK_MAX_MISSED = 2;
const TRACK_EMA_ALPHA = 0.45;
const TRACK_JUMP_ALPHA = 0.18;
const MAX_FRAME_STALE_MEDIA_S = 0.5;
const SCROLL_SETTLE_MS = 140;
const SECONDARY_VIDEO_MAX_FPS = 3;
const MAX_LOOP_DURATION_S = 15;
const MAX_LOOP_CACHE_ENTRIES = 64;
const MAX_TAINT_FAILURES = 2;

export interface VideoTrack {
  box: NormalizedBox;
  missed: number;
}

// Track per-video sampling, rVFC handle, adaptive pacing, loop cache, and temporal state
interface VideoState {
  videoId: string;
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  sigCtx: CanvasRenderingContext2D;
  prevSig: Uint8Array;
  currSig: Uint8Array;
  hasPrevSig: boolean;
  hasCurrSig: boolean;
  lastAnalyzedMs: number;
  lastResponse: AnalyzeMediaResponse | undefined;
  lastSrc: string;
  taintedSrc: string | undefined;
  isBlurred: boolean;
  options: VideoLoopOptions;
  visible: boolean;
  inFlight: boolean;
  lastSampleMs: number;
  ewmaLatencyMs: number;
  positiveStreak: number;
  negativeStreak: number;
  captureFailures: number;
  initialSampled: boolean;
  timer: ReturnType<typeof setTimeout> | undefined;
  rvfcHandle: number | undefined;
  tracks: VideoTrack[];
  loopCache: Map<string, CachedPrediction>;
}

const trackers = new WeakMap<HTMLVideoElement, VideoState>();
const activeVideoStates = new Set<VideoState>();
let nextVideoId = 0;
let visibilityListenerAttached = false;
let lastScrollMs = 0;

// Pause sampling during active scroll so smooth scrolling never chases changing layout
function ensureVisibilityListener(): void {
  if (visibilityListenerAttached || typeof document === "undefined") return;
  visibilityListenerAttached = true;
  globalThis.addEventListener(
    "scroll",
    () => {
      lastScrollMs = performance.now();
    },
    { passive: true, capture: true },
  );
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    for (const state of activeVideoStates) {
      if (!state.video.isConnected) {
        activeVideoStates.delete(state);
        continue;
      }
      if (state.visible) scheduleNextTick(state, 0);
    }
  });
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

function smoothBox(
  prev: NormalizedBox,
  next: NormalizedBox,
  alpha = TRACK_EMA_ALPHA,
): NormalizedBox {
  const a = alpha;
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

      // Damp sudden detector jumps so a single noisy frame never shifts a box abruptly
      const iou = boxIou(matched.box, padded);
      const alpha =
        iou >= TRACK_STABLE_IOU ? TRACK_EMA_ALPHA : TRACK_JUMP_ALPHA;
      nextTracks.push({
        box: smoothBox(matched.box, padded, alpha),
        missed: 0,
      });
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

// Clear clean unblurred videos immediately while holding blurred videos across transient drops
function applyTemporalDecision(
  state: VideoState,
  shouldBlurFrame: boolean,
  response: AnalyzeMediaResponse,
): void {
  if (shouldBlurFrame) {
    state.positiveStreak += 1;
    state.negativeStreak = 0;
    const regions = response.decision.regions;
    if (regions && regions.length > 0) {
      state.tracks = updateVideoTracks(state.tracks, regions);
    }
    if (state.positiveStreak >= VIDEO_POSITIVE_THRESHOLD) {
      state.isBlurred = true;
      const decision =
        state.tracks.length > 0 && regions && regions.length > 0
          ? { ...response.decision, regions: state.tracks.map((t) => t.box) }
          : response.decision;
      applyDecision(state.video, decision, response.raw, response.stagesRun);
    }
    return;
  }

  state.negativeStreak += 1;
  state.positiveStreak = 0;
  if (!state.isBlurred || state.negativeStreak >= VIDEO_NEGATIVE_THRESHOLD) {
    state.isBlurred = false;
    state.tracks = [];
    applyDecision(
      state.video,
      response.decision,
      response.raw,
      response.stagesRun,
    );
  }
}

function clearScheduledTick(state: VideoState): void {
  if (state.timer !== undefined) {
    clearTimeout(state.timer);
    state.timer = undefined;
  }
  if (state.rvfcHandle !== undefined) {
    const cancel = (state.video as Partial<HTMLVideoElement>)
      .cancelVideoFrameCallback;
    cancel?.call(state.video, state.rvfcHandle);
    state.rvfcHandle = undefined;
  }
}

function runTick(state: VideoState): void {
  processTick(state).catch((error: unknown) => {
    console.warn("videoTracker: tick failed", error);
  });
}

// Prefer requestVideoFrameCallback for active playback; fall back to setTimeout when paused/idle
function scheduleNextTick(state: VideoState, delayMs: number): void {
  clearScheduledTick(state);
  if (!state.video.isConnected) {
    activeVideoStates.delete(state);
    return;
  }
  if (typeof document !== "undefined" && document.hidden) return;
  if (!state.visible) return;

  const requestRvfc = (state.video as Partial<HTMLVideoElement>)
    .requestVideoFrameCallback;
  const canUseRvfc =
    delayMs <= 4 &&
    !state.video.paused &&
    !state.video.ended &&
    typeof requestRvfc === "function";

  if (canUseRvfc) {
    state.rvfcHandle = requestRvfc.call(state.video, () => {
      state.rvfcHandle = undefined;
      runTick(state);
    });
    return;
  }

  state.timer = setTimeout(
    () => {
      state.timer = undefined;
      runTick(state);
    },
    Math.max(0, delayMs),
  );
}

function createSignatureContext(): CanvasRenderingContext2D | undefined {
  const sigCanvas = document.createElement("canvas");
  sigCanvas.width = 16;
  sigCanvas.height = 16;
  return sigCanvas.getContext("2d", { willReadFrequently: true }) ?? undefined;
}

// Recreate capture canvases after a CORS taint or source swap so clean videos are never stuck tainted
function resetVideoCanvases(state: VideoState): void {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const sigCtx = createSignatureContext();
  if (ctx) {
    state.canvas = canvas;
    state.ctx = ctx;
  }
  if (sigCtx) {
    state.sigCtx = sigCtx;
  }
}

// Check single-readback frame diff while bypassing skips during active blur-clearing hysteresis
function canSkipUnchangedFrame(state: VideoState, now: number): boolean {
  state.hasCurrSig = captureFrameSignature(
    state.video,
    state.sigCtx,
    state.currSig,
  );
  if (!state.hasCurrSig || !state.lastResponse || !state.hasPrevSig) {
    return false;
  }
  const clearingBlur =
    state.isBlurred &&
    state.negativeStreak > 0 &&
    !state.lastResponse.decision.shouldBlur;
  const recheckInterval =
    state.tracks.length > 0
      ? TRACK_RECHECK_INTERVAL_MS
      : FRAME_RECHECK_INTERVAL_MS;
  if (clearingBlur || now - state.lastAnalyzedMs >= recheckInterval) {
    return false;
  }
  return (
    computeFrameDiff(state.prevSig, state.currSig) < FRAME_DIFF_SKIP_THRESHOLD
  );
}

function currentVideoSrc(video: HTMLVideoElement): string {
  return video.currentSrc || video.src || "";
}

function buildLoopCacheKey(
  video: HTMLVideoElement,
  frameSrc: string,
): string | undefined {
  if (
    !frameSrc ||
    !video.loop ||
    !Number.isFinite(video.duration) ||
    video.duration <= 0 ||
    video.duration > MAX_LOOP_DURATION_S
  ) {
    return undefined;
  }
  return `${frameSrc}@${String(Math.floor(video.currentTime * 4))}`;
}

// Verify video is still connected, active, and playing the same source after async IPC
function isVideoFrameStillValid(state: VideoState, frameSrc: string): boolean {
  return (
    state.video.isConnected &&
    state.options.isSiteActive() &&
    state.options.getSettings().blurVideos &&
    currentVideoSrc(state.video) === frameSrc
  );
}

// Swap prev/curr signature buffers after reading once so each sampled frame needs only one readback
function commitCapturedSignature(state: VideoState): void {
  if (!state.hasCurrSig) {
    state.hasPrevSig = false;
    return;
  }
  const prev = state.prevSig;
  state.prevSig = state.currSig;
  state.currSig = prev;
  state.hasPrevSig = true;
  state.hasCurrSig = false;
}

function handleCaptureFailure(
  state: VideoState,
  frameSrc: string,
  now: number,
): void {
  state.captureFailures += 1;
  state.lastSampleMs = now;
  resetVideoCanvases(state);
  if (state.captureFailures >= MAX_TAINT_FAILURES && frameSrc) {
    state.taintedSrc = frameSrc;
    state.options.onTaintedPoster?.(state.video);
  }
}

// Motion blur lowers model confidence, so live and cached video frames share relaxed strictness
function videoEvaluationSettings(
  settings: GazeGuardSettings,
): GazeGuardSettings {
  return { ...settings, strictness: settings.strictness * 0.85 };
}

function applySampleResult(
  state: VideoState,
  response: AnalyzeMediaResponse,
  now: number,
  loopKey?: string,
): void {
  state.initialSampled = true;
  state.lastAnalyzedMs = now;

  const effective = response.raw
    ? {
        ...response,
        decision: evaluatePrediction(
          response.raw,
          videoEvaluationSettings(state.options.getSettings()),
        ),
      }
    : response;
  state.lastResponse = effective;
  if (
    loopKey &&
    response.raw &&
    state.loopCache.size < MAX_LOOP_CACHE_ENTRIES
  ) {
    state.loopCache.set(loopKey, {
      raw: response.raw,
      stagesRun: response.stagesRun ?? 0,
    });
  }
  applyTemporalDecision(state, effective.decision.shouldBlur, effective);
}

// Re-evaluate cached short-loop raw predictions against active settings so mode shifts apply immediately
function tryApplyLoopCacheHit(
  state: VideoState,
  loopKey: string | undefined,
  now: number,
): boolean {
  if (!loopKey) return false;
  const cached = state.loopCache.get(loopKey);
  const settings = videoEvaluationSettings(state.options.getSettings());
  if (!cached || !isCachedPredictionSufficient(cached, settings)) return false;

  state.lastSampleMs = now;
  const response: AnalyzeMediaResponse = {
    ok: true,
    decision: evaluatePrediction(cached.raw, settings),
    raw: cached.raw,
    stagesRun: cached.stagesRun,
    cached: true,
    latencyMs: 0,
  };
  applySampleResult(state, response, now);
  return true;
}

async function analyzeCapturedFrame(input: {
  state: VideoState;
  analyze: AnalyzeFn;
  frameSrc: string;
  dataUrl: string;
  now: number;
  frameTime: number;
  loopKey: string | undefined;
}): Promise<void> {
  const { state, analyze, frameSrc, dataUrl, now, frameTime, loopKey } = input;
  const sentAt = performance.now();
  const response = await analyze({
    type: "analyzeMedia",
    key: `video:${state.videoId}:${String(Math.round(now))}`,
    mediaKind: "video",
    src: frameSrc,
    dataUrl,
    priority: "video",
    videoId: state.videoId,
  });
  const rttMs = Math.max(10, performance.now() - sentAt);
  state.ewmaLatencyMs =
    state.ewmaLatencyMs > 0 ? state.ewmaLatencyMs * 0.7 + rttMs * 0.3 : rttMs;

  // Reject results whose source frame is no longer representative after async inference
  const mediaDrift = Math.abs(state.video.currentTime - frameTime);
  const stale =
    mediaDrift >
      MAX_FRAME_STALE_MEDIA_S * Math.max(1, state.video.playbackRate) ||
    rttMs > INFERENCE_TIMEOUT_MS + 500;
  if (response.ok && !stale && isVideoFrameStillValid(state, frameSrc)) {
    commitCapturedSignature(state);
    applySampleResult(state, response, now, loopKey);
  }
}

// Sample one frame via stage-checked loop cache or guarded async capture + priority IPC
async function sampleVideoFrame(
  state: VideoState,
  analyze: AnalyzeFn,
  now: number,
): Promise<void> {
  if (state.inFlight) return;
  const frameSrc = currentVideoSrc(state.video);
  if (state.taintedSrc && state.taintedSrc === frameSrc) return;

  const loopKey = buildLoopCacheKey(state.video, frameSrc);
  if (tryApplyLoopCacheHit(state, loopKey, now)) return;

  if (canSkipUnchangedFrame(state, now)) {
    state.lastSampleMs = now;
    return;
  }

  state.inFlight = true;
  state.lastSampleMs = now;
  const frameTime = state.video.currentTime;
  try {
    const dataUrl = await captureVideoFrameAsync(
      state.video,
      state.canvas,
      state.ctx,
    );
    if (!dataUrl) {
      handleCaptureFailure(state, frameSrc, now);
      return;
    }
    if (!isVideoFrameStillValid(state, frameSrc)) return;
    state.captureFailures = 0;
    await analyzeCapturedFrame({
      state,
      analyze,
      frameSrc,
      dataUrl,
      now,
      frameTime,
      loopKey,
    });
  } finally {
    state.inFlight = false;
  }
}

// Give full FPS to unmuted or largest visible playing video; cap secondary autoplay tiles at 3 FPS
function resolveEffectiveFps(state: VideoState, maxFps: number): number {
  if (!state.video.muted) return maxFps;
  const myArea = state.video.clientWidth * state.video.clientHeight;
  for (const other of activeVideoStates) {
    if (other === state || !other.visible || other.video.paused) continue;
    if (!other.video.muted) return Math.min(maxFps, SECONDARY_VIDEO_MAX_FPS);
    const otherArea = other.video.clientWidth * other.video.clientHeight;
    if (otherArea > myArea * 1.15) {
      return Math.min(maxFps, SECONDARY_VIDEO_MAX_FPS);
    }
  }
  return maxFps;
}

interface TickPlan {
  nextDelay: number;
  shouldSample: boolean;
}

function isVideoInactive(state: VideoState): boolean {
  const video = state.video;
  const frameSrc = currentVideoSrc(video);
  if (state.taintedSrc && state.taintedSrc === frameSrc) return true;
  if (!state.visible || video.ended || video.readyState < 2) return true;

  // Keep paused poster-covered videos at t=0 on static poster classification until playback starts
  if (video.paused && video.currentTime === 0 && Boolean(video.poster)) {
    return true;
  }
  return video.paused && state.initialSampled;
}

// Combine target FPS with adaptive latency pacing so slow CPUs never build frame queues
function planTick(state: VideoState, settings: GazeGuardSettings): TickPlan {
  if (isVideoInactive(state)) {
    return { nextDelay: IDLE_CHECK_MS, shouldSample: false };
  }
  const scrollWait = SCROLL_SETTLE_MS - (performance.now() - lastScrollMs);
  if (scrollWait > 0 && lastScrollMs > 0) {
    return { nextDelay: scrollWait, shouldSample: false };
  }

  const targetFps = Math.max(
    1,
    resolveEffectiveFps(state, settings.maxVideoFps),
  );
  const baseInterval = 1000 / targetFps;
  const adaptiveInterval =
    state.ewmaLatencyMs > 0
      ? Math.min(1000, Math.max(baseInterval, state.ewmaLatencyMs * 1.4))
      : baseInterval;
  if (state.inFlight) {
    return { nextDelay: adaptiveInterval, shouldSample: false };
  }

  const waitMs = state.lastSampleMs + adaptiveInterval - performance.now();
  if (waitMs > 0) return { nextDelay: waitMs, shouldSample: false };
  return { nextDelay: adaptiveInterval, shouldSample: true };
}

async function processTick(state: VideoState): Promise<void> {
  let nextDelay = IDLE_CHECK_MS;
  try {
    const { video, options } = state;
    if (!video.isConnected) return;

    const settings = options.getSettings();
    if (!options.isSiteActive() || !settings.blurVideos) {
      state.isBlurred = false;
      clearBlur(video);
      return;
    }

    const plan = planTick(state, settings);
    nextDelay = plan.nextDelay;
    if (plan.shouldSample) {
      await sampleVideoFrame(state, options.analyze, performance.now());
      nextDelay = Math.max(
        0,
        state.lastSampleMs + plan.nextDelay - performance.now(),
      );
    }
  } catch (error) {
    console.warn("[GazeGuard] Video tick failed:", error);
  } finally {
    scheduleNextTick(state, nextDelay);
  }
}

// Reset stale tracks, streaks, loop cache, and pending blur when an SPA swaps a recycled source
function resetForNewVideoSource(state: VideoState): void {
  state.lastSrc = currentVideoSrc(state.video);
  state.taintedSrc = undefined;
  state.tracks = [];
  state.loopCache.clear();
  state.positiveStreak = 0;
  state.negativeStreak = 0;
  state.lastResponse = undefined;
  state.isBlurred = false;
  state.initialSampled = false;
  state.hasPrevSig = false;
  state.hasCurrSig = false;
  state.captureFailures = 0;
  resetVideoCanvases(state);

  const settings = state.options.getSettings();
  if (state.options.isSiteActive() && settings.blurVideos) {
    resetElementBlurState(state.video);
    markPendingBlur(state.video, settings);
  }
  if (state.visible && state.video.isConnected) {
    scheduleNextTick(state, 0);
  }
}

// Attach lifecycle listeners handling source swaps, seeks, and immediate play/playing reaction
function attachVideoListeners(state: VideoState): void {
  const { video } = state;
  const triggerImmediateSample = (): void => {
    state.initialSampled = false;
    state.hasPrevSig = false;
    state.captureFailures = 0;
    if (state.visible && video.isConnected) scheduleNextTick(state, 0);
  };

  video.addEventListener("emptied", () => {
    resetForNewVideoSource(state);
  });
  video.addEventListener("loadeddata", () => {
    if (currentVideoSrc(video) === state.lastSrc) {
      triggerImmediateSample();
    } else {
      resetForNewVideoSource(state);
    }
  });
  video.addEventListener("seeked", () => {
    state.tracks = [];
    triggerImmediateSample();
  });
  video.addEventListener("play", triggerImmediateSample);
  video.addEventListener("playing", triggerImmediateSample);
}

// Check whether a video already has live frame tracking so poster scans never overwrite it
export function isVideoActivelyTracked(video: HTMLVideoElement): boolean {
  const state = trackers.get(video);
  return Boolean(state && (state.initialSampled || !video.paused));
}

// Force an immediate re-sample after settings changes even when the video is paused
export function resetVideoForRescan(video: HTMLVideoElement): void {
  const state = trackers.get(video);
  if (!state) return;
  state.loopCache.clear();
  state.hasPrevSig = false;
  state.hasCurrSig = false;
  state.initialSampled = false;
  state.lastResponse = undefined;
  state.tracks = [];
  if (state.visible && video.isConnected) {
    scheduleNextTick(state, 0);
  }
}

// Start or resume tracking for a video element without mutating its DOM attributes
export function trackVideoElement(options: TrackVideoOptions): void {
  ensureVisibilityListener();
  const existing = trackers.get(options.video);
  if (existing) {
    existing.visible = options.visible;
    existing.options = {
      getSettings: options.getSettings,
      isSiteActive: options.isSiteActive,
      analyze: options.analyze,
      ...(options.onTaintedPoster
        ? { onTaintedPoster: options.onTaintedPoster }
        : {}),
    };
    if (options.visible) {
      activeVideoStates.add(existing);
      if (existing.timer === undefined && existing.rvfcHandle === undefined) {
        scheduleNextTick(existing, 0);
      }
    } else {
      activeVideoStates.delete(existing);
      clearScheduledTick(existing);
    }
    return;
  }

  // Allocate per-video capture and luma signature contexts on first observation
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const sigCtx = createSignatureContext();
  if (!ctx || !sigCtx) return;

  nextVideoId += 1;
  const state: VideoState = {
    videoId: `vid-${String(nextVideoId)}`,
    video: options.video,
    canvas,
    ctx,
    sigCtx,
    prevSig: new Uint8Array(FRAME_SIGNATURE_LENGTH),
    currSig: new Uint8Array(FRAME_SIGNATURE_LENGTH),
    hasPrevSig: false,
    hasCurrSig: false,
    lastAnalyzedMs: 0,
    lastResponse: undefined,
    lastSrc: currentVideoSrc(options.video),
    taintedSrc: undefined,
    isBlurred: false,
    options: {
      getSettings: options.getSettings,
      isSiteActive: options.isSiteActive,
      analyze: options.analyze,
      ...(options.onTaintedPoster
        ? { onTaintedPoster: options.onTaintedPoster }
        : {}),
    },
    visible: options.visible,
    inFlight: false,
    lastSampleMs: 0,
    ewmaLatencyMs: 0,
    positiveStreak: 0,
    negativeStreak: 0,
    captureFailures: 0,
    initialSampled: false,
    timer: undefined,
    rvfcHandle: undefined,
    tracks: [],
    loopCache: new Map(),
  };

  // Register playback/source-swap listeners and kick off immediate initial sampling
  attachVideoListeners(state);
  trackers.set(options.video, state);
  activeVideoStates.add(state);
  if (options.visible) scheduleNextTick(state, 0);
}
