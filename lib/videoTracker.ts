// Per-video rVFC sampling, adaptive pacing, scene-cut resets, DRM fallback, and PiP safety.

import {
  applyDecision,
  clearBlur,
  markPendingBlur,
  resetElementBlurState,
} from "./blurController.ts";
import { evaluatePrediction } from "./classifier.ts";
import { INFERENCE_TIMEOUT_MS, VIDEO_POSITIVE_THRESHOLD } from "./constants.ts";
import {
  captureFrameSignature,
  captureVideoFrameAsync,
  computeFrameDiffStats,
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
} from "./types.ts";
import {
  attachVideoScrollListener,
  buildLoopCacheKey,
  createVideoCanvases,
  currentVideoSrc,
  evaluateBlackFrameStreak,
  isDrmProtectedVideo,
  isPausedWithPosterCovered,
  isScrollAffectingVideo,
  isVideoFrameStale,
  updateVideoTracks,
  type VideoTrack,
} from "./videoTracks.ts";

// Re-export pure track matcher and types for unit tests
export { updateVideoTracks, type VideoTrack } from "./videoTracks.ts";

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

// Sampling intervals, localized motion & scene-cut thresholds, and loop cache bounds
const IDLE_CHECK_MS = 1000;
const FRAME_DIFF_SKIP_MEAN = 4.5;
const FRAME_DIFF_SKIP_BLOCK = 14;
const SCENE_CUT_MEAN = 32;
const SCENE_CUT_BLOCK = 75;
const FRAME_RECHECK_INTERVAL_MS = 1500;
const TRACK_RECHECK_INTERVAL_MS = 1000;
const SCROLL_SETTLE_MS = 140;
const SECONDARY_VIDEO_MAX_FPS = 3;
const MAX_LOOP_CACHE_ENTRIES = 64;
const MAX_TAINT_FAILURES = 2;
const MAX_BLACK_FRAME_STREAK = 3;

// Track per-video sampling, rVFC handle, epoch cancellation, cached area, and temporal state
interface VideoState {
  videoId: string;
  videoNumId: number;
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
  inFlightEpoch: number | undefined;
  epoch: number;
  cachedArea: number;
  lastSampleMs: number;
  ewmaLatencyMs: number;
  positiveStreak: number;
  negativeStreak: number;
  captureFailures: number;
  blackFrameStreak: number;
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

// Track which container scrolled so chat/comment scrolling never pauses unrelated video protection
function ensureVisibilityListener(): void {
  if (visibilityListenerAttached || typeof document === "undefined") return;
  visibilityListenerAttached = true;
  attachVideoScrollListener();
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

function exitPiPIfBlurred(state: VideoState): void {
  if (
    !state.isBlurred ||
    state.video.classList.contains("gg-revealed") ||
    !state.options.isSiteActive() ||
    !state.options.getSettings().blurVideos ||
    document.pictureInPictureElement !== state.video ||
    typeof document.exitPictureInPicture !== "function"
  ) {
    return;
  }
  document.exitPictureInPicture().catch((error: unknown) => {
    console.warn("videoTracker: exitPictureInPicture failed", error);
  });
}

function resolveNegativeThreshold(state: VideoState): number {
  const effectiveFps = state.options.getSettings().maxVideoFps;
  if (state.ewmaLatencyMs > 300 || effectiveFps < 6) return 2;
  return 3;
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
      exitPiPIfBlurred(state);
    }
    return;
  }

  // Drop active blur state once sustained negative frames clear hysteresis
  state.negativeStreak += 1;
  state.positiveStreak = 0;
  if (
    !state.isBlurred ||
    state.negativeStreak >= resolveNegativeThreshold(state)
  ) {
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
  if (state.timer !== undefined) clearTimeout(state.timer);
  state.timer = undefined;
  if (state.rvfcHandle === undefined) return;
  const cancel = (state.video as Partial<HTMLVideoElement>)
    .cancelVideoFrameCallback;
  cancel?.call(state.video, state.rvfcHandle);
  state.rvfcHandle = undefined;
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

function clearAndResetCanvases(state: VideoState): void {
  const next = createVideoCanvases();
  if (!next) return;
  state.canvas = next.canvas;
  state.ctx = next.ctx;
  state.sigCtx = next.sigCtx;
}

function handleBlackFrameCheck(state: VideoState): boolean {
  const result = evaluateBlackFrameStreak(
    state.video.paused,
    state.currSig,
    state.blackFrameStreak,
    MAX_BLACK_FRAME_STREAK,
  );
  state.blackFrameStreak = result.streak;
  if (!result.isDrmBlack) return false;

  // Notify poster fallback transiently without permanently locking out non-DRM fade-to-black scenes
  if (result.streak === MAX_BLACK_FRAME_STREAK) {
    state.options.onTaintedPoster?.(state.video);
  }
  return true;
}

function isWithinSkipThresholds(
  state: VideoState,
  stats: { meanDiff: number; maxBlockDiff: number },
  now: number,
): boolean {
  const clearingBlur =
    state.isBlurred &&
    state.negativeStreak > 0 &&
    !state.lastResponse?.decision.shouldBlur;
  const recheckInterval =
    state.tracks.length > 0
      ? TRACK_RECHECK_INTERVAL_MS
      : FRAME_RECHECK_INTERVAL_MS;
  if (clearingBlur || now - state.lastAnalyzedMs >= recheckInterval) {
    return false;
  }
  return (
    stats.meanDiff < FRAME_DIFF_SKIP_MEAN &&
    stats.maxBlockDiff < FRAME_DIFF_SKIP_BLOCK
  );
}

// Check localized block motion, detect hard scene cuts, and guard against Widevine black frames
function canSkipUnchangedFrame(state: VideoState, now: number): boolean {
  state.hasCurrSig = captureFrameSignature(
    state.video,
    state.sigCtx,
    state.currSig,
  );
  if (!state.hasCurrSig) return false;
  if (handleBlackFrameCheck(state)) return true;
  if (!state.lastResponse || !state.hasPrevSig) return false;

  const stats = computeFrameDiffStats(state.prevSig, state.currSig);
  if (
    stats.meanDiff >= SCENE_CUT_MEAN ||
    stats.maxBlockDiff >= SCENE_CUT_BLOCK
  ) {
    // Flush old tracks immediately on scene cuts so stale boxes never lag into the next shot
    state.tracks = [];
    state.negativeStreak = 0;
    return false;
  }
  return isWithinSkipThresholds(state, stats, now);
}

function isVideoFrameStillValid(
  state: VideoState,
  frameSrc: string,
  epoch: number,
): boolean {
  return (
    state.epoch === epoch &&
    state.video.isConnected &&
    state.options.isSiteActive() &&
    state.options.getSettings().blurVideos &&
    currentVideoSrc(state.video) === frameSrc
  );
}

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

// Skip audio-only elements so missing dimensions never trigger false taint lockouts
function handleCaptureFailure(
  state: VideoState,
  frameSrc: string,
  now: number,
): void {
  state.lastSampleMs = now;
  if (state.video.videoWidth <= 0 || state.video.videoHeight <= 0) return;

  state.captureFailures += 1;
  clearAndResetCanvases(state);
  if (state.captureFailures >= MAX_TAINT_FAILURES && frameSrc) {
    state.taintedSrc = frameSrc;
    state.options.onTaintedPoster?.(state.video);
  }
}

// Re-evaluate incoming or cached raw predictions against current settings
function applySampleResult(
  state: VideoState,
  response: AnalyzeMediaResponse,
  now: number,
  loopKey?: string,
): void {
  state.initialSampled = true;
  state.lastAnalyzedMs = now;
  const settings = state.options.getSettings();
  const effective = response.raw
    ? { ...response, decision: evaluatePrediction(response.raw, settings) }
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

function tryApplyLoopCacheHit(
  state: VideoState,
  loopKey: string | undefined,
  now: number,
): boolean {
  if (!loopKey) return false;
  const cached = state.loopCache.get(loopKey);
  const settings = state.options.getSettings();
  if (!cached || !isCachedPredictionSufficient(cached, settings)) return false;

  state.lastSampleMs = now;
  applySampleResult(
    state,
    {
      ok: true,
      decision: evaluatePrediction(cached.raw, settings),
      raw: cached.raw,
      stagesRun: cached.stagesRun,
      cached: true,
      latencyMs: 0,
    },
    now,
  );
  return true;
}

async function analyzeCapturedFrame(input: {
  state: VideoState;
  analyze: AnalyzeFn;
  frameSrc: string;
  dataUrl: string;
  now: number;
  frameTime: number;
  epoch: number;
  loopKey: string | undefined;
}): Promise<void> {
  const { state, analyze, frameSrc, dataUrl, now, frameTime, epoch, loopKey } =
    input;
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

  // Skip stale frame results if playback moved or a seek incremented epoch
  const stale = isVideoFrameStale(
    Math.abs(state.video.currentTime - frameTime),
    state.video.playbackRate,
    rttMs,
    INFERENCE_TIMEOUT_MS,
  );
  if (response.ok && !stale && isVideoFrameStillValid(state, frameSrc, epoch)) {
    commitCapturedSignature(state);
    applySampleResult(state, response, now, loopKey);
  }
}

// Route DRM/EME videos directly to poster fallback instead of classifying black frames
function shouldBypassCapture(state: VideoState, frameSrc: string): boolean {
  if (
    state.inFlightEpoch === state.epoch ||
    (state.taintedSrc && state.taintedSrc === frameSrc)
  ) {
    return true;
  }
  if (!isDrmProtectedVideo(state.video)) return false;
  if (frameSrc) state.taintedSrc = frameSrc;
  state.options.onTaintedPoster?.(state.video);
  return true;
}

async function sampleVideoFrame(
  state: VideoState,
  analyze: AnalyzeFn,
  now: number,
): Promise<void> {
  const frameSrc = currentVideoSrc(state.video);
  if (shouldBypassCapture(state, frameSrc)) return;

  const loopKey = buildLoopCacheKey(state.video, frameSrc);
  if (
    tryApplyLoopCacheHit(state, loopKey, now) ||
    canSkipUnchangedFrame(state, now)
  ) {
    state.lastSampleMs = now;
    return;
  }

  // Guard against concurrent epochs and stale capture failures
  const epoch = state.epoch;
  state.inFlightEpoch = epoch;
  state.lastSampleMs = now;
  state.cachedArea = state.video.clientWidth * state.video.clientHeight;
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
    if (!isVideoFrameStillValid(state, frameSrc, epoch)) return;
    state.captureFailures = 0;
    await analyzeCapturedFrame({
      state,
      analyze,
      frameSrc,
      dataUrl,
      now,
      frameTime,
      epoch,
      loopKey,
    });
  } finally {
    if (state.inFlightEpoch === epoch) state.inFlightEpoch = undefined;
  }
}

// Compare video playback state, audibility, and cached area for FPS priority
function isPriorityOverVideo(state: VideoState, other: VideoState): boolean {
  if (
    other === state ||
    !other.visible ||
    other.video.paused ||
    other.video.ended
  ) {
    return false;
  }
  const isAudible = !state.video.muted && state.video.volume > 0;
  const otherAudible = !other.video.muted && other.video.volume > 0;
  if (isAudible !== otherAudible) return otherAudible;
  const areaDiff = other.cachedArea - state.cachedArea;
  const tolerance = Math.max(1, state.cachedArea) * 0.1;
  if (areaDiff > tolerance) return true;
  return Math.abs(areaDiff) <= tolerance && other.videoNumId < state.videoNumId;
}

// Prioritize one unmuted or largest visible playing video using cached areas (zero sync layout loop)
function resolveEffectiveFps(state: VideoState, maxFps: number): number {
  for (const other of activeVideoStates) {
    if (isPriorityOverVideo(state, other)) {
      return Math.min(maxFps, SECONDARY_VIDEO_MAX_FPS);
    }
  }
  return maxFps;
}

interface TickPlan {
  nextDelay: number;
  shouldSample: boolean;
}

function isVideoInactive(
  state: VideoState,
  settings: GazeGuardSettings,
): boolean {
  const video = state.video;
  if (state.taintedSrc && state.taintedSrc === currentVideoSrc(video)) {
    return true;
  }
  if (!state.visible || video.ended || video.readyState < 2) return true;
  if (isPausedWithPosterCovered(video, settings.blurImages)) return true;
  return video.paused && state.initialSampled;
}

// Schedule next tick using adaptive latency interval and scroll-container gating
function planTick(state: VideoState, settings: GazeGuardSettings): TickPlan {
  if (isVideoInactive(state, settings)) {
    return { nextDelay: IDLE_CHECK_MS, shouldSample: false };
  }
  if (isScrollAffectingVideo(state.video)) {
    return { nextDelay: SCROLL_SETTLE_MS, shouldSample: false };
  }

  const targetFps = Math.max(
    1,
    resolveEffectiveFps(state, settings.maxVideoFps),
  );
  const baseInterval = 1000 / targetFps;
  const adaptiveInterval =
    state.ewmaLatencyMs > 0
      ? Math.min(1000, Math.max(baseInterval, state.ewmaLatencyMs * 1.35))
      : baseInterval;
  if (state.inFlightEpoch === state.epoch) {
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
    if (!video.isConnected) {
      activeVideoStates.delete(state);
      return;
    }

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

// Reset stale tracks, streaks, and caches on source swaps or seeks
function resetForNewVideoSource(state: VideoState): void {
  state.epoch += 1;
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
  state.blackFrameStreak = 0;
  clearAndResetCanvases(state);

  const settings = state.options.getSettings();
  if (state.options.isSiteActive() && settings.blurVideos) {
    resetElementBlurState(state.video);
    markPendingBlur(state.video, settings);
  }
  if (state.visible && state.video.isConnected) {
    scheduleNextTick(state, 0);
  }
}

// Attach playback, seek, and Picture-in-Picture lifecycle listeners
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
    state.cachedArea = video.clientWidth * video.clientHeight;
    if (currentVideoSrc(video) === state.lastSrc) {
      triggerImmediateSample();
    } else {
      resetForNewVideoSource(state);
    }
  });
  video.addEventListener("seeked", () => {
    // Clear stale tracks and increment epoch on seek so older responses are ignored
    state.epoch += 1;
    state.tracks = [];
    state.blackFrameStreak = 0;
    state.positiveStreak = 0;
    state.negativeStreak = 0;
    state.lastResponse = undefined;
    triggerImmediateSample();
  });
  video.addEventListener("play", triggerImmediateSample);
  video.addEventListener("playing", triggerImmediateSample);
  video.addEventListener("enterpictureinpicture", () => {
    exitPiPIfBlurred(state);
  });
}

export function isVideoActivelyTracked(video: HTMLVideoElement): boolean {
  const state = trackers.get(video);
  return Boolean(state && (state.initialSampled || !video.paused));
}

export function resetVideoForRescan(video: HTMLVideoElement): void {
  const state = trackers.get(video);
  if (!state) return;
  state.epoch += 1;
  state.loopCache.clear();
  state.blackFrameStreak = 0;
  state.hasPrevSig = false;
  state.hasCurrSig = false;
  state.initialSampled = false;
  state.lastResponse = undefined;
  state.tracks = [];
  if (state.visible && video.isConnected) {
    scheduleNextTick(state, 0);
  }
}

function resumeTrackedVideo(
  existing: VideoState,
  options: TrackVideoOptions,
): void {
  existing.visible = options.visible;
  existing.cachedArea = options.video.clientWidth * options.video.clientHeight;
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
    return;
  }
  activeVideoStates.delete(existing);
  clearScheduledTick(existing);
}

// Start or resume tracking for one video element while pruning detached entries
export function trackVideoElement(options: TrackVideoOptions): void {
  ensureVisibilityListener();
  for (const active of activeVideoStates) {
    if (!active.video.isConnected) activeVideoStates.delete(active);
  }

  const existing = trackers.get(options.video);
  if (existing) {
    resumeTrackedVideo(existing, options);
    return;
  }

  const surfaces = createVideoCanvases();
  if (!surfaces) return;
  const { canvas, ctx, sigCtx } = surfaces;

  nextVideoId += 1;
  const state: VideoState = {
    videoId: `vid-${String(nextVideoId)}`,
    videoNumId: nextVideoId,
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
    inFlightEpoch: undefined,
    epoch: 0,
    cachedArea: options.video.clientWidth * options.video.clientHeight,
    lastSampleMs: 0,
    ewmaLatencyMs: 0,
    positiveStreak: 0,
    negativeStreak: 0,
    captureFailures: 0,
    blackFrameStreak: 0,
    initialSampled: false,
    timer: undefined,
    rvfcHandle: undefined,
    tracks: [],
    loopCache: new Map(),
  };

  // Attach lifecycle listeners and kick off immediate first-frame sampling
  attachVideoListeners(state);
  trackers.set(options.video, state);
  activeVideoStates.add(state);
  if (options.visible) scheduleNextTick(state, 0);
}
