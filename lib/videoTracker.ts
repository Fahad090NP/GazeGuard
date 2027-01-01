// Per-video rVFC sampling, adaptive pacing, scene-cut resets, DRM fallback, and PiP safety.

import {
  applyDecision,
  clearBlur,
  clearRegionOverlays,
  markPendingBlur,
  resetElementBlurState,
} from "./blurController.ts";
import { evaluatePrediction } from "./classifier.ts";
import { INFERENCE_TIMEOUT_MS, VIDEO_POSITIVE_THRESHOLD } from "./constants.ts";
import {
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
  buildCoastedDecision,
  resolveNegativeThreshold,
  shouldDropTracksForFullNsfw,
} from "./videoDecisions.ts";
import {
  attachVideoScrollListener,
  buildVideoTimeCacheKey,
  captureVideoSamplePayload,
  classifyFrameDiff,
  clearVideoTimers,
  computeAdaptiveVideoInterval,
  computeTickWait,
  createVideoCanvases,
  currentVideoSrc,
  evaluateBlackFrameStreak,
  exitPiPIfBlurredVideo,
  isScrollAffectingVideo,
  isVideoFrameStale,
  isVideoInactiveState,
  MAX_BLACK_FRAME_STREAK,
  MAX_TAINT_FAILURES, // Pure helpers live in videoTracks.ts to stay compact
  resetVideoTemporalFields,
  resolveEffectiveFps,
  SECONDARY_VIDEO_MAX_FPS,
  storeVideoPredictionCaches,
  swapFrameSignatures,
  updateVideoEwmaLatency,
  updateVideoTracks,
  VIDEO_IDLE_CHECK_MS,
  VIDEO_SCROLL_SETTLE_MS,
  type VideoPayloadResult,
  type VideoTemporalFields,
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

// Track per-video sampling, rVFC handle, epoch cancellation, cached area, and temporal state
interface VideoState extends VideoTemporalFields {
  videoId: string;
  videoNumId: number;
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  sigCtx: CanvasRenderingContext2D;
  prevSig: Uint8Array;
  currSig: Uint8Array;
  lastAnalyzedMs: number;
  lastResponse: AnalyzeMediaResponse | undefined;
  lastSrc: string;
  taintedSrc: string | undefined;
  options: VideoLoopOptions;
  visible: boolean;
  inFlightEpoch: number | undefined;
  cachedArea: number;
  ewmaLatencyMs: number;
  hasPlayed: boolean;
  posterFailed: boolean;
  timer: ReturnType<typeof setTimeout> | undefined;
  rvfcHandle: number | undefined;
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
    for (const state of activeVideoStates) {
      if (!state.video.isConnected) activeVideoStates.delete(state);
    }
    if (document.hidden) return;
    for (const state of activeVideoStates) {
      if (state.visible) scheduleNextTick(state, 0);
    }
  });
  globalThis.addEventListener("pagehide", () => {
    for (const state of activeVideoStates) clearVideoTimers(state);
    activeVideoStates.clear();
  });
}
function exitPiPIfBlurred(state: VideoState): void {
  exitPiPIfBlurredVideo(
    state.video,
    state.isBlurred,
    state.options.isSiteActive() && state.options.getSettings().blurVideos,
  );
}
function applyPositiveFrame(
  state: VideoState,
  response: AnalyzeMediaResponse,
  dtMs: number,
): void {
  state.positiveStreak += 1;
  state.negativeStreak = 0;
  const regions = response.decision.regions;
  if (regions && regions.length > 0)
    state.tracks = updateVideoTracks(state.tracks, regions, dtMs);
  if (state.positiveStreak < VIDEO_POSITIVE_THRESHOLD) return;
  state.isBlurred = true;

  // Current-frame boxes are exact; smoothed tracks only coast through brief face misses
  const canCoast =
    response.decision.reason !== "nsfw" &&
    response.decision.reason !== "error" &&
    !(regions && regions.length > 0) &&
    state.tracks.length > 0;
  const decision = canCoast
    ? { ...response.decision, regions: state.tracks.map((t) => t.box) }
    : response.decision;
  applyDecision(state.video, decision, response.raw, response.stagesRun);
  exitPiPIfBlurred(state);
}

// Clear clean unblurred videos immediately; bypass hysteresis on paused frames and coast live misses
function applyTemporalDecision(
  state: VideoState,
  shouldBlurFrame: boolean,
  response: AnalyzeMediaResponse,
  dtMs = 200,
): void {
  if (shouldDropTracksForFullNsfw(response.decision)) state.tracks = [];
  if (shouldBlurFrame) {
    applyPositiveFrame(state, response, dtMs);
    return;
  }

  state.negativeStreak += 1;
  state.positiveStreak = 0;
  if (
    !state.video.paused &&
    state.isBlurred &&
    state.negativeStreak <
      resolveNegativeThreshold(
        state.ewmaLatencyMs,
        state.options.getSettings().maxVideoFps,
      )
  ) {
    if (state.tracks.length > 0) {
      const previousBoxes = state.tracks.map((track) => track.box);
      state.tracks = updateVideoTracks(state.tracks, [], dtMs);
      const coastBoxes =
        state.tracks.length > 0
          ? state.tracks.map((track) => track.box)
          : previousBoxes;
      const coasted = buildCoastedDecision(response.decision, coastBoxes);
      applyDecision(state.video, coasted, response.raw, response.stagesRun);
    }
    return;
  }

  state.isBlurred = false;
  state.tracks = [];
  applyDecision(
    state.video,
    response.decision,
    response.raw,
    response.stagesRun,
  );
}
function runTick(state: VideoState): void {
  processTick(state).catch((error: unknown) => {
    console.warn("videoTracker: tick failed", error);
  });
}

// Prefer requestVideoFrameCallback during playback so ticks align with real decoded video frames
function scheduleNextTick(state: VideoState, delayMs: number): void {
  clearVideoTimers(state);
  if (!state.video.isConnected) {
    activeVideoStates.delete(state);
    return;
  }
  if (!state.visible || (typeof document !== "undefined" && document.hidden)) {
    return;
  }
  const requestRvfc = (state.video as Partial<HTMLVideoElement>)
    .requestVideoFrameCallback;
  const canUseRvfc =
    delayMs <= 250 && !state.video.paused && !state.video.ended;
  if (canUseRvfc && typeof requestRvfc === "function") {
    const readyAtMs = performance.now() + Math.max(0, delayMs);
    state.rvfcHandle = requestRvfc.call(state.video, () => {
      state.rvfcHandle = undefined;
      if (
        performance.now() < readyAtMs &&
        state.video.isConnected &&
        state.visible &&
        !state.video.paused &&
        !state.video.ended
      ) {
        scheduleNextTick(state, readyAtMs - performance.now());
        return;
      }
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

// Check localized block motion, detect hard scene cuts, and guard against Widevine black frames
function canSkipUnchangedFrame(state: VideoState, now: number): boolean {
  if (handleBlackFrameCheck(state)) return true;
  if (!state.lastResponse || !state.hasPrevSig) return false;
  const clearingBlur =
    state.isBlurred &&
    state.negativeStreak > 0 &&
    !state.lastResponse.decision.shouldBlur;
  const kind = classifyFrameDiff(
    computeFrameDiffStats(state.prevSig, state.currSig),
    now - state.lastAnalyzedMs,
    state.tracks.length > 0,
    clearingBlur,
  );
  if (kind === "cut") {
    if (state.tracks.length > 0) clearRegionOverlays(state.video);
    state.tracks = [];
    state.negativeStreak = 0;
    return false;
  }
  return kind === "skip";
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
  if (!(frameSrc && state.captureFailures >= MAX_TAINT_FAILURES)) {
    return;
  }

  state.taintedSrc = frameSrc;
  state.options.onTaintedPoster?.(state.video);
}

function markVideoTainted(state: VideoState, frameSrc: string): void {
  if (frameSrc) state.taintedSrc = frameSrc;
  state.options.onTaintedPoster?.(state.video);
}

// Re-evaluate incoming or cached raw predictions against current settings and populate caches
function applySampleResult(
  state: VideoState,
  response: AnalyzeMediaResponse,
  now: number,
  options?: { timeKey?: string; fromCache?: boolean },
): void {
  const dtMs =
    state.lastAnalyzedMs > 0 ? Math.max(16, now - state.lastAnalyzedMs) : 200;
  state.initialSampled = true;
  state.lastAnalyzedMs = now;
  const settings = state.options.getSettings();
  const effective = response.raw
    ? { ...response, decision: evaluatePrediction(response.raw, settings) }
    : response;
  state.lastResponse = effective;
  if (response.raw && !options?.fromCache) {
    storeVideoPredictionCaches(
      state,
      { raw: response.raw, stagesRun: response.stagesRun ?? 0 },
      options?.timeKey,
    );
  }
  applyTemporalDecision(state, effective.decision.shouldBlur, effective, dtMs);
}

function applyCachedPrediction(
  state: VideoState,
  cached: CachedPrediction,
  now: number,
): boolean {
  const settings = state.options.getSettings();
  if (!isCachedPredictionSufficient(cached, settings)) return false;
  if (state.hasCurrSig) swapFrameSignatures(state); // Preserve prevSig when timeCache hits without a fresh sig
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
    { fromCache: true },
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
  timeKey: string | undefined;
}): Promise<void> {
  const { state, analyze, frameSrc, dataUrl, now, frameTime, epoch, timeKey } =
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
  const rttMs = Math.max(10, performance.now() - sentAt); // Only successful uncached replies update EWMA latency
  state.ewmaLatencyMs = updateVideoEwmaLatency(state.ewmaLatencyMs, {
    ok: response.ok,
    cached: response.cached,
    latencyMs: response.latencyMs,
    rttMs,
  });

  const stale = isVideoFrameStale(
    Math.abs(state.video.currentTime - frameTime),
    state.video.playbackRate,
    rttMs,
    INFERENCE_TIMEOUT_MS,
  );
  if (!isVideoFrameStillValid(state, frameSrc, epoch)) return;
  if (!response.ok) {
    if (response.decision.shouldBlur)
      applyDecision(state.video, response.decision);
    return;
  }

  // Fail closed on a positive stale result while never clearing blur on stale negatives

  if (stale) {
    state.lastAnalyzedMs = now;
    if (response.decision.shouldBlur) {
      applyDecision(state.video, response.decision);
    }
    return;
  }

  swapFrameSignatures(state);
  applySampleResult(state, response, now, timeKey ? { timeKey } : undefined);
}

// Bypass only proven taint/in-flight frames; mediaKeys alone does not prevent canvas capture
function shouldBypassCapture(state: VideoState, frameSrc: string): boolean {
  return (
    state.inFlightEpoch === state.epoch ||
    Boolean(state.taintedSrc && state.taintedSrc === frameSrc)
  );
}

function resolveCapturedPayload(
  state: VideoState,
  captured: VideoPayloadResult,
  frameSrc: string,
  now: number,
): { dataUrl?: string; retryDelayMs?: number } {
  if (captured.tainted) {
    markVideoTainted(state, frameSrc);
    return {};
  }
  if (captured.cachedHit) {
    applyCachedPrediction(state, captured.cachedHit, now);
    return {};
  }
  if (captured.skipped) {
    return captured.retryDelayMs ? { retryDelayMs: captured.retryDelayMs } : {}; // Retry paused black frames before locking
  }
  if (!captured.dataUrl) {
    handleCaptureFailure(state, frameSrc, now);
    return {};
  }
  return { dataUrl: captured.dataUrl };
}

async function sampleVideoFrame(
  state: VideoState,
  analyze: AnalyzeFn,
  now: number,
): Promise<number | undefined> {
  const frameSrc = currentVideoSrc(state.video);
  if (shouldBypassCapture(state, frameSrc)) return undefined;
  const timeKey = buildVideoTimeCacheKey(state.video, frameSrc);
  const timeHit = timeKey ? state.timeCache.get(timeKey) : undefined;
  if (timeHit && applyCachedPrediction(state, timeHit, now)) return undefined;

  const epoch = state.epoch;
  state.inFlightEpoch = epoch;
  state.lastSampleMs = now;
  state.cachedArea = state.video.clientWidth * state.video.clientHeight;
  const frameTime = state.video.currentTime;
  try {
    const captured = await captureVideoSamplePayload(
      state,
      state.options.getSettings(),
      () => canSkipUnchangedFrame(state, now),
    );
    const resolved = resolveCapturedPayload(state, captured, frameSrc, now);
    if (!resolved.dataUrl) return resolved.retryDelayMs;
    if (!isVideoFrameStillValid(state, frameSrc, epoch)) return undefined;
    state.captureFailures = 0;
    await analyzeCapturedFrame({
      state,
      analyze,
      frameSrc,
      dataUrl: resolved.dataUrl,
      now,
      frameTime,
      epoch,
      timeKey,
    });
    return undefined;
  } finally {
    if (state.inFlightEpoch === epoch) state.inFlightEpoch = undefined;
  }
}

interface TickPlan {
  nextDelay: number;
  shouldSample: boolean;
}

// Schedule next tick using adaptive latency interval and scroll-container gating
function planTick(state: VideoState, settings: GazeGuardSettings): TickPlan {
  if (isVideoInactiveState(state, settings.blurImages)) {
    return { nextDelay: VIDEO_IDLE_CHECK_MS, shouldSample: false };
  }
  if (isScrollAffectingVideo(state.video)) {
    return { nextDelay: VIDEO_SCROLL_SETTLE_MS, shouldSample: false };
  }
  const targetFps = resolveEffectiveFps(
    state,
    activeVideoStates,
    settings.maxVideoFps,
    SECONDARY_VIDEO_MAX_FPS,
  );
  const adaptiveInterval = computeAdaptiveVideoInterval(
    targetFps,
    state.ewmaLatencyMs,
  );
  return computeTickWait(
    state.lastSampleMs,
    adaptiveInterval,
    state.inFlightEpoch === state.epoch,
    performance.now(),
  );
}

async function processTick(state: VideoState): Promise<void> {
  let nextDelay = VIDEO_IDLE_CHECK_MS;
  let keepScheduling = true;
  try {
    const { video, options } = state;
    if (!video.isConnected) {
      activeVideoStates.delete(state);
      keepScheduling = false;
      return;
    }

    const settings = options.getSettings();
    if (!options.isSiteActive() || !settings.blurVideos) {
      state.isBlurred = false;
      clearBlur(video);
      keepScheduling = false;
      return;
    }

    const plan = planTick(state, settings);
    nextDelay = plan.nextDelay;
    if (plan.shouldSample) {
      const retryDelay = await sampleVideoFrame(
        state,
        options.analyze,
        performance.now(),
      );
      nextDelay =
        retryDelay ??
        Math.max(0, state.lastSampleMs + plan.nextDelay - performance.now());
    }
  } catch (error) {
    console.warn("[GazeGuard] Video tick failed:", error);
  } finally {
    if (keepScheduling) scheduleNextTick(state, nextDelay);
  }
}

// Reset stale tracks, streaks, and caches on source swaps or seeks
function resetForNewVideoSource(state: VideoState): void {
  resetVideoTemporalFields(state);
  state.lastSrc = currentVideoSrc(state.video);
  state.taintedSrc = undefined;
  state.hasPlayed = false;
  state.posterFailed = false;
  clearAndResetCanvases(state);

  const settings = state.options.getSettings();
  if (state.options.isSiteActive() && settings.blurVideos) {
    resetElementBlurState(state.video);
    markPendingBlur(state.video, settings);
  }
  if (state.visible && state.video.isConnected) scheduleNextTick(state, 0);
}

// Attach playback, pause, seek, readiness, and Picture-in-Picture lifecycle listeners
function attachVideoListeners(state: VideoState): void {
  const { video } = state;
  const wake = (): void => {
    state.initialSampled = false;
    state.hasPrevSig = false;
    state.captureFailures = 0;
    if (state.visible && video.isConnected) scheduleNextTick(state, 0);
  };
  const wakeIfPaused = (): void => {
    if (
      video.paused &&
      (!state.initialSampled || state.blackPausedRetries > 0) &&
      state.visible &&
      video.isConnected
    ) {
      scheduleNextTick(state, 0);
    }
  };
  const markPlayed = (): void => {
    state.hasPlayed = true;
    wake();
  };
  video.addEventListener("emptied", () => {
    resetForNewVideoSource(state);
  });
  video.addEventListener("loadeddata", () => {
    state.cachedArea = video.clientWidth * video.clientHeight;
    if (currentVideoSrc(video) === state.lastSrc) wake();
    else resetForNewVideoSource(state);
  });
  video.addEventListener("canplay", wakeIfPaused);
  video.addEventListener("resize", wakeIfPaused);
  video.addEventListener("seeked", () => {
    clearRegionOverlays(video); // Drop stale boxes immediately on seek
    resetVideoTemporalFields(state, false);
    if (state.visible && video.isConnected) scheduleNextTick(state, 0);
  });
  video.addEventListener("pause", () => {
    state.epoch += 1;
    state.lastSampleMs = 0;
    wake();
  });
  video.addEventListener("play", markPlayed);
  video.addEventListener("playing", markPlayed);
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

  // Drop taint/lockout flags and recreate canvases so rescans can fully retry
  state.taintedSrc = undefined;
  state.posterFailed = false;
  state.hasPlayed = !video.paused || video.currentTime > 0;
  state.lastSrc = video.currentSrc || video.src;
  clearAndResetCanvases(state);
  resetVideoTemporalFields(state);
  if (state.visible && video.isConnected) scheduleNextTick(state, 0);
}

// Resume every visible tracked video after settings, reveal, or visibility changes
export function wakeTrackedVideos(): void {
  for (const state of activeVideoStates) {
    if (!state.video.isConnected) {
      activeVideoStates.delete(state);
      continue;
    }
    if (state.visible) scheduleNextTick(state, 0);
  }
}

export function notifyVideoPosterFailed(video: HTMLVideoElement): void {
  const state = trackers.get(video);
  if (!state) return;
  state.posterFailed = true;
  if (state.visible && video.isConnected) scheduleNextTick(state, 0);
}

// Seed an immediate preview decision from a cached thumbnail before the first video frame decodes
export function seedVideoPreDetection(
  video: HTMLVideoElement,
  cached: CachedPrediction,
): void {
  const state = trackers.get(video);
  if (!state || state.initialSampled || state.lastResponse) return;
  const settings = state.options.getSettings();
  if (!state.options.isSiteActive() || !settings.blurVideos) return;
  const decision = evaluatePrediction(cached.raw, settings);
  state.lastResponse = {
    ok: true,
    decision,
    raw: cached.raw,
    stagesRun: cached.stagesRun,
    cached: true,
    latencyMs: 0,
  };
  applyDecision(video, decision, cached.raw, cached.stagesRun);
}

function toLoopOptions(o: TrackVideoOptions): VideoLoopOptions {
  return {
    getSettings: o.getSettings,
    isSiteActive: o.isSiteActive,
    analyze: o.analyze,
    ...(o.onTaintedPoster && { onTaintedPoster: o.onTaintedPoster }),
  };
}

function resumeTrackedVideo(
  existing: VideoState,
  options: TrackVideoOptions,
): void {
  existing.visible = options.visible;
  existing.cachedArea = options.video.clientWidth * options.video.clientHeight;
  existing.options = toLoopOptions(options);
  if (options.visible) {
    activeVideoStates.add(existing);
    if (existing.timer === undefined && existing.rvfcHandle === undefined) {
      scheduleNextTick(existing, 0);
    }
    return;
  }
  activeVideoStates.delete(existing);
  clearVideoTimers(existing);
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

  // Initialize per-video canvases, signatures, caches, and temporal streaks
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
    options: toLoopOptions(options),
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
    blackPausedRetries: 0,
    hasPlayed: !options.video.paused || options.video.currentTime > 0,
    posterFailed: false,
    initialSampled: false,
    timer: undefined,
    rvfcHandle: undefined,
    tracks: [],
    timeCache: new Map(),
    sigCache: [],
  };

  // Attach lifecycle listeners and kick off immediate first-frame sampling
  attachVideoListeners(state);
  trackers.set(options.video, state);
  activeVideoStates.add(state);
  if (options.visible) scheduleNextTick(state, 0);
}
