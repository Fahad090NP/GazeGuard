// Velocity-predicted IoU video tracker, DRM/black-frame checks, and Shadow-aware scroll gating.

import { evaluatePrediction } from "./classifier.ts";
import {
  extractBackgroundUrl,
  getShadowRoot,
  isSkippableUrl,
} from "./domScanner.ts";
import { boxIou } from "./math.ts";
import {
  captureFrameSignature,
  computeFrameDiffStats,
  drawVideoFrameToCanvas,
  encodeVideoCanvas,
} from "./mediaProcessor.ts";
import {
  type CachedPrediction,
  isCachedPredictionSufficient,
} from "./predictionStore.ts";
import type { GazeGuardSettings, NormalizedBox } from "./types.ts";

const TRACK_MATCH_IOU = 0.2;
const TRACK_STATIONARY_IOU = 0.85;
const TRACK_SMOOTH_IOU = 0.5;
const TRACK_MAX_MISSED = 1;
const TRACK_STATIONARY_ALPHA = 0.3;
const TRACK_MOVING_ALPHA = 0.72;
const TRACK_JUMP_ALPHA = 0.88;
const VELOCITY_EMA = 0.5;
const MAX_VELOCITY = 0.22;
const BASE_DT_MS = 200;

export interface VideoTrack {
  box: NormalizedBox;
  missed: number;
  vx?: number;
  vy?: number;
}

function clampVelocity(v: number): number {
  return Math.max(-MAX_VELOCITY, Math.min(MAX_VELOCITY, v));
}

// Expand region with velocity lead so fast-moving hair and shoulders stay covered between ticks
export function padTrackBox(box: NormalizedBox, vx = 0, vy = 0): NormalizedBox {
  const padX = box.width * 0.08 + Math.min(0.08, Math.abs(vx) * 0.6);
  const padY = box.height * 0.06 + Math.min(0.06, Math.abs(vy) * 0.6);
  const x = Math.max(0, box.x - padX);
  const y = Math.max(0, box.y - padY);
  return {
    x,
    y,
    width: Math.min(1 - x, box.width + padX * 2),
    height: Math.min(1 - y, box.height + padY * 2),
  };
}

function predictBoxPosition(track: VideoTrack, dtScale = 1): NormalizedBox {
  const vx = (track.vx ?? 0) * dtScale;
  const vy = (track.vy ?? 0) * dtScale;
  return {
    x: Math.max(0, Math.min(1 - track.box.width, track.box.x + vx)),
    y: Math.max(0, Math.min(1 - track.box.height, track.box.y + vy)),
    width: track.box.width,
    height: track.box.height,
  };
}

// Project a tracked box forward by its velocity for the capture-to-response age
export function projectTrackBox(
  track: VideoTrack,
  aheadMs: number,
): NormalizedBox {
  return predictBoxPosition(track, Math.max(0, aheadMs) / BASE_DT_MS);
}

function smoothBox(
  prev: NormalizedBox,
  next: NormalizedBox,
  alpha: number,
): NormalizedBox {
  const b = 1 - alpha;
  return {
    x: alpha * next.x + b * prev.x,
    y: alpha * next.y + b * prev.y,
    width: alpha * next.width + b * prev.width,
    height: alpha * next.height + b * prev.height,
  };
}

// Find highest-IoU unmatched predicted track box above TRACK_MATCH_IOU
function findBestTrackMatch(
  predictedBoxes: readonly NormalizedBox[],
  matchedPrev: ReadonlySet<number>,
  target: NormalizedBox,
): number {
  let bestIdx = -1;
  let bestIou = TRACK_MATCH_IOU;
  for (const [idx, predicted] of predictedBoxes.entries()) {
    if (matchedPrev.has(idx)) continue;
    const score = boxIou(predicted, target);
    if (score < bestIou) {
      continue;
    }

    bestIou = score;
    bestIdx = idx;
  }
  return bestIdx;
}

// Smoothing factor scales with overlap so stationary tracks damp jitter
function resolveTrackAlpha(iou: number): number {
  if (iou >= TRACK_STATIONARY_IOU) return TRACK_STATIONARY_ALPHA;
  return iou >= TRACK_SMOOTH_IOU ? TRACK_MOVING_ALPHA : TRACK_JUMP_ALPHA;
}

function advanceMatchedTrack(input: {
  matched: VideoTrack;
  predicted: NormalizedBox;
  rawRegion: NormalizedBox;
  padded: NormalizedBox;
  dtScale: number;
}): VideoTrack {
  const { matched, predicted, rawRegion, padded, dtScale } = input;
  const dx = (padded.x - matched.box.x) / dtScale;
  const dy = (padded.y - matched.box.y) / dtScale;
  const vx = clampVelocity(
    (matched.vx ?? 0) * (1 - VELOCITY_EMA) + dx * VELOCITY_EMA,
  );
  const vy = clampVelocity(
    (matched.vy ?? 0) * (1 - VELOCITY_EMA) + dy * VELOCITY_EMA,
  );
  const alpha = resolveTrackAlpha(boxIou(predicted, padded));
  return {
    box: smoothBox(matched.box, padTrackBox(rawRegion, vx, vy), alpha),
    missed: 0,
    vx,
    vy,
  };
}

function carryForwardUnmatched(
  prevTracks: readonly VideoTrack[],
  matchedPrev: ReadonlySet<number>,
  dtScale: number,
): VideoTrack[] {
  const carried: VideoTrack[] = [];
  for (const [idx, track] of prevTracks.entries()) {
    if (matchedPrev.has(idx) || track.missed >= TRACK_MAX_MISSED) continue;
    carried.push({
      box: predictBoxPosition(track, dtScale),
      missed: track.missed + 1,
      vx: (track.vx ?? 0) * 0.5,
      vy: (track.vy ?? 0) * 0.5,
    });
  }
  return carried;
}

// Match incoming regions to velocity-predicted tracks: damp stationary jitter, snap fast motion
export function updateVideoTracks(
  prevTracks: readonly VideoTrack[],
  regions: readonly NormalizedBox[],
  dtMs = BASE_DT_MS,
): VideoTrack[] {
  const dtScale = Math.max(0.25, Math.min(3, dtMs / BASE_DT_MS));
  const predictedBoxes = prevTracks.map((track) =>
    predictBoxPosition(track, dtScale),
  );
  const matchedPrev = new Set<number>();
  const nextTracks: VideoTrack[] = [];

  for (const rawRegion of regions) {
    const padded = padTrackBox(rawRegion);
    const bestIdx = findBestTrackMatch(predictedBoxes, matchedPrev, padded);
    const matched = bestIdx >= 0 ? prevTracks.at(bestIdx) : undefined;
    const predicted = bestIdx >= 0 ? predictedBoxes.at(bestIdx) : undefined;
    if (matched && predicted) {
      matchedPrev.add(bestIdx);
      nextTracks.push(
        advanceMatchedTrack({
          matched,
          predicted,
          rawRegion,
          padded,
          dtScale,
        }),
      );
    } else {
      nextTracks.push({ box: padded, missed: 0, vx: 0, vy: 0 });
    }
  }

  // Carry unmatched tracks forward with decayed velocity during brief occlusions
  nextTracks.push(...carryForwardUnmatched(prevTracks, matchedPrev, dtScale));
  return nextTracks;
}

export const MAX_VIDEO_SIG_CACHE = 24;
const SIG_CACHE_MEAN_THRESHOLD = 2.5;
const SIG_CACHE_BLOCK_THRESHOLD = 5;

export interface VideoSigCacheEntry {
  sig: Uint8Array;
  prediction: CachedPrediction;
}

export function currentVideoSrc(video: HTMLVideoElement): string {
  return video.currentSrc || video.src;
}

// Build a quarter-second time cache key across all videos with a known source and finite timestamp
export function buildVideoTimeCacheKey(
  video: HTMLVideoElement,
  frameSrc: string,
): string | undefined {
  return !frameSrc ||
    !Number.isFinite(video.currentTime) ||
    video.currentTime < 0
    ? undefined
    : `${frameSrc}@${String(Math.round(video.currentTime * 20))}`;
}

// Look up a visually matching frame in the bounded 16x16 luma signature cache
export function lookupVideoSigCache(
  entries: readonly VideoSigCacheEntry[],
  currSig: Uint8Array,
): CachedPrediction | undefined {
  let best: CachedPrediction | undefined;
  let bestMean = SIG_CACHE_MEAN_THRESHOLD;
  for (const entry of entries) {
    const stats = computeFrameDiffStats(entry.sig, currSig);
    if (
      stats.meanDiff >= bestMean ||
      stats.maxBlockDiff >= SIG_CACHE_BLOCK_THRESHOLD
    ) {
      continue;
    }
    bestMean = stats.meanDiff;
    best = entry.prediction;
  }
  return best;
}

// Record a 16x16 frame signature prediction while deduplicating near-identical frames
export function storeVideoSigCache(
  entries: VideoSigCacheEntry[],
  currSig: Uint8Array,
  prediction: CachedPrediction,
): void {
  const copy = new Uint8Array(currSig);
  for (const entry of entries) {
    const stats = computeFrameDiffStats(entry.sig, copy);
    if (stats.meanDiff < 0.8 && stats.maxBlockDiff < 3) {
      entry.sig = copy;
      entry.prediction = prediction;
      return;
    }
  }
  if (entries.length >= MAX_VIDEO_SIG_CACHE) {
    entries.shift();
  }
  entries.push({ sig: copy, prediction });
}

function extractCssBgUrl(el: Element): string | undefined {
  const inline = el instanceof HTMLElement ? el.style.backgroundImage : "";
  return (
    extractBackgroundUrl(inline) ??
    extractBackgroundUrl(globalThis.getComputedStyle(el).backgroundImage)
  );
}

function findContainerPosterUrl(container: ParentNode): string | undefined {
  const ytThumb = container.querySelector(".ytp-cued-thumbnail-overlay-image");
  if (ytThumb) return extractCssBgUrl(ytThumb);
  const shadow =
    container instanceof Element ? getShadowRoot(container) : undefined;
  return shadow ? findContainerPosterUrl(shadow) : undefined;
}

// Locate an explicit video poster or player thumbnail near a video element for pre-detection
export function findSiblingPosterUrl(
  video: HTMLVideoElement,
): string | undefined {
  if (video.poster && !isSkippableUrl(video.poster)) return video.poster;
  let container: Element | undefined = video.parentElement ?? undefined;
  for (let depth = 0; container && depth < 4; depth += 1) {
    const found = findContainerPosterUrl(container);
    if (found) return found;
    container = container.parentElement ?? undefined;
  }
  return undefined;
}

export function isUniformBlackSignature(sig: Uint8Array): boolean {
  for (let i = 0; i < sig.length; i += 1) {
    if ((sig[i + 0] ?? 0) > 4) return false;
  }
  return true;
}

export function evaluateBlackFrameStreak(
  isPaused: boolean,
  sig: Uint8Array,
  prevStreak: number,
  maxStreak: number,
): { streak: number; isDrmBlack: boolean } {
  if (isPaused || !isUniformBlackSignature(sig)) {
    return { streak: 0, isDrmBlack: false };
  }
  const streak = prevStreak + 1;
  return { streak, isDrmBlack: streak >= maxStreak };
}

// Detect DRM/EME protected videos via mediaKeys so black frames route to poster fallback
export function isDrmProtectedVideo(
  video: HTMLVideoElement,
): video is HTMLVideoElement & { mediaKeys: unknown } {
  return Boolean((video as { mediaKeys?: unknown }).mediaKeys);
}

const SCROLL_SETTLE_MS = 140;
let lastDocScrollMs = 0;
let lastContainerScrollMs = 0;
let lastContainerTarget: EventTarget | undefined;
let scrollListenerAttached = false;

function containsAcrossShadows(container: Node, target: Node): boolean {
  let current: Node | undefined = target;
  for (let depth = 0; current && depth < 64; depth += 1) {
    if (current === container) return true;
    const root: Node = current.getRootNode();
    if (current.parentNode) {
      current = current.parentNode;
      continue;
    }
    current = root instanceof ShadowRoot ? root.host : undefined;
  }
  return false;
}

// Check document scrolls and shadow-aware container scrolls without chat panes pausing playback
export function isScrollAffectingVideo(video: HTMLVideoElement): boolean {
  const now = performance.now();
  if (lastDocScrollMs > 0 && now - lastDocScrollMs < SCROLL_SETTLE_MS) {
    return true;
  }
  if (
    lastContainerScrollMs === 0 ||
    now - lastContainerScrollMs >= SCROLL_SETTLE_MS
  ) {
    return false;
  }
  return (
    lastContainerTarget instanceof Node &&
    containsAcrossShadows(lastContainerTarget, video)
  );
}

export function attachVideoScrollListener(): void {
  if (scrollListenerAttached || typeof document === "undefined") return;
  scrollListenerAttached = true;
  globalThis.addEventListener(
    "scroll",
    (event) => {
      const now = performance.now();
      const target = event.composedPath()[0] ?? event.target;
      if (
        !target ||
        target === document ||
        target === document.documentElement ||
        target === document.body
      ) {
        lastDocScrollMs = now;
        return;
      }
      lastContainerScrollMs = now;
      lastContainerTarget = target;
    },
    { passive: true, capture: true },
  );
}

// Allocate lightweight 16x16 luma signature and frame capture canvases per video
export function createSignatureContext(): CanvasRenderingContext2D | undefined {
  const sigCanvas = document.createElement("canvas");
  sigCanvas.width = 16;
  sigCanvas.height = 16;
  return sigCanvas.getContext("2d", { willReadFrequently: true }) ?? undefined;
}

export function createVideoCanvases():
  | {
      canvas: HTMLCanvasElement;
      ctx: CanvasRenderingContext2D;
      sigCtx: CanvasRenderingContext2D;
    }
  | undefined {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const sigCtx = createSignatureContext();
  return ctx && sigCtx ? { canvas, ctx, sigCtx } : undefined;
}

export const VIDEO_STALE_JITTER_MS = 250;

// Compare media drift against total wall age since capture so encode and inference latency never stale-drop frames
export function isVideoFrameStale(
  mediaDrift: number,
  playbackRate: number,
  elapsedMs: number,
  timeoutMs: number,
): boolean {
  if (elapsedMs > timeoutMs + 500) return true;
  const allowedDrift =
    Math.max(0.35, (Math.max(0, elapsedMs) + VIDEO_STALE_JITTER_MS) / 1000) *
    Math.max(1, playbackRate);
  return mediaDrift > allowedDrift;
}

export function isPausedWithPosterCovered(
  video: HTMLVideoElement,
  blurImages: boolean,
  hasPlayed = false,
  posterFailed = false,
): boolean {
  return (
    blurImages &&
    video.paused &&
    video.currentTime === 0 &&
    !hasPlayed &&
    !posterFailed &&
    Boolean(video.poster) &&
    !isSkippableUrl(video.poster)
  );
}

// Skip sampling when offscreen, ended, DRM-tainted, paused with poster covered, or already sampled
export function isVideoInactiveState(
  state: {
    video: HTMLVideoElement;
    visible: boolean;
    taintedSrc: string | undefined;
    initialSampled: boolean;
    hasPlayed?: boolean;
    posterFailed?: boolean;
  },
  blurImages: boolean,
): boolean {
  const { video } = state;
  return (
    Boolean(state.taintedSrc && state.taintedSrc === currentVideoSrc(video)) ||
    !state.visible ||
    video.ended ||
    video.readyState < 2 ||
    isPausedWithPosterCovered(
      video,
      blurImages,
      state.hasPlayed,
      state.posterFailed,
    ) ||
    (video.paused && state.initialSampled)
  );
}

export interface PriorityCandidate {
  video: HTMLVideoElement;
  videoNumId: number;
  visible: boolean;
  cachedArea: number;
}

// Prioritize one unmuted or largest visible playing video using cached areas
export function isPriorityOverVideo(
  state: PriorityCandidate,
  other: PriorityCandidate,
): boolean {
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
  return (
    areaDiff > tolerance ||
    (Math.abs(areaDiff) <= tolerance && other.videoNumId < state.videoNumId)
  );
}

export function resolveEffectiveFps(
  state: PriorityCandidate,
  activeStates: ReadonlySet<PriorityCandidate>,
  maxFps: number,
  secondaryMaxFps: number,
): number {
  for (const other of activeStates) {
    if (isPriorityOverVideo(state, other)) {
      return Math.min(maxFps, secondaryMaxFps);
    }
  }
  return maxFps;
}

// Clear any active timer or requestVideoFrameCallback handle for a video element
export function cancelScheduledVideoTick(
  video: HTMLVideoElement,
  timer: ReturnType<typeof setTimeout> | undefined,
  rvfcHandle: number | undefined,
): void {
  if (timer !== undefined) clearTimeout(timer);
  if (rvfcHandle === undefined) return;
  const cancel = (video as Partial<HTMLVideoElement>).cancelVideoFrameCallback;
  cancel?.call(video, rvfcHandle);
}

// Exit Picture-in-Picture when a blurred, non-revealed video enters PiP
export function exitPiPIfBlurredVideo(
  video: HTMLVideoElement,
  isBlurred: boolean,
  activeForVideo: boolean,
): void {
  if (
    !isBlurred ||
    !activeForVideo ||
    video.classList.contains("gg-revealed") ||
    document.pictureInPictureElement !== video ||
    typeof document.exitPictureInPicture !== "function"
  ) {
    return;
  }
  document.exitPictureInPicture().catch((error: unknown) => {
    console.warn("videoTracker: exitPictureInPicture failed", error);
  });
}

// Sampling intervals, localized motion & scene-cut thresholds, and cache bounds
export const VIDEO_IDLE_CHECK_MS = 1000;
export const FRAME_DIFF_SKIP_MEAN = 1.5;
export const FRAME_DIFF_SKIP_BLOCK = 6;
export const SCENE_CUT_MEAN = 20;
export const SCENE_CUT_BLOCK = 45;
export const FRAME_RECHECK_INTERVAL_MS = 250;
export const TRACK_RECHECK_INTERVAL_MS = 250;
export const VIDEO_SCROLL_SETTLE_MS = 140;
export const SECONDARY_VIDEO_MAX_FPS = 6;
export const MAX_VIDEO_TIME_CACHE = 64;
export const MAX_TAINT_FAILURES = 10;
export const MAX_BLACK_FRAME_STREAK = 5;
export const MAX_BLACK_PAUSED_RETRIES = 3;
export const FIRST_SAMPLE_LATENCY_CAP_MS = 800;

// EWMA latency and adaptive sampling interval helpers avoid bursting inference work
export interface EwmaLatencySample {
  ok: boolean;
  cached: boolean;
  latencyMs: number;
  rttMs: number;
}

export function updateVideoEwmaLatency(
  prevEwma: number,
  sample: EwmaLatencySample,
): number {
  if (!sample.ok || sample.cached) return prevEwma;
  const raw = sample.latencyMs > 0 ? sample.latencyMs : sample.rttMs;
  return prevEwma <= 0
    ? Math.min(FIRST_SAMPLE_LATENCY_CAP_MS, raw)
    : prevEwma * 0.7 + sample.rttMs * 0.3;
}

export function computeAdaptiveVideoInterval(
  targetFps: number,
  ewmaLatencyMs: number,
): number {
  const baseInterval = 1000 / Math.max(1, targetFps);
  return ewmaLatencyMs > 0
    ? Math.min(800, Math.max(baseInterval, ewmaLatencyMs * 1.05))
    : baseInterval;
}

export function classifyFrameDiff(
  stats: { meanDiff: number; maxBlockDiff: number },
  elapsedMs: number,
  hasTracks: boolean,
  clearingBlur: boolean,
): "cut" | "skip" | "sample" {
  if (
    stats.meanDiff >= SCENE_CUT_MEAN &&
    stats.maxBlockDiff >= SCENE_CUT_BLOCK
  ) {
    return "cut";
  }
  const recheckInterval = hasTracks
    ? TRACK_RECHECK_INTERVAL_MS
    : FRAME_RECHECK_INTERVAL_MS;
  return !clearingBlur &&
    elapsedMs < recheckInterval &&
    stats.meanDiff < FRAME_DIFF_SKIP_MEAN &&
    stats.maxBlockDiff < FRAME_DIFF_SKIP_BLOCK
    ? "skip"
    : "sample"; // Short recheck intervals keep fast music-video cuts visible to YOLO
}

// Compute the delay before the next video sample or indicate that sampling should run now
export function computeTickWait(
  lastSampleMs: number,
  adaptiveInterval: number,
  inFlight: boolean,
  now: number,
): { nextDelay: number; shouldSample: boolean } {
  if (inFlight) return { nextDelay: adaptiveInterval, shouldSample: false };
  const waitMs = lastSampleMs + adaptiveInterval - now;
  return waitMs > 0
    ? { nextDelay: waitMs, shouldSample: false }
    : { nextDelay: adaptiveInterval, shouldSample: true };
}

export interface VideoPayloadResult {
  dataUrl?: string;
  skipped: boolean;
  tainted?: boolean;
  retryDelayMs?: number;
  cachedHit?: CachedPrediction;
}

export interface VideoCaptureContext {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  sigCtx: CanvasRenderingContext2D;
  currSig: Uint8Array;
  hasCurrSig: boolean;
  blackPausedRetries: number;
  sigCache: readonly VideoSigCacheEntry[];
}

// Approximate signature reuse may skip inference only for clean predictions, never stale boxes
export function isReusableVideoCachedHit(
  hit: CachedPrediction,
  settings: GazeGuardSettings,
): boolean {
  return !evaluatePrediction(hit.raw, settings, "video").shouldBlur;
}

function checkSigCacheOrSkip(
  state: VideoCaptureContext,
  settings: GazeGuardSettings,
  canSkip: () => boolean,
): VideoPayloadResult | undefined {
  if (
    state.video.paused &&
    isUniformBlackSignature(state.currSig) &&
    state.blackPausedRetries < MAX_BLACK_PAUSED_RETRIES
  ) {
    state.blackPausedRetries += 1; // Back off transiently on decoded black frame 0
    return { skipped: true, retryDelayMs: 250 * state.blackPausedRetries };
  }
  state.blackPausedRetries = 0;
  const hit = lookupVideoSigCache(state.sigCache, state.currSig);
  if (
    hit &&
    isReusableVideoCachedHit(hit, settings) &&
    isCachedPredictionSufficient(hit, settings)
  ) {
    return { skipped: true, cachedHit: hit };
  }
  return canSkip() ? { skipped: true } : undefined;
}

// Draw once, derive the luma signature from that canvas, then encode JPEG only when sampling
export function captureVideoSamplePayload(
  state: VideoCaptureContext,
  settings: GazeGuardSettings,
  canSkip: () => boolean,
): VideoPayloadResult {
  const drawn = drawVideoFrameToCanvas(state.video, state.canvas, state.ctx);
  if (drawn.tainted) return { skipped: false, tainted: true };
  if (!drawn.drawn) return { skipped: false };
  const sig = captureFrameSignature(state.canvas, state.sigCtx, state.currSig);
  if (sig.tainted) return { skipped: false, tainted: true };
  state.hasCurrSig = sig.ok;
  if (sig.ok) {
    const shortCircuit = checkSigCacheOrSkip(state, settings, canSkip);
    if (shortCircuit) return shortCircuit;
  }
  const encoded = encodeVideoCanvas(state.canvas);
  if (encoded.tainted) return { skipped: false, tainted: true };
  return encoded.dataUrl
    ? { dataUrl: encoded.dataUrl, skipped: false }
    : { skipped: false };
}

export function storeVideoPredictionCaches(
  state: {
    timeCache: Map<string, CachedPrediction>;
    sigCache: VideoSigCacheEntry[];
    hasPrevSig: boolean;
    prevSig: Uint8Array;
  },
  entry: CachedPrediction,
  timeKey?: string,
): void {
  if (timeKey) {
    if (
      state.timeCache.size >= MAX_VIDEO_TIME_CACHE &&
      !state.timeCache.has(timeKey)
    ) {
      const oldest = state.timeCache.keys().next().value;
      if (oldest !== undefined) state.timeCache.delete(oldest);
    }
    state.timeCache.set(timeKey, entry);
  }
  if (state.hasPrevSig) {
    storeVideoSigCache(state.sigCache, state.prevSig, entry);
  }
}

// Swap the captured frame signature buffer into prevSig after a valid result or cache hit
export function swapFrameSignatures(state: {
  prevSig: Uint8Array;
  currSig: Uint8Array;
  hasPrevSig: boolean;
  hasCurrSig: boolean;
}): void {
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

export function clearVideoTimers(state: {
  video: HTMLVideoElement;
  timer: ReturnType<typeof setTimeout> | undefined;
  rvfcHandle: number | undefined;
}): void {
  cancelScheduledVideoTick(state.video, state.timer, state.rvfcHandle);
  state.timer = undefined;
  state.rvfcHandle = undefined;
}

export interface VideoTemporalFields {
  epoch: number;
  tracks: VideoTrack[];
  timeCache: Map<string, CachedPrediction>;
  sigCache: VideoSigCacheEntry[];
  positiveStreak: number;
  negativeStreak: number;
  lastResponse: unknown;
  lastSampleMs: number;
  isBlurred: boolean;
  initialSampled: boolean;
  hasPrevSig: boolean;
  hasCurrSig: boolean;
  captureFailures: number;
  blackFrameStreak: number;
  blackPausedRetries: number;
}

// Clear temporal tracking, hysteresis streaks, and frame caches on source swaps or rescans
export function resetVideoTemporalFields(
  state: VideoTemporalFields,
  clearCaches = true,
): void {
  state.epoch += 1;
  state.tracks = [];
  if (clearCaches) {
    state.timeCache.clear();
    state.sigCache.length = 0;
  }

  // Clear temporal streak counters when a video is reset for a new source
  state.positiveStreak = 0;
  state.negativeStreak = 0;
  state.lastResponse = undefined;
  state.lastSampleMs = 0;
  state.isBlurred = false;
  state.initialSampled = false;
  state.hasPrevSig = false;
  state.hasCurrSig = false;
  state.captureFailures = 0;
  state.blackFrameStreak = 0;
  state.blackPausedRetries = 0;
}
