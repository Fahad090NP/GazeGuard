// Velocity-predicted IoU video tracker, DRM/black-frame checks, and Shadow-aware scroll gating.

import { boxIou } from "./math.ts";
import type { NormalizedBox } from "./types.ts";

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

function predictBoxPosition(track: VideoTrack): NormalizedBox {
  const vx = track.vx ?? 0;
  const vy = track.vy ?? 0;
  return {
    x: Math.max(0, Math.min(1 - track.box.width, track.box.x + vx)),
    y: Math.max(0, Math.min(1 - track.box.height, track.box.y + vy)),
    width: track.box.width,
    height: track.box.height,
  };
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
): VideoTrack[] {
  const carried: VideoTrack[] = [];
  for (const [idx, track] of prevTracks.entries()) {
    if (matchedPrev.has(idx) || track.missed >= TRACK_MAX_MISSED) continue;
    carried.push({
      box: predictBoxPosition(track),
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
  const predictedBoxes = prevTracks.map((track) => predictBoxPosition(track));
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
  nextTracks.push(...carryForwardUnmatched(prevTracks, matchedPrev));
  return nextTracks;
}

const MAX_LOOP_DURATION_S = 15;

export function currentVideoSrc(video: HTMLVideoElement): string {
  return video.currentSrc || video.src;
}

export function buildLoopCacheKey(
  video: HTMLVideoElement,
  frameSrc: string,
): string | undefined {
  return !frameSrc ||
    !video.loop ||
    !Number.isFinite(video.duration) ||
    video.duration <= 0 ||
    video.duration > MAX_LOOP_DURATION_S
    ? undefined
    : `${frameSrc}@${String(Math.floor(video.currentTime * 4))}`;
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

// Scale drift tolerance with observed RTT so slow CPU/WASM frames never get silently dropped forever
export function isVideoFrameStale(
  mediaDrift: number,
  playbackRate: number,
  rttMs: number,
  timeoutMs: number,
): boolean {
  if (rttMs > timeoutMs + 500) return true;
  const maxDrift =
    Math.max(0.5, (rttMs / 1000) * 1.6) * Math.max(1, playbackRate);
  return mediaDrift > maxDrift;
}

export function isPausedWithPosterCovered(
  video: HTMLVideoElement,
  blurImages: boolean,
): boolean {
  return (
    blurImages &&
    video.paused &&
    video.currentTime === 0 &&
    Boolean(video.poster)
  );
}

// Skip sampling when offscreen, ended, DRM-tainted, paused with poster covered, or already sampled
export function isVideoInactiveState(
  state: {
    video: HTMLVideoElement;
    visible: boolean;
    taintedSrc: string | undefined;
    initialSampled: boolean;
  },
  blurImages: boolean,
): boolean {
  const { video } = state;
  return (
    Boolean(state.taintedSrc && state.taintedSrc === currentVideoSrc(video)) ||
    !state.visible ||
    video.ended ||
    video.readyState < 2 ||
    isPausedWithPosterCovered(video, blurImages) ||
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
