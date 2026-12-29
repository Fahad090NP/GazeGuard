// Pure zero-DOM IoU video region tracker with motion-adaptive padding and jump damping.

import { boxIou } from "./math.ts";
import type { NormalizedBox } from "./types.ts";

const TRACK_MATCH_IOU = 0.25;
const TRACK_STABLE_IOU = 0.55;
const TRACK_MAX_MISSED = 2;
const TRACK_EMA_ALPHA = 0.48;
const TRACK_JUMP_ALPHA = 0.2;

export interface VideoTrack {
  box: NormalizedBox;
  missed: number;
}

// Expand region slightly so fast-moving hair and shoulders stay covered between inference ticks
export function padTrackBox(box: NormalizedBox): NormalizedBox {
  const padX = box.width * 0.08;
  const padY = box.height * 0.06;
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
    const padded = padTrackBox(rawRegion);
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

const MAX_LOOP_DURATION_S = 15;

export function currentVideoSrc(video: HTMLVideoElement): string {
  return video.currentSrc || video.src || "";
}

export function buildLoopCacheKey(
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

export function isVideoFrameStale(
  mediaDrift: number,
  playbackRate: number,
  rttMs: number,
  timeoutMs: number,
): boolean {
  return (
    mediaDrift > 0.5 * Math.max(1, playbackRate) || rttMs > timeoutMs + 500
  );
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
