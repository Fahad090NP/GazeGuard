// Content-side media payload extraction, tainted-origin caching, and rescan gating.

import { CLASS_REGION_OVERLAY, OVERLAY_ROOT_ID } from "./blurController.ts";
import { extractBackgroundUrl, isSkippableUrl } from "./domScanner.ts";
import { LruCache } from "./lruCache.ts";
import { captureImageDataUrl, hashMediaData } from "./mediaProcessor.ts";
import { type BooleanSettingKey, getBooleanSetting } from "./storage.ts";
import type { GazeGuardSettings } from "./types.ts";

const CAPTURE_CACHE_LIMIT = 96;
const CAPTURE_CACHE_MAX_URL_LENGTH = 2048;
const MAX_TAINTED_ORIGINS = 256;

const capturedPayloadCache = new LruCache<string, string>(CAPTURE_CACHE_LIMIT);
const taintedOrigins = new Set<string>();

export interface StaticPayload {
  mediaKind: "image" | "background";
  src: string;
  keySrc: string;
  dataUrl?: string;
}

export function isGazeGuardOverlayNode(el: HTMLElement): boolean {
  return (
    el.id === OVERLAY_ROOT_ID || el.classList.contains(CLASS_REGION_OVERLAY)
  );
}

// Hash oversized inline data: URLs so multi-MB base64 strings never duplicate in cache keys
export function getImageCacheKey(src: string): string {
  return src.startsWith("data:image/") ? `data:${hashMediaData(src)}` : src;
}

export function getElementSize(
  element: HTMLElement,
  cachedRect?: DOMRectReadOnly,
): { width: number; height: number } {
  if (element instanceof HTMLImageElement) {
    const clientWidth = cachedRect ? cachedRect.width : element.clientWidth;
    const clientHeight = cachedRect ? cachedRect.height : element.clientHeight;
    return {
      width: Math.max(element.naturalWidth, clientWidth),
      height: Math.max(element.naturalHeight, clientHeight),
    };
  }
  if (cachedRect) return { width: cachedRect.width, height: cachedRect.height };
  const rect = element.getBoundingClientRect();
  return { width: rect.width, height: rect.height };
}

function parseUrlOrigin(url: string): string | undefined {
  if (!url.startsWith("http:") && !url.startsWith("https:")) return undefined;
  try {
    return new URL(url).origin;
  } catch {
    return undefined;
  }
}

// Skip canvas capture for cross-origin CDNs already known to throw SecurityError
function captureImageDataUrlSmart(
  element: HTMLImageElement,
  src: string,
): string | undefined {
  const origin = parseUrlOrigin(src);
  if (origin && taintedOrigins.has(origin)) return undefined;

  const canCache = src.length <= CAPTURE_CACHE_MAX_URL_LENGTH;
  if (canCache) {
    const cached = capturedPayloadCache.get(src);
    if (cached !== undefined) return cached;
  }

  const dataUrl = captureImageDataUrl(
    element,
    element.naturalWidth,
    element.naturalHeight,
  );
  if (dataUrl) {
    if (canCache) capturedPayloadCache.set(src, dataUrl);
    return dataUrl;
  }

  if (
    origin &&
    origin !== globalThis.location.origin &&
    taintedOrigins.size < MAX_TAINTED_ORIGINS
  ) {
    taintedOrigins.add(origin);
  }
  return undefined;
}

function buildInlineDataImagePayload(
  element: HTMLImageElement,
  src: string,
): StaticPayload {
  const keySrc = getImageCacheKey(src);
  if (src.length <= 24_000) {
    return { mediaKind: "image", src: "", keySrc, dataUrl: src };
  }
  const dataUrl = captureImageDataUrlSmart(element, src);
  return dataUrl
    ? { mediaKind: "image", src: "", keySrc, dataUrl }
    : { mediaKind: "image", src, keySrc };
}

function extractImagePayload(
  element: HTMLImageElement,
): StaticPayload | undefined {
  const src = element.currentSrc || element.src;
  if (!src || !element.complete) return undefined;
  if (element.naturalWidth < 16 || element.naturalHeight < 16) return undefined;
  if (isSkippableUrl(src)) return undefined;
  if (src.startsWith("data:image/")) {
    return buildInlineDataImagePayload(element, src);
  }
  const dataUrl = captureImageDataUrlSmart(element, src);
  return {
    mediaKind: "image",
    src,
    keySrc: src,
    ...(dataUrl ? { dataUrl } : {}),
  };
}

// Extract normalized media metadata and optional same-origin pixel capture
export function extractStaticPayload(
  element: HTMLElement,
  settings: GazeGuardSettings,
): StaticPayload | undefined {
  if (element instanceof HTMLImageElement) {
    return extractImagePayload(element);
  }
  if (element instanceof HTMLCanvasElement) {
    const dataUrl = captureImageDataUrl(element, element.width, element.height);
    if (!dataUrl) return undefined;
    const keySrc = `canvas:${String(element.width)}x${String(element.height)}:${hashMediaData(dataUrl)}`;
    return { mediaKind: "image", src: "", keySrc, dataUrl };
  }
  if (element instanceof HTMLVideoElement) {
    return element.poster && !isSkippableUrl(element.poster)
      ? { mediaKind: "image", src: element.poster, keySrc: element.poster }
      : undefined;
  }
  if (!settings.blurBackgrounds) return undefined;
  const bgUrl = extractBackgroundUrl(getComputedStyle(element).backgroundImage);
  return bgUrl && !isSkippableUrl(bgUrl)
    ? { mediaKind: "background", src: bgUrl, keySrc: bgUrl }
    : undefined;
}

const RESCAN_BOOLEAN_KEYS: readonly BooleanSettingKey[] = [
  "blurImages",
  "blurVideos",
  "blurBackgrounds",
  "blurFemaleFaces",
  "blurMaleFaces",
  "blurNsfw",
];

function crossedGateThreshold(
  prev: GazeGuardSettings,
  next: GazeGuardSettings,
): boolean {
  if (next.minMediaSizePx < prev.minMediaSizePx) return true;
  if (prev.strictness < 0.45 && next.strictness >= 0.45) return true;
  return prev.strictness < 0.75 && next.strictness >= 0.75;
}

function droppedShortCircuitedStage(
  prev: GazeGuardSettings,
  next: GazeGuardSettings,
): boolean {
  if (prev.blurFemaleFaces && !next.blurFemaleFaces && next.blurNsfw) {
    return true;
  }
  return prev.blurMaleFaces && !next.blurMaleFaces && next.blurFemaleFaces;
}

// Detect settings transitions requiring visible rescan (newly enabled stages or partial-cache shifts)
export function requiresVisibleRescan(
  prev: GazeGuardSettings,
  next: GazeGuardSettings,
  wasActive: boolean,
  nowActive: boolean,
): boolean {
  if (!nowActive) return false;
  if (!wasActive || (prev.blurMode === "full" && next.blurMode === "region")) {
    return true;
  }
  if (
    crossedGateThreshold(prev, next) ||
    droppedShortCircuitedStage(prev, next)
  ) {
    return true;
  }
  return RESCAN_BOOLEAN_KEYS.some(
    (key) => !getBooleanSetting(prev, key) && getBooleanSetting(next, key),
  );
}
