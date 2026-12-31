// Content-side media payload extraction, blob/SVG capture, tainted-origin cache, and rescan gating.

import {
  CLASS_BG_COVER,
  CLASS_BLUR,
  CLASS_HOVER_IMG,
  CLASS_HOVER_VID,
  CLASS_PENDING,
  CLASS_REGION_BLUR,
  CLASS_REGION_OVERLAY,
  CLASS_REVEALED,
  OVERLAY_ROOT_ATTR,
  OVERLAY_ROOT_ID,
} from "./blurStyles.ts";
import {
  extractBackgroundUrl,
  isSkippableUrl,
  isSvgImageElement,
  isYouTubeMediaClass,
  type MediaElement,
} from "./domScanner.ts";
import { LruCache } from "./lruCache.ts";
import {
  captureImageDataUrl,
  captureImageDataUrlDetailed,
  hashMediaData,
} from "./mediaProcessor.ts";
import { type BooleanSettingKey, getBooleanSetting } from "./storage.ts";
import type { GazeGuardSettings } from "./types.ts";
import { hasUrlScheme, parseUrlOrigin } from "./url.ts";
import { findSiblingPosterUrl } from "./videoTracks.ts";

// Bounded capture and tainted-origin caches for content-side payload extraction
const CAPTURE_CACHE_LIMIT = 12;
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

export function isGazeGuardOverlayNode(el: Element): boolean {
  return (
    el.id === OVERLAY_ROOT_ID ||
    el.hasAttribute(OVERLAY_ROOT_ATTR) ||
    el.classList.contains(CLASS_REGION_OVERLAY)
  );
}

// Ephemeral CDN auth/expiry/tracking tokens stripped only from cache keys (never fetch URLs)
const EPHEMERAL_QUERY_PARAMS = new Set([
  "ex",
  "is",
  "hm",
  "oh",
  "oe",
  "ccb",
  "edm",
  "efg",
  "rs",
  "sqp",
  "sigh",
  "signature",
  "key-pair-id",
  "expires",
  "googleaccessid",
]);

function isEphemeralQueryParam(rawName: string): boolean {
  const name = rawName.toLowerCase();
  return (
    EPHEMERAL_QUERY_PARAMS.has(name) ||
    name.startsWith("_nc_") ||
    name.startsWith("x-amz-") ||
    name.startsWith("x-goog-") ||
    name.startsWith("utm_")
  );
}

// Strip fragments and ephemeral signed-CDN auth params while keeping size/format params like stp
export function getImageCacheKey(src: string): string {
  if (
    hasUrlScheme(src, "data") &&
    src.slice(5).toLowerCase().startsWith("image/")
  ) {
    return `data:${hashMediaData(src)}`;
  }
  if (!hasUrlScheme(src, "http") && !hasUrlScheme(src, "https")) return src;

  // YouTube thumbnails sign every size with a unique sqp/rs token; canonicalize by video ID and variant
  const ytThumb =
    /^https:\/\/i\.ytimg\.com\/vi\/([\w-]+)\/([\w-]+\.(?:jpg|webp|png))/i.exec(
      src,
    );
  if (ytThumb) {
    return `https://i.ytimg.com/vi/${String(ytThumb[1])}/${String(ytThumb[2])}`;
  }
  const hashIdx = src.indexOf("#");
  const clean = hashIdx === -1 ? src : src.slice(0, hashIdx);
  if (!clean.includes("?")) return clean;
  try {
    const url = new URL(clean);
    const toRemove = url.searchParams
      .keys()
      .filter((name) => isEphemeralQueryParam(name))
      .toArray();
    for (const name of toRemove) url.searchParams.delete(name);
    url.searchParams.sort();
    return url.href;
  } catch {
    return clean;
  }
}

export function getElementSize(
  element: MediaElement,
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

// Capture a page-origin blob: URL via an off-DOM Image so offscreen can decode it cross-origin
export async function captureBlobUrlAsync(
  blobUrl: string,
): Promise<string | undefined> {
  const cached = capturedPayloadCache.get(blobUrl);
  if (cached !== undefined) return cached;

  const { promise, resolve } = Promise.withResolvers<{ dataUrl?: string }>();
  const img = new Image();
  img.addEventListener("load", () => {
    const dataUrl = captureImageDataUrl(
      img,
      img.naturalWidth,
      img.naturalHeight,
    );
    if (dataUrl) capturedPayloadCache.set(blobUrl, dataUrl);
    resolve(dataUrl ? { dataUrl } : {});
  });
  img.addEventListener("error", () => {
    resolve({});
  });
  img.src = blobUrl;
  const result = await promise;
  return result.dataUrl;
}

// Only proven CORS taints block an origin; transient failures stay retryable
function rememberTaintedOrigin(origin: string | undefined): void {
  if (
    !origin ||
    origin === globalThis.location.origin ||
    taintedOrigins.size >= MAX_TAINTED_ORIGINS
  ) {
    return;
  }
  taintedOrigins.add(origin);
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

  const capture = captureImageDataUrlDetailed(
    element,
    element.naturalWidth,
    element.naturalHeight,
  );
  if (capture.dataUrl) {
    if (canCache) capturedPayloadCache.set(src, capture.dataUrl);
    return capture.dataUrl;
  }

  if (capture.tainted) rememberTaintedOrigin(origin);
  return undefined;
}

// Compress oversized inline data: URIs while preserving short data payloads directly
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

function isReadyRasterImage(element: HTMLImageElement, src: string): boolean {
  return (
    Boolean(src) &&
    element.complete &&
    element.naturalWidth >= 16 &&
    element.naturalHeight >= 16 &&
    !isSkippableUrl(src)
  );
}

function extractImagePayload(
  element: HTMLImageElement,
): StaticPayload | undefined {
  const src = element.currentSrc || element.src;
  if (!isReadyRasterImage(element, src)) return undefined;
  if (
    hasUrlScheme(src, "data") &&
    src.slice(5).toLowerCase().startsWith("image/")
  ) {
    return buildInlineDataImagePayload(element, src);
  }
  const keySrc = getImageCacheKey(src);

  // Skip main-thread canvas JPEG capture on http(s) URLs; offscreen fetches from HTTP cache directly
  if (hasUrlScheme(src, "http") || hasUrlScheme(src, "https")) {
    return { mediaKind: "image", src, keySrc };
  }
  const dataUrl = captureImageDataUrlSmart(element, src);
  return {
    mediaKind: "image",
    src,
    keySrc,
    ...(dataUrl && { dataUrl }),
  };
}

// One-shot fallback capture when offscreen remote fetch fails on hotlink-protected or no-store images
export function captureImageFallbackDataUrl(
  element: HTMLImageElement,
): string | undefined {
  const src = element.currentSrc || element.src;
  return !src || !element.complete || element.naturalWidth < 16
    ? undefined
    : captureImageDataUrlSmart(element, src);
}

function resolveSvgHref(rawSrc: string, element: SVGImageElement): string {
  if (
    hasUrlScheme(rawSrc, "http") ||
    hasUrlScheme(rawSrc, "https") ||
    hasUrlScheme(rawSrc, "data") ||
    hasUrlScheme(rawSrc, "blob")
  ) {
    return rawSrc;
  }
  const baseUri = element.baseURI || document.baseURI;
  if (!baseUri) return rawSrc;
  try {
    return new URL(rawSrc, baseUri).href;
  } catch {
    return rawSrc;
  }
}

function extractSvgImagePayload(
  element: SVGImageElement,
): StaticPayload | undefined {
  const attrHref =
    element.getAttribute("href") ?? element.getAttribute("xlink:href") ?? "";
  const rawSrc = element.href.baseVal || attrHref;
  if (!rawSrc) return undefined;
  const src = resolveSvgHref(rawSrc, element);
  if (isSkippableUrl(src)) return undefined;
  const keySrc = getImageCacheKey(src);
  return hasUrlScheme(src, "data") &&
    src.slice(5).toLowerCase().startsWith("image/") &&
    src.length <= 24_000
    ? { mediaKind: "image", src: "", keySrc, dataUrl: src }
    : { mediaKind: "image", src, keySrc };
}

// Read the real site background-image even while GazeGuard's .gg-bg-cover gradient is active
export function readUnderlyingBackgroundImage(element: HTMLElement): string {
  if (!element.classList.contains(CLASS_BG_COVER)) {
    return getComputedStyle(element).backgroundImage;
  }
  element.classList.remove(CLASS_BG_COVER);
  const underlying = getComputedStyle(element).backgroundImage;
  element.classList.add(CLASS_BG_COVER);
  return underlying;
}

// Batch CLASS_BG_COVER remove, style read, and restore across elements for a single style recalc
export function readUnderlyingBackgroundImages(
  elements: readonly HTMLElement[],
): string[] {
  const covered: HTMLElement[] = [];
  for (const el of elements) {
    if (!(el.isConnected && el.classList.contains(CLASS_BG_COVER))) {
      continue;
    }

    el.classList.remove(CLASS_BG_COVER);
    covered.push(el);
  }
  const results = elements.map((el) =>
    el.isConnected ? getComputedStyle(el).backgroundImage : "",
  );
  for (const el of covered) {
    el.classList.add(CLASS_BG_COVER);
  }
  return results;
}

const GAZEGUARD_CLASSES = new Set([
  CLASS_BLUR,
  CLASS_BG_COVER,
  CLASS_REGION_BLUR,
  CLASS_REGION_OVERLAY,
  CLASS_PENDING,
  CLASS_REVEALED,
  CLASS_HOVER_IMG,
  CLASS_HOVER_VID,
]);

// Strip only GazeGuard-managed classes so site gg-* tokens remain untouched
export function stripGazeGuardClasses(className: string): string {
  return className
    .split(/\s+/)
    .filter((token) => token.length > 0 && !GAZEGUARD_CLASSES.has(token))
    .join(" ");
}

// Skip YouTube player chrome class ticks and changes affecting only GazeGuard gg-* tokens
export function isIgnorableClassChange(
  curClass: string,
  oldValue: MutationRecord["oldValue"],
): boolean {
  const onlyYtpChrome =
    curClass.includes("ytp-") &&
    !isYouTubeMediaClass(curClass) &&
    !(typeof oldValue === "string" && isYouTubeMediaClass(oldValue));
  return (
    onlyYtpChrome ||
    (typeof oldValue === "string" &&
      (oldValue.includes("gg-") || curClass.includes("gg-")) &&
      stripGazeGuardClasses(oldValue) === stripGazeGuardClasses(curClass))
  );
}

function extractBackgroundPayload(
  element: HTMLElement,
  settings: GazeGuardSettings,
): StaticPayload | undefined {
  if (!settings.blurBackgrounds) return undefined;
  const bgUrl = extractBackgroundUrl(readUnderlyingBackgroundImage(element));
  return bgUrl && !isSkippableUrl(bgUrl)
    ? { mediaKind: "background", src: bgUrl, keySrc: getImageCacheKey(bgUrl) }
    : undefined;
}

function readSvgRawHref(element: SVGImageElement): string {
  const attrHref =
    element.getAttribute("href") ?? element.getAttribute("xlink:href") ?? "";
  return element.href.baseVal || attrHref;
}

// Compute an element's current media signature without touching layout or canvas encoding
export function getQuickElementSignature(
  element: MediaElement,
): string | undefined {
  if (element instanceof HTMLImageElement) {
    const src = element.currentSrc || element.src;
    return src ? `image:${getImageCacheKey(src)}` : undefined;
  }
  if (isSvgImageElement(element)) {
    const rawSrc = readSvgRawHref(element);
    return rawSrc
      ? `image:${getImageCacheKey(resolveSvgHref(rawSrc, element))}`
      : undefined;
  }
  if (element instanceof HTMLVideoElement) {
    return element.poster
      ? `image:${getImageCacheKey(element.poster)}`
      : undefined;
  }
  return undefined;
}

// Extract normalized media metadata and optional same-origin pixel capture
export function extractStaticPayload(
  element: MediaElement,
  settings: GazeGuardSettings,
): StaticPayload | undefined {
  if (element instanceof HTMLImageElement) {
    return extractImagePayload(element);
  }
  if (isSvgImageElement(element)) {
    return extractSvgImagePayload(element);
  }
  if (element instanceof HTMLCanvasElement) {
    const dataUrl = captureImageDataUrl(element, element.width, element.height);
    if (!dataUrl) return undefined;
    const keySrc = `canvas:${String(element.width)}x${String(element.height)}:${hashMediaData(dataUrl)}`;
    return { mediaKind: "image", src: "", keySrc, dataUrl };
  }
  if (element instanceof HTMLVideoElement) {
    return element.poster && !isSkippableUrl(element.poster)
      ? {
          mediaKind: "image",
          src: element.poster,
          keySrc: getImageCacheKey(element.poster),
        }
      : undefined;
  }
  return extractBackgroundPayload(element, settings);
}

// Resolve mutated <source> elements inside <picture> or <video> back to their owning media element
export function resolveMediaMutationTarget(
  rawTarget: Element,
): HTMLImageElement | HTMLVideoElement | SVGImageElement | undefined {
  if (isSvgImageElement(rawTarget)) return rawTarget;
  if (rawTarget instanceof HTMLSourceElement) {
    const parent = rawTarget.parentElement;
    if (parent instanceof HTMLVideoElement) return parent;
    if (parent?.tagName === "PICTURE") {
      const img = parent.querySelector("img");
      return img instanceof HTMLImageElement ? img : undefined;
    }
    return undefined;
  }
  return rawTarget instanceof HTMLImageElement ||
    rawTarget instanceof HTMLVideoElement
    ? rawTarget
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

// Detect newly lowered min-size threshold requiring fresh media discovery passes
function crossedGateThreshold(
  prev: GazeGuardSettings,
  next: GazeGuardSettings,
): boolean {
  return next.minMediaSizePx < prev.minMediaSizePx;
}

function extractYouTubeVideoId(pageHref: string): string | undefined {
  try {
    const parsed = new URL(pageHref);
    const host = parsed.hostname.toLowerCase();
    if (host !== "youtube.com" && !host.endsWith(".youtube.com")) {
      return undefined;
    }
    const vParam = parsed.searchParams.get("v");
    if (vParam && /^[\w-]{6,15}$/.test(vParam)) return vParam;
    const shortsMatch = /^\/shorts\/([\w-]{6,15})/.exec(parsed.pathname);
    return shortsMatch?.[1];
  } catch {
    return undefined;
  }
}

// Collect normalized cache keys from nearby posters and YouTube watch/shorts thumbnail URLs
export function collectVideoPreDetectKeys(
  video: HTMLVideoElement,
  pageHref: string,
): string[] {
  const keys = new Set<string>();
  const poster = findSiblingPosterUrl(video);
  if (poster) keys.add(getImageCacheKey(poster));
  const ytId = extractYouTubeVideoId(pageHref);
  if (ytId) {
    for (const variant of [
      "hq720.jpg",
      "hqdefault.jpg",
      "mqdefault.jpg",
      "sddefault.jpg",
      "maxresdefault.jpg",
      "oardefault.jpg",
    ]) {
      keys.add(getImageCacheKey(`https://i.ytimg.com/vi/${ytId}/${variant}`));
    }
  }
  return [...keys];
}

// Check whether a message sender belongs to this extension runtime
export function isOwnExtensionSender(sender: unknown): boolean {
  const senderId = (sender as { id?: string } | undefined)?.id;
  return senderId === browser.runtime.id;
}

// Coalesce video pre-detection cache lookup before invoking seed callback
export function findVideoPreDetectHit<T>(
  video: HTMLVideoElement,
  pageHref: string,
  lookup: (key: string) => T | undefined,
): T | undefined {
  for (const key of collectVideoPreDetectKeys(video, pageHref)) {
    const cached = lookup(key);
    if (cached !== undefined) return cached;
  }
  return undefined;
}

export function shouldResetVideosForSettings(
  prev: GazeGuardSettings,
  next: GazeGuardSettings,
): boolean {
  return (
    prev.blurMode !== next.blurMode ||
    prev.blurFemaleFaces !== next.blurFemaleFaces ||
    prev.blurMaleFaces !== next.blurMaleFaces ||
    prev.blurNsfw !== next.blurNsfw ||
    prev.blurVideos !== next.blurVideos
  );
}

const DETECTION_STAGE_KEYS: readonly BooleanSettingKey[] = [
  "blurFemaleFaces",
  "blurMaleFaces",
  "blurNsfw",
];

function droppedShortCircuitedStage(
  prev: GazeGuardSettings,
  next: GazeGuardSettings,
): boolean {
  const hasRemainingStage = DETECTION_STAGE_KEYS.some((key) =>
    getBooleanSetting(next, key),
  );
  return (
    hasRemainingStage &&
    DETECTION_STAGE_KEYS.some(
      (key) => getBooleanSetting(prev, key) && !getBooleanSetting(next, key),
    )
  );
}

// Check whether a media attribute mutation requires responsive srcset re-resolution
export function isResponsiveImageMutation(
  target: HTMLImageElement,
  attributeName: MutationRecord["attributeName"],
): boolean {
  return (
    attributeName === "srcset" ||
    attributeName === "sizes" ||
    attributeName === "media" ||
    attributeName === "type" ||
    (attributeName === "src" &&
      (Boolean(target.srcset) || target.parentElement?.tagName === "PICTURE"))
  );
}

export function getAncestorOriginList(): string[] {
  try {
    return [...globalThis.location.ancestorOrigins];
  } catch {
    return [];
  }
}

// Mutation attributes watched for media source changes and style/class rescans
const MEDIA_ONLY_MUTATION_FILTER = [
  "src",
  "srcset",
  "media",
  "sizes",
  "type",
  "poster",
  "href",
  "xlink:href",
];

const FULL_MUTATION_FILTER = [...MEDIA_ONLY_MUTATION_FILTER, "style", "class"];

export const CONTENT_MUTATION_OPTIONS: MutationObserverInit = {
  childList: true,
  subtree: true,
  attributes: true,
  attributeOldValue: true,
  attributeFilter: FULL_MUTATION_FILTER,
};

const MEDIA_ONLY_MUTATION_OPTIONS: MutationObserverInit = {
  childList: true,
  subtree: true,
  attributes: true,
  attributeOldValue: true,
  attributeFilter: MEDIA_ONLY_MUTATION_FILTER,
};

export function getContentMutationOptions(
  blurBackgrounds: boolean,
): MutationObserverInit {
  return blurBackgrounds
    ? CONTENT_MUTATION_OPTIONS
    : MEDIA_ONLY_MUTATION_OPTIONS;
}

// Keep empty-src lazy images unchecked while clearing skippable SVG and inline backgrounds
export function isUnloadedZeroImage(
  element: MediaElement,
  width: number,
  height: number,
): boolean {
  return (
    element instanceof HTMLImageElement &&
    !element.complete &&
    (width === 0 || height === 0)
  );
}

// Keep empty-src lazy images unchecked while marking container/SVG/inline misses checked
export function handleMissingStaticPayload(
  element: MediaElement,
  markChecked: (el: MediaElement) => void,
): void {
  if (element instanceof HTMLImageElement) {
    const src = element.currentSrc || element.src;
    if (src && element.complete) markChecked(element);
    return;
  }
  if (element instanceof HTMLVideoElement) return;
  markChecked(element);
}

// Re-arm pending blur or clear signatures on mutated images inside content script
export function resolveMutatedImageSrc(target: HTMLImageElement): string {
  const usesCandidates =
    Boolean(target.srcset) || target.parentElement?.tagName === "PICTURE";
  return usesCandidates
    ? target.currentSrc || target.src
    : target.src || target.currentSrc;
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

  // Enabling a new detection toggle invalidates previously clean verdicts
  return RESCAN_BOOLEAN_KEYS.some(
    (key) => !getBooleanSetting(prev, key) && getBooleanSetting(next, key),
  );
}
