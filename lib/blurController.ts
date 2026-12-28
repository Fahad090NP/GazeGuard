// Full-element blur, Shadow DOM styling, fullscreen-safe region overlays, and reveal state.

import {
  buildBlurCss,
  buildPreloadSelector,
  type CachedObjectBoxStyle,
  CLASS_BLUR,
  CLASS_HOVER_ENABLED,
  CLASS_PENDING,
  CLASS_REGION_BLUR,
  CLASS_REGION_OVERLAY,
  CLASS_REVEALED,
  computeRenderedContentBox,
  mergeOverlappingRegions,
  OVERLAY_ROOT_ID,
  type PixelRect,
  PRELOAD_STYLE_ID,
  STYLE_ID,
} from "./blurStyles.ts";
import { evaluatePrediction } from "./classifier.ts";
import { OVERLAY_TOKENS } from "./config.ts";
import { DEFAULT_SETTINGS } from "./constants.ts";
import type {
  DetectionDecision,
  GazeGuardSettings,
  NormalizedBox,
  RawPrediction,
} from "./types.ts";

export {
  buildPreloadSelector,
  computeRenderedContentBox,
  mergeOverlappingRegions,
  OVERLAY_ROOT_ID,
  CLASS_REGION_OVERLAY,
} from "./blurStyles.ts";

const PRUNE_THRESHOLD = 250;
const CLIP_OVERFLOW_MODES = new Set(["hidden", "clip", "scroll", "auto"]);

interface RegionRecord {
  regions: NormalizedBox[];
  overlays: HTMLDivElement[];
}

// Weak and bounded registries tracking blurred elements, Shadow DOMs, and fullscreen fallbacks
const rawPredictions = new WeakMap<HTMLElement, RawPrediction>();
const trackedElements = new Set<HTMLElement>();
const trackedShadowRoots = new Set<ShadowRoot>();
const regionRecords = new Map<HTMLElement, RegionRecord>();
const fullscreenFallbackVideos = new Set<HTMLVideoElement>();
const hoverAttached = new WeakSet<HTMLElement>();
const hoverTimers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();
const clipAncestorsCache = new WeakMap<HTMLElement, HTMLElement[]>();
let objectFitCache = new WeakMap<HTMLElement, CachedObjectBoxStyle>();

let activeHoverDelayMs = 650;
let activeRevealOnHover = true;
let latestCssText = "";
let trackedAddsSincePrune = 0;
let syncRafId = 0;
let listenersAttached = false;
let resizeObserver: ResizeObserver | undefined;
let overlayRoot: HTMLDivElement | undefined;

// Mount overlays inside non-replaced fullscreen containers (videos use native fallback below)
function getOverlayHost(): HTMLElement {
  const fs = document.fullscreenElement;
  if (fs instanceof HTMLElement && !(fs instanceof HTMLVideoElement)) {
    return fs;
  }
  return document.documentElement;
}

function getOverlayRoot(): HTMLDivElement {
  const host = getOverlayHost();
  if (overlayRoot?.isConnected) {
    if (overlayRoot.parentElement !== host) host.append(overlayRoot);
    return overlayRoot;
  }
  const existing = document.querySelector(`#${OVERLAY_ROOT_ID}`);
  overlayRoot =
    existing instanceof HTMLDivElement
      ? existing
      : document.createElement("div");
  overlayRoot.id = OVERLAY_ROOT_ID;
  host.append(overlayRoot);
  return overlayRoot;
}

// Walk across open ShadowRoot host boundaries so overlays clip cleanly inside shadow trees
function nextAncestorElement(node: Element): HTMLElement | undefined {
  if (node.parentElement) return node.parentElement;
  const root = node.getRootNode();
  if (root instanceof ShadowRoot && root.host instanceof HTMLElement) {
    return root.host;
  }
  return undefined;
}

function findClipAncestors(element: HTMLElement): HTMLElement[] {
  const cached = clipAncestorsCache.get(element);
  if (cached) return cached;

  const ancestors: HTMLElement[] = [];
  let parent = nextAncestorElement(element);
  for (let depth = 0; parent && depth < 24; depth += 1) {
    const style = getComputedStyle(parent);
    if (
      CLIP_OVERFLOW_MODES.has(style.overflowX) ||
      CLIP_OVERFLOW_MODES.has(style.overflowY)
    ) {
      ancestors.push(parent);
    }
    parent = nextAncestorElement(parent);
  }
  clipAncestorsCache.set(element, ancestors);
  return ancestors;
}

// Clip against overflow ancestors inside the active fullscreen subtree only
function getVisibleClipRect(element: HTMLElement, rect: DOMRect): PixelRect {
  let left = Math.max(0, rect.left);
  let top = Math.max(0, rect.top);
  let right = Math.min(window.innerWidth, rect.right);
  let bottom = Math.min(window.innerHeight, rect.bottom);
  const fsEl = document.fullscreenElement;

  for (const parent of findClipAncestors(element)) {
    if (fsEl && !fsEl.contains(parent)) break;
    const pRect = parent.getBoundingClientRect();
    left = Math.max(left, pRect.left);
    top = Math.max(top, pRect.top);
    right = Math.min(right, pRect.right);
    bottom = Math.min(bottom, pRect.bottom);
  }

  return {
    left,
    top,
    width: Math.max(0, right - left),
    height: Math.max(0, bottom - top),
  };
}

// Hide overlays when hidden by CSS visibility, offscreen, native-video fullscreen, or revealed
function isElementHiddenForOverlay(
  element: HTMLElement,
  rect: DOMRect,
  clipRect: PixelRect,
): boolean {
  const invisible = !element.checkVisibility({ checkVisibilityCSS: true });
  const offscreen =
    rect.width < 8 ||
    rect.height < 8 ||
    clipRect.width < 6 ||
    clipRect.height < 6;
  const isNativeFsVideo =
    element instanceof HTMLVideoElement &&
    document.fullscreenElement === element;
  return (
    invisible ||
    offscreen ||
    isNativeFsVideo ||
    element.classList.contains(CLASS_REVEALED) ||
    element.dataset["ggHoverRevealed"] === "true"
  );
}

interface OverlayMeasurement {
  element: HTMLElement;
  record: RegionRecord;
  rect: DOMRect;
  contentRect: PixelRect;
  clipRect: PixelRect;
  hidden: boolean;
}

function hideOverlays(record: RegionRecord): void {
  for (const overlay of record.overlays) {
    if (overlay.style.display !== "none") overlay.style.display = "none";
  }
}

function isOutsideViewport(
  rect: DOMRect,
  viewportWidth: number,
  viewportHeight: number,
): boolean {
  return (
    rect.width < 8 ||
    rect.height < 8 ||
    rect.bottom < 0 ||
    rect.top > viewportHeight ||
    rect.right < 0 ||
    rect.left > viewportWidth
  );
}

// Compute the actual rendered media bounds for both images and videos with object-fit
function resolveMediaContentRect(
  element: HTMLElement,
  rect: DOMRect,
): PixelRect {
  let intrinsicW = 0;
  let intrinsicH = 0;
  if (element instanceof HTMLImageElement) {
    intrinsicW = element.naturalWidth;
    intrinsicH = element.naturalHeight;
  } else if (element instanceof HTMLVideoElement) {
    intrinsicW = element.videoWidth;
    intrinsicH = element.videoHeight;
  } else {
    return rect;
  }

  let fitStyle = objectFitCache.get(element);
  if (fitStyle === undefined) {
    const computed = getComputedStyle(element);
    fitStyle = {
      fit: computed.objectFit || "contain",
      position: computed.objectPosition || "50% 50%",
    };
    objectFitCache.set(element, fitStyle);
  }
  return computeRenderedContentBox(rect, intrinsicW, intrinsicH, fitStyle);
}

// Position each overlay within the element's rendered and clipped bounds
function positionRegionRecord(item: OverlayMeasurement): void {
  const clipRight = item.clipRect.left + item.clipRect.width;
  const clipBottom = item.clipRect.top + item.clipRect.height;

  for (const [index, overlay] of item.record.overlays.entries()) {
    const box = item.record.regions.at(index);
    if (!box) continue;
    if (item.hidden) {
      if (overlay.style.display !== "none") overlay.style.display = "none";
      continue;
    }

    const rawLeft = item.contentRect.left + box.x * item.contentRect.width;
    const rawTop = item.contentRect.top + box.y * item.contentRect.height;
    const rawRight = rawLeft + Math.max(12, box.width * item.contentRect.width);
    const rawBottom =
      rawTop + Math.max(12, box.height * item.contentRect.height);

    const left = Math.max(rawLeft, item.clipRect.left);
    const top = Math.max(rawTop, item.clipRect.top);
    const right = Math.min(rawRight, clipRight);
    const bottom = Math.min(rawBottom, clipBottom);
    const width = right - left;
    const height = bottom - top;
    if (width < 6 || height < 6) {
      if (overlay.style.display !== "none") overlay.style.display = "none";
      continue;
    }

    if (overlay.style.display !== "block") overlay.style.display = "block";
    overlay.style.transform = `translate3d(${String(Math.round(left))}px, ${String(Math.round(top))}px, 0)`;
    overlay.style.width = `${String(Math.round(width))}px`;
    overlay.style.height = `${String(Math.round(height))}px`;
  }
}

const overlayMeasurements: OverlayMeasurement[] = [];

// Batch all DOM geometry reads before style writes to prevent layout thrashing
function syncAllOverlays(): void {
  syncRafId = 0;
  if (regionRecords.size === 0) return;
  const viewportWidth = window.innerWidth;
  const viewportHeight = window.innerHeight;
  const measurements = overlayMeasurements;
  measurements.length = 0;

  for (const [element, record] of regionRecords) {
    if (!element.isConnected) {
      clearRegionOverlays(element);
      continue;
    }
    const rect = element.getBoundingClientRect();

    // Reject off-screen records before clip, visibility, and object-fit reads
    if (isOutsideViewport(rect, viewportWidth, viewportHeight)) {
      hideOverlays(record);
      continue;
    }
    const clipRect = getVisibleClipRect(element, rect);
    const contentRect = resolveMediaContentRect(element, rect);
    measurements.push({
      element,
      record,
      rect,
      contentRect,
      clipRect,
      hidden: isElementHiddenForOverlay(element, rect, clipRect),
    });
  }

  for (const item of measurements) {
    positionRegionRecord(item);
  }
}

function scheduleOverlaySync(): void {
  if (syncRafId !== 0) return;
  syncRafId = requestAnimationFrame(syncAllOverlays);
}

// Re-sync overlays whenever DOM nodes are removed so closed modals never leave ghost blurs
export function syncOnDomRemoval(): void {
  if (regionRecords.size > 0) scheduleOverlaySync();
}

// Keep native <video> fullscreen blurred via filter fallback and reparent custom fullscreen hosts
function syncFullscreenVideoFallbacks(): void {
  const fs = document.fullscreenElement;
  for (const video of fullscreenFallbackVideos) {
    if (video !== fs) {
      fullscreenFallbackVideos.delete(video);
      if (regionRecords.has(video)) video.classList.remove(CLASS_BLUR);
    }
  }
  if (fs instanceof HTMLVideoElement && regionRecords.has(fs)) {
    fullscreenFallbackVideos.add(fs);
    fs.classList.add(CLASS_BLUR);
  }
}

function handleFullscreenChange(): void {
  objectFitCache = new WeakMap();
  syncFullscreenVideoFallbacks();
  if (overlayRoot?.isConnected) {
    const host = getOverlayHost();
    if (overlayRoot.parentElement !== host) host.append(overlayRoot);
  }
  scheduleOverlaySync();
}

function handleResizeChange(): void {
  objectFitCache = new WeakMap();
  scheduleOverlaySync();
}

function ensureOverlayListeners(): void {
  if (listenersAttached) return;
  listenersAttached = true;
  globalThis.addEventListener("scroll", scheduleOverlaySync, {
    passive: true,
    capture: true,
  });
  globalThis.addEventListener("resize", handleResizeChange, { passive: true });
  document.addEventListener("fullscreenchange", handleFullscreenChange);
  resizeObserver = new ResizeObserver(handleResizeChange);
}

function clearRegionOverlays(element: HTMLElement): void {
  const existing = regionRecords.get(element);
  if (existing) {
    for (const overlay of existing.overlays) {
      overlay.remove();
    }
    regionRecords.delete(element);
  }
  if (element instanceof HTMLVideoElement) {
    fullscreenFallbackVideos.delete(element);
  }
  resizeObserver?.unobserve(element);
  element.classList.remove(CLASS_REGION_BLUR);
  delete element.dataset["ggHoverRevealed"];
}

// Delay hover-reveal on region overlays and re-hide immediately on leave
function attachHoverListeners(element: HTMLElement): void {
  if (hoverAttached.has(element)) return;
  hoverAttached.add(element);

  element.addEventListener("mouseenter", () => {
    if (!activeRevealOnHover || !regionRecords.has(element)) return;
    const prevTimer = hoverTimers.get(element);
    if (prevTimer) clearTimeout(prevTimer);
    const timer = setTimeout(() => {
      element.dataset["ggHoverRevealed"] = "true";
      scheduleOverlaySync();
    }, activeHoverDelayMs);
    hoverTimers.set(element, timer);
  });

  element.addEventListener("mouseleave", () => {
    const prevTimer = hoverTimers.get(element);
    if (prevTimer) clearTimeout(prevTimer);
    hoverTimers.delete(element);
    if (element.dataset["ggHoverRevealed"]) {
      delete element.dataset["ggHoverRevealed"];
      scheduleOverlaySync();
    }
  });
}

// Create and mount merged fixed-position region overlays for one media element
function applyRegionOverlays(
  element: HTMLElement,
  regions: NormalizedBox[],
): void {
  ensureOverlayListeners();
  clearRegionOverlays(element);

  const mergedRegions = mergeOverlappingRegions(regions);
  const root = getOverlayRoot();
  const overlays = mergedRegions.map(() => {
    const overlay = document.createElement("div");
    overlay.className = CLASS_REGION_OVERLAY;
    root.append(overlay);
    return overlay;
  });

  regionRecords.set(element, { regions: mergedRegions, overlays });
  element.classList.add(CLASS_REGION_BLUR);
  if (
    element instanceof HTMLVideoElement &&
    document.fullscreenElement === element
  ) {
    fullscreenFallbackVideos.add(element);
    element.classList.add(CLASS_BLUR);
  }
  resizeObserver?.observe(element);
  attachHoverListeners(element);
  scheduleOverlaySync();
}

function syncStyleElement(container: ParentNode, cssText: string): void {
  let style = container.querySelector(`#${STYLE_ID}`);
  if (!(style instanceof HTMLStyleElement)) {
    style = document.createElement("style");
    style.id = STYLE_ID;
    container.append(style);
  }
  if (style.textContent !== cssText) {
    style.textContent = cssText;
  }
}

// Register an open ShadowRoot so blur, pending, and reveal CSS rules work inside Shadow DOM
export function registerShadowRoot(shadow: ShadowRoot): void {
  if (trackedShadowRoots.has(shadow)) return;
  trackedShadowRoots.add(shadow);
  if (latestCssText) {
    syncStyleElement(shadow, latestCssText);
  }
}

// Inject synchronous document_start CSS with animation-driven filter so the 6.5s failsafe works
export function injectPreloadBlurCss(): void {
  const root = document.documentElement;
  if (document.querySelector(`#${PRELOAD_STYLE_ID}`)) return;
  const style = document.createElement("style");
  style.id = PRELOAD_STYLE_ID;
  const gray = DEFAULT_SETTINGS.grayscale ? " grayscale(100%)" : "";
  const blur = `blur(${String(DEFAULT_SETTINGS.blurRadiusPx)}px)${gray}`;
  style.textContent = `@keyframes gg-preload-safe{0%,94%{filter:${blur};}100%{filter:none;}}${buildPreloadSelector(DEFAULT_SETTINGS).replaceAll("\n", ",")}{animation:gg-preload-safe ${OVERLAY_TOKENS.failsafeDuration} linear forwards !important;}`;
  root.append(style);
}

export function removePreloadBlurCss(): void {
  document.querySelector(`#${PRELOAD_STYLE_ID}`)?.remove();
}

export function markElementChecked(element: HTMLElement): void {
  element.dataset["ggChecked"] = "1";
}

// Inject or update the page and Shadow DOM stylesheets without mutating inline styles
export function syncBlurStyles(
  settings: GazeGuardSettings,
  activeForSite = true,
): void {
  activeHoverDelayMs = settings.hoverDelayMs;
  activeRevealOnHover = settings.revealOnHover;
  removePreloadBlurCss();

  const root = document.documentElement;
  root.classList.toggle(CLASS_HOVER_ENABLED, settings.revealOnHover);

  latestCssText = buildBlurCss(settings, activeForSite);
  syncStyleElement(document.querySelector("head") ?? root, latestCssText);

  for (const shadow of trackedShadowRoots) {
    if (!shadow.host.isConnected) {
      trackedShadowRoots.delete(shadow);
      continue;
    }
    syncStyleElement(shadow, latestCssText);
  }
}

export function markPendingBlur(
  element: HTMLElement,
  settings: GazeGuardSettings,
): void {
  if (settings.blurryStart && !element.classList.contains(CLASS_REVEALED)) {
    element.classList.add(CLASS_PENDING);
  }
}

export function clearBlur(element: HTMLElement): void {
  element.classList.remove(CLASS_BLUR, CLASS_PENDING);
  clearRegionOverlays(element);
  delete element.dataset["ggReason"];
  element.dataset["ggChecked"] = "1";
}

// Reset all blur, reveal, and checked markers when an SPA recycles an img or video element
export function resetElementBlurState(element: HTMLElement): void {
  element.classList.remove(CLASS_BLUR, CLASS_PENDING, CLASS_REVEALED);
  clearRegionOverlays(element);
  delete element.dataset["ggReason"];
  delete element.dataset["ggChecked"];
}

// Periodically evict detached nodes so infinite-scroll SPAs never leak memory
function pruneDetachedTracked(): void {
  trackedAddsSincePrune += 1;
  if (trackedElements.size < PRUNE_THRESHOLD || trackedAddsSincePrune < 64) {
    return;
  }
  trackedAddsSincePrune = 0;
  for (const element of trackedElements) {
    if (!element.isConnected) {
      trackedElements.delete(element);
      clearRegionOverlays(element);
    }
  }
}

// Apply targeted region overlays when provided or rock-solid full-element blur otherwise
export function applyDecision(
  element: HTMLElement,
  decision: DetectionDecision,
  raw?: RawPrediction,
): void {
  trackedElements.add(element);
  pruneDetachedTracked();
  if (raw) {
    rawPredictions.set(element, raw);
  }
  element.classList.remove(CLASS_PENDING);
  element.dataset["ggChecked"] = "1";

  if (!decision.shouldBlur) {
    clearBlur(element);
    return;
  }

  element.dataset["ggReason"] = decision.reason;
  if (
    decision.reason === "face" &&
    decision.regions &&
    decision.regions.length > 0
  ) {
    element.classList.remove(CLASS_BLUR);
    applyRegionOverlays(element, decision.regions);
    return;
  }

  clearRegionOverlays(element);
  element.classList.add(CLASS_BLUR);
}

// Find the closest blurred element along a click's composedPath, including inside Shadow DOM
export function findBlurredTarget(event: Event): HTMLElement | undefined {
  for (const node of event.composedPath()) {
    if (!(node instanceof HTMLElement)) continue;
    if (
      node.classList.contains(CLASS_BLUR) ||
      node.classList.contains(CLASS_REGION_BLUR)
    ) {
      return node;
    }
  }
  return undefined;
}

export function toggleManualReveal(element: HTMLElement): boolean {
  const isBlurred =
    element.classList.contains(CLASS_BLUR) ||
    element.classList.contains(CLASS_REGION_BLUR);
  if (!isBlurred) return false;
  element.classList.toggle(CLASS_REVEALED);
  scheduleOverlaySync();
  return true;
}

function isMediaTypeEnabled(
  element: HTMLElement,
  settings: GazeGuardSettings,
): boolean {
  if (element instanceof HTMLVideoElement) return settings.blurVideos;
  if (
    element instanceof HTMLImageElement ||
    element instanceof HTMLCanvasElement
  ) {
    return settings.blurImages;
  }
  return settings.blurImages && settings.blurBackgrounds;
}

// Re-evaluate all previously scanned elements when settings change without re-running ML
export function reevaluateTrackedElements(
  settings: GazeGuardSettings,
  activeForSite: boolean,
): void {
  syncBlurStyles(settings, activeForSite);

  for (const element of trackedElements) {
    if (!element.isConnected) {
      trackedElements.delete(element);
      clearRegionOverlays(element);
      continue;
    }
    if (!activeForSite || !isMediaTypeEnabled(element, settings)) {
      clearBlur(element);
      continue;
    }

    // Re-run policy evaluation in memory using cached raw model predictions
    const raw = rawPredictions.get(element);
    if (raw) {
      applyDecision(element, evaluatePrediction(raw, settings));
    }
  }
}
