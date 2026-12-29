// Full-element blur, text-safe background covers, Shadow DOM styling, region overlays, and reveal.

import {
  buildBlurCss,
  buildPreloadCssText,
  CLASS_BG_COVER,
  CLASS_BLUR,
  CLASS_HOVER_IMG,
  CLASS_HOVER_VID,
  CLASS_PENDING,
  CLASS_REGION_BLUR,
  CLASS_REGION_OVERLAY,
  CLASS_REVEALED,
  computeRenderedContentBox,
  extractOverlayStyleMeta,
  insetPixelRect,
  mergeOverlappingRegions,
  OVERLAY_ROOT_ID,
  type OverlayStyleMeta,
  type PixelRect,
  PRELOAD_STYLE_ID,
  STYLE_ID,
} from "./blurStyles.ts";
import { evaluatePrediction } from "./classifier.ts";
import {
  getShadowRoot,
  isDirectMediaElement,
  isSvgImageElement,
  type MediaElement,
} from "./domScanner.ts";
import {
  type CachedPrediction,
  isCachedPredictionSufficient,
} from "./predictionStore.ts";
import type {
  DetectionDecision,
  GazeGuardSettings,
  NormalizedBox,
  RawPrediction,
} from "./types.ts";

// Re-export pure style builders and geometry helpers for callers and tests
export {
  buildPreloadSelector,
  CLASS_BG_COVER,
  CLASS_REGION_OVERLAY,
  computeRenderedContentBox,
  mergeOverlappingRegions,
  OVERLAY_ROOT_ID,
} from "./blurStyles.ts";

const PRUNE_THRESHOLD = 250;
const CLIP_OVERFLOW_MODES = new Set(["hidden", "clip", "scroll", "auto"]);

interface RegionRecord {
  regions: NormalizedBox[];
  overlays: HTMLDivElement[];
}

// Weak and bounded registries tracking blurred elements, Shadow DOMs, and fullscreen fallbacks
const trackedPredictions = new WeakMap<MediaElement, CachedPrediction>();
const trackedElements = new Set<MediaElement>();
const trackedShadowRoots = new Set<ShadowRoot>();
const regionRecords = new Map<MediaElement, RegionRecord>();
const fullscreenFallbackVideos = new Set<HTMLVideoElement>();
const hoverAttached = new WeakSet<MediaElement>();
const hoverTimers = new WeakMap<MediaElement, ReturnType<typeof setTimeout>>();
let clipAncestorsCache = new WeakMap<MediaElement, HTMLElement[]>();
let objectFitCache = new WeakMap<MediaElement, OverlayStyleMeta>();

let activeHoverDelayMs = 650;
let activeRevealImages = false;
let activeRevealVideos = false;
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

function findClipAncestors(element: MediaElement): HTMLElement[] {
  const cached = clipAncestorsCache.get(element);
  if (cached) return cached;

  const ancestors: HTMLElement[] = [];
  let parent = nextAncestorElement(element);
  for (let depth = 0; parent && depth < 48; depth += 1) {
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
function getVisibleClipRect(element: MediaElement, rect: DOMRect): PixelRect {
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
  element: MediaElement,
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

// Compute rendered media bounds accounting for object-fit, border/padding, and horizontal mirror
function resolveMediaContentRect(
  element: MediaElement,
  rect: DOMRect,
): { contentRect: PixelRect; mirroredX: boolean } {
  let intrinsicW = 0;
  let intrinsicH = 0;
  if (element instanceof HTMLImageElement) {
    intrinsicW = element.naturalWidth;
    intrinsicH = element.naturalHeight;
  } else if (element instanceof HTMLVideoElement) {
    intrinsicW = element.videoWidth;
    intrinsicH = element.videoHeight;
  } else {
    return { contentRect: rect, mirroredX: false };
  }

  let meta = objectFitCache.get(element);
  if (meta === undefined) {
    meta = extractOverlayStyleMeta(getComputedStyle(element));
    objectFitCache.set(element, meta);
  }
  return {
    contentRect: computeRenderedContentBox(
      insetPixelRect(rect, meta),
      intrinsicW,
      intrinsicH,
      meta,
    ),
    mirroredX: meta.mirroredX,
  };
}

interface OverlayMeasurement {
  element: MediaElement;
  record: RegionRecord;
  rect: DOMRect;
  contentRect: PixelRect;
  clipRect: PixelRect;
  mirroredX: boolean;
  hidden: boolean;
}

function positionSingleOverlay(
  overlay: HTMLDivElement,
  box: NormalizedBox,
  item: OverlayMeasurement,
): void {
  if (item.hidden) {
    if (overlay.style.display !== "none") overlay.style.display = "none";
    return;
  }
  const clipRight = item.clipRect.left + item.clipRect.width;
  const clipBottom = item.clipRect.top + item.clipRect.height;
  const mappedX = item.mirroredX ? 1 - box.x - box.width : box.x;
  const rawW = box.width * item.contentRect.width;
  const rawH = box.height * item.contentRect.height;
  const widthTarget = Math.max(12, rawW);
  const heightTarget = Math.max(12, rawH);
  const rawLeft =
    item.contentRect.left +
    mappedX * item.contentRect.width -
    (widthTarget - rawW) * 0.5;
  const rawTop =
    item.contentRect.top +
    box.y * item.contentRect.height -
    (heightTarget - rawH) * 0.5;

  const left = Math.max(rawLeft, item.clipRect.left);
  const top = Math.max(rawTop, item.clipRect.top);
  const width = Math.min(rawLeft + widthTarget, clipRight) - left;
  const height = Math.min(rawTop + heightTarget, clipBottom) - top;
  if (width < 6 || height < 6) {
    if (overlay.style.display !== "none") overlay.style.display = "none";
    return;
  }
  if (overlay.style.display !== "block") overlay.style.display = "block";
  overlay.style.transform = `translate3d(${left.toFixed(2)}px, ${top.toFixed(2)}px, 0)`;
  overlay.style.width = `${width.toFixed(2)}px`;
  overlay.style.height = `${height.toFixed(2)}px`;
}

// Position each overlay within the element's rendered, mirrored, and clipped bounds
function positionRegionRecord(item: OverlayMeasurement): void {
  for (const [index, overlay] of item.record.overlays.entries()) {
    const box = item.record.regions.at(index);
    if (box) positionSingleOverlay(overlay, box, item);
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
    const { contentRect, mirroredX } = resolveMediaContentRect(element, rect);
    measurements.push({
      element,
      record,
      rect,
      contentRect,
      clipRect,
      mirroredX,
      hidden: isElementHiddenForOverlay(element, rect, clipRect),
    });
  }

  for (const item of measurements) {
    positionRegionRecord(item);
  }
  measurements.length = 0;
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
  clipAncestorsCache = new WeakMap();
  syncFullscreenVideoFallbacks();
  if (overlayRoot?.isConnected) {
    const host = getOverlayHost();
    if (overlayRoot.parentElement !== host) host.append(overlayRoot);
  }
  scheduleOverlaySync();
}

// Invalidate only resized elements to avoid nuking global geometry caches per animation tick
function handleResizeChange(entries?: readonly ResizeObserverEntry[]): void {
  if (entries && entries.length > 0) {
    for (const entry of entries) {
      const target = entry.target as MediaElement;
      objectFitCache.delete(target);
      clipAncestorsCache.delete(target);
    }
  } else {
    objectFitCache = new WeakMap();
    clipAncestorsCache = new WeakMap();
  }
  scheduleOverlaySync();
}

function ensureOverlayListeners(): void {
  if (listenersAttached) return;
  listenersAttached = true;
  globalThis.addEventListener("scroll", scheduleOverlaySync, {
    passive: true,
    capture: true,
  });
  globalThis.addEventListener(
    "resize",
    () => {
      handleResizeChange();
    },
    { passive: true },
  );
  document.addEventListener("fullscreenchange", handleFullscreenChange);
  resizeObserver = new ResizeObserver((entries) => {
    handleResizeChange(entries);
  });
}

function clearRegionOverlays(element: MediaElement): void {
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

// Delay hover-reveal on region overlays and text-safe background covers, re-hiding on leave
function attachHoverListeners(element: MediaElement): void {
  if (hoverAttached.has(element)) return;
  hoverAttached.add(element);

  element.addEventListener("mouseenter", () => {
    const usesJsHover =
      regionRecords.has(element) || element.classList.contains(CLASS_BG_COVER);
    const hoverAllowed =
      element instanceof HTMLVideoElement
        ? activeRevealVideos
        : activeRevealImages;
    if (!hoverAllowed || !usesJsHover) return;
    const prevTimer = hoverTimers.get(element);
    if (prevTimer) clearTimeout(prevTimer);
    const timer = setTimeout(() => {
      const stillAllowed =
        element instanceof HTMLVideoElement
          ? activeRevealVideos
          : activeRevealImages;
      if (!stillAllowed || !element.isConnected) return;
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

// Reuse overlay nodes across decisions so updated boxes never flash or remount
function syncOverlayNodes(
  root: HTMLElement,
  previous: readonly HTMLDivElement[],
  count: number,
): HTMLDivElement[] {
  const overlays: HTMLDivElement[] = [];
  for (let index = 0; index < count; index += 1) {
    const overlay = previous.at(index) ?? document.createElement("div");
    if (!overlay.isConnected) {
      overlay.className = CLASS_REGION_OVERLAY;
      root.append(overlay);
    }
    overlays.push(overlay);
  }
  for (let index = count; index < previous.length; index += 1) {
    previous.at(index)?.remove();
  }
  return overlays;
}

// Create and mount merged fixed-position region overlays for one media element
function applyRegionOverlays(
  element: MediaElement,
  regions: NormalizedBox[],
): void {
  ensureOverlayListeners();
  if (element instanceof HTMLVideoElement) {
    fullscreenFallbackVideos.delete(element);
  }
  resizeObserver?.unobserve(element);

  const mergedRegions = mergeOverlappingRegions(regions);
  const root = getOverlayRoot();
  const previous = regionRecords.get(element)?.overlays ?? [];
  const overlays = syncOverlayNodes(root, previous, mergedRegions.length);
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

// Register a ShadowRoot so blur, pending, and reveal CSS rules work inside Shadow DOM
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
  if (!(root instanceof HTMLElement)) return;
  if (document.querySelector(`#${PRELOAD_STYLE_ID}`)) return;
  const css = buildPreloadCssText();
  if (!css) return;
  const style = document.createElement("style");
  style.id = PRELOAD_STYLE_ID;
  style.textContent = css;
  root.append(style);
}

export function removePreloadBlurCss(): void {
  document.querySelector(`#${PRELOAD_STYLE_ID}`)?.remove();
}

export function markElementChecked(element: MediaElement): void {
  element.dataset["ggChecked"] = "1";
}

// Inject or update the page and Shadow DOM stylesheets before removing preload CSS (zero gap)
export function syncBlurStyles(
  settings: GazeGuardSettings,
  activeForSite = true,
): void {
  activeHoverDelayMs = settings.hoverDelayMs;
  activeRevealImages = settings.revealImagesOnHover;
  activeRevealVideos = settings.revealVideosOnHover;

  const root = document.documentElement;
  if (root instanceof HTMLElement) {
    root.classList.toggle(CLASS_HOVER_IMG, settings.revealImagesOnHover);
    root.classList.toggle(CLASS_HOVER_VID, settings.revealVideosOnHover);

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
  removePreloadBlurCss();
}

export function markPendingBlur(
  element: MediaElement,
  settings: GazeGuardSettings,
): void {
  if (settings.blurryStart && !element.classList.contains(CLASS_REVEALED)) {
    element.classList.add(CLASS_PENDING);
  }
}

export function clearBlur(element: MediaElement): void {
  element.classList.remove(CLASS_BLUR, CLASS_BG_COVER, CLASS_PENDING);
  clearRegionOverlays(element);
  delete element.dataset["ggReason"];
  element.dataset["ggChecked"] = "1";
}

// Reset all blur, reveal, and checked markers when an SPA recycles an img or video element
export function resetElementBlurState(element: MediaElement): void {
  element.classList.remove(
    CLASS_BLUR,
    CLASS_BG_COVER,
    CLASS_PENDING,
    CLASS_REVEALED,
  );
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

// Cover CSS background containers with children/text using a gradient so foreground text stays readable
function shouldUseBackgroundCover(element: MediaElement): boolean {
  if (isDirectMediaElement(element)) return false;
  return element.childElementCount > 0 || element.textContent.trim().length > 0;
}

// Apply targeted region overlays, text-safe background cover, or rock-solid full-element blur
export function applyDecision(
  element: MediaElement,
  decision: DetectionDecision,
  raw?: RawPrediction,
  stagesRun?: number,
): void {
  trackedElements.add(element);
  pruneDetachedTracked();
  if (raw) {
    trackedPredictions.set(element, { raw, stagesRun: stagesRun ?? 0 });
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
    element.classList.remove(CLASS_BLUR, CLASS_BG_COVER);
    applyRegionOverlays(element, decision.regions);
    return;
  }

  clearRegionOverlays(element);
  if (shouldUseBackgroundCover(element)) {
    element.classList.remove(CLASS_BLUR);
    element.classList.add(CLASS_BG_COVER);
    attachHoverListeners(element);
    return;
  }
  element.classList.remove(CLASS_BG_COVER);
  element.classList.add(CLASS_BLUR);
}

function isBlurredNode(node: unknown): node is MediaElement {
  if (!(node instanceof HTMLElement || isSvgImageElement(node))) return false;
  return (
    node.classList.contains(CLASS_BLUR) ||
    node.classList.contains(CLASS_BG_COVER) ||
    node.classList.contains(CLASS_REGION_BLUR)
  );
}

// Drill through hit-tested elements and nested shadow roots to locate media behind click-shields
function findBlurredAtPoint(
  root: Document | ShadowRoot,
  x: number,
  y: number,
  depth = 0,
): MediaElement | undefined {
  if (depth > 4 || typeof root.elementsFromPoint !== "function") {
    return undefined;
  }
  for (const el of root.elementsFromPoint(x, y)) {
    if (isBlurredNode(el)) return el;
    const shadow = getShadowRoot(el);
    if (shadow) {
      const nested = findBlurredAtPoint(shadow, x, y, depth + 1);
      if (nested) return nested;
    }
  }
  return undefined;
}

// Find the closest blurred element along composedPath or behind transparent click-shields
export function findBlurredTarget(event: Event): MediaElement | undefined {
  for (const node of event.composedPath()) {
    if (isBlurredNode(node)) return node;
  }
  if (event instanceof MouseEvent) {
    return findBlurredAtPoint(document, event.clientX, event.clientY);
  }
  return undefined;
}

export function toggleManualReveal(element: MediaElement): boolean {
  if (!isBlurredNode(element)) return false;
  element.classList.toggle(CLASS_REVEALED);
  scheduleOverlaySync();
  return true;
}

// Count currently connected, blurred, and non-revealed elements for tab badges and popup
export function countActiveBlurredElements(): number {
  let count = 0;
  for (const element of trackedElements) {
    if (
      element.isConnected &&
      isBlurredNode(element) &&
      !element.classList.contains(CLASS_REVEALED)
    ) {
      count += 1;
    }
  }
  return count;
}

function isMediaTypeEnabled(
  element: MediaElement,
  settings: GazeGuardSettings,
): boolean {
  if (element instanceof HTMLVideoElement) return settings.blurVideos;
  if (isDirectMediaElement(element)) return settings.blurImages;
  return settings.blurImages && settings.blurBackgrounds;
}

function reevaluateElement(
  element: MediaElement,
  settings: GazeGuardSettings,
  activeForSite: boolean,
): boolean {
  if (!element.isConnected) {
    trackedElements.delete(element);
    clearRegionOverlays(element);
    return false;
  }
  const hoverEnabledForEl =
    element instanceof HTMLVideoElement
      ? settings.revealVideosOnHover
      : settings.revealImagesOnHover;
  if (!hoverEnabledForEl && element.dataset["ggHoverRevealed"]) {
    delete element.dataset["ggHoverRevealed"];
  }
  if (!activeForSite || !isMediaTypeEnabled(element, settings)) {
    clearBlur(element);
    return false;
  }

  // Keep existing blur or pending state when cached stages are insufficient (zero flash on rescan)
  const entry = trackedPredictions.get(element);
  if (!entry) return false;
  if (!isCachedPredictionSufficient(entry, settings)) {
    if (!isBlurredNode(element)) markPendingBlur(element, settings);
    return true;
  }
  applyDecision(element, evaluatePrediction(entry.raw, settings));
  return false;
}

// Re-evaluate tracked elements in memory and report whether any need a deeper ML rescan
export function reevaluateTrackedElements(
  settings: GazeGuardSettings,
  activeForSite: boolean,
): boolean {
  syncBlurStyles(settings, activeForSite);
  let needsRescan = false;
  for (const element of trackedElements) {
    if (reevaluateElement(element, settings, activeForSite)) {
      needsRescan = true;
    }
  }
  return needsRescan;
}
