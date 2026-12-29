// Full-element blur, text-safe background covers, Shadow DOM styling, region overlays, and reveal.

import {
  type AncestorMeta,
  buildBlurCss,
  buildPreloadCssText,
  CLASS_BG_COVER,
  CLASS_BLUR,
  CLASS_HOVER_IMG,
  CLASS_HOVER_VID,
  CLASS_PENDING,
  CLASS_REGION_BLUR,
  CLASS_REVEALED,
  computeRenderedContentBox,
  computeVisibleClipRect,
  ensureRootNode,
  extractOverlayStyleMeta,
  insetPixelRect,
  inspectAncestorMeta,
  mergeOverlappingRegions,
  type OverlayStyleMeta,
  type PixelRect,
  positionSingleOverlay,
  PRELOAD_STYLE_ID,
  STYLE_ID,
  syncOverlayNodes,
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
  OVERLAY_ROOT_ATTR,
  OVERLAY_ROOT_ID,
} from "./blurStyles.ts";

const PRUNE_THRESHOLD = 250;
const VIEWPORT_MARGIN_PX = 240;

interface RegionRecord {
  regions: NormalizedBox[];
  overlays: HTMLDivElement[];
  usesFixed: boolean;
  stackingZ: number;
  rootKey: string;
}

// Weak and bounded registries tracking blurred elements, Shadow DOMs, and fullscreen fallbacks
const trackedPredictions = new WeakMap<MediaElement, CachedPrediction>();
const trackedElements = new Set<MediaElement>();
const trackedShadowRoots = new Set<ShadowRoot>();
const regionRecords = new Map<MediaElement, RegionRecord>();
const overlayRoots = new Map<string, HTMLDivElement>();
const fullscreenFallbackVideos = new Set<HTMLVideoElement>();
const hoverAttached = new WeakSet<MediaElement>();
const hoverTimers = new WeakMap<MediaElement, ReturnType<typeof setTimeout>>();
let ancestorMetaCache = new WeakMap<MediaElement, AncestorMeta>();
let objectFitCache = new WeakMap<MediaElement, OverlayStyleMeta>();

let activeHoverDelayMs = 650;
let activeRevealImages = false;
let activeRevealVideos = false;
let latestCssText = "";
let trackedAddsSincePrune = 0;
let syncRafId = 0;
let listenersAttached = false;
let resizeObserver: ResizeObserver | undefined;

function buildRootKey(usesFixed: boolean, stackingZ: number): string {
  return `${usesFixed ? "f" : "d"}:${String(stackingZ)}`;
}

function getOverlayRoot(
  usesFixed: boolean,
  stackingZ: number,
): {
  root: HTMLDivElement;
  rootKey: string;
} {
  const fs = document.fullscreenElement;
  const inCustomFs =
    fs instanceof HTMLElement && !(fs instanceof HTMLVideoElement);
  const host = inCustomFs ? fs : document.documentElement;
  const effectiveFixed = usesFixed || inCustomFs;
  const rootKey = buildRootKey(effectiveFixed, stackingZ);
  const root = ensureRootNode(
    overlayRoots.get(rootKey),
    effectiveFixed,
    stackingZ,
    host,
  );
  overlayRoots.set(rootKey, root);
  return { root, rootKey };
}

function pruneEmptyOverlayRoot(rootKey: string): void {
  const root = overlayRoots.get(rootKey);
  if (!root || root.childElementCount > 0) return;
  root.remove();
  overlayRoots.delete(rootKey);
}

function findAncestorMeta(element: MediaElement): AncestorMeta {
  const cached = ancestorMetaCache.get(element);
  if (cached) return cached;
  const meta = inspectAncestorMeta(element);
  ancestorMetaCache.set(element, meta);
  return meta;
}

function getVisibleClipRect(
  element: MediaElement,
  rect: DOMRect,
  usesFixed: boolean,
): PixelRect {
  return computeVisibleClipRect(
    findAncestorMeta(element).clipAncestors,
    rect,
    usesFixed,
  );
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
    rect.bottom < -VIEWPORT_MARGIN_PX ||
    rect.top > viewportHeight + VIEWPORT_MARGIN_PX ||
    rect.right < -VIEWPORT_MARGIN_PX ||
    rect.left > viewportWidth + VIEWPORT_MARGIN_PX
  );
}

// Compute rendered media bounds accounting for object-fit, border/padding, and horizontal mirror
function resolveMediaContentRect(
  element: MediaElement,
  rect: DOMRect,
): { contentRect: PixelRect; mirroredX: boolean } {
  let intrinsicW: number;
  let intrinsicH: number;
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
  originLeft: number;
  originTop: number;
}

// Position each overlay within the element's rendered, mirrored, and clipped bounds
function positionRegionRecord(item: OverlayMeasurement): void {
  for (const [index, overlay] of item.record.overlays.entries()) {
    const box = item.record.regions.at(index);
    if (box) positionSingleOverlay(overlay, box, item);
  }
}

const overlayMeasurements: OverlayMeasurement[] = [];

function measureOverlayRecord(
  element: MediaElement,
  record: RegionRecord,
  viewport: { width: number; height: number },
  docRect: DOMRect | undefined,
): OverlayMeasurement | undefined {
  const rect = element.getBoundingClientRect();

  // Reject far off-screen records before clip, visibility, and object-fit reads
  if (isOutsideViewport(rect, viewport.width, viewport.height)) {
    if (record.usesFixed) hideOverlays(record);
    return undefined;
  }
  const clipRect = getVisibleClipRect(element, rect, record.usesFixed);
  const { contentRect, mirroredX } = resolveMediaContentRect(element, rect);
  return {
    element,
    record,
    rect,
    contentRect,
    clipRect,
    mirroredX,
    hidden: isElementHiddenForOverlay(element, rect, clipRect),
    originLeft: record.usesFixed ? 0 : (docRect?.left ?? 0),
    originTop: record.usesFixed ? 0 : (docRect?.top ?? 0),
  };
}

function resolveDocOrigin(): DOMRect | undefined {
  const docRoot =
    overlayRoots.get("d:0") ??
    overlayRoots.entries().find(([key]) => key.startsWith("d:"))?.[1];
  return docRoot?.getBoundingClientRect();
}

// Batch DOM geometry reads before style writes; doc-flow overlays use invariant doc coordinates
function syncOverlays(onlyFixed: boolean): void {
  if (!onlyFixed) syncRafId = 0;
  if (regionRecords.size === 0) return;
  const viewport = { width: window.innerWidth, height: window.innerHeight };
  const docRect = onlyFixed ? undefined : resolveDocOrigin();
  const measurements = overlayMeasurements;
  measurements.length = 0;

  for (const [element, record] of regionRecords) {
    if (onlyFixed && !record.usesFixed) continue;
    if (!element.isConnected) {
      clearRegionOverlays(element);
      continue;
    }
    const item = measureOverlayRecord(element, record, viewport, docRect);
    if (item) measurements.push(item);
  }

  for (const item of measurements) {
    positionRegionRecord(item);
  }
  measurements.length = 0;
}

function syncAllOverlays(): void {
  syncOverlays(false);
}

function handleScrollSync(): void {
  // Doc-flow overlays scroll on the GPU compositor with zero JS; sync fixed/container overlays inline
  syncOverlays(true);
  scheduleOverlaySync();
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
    if (video === fs) {
      continue;
    }

    fullscreenFallbackVideos.delete(video);
    if (regionRecords.has(video)) video.classList.remove(CLASS_BLUR);
  }
  if (!(fs instanceof HTMLVideoElement && regionRecords.has(fs))) {
    return;
  }

  fullscreenFallbackVideos.add(fs);
  fs.classList.add(CLASS_BLUR);
}

function handleFullscreenChange(): void {
  objectFitCache = new WeakMap();
  ancestorMetaCache = new WeakMap();
  syncFullscreenVideoFallbacks();
  for (const [element, record] of regionRecords) {
    const meta = findAncestorMeta(element);
    const { root, rootKey } = getOverlayRoot(meta.usesFixed, meta.stackingZ);
    if (rootKey === record.rootKey) continue;
    const prevKey = record.rootKey;
    record.usesFixed = meta.usesFixed;
    record.stackingZ = meta.stackingZ;
    record.rootKey = rootKey;
    for (const overlay of record.overlays) root.append(overlay);
    pruneEmptyOverlayRoot(prevKey);
  }
  scheduleOverlaySync();
}

// Invalidate only resized elements to avoid nuking global geometry caches per animation tick
function handleResizeChange(entries?: readonly ResizeObserverEntry[]): void {
  if (entries && entries.length > 0) {
    for (const entry of entries) {
      const target = entry.target as MediaElement;
      objectFitCache.delete(target);
      ancestorMetaCache.delete(target);
    }
  } else {
    objectFitCache = new WeakMap();
    ancestorMetaCache = new WeakMap();
  }
  scheduleOverlaySync();
}

function ensureOverlayListeners(): void {
  if (listenersAttached) return;
  listenersAttached = true;
  globalThis.addEventListener("scroll", handleScrollSync, {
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
    pruneEmptyOverlayRoot(existing.rootKey);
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
    if (!element.dataset["ggHoverRevealed"]) {
      return;
    }

    delete element.dataset["ggHoverRevealed"];
    scheduleOverlaySync();
  });
}

function mountElementOverlays(
  element: MediaElement,
  regions: NormalizedBox[],
): void {
  const mergedRegions = mergeOverlappingRegions(regions);
  const { usesFixed, stackingZ } = findAncestorMeta(element);
  const { root, rootKey } = getOverlayRoot(usesFixed, stackingZ);
  const prevRecord = regionRecords.get(element);
  const overlays = syncOverlayNodes(
    root,
    prevRecord?.overlays ?? [],
    mergedRegions.length,
  );
  for (const overlay of overlays) {
    if (overlay.parentElement !== root) root.append(overlay);
  }
  if (prevRecord && prevRecord.rootKey !== rootKey) {
    pruneEmptyOverlayRoot(prevRecord.rootKey);
  }
  regionRecords.set(element, {
    regions: mergedRegions,
    overlays,
    usesFixed,
    stackingZ,
    rootKey,
  });
}

// Create and mount merged z-layered region overlays for one media element
function applyRegionOverlays(
  element: MediaElement,
  regions: NormalizedBox[],
): void {
  ensureOverlayListeners();
  if (element instanceof HTMLVideoElement) {
    fullscreenFallbackVideos.delete(element);
  }
  resizeObserver?.unobserve(element);
  mountElementOverlays(element, regions);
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
  if (
    !(root instanceof HTMLElement) ||
    document.querySelector(`#${PRELOAD_STYLE_ID}`)
  )
    return;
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
    if (element.isConnected) {
      continue;
    }

    trackedElements.delete(element);
    clearRegionOverlays(element);
  }
}

// Cover CSS background containers with children/text using a gradient so foreground text stays readable
function shouldUseBackgroundCover(element: MediaElement): boolean {
  return (
    !isDirectMediaElement(element) &&
    (element.childElementCount > 0 || element.textContent.trim().length > 0)
  );
}

// Apply targeted region overlays, text-safe background cover, or rock-solid full-element blur
export function applyDecision(
  element: MediaElement,
  decision: DetectionDecision,
  raw?: RawPrediction,
  stagesRun = 0,
): void {
  trackedElements.add(element);
  pruneDetachedTracked();
  if (raw) {
    trackedPredictions.set(element, { raw, stagesRun: stagesRun });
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

// Check active blur classes without narrowing typed MediaElement values to never
function hasBlurClass(node: MediaElement): boolean {
  return (
    node.classList.contains(CLASS_BLUR) ||
    node.classList.contains(CLASS_BG_COVER) ||
    node.classList.contains(CLASS_REGION_BLUR)
  );
}

function isBlurredNode(node: unknown): node is MediaElement {
  return (
    (node instanceof HTMLElement || isSvgImageElement(node)) &&
    hasBlurClass(node)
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
    if (!shadow) continue;
    const nested = findBlurredAtPoint(shadow, x, y, depth + 1);
    if (nested) return nested;
  }
  return undefined;
}

// Find the closest blurred element along composedPath or behind transparent click-shields
export function findBlurredTarget(event: Event): MediaElement | undefined {
  for (const node of event.composedPath()) {
    if (isBlurredNode(node)) return node;
  }
  return event instanceof MouseEvent
    ? findBlurredAtPoint(document, event.clientX, event.clientY)
    : undefined;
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
    if (!hasBlurClass(element)) markPendingBlur(element, settings);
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
