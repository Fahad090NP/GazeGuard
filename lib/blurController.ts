// Full-element blur, text-safe background covers, Shadow DOM styling, region overlays, and reveal.

// Overlay controller imports styling, prediction policy, and DOM geometry helpers

import {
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
  mergeOverlappingRegions,
  type PixelRect,
  PRELOAD_STYLE_ID,
  STYLE_ID,
} from "./blurStyles.ts";
import { evaluatePrediction } from "./classifier.ts";
import { isDirectMediaElement, type MediaElement } from "./domScanner.ts";
import {
  type AncestorMeta,
  buildOverlayRootKey,
  computeVisibleClipRect,
  ensureRootNode,
  extractOverlayStyleMeta,
  findBlurredTarget,
  hasBlurClass,
  insetPixelRect,
  inspectAncestorMeta,
  isAncestorMetaValid,
  isBlurredNode,
  isElementHiddenForOverlay,
  isRectOutsideViewport,
  nextAncestorElement,
  type OverlayStyleMeta,
  positionSingleOverlay,
  resolveActiveOverlayHost,
  syncOverlayNodes,
} from "./overlayDom.ts";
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

// Prune detached tracked nodes in batches so infinite-scroll SPAs never leak state
const PRUNE_THRESHOLD = 250;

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
const hoverTimers = new WeakMap<MediaElement, ReturnType<typeof setTimeout>>();
let ancestorMetaCache = new WeakMap<MediaElement, AncestorMeta>();
let objectFitCache = new WeakMap<MediaElement, OverlayStyleMeta>();

let activeHoverDelayMs = 650;
let activeRevealImages = false;
let activeRevealVideos = false;
let activeHoverElement: MediaElement | undefined;
let lastPointerCheckMs = 0;
let latestCssText = "";
let trackedAddsSincePrune = 0;
let syncRafId = 0;
let listenersAttached = false;
let resizeObserver: ResizeObserver | undefined;
const observedResizeElements = new WeakSet<Element>();

// Single viewport-space root avoids document-space clipping on SPA/modals
function getOverlayRoot(stackingZ: number): {
  root: HTMLDivElement;
  rootKey: string;
} {
  const { host } = resolveActiveOverlayHost();
  const effectiveFixed = true;
  const rootKey = buildOverlayRootKey(effectiveFixed, stackingZ);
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
  if (cached && isAncestorMetaValid(element, cached)) return cached;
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

function hideOverlays(record: RegionRecord): void {
  for (const overlay of record.overlays) {
    if (overlay.style.display !== "none") overlay.style.display = "none";
  }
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
): OverlayMeasurement | undefined {
  const rect = element.getBoundingClientRect();
  const collapsed = rect.width < 8 || rect.height < 8;

  // Always hide zero-sized elements; off-viewport non-zero elements only hide when fixed
  if (
    collapsed ||
    isRectOutsideViewport(rect, viewport.width, viewport.height)
  ) {
    if (collapsed || record.usesFixed) hideOverlays(record);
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
    originLeft: 0,
    originTop: 0,
  };
}

// Batch DOM geometry reads before style writes; all overlays share viewport coordinates
function syncAllOverlays(): void {
  syncRafId = 0;
  if (regionRecords.size === 0) return;
  const viewport = { width: window.innerWidth, height: window.innerHeight };
  const measurements = overlayMeasurements;
  measurements.length = 0;

  for (const [element, record] of regionRecords) {
    if (!element.isConnected) {
      clearRegionOverlays(element);
      continue;
    }
    const item = measureOverlayRecord(element, record, viewport);
    if (item) measurements.push(item);
  }

  for (const item of measurements) {
    positionRegionRecord(item);
  }
  measurements.length = 0;
}

// Check whether a DOM target can affect any live region overlay geometry
export function doesElementAffectOverlayGeometry(target: Element): boolean {
  if (regionRecords.size === 0) return false;
  for (const element of regionRecords.keys()) {
    let node: Element | undefined = element;
    for (let depth = 0; node && depth < 64; depth += 1) {
      if (node === target) return true;
      node = nextAncestorElement(node);
    }
  }
  return false;
}

// Ignore unrelated chat/comment scrolls while syncing overlays for relevant containers
function handleScrollSync(event: Event): void {
  const target = event.composedPath()[0] ?? event.target;
  const viewportScroll =
    !(target instanceof Element) ||
    target === document.documentElement ||
    target === document.body;
  if (!viewportScroll && !doesElementAffectOverlayGeometry(target)) return;
  if (activeHoverElement) clearActiveHover(activeHoverElement);

  // Coalesce all scroll geometry reads into one rAF pass to avoid layout thrash
  scheduleOverlaySync();
}

// Skip transition/animation ticks on unrelated YouTube chrome elements
function handleMotionEnd(event: Event): void {
  if (
    regionRecords.size > 0 &&
    event.target instanceof Element &&
    doesElementAffectOverlayGeometry(event.target)
  ) {
    scheduleOverlaySync();
  }
}

function scheduleOverlaySync(): void {
  if (syncRafId !== 0) return;
  syncRafId = requestAnimationFrame(syncAllOverlays);
}

// Drop cached geometry after layout/visibility mutations and re-sync overlays on the next frame
export function invalidateOverlayGeometry(): void {
  objectFitCache = new WeakMap();
  ancestorMetaCache = new WeakMap();
  scheduleOverlaySync();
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
    const { root, rootKey } = getOverlayRoot(meta.stackingZ);
    const prevKey = record.rootKey;
    record.usesFixed = meta.usesFixed;
    record.stackingZ = meta.stackingZ;
    record.rootKey = rootKey;
    for (const overlay of record.overlays) {
      if (overlay.parentElement !== root) root.append(overlay);
    }
    if (rootKey !== prevKey) pruneEmptyOverlayRoot(prevKey);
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

function clearActiveHover(element: MediaElement): void {
  const prevTimer = hoverTimers.get(element);
  if (prevTimer) clearTimeout(prevTimer);
  hoverTimers.delete(element);
  if (activeHoverElement === element) activeHoverElement = undefined;
  if (!element.dataset["ggHoverRevealed"]) return;
  delete element.dataset["ggHoverRevealed"]; // Restore overlay immediately when hover ends
  scheduleOverlaySync();
}

function armHoverReveal(element: MediaElement): void {
  const hoverAllowed =
    element instanceof HTMLVideoElement
      ? activeRevealVideos
      : activeRevealImages;
  if (
    !hoverAllowed ||
    activeHoverElement === element ||
    !hasBlurClass(element)
  ) {
    return;
  }
  if (activeHoverElement) clearActiveHover(activeHoverElement);
  activeHoverElement = element;
  const prevTimer = hoverTimers.get(element);
  if (prevTimer) clearTimeout(prevTimer);
  const timer = setTimeout(() => {
    const stillAllowed =
      element instanceof HTMLVideoElement
        ? activeRevealVideos
        : activeRevealImages;
    if (
      !stillAllowed ||
      activeHoverElement !== element ||
      !element.isConnected
    ) {
      return;
    }
    element.dataset["ggHoverRevealed"] = "true";
    scheduleOverlaySync();
  }, activeHoverDelayMs);
  hoverTimers.set(element, timer);
}

// Fall back to throttled document hit-testing so hover-reveal works behind Google click-shields
function handleDocumentPointerMove(event: PointerEvent): void {
  if (!activeRevealImages && !activeRevealVideos) {
    if (activeHoverElement) clearActiveHover(activeHoverElement);
    return;
  }
  const now = performance.now();
  if (now - lastPointerCheckMs < 16) return; // Throttle pointer hit-testing to 60fps
  lastPointerCheckMs = now;
  const hit = findBlurredTarget(event);
  if (hit) {
    armHoverReveal(hit);
    return;
  }
  if (activeHoverElement) clearActiveHover(activeHoverElement);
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
  document.addEventListener("pointermove", handleDocumentPointerMove, {
    passive: true,
  });
  document.addEventListener("pointerleave", () => {
    if (activeHoverElement) clearActiveHover(activeHoverElement);
  });
  globalThis.addEventListener("blur", () => {
    if (activeHoverElement) clearActiveHover(activeHoverElement);
  });
  document.addEventListener("transitionend", handleMotionEnd, {
    passive: true,
    capture: true,
  });
  document.addEventListener("animationend", handleMotionEnd, {
    passive: true,
    capture: true,
  });
  resizeObserver = new ResizeObserver((entries) => {
    handleResizeChange(entries);
  });

  // Observe body size changes while avoiding redundant observer registrations
  const body = document.body;
  if (body.isConnected) resizeObserver.observe(body);
}

// Remove overlays, prune empty z-layered roots, and reset element region markers
export function clearRegionOverlays(element: MediaElement): void {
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
  if (observedResizeElements.has(element)) {
    resizeObserver?.unobserve(element);
    observedResizeElements.delete(element);
  }
  element.classList.remove(CLASS_REGION_BLUR);
  delete element.dataset["ggHoverRevealed"]; // Restore overlay immediately when hover ends
}

function mountElementOverlays(
  element: MediaElement,
  regions: NormalizedBox[],
): void {
  const mergedRegions = mergeOverlappingRegions(regions);
  const { stackingZ } = findAncestorMeta(element);
  const { root, rootKey } = getOverlayRoot(stackingZ);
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
    usesFixed: true,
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
  mountElementOverlays(element, regions);
  element.classList.add(CLASS_REGION_BLUR);
  if (
    element instanceof HTMLVideoElement &&
    document.fullscreenElement === element
  ) {
    fullscreenFallbackVideos.add(element);
    element.classList.add(CLASS_BLUR);
  }

  // Observe each element once; re-observing every tick nukes geometry caches
  if (!observedResizeElements.has(element)) {
    observedResizeElements.add(element);
    resizeObserver?.observe(element);
  }
  scheduleOverlaySync();
}

function syncStyleElement(container: ParentNode, cssText: string): void {
  let style: HTMLStyleElement | undefined;
  for (const node of container.querySelectorAll(`#${STYLE_ID}`)) {
    if (!style && node instanceof HTMLStyleElement) {
      style = node;
      continue;
    }
    node.remove();
  }
  if (!style) {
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
  if (activeRevealImages || activeRevealVideos) ensureOverlayListeners();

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
  if (element instanceof HTMLVideoElement && settings.blurMode === "region") {
    return;
  }
  if (settings.blurryStart && !element.classList.contains(CLASS_REVEALED)) {
    element.classList.add(CLASS_PENDING);
  }
}

export function clearBlur(element: MediaElement): void {
  element.classList.remove(CLASS_BLUR, CLASS_BG_COVER, CLASS_PENDING);
  element.style.removeProperty("--gg-underlying-bg");
  clearRegionOverlays(element);
  delete element.dataset["ggReason"];
  element.dataset["ggChecked"] = "1";
}

// Reset all blur, reveal, and checked markers when an SPA recycles an img or video element
export function resetElementBlurState(element: MediaElement): void {
  clearBlur(element);
  element.classList.remove(CLASS_REVEALED);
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
  if (decision.regions && decision.regions.length > 0) {
    element.classList.remove(CLASS_BLUR, CLASS_BG_COVER);
    element.style.removeProperty("--gg-underlying-bg");
    applyRegionOverlays(element, decision.regions);
    return;
  }

  clearRegionOverlays(element);

  // Preserve the original background so pure-CSS hover/focus reveal can restore it

  if (shouldUseBackgroundCover(element)) {
    element.style.setProperty(
      "--gg-underlying-bg",
      getComputedStyle(element).backgroundImage,
    );
    element.classList.remove(CLASS_BLUR);
    element.classList.add(CLASS_BG_COVER);
    return;
  }
  element.classList.remove(CLASS_BG_COVER);
  element.style.removeProperty("--gg-underlying-bg");
  element.classList.add(CLASS_BLUR);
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
      !element.isConnected ||
      !isBlurredNode(element) ||
      element.classList.contains(CLASS_REVEALED) ||
      element.dataset["ggHoverRevealed"] === "true"
    ) {
      continue;
    }
    const record = regionRecords.get(element);
    if (record?.overlays.every((overlay) => overlay.style.display === "none")) {
      continue;
    }
    count += 1;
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

function mediaKindForElement(element: MediaElement): "video" | "image" {
  return element instanceof HTMLVideoElement ? "video" : "image";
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
    delete element.dataset["ggHoverRevealed"]; // Restore overlay immediately when hover ends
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
  applyDecision(
    element,
    evaluatePrediction(entry.raw, settings, mediaKindForElement(element)),
  );
  return false;
}

// Re-evaluate tracked elements in memory and report whether any need a deeper ML rescan
export function reevaluateTrackedElements(
  settings: GazeGuardSettings,
  activeForSite: boolean,
): boolean {
  syncBlurStyles(settings, activeForSite);
  if (settings.revealImagesOnHover || settings.revealVideosOnHover) {
    ensureOverlayListeners();
  }
  let needsRescan = false;
  for (const element of trackedElements) {
    if (reevaluateElement(element, settings, activeForSite)) {
      needsRescan = true;
    }
  }
  return needsRescan;
}
