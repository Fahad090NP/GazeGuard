// Full-element blur, Shadow DOM styling, fullscreen-safe region overlays, and reveal state.

import { evaluatePrediction } from "./classifier.ts";
import type {
  DetectionDecision,
  GazeGuardSettings,
  NormalizedBox,
  RawPrediction,
} from "./types.ts";

const STYLE_ID = "gazeguard-style";
const PRELOAD_STYLE_ID = "gazeguard-preload-style";
const OVERLAY_ROOT_ID = "gazeguard-overlay-root";
const CLASS_BLUR = "gg-blur";
const CLASS_REGION_BLUR = "gg-region-blur";
const CLASS_REGION_OVERLAY = "gg-blur-region";
const CLASS_PENDING = "gg-blur-pending";
const CLASS_REVEALED = "gg-revealed";
const CLASS_HOVER_ENABLED = "gg-hover-enabled";
const PRUNE_THRESHOLD = 250;

interface RegionRecord {
  regions: NormalizedBox[];
  overlays: HTMLDivElement[];
}

interface CachedObjectBoxStyle {
  fit: string;
  position: string;
}

const rawPredictions = new WeakMap<HTMLElement, RawPrediction>();
const trackedElements = new Set<HTMLElement>();
const trackedShadowRoots = new Set<ShadowRoot>();
const regionRecords = new Map<HTMLElement, RegionRecord>();
const hoverAttached = new WeakSet<HTMLElement>();
const hoverTimers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();
const clipAncestorsCache = new WeakMap<HTMLElement, HTMLElement[]>();
const objectFitCache = new WeakMap<HTMLElement, CachedObjectBoxStyle>();

let activeHoverDelayMs = 650;
let activeRevealOnHover = true;
let latestCssText = "";
let trackedAddsSincePrune = 0;
let syncRafId = 0;
let listenersAttached = false;
let resizeObserver: ResizeObserver | undefined;
let overlayRoot: HTMLDivElement | undefined;

// Build preload selectors only for media types currently enabled so disabled types never stick blurred
export function buildPreloadSelector(settings: GazeGuardSettings): string {
  const parts: string[] = [];
  if (settings.blurImages) {
    parts.push("img:not([data-gg-checked])");
    if (settings.blurBackgrounds) {
      parts.push('[style*="background-image"]:not([data-gg-checked])');
    }
  }
  if (settings.blurVideos) {
    parts.push("video:not([data-gg-checked])");
  }
  return parts.join(",\n");
}

// Generate CSS rules for full-element blur, self-expiring preload failsafe, and region overlays
function buildCss(settings: GazeGuardSettings, activeForSite = true): string {
  const gray = settings.grayscale ? " grayscale(100%)" : "";
  const blurFilter = `blur(${String(settings.blurRadiusPx)}px)${gray}`;
  const preloadSelector =
    activeForSite && settings.status === "active" && settings.blurryStart
      ? buildPreloadSelector(settings)
      : "";
  const preloadRule = preloadSelector
    ? `
${preloadSelector} {
  filter: ${blurFilter} !important;
  animation: gg-pending-failsafe 6.5s linear forwards !important;
}
`
    : "";
  const hoverRule = settings.revealOnHover
    ? `
html.${CLASS_HOVER_ENABLED} .${CLASS_BLUR}:hover,
:host .${CLASS_BLUR}:hover {
  filter: none !important;
  transition-delay: ${String(settings.hoverDelayMs)}ms !important;
}
`
    : "";

  // Return full-element, self-expiring failsafe, and feathered region-overlay rules
  return `
@keyframes gg-pending-failsafe {
  0%, 94% { filter: ${blurFilter}; }
  100% { filter: none; }
}
${preloadRule}
.${CLASS_PENDING} {
  filter: ${blurFilter} !important;
  animation: gg-pending-failsafe 6.5s linear forwards !important;
}
.${CLASS_BLUR} {
  filter: ${blurFilter} !important;
  transition: filter 0.16s ease !important;
}
.${CLASS_REVEALED} {
  filter: none !important;
  animation: none !important;
}
#${OVERLAY_ROOT_ID} {
  position: fixed !important;
  inset: 0 !important;
  pointer-events: none !important;
  z-index: 2147483645 !important;
  overflow: hidden !important;
}
.${CLASS_REGION_OVERLAY} {
  position: fixed !important;
  top: 0 !important;
  left: 0 !important;
  pointer-events: none !important;
  border-radius: 20px !important;
  backdrop-filter: ${blurFilter} !important;
  -webkit-backdrop-filter: ${blurFilter} !important;
  background: rgba(15, 23, 42, 0.28) !important;
  -webkit-mask-image: radial-gradient(ellipse 98% 98% at 50% 50%, #000 84%, transparent 100%) !important;
  mask-image: radial-gradient(ellipse 98% 98% at 50% 50%, #000 84%, transparent 100%) !important;
  will-change: transform !important;
}
${hoverRule}
`;
}

// Mount overlays inside document.fullscreenElement when active so fullscreen videos stay blurred
function getOverlayHost(): HTMLElement {
  const fs = document.fullscreenElement;
  return fs instanceof HTMLElement ? fs : document.documentElement;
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

interface PixelRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

// Convert CSS object-position keywords and percentages into [0, 1] axis ratios
function parseAxisPosition(token: string | undefined): number {
  if (!token || token === "center") return 0.5;
  if (token === "top" || token === "left") return 0;
  if (token === "bottom" || token === "right") return 1;
  if (token.endsWith("%")) {
    const parsed = Number.parseFloat(token);
    return Number.isFinite(parsed)
      ? Math.min(1, Math.max(0, parsed / 100))
      : 0.5;
  }
  return 0.5;
}

function parseObjectPosition(objectPosition: string): {
  x: number;
  y: number;
} {
  const parts = objectPosition.trim().split(/\s+/);
  if (parts.length === 1) {
    const only = parts[0];
    if (only === "top" || only === "bottom") {
      return { x: 0.5, y: parseAxisPosition(only) };
    }
    return { x: parseAxisPosition(only), y: 0.5 };
  }
  return { x: parseAxisPosition(parts[0]), y: parseAxisPosition(parts[1]) };
}

function resolveFitScale(scaleX: number, scaleY: number, fit: string): number {
  if (fit === "cover") return Math.max(scaleX, scaleY);
  if (fit === "scale-down") return Math.min(1, Math.min(scaleX, scaleY));
  return Math.min(scaleX, scaleY);
}

// Map normalized boxes through CSS object-fit and object-position for images and videos
export function computeRenderedContentBox(
  rect: PixelRect,
  naturalWidth: number,
  naturalHeight: number,
  objectFit: string | CachedObjectBoxStyle,
): PixelRect {
  const fit = typeof objectFit === "string" ? objectFit : objectFit.fit;
  const position =
    typeof objectFit === "string" ? "50% 50%" : objectFit.position;
  if (
    naturalWidth <= 0 ||
    naturalHeight <= 0 ||
    rect.width <= 0 ||
    rect.height <= 0
  ) {
    return rect;
  }
  if (fit !== "contain" && fit !== "cover" && fit !== "scale-down") {
    return rect;
  }

  const scale = resolveFitScale(
    rect.width / naturalWidth,
    rect.height / naturalHeight,
    fit,
  );
  const width = naturalWidth * scale;
  const height = naturalHeight * scale;
  const pos = parseObjectPosition(position);
  return {
    left: rect.left + (rect.width - width) * pos.x,
    top: rect.top + (rect.height - height) * pos.y,
    width,
    height,
  };
}

// Check whether two normalized boxes overlap enough to coalesce into one overlay
function boxesOverlap(a: NormalizedBox, b: NormalizedBox): boolean {
  const ix = Math.max(
    0,
    Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x),
  );
  const iy = Math.max(
    0,
    Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y),
  );
  const inter = ix * iy;
  if (inter <= 0) return false;
  const minArea = Math.min(a.width * a.height, b.width * b.height);
  return minArea > 0 && inter / minArea >= 0.35;
}

function runMergePass(boxes: readonly NormalizedBox[]): {
  merged: NormalizedBox[];
  changed: boolean;
} {
  const merged: NormalizedBox[] = [];
  let changed = false;
  for (const box of boxes) {
    const matchIdx = merged.findIndex((existing) =>
      boxesOverlap(existing, box),
    );
    if (matchIdx === -1) {
      merged.push({ ...box });
      continue;
    }
    const existing = merged.at(matchIdx);
    if (!existing) continue;
    const x = Math.min(existing.x, box.x);
    const y = Math.min(existing.y, box.y);
    const right = Math.max(existing.x + existing.width, box.x + box.width);
    const bottom = Math.max(existing.y + existing.height, box.y + box.height);
    merged.splice(matchIdx, 1, { x, y, width: right - x, height: bottom - y });
    changed = true;
  }
  return { merged, changed };
}

// Transitively merge overlapping region boxes to minimize GPU backdrop-filter layers
export function mergeOverlappingRegions(
  regions: readonly NormalizedBox[],
): NormalizedBox[] {
  let current: NormalizedBox[] = regions.map((box) => ({ ...box }));
  let changed = true;
  while (changed) {
    const pass = runMergePass(current);
    current = pass.merged;
    changed = pass.changed;
  }
  return current;
}

const CLIP_OVERFLOW_MODES = new Set(["hidden", "clip", "scroll", "auto"]);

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

function getVisibleClipRect(element: HTMLElement, rect: DOMRect): PixelRect {
  let left = Math.max(0, rect.left);
  let top = Math.max(0, rect.top);
  let right = Math.min(window.innerWidth, rect.right);
  let bottom = Math.min(window.innerHeight, rect.bottom);

  for (const parent of findClipAncestors(element)) {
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

// Hide overlays when host element is detached, occluded, offscreen, or temporarily revealed
function isElementHiddenForOverlay(
  element: HTMLElement,
  rect: DOMRect,
  clipRect: PixelRect,
): boolean {
  const invisible = !element.checkVisibility({
    checkOpacity: true,
    checkVisibilityCSS: true,
  });
  const offscreen =
    rect.width < 8 ||
    rect.height < 8 ||
    clipRect.width < 6 ||
    clipRect.height < 6;
  return (
    invisible ||
    offscreen ||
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

// Reparent overlay root when entering or exiting video fullscreen mode
function handleFullscreenChange(): void {
  if (overlayRoot?.isConnected) {
    const host = getOverlayHost();
    if (overlayRoot.parentElement !== host) host.append(overlayRoot);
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
  globalThis.addEventListener("resize", scheduleOverlaySync, { passive: true });
  document.addEventListener("fullscreenchange", handleFullscreenChange);
  resizeObserver = new ResizeObserver(scheduleOverlaySync);
}

function clearRegionOverlays(element: HTMLElement): void {
  const existing = regionRecords.get(element);
  if (existing) {
    for (const overlay of existing.overlays) {
      overlay.remove();
    }
    regionRecords.delete(element);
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

// Inject synchronous document_start CSS so unverified media never flashes unblurred
export function injectPreloadBlurCss(): void {
  const root = document.documentElement;
  if (document.querySelector(`#${PRELOAD_STYLE_ID}`)) return;
  const style = document.createElement("style");
  style.id = PRELOAD_STYLE_ID;
  style.textContent =
    '@keyframes gg-preload-safe{0%,94%{filter:blur(22px) grayscale(100%);}100%{filter:none;}}img:not([data-gg-checked]),video:not([data-gg-checked]),[style*="background-image"]:not([data-gg-checked]){filter:blur(22px) grayscale(100%) !important;animation:gg-preload-safe 6.5s linear forwards !important;}';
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

  latestCssText = buildCss(settings, activeForSite);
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
    if (!activeForSite) {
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
