// Targeted region-blur overlays, full-image NSFW blur, and per-element reveal state.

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

interface RegionRecord {
  regions: NormalizedBox[];
  overlays: HTMLDivElement[];
}

const rawPredictions = new WeakMap<HTMLElement, RawPrediction>();
const trackedElements = new Set<HTMLElement>();
const regionRecords = new Map<HTMLElement, RegionRecord>();
const hoverAttached = new WeakSet<HTMLElement>();
const hoverTimers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();

let activeHoverDelayMs = 650;
let activeRevealOnHover = true;
let syncRafId = 0;
let listenersAttached = false;
let resizeObserver: ResizeObserver | undefined;

// Generate CSS rules for full-element filters, preload masking, and region overlays
function buildCss(settings: GazeGuardSettings, activeForSite = true): string {
  const gray = settings.grayscale ? " grayscale(100%)" : "";
  const blurFilter = `blur(${String(settings.blurRadiusPx)}px)${gray}`;
  const preloadRule =
    activeForSite && settings.status === "active" && settings.blurryStart
      ? `
img:not([data-gg-checked]),
video:not([data-gg-checked]) {
  filter: ${blurFilter} !important;
}
`
      : "";
  const hoverRule = settings.revealOnHover
    ? `
html.${CLASS_HOVER_ENABLED} .${CLASS_BLUR}:hover {
  filter: none !important;
  transition-delay: ${String(settings.hoverDelayMs)}ms !important;
}
`
    : "";

  return `
${preloadRule}
.${CLASS_BLUR},
.${CLASS_PENDING} {
  filter: ${blurFilter} !important;
  transition: filter 0.18s ease !important;
}
.${CLASS_REVEALED} {
  filter: none !important;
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
  border-radius: 16px !important;
  backdrop-filter: ${blurFilter} !important;
  -webkit-backdrop-filter: ${blurFilter} !important;
  background: rgba(15, 23, 42, 0.12) !important;
  will-change: transform, width, height !important;
}
${hoverRule}
`;
}

function getOverlayRoot(): HTMLDivElement {
  const existing = document.querySelector(`#${OVERLAY_ROOT_ID}`);
  if (existing instanceof HTMLDivElement) return existing;
  const created = document.createElement("div");
  created.id = OVERLAY_ROOT_ID;
  document.documentElement.append(created);
  return created;
}

// Hide overlays when host element is detached, offscreen, or temporarily revealed
function isElementHiddenForOverlay(
  element: HTMLElement,
  rect: DOMRect,
): boolean {
  const offscreen =
    rect.width < 8 ||
    rect.height < 8 ||
    rect.bottom < 0 ||
    rect.top > window.innerHeight ||
    rect.right < 0 ||
    rect.left > window.innerWidth;
  return (
    offscreen ||
    element.classList.contains(CLASS_REVEALED) ||
    element.dataset["ggHoverRevealed"] === "true"
  );
}

function positionRegionRecord(
  element: HTMLElement,
  record: RegionRecord,
  rect: DOMRect,
): void {
  const hidden = isElementHiddenForOverlay(element, rect);

  for (const [index, overlay] of record.overlays.entries()) {
    const box = record.regions.at(index);
    if (!box) continue;
    if (hidden) {
      overlay.style.display = "none";
      continue;
    }

    const left = rect.left + box.x * rect.width;
    const top = rect.top + box.y * rect.height;
    const width = Math.max(12, box.width * rect.width);
    const height = Math.max(12, box.height * rect.height);
    overlay.style.display = "block";
    overlay.style.transform = `translate3d(${String(Math.round(left))}px, ${String(Math.round(top))}px, 0)`;
    overlay.style.width = `${String(Math.round(width))}px`;
    overlay.style.height = `${String(Math.round(height))}px`;
  }
}

// Batch all DOM geometry reads before style writes to prevent layout thrashing
function syncAllOverlays(): void {
  syncRafId = 0;
  const measurements: {
    element: HTMLElement;
    record: RegionRecord;
    rect: DOMRect;
  }[] = [];

  for (const [element, record] of regionRecords) {
    if (!element.isConnected) {
      clearRegionOverlays(element);
      continue;
    }
    measurements.push({
      element,
      record,
      rect: element.getBoundingClientRect(),
    });
  }

  for (const item of measurements) {
    positionRegionRecord(item.element, item.record, item.rect);
  }
}

// Coalesce scroll and resize sync requests into a single animation frame
function scheduleOverlaySync(): void {
  if (syncRafId !== 0) return;
  syncRafId = requestAnimationFrame(syncAllOverlays);
}

function ensureOverlayListeners(): void {
  if (listenersAttached) return;
  listenersAttached = true;
  globalThis.addEventListener("scroll", scheduleOverlaySync, {
    passive: true,
    capture: true,
  });
  globalThis.addEventListener("resize", scheduleOverlaySync, { passive: true });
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

function applyRegionOverlays(
  element: HTMLElement,
  regions: NormalizedBox[],
): void {
  ensureOverlayListeners();
  clearRegionOverlays(element);

  const root = getOverlayRoot();
  const overlays = regions.map(() => {
    const overlay = document.createElement("div");
    overlay.className = CLASS_REGION_OVERLAY;
    root.append(overlay);
    return overlay;
  });

  regionRecords.set(element, { regions, overlays });
  element.classList.add(CLASS_REGION_BLUR);
  resizeObserver?.observe(element);
  attachHoverListeners(element);
  scheduleOverlaySync();
}

// Inject synchronous document_start CSS so unverified media never flashes unblurred
export function injectPreloadBlurCss(): void {
  const root = document.documentElement;
  if (document.querySelector(`#${PRELOAD_STYLE_ID}`)) return;
  const style = document.createElement("style");
  style.id = PRELOAD_STYLE_ID;
  style.textContent =
    "img:not([data-gg-checked]),video:not([data-gg-checked]){filter:blur(22px) grayscale(100%) !important;}";
  root.append(style);
}

export function removePreloadBlurCss(): void {
  document.querySelector(`#${PRELOAD_STYLE_ID}`)?.remove();
}

export function markElementChecked(element: HTMLElement): void {
  element.dataset["ggChecked"] = "1";
}

// Inject or update the single page stylesheet without touching inline element styles
export function syncBlurStyles(
  settings: GazeGuardSettings,
  activeForSite = true,
): void {
  activeHoverDelayMs = settings.hoverDelayMs;
  activeRevealOnHover = settings.revealOnHover;
  removePreloadBlurCss();

  const root = document.documentElement;
  root.classList.toggle(CLASS_HOVER_ENABLED, settings.revealOnHover);

  let style = document.querySelector(`#${STYLE_ID}`);
  if (!(style instanceof HTMLStyleElement)) {
    style = document.createElement("style");
    style.id = STYLE_ID;
    const target = document.querySelector("head") ?? root;
    target.append(style);
  }
  style.textContent = buildCss(settings, activeForSite);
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

// Apply targeted region overlays for face hits or fallback to full-element blur for NSFW
export function applyDecision(
  element: HTMLElement,
  decision: DetectionDecision,
  raw?: RawPrediction,
): void {
  trackedElements.add(element);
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
