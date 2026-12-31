// Pure CSS stylesheet builders, blur style variants, object-fit geometry, and region box merging.

import { OVERLAY_TOKENS } from "./config.ts";
import { DEFAULT_SETTINGS } from "./constants.ts";
import {
  getShadowRoot,
  isSvgImageElement,
  type MediaElement,
} from "./domScanner.ts";
import type { GazeGuardSettings, NormalizedBox } from "./types.ts";

export { OVERLAY_TOKENS } from "./config.ts";

export const STYLE_ID = "gazeguard-style";
export const PRELOAD_STYLE_ID = "gazeguard-preload-style";
export const OVERLAY_ROOT_ID = "gazeguard-overlay-root";
export const OVERLAY_ROOT_ATTR = "data-gg-overlay-root";
export const OVERLAY_DOC_CLASS = "gg-overlay-doc";
export const OVERLAY_FIXED_CLASS = "gg-overlay-fixed";
export const CLASS_BLUR = "gg-blur";
export const CLASS_BG_COVER = "gg-bg-cover";
export const CLASS_REGION_BLUR = "gg-region-blur";
export const CLASS_REGION_OVERLAY = "gg-blur-region";
export const CLASS_PENDING = "gg-blur-pending";
export const CLASS_REVEALED = "gg-revealed";
export const CLASS_HOVER_IMG = "gg-hover-img";
export const CLASS_HOVER_VID = "gg-hover-vid";

export interface PixelRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface CachedObjectBoxStyle {
  fit: string;
  position: string;
}

// Build preload selectors for enabled media types, skipping exact tiny icons and pure SVGs
export function buildPreloadSelector(settings: GazeGuardSettings): string {
  const parts: string[] = [];
  if (settings.blurImages) {
    parts.push(
      'img:not([data-gg-checked]):not([width="16"][height="16"]):not([width="20"][height="20"]):not([src$=".svg" i]):not([src$=".ico" i]):not([src^="data:image/svg" i])',
      "svg image:not([data-gg-checked])",
    );
    if (settings.blurBackgrounds) {
      parts.push(
        '[style*="background-image"][style*="url("]:not([data-gg-checked])',
        '[style*="background:"][style*="url("]:not([data-gg-checked])',
        '[style*="background-image"][style*="image-set("]:not([data-gg-checked])',
      );
    }
  }
  if (settings.blurVideos) {
    parts.push("video:not([data-gg-checked])");
  }
  return parts.join(",\n");
}

// Emit synchronous document_start preload CSS with valid comma-separated selectors and 6.5s failsafe
export function buildPreloadCssText(
  settings: GazeGuardSettings = DEFAULT_SETTINGS,
): string {
  const selector = buildPreloadSelector(settings).replaceAll("\n", " ");
  if (!selector) return "";
  const gray = settings.grayscale ? " grayscale(100%)" : "";
  const blur = `blur(${String(settings.blurRadiusPx)}px)${gray}`;
  return `@keyframes gg-preload-safe{0%,94%{filter:${blur};}100%{filter:none;}}${selector}{animation:gg-preload-safe ${OVERLAY_TOKENS.failsafeDuration} linear forwards !important;}`;
}

function buildBackgroundCoverValue(settings: GazeGuardSettings): string {
  if (settings.blurStyle === "solid") {
    return `linear-gradient(${OVERLAY_TOKENS.solidSurface}, ${OVERLAY_TOKENS.solidSurface})`;
  }
  if (settings.blurStyle === "darkBlur") {
    return "linear-gradient(135deg, rgba(15, 23, 42, 0.72), rgba(30, 41, 59, 0.78))";
  }
  return OVERLAY_TOKENS.bgCoverGradient;
}

function buildElementFilter(settings: GazeGuardSettings): string {
  const radius = `blur(${String(settings.blurRadiusPx)}px)`;
  const gray = settings.grayscale ? " grayscale(100%)" : "";
  if (settings.blurStyle === "darkBlur") {
    return `${radius}${gray} brightness(0.4) contrast(0.85)`;
  }
  if (settings.blurStyle === "solid") {
    return "brightness(0) blur(2px)";
  }
  return `${radius}${gray}`;
}

function buildRegionOverlayBody(
  settings: GazeGuardSettings,
  blurFilter: string,
): string {
  if (settings.blurStyle === "solid") {
    return `
  border-radius: ${OVERLAY_TOKENS.solidRadius} !important;
  background: ${OVERLAY_TOKENS.solidSurface} !important;`;
  }
  const tint =
    settings.blurStyle === "darkBlur"
      ? OVERLAY_TOKENS.darkRegionTint
      : OVERLAY_TOKENS.regionTint;
  return `
  border-radius: ${OVERLAY_TOKENS.regionRadius} !important;
  backdrop-filter: ${blurFilter} !important;
  -webkit-backdrop-filter: ${blurFilter} !important;
  background: ${tint} !important;`;
}

// Generate CSS rules where @keyframes owns pending/preload filter so the 6.5s failsafe always fires
export function buildBlurCss(
  settings: GazeGuardSettings,
  activeForSite = true,
): string {
  const blurFilter = buildElementFilter(settings);
  const regionBody = buildRegionOverlayBody(settings, blurFilter);
  const bgCoverValue = buildBackgroundCoverValue(settings);
  const isProtectionActive = activeForSite && settings.status === "active";
  const preloadSelector =
    isProtectionActive && settings.blurryStart
      ? buildPreloadSelector(settings)
      : "";
  const preloadRule = preloadSelector
    ? `
${preloadSelector} {
  animation: gg-pending-failsafe ${OVERLAY_TOKENS.failsafeDuration} linear forwards !important;
}
`
    : "";
  const pendingRule = isProtectionActive
    ? `
.${CLASS_PENDING} {
  animation: gg-pending-failsafe ${OVERLAY_TOKENS.failsafeDuration} linear forwards !important;
}
`
    : "";
  const hoverParts: string[] = [];
  if (settings.revealImagesOnHover) {
    hoverParts.push(
      `html.${CLASS_HOVER_IMG} .${CLASS_BLUR}:not(video):hover`,
      `:host .${CLASS_BLUR}:not(video):hover`,
    );
  }
  if (settings.revealVideosOnHover) {
    hoverParts.push(
      `html.${CLASS_HOVER_VID} video.${CLASS_BLUR}:hover`,
      `:host video.${CLASS_BLUR}:hover`,
    );
  }
  const hoverRule =
    hoverParts.length > 0
      ? `
${hoverParts.join(",\n")} {
  filter: none !important;
  clip-path: none !important;
  transition-delay: ${String(settings.hoverDelayMs)}ms !important;
}
`
      : "";

  // Omit filter !important on pending/preload for 6.5s failsafe; drop clip-path on live <video>
  return `
@keyframes gg-pending-failsafe {
  0%, 94% { filter: ${blurFilter}; }
  100% { filter: none; }
}
${preloadRule}
${pendingRule}
.${CLASS_BLUR} {
  filter: ${blurFilter} !important;
  transition: filter 0.16s ease !important;
}
.${CLASS_BLUR}:not(video) {
  clip-path: inset(0) !important;
  transition: filter 0.16s ease, clip-path 0.16s ease !important;
}
.${CLASS_BG_COVER}:not(.${CLASS_REVEALED}):not([data-gg-hover-revealed="true"]) {
  background-image: ${bgCoverValue} !important;
}
.${CLASS_BLUR}[data-gg-hover-revealed="true"] {
  filter: none !important;
  clip-path: none !important;
  transition-delay: 0ms !important;
}
.${CLASS_REVEALED} {
  filter: none !important;
  clip-path: none !important;
  animation: none !important;
  transition: filter 0.14s ease !important;
}
.${OVERLAY_DOC_CLASS} {
  position: absolute !important;
  top: 0 !important;
  left: 0 !important;
  width: 0 !important;
  height: 0 !important;
  pointer-events: none !important;
  overflow: visible !important;
}
.${OVERLAY_FIXED_CLASS} {
  position: fixed !important;
  inset: 0 !important;
  pointer-events: none !important;
  overflow: hidden !important;
}
.${CLASS_REGION_OVERLAY} {
  position: absolute !important;
  top: 0 !important;
  left: 0 !important;
  pointer-events: none !important;
  contain: layout style !important;${regionBody}
  will-change: transform !important;
}
.${OVERLAY_FIXED_CLASS} .${CLASS_REGION_OVERLAY} {
  position: fixed !important;
}
${hoverRule}
`;
}

const AXIS_KEYWORD_RATIO = new Map<string, number>([
  ["center", 0.5],
  ["top", 0],
  ["left", 0],
  ["bottom", 1],
  ["right", 1],
]);

const SUPPORTED_FITS = new Set(["contain", "cover", "scale-down", "none"]);

// Convert CSS object-position keywords, percentages, and px offsets into pixel offsets
function resolveAxisOffset(
  token: string | undefined,
  availableSpan: number,
): number {
  if (!token) return availableSpan * 0.5;
  const keywordRatio = AXIS_KEYWORD_RATIO.get(token);
  if (keywordRatio !== undefined) return availableSpan * keywordRatio;
  if (token.endsWith("%")) {
    const parsed = Number.parseFloat(token);
    return availableSpan * (Number.isFinite(parsed) ? parsed / 100 : 0.5);
  }
  if (token.endsWith("px")) {
    const parsed = Number.parseFloat(token);
    return Number.isFinite(parsed) ? parsed : availableSpan * 0.5;
  }
  return availableSpan * 0.5;
}

// Support both 2-value and 4-value CSS object-position expressions
function resolveEdgeOffset(
  edge: string,
  distToken: string,
  span: number,
): number {
  const dist = Number.parseFloat(distToken);
  const px = Number.isFinite(dist) ? dist : 0;
  return edge === "right" || edge === "bottom" ? span - px : px;
}

function resolveObjectOffsets(
  objectPosition: string,
  spanX: number,
  spanY: number,
): { offsetX: number; offsetY: number } {
  const parts = objectPosition.trim().split(/\s+/);
  if (parts.length === 4 && parts[0] && parts[1] && parts[2] && parts[3]) {
    return {
      offsetX: resolveEdgeOffset(parts[0], parts[1], spanX),
      offsetY: resolveEdgeOffset(parts[2], parts[3], spanY),
    };
  }
  if (parts.length === 1) {
    const only = parts[0];
    return only === "top" || only === "bottom"
      ? { offsetX: spanX * 0.5, offsetY: resolveAxisOffset(only, spanY) }
      : { offsetX: resolveAxisOffset(only, spanX), offsetY: spanY * 0.5 };
  }
  return {
    offsetX: resolveAxisOffset(parts[0], spanX),
    offsetY: resolveAxisOffset(parts[1], spanY),
  };
}

function resolveFitScale(scaleX: number, scaleY: number, fit: string): number {
  if (fit === "none") return 1;
  if (fit === "cover") return Math.max(scaleX, scaleY);
  if (fit === "scale-down") return Math.min(1, scaleX, scaleY);
  return Math.min(scaleX, scaleY);
}

// Map normalized boxes through CSS object-fit (contain/cover/scale-down/none) and object-position
export function computeRenderedContentBox(
  rect: PixelRect,
  naturalWidth: number,
  naturalHeight: number,
  objectFit: string | CachedObjectBoxStyle,
): PixelRect {
  const fit = typeof objectFit === "string" ? objectFit : objectFit.fit;
  if (
    naturalWidth <= 0 ||
    naturalHeight <= 0 ||
    rect.width <= 0 ||
    rect.height <= 0 ||
    !SUPPORTED_FITS.has(fit)
  ) {
    return rect;
  }
  const position =
    typeof objectFit === "string" ? "50% 50%" : objectFit.position;

  const scale = resolveFitScale(
    rect.width / naturalWidth,
    rect.height / naturalHeight,
    fit,
  );
  const width = naturalWidth * scale;
  const height = naturalHeight * scale;
  const { offsetX, offsetY } = resolveObjectOffsets(
    position,
    rect.width - width,
    rect.height - height,
  );
  return {
    left: rect.left + offsetX,
    top: rect.top + offsetY,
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

  // Merge even slight overlaps (>8%) so dark tint and radial edges never double-stack seams
  const minArea = Math.min(a.width * a.height, b.width * b.height);
  return minArea > 0 && inter / minArea >= 0.08;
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

export interface OverlayStyleMeta extends CachedObjectBoxStyle {
  mirroredX: boolean;
  insetLeft: number;
  insetTop: number;
  insetRight: number;
  insetBottom: number;
}

function parsePxValue(raw: string): number {
  const parsed = Number.parseFloat(raw);
  return Number.isFinite(parsed) ? parsed : 0;
}

function isMirroredScaleX(transform: string): boolean {
  if (!transform || transform === "none") return false;
  if (/scaleX\(\s*-/.test(transform)) return true;
  const matrix = /^matrix\(([^)]+)\)/.exec(transform);
  if (!matrix) return false;
  const values = (matrix[1] ?? "")
    .split(",")
    .map((value) => Number.parseFloat(value));
  const a = values[0] ?? 0;
  const b = values[1] ?? 0;
  const c = values[2] ?? 0;
  const d = values[3] ?? 1;
  return a * d < b * c;
}

// Extract border, padding, object-fit, and horizontal mirror state from computed styles
export function extractOverlayStyleMeta(
  computed: CSSStyleDeclaration,
): OverlayStyleMeta {
  return {
    fit: computed.objectFit || "contain",
    position: computed.objectPosition || "50% 50%",
    mirroredX: isMirroredScaleX(computed.transform),
    insetLeft:
      parsePxValue(computed.borderLeftWidth) +
      parsePxValue(computed.paddingLeft),
    insetTop:
      parsePxValue(computed.borderTopWidth) + parsePxValue(computed.paddingTop),
    insetRight:
      parsePxValue(computed.borderRightWidth) +
      parsePxValue(computed.paddingRight),
    insetBottom:
      parsePxValue(computed.borderBottomWidth) +
      parsePxValue(computed.paddingBottom),
  };
}

// Subtract border and padding insets (swapping horizontally when mirrored) to match content box
export function insetPixelRect(
  rect: PixelRect,
  meta: OverlayStyleMeta,
): PixelRect {
  const leftInset = meta.mirroredX ? meta.insetRight : meta.insetLeft;
  const rightInset = meta.mirroredX ? meta.insetLeft : meta.insetRight;
  return {
    left: rect.left + leftInset,
    top: rect.top + meta.insetTop,
    width: Math.max(0, rect.width - leftInset - rightInset),
    height: Math.max(0, rect.height - meta.insetTop - meta.insetBottom),
  };
}

interface OverlayStyleCache {
  transform: string;
  width: string;
  height: string;
}

const lastOverlayStyles = new WeakMap<HTMLDivElement, OverlayStyleCache>();

// Skip unchanged transform/size writes so stationary overlays avoid style invalidation
function writeOverlayStyle(
  overlay: HTMLDivElement,
  transform: string,
  width: string,
  height: string,
): void {
  const prev = lastOverlayStyles.get(overlay);
  if (
    prev?.transform === transform &&
    prev.width === width &&
    prev.height === height
  ) {
    return;
  }
  overlay.style.transform = transform;
  overlay.style.width = width;
  overlay.style.height = height;
  lastOverlayStyles.set(overlay, { transform, width, height });
}

export interface OverlayMeasurement {
  contentRect: PixelRect;
  clipRect: PixelRect;
  mirroredX: boolean;
  hidden: boolean;
  originLeft?: number;
  originTop?: number;
}

// Compute clipped, mirrored overlay coordinates and commit changed CSS geometry only
export function positionSingleOverlay(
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
  const ox = item.originLeft ?? 0; // Round to whole pixels to prevent sub-pixel layout churn
  const oy = item.originTop ?? 0;
  if (overlay.style.display !== "block") overlay.style.display = "block";
  writeOverlayStyle(
    overlay,
    `translate3d(${String(Math.round(left - ox))}px, ${String(Math.round(top - oy))}px, 0)`,
    `${String(Math.round(width))}px`,
    `${String(Math.round(height))}px`,
  );
}

const CLIP_OVERFLOW_MODES = new Set(["hidden", "clip", "scroll", "auto"]);
const SCROLL_OVERFLOW_MODES = new Set(["scroll", "auto"]);

export interface AncestorMeta {
  clipAncestors: HTMLElement[];
  usesFixed: boolean;
  stackingZ: number;
  parent: HTMLElement | undefined;
  host: HTMLElement;
}

export function buildOverlayRootKey(usesFixed: boolean, z: number): string {
  return `${usesFixed ? "f" : "d"}:${String(z)}`;
}

const VIEWPORT_MARGIN_PX = 240;

export function isRectOutsideViewport(
  r: DOMRect,
  w: number,
  h: number,
): boolean {
  const m = VIEWPORT_MARGIN_PX;
  return (
    r.width < 8 ||
    r.height < 8 ||
    r.bottom < -m ||
    r.top > h + m ||
    r.right < -m ||
    r.left > w + m
  );
}

// Resolve whether overlays mount on documentElement or a custom non-video fullscreen container
export function resolveActiveOverlayHost(): {
  host: HTMLElement;
  inCustomFs: boolean;
} {
  const fs = document.fullscreenElement;
  const inCustomFs =
    fs instanceof HTMLElement && !(fs instanceof HTMLVideoElement);
  return { host: inCustomFs ? fs : document.documentElement, inCustomFs };
}

export function isAncestorMetaValid(
  element: Element,
  meta: AncestorMeta,
): boolean {
  return (
    (element.parentElement ?? undefined) === meta.parent &&
    meta.host === resolveActiveOverlayHost().host
  );
}

// Mount or reuse a z-layered overlay root under host so headers/dropdowns stay above blur boxes
export function ensureRootNode(
  current: HTMLDivElement | undefined,
  usesFixed: boolean,
  stackingZ: number,
  host: HTMLElement,
): HTMLDivElement {
  const root =
    current?.isConnected === true ? current : document.createElement("div");
  root.className = usesFixed ? OVERLAY_FIXED_CLASS : OVERLAY_DOC_CLASS;
  root.setAttribute(OVERLAY_ROOT_ATTR, "1");
  root.style.setProperty("z-index", String(stackingZ), "important");
  if (!usesFixed && stackingZ === 0) root.id = OVERLAY_ROOT_ID;
  else if (root.id === OVERLAY_ROOT_ID) root.removeAttribute("id");
  if (root.parentElement !== host) host.append(root);
  return root;
}

// Walk across open ShadowRoot host boundaries so overlays clip cleanly inside shadow trees
export function nextAncestorElement(node: Element): HTMLElement | undefined {
  if (node.parentElement) return node.parentElement;
  const root = node.getRootNode();
  return root instanceof ShadowRoot && root.host instanceof HTMLElement
    ? root.host
    : undefined;
}

function isFixedOrScrollContainer(
  parent: HTMLElement,
  style: CSSStyleDeclaration,
): boolean {
  return (
    style.position === "fixed" ||
    style.position === "sticky" ||
    (parent !== document.documentElement &&
      (SCROLL_OVERFLOW_MODES.has(style.overflowX) ||
        SCROLL_OVERFLOW_MODES.has(style.overflowY)))
  );
}

function readPositiveZIndex(
  style: CSSStyleDeclaration,
  parent: HTMLElement | undefined,
): number {
  const parentDisplay = parent ? getComputedStyle(parent).display : undefined;
  const isFlexOrGridChild =
    parentDisplay === "flex" ||
    parentDisplay === "inline-flex" ||
    parentDisplay === "grid" ||
    parentDisplay === "inline-grid";
  if (!isFlexOrGridChild && style.position === "static") return 0;
  const parsed = Number.parseInt(style.zIndex, 10);
  return Number.isFinite(parsed) && parsed > 0
    ? Math.min(2_147_483_646, parsed)
    : 0;
}

function isElementPinned(elStyle: CSSStyleDeclaration): boolean {
  const fs = document.fullscreenElement;
  return (
    elStyle.position === "fixed" ||
    elStyle.position === "sticky" ||
    (fs instanceof HTMLElement && !(fs instanceof HTMLVideoElement))
  );
}

function stepAncestorMeta(
  parent: HTMLElement,
  clipAncestors: HTMLElement[],
): {
  usesFixed: boolean;
  stackingZ: number;
  nextParent: HTMLElement | undefined;
} {
  const style = getComputedStyle(parent);
  if (
    CLIP_OVERFLOW_MODES.has(style.overflowX) ||
    CLIP_OVERFLOW_MODES.has(style.overflowY)
  ) {
    clipAncestors.push(parent);
  }
  const nextParent = nextAncestorElement(parent);
  return {
    usesFixed: isFixedOrScrollContainer(parent, style),
    stackingZ: readPositiveZIndex(style, nextParent),
    nextParent,
  };
}

// Track clip ancestors, scroll mode, and outermost root stacking z-index relative to active host
export function inspectAncestorMeta(element: Element): AncestorMeta {
  const clipAncestors: HTMLElement[] = [];
  const elStyle = getComputedStyle(element);
  const { host, inCustomFs } = resolveActiveOverlayHost();
  const directParent = element.parentElement ?? undefined;
  let usesFixed = isElementPinned(elStyle) || inCustomFs;
  let parent = nextAncestorElement(element);
  let stackingZ = readPositiveZIndex(elStyle, parent);
  for (let depth = 0; parent && depth < 48; depth += 1) {
    if (parent === host || parent === document.documentElement) break;
    const step = stepAncestorMeta(parent, clipAncestors);
    if (step.usesFixed) usesFixed = true;
    if (step.stackingZ > 0) stackingZ = step.stackingZ;
    parent = step.nextParent;
  }
  return { clipAncestors, usesFixed, stackingZ, parent: directParent, host };
}

// Clip doc-flow overlays to overflow ancestors only (viewport clips naturally on the GPU)
export function computeVisibleClipRect(
  clipAncestors: readonly HTMLElement[],
  rect: DOMRect,
  usesFixed: boolean,
): PixelRect {
  let left = usesFixed ? Math.max(0, rect.left) : rect.left;
  let top = usesFixed ? Math.max(0, rect.top) : rect.top;
  let right = usesFixed ? Math.min(window.innerWidth, rect.right) : rect.right;
  let bottom = usesFixed
    ? Math.min(window.innerHeight, rect.bottom)
    : rect.bottom;
  const fsEl = document.fullscreenElement;
  for (const parent of clipAncestors) {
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

// Reuse overlay nodes across decisions so updated boxes never flash or remount
export function syncOverlayNodes(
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

// Check active blur classes without narrowing typed MediaElement values to never
export function hasBlurClass(node: MediaElement): boolean {
  return (
    node.classList.contains(CLASS_BLUR) ||
    node.classList.contains(CLASS_BG_COVER) ||
    node.classList.contains(CLASS_REGION_BLUR)
  );
}

export function isBlurredNode(node: unknown): node is MediaElement {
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
