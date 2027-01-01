// Pure CSS stylesheet builders, blur style variants, object-fit geometry, and region box merging.

import { OVERLAY_TOKENS } from "./config.ts";
import { DEFAULT_SETTINGS } from "./constants.ts";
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

// Exclude decorative icons, empty lazy-load spacers, and SVG URLs with query strings
const PRELOAD_IMG_EXCLUSIONS =
  ':not([data-gg-checked]):not([src=""]):not([src^="data:image/svg" i])' +
  ':not([src*=".svg" i]):not([src*=".ico" i])' +
  ':not([width="16"][height="16"]):not([width="20"][height="20"])' +
  ':not([width="24"][height="24"])' +
  ':not([aria-hidden="true"][width="16"]):not([aria-hidden="true"][width="20"]):not([aria-hidden="true"][width="24"])';

// Build text-safe document_start selectors; background containers need JS to protect foreground text
export function buildPreloadSelector(settings: GazeGuardSettings): string {
  const parts: string[] = [];
  if (settings.blurImages) {
    parts.push(
      `img${PRELOAD_IMG_EXCLUSIONS}`,
      "svg image:not([data-gg-checked])",
    );
  }
  if (settings.blurVideos && settings.blurMode === "full") {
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

// Build hover/focus reveal rules for blurred media and text-safe background covers
function buildHoverCss(settings: GazeGuardSettings): string {
  const hoverParts: string[] = [];
  const bgHoverParts: string[] = [];
  if (settings.revealImagesOnHover) {
    hoverParts.push(
      `html.${CLASS_HOVER_IMG} .${CLASS_BLUR}:not(video):hover`,
      `:host .${CLASS_BLUR}:not(video):hover`,
    );
    bgHoverParts.push(
      `html.${CLASS_HOVER_IMG} .${CLASS_BG_COVER}:hover:not(.${CLASS_REVEALED})`,
      `html.${CLASS_HOVER_IMG} .${CLASS_BG_COVER}:focus-visible:not(.${CLASS_REVEALED})`,
      `:host .${CLASS_BG_COVER}:hover:not(.${CLASS_REVEALED})`,
      `:host .${CLASS_BG_COVER}:focus-visible:not(.${CLASS_REVEALED})`,
    );
  }
  if (settings.revealVideosOnHover) {
    hoverParts.push(
      `html.${CLASS_HOVER_VID} video.${CLASS_BLUR}:hover`,
      `:host video.${CLASS_BLUR}:hover`,
    );
  }
  let css = "";
  if (hoverParts.length > 0) {
    css += `
${hoverParts.join(",\n")} {
  filter: none !important;
  clip-path: none !important;
  transition-delay: ${String(settings.hoverDelayMs)}ms !important;
}
`;
  }

  // Pure-CSS background reveal restores the original background captured in --gg-underlying-bg
  if (bgHoverParts.length > 0) {
    css += `
${bgHoverParts.join(",\n")} {
  background-image: var(--gg-underlying-bg) !important;
  transition-delay: ${String(settings.hoverDelayMs)}ms !important;
}
`;
  }
  return css;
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
  const hoverRule = buildHoverCss(settings);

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
  overflow: visible !important;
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

// CSS object-position axis keywords with normalized ratios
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

const REGION_MERGE_OVERLAP_RATIO = 0.6;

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

  // Reserve unions for near-duplicate boxes so neighboring people stay tightly masked
  const minArea = Math.min(a.width * a.height, b.width * b.height);
  return minArea > 0 && inter / minArea >= REGION_MERGE_OVERLAP_RATIO;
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

// Iterate merge passes until no further overlaps remain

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
