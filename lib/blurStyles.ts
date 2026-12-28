// Pure CSS stylesheet builders, object-fit content box geometry, and region box merging.

import { OVERLAY_TOKENS } from "./config.ts";
import type { GazeGuardSettings, NormalizedBox } from "./types.ts";

export const STYLE_ID = "gazeguard-style";
export const PRELOAD_STYLE_ID = "gazeguard-preload-style";
export const OVERLAY_ROOT_ID = "gazeguard-overlay-root";
export const CLASS_BLUR = "gg-blur";
export const CLASS_BG_COVER = "gg-bg-cover";
export const CLASS_REGION_BLUR = "gg-region-blur";
export const CLASS_REGION_OVERLAY = "gg-blur-region";
export const CLASS_PENDING = "gg-blur-pending";
export const CLASS_REVEALED = "gg-revealed";
export const CLASS_HOVER_ENABLED = "gg-hover-enabled";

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

// Build preload selectors only for enabled media types, skipping gradients and aria-hidden elements
export function buildPreloadSelector(settings: GazeGuardSettings): string {
  const parts: string[] = [];
  if (settings.blurImages) {
    parts.push(
      "img:not([data-gg-checked])",
      "svg image:not([data-gg-checked])",
    );
    if (settings.blurBackgrounds) {
      parts.push(
        '[style*="background-image"][style*="url("]:not([data-gg-checked]):not([aria-hidden="true"])',
      );
    }
  }
  if (settings.blurVideos) {
    parts.push("video:not([data-gg-checked])");
  }
  return parts.join(",\n");
}

// Generate CSS rules where @keyframes owns pending/preload filter so the 6.5s failsafe always fires
export function buildBlurCss(
  settings: GazeGuardSettings,
  activeForSite = true,
): string {
  const gray = settings.grayscale ? " grayscale(100%)" : "";
  const blurFilter = `blur(${String(settings.blurRadiusPx)}px)${gray}`;
  const preloadSelector =
    activeForSite && settings.status === "active" && settings.blurryStart
      ? buildPreloadSelector(settings)
      : "";
  const preloadRule = preloadSelector
    ? `
${preloadSelector} {
  animation: gg-pending-failsafe ${OVERLAY_TOKENS.failsafeDuration} linear forwards !important;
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

  // Omit filter !important on pending/preload so CSS Cascade lets @keyframes clear at 100%
  return `
@keyframes gg-pending-failsafe {
  0%, 94% { filter: ${blurFilter}; }
  100% { filter: none; }
}
${preloadRule}
.${CLASS_PENDING} {
  animation: gg-pending-failsafe ${OVERLAY_TOKENS.failsafeDuration} linear forwards !important;
}
.${CLASS_BLUR} {
  filter: ${blurFilter} !important;
  transition: filter 0.16s ease !important;
}
.${CLASS_BG_COVER}:not(.${CLASS_REVEALED}) {
  background-image: linear-gradient(135deg, #1e293b, #0f172a) !important;
}
.${CLASS_REVEALED} {
  filter: none !important;
  animation: none !important;
}
#${OVERLAY_ROOT_ID} {
  position: fixed !important;
  inset: 0 !important;
  pointer-events: none !important;
  z-index: ${OVERLAY_TOKENS.overlayZIndex} !important;
  overflow: hidden !important;
}
.${CLASS_REGION_OVERLAY} {
  position: fixed !important;
  top: 0 !important;
  left: 0 !important;
  pointer-events: none !important;
  border-radius: ${OVERLAY_TOKENS.regionRadius} !important;
  backdrop-filter: ${blurFilter} !important;
  -webkit-backdrop-filter: ${blurFilter} !important;
  background: ${OVERLAY_TOKENS.regionTint} !important;
  -webkit-mask-image: ${OVERLAY_TOKENS.regionMask} !important;
  mask-image: ${OVERLAY_TOKENS.regionMask} !important;
  will-change: transform !important;
}
${hoverRule}
`;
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
