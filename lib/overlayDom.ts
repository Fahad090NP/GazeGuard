// Overlay DOM geometry, computed-style metadata, root layering, and blurred hit-testing.

// Overlay DOM imports shared style tokens, config limits, and media element guards

import {
  CLASS_BG_COVER,
  CLASS_BLUR,
  CLASS_REGION_BLUR,
  CLASS_REGION_OVERLAY,
  CLASS_REVEALED,
  OVERLAY_DOC_CLASS,
  OVERLAY_FIXED_CLASS,
  OVERLAY_ROOT_ATTR,
  OVERLAY_ROOT_ID,
  type CachedObjectBoxStyle,
  type PixelRect,
} from "./blurStyles.ts";
import { OVERLAY_TOKENS } from "./config.ts";
import {
  getShadowRoot,
  isSvgImageElement,
  type MediaElement,
} from "./domScanner.ts";
import type { NormalizedBox } from "./types.ts";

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
  if (width < 3 || height < 3) {
    if (overlay.style.display !== "none") overlay.style.display = "none";
    return;
  }

  // Round to whole pixels to prevent sub-pixel layout churn
  const ox = item.originLeft ?? 0;
  const oy = item.originTop ?? 0;
  if (overlay.style.display !== "block") overlay.style.display = "block";
  writeOverlayStyle(
    overlay,
    `translate3d(${String(Math.round(left - ox))}px, ${String(Math.round(top - oy))}px, 0)`,
    `${String(Math.round(width))}px`,
    `${String(Math.round(height))}px`,
  );
}

// Overflow modes that clip descendant overlays and modes that create scroll containers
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

  // Stay above site chrome (YouTube hover players, sticky headers, modal rails) on every platform
  const effectiveZ = Math.max(
    stackingZ + 1,
    Number.parseInt(OVERLAY_TOKENS.overlayZIndex, 10),
  );
  root.style.setProperty("z-index", String(effectiveZ), "important");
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

// Detect positioned, sticky, or scroll containers that establish an overlay coordinate baseline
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

// Fullscreen non-video elements pin overlays to the custom fullscreen container
function isElementPinned(elStyle: CSSStyleDeclaration): boolean {
  const fs = document.fullscreenElement;
  return (
    elStyle.position === "fixed" ||
    elStyle.position === "sticky" ||
    (fs instanceof HTMLElement && !(fs instanceof HTMLVideoElement))
  );
}

// Collect clip ancestors and coordinate baseline for one ancestor step
function stepAncestorMeta(
  parent: HTMLElement,
  clipAncestors: HTMLElement[],
): {
  usesFixed: boolean;
  stackingZ: number;
  nextParent: HTMLElement | undefined;
} {
  const style = getComputedStyle(parent);

  // Body/html scroll roots often report zero height on SPAs; viewport already clips them
  if (
    parent !== document.body &&
    parent !== document.documentElement &&
    (CLIP_OVERFLOW_MODES.has(style.overflowX) ||
      CLIP_OVERFLOW_MODES.has(style.overflowY))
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

// Intersect overlay bounds with real clipping containers, ignoring collapsed wrappers
export function intersectClipAncestors(
  rect: PixelRect,
  bounds: readonly PixelRect[],
): PixelRect {
  let left = rect.left;
  let top = rect.top;
  let right = rect.left + rect.width;
  let bottom = rect.top + rect.height;

  // Ignore collapsed wrappers that would erase overlays
  for (const p of bounds) {
    if (p.width < 8 || p.height < 8) continue;
    left = Math.max(left, p.left);
    top = Math.max(top, p.top);
    right = Math.min(right, p.left + p.width);
    bottom = Math.min(bottom, p.top + p.height);
  }
  return {
    left,
    top,
    width: Math.max(0, right - left),
    height: Math.max(0, bottom - top),
  };
}

// Clip doc-flow overlays to overflow ancestors only (viewport clips naturally on the GPU)
export function computeVisibleClipRect(
  clipAncestors: readonly HTMLElement[],
  rect: DOMRect,
  usesFixed: boolean,
): PixelRect {
  const initial: PixelRect = {
    left: usesFixed ? Math.max(0, rect.left) : rect.left,
    top: usesFixed ? Math.max(0, rect.top) : rect.top,
    width:
      (usesFixed ? Math.min(window.innerWidth, rect.right) : rect.right) -
      (usesFixed ? Math.max(0, rect.left) : rect.left),
    height:
      (usesFixed ? Math.min(window.innerHeight, rect.bottom) : rect.bottom) -
      (usesFixed ? Math.max(0, rect.top) : rect.top),
  };
  const fsEl = document.fullscreenElement;
  const bounds: PixelRect[] = [];
  for (const parent of clipAncestors) {
    if (fsEl && !fsEl.contains(parent)) break;
    const p = parent.getBoundingClientRect();
    bounds.push({
      left: p.left,
      top: p.top,
      width: p.width,
      height: p.height,
    });
  }
  return intersectClipAncestors(initial, bounds);
}

// Hide overlays when hidden by CSS visibility, offscreen, native-video fullscreen, or revealed
export function isElementHiddenForOverlay(
  element: MediaElement,
  rect: DOMRect,
  clipRect: PixelRect,
): boolean {
  const invisible = !element.checkVisibility({
    checkVisibilityCSS: true,
    checkOpacity: true,
  });
  const offscreen =
    rect.width < 8 ||
    rect.height < 8 ||
    clipRect.width < 3 ||
    clipRect.height < 3;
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
