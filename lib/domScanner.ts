// DOM media discovery, multi-layer CSS background extraction, Shadow DOM, and false-positive filtering.

import { safeHostname } from "./url.ts";

export type DirectMediaElement =
  HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | SVGImageElement;

export type MediaElement = HTMLElement | SVGImageElement;

// Non-rendering and inline text tags rarely host class-based background media
const NON_MEDIA_TAGS = new Set([
  "SCRIPT",
  "STYLE",
  "META",
  "LINK",
  "HEAD",
  "TITLE",
  "NOSCRIPT",
  "TEMPLATE",
  "BR",
  "HR",
  "SVG",
  "PATH",
  "CIRCLE",
  "RECT",
  "POLYGON",
  "G",
  "DEFS",
  "INPUT",
  "TEXTAREA",
  "SELECT",
  "OPTION",
  "BUTTON",
  "LABEL",
  "P",
  "H1",
  "H2",
  "H3",
  "H4",
  "H5",
  "H6",
  "CODE",
  "PRE",
  "SPAN",
  "STRONG",
  "EM",
  "B",
  "I",
  "SMALL",
  "CITE",
  "ABBR",
  "TIME",
  "MARK",
  "SUB",
  "SUP",
  "Q",
  "KBD",
  "SAMP",
  "VAR",
]);

export const CONTAINER_BG_TAGS = new Set([
  "DIV",
  "FIGURE",
  "A",
  "SECTION",
  "ARTICLE",
  "LI",
  "HEADER",
  "FOOTER",
  "NAV",
  "MAIN",
  "ASIDE",
  "TD",
  "TH",
  "BUTTON",
]);

const URL_START_TOKEN = "url(";
const IMAGE_SET_TOKEN = "image-set(";
const SVG_DATA_SCHEME = "data:image/svg+xml";
const ABOUT_SCHEME = "about:";
const JAVASCRIPT_SCHEME = "javascript:";
const MAX_BG_CHILDREN = 20;

interface ExtensionDomApi {
  openOrClosedShadowRoot?: (element: Element) => ShadowRoot | undefined;
}

// Standard built-in HTML tags allowed by the DOM spec to attach author shadow roots
const SHADOW_HOST_TAGS = new Set([
  "ARTICLE",
  "ASIDE",
  "BLOCKQUOTE",
  "BODY",
  "DIV",
  "FOOTER",
  "H1",
  "H2",
  "H3",
  "H4",
  "H5",
  "H6",
  "HEADER",
  "MAIN",
  "NAV",
  "P",
  "SECTION",
  "SPAN",
]);

function canHostShadowRoot(element: Element): element is HTMLElement {
  return (
    typeof HTMLElement !== "undefined" &&
    element instanceof HTMLElement &&
    (element.tagName.includes("-") || SHADOW_HOST_TAGS.has(element.tagName))
  );
}

function resolveExtensionDomApi(): ExtensionDomApi | undefined {
  const nsBrowser = Reflect.get(globalThis, "browser") as
    { dom?: ExtensionDomApi } | undefined;
  if (nsBrowser?.dom) return nsBrowser.dom;
  const nsChrome = Reflect.get(globalThis, "chrome") as
    { dom?: ExtensionDomApi } | undefined;
  return nsChrome?.dom;
}

// Access open and closed shadow roots safely; Chrome's dom API throws on non-HTMLElement nodes
export function getShadowRoot(element: Element): ShadowRoot | undefined {
  if (element.shadowRoot) return element.shadowRoot;
  if (!canHostShadowRoot(element)) return undefined;
  const domApi = resolveExtensionDomApi();
  if (domApi?.openOrClosedShadowRoot) {
    try {
      const closed = domApi.openOrClosedShadowRoot(element);
      if (closed) return closed;
    } catch (error: unknown) {
      console.warn("domScanner: openOrClosedShadowRoot failed", error);
    }
  }
  return undefined;
}

export function isSvgImageElement(node: unknown): node is SVGImageElement {
  return (
    typeof SVGImageElement !== "undefined" && node instanceof SVGImageElement
  );
}

// Read an ASCII code point without repeating nullish fallbacks at call sites
function codeAt(value: string, index: number): number {
  return value.codePointAt(index) ?? 0;
}

// Compare a prefix case-insensitively without allocating a lowercased copy
function matchesAsciiPrefix(
  value: string,
  start: number,
  lowerLiteral: string,
): boolean {
  if (value.length - start < lowerLiteral.length) return false;
  for (let i = 0; i < lowerLiteral.length; i += 1) {
    if ((codeAt(value, start + i) | 32) !== lowerLiteral.codePointAt(i)) {
      return false;
    }
  }
  return true;
}

function findVisibleStart(value: string): number {
  const length = value.length;
  let start = 0;
  while (start < length && codeAt(value, start) <= 32) start += 1;
  return start;
}

function hasSkippableScheme(value: string, start: number): boolean {
  return (
    matchesAsciiPrefix(value, start, SVG_DATA_SCHEME) ||
    matchesAsciiPrefix(value, start, ABOUT_SCHEME) ||
    matchesAsciiPrefix(value, start, JAVASCRIPT_SCHEME)
  );
}

function isDataScheme(value: string, start: number): boolean {
  return matchesAsciiPrefix(value, start, "data:");
}

// Locate where the query string or hash begins so extension checks stay in place
function findPathEnd(value: string, start: number): number {
  for (let i = start; i < value.length; i += 1) {
    const code = codeAt(value, i);
    if (code === 63 || code === 35) return i;
  }
  return value.length;
}

function trimPathEnd(value: string, start: number, end: number): number {
  let cursor = end;
  while (cursor > start && codeAt(value, cursor - 1) <= 32) cursor -= 1;
  return cursor;
}

function hasSvgOrIcoExtension(
  value: string,
  start: number,
  end: number,
): boolean {
  if (end - start < 4 || codeAt(value, end - 4) !== 46) return false;
  const ext1 = codeAt(value, end - 3) | 32;
  const ext2 = codeAt(value, end - 2) | 32;
  const ext3 = codeAt(value, end - 1) | 32;
  return (
    (ext1 === 115 && ext2 === 118 && ext3 === 103) ||
    (ext1 === 105 && ext2 === 99 && ext3 === 111)
  );
}

function hasSkippableExtension(value: string, start: number): boolean {
  const pathEnd = findPathEnd(value, start);
  const query = value.slice(pathEnd).toLowerCase();

  // Do not skip SVG proxy URLs requesting rasterized formats via query params
  if (
    query.includes("format=png") ||
    query.includes("format=jpg") ||
    query.includes("format=jpeg") ||
    query.includes("format=webp")
  ) {
    return false;
  }
  const end = trimPathEnd(value, start, pathEnd);
  return hasSvgOrIcoExtension(value, start, end);
}

// Skip SVG/ICO assets and non-network schemes without lowercasing whole data URLs
export function isSkippableUrl(url: string): boolean {
  const start = findVisibleStart(url);
  if (start >= url.length || hasSkippableScheme(url, start)) return true;

  // Only data:image/ payloads are raster media; other data: schemes are undecodable
  if (isDataScheme(url, start)) {
    return !matchesAsciiPrefix(url, start + 5, "image/");
  }
  return hasSkippableExtension(url, start);
}

// Find the closing ')' for an unquoted url(...) handling escaped and balanced parentheses
function findUnquotedUrlEnd(raw: string, start: number): number {
  let depth = 0;
  for (let i = start; i < raw.length; i += 1) {
    const ch = raw.charAt(i);
    if (ch === "\\") {
      i += 1;
      continue;
    }
    if (ch === "(") {
      depth += 1;
      continue;
    }
    if (ch !== ")") {
      continue;
    }

    if (depth === 0) return i;
    depth -= 1;
  }
  return -1;
}

// Decode CSS escapes (\20, \+, \\, \() so extracted URLs match network/cache keys
function unescapeCssToken(token: string): string {
  let out = "";
  for (let i = 0; i < token.length; i += 1) {
    if (token.charAt(i) !== "\\" || i + 1 >= token.length) {
      out += token.charAt(i);
      continue;
    }
    const hex = /^[0-9a-fA-F]{1,6}/.exec(token.slice(i + 1));
    if (hex) {
      const code = Number.parseInt(hex[0], 16);
      if (code > 0 && code <= 1_114_111) out += String.fromCodePoint(code);
      i += hex[0].length;
      const space = token.charAt(i + 1);
      if (space === " " || space === "\t") i += 1;
      continue;
    }
    out += token.charAt(i + 1);
    i += 1;
  }
  return out;
}

// Parse one url(...) token starting right after "url(" and return its value + next cursor
function parseUrlToken(
  raw: string,
  start: number,
): { url: string; nextIndex: number } | undefined {
  let cursor = start;
  while (cursor < raw.length && codeAt(raw, cursor) <= 32) cursor += 1;
  const quote = raw.charAt(cursor);
  if (quote === '"' || quote === "'") {
    const closeQuote = raw.indexOf(quote, cursor + 1);
    if (closeQuote <= cursor + 1) return undefined;
    return {
      url: unescapeCssToken(raw.slice(cursor + 1, closeQuote).trim()),
      nextIndex: closeQuote + 1,
    };
  }
  const closeParen = findUnquotedUrlEnd(raw, cursor);
  if (closeParen <= cursor) return undefined;
  return {
    url: unescapeCssToken(raw.slice(cursor, closeParen).trim()),
    nextIndex: closeParen + 1,
  };
}

function readImageSetCandidate(
  backgroundImage: string,
  lower: string,
  cursor: number,
): { url?: string; nextIndex: number } | undefined {
  if (matchesAsciiPrefix(lower, cursor, URL_START_TOKEN)) {
    const parsed = parseUrlToken(
      backgroundImage,
      cursor + URL_START_TOKEN.length,
    );
    return parsed
      ? { url: parsed.url, nextIndex: parsed.nextIndex }
      : undefined;
  }
  const ch = backgroundImage.charAt(cursor);
  if (ch === '"' || ch === "'") {
    const close = backgroundImage.indexOf(ch, cursor + 1);
    if (close <= cursor + 1) return undefined;
    return {
      url: backgroundImage.slice(cursor + 1, close).trim(),
      nextIndex: close + 1,
    };
  }
  return ch === ")" ? undefined : { nextIndex: cursor + 1 };
}

// Extract a quoted or url(...) image URL from CSS image-set(...) notation
function extractImageSetUrl(backgroundImage: string): string | undefined {
  let tokenIndex = -1;
  for (let i = 0; i < backgroundImage.length; i += 1) {
    if (matchesAsciiPrefix(backgroundImage, i, IMAGE_SET_TOKEN)) {
      tokenIndex = i;
      break;
    }
  }
  if (tokenIndex === -1) return undefined;
  let cursor = tokenIndex + IMAGE_SET_TOKEN.length;

  while (cursor < backgroundImage.length) {
    const step = readImageSetCandidate(
      backgroundImage,
      backgroundImage,
      cursor,
    );
    if (!step) break;
    if (step.url && !isSkippableUrl(step.url)) return step.url;
    cursor = step.nextIndex;
  }
  return undefined;
}

// Extract the first non-skippable raster URL from multi-layer background-image or image-set
export function extractBackgroundUrl(
  backgroundImage: string,
): string | undefined {
  if (!backgroundImage || backgroundImage === "none") return undefined;
  let cursor = 0;
  let fallback: string | undefined;

  while (cursor < backgroundImage.length) {
    if (!matchesAsciiPrefix(backgroundImage, cursor, URL_START_TOKEN)) {
      cursor += 1;
      continue;
    }
    const parsed = parseUrlToken(
      backgroundImage,
      cursor + URL_START_TOKEN.length,
    );
    if (!parsed) {
      cursor += URL_START_TOKEN.length;
      continue;
    }
    cursor = parsed.nextIndex;
    if (!parsed.url) continue;
    if (!isSkippableUrl(parsed.url)) return parsed.url;
    fallback ??= parsed.url;
  }

  return extractImageSetUrl(backgroundImage) ?? fallback;
}

export function isEligibleDimensions(
  width: number,
  height: number,
  minSizePx: number,
): boolean {
  return width > 0 && height > 0 && width >= minSizePx && height >= minSizePx;
}

// Skip only tiny decorative icons so small thumbnails/avatars inside chips and links still get judged
export function isDecorativeUiElement(
  element: Element,
  width: number,
  height: number,
): boolean {
  const maxDim = Math.max(width, height);
  return (
    (maxDim <= 24 && element.getAttribute("aria-hidden") === "true") ||
    (maxDim <= 20 &&
      Boolean(element.closest("button, [role='button'], nav, header")))
  );
}

export function isDirectMediaElement(
  node: unknown,
): node is DirectMediaElement {
  return (
    node instanceof HTMLImageElement ||
    node instanceof HTMLVideoElement ||
    node instanceof HTMLCanvasElement ||
    isSvgImageElement(node)
  );
}

// Roles representing interactive player or navigation chrome rather than background media
const UI_CHROME_ROLES = new Set([
  "progressbar",
  "slider",
  "tooltip",
  "menuitem",
  "tab",
  "tablist",
  "toolbar",
  "scrollbar",
]);

const YOUTUBE_MEDIA_CLASSES = [
  "ytp-tooltip-bg",
  "ytp-cued-thumbnail-overlay-image",
  "ytp-videowall-still-image",
  "ytp-modern-videowall-still-image",
  "ytp-ce-covering-image",
  "ytp-autonav-endscreen-upnext-thumbnail",
  "ytp-suggestion-image",
];

// Allow YouTube thumbnail/storyboard surfaces while skipping player control chrome
export function isYouTubeMediaClass(cls: string): boolean {
  return YOUTUBE_MEDIA_CLASSES.some((token) => cls.includes(token));
}

function isPlayerChromeElement(el: HTMLElement): boolean {
  const role = el.getAttribute("role");
  if (role && UI_CHROME_ROLES.has(role)) return true;
  const cls = typeof el.className === "string" ? el.className : "";
  return cls.includes("ytp-") && !isYouTubeMediaClass(cls);
}

// Detect elements likely to carry a CSS background image without forcing layout or style recalc
export function hasBackgroundCandidate(el: HTMLElement): boolean {
  if (el.style.backgroundImage) {
    const url = extractBackgroundUrl(el.style.backgroundImage);
    return Boolean(url && !isSkippableUrl(url));
  }
  if (
    el.getAttribute("role") === "img" ||
    el.dataset["bg"] !== undefined ||
    el.dataset["background"] !== undefined
  ) {
    return true;
  }
  if (NON_MEDIA_TAGS.has(el.tagName) || isPlayerChromeElement(el)) return false;
  return (
    CONTAINER_BG_TAGS.has(el.tagName) &&
    el.classList.length > 0 &&
    el.childElementCount <= MAX_BG_CHILDREN
  );
}

function isCandidateMedia(el: Element): el is MediaElement {
  return (
    isDirectMediaElement(el) ||
    (el instanceof HTMLElement && hasBackgroundCandidate(el))
  );
}

function collectFromRoot(root: ParentNode, out: MediaElement[]): void {
  const elements = root.querySelectorAll("*");
  for (const el of elements) {
    if (isCandidateMedia(el)) {
      out.push(el);
    }
    const shadow = getShadowRoot(el);
    if (shadow) {
      collectFromRoot(shadow, out);
    }
  }
}

// Detect custom elements whose Shadow DOM attached after document_start hydration
export function hasLateShadowRoot(
  el: HTMLElement,
  seen: WeakSet<HTMLElement>,
): boolean {
  return (
    !seen.has(el) && el.tagName.includes("-") && Boolean(getShadowRoot(el))
  );
}

function recordCustomElement(
  node: Element,
  out: Set<HTMLElement> | undefined,
): void {
  if (out && node instanceof HTMLElement && node.tagName.includes("-")) {
    out.add(node);
  }
}

// Collect open and closed Shadow DOM roots and track custom elements for post-hydration checks
export function collectShadowRoots(
  root: ParentNode,
  customElementsOut?: Set<HTMLElement>,
): ShadowRoot[] {
  const shadows: ShadowRoot[] = [];
  if (root instanceof Element) {
    recordCustomElement(root, customElementsOut);
    const ownShadow = getShadowRoot(root);
    if (ownShadow) {
      shadows.push(
        ownShadow,
        ...collectShadowRoots(ownShadow, customElementsOut),
      );
    }
  }
  for (const el of root.querySelectorAll("*")) {
    recordCustomElement(el, customElementsOut);
    const shadow = getShadowRoot(el);
    if (shadow) {
      shadows.push(shadow, ...collectShadowRoots(shadow, customElementsOut));
    }
  }
  return shadows;
}

// Collect all candidate media elements across document, SVG images, and Shadow DOM roots
export function collectMediaElements(root: ParentNode): MediaElement[] {
  const results: MediaElement[] = [];
  if (root instanceof Element) {
    if (isCandidateMedia(root)) results.push(root);
    const ownShadow = getShadowRoot(root);
    if (ownShadow) collectFromRoot(ownShadow, results);
  }
  collectFromRoot(root, results);
  return results;
}

// Traverse media candidates, Shadow DOM roots, and custom elements in a single DOM pass
export function collectMediaAndShadows(
  root: ParentNode,
  customElementsOut?: Set<HTMLElement>,
): { media: MediaElement[]; shadows: ShadowRoot[] } {
  const media: MediaElement[] = [];
  const shadows: ShadowRoot[] = [];
  const visit = (node: ParentNode): void => {
    if (node instanceof Element) {
      if (isCandidateMedia(node)) media.push(node);
      recordCustomElement(node, customElementsOut);
      const own = getShadowRoot(node);
      if (own) {
        shadows.push(own);
        visit(own);
      }
    }
    for (const el of node.querySelectorAll("*")) {
      if (isCandidateMedia(el)) media.push(el);
      recordCustomElement(el, customElementsOut);
      const shadow = getShadowRoot(el);
      if (!shadow) {
        continue;
      }

      shadows.push(shadow);
      visit(shadow);
    }
  };
  visit(root);
  return { media, shadows };
}

// Resolve effective site hostnames across top frames and embedded iframes for whitelisting
export function resolveSiteHostnames(
  currentHostname: string,
  referrer: string,
  ancestorOrigins: readonly string[] = [],
): string[] {
  const hosts = new Set<string>();
  if (currentHostname) hosts.add(currentHostname);
  const topOrigin = ancestorOrigins.at(-1);
  if (topOrigin) {
    const host = safeHostname(topOrigin);
    if (host) hosts.add(host);
    return [...hosts];
  }

  // Include the frame referrer so embedded media inherits its parent site's rules
  const refHost = safeHostname(referrer);
  if (refHost) hosts.add(refHost);
  return [...hosts];
}
