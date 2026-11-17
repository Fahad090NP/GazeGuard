// DOM media discovery, CSS background extraction, and false-positive filtering.

// Non-rendering and inline text tags never host meaningful background media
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

const URL_START_TOKEN = "url(";
const SVG_DATA_SCHEME = "data:image/svg+xml";
const ABOUT_SCHEME = "about:";
const JAVASCRIPT_SCHEME = "javascript:";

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
  if (matchesAsciiPrefix(value, start, SVG_DATA_SCHEME)) return true;
  if (matchesAsciiPrefix(value, start, ABOUT_SCHEME)) return true;
  return matchesAsciiPrefix(value, start, JAVASCRIPT_SCHEME);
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
  if (end - start < 4) return false;
  if (codeAt(value, end - 4) !== 46) return false;
  const ext1 = codeAt(value, end - 3) | 32;
  const ext2 = codeAt(value, end - 2) | 32;
  const ext3 = codeAt(value, end - 1) | 32;
  if (ext1 === 115 && ext2 === 118 && ext3 === 103) return true;
  return ext1 === 105 && ext2 === 99 && ext3 === 111;
}

function hasSkippableExtension(value: string, start: number): boolean {
  const end = trimPathEnd(value, start, findPathEnd(value, start));
  return hasSvgOrIcoExtension(value, start, end);
}

// Skip SVG/ICO assets and non-network schemes without lowercasing whole data URLs
export function isSkippableUrl(url: string): boolean {
  const start = findVisibleStart(url);
  if (start >= url.length) return true;
  if (hasSkippableScheme(url, start)) return true;

  // Any other data: URL is already-decoded pixel or SVG-free binary content
  if (isDataScheme(url, start)) return false;
  return hasSkippableExtension(url, start);
}

// Extract the first url(...) value from a computed CSS background-image string
export function extractBackgroundUrl(
  backgroundImage: string,
): string | undefined {
  if (!backgroundImage || backgroundImage === "none") return undefined;

  // Computed styles already use lowercase url( so avoid copying the whole value
  let urlStart = backgroundImage.indexOf(URL_START_TOKEN);
  if (urlStart === -1) {
    urlStart = backgroundImage.toLowerCase().indexOf(URL_START_TOKEN);
  }
  if (urlStart === -1) return undefined;

  const afterOpen = backgroundImage
    .slice(urlStart + URL_START_TOKEN.length)
    .trimStart();
  const firstChar = afterOpen.charAt(0);
  if (firstChar === '"' || firstChar === "'") {
    const closeQuote = afterOpen.indexOf(firstChar, 1);
    if (closeQuote <= 1) return undefined;
    return afterOpen.slice(1, closeQuote).trim();
  }

  const closeParen = afterOpen.indexOf(")");
  if (closeParen <= 0) return undefined;
  return afterOpen.slice(0, closeParen).trim();
}

export function isEligibleDimensions(
  width: number,
  height: number,
  minSizePx: number,
): boolean {
  if (width <= 0 || height <= 0) return false;
  return width >= minSizePx && height >= minSizePx;
}

// Skip small decorative icons, favicons, and button glyphs to prevent UI over-blurring
export function isDecorativeUiElement(
  element: Element,
  width: number,
  height: number,
): boolean {
  if (element.getAttribute("aria-hidden") === "true") return true;
  const maxDim = Math.max(width, height);
  if (maxDim <= 64 && element.closest("button, [role='button'], nav, header")) {
    return true;
  }
  return false;
}

function isDirectMediaElement(node: unknown): node is HTMLElement {
  return (
    node instanceof HTMLImageElement ||
    node instanceof HTMLVideoElement ||
    node instanceof HTMLCanvasElement
  );
}

// Reject tags and containers that cannot host a meaningful background image without forcing style recalc
function hasBackgroundCandidate(el: HTMLElement): boolean {
  if (NON_MEDIA_TAGS.has(el.tagName)) return false;
  if (el.getAttribute("aria-hidden") === "true") return false;
  if (el.style.backgroundImage) {
    return Boolean(extractBackgroundUrl(el.style.backgroundImage));
  }
  if (el.getAttribute("role") === "img" || el.dataset["bg"] !== undefined) {
    return true;
  }
  return el.classList.length > 0 && el.childElementCount <= 2;
}

function collectFromRoot(root: ParentNode, out: HTMLElement[]): void {
  const elements = root.querySelectorAll("*");
  for (const el of elements) {
    if (
      el instanceof HTMLElement &&
      (isDirectMediaElement(el) || hasBackgroundCandidate(el))
    ) {
      out.push(el);
    }
    if (el.shadowRoot) {
      collectFromRoot(el.shadowRoot, out);
    }
  }
}

// Collect open Shadow DOM roots within a subtree so MutationObserver can track internal updates
export function collectShadowRoots(root: ParentNode): ShadowRoot[] {
  const shadows: ShadowRoot[] = [];
  if (root instanceof Element && root.shadowRoot) {
    shadows.push(root.shadowRoot);
  }
  for (const el of root.querySelectorAll("*")) {
    if (el.shadowRoot) {
      shadows.push(el.shadowRoot, ...collectShadowRoots(el.shadowRoot));
    }
  }
  return shadows;
}

// Collect all candidate media elements across document and open Shadow DOM roots
export function collectMediaElements(root: ParentNode): HTMLElement[] {
  const results: HTMLElement[] = [];
  if (
    root instanceof HTMLElement &&
    (isDirectMediaElement(root) || hasBackgroundCandidate(root))
  ) {
    results.push(root);
  }
  collectFromRoot(root, results);
  return results;
}
