// DOM media discovery, CSS background extraction, and false-positive filtering.

const SKIPPABLE_SCHEMES = ["data:image/svg+xml", "about:", "javascript:"];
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
]);

// Extract the first url(...) value from a computed CSS background-image string
export function extractBackgroundUrl(
  backgroundImage: string,
): string | undefined {
  if (!backgroundImage || backgroundImage === "none") return undefined;
  const lower = backgroundImage.toLowerCase();
  const urlStart = lower.indexOf("url(");
  if (urlStart === -1) return undefined;

  const afterOpen = backgroundImage.slice(urlStart + 4).trimStart();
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

export function isSkippableUrl(url: string): boolean {
  const clean = url.trim().toLowerCase();
  if (!clean) return true;
  if (SKIPPABLE_SCHEMES.some((prefix) => clean.startsWith(prefix))) return true;
  const pathPart = clean.split("?")[0]?.split("#")[0] ?? "";
  return pathPart.endsWith(".svg") || pathPart.endsWith(".ico");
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

function hasBackgroundCandidate(el: HTMLElement): boolean {
  if (el.dataset["ggScanned"] === "skip" || NON_MEDIA_TAGS.has(el.tagName)) {
    return false;
  }
  if (el.style.backgroundImage) {
    return Boolean(extractBackgroundUrl(el.style.backgroundImage));
  }
  if (el.childElementCount > 2 && el.getAttribute("role") !== "img") {
    return false;
  }
  return Boolean(extractBackgroundUrl(getComputedStyle(el).backgroundImage));
}

function isDirectMediaElement(node: unknown): node is HTMLElement {
  return (
    node instanceof HTMLImageElement ||
    node instanceof HTMLVideoElement ||
    node instanceof HTMLCanvasElement
  );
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
