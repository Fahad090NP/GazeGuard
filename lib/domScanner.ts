// DOM media discovery, CSS background extraction, and false-positive filtering.

const SKIPPABLE_SCHEMES = ["data:image/svg+xml", "about:", "javascript:"];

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

function collectFromRoot(root: ParentNode, out: HTMLElement[]): void {
  const elements = root.querySelectorAll("*");
  for (const el of elements) {
    if (
      el instanceof HTMLImageElement ||
      el instanceof HTMLVideoElement ||
      el instanceof HTMLCanvasElement
    ) {
      out.push(el);
    } else if (
      el instanceof HTMLElement &&
      el.dataset["ggScanned"] !== "skip"
    ) {
      const bg = getComputedStyle(el).backgroundImage;
      if (extractBackgroundUrl(bg)) {
        out.push(el);
      }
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
    root instanceof HTMLImageElement ||
    root instanceof HTMLVideoElement ||
    root instanceof HTMLCanvasElement
  ) {
    results.push(root);
  }
  collectFromRoot(root, results);
  return results;
}
