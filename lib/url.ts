// Shared URL, origin, and hostname helpers across extension and content contexts.

export function normalizeHostname(raw: string): string {
  const trimmed = raw.trim().toLowerCase();
  const withoutWww = trimmed.startsWith("www.") ? trimmed.slice(4) : trimmed;
  let end = withoutWww.length;
  while (end > 0 && withoutWww.charAt(end - 1) === ".") end--;
  return withoutWww.slice(0, end);
}

export function isHostnameWhitelisted(
  hostname: string,
  whitelist: readonly string[],
): boolean {
  const normalized = normalizeHostname(hostname);
  if (!normalized) return false;
  return whitelist.some((entry) => {
    const clean = normalizeHostname(entry);
    return (
      clean.length > 0 &&
      (normalized === clean || normalized.endsWith(`.${clean}`))
    );
  });
}

// Extract a hostname from a browser tab URL, returning "" for invalid or internal pages
export function safeHostname(rawUrl: string | undefined): string {
  if (!rawUrl) return "";
  try {
    return new URL(rawUrl).hostname;
  } catch {
    return "";
  }
}

export function parseUrlOrigin(url: string): string | undefined {
  if (!url.startsWith("http:") && !url.startsWith("https:")) return undefined;
  try {
    return new URL(url).origin;
  } catch {
    return undefined;
  }
}

export function isAllowedMediaUrl(url: string): boolean {
  return (
    url.startsWith("https:") ||
    url.startsWith("http:") ||
    url.startsWith("data:") ||
    url.startsWith("blob:")
  );
}
