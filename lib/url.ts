// Shared URL, origin, and hostname helpers across extension and content contexts.

function stripHostPort(host: string): string {
  if (host.startsWith("[")) {
    const closeBracket = host.indexOf("]");
    return closeBracket === -1 ? host : host.slice(0, closeBracket + 1);
  }
  const portIdx = host.indexOf(":");
  return portIdx === -1 ? host : host.slice(0, portIdx);
}

// Strip pasted schemes, paths, ports, www prefixes, and trailing dots from host input
export function normalizeHostname(raw: string): string {
  let host = raw.trim().toLowerCase();
  if (!host) return "";
  if (host.includes("://")) {
    try {
      host = new URL(host).hostname.toLowerCase();
    } catch {
      host = host.slice(host.indexOf("://") + 3);
    }
  }
  const slashIdx = host.search(/[/?#]/);
  if (slashIdx !== -1) host = host.slice(0, slashIdx);
  host = stripHostPort(host);

  const withoutWww = host.startsWith("www.") ? host.slice(4) : host;
  let end = withoutWww.length;
  while (end > 0 && withoutWww.charAt(end - 1) === ".") end -= 1;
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

const VALID_LABEL_PATTERN = /^[a-z0-9-]+$/;
const VALID_IPV6_PATTERN = /^\[[0-9a-f:]+\]$/;

// Accept normalized public domains, IPv4 addresses, and bracketed IPv6 literals
export function isValidWhitelistHost(host: string): boolean {
  if (VALID_IPV6_PATTERN.test(host)) return true;
  const labels = host.split(".");
  return (
    labels.length >= 2 &&
    labels.every((label) => VALID_LABEL_PATTERN.test(label))
  );
}

// Extract an HTTP(S) hostname from a browser tab URL, ignoring chrome:// and internal pages
export function safeHostname(rawUrl: string | undefined): string {
  if (!rawUrl) return "";
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return "";
    return parsed.hostname;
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
