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
    if (!hasUrlScheme(host, "http") && !hasUrlScheme(host, "https")) return "";
    try {
      host = new URL(host).hostname.toLowerCase();
    } catch {
      return "";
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

function isValidDomainLabel(label: string): boolean {
  return (
    label.length > 0 &&
    label.length <= 63 &&
    !label.startsWith("-") &&
    !label.endsWith("-") &&
    /^[a-z0-9-]+$/.test(label)
  );
}

function isValidIpv6Literal(host: string): boolean {
  if (!host.startsWith("[") || !host.endsWith("]")) return false;
  const inner = host.slice(1, -1);
  if (!inner.includes(":") || inner.includes(":::")) return false;
  const groups = inner.split(":");
  return (
    groups.length >= 3 &&
    groups.length <= 8 &&
    groups.every((g) => g.length <= 4 && /^[0-9a-f]*$/.test(g))
  );
}

// Accept normalized public domains, IPv4 addresses, and bracketed IPv6 literals
export function isValidWhitelistHost(host: string): boolean {
  if (isValidIpv6Literal(host)) return true;
  const labels = host.split(".");
  return (
    labels.length >= 2 && labels.every((label) => isValidDomainLabel(label))
  );
}

// Extract an HTTP(S) hostname from a browser tab URL, ignoring chrome:// and internal pages
export function safeHostname(rawUrl: string | undefined): string {
  if (!rawUrl) return "";
  try {
    const parsed = new URL(rawUrl);
    return parsed.protocol === "http:" || parsed.protocol === "https:"
      ? parsed.hostname
      : "";
  } catch {
    return "";
  }
}

export function parseUrlOrigin(url: string): string | undefined {
  if (!hasUrlScheme(url, "http") && !hasUrlScheme(url, "https")) {
    return undefined;
  }
  try {
    return new URL(url).origin;
  } catch {
    return undefined;
  }
}

// RFC 3986 schemes are case-insensitive, so compare the leading scheme lowered
export function hasUrlScheme(url: string, scheme: string): boolean {
  return url.slice(0, scheme.length + 1).toLowerCase() === `${scheme}:`;
}

export function isAllowedMediaUrl(url: string): boolean {
  return (
    hasUrlScheme(url, "https") ||
    hasUrlScheme(url, "http") ||
    hasUrlScheme(url, "data") ||
    hasUrlScheme(url, "blob")
  );
}
