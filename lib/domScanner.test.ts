// Unit tests for DOM media filtering and CSS background URL extraction.

import { describe, expect, it } from "bun:test";

import {
  extractBackgroundUrl,
  isEligibleDimensions,
  isSkippableUrl,
} from "./domScanner.ts";
import { hashMediaData } from "./mediaProcessor.ts";

describe("extractBackgroundUrl", () => {
  it("extracts quoted and unquoted CSS background URLs", () => {
    expect(extractBackgroundUrl('url("https://cdn.test/photo.jpg")')).toBe(
      "https://cdn.test/photo.jpg",
    );
    expect(extractBackgroundUrl("url('https://cdn.test/a.png')")).toBe(
      "https://cdn.test/a.png",
    );
    expect(extractBackgroundUrl("url(https://cdn.test/b.webp)")).toBe(
      "https://cdn.test/b.webp",
    );
  });

  // Ensure gradients and none values do not produce false URLs
  it("returns undefined for none or linear-gradient backgrounds", () => {
    expect(extractBackgroundUrl("none")).toBeUndefined();
    expect(
      extractBackgroundUrl("linear-gradient(to right, #000, #fff)"),
    ).toBeUndefined();
  });
});

describe("isSkippableUrl", () => {
  it("skips SVG, ICO, empty, and inline SVG data URLs", () => {
    expect(isSkippableUrl("")).toBe(true);
    expect(isSkippableUrl("data:image/svg+xml;utf8,<svg></svg>")).toBe(true);
    expect(isSkippableUrl("https://site.com/logo.svg?v=2")).toBe(true);
    expect(isSkippableUrl("https://site.com/favicon.ico")).toBe(true);
    expect(isSkippableUrl("https://site.com/avatar.jpg")).toBe(false);
  });

  // Keep the data-URL fast path from rescanning large base64 payloads
  it("handles case-insensitive extensions and non-SVG data URLs", () => {
    expect(isSkippableUrl("  HTTPS://SITE.COM/LOGO.SVG#frag")).toBe(true);
    expect(isSkippableUrl("https://site.com/Favicon.ICO")).toBe(true);
    expect(isSkippableUrl(`data:image/jpeg;base64,${"A".repeat(2048)}`)).toBe(
      false,
    );
  });
});

describe("isEligibleDimensions", () => {
  it("rejects elements smaller than minSizePx", () => {
    expect(isEligibleDimensions(32, 32, 40)).toBe(false);
    expect(isEligibleDimensions(120, 24, 40)).toBe(false);
    expect(isEligibleDimensions(64, 64, 40)).toBe(true);
  });
});

// Ensure identical canvas WebP header prefixes hash to distinct keys when body differs
describe("hashMediaData", () => {
  it("distinguishes payloads that share an identical 128-character prefix", () => {
    const sharedPrefix = `data:image/webp;base64,${"A".repeat(128)}`;
    const a = `${sharedPrefix}${"B".repeat(512)}`;
    const b = `${sharedPrefix}${"C".repeat(512)}`;
    expect(hashMediaData(a)).not.toBe(hashMediaData(b));
    expect(hashMediaData(a)).toBe(hashMediaData(a));
  });
});
