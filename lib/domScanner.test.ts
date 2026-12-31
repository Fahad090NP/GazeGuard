// Unit tests for DOM media filtering, multi-layer CSS backgrounds, and iframe host resolution.

import { describe, expect, it } from "bun:test";

import {
  extractBackgroundUrl,
  getShadowRoot,
  isEligibleDimensions,
  isSkippableUrl,
  isYouTubeMediaClass,
  resolveSiteHostnames,
} from "./domScanner.ts";
import { buildMediaKey, hashMediaData } from "./mediaProcessor.ts";

// Only raster data URLs are eligible; other data: schemes must be skipped
describe("isSkippableUrl data schemes", () => {
  it("skips non-image data URLs but keeps raster image payloads", () => {
    expect(isSkippableUrl("data:text/html,<script>alert(1)</script>")).toBe(
      true,
    );
    expect(isSkippableUrl("data:application/octet-stream;base64,AAAA")).toBe(
      true,
    );
    expect(isSkippableUrl("data:image/jpeg;base64,AAAA")).toBe(false);
  });
});

describe("extractBackgroundUrl", () => {
  it("decodes CSS escapes and preserves Unicode indices", () => {
    expect(
      extractBackgroundUrl('URL("https://cdn.test/photo\\20 (1).jpg")'),
    ).toBe("https://cdn.test/photo (1).jpg");
    expect(
      extractBackgroundUrl("url(https://cdn.test/photo\\+large.webp)"),
    ).toBe("https://cdn.test/photo+large.webp");
    expect(extractBackgroundUrl('"İ" url("https://cdn.test/a.png")')).toBe(
      "https://cdn.test/a.png",
    );
  });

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
    expect(
      extractBackgroundUrl(
        "url(https://upload.wikimedia.org/wiki/Photo_(2024).jpg)",
      ),
    ).toBe("https://upload.wikimedia.org/wiki/Photo_(2024).jpg");
    expect(
      extractBackgroundUrl(String.raw`url(https://cdn.test/a\(1\).webp)`),
    ).toBe("https://cdn.test/a(1).webp");
  });

  // Skip SVG layers and extract real raster URLs in multi-layer and image-set backgrounds
  it("extracts raster URLs from multi-layer backgrounds and image-set()", () => {
    expect(
      extractBackgroundUrl(
        'url("https://cdn.test/mask.svg"), linear-gradient(#000, #fff), url("https://cdn.test/portrait.jpg")',
      ),
    ).toBe("https://cdn.test/portrait.jpg");
    expect(
      extractBackgroundUrl(
        'image-set("https://cdn.test/hero.jpg" 1x, "https://cdn.test/hero@2x.jpg" 2x)',
      ),
    ).toBe("https://cdn.test/hero.jpg");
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

// Verify embedded iframes inherit top-level hostnames for consistent site whitelisting
describe("resolveSiteHostnames", () => {
  it("collects current, ancestor-origin, and referrer hostnames cleanly", () => {
    expect(
      resolveSiteHostnames("player.vimeo.com", "https://www.example.com/post", [
        "https://www.example.com",
      ]),
    ).toEqual(["player.vimeo.com", "www.example.com"]);
  });
});

// Ensure identical canvas payloads hash to distinct keys when body differs
describe("hashMediaData", () => {
  it("distinguishes payloads that share an identical 128-character prefix", () => {
    const sharedPrefix = `data:image/jpeg;base64,${"A".repeat(128)}`;
    const a = `${sharedPrefix}${"B".repeat(512)}`;
    const b = `${sharedPrefix}${"C".repeat(512)}`;
    expect(hashMediaData(a)).not.toBe(hashMediaData(b));
    expect(hashMediaData(a)).toBe(hashMediaData(a));

    const fakeEl = { tagName: "IMG" } as Element;
    expect(buildMediaKey("https://cdn.test/x.jpg#hash", fakeEl)).toBe(
      "https://cdn.test/x.jpg",
    );
    expect(getShadowRoot({ tagName: "SVG" } as Element)).toBeUndefined();
  });

  // Allow YouTube thumbnail/storyboard classes while skipping player control chrome
  it("recognizes YouTube thumbnail classes without matching player controls", () => {
    expect(isYouTubeMediaClass("ytp-cued-thumbnail-overlay-image")).toBe(true);
    expect(isYouTubeMediaClass("ytp-modern-videowall-still-image")).toBe(true);
    expect(isYouTubeMediaClass("ytp-tooltip-bg")).toBe(true);
    expect(isYouTubeMediaClass("ytp-progress-bar")).toBe(false);
    expect(isYouTubeMediaClass("ytp-chrome-bottom")).toBe(false);
  });
});
