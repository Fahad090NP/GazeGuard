// Unit tests for content rescan gating and unified media cache key normalization.

import { describe, expect, it } from "bun:test";

import { DEFAULT_SETTINGS } from "./constants.ts";
import {
  getImageCacheKey,
  requiresVisibleRescan,
  stripGazeGuardClasses,
} from "./contentMedia.ts";
import { isCanvasTaintError } from "./mediaProcessor.ts";
import { isAllowedMediaUrl } from "./url.ts";

// Only CORS taints should lock out an origin; transient failures stay retryable
describe("isCanvasTaintError", () => {
  it("separates SecurityError taints from transient capture errors", () => {
    expect(
      isCanvasTaintError(new DOMException("Tainted", "SecurityError")),
    ).toBe(true);
    expect(isCanvasTaintError(new Error("The canvas has been tainted"))).toBe(
      true,
    );
    expect(isCanvasTaintError(new TypeError("Failed to decode image"))).toBe(
      false,
    );
  });
});

// RFC 3986 schemes must be accepted regardless of letter case
describe("isAllowedMediaUrl", () => {
  it("accepts uppercase HTTP, HTTPS, DATA, and BLOB schemes", () => {
    expect(isAllowedMediaUrl("HTTPS://example.com/photo.jpg")).toBe(true);
    expect(isAllowedMediaUrl("DATA:IMAGE/PNG;base64,AAAA")).toBe(true);
    expect(isAllowedMediaUrl("BLOB:https://example.com/abc")).toBe(true);
    expect(isAllowedMediaUrl("javascript:alert(1)")).toBe(false);
  });
});

// Visual-only tweaks should never force a full DOM rescan
describe("requiresVisibleRescan", () => {
  it("triggers rescans on gate crossings, mode expansion, and dropped short-circuit stages", () => {
    expect(
      requiresVisibleRescan(
        DEFAULT_SETTINGS,
        { ...DEFAULT_SETTINGS, blurRadiusPx: 36, blurStyle: "solid" },
        true,
        true,
      ),
    ).toBe(false);

    // Switching from full blur to region blur requires YOLO person boxes
    expect(
      requiresVisibleRescan(
        DEFAULT_SETTINGS,
        { ...DEFAULT_SETTINGS, blurMode: "region" },
        true,
        true,
      ),
    ).toBe(true);

    // Changing strictness alone re-evaluates cached Wholebody34 predictions in memory without rescanning
    expect(
      requiresVisibleRescan(
        { ...DEFAULT_SETTINGS, strictness: 0.4 },
        { ...DEFAULT_SETTINGS, strictness: 0.5 },
        true,
        true,
      ),
    ).toBe(false);
    expect(
      requiresVisibleRescan(
        { ...DEFAULT_SETTINGS, strictness: 0.7 },
        { ...DEFAULT_SETTINGS, strictness: 0.8 },
        true,
        true,
      ),
    ).toBe(false);

    // Turning off a short-circuiting stage while another detection stage remains active rescans
    expect(
      requiresVisibleRescan(
        DEFAULT_SETTINGS,
        { ...DEFAULT_SETTINGS, blurFemaleFaces: false, blurNsfw: true },
        true,
        true,
      ),
    ).toBe(true);
    expect(
      requiresVisibleRescan(
        DEFAULT_SETTINGS,
        { ...DEFAULT_SETTINGS, blurNsfw: false, blurFemaleFaces: true },
        true,
        true,
      ),
    ).toBe(true);

    // Lowering minMediaSizePx exposes previously skipped thumbnails
    expect(
      requiresVisibleRescan(
        DEFAULT_SETTINGS,
        { ...DEFAULT_SETTINGS, minMediaSizePx: 16 },
        true,
        true,
      ),
    ).toBe(true);
    expect(
      requiresVisibleRescan(DEFAULT_SETTINGS, DEFAULT_SETTINGS, false, true),
    ).toBe(true);
    expect(
      requiresVisibleRescan(DEFAULT_SETTINGS, DEFAULT_SETTINGS, true, false),
    ).toBe(false);
  });
});

// Remove only GazeGuard-owned classes from an element's class list
describe("stripGazeGuardClasses", () => {
  it("removes blur state classes while preserving site styles", () => {
    expect(stripGazeGuardClasses("hero gg-bg-cover gg-blur-pending card")).toBe(
      "hero card",
    );
  });
});

// Verify fragment stripping and inline data-URL hashing keep cache keys compact and consistent
describe("getImageCacheKey", () => {
  it("strips HTTP(S) fragments and hashes inline data:image payloads", () => {
    expect(getImageCacheKey("https://cdn.example.com/pic.jpg#slide-2")).toBe(
      "https://cdn.example.com/pic.jpg",
    );
    expect(getImageCacheKey("blob:https://example.com/abc-123")).toBe(
      "blob:https://example.com/abc-123",
    );
    expect(getImageCacheKey("HTTPS://cdn.example.com/pic.jpg#slide-2")).toBe(
      "HTTPS://cdn.example.com/pic.jpg",
    );
    expect(getImageCacheKey("https://cdn.example.com/pic.jpg?b=2&a=1")).toBe(
      "https://cdn.example.com/pic.jpg?a=1&b=2",
    );
    const dataUrl = `data:image/jpeg;base64,${"A".repeat(4096)}`;
    const hashed = getImageCacheKey(dataUrl);
    expect(hashed.startsWith("data:")).toBe(true);
    expect(hashed.length).toBeLessThan(64);

    // Strip ephemeral signed-CDN auth params while keeping size/format params like stp & name
    expect(
      getImageCacheKey(
        "https://cdn.discordapp.com/attachments/1/2/a.png?ex=abc&is=def&hm=ghi",
      ),
    ).toBe("https://cdn.discordapp.com/attachments/1/2/a.png");

    // Strip volatile CDN signing parameters while preserving stable path segments
    expect(
      getImageCacheKey(
        "https://scontent.cdninstagram.com/v/p.jpg?stp=dst-jpg&oh=111&oe=222&_nc_cat=1",
      ),
    ).toBe("https://scontent.cdninstagram.com/v/p.jpg?stp=dst-jpg");

    // Drop tracking query strings while keeping meaningful media parameters
    expect(
      getImageCacheKey(
        "https://pbs.twimg.com/media/xyz?format=jpg&name=large&utm_source=web",
      ),
    ).toBe("https://pbs.twimg.com/media/xyz?format=jpg&name=large");
  });

  it("canonicalizes signed YouTube thumbnail URLs so all sizes share cache keys", () => {
    const signed =
      "https://i.ytimg.com/vi/8of5w7RgcTc/hq720.jpg?sqp=-oaymwErCNAFEJQDSF&rs=AOn4CLBcM";
    const signedOther =
      "https://i.ytimg.com/vi/8of5w7RgcTc/hq720.jpg?sqp=different-token&rs=AOn4XYZ";
    expect(getImageCacheKey(signed)).toBe(
      "https://i.ytimg.com/vi/8of5w7RgcTc/hq720.jpg",
    );
    expect(getImageCacheKey(signedOther)).toBe(getImageCacheKey(signed));
    expect(
      getImageCacheKey("https://i.ytimg.com/vi/8of5w7RgcTc/hqdefault.jpg"),
    ).toBe("https://i.ytimg.com/vi/8of5w7RgcTc/hqdefault.jpg");
  });
});
