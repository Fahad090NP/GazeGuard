// Unit tests for content rescan gating and unified media cache key normalization.

import { describe, expect, it } from "bun:test";

import { DEFAULT_SETTINGS } from "./constants.ts";
import {
  getImageCacheKey,
  requiresVisibleRescan,
  stripGazeGuardClasses,
} from "./contentMedia.ts";

describe("requiresVisibleRescan", () => {
  it("triggers rescans on gate crossings, mode expansion, and dropped short-circuit stages", () => {
    // Visual-only tweaks should never force a full DOM rescan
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

    // Crossing the YOLO (0.45) or strict-head (0.75) strictness gates requires rescan
    expect(
      requiresVisibleRescan(
        { ...DEFAULT_SETTINGS, strictness: 0.4 },
        { ...DEFAULT_SETTINGS, strictness: 0.5 },
        true,
        true,
      ),
    ).toBe(true);
    expect(
      requiresVisibleRescan(
        { ...DEFAULT_SETTINGS, strictness: 0.7 },
        { ...DEFAULT_SETTINGS, strictness: 0.8 },
        true,
        true,
      ),
    ).toBe(true);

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
        { ...DEFAULT_SETTINGS, minMediaSizePx: 24 },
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

// Verify fragment stripping and inline data-URL hashing keep cache keys compact and consistent
describe("getImageCacheKey", () => {
  it("strips HTTP(S) fragments and hashes inline data:image payloads", () => {
    expect(getImageCacheKey("https://cdn.example.com/pic.jpg#slide-2")).toBe(
      "https://cdn.example.com/pic.jpg",
    );
    expect(getImageCacheKey("blob:https://example.com/abc-123")).toBe(
      "blob:https://example.com/abc-123",
    );
    const dataUrl = `data:image/jpeg;base64,${"A".repeat(4096)}`;
    const hashed = getImageCacheKey(dataUrl);
    expect(hashed.startsWith("data:")).toBe(true);
    expect(hashed.length).toBeLessThan(64);
    expect(stripGazeGuardClasses("hero gg-bg-cover gg-blur-pending card")).toBe(
      "hero card",
    );
  });
});
