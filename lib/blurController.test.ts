// Unit tests for blur preload selectors, object-fit mapping, and overlapping box merging.

import { describe, expect, it } from "bun:test";

import {
  buildPreloadSelector,
  computeRenderedContentBox,
  mergeOverlappingRegions,
} from "./blurController.ts";
import { DEFAULT_SETTINGS } from "./constants.ts";

describe("buildPreloadSelector", () => {
  it("emits preload selectors only for enabled media types and skips non-url/hidden backgrounds", () => {
    const allEnabled = buildPreloadSelector(DEFAULT_SETTINGS);
    expect(allEnabled).toContain("img:not([data-gg-checked])");
    expect(allEnabled).toContain("video:not([data-gg-checked])");
    expect(allEnabled).toContain('[style*="background-image"][style*="url("]');
    expect(allEnabled).toContain(':not([aria-hidden="true"])');

    const imagesOnly = buildPreloadSelector({
      ...DEFAULT_SETTINGS,
      blurVideos: false,
      blurBackgrounds: false,
    });
    expect(imagesOnly).toBe(
      "img:not([data-gg-checked]),\nsvg image:not([data-gg-checked])",
    );

    const videosOnly = buildPreloadSelector({
      ...DEFAULT_SETTINGS,
      blurImages: false,
    });
    expect(videosOnly).toBe("video:not([data-gg-checked])");
  });
});

// Verify object-fit mapping across image and video aspect ratios
describe("computeRenderedContentBox", () => {
  it("maps object-fit cover and contain bounds accurately", () => {
    const rect = { left: 10, top: 20, width: 200, height: 200 };
    const cover = computeRenderedContentBox(rect, 400, 200, "cover");
    expect(cover).toEqual({ left: -90, top: 20, width: 400, height: 200 });

    const contain = computeRenderedContentBox(rect, 400, 200, "contain");
    expect(contain).toEqual({ left: 10, top: 70, width: 200, height: 100 });

    const topCover = computeRenderedContentBox(rect, 200, 400, {
      fit: "cover",
      position: "50% 0%",
    });
    expect(topCover).toEqual({ left: 10, top: 20, width: 200, height: 400 });
  });
});

// Verify overlapping face/body boxes coalesce while disjoint regions stay separate
describe("mergeOverlappingRegions", () => {
  it("merges overlapping regions and preserves disjoint boxes", () => {
    const merged = mergeOverlappingRegions([
      { x: 0.1, y: 0.1, width: 0.3, height: 0.4 },
      { x: 0.15, y: 0.15, width: 0.3, height: 0.4 },
      { x: 0.7, y: 0.2, width: 0.2, height: 0.5 },
    ]);
    expect(merged).toHaveLength(2);
    expect(merged[0]?.x).toBeCloseTo(0.1, 6);
    expect(merged[0]?.y).toBeCloseTo(0.1, 6);
    expect(merged[0]?.width).toBeCloseTo(0.35, 6);
    expect(merged[0]?.height).toBeCloseTo(0.45, 6);
    expect(merged[1]).toEqual({ x: 0.7, y: 0.2, width: 0.2, height: 0.5 });
  });

  // Ensure chaining bridges disjoint regions into one merged cluster
  it("merges transitively overlapping boxes across multiple passes", () => {
    const bridged = mergeOverlappingRegions([
      { x: 0.1, y: 0.1, width: 0.2, height: 0.2 },
      { x: 0.35, y: 0.1, width: 0.2, height: 0.2 },
      { x: 0.08, y: 0.08, width: 0.49, height: 0.24 },
    ]);
    expect(bridged).toHaveLength(1);
    expect(bridged[0]?.x).toBeCloseTo(0.08, 6);
    expect(bridged[0]?.width).toBeCloseTo(0.49, 6);
  });
});
