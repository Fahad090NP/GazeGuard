// Unit tests for blur preload selectors, object-fit mapping, and overlapping box merging.

import { describe, expect, it } from "bun:test";

import {
  buildBlurCss,
  buildPreloadCssText,
  buildPreloadSelector,
  CLASS_BG_COVER,
  computeRenderedContentBox,
  mergeOverlappingRegions,
  OVERLAY_TOKENS,
} from "./blurStyles.ts";
import { DEFAULT_SETTINGS } from "./constants.ts";

describe("buildPreloadSelector", () => {
  it("emits text-safe selectors skipping tiny icons, empty spacers, and SVG query URLs", () => {
    const allEnabled = buildPreloadSelector(DEFAULT_SETTINGS);
    expect(allEnabled).toContain("img:not([data-gg-checked])");
    expect(allEnabled).toContain("video:not([data-gg-checked])");
    expect(allEnabled).not.toContain('[style*="background-image"]');
    expect(allEnabled).toContain(':not([aria-hidden="true"][width="16"])');
    expect(allEnabled).toContain(':not([src=""])');
    expect(allEnabled).toContain(':not([src*=".svg" i])');

    // Verify synchronous document_start preload CSS has valid comma syntax with no double commas
    const preloadCss = buildPreloadCssText(DEFAULT_SETTINGS);
    expect(preloadCss).not.toContain(",,");
    expect(preloadCss).toContain("gg-preload-safe");

    const imagesOnly = buildPreloadSelector({
      ...DEFAULT_SETTINGS,
      blurVideos: false,
      blurBackgrounds: false,
    });
    expect(imagesOnly).toContain("img:not([data-gg-checked])");
    expect(imagesOnly).toContain(':not([width="16"][height="16"])');
    expect(imagesOnly).toContain(':not([src*=".svg" i])');
    expect(imagesOnly).toContain("svg image:not([data-gg-checked])");
    expect(imagesOnly).not.toContain("canvas:not([data-gg-checked])");
    expect(imagesOnly).not.toContain("video:not([data-gg-checked])");

    const videosOnly = buildPreloadSelector({
      ...DEFAULT_SETTINGS,
      blurImages: false,
    });
    expect(videosOnly).toBe("video:not([data-gg-checked])");

    // Smart Region videos must not full-blur before detection while images keep preload
    const regionSelector = buildPreloadSelector({
      ...DEFAULT_SETTINGS,
      blurMode: "region",
    });
    expect(regionSelector).toContain("img:not([data-gg-checked])");
    expect(regionSelector).not.toContain("video:not([data-gg-checked])");
    expect(
      buildPreloadCssText({ ...DEFAULT_SETTINGS, blurMode: "region" }),
    ).not.toContain("video:not([data-gg-checked])");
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

    // Support object-fit: none, explicit px offsets, and 4-value object-position syntax
    const nonePx = computeRenderedContentBox(rect, 120, 80, {
      fit: "none",
      position: "20px 10px",
    });
    expect(nonePx).toEqual({ left: 30, top: 30, width: 120, height: 80 });

    const edgePos = computeRenderedContentBox(rect, 120, 80, {
      fit: "none",
      position: "right 10px bottom 20px",
    });
    expect(edgePos).toEqual({ left: 80, top: 120, width: 120, height: 80 });
  });
});

// Verify blur style variants, text-safe background covers, and cascade-safe failsafe keyframes
describe("buildBlurCss", () => {
  it("emits blur, darkBlur, solid cover, and text-safe background rules cleanly", () => {
    const baseCss = buildBlurCss(DEFAULT_SETTINGS, true);
    expect(baseCss).toContain(
      `.${CLASS_BG_COVER}:not(.gg-revealed):not([data-gg-hover-revealed="true"])`,
    );
    expect(baseCss).toContain("clip-path: inset(0) !important;");
    const hoverCss = buildBlurCss(
      { ...DEFAULT_SETTINGS, revealImagesOnHover: true },
      true,
    );
    expect(hoverCss).toContain(
      "background-image: var(--gg-underlying-bg) !important;",
    );
    expect(hoverCss).toContain(":focus-visible:not(.gg-revealed)");
    expect(baseCss).toContain("contain: layout style !important;");
    expect(baseCss).not.toContain("2147483647");
    expect(baseCss).not.toMatch(
      /\.gg-blur-pending\s*\{[^}]*filter:[^}]*!important/,
    );

    const darkCss = buildBlurCss(
      { ...DEFAULT_SETTINGS, blurStyle: "darkBlur" },
      true,
    );
    expect(darkCss).toContain("brightness(0.4) contrast(0.85)");

    const solidCss = buildBlurCss(
      { ...DEFAULT_SETTINGS, blurStyle: "solid" },
      true,
    );
    expect(solidCss).toContain("brightness(0) blur(2px)");
    expect(solidCss).toContain(
      `background: ${OVERLAY_TOKENS.solidSurface} !important;`,
    );
    expect(solidCss).not.toContain("mask-image:");

    const pausedCss = buildBlurCss(
      { ...DEFAULT_SETTINGS, status: "paused" },
      true,
    );
    expect(pausedCss).not.toContain(".gg-blur-pending");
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

  // Ensure slight overlaps (>8%) coalesce to avoid double-darkened blur box seams
  it("merges slightly overlapping adjacent boxes cleanly", () => {
    const adjacent = mergeOverlappingRegions([
      { x: 0.1, y: 0.1, width: 0.3, height: 0.6 },
      { x: 0.36, y: 0.1, width: 0.3, height: 0.6 },
    ]);
    expect(adjacent).toHaveLength(1);
    expect(adjacent[0]?.x).toBeCloseTo(0.1, 6);
    expect(adjacent[0]?.width).toBeCloseTo(0.56, 6);
  });
});
