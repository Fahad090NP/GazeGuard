// Unit tests for guttered Spatial Atlas layout and multi-crop NSFW coverage.

import { describe, expect, it } from "bun:test";

import { computeNsfwCropWindows, mergeWorstScores } from "./nsfwClassifier.ts";
import { computeAtlasLayout, mapBoxToCell } from "./spatialAtlas.ts";

describe("Spatial Atlas layout and coordinate mapping", () => {
  it("maps guttered 2x2 bottom-right cell boxes back into exact [0..1] coordinates", () => {
    const cells = computeAtlasLayout(
      [
        { width: 640, height: 640 },
        { width: 640, height: 320 },
        { width: 320, height: 640 },
        { width: 640, height: 640 },
      ],
      640,
    );

    expect(cells).toHaveLength(4);
    expect(cells[3]).toEqual({
      index: 3,
      dx: 324,
      dy: 324,
      dw: 316,
      dh: 316,
    });

    // Box covering [0.25..0.75] of cell 3 maps cleanly back to local [0.25..0.75]
    const mapped = mapBoxToCell(
      {
        x: (324 + 79) / 640,
        y: (324 + 79) / 640,
        width: 158 / 640,
        height: 158 / 640,
      },
      cells,
      640,
    );
    expect(mapped?.cellIndex).toBe(3);
    expect(mapped?.localBox.x).toBeCloseTo(0.25, 4);
    expect(mapped?.localBox.y).toBeCloseTo(0.25, 4);
    expect(mapped?.localBox.width).toBeCloseTo(0.5, 4);
    expect(mapped?.localBox.height).toBeCloseTo(0.5, 4);
  });

  // Stack two 16:9 landscape images 1x2 instead of 2x1 for 3x more pixels per cell
  it("stacks two landscape images vertically in a 1x2 layout", () => {
    const cells = computeAtlasLayout(
      [
        { width: 1280, height: 720 },
        { width: 1280, height: 720 },
      ],
      640,
    );
    expect(cells).toHaveLength(2);
    expect(cells[0]?.dw).toBeGreaterThan(500);
    expect(cells[1]?.dy).toBeGreaterThan(316);
  });

  // Select 1x3 stack for three 16:9 frames and proportional split for mixed pairs
  it("picks adaptive grids for 3x 16:9 and proportional splits for mixed pairs", () => {
    const triple = computeAtlasLayout(
      [
        { width: 1280, height: 720 },
        { width: 1280, height: 720 },
        { width: 1280, height: 720 },
      ],
      640,
    );
    expect(triple).toHaveLength(3);
    expect(triple[0]?.dw).toBeGreaterThan(350);

    const mixed = computeAtlasLayout(
      [
        { width: 1280, height: 720 },
        { width: 720, height: 1280 },
      ],
      640,
    );
    expect(mixed).toHaveLength(2);
    expect((mixed[0]?.dw ?? 0) > (mixed[1]?.dw ?? 0)).toBe(true);
  });
});

// Verify every NSFW class keeps its strongest crop evidence for policy evaluation

describe("mergeWorstScores", () => {
  it("takes per-class maxima across crops instead of a single weighted winner", () => {
    const a = {
      drawing: 0.1,
      hentai: 0.02,
      neutral: 0.8,
      porn: 0.4,
      sexy: 0.05,
    };
    const b = {
      drawing: 0.05,
      hentai: 0.3,
      neutral: 0.4,
      porn: 0.01,
      sexy: 0.5,
    };
    expect(mergeWorstScores(a, b)).toEqual({
      drawing: 0.1,
      hentai: 0.3,
      neutral: 0.4,
      porn: 0.4,
      sexy: 0.5,
    });
  });
});

// Verify multi-crop NSFW covers 100% of near-square, wide, tall, and ultrawide frames
describe("computeNsfwCropWindows", () => {
  it("uses 1 full-frame letterbox crop for near-square/4:3 media and 2 crops for 16:9 / 9:16 frames", () => {
    expect(computeNsfwCropWindows(500, 480)).toEqual([
      { sx: 0, sy: 0, sw: 500, sh: 480, letterbox: true },
    ]);
    expect(computeNsfwCropWindows(800, 600)).toEqual([
      { sx: 0, sy: 0, sw: 800, sh: 600, letterbox: true },
    ]);

    const wide = computeNsfwCropWindows(1280, 720);
    expect(wide).toEqual([
      { sx: 0, sy: 0, sw: 720, sh: 720 },
      { sx: 560, sy: 0, sw: 720, sh: 720 },
    ]);

    const tall = computeNsfwCropWindows(720, 1280);
    expect(tall).toEqual([
      { sx: 0, sy: 0, sw: 720, sh: 720 },
      { sx: 0, sy: 560, sw: 720, sh: 720 },
    ]);
  });

  it("covers the full long axis of ultrawide and extreme panorama media", () => {
    const cases = [
      [2560, 1080],
      [5120, 1080],
      [4000, 400],
      [1080, 2560],
    ] as const;
    for (const [width, height] of cases) {
      const windows = computeNsfwCropWindows(width, height);
      const horizontal = width >= height;
      const start = horizontal
        ? Math.min(...windows.map((crop) => crop.sx))
        : Math.min(...windows.map((crop) => crop.sy));
      const end = horizontal
        ? Math.max(...windows.map((crop) => crop.sx + crop.sw))
        : Math.max(...windows.map((crop) => crop.sy + crop.sh));
      expect(start).toBe(0);

      // Crops must cover the full axis from origin to the far edge
      expect(end).toBeCloseTo(horizontal ? width : height, 5);
      for (const crop of windows) {
        expect(crop.sx).toBeGreaterThanOrEqual(0);
        expect(crop.sy).toBeGreaterThanOrEqual(0);
        expect(crop.sx + crop.sw).toBeLessThanOrEqual(width + 0.001);
        expect(crop.sy + crop.sh).toBeLessThanOrEqual(height + 0.001);
        expect(crop.sw).toBeGreaterThan(0);
        expect(crop.sh).toBeGreaterThan(0);
      }
    }
  });
});
