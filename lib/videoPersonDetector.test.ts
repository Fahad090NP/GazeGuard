// Unit tests for video tile geometry and cross-tile person box fusion.

import { describe, expect, it } from "bun:test";

import {
  computeDetectionTiles,
  fusePersonDetections,
} from "./videoPersonDetector.ts";

// Verify wide and tall frames split into overlapping full-axis square tiles
describe("computeDetectionTiles", () => {
  it("covers 16:9, 9:16, 4:3, and near-square frames without gaps", () => {
    const wide = computeDetectionTiles(1280, 720);
    expect(wide).toEqual([
      { sx: 0, sy: 0, sw: 720, sh: 720 },
      { sx: 560, sy: 0, sw: 720, sh: 720 },
    ]);

    const tall = computeDetectionTiles(720, 1280);
    expect(tall).toEqual([
      { sx: 0, sy: 0, sw: 720, sh: 720 },
      { sx: 0, sy: 560, sw: 720, sh: 720 },
    ]);

    const fourThree = computeDetectionTiles(960, 720);
    expect(fourThree).toEqual([
      { sx: 0, sy: 0, sw: 720, sh: 720 },
      { sx: 240, sy: 0, sw: 720, sh: 720 },
    ]);

    const square = computeDetectionTiles(720, 720);
    expect(square).toEqual([{ sx: 0, sy: 0, sw: 720, sh: 720 }]);

    for (const tile of computeDetectionTiles(2560, 720)) {
      expect(tile.sx + tile.sw).toBeLessThanOrEqual(2560);
      expect(tile.sx).toBeGreaterThanOrEqual(0);
    }
  });
});

// Verify adjacent split boxes union while distinct people remain separate
describe("fusePersonDetections", () => {
  it("merges split and duplicate boxes while preserving separate people", () => {
    const fused = fusePersonDetections([
      {
        confidence: 0.98,
        gender: "female",
        box: { x: 0.3, y: 0.1, width: 0.26, height: 0.89 },
      },
      {
        confidence: 0.94,
        gender: "male",
        box: { x: 0.34, y: 0.11, width: 0.37, height: 0.89 },
      },
      {
        confidence: 0.8,
        gender: "male",
        box: { x: 0.64, y: 0.62, width: 0.17, height: 0.38 },
      },
    ]);

    // Split adjacent boxes merge while the distant person stays separate
    expect(fused).toHaveLength(2);
    const main = fused.find((person) => person.box.width > 0.3);
    expect(main?.box.x).toBeCloseTo(0.3, 5);
    expect(main?.box.width).toBeCloseTo(0.41, 5);
    expect(main?.gender).toBe("female");
  });
});
