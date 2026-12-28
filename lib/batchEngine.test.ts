// Unit tests for 2x2 Spatial Atlas coordinate mapping and gender probability fusion.

import { describe, expect, it } from "bun:test";

import { computeAtlasLayout, mapBoxToCell } from "./spatialAtlas.ts";
import { DEFAULT_SETTINGS } from "./constants.ts";
import {
  fuseGenderProbabilities,
  shouldVerifyFaceWithHead,
} from "./inferenceEngine.ts";

describe("Spatial Atlas 2x2 layout and coordinate mapping", () => {
  it("maps bottom-right cell boxes back into exact [0..1] local image coordinates", () => {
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
      dx: 320,
      dy: 320,
      dw: 320,
      dh: 320,
    });

    // Box centered inside cell 3 at [400..560, 400..560] maps to [0.25..0.75, 0.25..0.75]
    const mapped = mapBoxToCell(
      { x: 400 / 640, y: 400 / 640, width: 160 / 640, height: 160 / 640 },
      cells,
      640,
    );
    expect(mapped?.cellIndex).toBe(3);
    expect(mapped?.localBox.x).toBeCloseTo(0.25, 5);
    expect(mapped?.localBox.y).toBeCloseTo(0.25, 5);
    expect(mapped?.localBox.width).toBeCloseTo(0.5, 5);
    expect(mapped?.localBox.height).toBeCloseTo(0.5, 5);
  });
});

// Verify weighted ensemble fusion and selective MobileNetV4 head verification gating
describe("gender probability fusion and gating", () => {
  it("weights MobileNetV4 higher than genderage and skips clear extremes", () => {
    const rescued = fuseGenderProbabilities(0.25, 0.82);
    expect(rescued.gender).toBe("female");
    expect(rescued.probFemale).toBeCloseTo(0.25 * 0.35 + 0.82 * 0.65, 5);

    const confirmedMale = fuseGenderProbabilities(0.08, 0.05);
    expect(confirmedMale.gender).toBe("male");

    // Ensure female probability at exactly 0.50 keeps a monotonic non-zero genderScore
    const borderlineFifty = fuseGenderProbabilities(0.5, 0.5);
    expect(borderlineFifty.gender).toBe("female");
    expect(borderlineFifty.genderScore).toBeGreaterThanOrEqual(0.12);

    // Borderline genderage predictions trigger head verification while clear extremes skip it
    expect(shouldVerifyFaceWithHead(0.35, DEFAULT_SETTINGS)).toBe(true);
    expect(shouldVerifyFaceWithHead(0.02, DEFAULT_SETTINGS)).toBe(false);
    expect(shouldVerifyFaceWithHead(0.85, DEFAULT_SETTINGS)).toBe(false);
    expect(
      shouldVerifyFaceWithHead(0.35, {
        ...DEFAULT_SETTINGS,
        blurFemaleFaces: true,
        blurMaleFaces: true,
      }),
    ).toBe(false);
  });
});
