// Unit tests for shared clamping and bounding-box overlap helpers.

import { describe, expect, it } from "bun:test";

import { boxIou, boxIouCoords, clamp01, clampNumber } from "./math.ts";

describe("shared math helpers", () => {
  it("clamps numbers and NaN safely", () => {
    expect(clamp01(-0.5)).toBe(0);
    expect(clamp01(1.5)).toBe(1);
    expect(clamp01(NaN)).toBe(0);
    expect(clampNumber(NaN, 6, 48)).toBe(6);
    expect(clampNumber(22, 6, 48)).toBe(22);
  });

  it("computes exact IoU for corner and normalized boxes", () => {
    expect(boxIouCoords([0, 0, 2, 2], [1, 1, 3, 3])).toBeCloseTo(1 / 7, 6);
    expect(boxIouCoords([0, 0, 1, 1], [2, 2, 3, 3])).toBe(0);

    // Partial overlap normalizes against union area, not the smaller box
    expect(
      boxIou(
        { x: 0, y: 0, width: 0.5, height: 0.5 },
        { x: 0.25, y: 0.25, width: 0.5, height: 0.5 },
      ),
    ).toBeCloseTo(1 / 7, 6);
  });
});
