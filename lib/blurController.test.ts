// Unit tests for blur overlay object-fit mapping and overlapping box merging.

import { describe, expect, it } from "bun:test";

import {
  computeRenderedContentBox,
  mergeOverlappingRegions,
} from "./blurController.ts";

describe("computeRenderedContentBox", () => {
  it("maps object-fit cover and contain bounds accurately", () => {
    const rect = { left: 10, top: 20, width: 200, height: 200 };
    const cover = computeRenderedContentBox(rect, 400, 200, "cover");
    expect(cover).toEqual({ left: -90, top: 20, width: 400, height: 200 });

    const contain = computeRenderedContentBox(rect, 400, 200, "contain");
    expect(contain).toEqual({ left: 10, top: 70, width: 200, height: 100 });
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
});
