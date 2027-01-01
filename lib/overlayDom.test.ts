// Unit tests for overlay clipping against degenerate SPA and YouTube containers.

import { describe, expect, it } from "bun:test";

import { intersectClipAncestors } from "./overlayDom.ts";

// Collapsed body/scroll wrappers must never erase Smart Region overlays
describe("intersectClipAncestors", () => {
  it("ignores zero-height scroll roots while applying real thumbnail clip boxes", () => {
    const overlay = { left: 96, top: 112, width: 325, height: 182 };
    const clipped = intersectClipAncestors(overlay, [
      { left: 0, top: 0, width: 785, height: 0 }, // YouTube body rect
      { left: 96, top: 112, width: 325, height: 182 }, // thumbnail anchor
      { left: 72, top: 56, width: 713, height: 6938 }, // page scroll container
    ]);
    expect(clipped).toEqual(overlay);
  });

  it("clips overlays to visible viewport bounds on partial cards", () => {
    const clipped = intersectClipAncestors(
      { left: 96, top: 375, width: 211, height: 317 },
      [{ left: 96, top: 375, width: 211, height: 226 }],
    );
    expect(clipped).toEqual({ left: 96, top: 375, width: 211, height: 226 });
  });
});
