// Unit tests for IoU video track smoothing and missed-frame persistence.

import { describe, expect, it } from "bun:test";

import { updateVideoTracks } from "./videoTracker.ts";

describe("updateVideoTracks", () => {
  it("matches overlapping boxes via IoU and preserves missed tracks briefly", () => {
    const t1 = updateVideoTracks(
      [],
      [{ x: 0.2, y: 0.1, width: 0.3, height: 0.5 }],
    );
    expect(t1).toHaveLength(1);
    expect(t1[0]?.missed).toBe(0);

    // Smoothly track a slightly shifted box
    const t2 = updateVideoTracks(t1, [
      { x: 0.24, y: 0.12, width: 0.3, height: 0.5 },
    ]);
    expect(t2).toHaveLength(1);
    expect(t2[0]?.missed).toBe(0);
    expect(t2[0]?.box.x).toBeGreaterThan(0.18);

    // Keep track alive on brief occlusion for up to 2 missed frames
    const t3 = updateVideoTracks(t2, []);
    expect(t3).toHaveLength(1);
    expect(t3[0]?.missed).toBe(1);
  });
});
