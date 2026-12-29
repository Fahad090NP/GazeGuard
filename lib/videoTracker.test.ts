// Unit tests for IoU video track smoothing, persistence, and frame-diff skipping.

import { describe, expect, it } from "bun:test";

import { computeFrameDiff, computeFrameDiffStats } from "./mediaProcessor.ts";
import { updateVideoTracks } from "./videoTracker.ts";
import { isVideoFrameStale } from "./videoTracks.ts";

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

    // Keep track alive on brief occlusion for up to 2 missed frames, then evict cleanly
    const t3 = updateVideoTracks(t2, []);
    expect(t3).toHaveLength(1);
    expect(t3[0]?.missed).toBe(1);

    const t4 = updateVideoTracks(t3, []);
    expect(t4).toHaveLength(1);
    expect(t4[0]?.missed).toBe(2);

    const t5 = updateVideoTracks(t4, []);
    expect(t5).toHaveLength(0);
  });

  it("damps sudden box jumps while tracking smooth motion closely", () => {
    const base = updateVideoTracks(
      [],
      [{ x: 0.2, y: 0.1, width: 0.3, height: 0.4 }],
    );
    const shifted = updateVideoTracks(base, [
      { x: 0.23, y: 0.12, width: 0.3, height: 0.4 },
    ]);
    const smoothDelta = Math.abs(
      (shifted[0]?.box.x ?? 0) - (base[0]?.box.x ?? 0),
    );

    const jumped = updateVideoTracks(base, [
      { x: 0.35, y: 0.1, width: 0.3, height: 0.4 },
    ]);
    const jumpDelta = Math.abs((jumped[0]?.box.x ?? 0) - (base[0]?.box.x ?? 0));

    const smoothRatio = smoothDelta / 0.03;
    const jumpRatio = jumpDelta / 0.15;
    expect(smoothRatio).toBeGreaterThan(jumpRatio);
    expect(jumpDelta).toBeLessThan(0.05);
  });

  // Track velocity forward on brief occlusion and scale stale tolerance with slow CPU RTT
  it("predicts velocity across missed frames and scales stale drift with RTT", () => {
    const t1 = updateVideoTracks(
      [],
      [{ x: 0.1, y: 0.2, width: 0.2, height: 0.3 }],
    );
    const t2 = updateVideoTracks(t1, [
      { x: 0.15, y: 0.2, width: 0.2, height: 0.3 },
    ]);
    const t3 = updateVideoTracks(t2, []);
    expect((t3[0]?.vx ?? 0) > 0).toBe(true);
    expect((t3[0]?.box.x ?? 0) > (t2[0]?.box.x ?? 0)).toBe(true);

    expect(isVideoFrameStale(1.2, 1, 1200, 5000)).toBe(false);
    expect(isVideoFrameStale(2.5, 1, 1200, 5000)).toBe(true);
    expect(isVideoFrameStale(0.1, 1, 6000, 5000)).toBe(true);
  });
});

// Verify 16x16 luma frame diff distinguishes static frames from scene cuts
describe("computeFrameDiff", () => {
  it("returns near-zero diff for static frames and high diff for scene changes", () => {
    const frameA = new Uint8Array(256).fill(100);
    const frameNear = new Uint8Array(256).fill(102);
    const frameCut = new Uint8Array(256).fill(210);

    expect(computeFrameDiff(frameA, frameA)).toBe(0);
    expect(computeFrameDiff(frameA, frameNear)).toBe(2);
    expect(computeFrameDiff(frameA, frameCut)).toBe(110);

    // Localized 4x4 block motion raises maxBlockDiff even when global mean stays low
    const frameLocal = new Uint8Array(256).fill(100);
    for (let r = 0; r < 4; r += 1) {
      for (let c = 0; c < 4; c += 1) {
        frameLocal[r * 16 + c] = 200;
      }
    }
    const localStats = computeFrameDiffStats(frameA, frameLocal);
    expect(localStats.meanDiff).toBeLessThan(10);
    expect(localStats.maxBlockDiff).toBe(100);
  });
});
