// Unit tests for IoU video track smoothing, persistence, and frame-diff skipping.

import { describe, expect, it } from "bun:test";

import { DEFAULT_SETTINGS, INFERENCE_TIMEOUT_MS } from "./constants.ts";
import { computeFrameDiff, computeFrameDiffStats } from "./mediaProcessor.ts";
import { advanceCoastTracks, buildCoastedDecision } from "./videoDecisions.ts";
import { updateVideoTracks } from "./videoTracker.ts";
import {
  classifyFrameDiff,
  isPausedWithPosterCovered,
  isReusableVideoCachedHit,
  isVideoFrameStale,
  lookupVideoSigCache,
  projectTrackBox,
  storeVideoSigCache,
  storeVideoPredictionCaches,
  MAX_VIDEO_TIME_CACHE,
  type VideoSigCacheEntry,
} from "./videoTracks.ts";

function makeMockVideo(poster: string): HTMLVideoElement {
  return {
    paused: true,
    currentTime: 0,
    poster,
  } as unknown as HTMLVideoElement;
}

// Verify clean-frame coasting preserves region overlays instead of full-frame blur
describe("buildCoastedDecision", () => {
  it("keeps face-region semantics when a clean miss coasts", () => {
    const box = { x: 0.1, y: 0.2, width: 0.3, height: 0.4 };
    const coasted = buildCoastedDecision(
      { shouldBlur: false, reason: "clean", confidence: 0 },
      [box],
    );
    expect(coasted.shouldBlur).toBe(true);
    expect(coasted.reason).toBe("face");
    expect(coasted.regions).toEqual([box]);
  });
});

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

    // Keep track alive on brief occlusion for 1 missed frame, then evict promptly
    const t3 = updateVideoTracks(t2, []);
    expect(t3).toHaveLength(1);
    expect(t3[0]?.missed).toBe(1);

    const t4 = updateVideoTracks(t3, []);
    expect(t4).toHaveLength(0);
  });

  it("snaps fast motion while damping stationary jitter", () => {
    const base = updateVideoTracks(
      [],
      [{ x: 0.2, y: 0.1, width: 0.3, height: 0.4 }],
    );
    const baseBox = base[0]?.box;
    if (!baseBox) throw new Error("Expected initial track");
    const jitter = updateVideoTracks(base, [
      { x: 0.205, y: 0.102, width: 0.3, height: 0.4 },
    ])[0]?.box;
    const pan = updateVideoTracks(base, [
      { x: 0.42, y: 0.1, width: 0.3, height: 0.4 },
    ])[0]?.box;
    if (!jitter || !pan) throw new Error("Expected updated tracks");

    const jitterRatio = Math.abs(jitter.x - baseBox.x) / 0.005;
    const panDelta = Math.abs(
      pan.x + pan.width / 2 - (baseBox.x + baseBox.width / 2),
    );
    expect(jitterRatio).toBeLessThan(0.5);
    expect(panDelta / 0.22).toBeGreaterThan(0.75);
    expect(panDelta).toBeGreaterThan(0.16);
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

    // Project past the current box when a response arrives after capture latency
    const corrected = t2[0];
    if (!corrected) throw new Error("Expected tracked box");
    expect(projectTrackBox(corrected, 200).x).toBeGreaterThan(corrected.box.x);

    expect(isVideoFrameStale(1.2, 1, 1200, INFERENCE_TIMEOUT_MS)).toBe(false);
    expect(isVideoFrameStale(1.5, 1, 1200, INFERENCE_TIMEOUT_MS)).toBe(true);
    expect(isVideoFrameStale(2.5, 1, 1200, INFERENCE_TIMEOUT_MS)).toBe(true);
    expect(
      isVideoFrameStale(
        0.1,
        1,
        INFERENCE_TIMEOUT_MS + 600,
        INFERENCE_TIMEOUT_MS,
      ),
    ).toBe(true);
  });

  // Coasting keeps moving predicted boxes alive through multiple clean misses
  it("advances coasting tracks across clean misses with decaying motion", () => {
    const t1 = updateVideoTracks(
      [],
      [{ x: 0.1, y: 0.2, width: 0.2, height: 0.3 }],
    );
    const t2 = updateVideoTracks(t1, [
      { x: 0.18, y: 0.2, width: 0.2, height: 0.3 },
    ]);
    const corrected = t2[0];
    if (!corrected) throw new Error("Expected tracked box");
    const coastOne = advanceCoastTracks([corrected], 200);
    const coastTwo = advanceCoastTracks(coastOne, 200);
    expect(coastOne).toHaveLength(1);
    expect(coastTwo).toHaveLength(1);
    expect(coastTwo[0]?.box.x ?? 0).toBeGreaterThan(coastOne[0]?.box.x ?? 0);
  });
});

// Verify approximate signature hits never reuse stale positive region boxes
describe("isReusableVideoCachedHit", () => {
  it("reuses clean cached predictions but forces fresh inference for positives", () => {
    const clean = {
      raw: {
        nsfw: {
          porn: 0,
          hentai: 0,
          sexy: 0,
          neutral: 1,
          drawing: 0,
        },
        faces: [],
      },
      stagesRun: 127,
    };
    const positive = {
      raw: {
        nsfw: clean.raw.nsfw,
        faces: [
          {
            confidence: 0.9,
            gender: "female" as const,
            genderScore: 0.9,
            age: 25,
            boxAreaRatio: 0.1,
            box: { x: 0.2, y: 0.2, width: 0.2, height: 0.3 },
          },
        ],
      },
      stagesRun: 127,
    };
    expect(isReusableVideoCachedHit(clean, DEFAULT_SETTINGS)).toBe(true);
    expect(isReusableVideoCachedHit(positive, DEFAULT_SETTINGS)).toBe(false);
  });
});

// Verify bounded video time cache evicts the oldest key instead of freezing
describe("storeVideoPredictionCaches", () => {
  it("continues caching new timestamps after reaching the entry cap", () => {
    const state = {
      timeCache: new Map<string, { raw: never; stagesRun: number }>(),
      sigCache: [] as VideoSigCacheEntry[],
      hasPrevSig: false,
      prevSig: new Uint8Array(256),
    };
    const entry = { raw: undefined as never, stagesRun: 0 };
    for (let i = 0; i < MAX_VIDEO_TIME_CACHE + 5; i += 1) {
      storeVideoPredictionCaches(state, entry, `src@t${String(i)}`);
    }
    expect(state.timeCache.size).toBeLessThanOrEqual(MAX_VIDEO_TIME_CACHE);
    expect(
      state.timeCache.has(`src@t${String(MAX_VIDEO_TIME_CACHE + 4)}`),
    ).toBe(true);
  });
});

// Verify localized block motion is sampled while full-frame cuts reset tracks
describe("classifyFrameDiff", () => {
  it("requires both global and block change before declaring a scene cut", () => {
    expect(
      classifyFrameDiff({ meanDiff: 12, maxBlockDiff: 65 }, 300, true, false),
    ).toBe("sample");
    expect(
      classifyFrameDiff({ meanDiff: 30, maxBlockDiff: 60 }, 300, true, false),
    ).toBe("cut");
    expect(
      classifyFrameDiff({ meanDiff: 0.5, maxBlockDiff: 2 }, 100, false, false),
    ).toBe("skip");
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

  // Verify perceptual signature cache matches near-identical frames and rejects cuts
  it("matches similar 16x16 signatures and respects poster-cover guards", () => {
    const entries: VideoSigCacheEntry[] = [];
    const baseSig = new Uint8Array(256).fill(80);
    const pred = {
      raw: {
        nsfw: { porn: 0, hentai: 0, sexy: 0, neutral: 1, drawing: 0 },
        faces: [],
      },
      stagesRun: 1,
    };
    storeVideoSigCache(entries, baseSig, pred);
    expect(lookupVideoSigCache(entries, new Uint8Array(256).fill(82))).toBe(
      pred,
    );
    expect(
      lookupVideoSigCache(entries, new Uint8Array(256).fill(120)),
    ).toBeUndefined();

    const realPoster = makeMockVideo("https://example.com/poster.jpg");
    expect(isPausedWithPosterCovered(realPoster, true, false, false)).toBe(
      true,
    );
    expect(isPausedWithPosterCovered(realPoster, true, true, false)).toBe(
      false,
    );
    expect(isPausedWithPosterCovered(realPoster, true, false, true)).toBe(
      false,
    );
    expect(
      isPausedWithPosterCovered(
        makeMockVideo("data:image/svg+xml,<svg/>"),
        true,
        false,
        false,
      ),
    ).toBe(false);
  });

  // Verify missed-frame coasting scales displacement by elapsed dtScale
  it("scales velocity prediction by elapsed dtMs during missed frames", () => {
    const t1 = updateVideoTracks(
      [],
      [{ x: 0.1, y: 0.1, width: 0.2, height: 0.3 }],
      200,
    );

    // Translate the second box right to establish positive velocity
    const t2 = updateVideoTracks(
      t1,
      [{ x: 0.16, y: 0.1, width: 0.2, height: 0.3 }],
      200,
    );
    const shortCoast = updateVideoTracks(t2, [], 100)[0]?.box.x ?? 0;
    const longCoast = updateVideoTracks(t2, [], 400)[0]?.box.x ?? 0;

    // Longer coast intervals must predict farther along the motion vector
    expect(longCoast).toBeGreaterThan(shortCoast);
  });
});
