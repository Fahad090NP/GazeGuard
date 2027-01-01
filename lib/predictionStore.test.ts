// Unit tests for stage-bitmask cache sufficiency, 64-bit dHash, and priority inference scheduling.

import { describe, expect, it } from "bun:test";

import { evaluatePrediction } from "./classifier.ts";
import { DEFAULT_SETTINGS, ZERO_NSFW } from "./constants.ts";
import {
  PRIORITY_PREFETCH,
  PRIORITY_VIDEO,
  PRIORITY_VIEWPORT,
  scheduleInference,
} from "./inferenceScheduler.ts";
import {
  buildFlightKey,
  computeDHashFromRgba,
  computeRequiredStages,
  dHashHammingDistance,
  isCachedPredictionSufficient,
  lookupPersistentBatch,
  mergeCachedPrediction,
  STAGE_FACES,
  STAGE_HEAD_FEMALE,
  STAGE_HEAD_MALE,
  STAGE_HEAD_STRICT,
  STAGE_NSFW,
  STAGE_NSFW_SKIPPED,
  STAGE_REGION_BOXES,
  STAGE_YOLO,
  storePrediction,
} from "./predictionStore.ts";
import type { RawPrediction } from "./types.ts";

// Shared clean and female face fixtures used across stage-bitmask cache tests
const CLEAN_RAW: RawPrediction = {
  nsfw: ZERO_NSFW,
  faces: [],
};

const FEMALE_FACE_RAW: RawPrediction = {
  nsfw: ZERO_NSFW,
  faces: [
    {
      confidence: 0.9,
      gender: "female",
      genderScore: 0.8,
      age: 26,
      boxAreaRatio: 0.15,
    },
  ],
};

describe("stage-bitmask cache sufficiency", () => {
  it("reuses full-mode confirmed face hits without NSFW while rejecting clean partial entries on mode switch", () => {
    const faceOnlyHit = {
      raw: FEMALE_FACE_RAW,
      stagesRun: STAGE_FACES | STAGE_HEAD_FEMALE,
    };

    // Valid in Modest full mode because face already triggers blur
    expect(isCachedPredictionSufficient(faceOnlyHit, DEFAULT_SETTINGS)).toBe(
      true,
    );

    // Invalid when switching to NSFW-only mode because NSFW stage never ran
    const nsfwOnly = {
      ...DEFAULT_SETTINGS,
      blurFemaleFaces: false,
      blurNsfw: true,
    };
    expect(isCachedPredictionSufficient(faceOnlyHit, nsfwOnly)).toBe(false);

    // Clean entry missing YOLO is insufficient for Modest (strictness 0.6)
    const missingYolo = {
      raw: CLEAN_RAW,
      stagesRun: STAGE_FACES | STAGE_HEAD_FEMALE | STAGE_NSFW,
    };
    expect(isCachedPredictionSufficient(missingYolo, DEFAULT_SETTINGS)).toBe(
      false,
    );
    expect(
      isCachedPredictionSufficient(
        {
          raw: CLEAN_RAW,
          stagesRun: computeRequiredStages(DEFAULT_SETTINGS),
        },
        DEFAULT_SETTINGS,
      ),
    ).toBe(true);
    expect(computeRequiredStages(nsfwOnly)).toBe(STAGE_NSFW);
    expect(
      isCachedPredictionSufficient(
        { raw: CLEAN_RAW, stagesRun: STAGE_YOLO | STAGE_NSFW },
        nsfwOnly,
      ),
    ).toBe(true);

    // Clean drawings without YOLO no longer bypass required stage masks
    const cleanDrawing = {
      raw: {
        nsfw: { drawing: 0.9, hentai: 0, neutral: 0.1, porn: 0, sexy: 0 },
        faces: [],
      },
      stagesRun: STAGE_FACES | STAGE_HEAD_FEMALE | STAGE_NSFW,
    };
    expect(isCachedPredictionSufficient(cleanDrawing, DEFAULT_SETTINGS)).toBe(
      false,
    );
    expect(
      isCachedPredictionSufficient(cleanDrawing, {
        ...DEFAULT_SETTINGS,
        blurMode: "region",
      }),
    ).toBe(false);

    // Region videos that skipped NSFW because persons were covered stay reusable
    const regionBoth = {
      ...DEFAULT_SETTINGS,
      blurMode: "region" as const,
      blurMaleFaces: true,
    };
    const skippedNsfw = {
      raw: FEMALE_FACE_RAW,
      stagesRun:
        (computeRequiredStages(regionBoth) & ~STAGE_NSFW) | STAGE_NSFW_SKIPPED,
    };
    expect(isCachedPredictionSufficient(skippedNsfw, regionBoth)).toBe(true);
    expect(
      isCachedPredictionSufficient(skippedNsfw, {
        ...regionBoth,
        blurMaleFaces: false,
      }),
    ).toBe(false);
  });

  // Confirm bulk cache probes return stage-sufficient L1 hits and omit misses cleanly
  it("resolves bulk cache probes for sufficient keys without touching missing entries", async () => {
    storePrediction("https://cdn.test/bulk-hit.jpg", {
      raw: FEMALE_FACE_RAW,
      stagesRun: STAGE_FACES | STAGE_HEAD_FEMALE,
    });
    const hits = await lookupPersistentBatch(
      ["https://cdn.test/bulk-hit.jpg", "https://cdn.test/bulk-miss.jpg"],
      DEFAULT_SETTINGS,
    );
    expect(Object.keys(hits)).toEqual(["https://cdn.test/bulk-hit.jpg"]);
  });
});

// Verify 64-bit dHash distinguishes horizontal gradients and aspect buckets
describe("computeDHashFromRgba", () => {
  it("produces deterministic distinct hashes for opposite gradients", () => {
    const leftBright = new Uint8ClampedArray(9 * 8 * 4);
    const rightBright = new Uint8ClampedArray(9 * 8 * 4);
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 9; c += 1) {
        const off = (r * 9 + c) * 4;
        const vLeft = 255 - c * 28;
        const vRight = c * 28;
        leftBright[off + 0] = vLeft;
        leftBright[off + 1] = vLeft;
        leftBright[off + 2] = vLeft;
        rightBright[off + 0] = vRight;
        rightBright[off + 1] = vRight;
        rightBright[off + 2] = vRight;
      }
    }

    const h1 = computeDHashFromRgba(leftBright, 640, 360);
    const h2 = computeDHashFromRgba(rightBright, 640, 360);
    expect(h1).toBe(computeDHashFromRgba(leftBright, 640, 360));
    expect(h1).not.toBe(h2);
    expect(h1.endsWith(":18")).toBe(true);
    expect(
      dHashHammingDistance("0000000000000000:18", "0000000000000003:18"),
    ).toBe(2);
    expect(
      dHashHammingDistance("0000000000000000:18", "0000000000000001:12"),
    ).toBe(Infinity);
  });

  // Ensure partial stage updates never clobber broader cached predictions
  it("merges cached predictions by preserving superset stage bitmasks", () => {
    const fullEntry = {
      raw: {
        nsfw: { drawing: 0.1, hentai: 0, neutral: 0.85, porn: 0, sexy: 0.05 },
        faces: FEMALE_FACE_RAW.faces,
      },
      stagesRun: STAGE_FACES | STAGE_HEAD_FEMALE | STAGE_NSFW | STAGE_YOLO,
    };
    const partialEntry = {
      raw: FEMALE_FACE_RAW,
      stagesRun: STAGE_FACES | STAGE_HEAD_FEMALE,
    };
    const merged = mergeCachedPrediction(fullEntry, partialEntry);
    expect(merged.stagesRun).toBe(fullEntry.stagesRun);
    expect(merged.raw.nsfw.neutral).toBeCloseTo(0.85, 5);

    // Incompatible face masks must not OR unverified/missing stage bits onto old face boxes
    const nsfwOnly = {
      raw: {
        nsfw: { drawing: 0.05, hentai: 0, neutral: 0.9, porn: 0, sexy: 0.05 },
        faces: [],
      },
      stagesRun: STAGE_NSFW,
    };
    const headPlusYolo = {
      raw: FEMALE_FACE_RAW,
      stagesRun: STAGE_FACES | STAGE_HEAD_FEMALE | STAGE_YOLO,
    };
    const combined = mergeCachedPrediction(nsfwOnly, headPlusYolo);
    expect(combined.stagesRun).toBe(headPlusYolo.stagesRun | STAGE_NSFW);
    expect(combined.raw.nsfw.neutral).toBeCloseTo(0.9, 5);
    expect(combined.raw.faces).toEqual(FEMALE_FACE_RAW.faces);

    // A smaller protective face mask must beat a larger clean face mask
    const cleanFullFaces = {
      raw: {
        nsfw: { drawing: 0, hentai: 0, neutral: 0.95, porn: 0, sexy: 0.05 },
        faces: [],
      },
      stagesRun:
        STAGE_FACES |
        STAGE_HEAD_FEMALE |
        STAGE_HEAD_STRICT |
        STAGE_HEAD_MALE |
        STAGE_YOLO |
        STAGE_REGION_BOXES,
    };
    const explicitNsfwOnly = {
      raw: {
        nsfw: { drawing: 0, hentai: 0, neutral: 0.1, porn: 0.9, sexy: 0 },
        faces: [],
      },
      stagesRun: STAGE_NSFW,
    };
    const protective = mergeCachedPrediction(cleanFullFaces, explicitNsfwOnly);
    expect(protective.raw.nsfw.porn).toBeCloseTo(0.9, 5);
    expect(
      evaluatePrediction(protective.raw, DEFAULT_SETTINGS).shouldBlur,
    ).toBeTrue();
  });
});

// Verify in-flight dedup keys never merge requests with different strictness policies
describe("buildFlightKey", () => {
  it("separates flights across strictness buckets", () => {
    const low = buildFlightKey("pic", { ...DEFAULT_SETTINGS, strictness: 0.3 });
    const high = buildFlightKey("pic", {
      ...DEFAULT_SETTINGS,
      strictness: 0.7,
    });
    expect(low).not.toBe(high);
    expect(buildFlightKey("pic", DEFAULT_SETTINGS)).toBe(
      buildFlightKey("pic", { ...DEFAULT_SETTINGS }),
    );
  });
});

// Verify priority ordering and latest-frame-wins video coalescing
describe("scheduleInference", () => {
  it("recovers after a synchronous task throw without deadlocking the queue", async () => {
    const failed = scheduleInference(() => {
      throw new Error("Synchronous task failure");
    });
    await expect(failed).rejects.toThrow("Synchronous task failure");
    await expect(
      scheduleInference(() => Promise.resolve("recovered")),
    ).resolves.toBe("recovered");
  });

  // Verify priority order and latest-frame-wins video coalescing
  it("runs video and viewport ahead of prefetch and drops superseded queued video frames", async () => {
    const order: string[] = [];
    const gate = Promise.withResolvers<boolean>();
    let droppedCount = 0;

    const blocker = scheduleInference(
      () => {
        order.push("blocker");
        return gate.promise;
      },
      { priority: PRIORITY_VIEWPORT },
    );

    const prefetch = scheduleInference(
      () => {
        order.push("prefetch");
        return Promise.resolve();
      },
      { priority: PRIORITY_PREFETCH },
    );
    const viewport = scheduleInference(
      () => {
        order.push("viewport");
        return Promise.resolve();
      },
      { priority: PRIORITY_VIEWPORT },
    );
    const staleVideo = scheduleInference(
      () => {
        order.push("stale-video");
        return Promise.resolve();
      },
      {
        priority: PRIORITY_VIDEO,
        coalesceKey: "vid-1",
        onDropped: () => {
          droppedCount += 1;
        },
      },
    );
    const freshVideo = scheduleInference(
      () => {
        order.push("fresh-video");
        return Promise.resolve();
      },
      { priority: PRIORITY_VIDEO, coalesceKey: "vid-1" },
    );

    // Release blocker and confirm fresh video runs ahead of viewport and prefetch
    gate.resolve(true);
    const staleResult = await staleVideo.catch((error: unknown) =>
      error instanceof Error ? error.message : String(error),
    );
    await Promise.all([blocker, prefetch, viewport, freshVideo]);

    expect(droppedCount).toBe(1);
    expect(staleResult).toContain("Superseded");
    expect(order).toEqual(["blocker", "fresh-video", "viewport", "prefetch"]);
  });

  // A newer frame must also cancel the currently running frame, not only queued ones
  it("drops the running task sharing a coalesceKey", async () => {
    let dropped = 0;
    const gate = Promise.withResolvers<string>();
    const stale = scheduleInference(() => gate.promise, {
      priority: PRIORITY_VIDEO,
      coalesceKey: "live-video",
      onDropped: () => {
        dropped += 1;
      },
    });
    const fresh = scheduleInference(() => Promise.resolve("fresh-frame"), {
      priority: PRIORITY_VIDEO,
      coalesceKey: "live-video",
    });

    const staleError = await stale.catch((error: unknown) =>
      error instanceof Error ? error.message : String(error),
    );
    expect(staleError).toContain("Superseded");
    expect(dropped).toBe(1);

    gate.resolve("stale-frame");
    await expect(fresh).resolves.toBe("fresh-frame");
  });

  // Yield after a batch of video runs so live playback stays fast without starving viewport work

  // Reset the scheduler's consecutive-video counter before checking fair queuing

  it("prevents continuous video frames from starving viewport tasks", async () => {
    await scheduleInference(() => Promise.resolve(), {
      priority: PRIORITY_VIEWPORT,
    });
    const order: string[] = [];
    const gate = Promise.withResolvers<boolean>();
    const blocker = scheduleInference(() => gate.promise, {
      priority: PRIORITY_VIDEO,
    });
    const videoTasks: Promise<unknown>[] = [];
    for (let index = 1; index <= 8; index += 1) {
      videoTasks.push(
        scheduleInference(
          () => {
            order.push(`v${String(index)}`);
            return Promise.resolve();
          },
          { priority: PRIORITY_VIDEO },
        ),
      );
    }
    const vp = scheduleInference(
      () => {
        order.push("vp");
        return Promise.resolve();
      },
      { priority: PRIORITY_VIEWPORT },
    );

    // Release the blocker and confirm fair viewport scheduling under continuous video
    gate.resolve(true);
    await Promise.all([blocker, ...videoTasks, vp]);
    expect(order).toEqual([
      "v1",
      "v2",
      "v3",
      "v4",
      "v5",
      "v6",
      "v7",
      "vp",
      "v8",
    ]);
  }); // Keep viewport fairness bounded without starving playback
});
