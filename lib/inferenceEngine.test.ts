// Unit tests for inference queue isolation, Wholebody34 stage masks, and YOLO thresholds.

import { describe, expect, it } from "bun:test";

import { DEFAULT_SETTINGS } from "./constants.ts";
import {
  makeErrorResponse,
  resolveYoloThreshold,
  serializeInference,
  shouldRunNsfwForFrame,
  shouldUseTiledVideoDetection,
  WHOLEBODY_STAGE_MASK,
} from "./inferenceEngine.ts";
import {
  STAGE_FACES,
  STAGE_HEAD_FEMALE,
  STAGE_HEAD_MALE,
  STAGE_HEAD_STRICT,
  STAGE_REGION_BOXES,
  STAGE_YOLO,
} from "./predictionStore.ts";

// Verify inference errors blur while media decode failures stay clean
describe("makeErrorResponse", () => {
  it("fails closed on runtime/ORT errors and fails open on media load errors", () => {
    expect(
      makeErrorResponse("Inference timed out", 0).decision.shouldBlur,
    ).toBe(true);
    expect(makeErrorResponse("WebGPU device lost", 0).decision.shouldBlur).toBe(
      true,
    );
    expect(
      makeErrorResponse("Session creation failed", 0).decision.shouldBlur,
    ).toBe(true);
    expect(
      makeErrorResponse("Bitmap decode failed", 0).decision.shouldBlur,
    ).toBe(false);
    expect(
      makeErrorResponse("Media fetch failed with status 404", 0).decision
        .shouldBlur,
    ).toBe(false);
  });
});

describe("WHOLEBODY_STAGE_MASK and resolveYoloThreshold", () => {
  it("marks all person/gender/region stages complete and scales YOLO threshold monotonically", () => {
    expect(WHOLEBODY_STAGE_MASK & STAGE_FACES).toBe(STAGE_FACES);
    expect(WHOLEBODY_STAGE_MASK & STAGE_HEAD_FEMALE).toBe(STAGE_HEAD_FEMALE);
    expect(WHOLEBODY_STAGE_MASK & STAGE_HEAD_STRICT).toBe(STAGE_HEAD_STRICT);
    expect(WHOLEBODY_STAGE_MASK & STAGE_HEAD_MALE).toBe(STAGE_HEAD_MALE);
    expect(WHOLEBODY_STAGE_MASK & STAGE_YOLO).toBe(STAGE_YOLO);
    expect(WHOLEBODY_STAGE_MASK & STAGE_REGION_BOXES).toBe(STAGE_REGION_BOXES);

    const low = resolveYoloThreshold(0.2);
    const mid = resolveYoloThreshold(0.6);
    const high = resolveYoloThreshold(1);
    expect(low).toBeGreaterThan(mid);
    expect(mid).toBeGreaterThanOrEqual(high);
    expect(high).toBeGreaterThanOrEqual(0.18);
  });
});

// Verify region video skips pointless NSFW passes while keeping periodic checks when needed
describe("shouldRunNsfwForFrame", () => {
  it("skips empty detections and fully covered two-gender frames", () => {
    const regionBoth = {
      ...DEFAULT_SETTINGS,
      blurMode: "region" as const,
      blurFemaleFaces: true,
      blurMaleFaces: true,
    };
    expect(
      shouldRunNsfwForFrame(regionBoth, {
        isVideo: true,
        hasDetections: false,
        matchedPerson: false,
        videoId: "nsfw-empty",
      }),
    ).toBe(false);
    expect(
      shouldRunNsfwForFrame(regionBoth, {
        isVideo: true,
        hasDetections: true,
        matchedPerson: true,
        videoId: "nsfw-both",
      }),
    ).toBe(false);
    expect(
      shouldRunNsfwForFrame(
        { ...DEFAULT_SETTINGS, blurMode: "region", blurMaleFaces: false },
        {
          isVideo: true,
          hasDetections: true,
          matchedPerson: true,
          videoId: "nsfw-female",
        },
      ),
    ).toBe(true);
  });
});

// Verify tiled high-resolution passes alternate with lighter full-frame passes
describe("shouldUseTiledVideoDetection", () => {
  it("starts tiled and alternates every other frame per video", () => {
    const id = "tile-parity-test";
    expect(shouldUseTiledVideoDetection(id)).toBe(true);
    expect(shouldUseTiledVideoDetection(id)).toBe(false);
    expect(shouldUseTiledVideoDetection(id)).toBe(true);
  });
});

// Ensure one failing inference task never stalls or poisons subsequent serialized tasks
describe("serializeInference", () => {
  it("isolates task rejections across sequential callers", async () => {
    const failed = serializeInference(() =>
      Promise.reject(new Error("boom")),
    ).catch((error: unknown) =>
      error instanceof Error ? error.message : String(error),
    );
    const succeeded = serializeInference(() => Promise.resolve("ok"));

    // Both tasks must settle independently even after the first rejects
    expect(await failed).toBe("boom");
    expect(await succeeded).toBe("ok");
  });
});
