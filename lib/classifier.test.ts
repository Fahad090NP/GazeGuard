// Unit tests for NSFW and face classification policy thresholds.

import { describe, expect, it } from "bun:test";

import {
  evaluateFaces,
  evaluateNsfw,
  evaluatePrediction,
} from "./classifier.ts";
import { DEFAULT_SETTINGS } from "./constants.ts";
import type { NsfwScores, RawPrediction } from "./types.ts";

const CLEAN_NSFW: NsfwScores = {
  porn: 0.01,
  hentai: 0.01,
  sexy: 0.03,
  neutral: 0.9,
  drawing: 0.05,
};

describe("evaluateNsfw", () => {
  it("flags explicit porn or hentai at balanced strictness", () => {
    const result = evaluateNsfw(
      { porn: 0.45, hentai: 0.05, sexy: 0.2, neutral: 0.25, drawing: 0.05 },
      0.55,
    );

    expect(result.matched).toBe(true);
  });

  it("avoids false positives on neutral photos with moderate sexy score", () => {
    const result = evaluateNsfw(
      { porn: 0.02, hentai: 0.01, sexy: 0.35, neutral: 0.6, drawing: 0.02 },
      0.55,
    );

    expect(result.matched).toBe(false);
  });

  it("avoids false positives on clean illustrations and icons", () => {
    const result = evaluateNsfw(
      { porn: 0.01, hentai: 0.02, sexy: 0.15, neutral: 0.12, drawing: 0.7 },
      0.55,
    );

    expect(result.matched).toBe(false);
  });
});

// Verify face area, confidence, and gender filters
describe("evaluateFaces", () => {
  it("ignores tiny noisy detections and low-confidence artifacts", () => {
    const result = evaluateFaces(
      [
        {
          confidence: 0.85,
          gender: "female",
          genderScore: 0.9,
          age: 25,
          boxAreaRatio: 0.0002,
        },
        {
          confidence: 0.26,
          gender: "female",
          genderScore: 0.8,
          age: 24,
          boxAreaRatio: 0.2,
        },
      ],
      DEFAULT_SETTINGS,
    );

    expect(result.matched).toBe(false);
  });

  // Confirm adult target gender faces pass confidence and area gates
  it("blurs target gender faces meeting confidence and area thresholds", () => {
    const result = evaluateFaces(
      [
        {
          confidence: 0.78,
          gender: "female",
          genderScore: 0.72,
          age: 26,
          boxAreaRatio: 0.15,
        },
      ],
      DEFAULT_SETTINGS,
    );

    expect(result.matched).toBe(true);
  });

  it("handles Human genderScore scale and skips young children in balanced mode", () => {
    const adultResult = evaluateFaces(
      [
        {
          confidence: 0.91,
          gender: "female",
          genderScore: 0.17,
          age: 29.3,
          boxAreaRatio: 0.018,
        },
      ],
      DEFAULT_SETTINGS,
    );
    const childResult = evaluateFaces(
      [
        {
          confidence: 0.9,
          gender: "female",
          genderScore: 0.28,
          age: 4.1,
          boxAreaRatio: 0.21,
        },
      ],
      DEFAULT_SETTINGS,
    );

    expect(adultResult.matched).toBe(true);
    expect(childResult.matched).toBe(false);
  });

  // Verify medium-shot and ambiguous adult faces are caught at max strictness
  it("catches medium-shot faces and ambiguous adult faces at high strictness", () => {
    const highStrictSettings = { ...DEFAULT_SETTINGS, strictness: 1 };
    const mediumShot = evaluateFaces(
      [
        {
          confidence: 0.72,
          gender: "female",
          genderScore: 0.25,
          age: 28,
          boxAreaRatio: 0.002,
        },
      ],
      highStrictSettings,
    );
    const ambiguousAdult = evaluateFaces(
      [
        {
          confidence: 0.65,
          gender: "male",
          genderScore: 0.1,
          age: 58,
          boxAreaRatio: 0.05,
        },
      ],
      highStrictSettings,
    );
    const clearMale = evaluateFaces(
      [
        {
          confidence: 0.85,
          gender: "male",
          genderScore: 0.55,
          age: 34,
          boxAreaRatio: 0.08,
        },
      ],
      highStrictSettings,
    );

    expect(mediumShot.matched).toBe(true);
    expect(ambiguousAdult.matched).toBe(true);
    expect(clearMale.matched).toBe(false);
  });
});

// Verify instant policy re-evaluation without re-running model inference
describe("evaluatePrediction", () => {
  // Confirm toggling blurMaleFaces flips decision immediately
  it("re-evaluates raw predictions cleanly when settings change", () => {
    const raw: RawPrediction = {
      nsfw: CLEAN_NSFW,
      faces: [
        {
          confidence: 0.82,
          gender: "male",
          genderScore: 0.88,
          age: 30,
          boxAreaRatio: 0.18,
        },
      ],
    };

    // Default disables male face blurring while explicit toggle enables it
    expect(evaluatePrediction(raw, DEFAULT_SETTINGS).shouldBlur).toBe(false);
    expect(
      evaluatePrediction(raw, { ...DEFAULT_SETTINGS, blurMaleFaces: true })
        .shouldBlur,
    ).toBe(true);
  });

  // Verify targeted bounding regions are returned for face hits and omitted for whole-image NSFW hits
  it("returns regions only for face decisions and omits them for nsfw decisions", () => {
    const faceBox = { x: 0.2, y: 0.1, width: 0.3, height: 0.35 };
    const faceDecision = evaluatePrediction(
      {
        nsfw: CLEAN_NSFW,
        faces: [
          {
            confidence: 0.9,
            gender: "female",
            genderScore: 0.85,
            age: 26,
            boxAreaRatio: 0.12,
            box: faceBox,
          },
        ],
      },
      DEFAULT_SETTINGS,
    );
    const nsfwDecision = evaluatePrediction(
      {
        nsfw: {
          porn: 0.88,
          hentai: 0.02,
          sexy: 0.05,
          neutral: 0.03,
          drawing: 0.02,
        },
        faces: [
          {
            confidence: 0.9,
            gender: "female",
            genderScore: 0.85,
            age: 26,
            boxAreaRatio: 0.12,
            box: faceBox,
          },
        ],
      },
      DEFAULT_SETTINGS,
    );

    // Confirm face hits include bounding regions while whole-image NSFW omits regions
    expect(faceDecision.reason).toBe("face");
    expect(faceDecision.regions).toEqual([faceBox]);
    expect(nsfwDecision.reason).toBe("nsfw");
    expect(nsfwDecision.regions).toBeUndefined();
  });
});
