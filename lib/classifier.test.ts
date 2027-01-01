// Unit tests for NSFW, face classification, and full vs region blur policy evaluation.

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

  // Catch combined suggestive + explicit mass when neutral probability is low
  it("flags combined suggestive and explicit probability mass when neutral is low", () => {
    const result = evaluateNsfw(
      { porn: 0.2, hentai: 0.05, sexy: 0.34, neutral: 0.35, drawing: 0.06 },
      0.6,
    );

    expect(result.matched).toBe(true);
  });

  it("does not allow high drawing score to suppress explicit hentai content", () => {
    const result = evaluateNsfw(
      { porn: 0, hentai: 0.34, sexy: 0, neutral: 0, drawing: 0.66 },
      0.6,
    );

    expect(result.matched).toBe(true);
  });

  // Verify high drawing score yields to combined explicit + suggestive mass when neutral is low
  it("allows combined NSFW mass to override the drawing veto", () => {
    const result = evaluateNsfw(
      { porn: 0.18, hentai: 0.08, sexy: 0.27, neutral: 0.05, drawing: 0.66 },
      0.6,
    );

    expect(result.matched).toBe(true);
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

  it("handles margin genderScore scale and skips young children in modest mode", () => {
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

  // Verify Strict mode (both genders enabled) blurs unknown and borderline faces without leaking
  it("blurs unknown unclaimed persons and borderline faces when both genders are enabled", () => {
    const strictBoth = {
      ...DEFAULT_SETTINGS,
      blurFemaleFaces: true,
      blurMaleFaces: true,
      strictness: 0.8,
    };
    const unknownPerson = evaluateFaces(
      [
        {
          confidence: 0.7,
          gender: "unknown",
          genderScore: 0.04,
          age: 25,
          boxAreaRatio: 0.12,
        },
      ],
      strictBoth,
    );
    const borderlineFace = evaluateFaces(
      [
        {
          confidence: 0.8,
          gender: "female",
          genderScore: 0.01,
          age: 24,
          boxAreaRatio: 0.08,
        },
      ],
      strictBoth,
    );

    expect(unknownPerson.matched).toBe(true);
    expect(borderlineFace.matched).toBe(true);
  });
});

// Verify instant policy re-evaluation and full vs region blur mode handling
describe("evaluatePrediction", () => {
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

    expect(evaluatePrediction(raw, DEFAULT_SETTINGS).shouldBlur).toBe(false);
    expect(
      evaluatePrediction(raw, { ...DEFAULT_SETTINGS, blurMaleFaces: true })
        .shouldBlur,
    ).toBe(true);
  });

  // Verify region mode applies person boxes to both face and NSFW hits while full mode omits them
  it("emits region boxes in Smart Region for face and NSFW hits and omits them for full mode", () => {
    const faceBox = { x: 0.2, y: 0.1, width: 0.3, height: 0.35 };
    const faceRaw: RawPrediction = {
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
    };
    const explicitRaw: RawPrediction = {
      nsfw: {
        porn: 0.88,
        hentai: 0.02,
        sexy: 0.05,
        neutral: 0.03,
        drawing: 0.02,
      },
      faces: faceRaw.faces,
    };

    const fullModeDecision = evaluatePrediction(faceRaw, {
      ...DEFAULT_SETTINGS,
      blurMode: "full",
    });
    const regionModeDecision = evaluatePrediction(faceRaw, {
      ...DEFAULT_SETTINGS,
      blurMode: "region",
    });
    const nsfwRegion = evaluatePrediction(explicitRaw, {
      ...DEFAULT_SETTINGS,
      blurMode: "region",
    });
    const nsfwFull = evaluatePrediction(explicitRaw, {
      ...DEFAULT_SETTINGS,
      blurMode: "full",
    });

    // Confirm full mode omits regions, region mode emits face and NSFW person regions
    expect(fullModeDecision.reason).toBe("face");
    expect(fullModeDecision.regions).toBeUndefined();
    expect(regionModeDecision.reason).toBe("face");
    expect(regionModeDecision.regions).toEqual([faceBox]);
    expect(nsfwRegion.reason).toBe("nsfw");
    expect(nsfwRegion.regions).toEqual([faceBox]);
    expect(nsfwFull.reason).toBe("nsfw");
    expect(nsfwFull.regions).toBeUndefined();
  });

  // Verify NSFW-only video hits without person boxes never full-blur Smart Region videos
  it("never full-blurs Smart Region videos from NSFW-only hits without person boxes", () => {
    const weakRaw: RawPrediction = {
      nsfw: {
        porn: 0.001,
        hentai: 0.96,
        sexy: 0.02,
        neutral: 0.01,
        drawing: 0.009,
      },
      faces: [],
    };
    const strongRaw: RawPrediction = {
      nsfw: {
        porn: 0.78,
        hentai: 0.05,
        sexy: 0.05,
        neutral: 0.1,
        drawing: 0.02,
      },
      faces: [],
    };
    const region = { ...DEFAULT_SETTINGS, blurMode: "region" as const };

    expect(evaluatePrediction(weakRaw, region, "video").shouldBlur).toBe(false);
    expect(evaluatePrediction(strongRaw, region, "video").shouldBlur).toBe(
      false,
    );
    expect(evaluatePrediction(weakRaw, region, "image").shouldBlur).toBe(true);
    const imageStrong = evaluatePrediction(strongRaw, region, "image");
    expect(imageStrong.shouldBlur).toBe(true);
    expect(imageStrong.reason).toBe("nsfw");
    expect(imageStrong.regions).toBeUndefined();
  });
});
