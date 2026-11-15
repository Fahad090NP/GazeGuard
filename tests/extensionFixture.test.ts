// Integration and fixture tests verifying bundled models, manifest, and media rules.

import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";

import { evaluatePrediction } from "../lib/classifier.ts";
import { DEFAULT_SETTINGS } from "../lib/constants.ts";
import {
  extractBackgroundUrl,
  isEligibleDimensions,
  isSkippableUrl,
} from "../lib/domScanner.ts";

const ROOT = path.resolve(import.meta.dirname, "..");

describe("bundled local models", () => {
  it("includes Human and NSFWJS model assets for offline inference", () => {
    const required = [
      "public/models/human/blazeface.json",
      "public/models/human/blazeface.bin",
      "public/models/human/faceres.json",
      "public/models/human/faceres.bin",
      "public/models/genderage.onnx",
      "public/models/det_500m.onnx",
      "public/models/yolov8n.onnx",
      "public/ort/ort-wasm-simd-threaded.wasm",
      "public/models/nsfwjs/model.json",
      "public/models/nsfwjs/group1-shard1of5.bin",
    ];

    for (const relPath of required) {
      expect(existsSync(path.join(ROOT, relPath))).toBe(true);
    }
  });
});

// Verify fixture HTML media filtering and classification policy
describe("mediaFixture integration", () => {
  it("filters decorative SVG/icon URLs while keeping real media URLs", () => {
    const html = readFileSync(
      path.join(ROOT, "tests", "fixtures", "mediaFixture.html"),
      "utf8",
    );

    expect(html).toContain("portrait.jpg");
    expect(isSkippableUrl("https://cdn.example.com/logo.svg")).toBe(true);
    expect(isSkippableUrl("https://cdn.example.com/portrait.jpg")).toBe(false);
    expect(
      extractBackgroundUrl('url("https://cdn.example.com/banner.jpg")'),
    ).toBe("https://cdn.example.com/banner.jpg");
    expect(isEligibleDimensions(24, 24, DEFAULT_SETTINGS.minMediaSizePx)).toBe(
      false,
    );
    expect(
      isEligibleDimensions(320, 240, DEFAULT_SETTINGS.minMediaSizePx),
    ).toBe(true);
  });

  it("evaluates fixture portrait and NSFW scenarios accurately", () => {
    const femalePortrait = evaluatePrediction(
      {
        nsfw: {
          porn: 0.01,
          hentai: 0.01,
          sexy: 0.05,
          neutral: 0.9,
          drawing: 0.03,
        },
        faces: [
          {
            confidence: 0.88,
            gender: "female",
            genderScore: 0.91,
            age: 27,
            boxAreaRatio: 0.22,
          },
        ],
      },
      DEFAULT_SETTINGS,
    );

    // Confirm balanced policy blurs adult female portrait fixture
    expect(femalePortrait.shouldBlur).toBe(true);
    expect(femalePortrait.reason).toBe("face");
  });
});
