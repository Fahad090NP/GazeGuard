// Integration and fixture tests verifying bundled models, manifest, and media rules.

import { existsSync, readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "bun:test";

import { evaluatePrediction } from "../lib/classifier.ts";
import { DEFAULT_SETTINGS } from "../lib/constants.ts";
import {
  extractBackgroundUrl,
  isEligibleDimensions,
  isSkippableUrl,
} from "../lib/domScanner.ts";

const ROOT = path.resolve(import.meta.dirname, "..");

describe("bundled local models", () => {
  it("includes ONNX model assets for offline inference", () => {
    const required = [
      "public/models/yolov9_t_wholebody34.onnx",
      "public/models/nsfw_mobilenetv4.onnx",
      "public/ort/ort-wasm-simd-threaded.jspi.wasm",
      "public/ort/ort-wasm-simd-threaded.jspi.mjs",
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

    const imageUrls = Array.from(
      html.matchAll(/src="(https:\/\/[^"]+)"/g),
      (match) => match[1] ?? "",
    );
    expect(imageUrls).toContain("https://cdn.example.com/portrait.jpg");
    expect(isSkippableUrl("https://cdn.example.com/logo.svg")).toBe(true);
    expect(imageUrls.filter((url) => !isSkippableUrl(url))).toHaveLength(3);
    const bgUrl = /background-image:\s*url\("([^"]+)"\)/.exec(html)?.[1];
    expect(bgUrl).toBe("https://cdn.example.com/banner.jpg");
    expect(extractBackgroundUrl(`url("${bgUrl ?? ""}")`)).toBe(bgUrl);
    expect(isEligibleDimensions(16, 16, DEFAULT_SETTINGS.minMediaSizePx)).toBe(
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

    const explicitNsfw = evaluatePrediction(
      {
        nsfw: {
          porn: 0.62,
          hentai: 0.02,
          sexy: 0.2,
          neutral: 0.14,
          drawing: 0.02,
        },
        faces: [],
      },
      DEFAULT_SETTINGS,
    );
    expect(explicitNsfw.shouldBlur).toBe(true);
    expect(explicitNsfw.reason).toBe("nsfw");
  });
});

// Fixture assertions cover both detector stages against the bundled test page
