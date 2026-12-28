// Unit tests for person-face box matching, body expansion, unions, and queue error isolation.

import { describe, expect, it } from "bun:test";

import {
  expandFaceToBodyBox,
  findMatchingPersonIndex,
  serializeInference,
  unionBoxes,
} from "./inferenceEngine.ts";
import type { PersonDetection } from "./personDetector.ts";

describe("findMatchingPersonIndex", () => {
  it("prefers smallest upper-body match and falls back to full-box containment", () => {
    const persons: PersonDetection[] = [
      {
        confidence: 0.9,
        box: { x: 0.05, y: 0.05, width: 0.9, height: 0.9 },
      },
      {
        confidence: 0.85,
        box: { x: 0.2, y: 0.1, width: 0.25, height: 0.6 },
      },
    ];

    // Upper-body match picks the tighter foreground person (index 1) over the group box (index 0)
    expect(
      findMatchingPersonIndex(
        { x: 0.28, y: 0.15, width: 0.08, height: 0.1 },
        persons,
      ),
    ).toBe(1);

    // Seated or close-up face positioned in lower half of box still matches via full-box fallback
    const seated: PersonDetection[] = [
      { confidence: 0.88, box: { x: 0.3, y: 0.2, width: 0.3, height: 0.4 } },
    ];
    expect(
      findMatchingPersonIndex(
        { x: 0.4, y: 0.48, width: 0.08, height: 0.08 },
        seated,
      ),
    ).toBe(0);
    expect(
      findMatchingPersonIndex(
        { x: 0.02, y: 0.02, width: 0.05, height: 0.05 },
        seated,
      ),
    ).toBe(-1);
  });
});

// Verify body expansion and box union preserve hair/head clearance within [0, 1]
describe("expandFaceToBodyBox and unionBoxes", () => {
  it("expands unmatched faces downward and merges overlapping head/body regions", () => {
    const body = expandFaceToBodyBox({
      x: 0.4,
      y: 0.1,
      width: 0.1,
      height: 0.1,
    });
    expect(body.x).toBeGreaterThanOrEqual(0);
    expect(body.y).toBeLessThan(0.1);
    expect(body.y + body.height).toBeGreaterThan(0.6);

    const merged = unionBoxes(
      { x: 0.2, y: 0.2, width: 0.3, height: 0.5 },
      { x: 0.25, y: 0.12, width: 0.15, height: 0.15 },
    );
    expect(merged.x).toBeCloseTo(0.2, 6);
    expect(merged.y).toBeCloseTo(0.12, 6);
    expect(merged.width).toBeCloseTo(0.3, 6);
    expect(merged.height).toBeCloseTo(0.58, 6);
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

    expect(await failed).toBe("boom");
    expect(await succeeded).toBe("ok");
  });
});
