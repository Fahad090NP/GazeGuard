// Unit tests for YOLOv9-Wholebody34-T [1, 38, 8400] decoding, gender scoring, and greedy NMS.

import { describe, expect, it } from "bun:test";

import {
  decodeWholebody34Boxes,
  personsToFaceSummaries,
} from "./personDetector.ts";

const ANCHORS = 8400;

function writeAnchor(
  tensor: Float32Array,
  anchor: number,
  box: { cx: number; cy: number; w: number; h: number },
  scores: {
    body?: number;
    male?: number;
    female?: number;
    head?: number;
    face?: number;
  },
): void {
  tensor.set([box.cx], anchor);
  tensor.set([box.cy], ANCHORS + anchor);
  tensor.set([box.w], 2 * ANCHORS + anchor);
  tensor.set([box.h], 3 * ANCHORS + anchor);
  if (scores.body !== undefined)
    tensor.set([scores.body], 4 * ANCHORS + anchor);
  if (scores.male !== undefined)
    tensor.set([scores.male], 7 * ANCHORS + anchor);
  if (scores.female !== undefined)
    tensor.set([scores.female], 8 * ANCHORS + anchor);
  if (scores.head !== undefined)
    tensor.set([scores.head], 11 * ANCHORS + anchor);
  if (scores.face !== undefined)
    tensor.set([scores.face], 20 * ANCHORS + anchor);
}

const DEFAULT_LAYOUT = {
  offsetX: 0,
  offsetY: 0,
  targetWidth: 640,
  targetHeight: 640,
  minWidth: 0.015,
  minHeight: 0.02,
  scoreThreshold: 0.18,
};

// Verify overlapping anchors suppress duplicates while keeping female vs male scores exact
describe("decodeWholebody34Boxes", () => {
  it("decodes female and male boxes, applies NMS, and maps summaries for girls and women", () => {
    const output = new Float32Array(38 * ANCHORS);
    writeAnchor(
      output,
      10,
      { cx: 160, cy: 240, w: 120, h: 300 },
      { body: 0.85, male: 0.08, female: 0.78 },
    );
    writeAnchor(
      output,
      11,
      { cx: 162, cy: 242, w: 118, h: 298 },
      { body: 0.65, male: 0.1, female: 0.6 },
    );
    writeAnchor(
      output,
      200,
      { cx: 480, cy: 260, w: 100, h: 260 },
      { body: 0.88, male: 0.81, female: 0.06 },
    );

    const decoded = decodeWholebody34Boxes(output, {
      ...DEFAULT_LAYOUT,
      minWidth: 0.03,
      minHeight: 0.04,
      scoreThreshold: 0.25,
    });

    expect(decoded).toHaveLength(2);
    expect(decoded[0]?.gender).toBe("male");
    expect(decoded[1]?.gender).toBe("female");
    expect(decoded[1]?.box.x).toBeCloseTo(100 / 640, 4);
    expect(decoded[1]?.box.y).toBeCloseTo(90 / 640, 4);

    const summaries = personsToFaceSummaries(decoded);
    expect(summaries[1]?.gender).toBe("female");
    expect(summaries[1]?.age).toBe(25);
    expect(summaries[0]?.gender).toBe("male");
  });

  // Verify weak noisy gender signals stay unknown, close-up heads emit unknown, and NMS folds stronger gender
  it("guards weak male scores, adds uncovered heads, and folds stronger overlapping gender", () => {
    const output = new Float32Array(38 * ANCHORS);

    // Weak male bias on strong body must stay unknown rather than high-confidence male
    writeAnchor(
      output,
      5,
      { cx: 120, cy: 300, w: 120, h: 280 },
      { body: 0.72, male: 0.06, female: 0.01 },
    );

    // Uncovered close-up head/face must be emitted as unknown fallback
    writeAnchor(
      output,
      50,
      { cx: 340, cy: 180, w: 140, h: 160 },
      { head: 0.74, face: 0.61 },
    );

    // Overlapping body anchors: slightly lower body score with much stronger female evidence wins gender
    writeAnchor(
      output,
      100,
      { cx: 520, cy: 300, w: 120, h: 280 },
      { body: 0.82, male: 0.1, female: 0.08 },
    );
    writeAnchor(
      output,
      101,
      { cx: 522, cy: 302, w: 118, h: 278 },
      { body: 0.79, male: 0.05, female: 0.56 },
    );

    const decoded = decodeWholebody34Boxes(output, DEFAULT_LAYOUT);
    expect(decoded).toHaveLength(3);
    const weakBody = decoded.find((d) => d.box.x < 0.2);
    const headFallback = decoded.find((d) => d.box.x > 0.3 && d.box.x < 0.6);
    const foldedFemale = decoded.find((d) => d.box.x > 0.65);

    expect(weakBody?.gender).toBe("unknown");
    expect(weakBody?.genderScore).toBe(0);
    expect(headFallback?.gender).toBe("unknown");
    expect(headFallback?.confidence).toBeCloseTo(0.74, 3);
    expect(foldedFemale?.gender).toBe("female");
    expect((foldedFemale?.femaleScore ?? 0) > 0.5).toBe(true);
  });

  // Distinct overlapping people must never overwrite the surviving box's gender
  it("does not fold gender from a larger overlapping person box", () => {
    const output = new Float32Array(38 * ANCHORS);
    writeAnchor(
      output,
      10,
      { cx: 200, cy: 300, w: 140, h: 280 },
      { body: 0.9, male: 0.05, female: 0.75 },
    );

    // Larger overlapping box must be suppressed without overwriting female gender
    writeAnchor(
      output,
      11,
      { cx: 200, cy: 300, w: 170, h: 320 },
      { body: 0.82, male: 0.85, female: 0.05 },
    );

    // Only the smaller female box can survive greedy NMS
    const decoded = decodeWholebody34Boxes(output, DEFAULT_LAYOUT);
    expect(decoded).toHaveLength(1);
    expect(decoded[0]?.gender).toBe("female");
    expect(decoded[0]?.femaleScore).toBeCloseTo(0.75, 3);
  });
});
