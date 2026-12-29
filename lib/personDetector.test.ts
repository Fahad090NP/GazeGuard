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
  scores: { body: number; male: number; female: number },
): void {
  tensor.set([box.cx], anchor);
  tensor.set([box.cy], ANCHORS + anchor);
  tensor.set([box.w], 2 * ANCHORS + anchor);
  tensor.set([box.h], 3 * ANCHORS + anchor);
  tensor.set([scores.body], 4 * ANCHORS + anchor);
  tensor.set([scores.male], 7 * ANCHORS + anchor);
  tensor.set([scores.female], 8 * ANCHORS + anchor);
}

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
      offsetX: 0,
      offsetY: 0,
      targetWidth: 640,
      targetHeight: 640,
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
});
