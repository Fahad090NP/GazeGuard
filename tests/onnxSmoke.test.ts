// Smoke tests verifying all five bundled ONNX models load, run, and output expected shapes.

import path from "node:path";

import { describe, expect, it } from "bun:test";
import * as ort from "onnxruntime-web";

const MODELS_DIR = path.resolve(import.meta.dirname, "..", "public", "models");

interface ModelCheck {
  file: string;
  inputShape: readonly number[];
  fillValue: number;
  expectedOutDims: readonly number[];
}

// Run one ONNX model with a synthetic tensor, assert output dims, and dispose all tensors
async function verifyModelShape(check: ModelCheck): Promise<number> {
  const session = await ort.InferenceSession.create(
    path.join(MODELS_DIR, check.file),
  );
  const total = check.inputShape.reduce((acc, dim) => acc * dim, 1);
  const inputTensor = new ort.Tensor(
    "float32",
    new Float32Array(total).fill(check.fillValue),
    check.inputShape,
  );
  const inputName = session.inputNames[0] ?? "input";

  try {
    const outputs = await session.run({ [inputName]: inputTensor });
    const firstOut = Object.values(outputs)[0];
    expect(firstOut?.dims).toEqual(check.expectedOutDims);
    for (const tensor of Object.values(outputs)) {
      tensor.dispose();
    }
    return session.outputNames.length;
  } finally {
    inputTensor.dispose();
    await session.release();
  }
}

describe("bundled ONNX model inference smoke", () => {
  it("runs NSFW MobileNetV4, SCRFD, GenderAge, Head MobileNetV4, and YOLOv10n cleanly", async () => {
    // Verify single-image NSFW [3,224,224] -> [1,5] and SCRFD 640x640 -> 9 outputs
    await verifyModelShape({
      file: "nsfw_mobilenetv4.onnx",
      inputShape: [3, 224, 224],
      fillValue: 0.5,
      expectedOutDims: [1, 5],
    });
    const scrfdOutputs = await verifyModelShape({
      file: "det_500m.onnx",
      inputShape: [1, 3, 640, 640],
      fillValue: 0,
      expectedOutDims: [12_800, 1],
    });
    expect(scrfdOutputs).toBe(9);

    // Verify batched genderage [2,3,96,96], batched head MobileNetV4 [2,3,224,224], and YOLOv10n
    await verifyModelShape({
      file: "genderage.onnx",
      inputShape: [2, 3, 96, 96],
      fillValue: 128,
      expectedOutDims: [2, 3],
    });
    await verifyModelShape({
      file: "gender_head.onnx",
      inputShape: [2, 3, 224, 224],
      fillValue: 0,
      expectedOutDims: [2, 2],
    });
    await verifyModelShape({
      file: "yolov10n.onnx",
      inputShape: [1, 3, 640, 640],
      fillValue: 0,
      expectedOutDims: [1, 300, 6],
    });
  }, 30_000);
});
