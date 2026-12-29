// Smoke tests verifying both bundled ONNX models load, run, and output expected shapes.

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
async function verifyModelShape(check: ModelCheck): Promise<void> {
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
  } finally {
    inputTensor.dispose();
    await session.release();
  }
}

describe("bundled ONNX model inference smoke", () => {
  it("runs NSFW MobileNetV4 and MIT YOLOv9-Wholebody34-T cleanly", async () => {
    await verifyModelShape({
      file: "nsfw_mobilenetv4.onnx",
      inputShape: [4, 3, 224, 224],
      fillValue: 0.5,
      expectedOutDims: [4, 5],
    });
    await verifyModelShape({
      file: "yolov9_t_wholebody34.onnx",
      inputShape: [1, 3, 640, 640],
      fillValue: 0,
      expectedOutDims: [1, 38, 8400],
    });
  }, 30_000);
});
