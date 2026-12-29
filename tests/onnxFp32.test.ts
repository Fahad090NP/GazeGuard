// Unit test verifying lossless FP16-to-FP32 ONNX upcasting across all five bundled models.

import { describe, expect, it } from "bun:test";
import * as ort from "onnxruntime-web/wasm";

import { upcastOnnxFp16ToFp32 } from "../lib/onnxFp32.ts";

const MODEL_CASES = [
  { file: "public/models/genderage.onnx", shape: [1, 3, 96, 96] },
  { file: "public/models/gender_head.onnx", shape: [1, 3, 224, 224] },
  { file: "public/models/nsfw_mobilenetv4.onnx", shape: [1, 3, 224, 224] },
  { file: "public/models/det_500m.onnx", shape: [1, 3, 320, 320] },
  { file: "public/models/yolov10n.onnx", shape: [1, 3, 640, 640] },
] as const;

function buildSyntheticInput(dims: readonly number[]): Float32Array {
  const elemCount = dims.reduce((a, b) => a * b, 1);
  const data = new Float32Array(elemCount);
  for (let i = 0; i < elemCount; i += 1) {
    data.set([((i * 37) % 255) / 255], i);
  }
  return data;
}

function maxArrayDiff(a: Float32Array, b: Float32Array): number {
  let maxDiff = 0;
  for (const [idx, val] of a.entries()) {
    const diff = Math.abs((b.at(idx) ?? 0) - val);
    if (diff > maxDiff) maxDiff = diff;
  }
  return maxDiff;
}

function maxYoloScoreDiff(a: Float32Array, b: Float32Array): number {
  let maxScoreDiff = 0;
  for (let r = 0; r < 300; r += 1) {
    const diff = Math.abs((b.at(r * 6 + 4) ?? 0) - (a.at(r * 6 + 4) ?? 0));
    if (diff > maxScoreDiff) maxScoreDiff = diff;
  }
  return maxScoreDiff;
}

// Verify each upcasted FP32 model loads cleanly in WASM and matches original FP16 outputs
async function verifyModelPair(
  filePath: string,
  dims: readonly number[],
): Promise<void> {
  const fp16Bytes = new Uint8Array(await Bun.file(filePath).arrayBuffer());
  const fp32Bytes = upcastOnnxFp16ToFp32(fp16Bytes);
  expect(fp32Bytes.length).toBeGreaterThan(fp16Bytes.length);

  const session16 = await ort.InferenceSession.create(fp16Bytes, {
    executionProviders: ["wasm"],
  });
  const session32 = await ort.InferenceSession.create(fp32Bytes, {
    executionProviders: ["wasm"],
  });
  const tensor = new ort.Tensor("float32", buildSyntheticInput(dims), dims);
  const inName = session16.inputNames[0] ?? "input";
  const out16 = await session16.run({ [inName]: tensor });
  const out32 = await session32.run({ [inName]: tensor });
  const data16 = (Object.values(out16)[0]?.data ??
    new Float32Array(0)) as Float32Array;
  const data32 = (Object.values(out32)[0]?.data ??
    new Float32Array(0)) as Float32Array;
  expect(data32).toHaveLength(data16.length);

  // YOLOv10n TopK sorts 300 boxes; compare confidence scores instead of swapped near-tie noise rows
  if (filePath.endsWith("yolov10n.onnx")) {
    expect(maxYoloScoreDiff(data16, data32)).toBeLessThan(0.01);
  } else {
    expect(maxArrayDiff(data16, data32)).toBeLessThan(0.05);
  }
  await session16.release();
  await session32.release();
}

describe("upcastOnnxFp16ToFp32", () => {
  it("produces valid FP32 ONNX models matching FP16 outputs", async () => {
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";
    for (const modelCase of MODEL_CASES) {
      await verifyModelPair(modelCase.file, modelCase.shape);
    }
  }, 60_000);
});
