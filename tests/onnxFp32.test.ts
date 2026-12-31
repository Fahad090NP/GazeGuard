// Unit test verifying lossless FP16-to-FP32 ONNX upcasting on the bundled FP16 NSFW model.

import { describe, expect, it } from "bun:test";
import * as ort from "onnxruntime-web/wasm";

import { upcastOnnxFp16ToFp32 } from "../lib/onnxFp32.ts";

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

// Compare FP16 and upcasted FP32 session outputs for one production batch size
async function assertBatchMatches(
  session16: ort.InferenceSession,
  session32: ort.InferenceSession,
  inName: string,
  batch: 1 | 8,
): Promise<void> {
  const dims = [batch, 3, 224, 224] as const;
  const tensor = new ort.Tensor("float32", buildSyntheticInput(dims), dims);
  try {
    const outputs = await Promise.all([
      session16.run({ [inName]: tensor }),
      session32.run({ [inName]: tensor }),
    ]);
    try {
      const [first, second] = outputs;
      const data16 = (Object.values(first)[0]?.data ??
        new Float32Array(0)) as Float32Array;
      const data32 = (Object.values(second)[0]?.data ??
        new Float32Array(0)) as Float32Array;
      expect(data32).toHaveLength(data16.length);
      expect(maxArrayDiff(data16, data32)).toBeLessThan(0.0001);
    } finally {
      const allOutputs = outputs.flatMap((result) => Object.values(result));
      for (const output of allOutputs) output.dispose();
    }
  } finally {
    tensor.dispose();
  }
}

// Wrap GraphProto bytes in a minimal ModelProto field 7 for malformed-input checks
function buildGraph(payload: number[]): Uint8Array {
  return new Uint8Array([7 * 8 + 2, payload.length, ...payload]);
}

// Verify upcasted FP32 NSFW model loads cleanly in WASM and matches original FP16 outputs
describe("upcastOnnxFp16ToFp32", () => {
  it("produces a valid FP32 ONNX model matching FP16 outputs", async () => {
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";
    const fp16Bytes = new Uint8Array(
      await Bun.file("public/models/nsfw_mobilenetv4.onnx").arrayBuffer(),
    );
    const fp32Bytes = upcastOnnxFp16ToFp32(fp16Bytes);
    expect(fp32Bytes.length).toBeGreaterThan(fp16Bytes.length);

    const session16 = await ort.InferenceSession.create(fp16Bytes, {
      executionProviders: ["wasm"],
    });
    const session32 = await ort.InferenceSession.create(fp32Bytes, {
      executionProviders: ["wasm"],
    });
    try {
      const inName = session16.inputNames[0] ?? "input";
      for (const batch of [1, 8] as const) {
        await assertBatchMatches(session16, session32, inName, batch);
      }
    } finally {
      await session16.release();
      await session32.release();
    }
  }, 60_000);

  it("rejects truncated protobuf fields and odd-length FP16 raw_data", () => {
    const truncatedTensor = buildGraph([2 * 8]);
    expect(() => upcastOnnxFp16ToFp32(truncatedTensor)).toThrow("Truncated");

    // GraphProto field 5 initializer with data_type=FLOAT16 and 3-byte raw_data
    const tensor = [2 * 8, 10, 9 * 8 + 2, 3, 1, 2, 3];
    const oddRawTensor = buildGraph([5 * 8 + 2, tensor.length, ...tensor]);
    expect(() => upcastOnnxFp16ToFp32(oddRawTensor)).toThrow("odd-length");
  });
});
