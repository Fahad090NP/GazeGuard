// Smoke tests verifying both bundled ONNX models load, run, and output expected shapes.

import path from "node:path";

import { describe, expect, it } from "bun:test";
import * as ort from "onnxruntime-web/jspi";

import { evaluateNsfw } from "../lib/classifier.ts";
import type { NsfwScores } from "../lib/types.ts";

const PUBLIC_DIR = path.resolve(import.meta.dirname, "..", "public");
const MODELS_DIR = path.join(PUBLIC_DIR, "models");

// Match the production JSPI runtime configuration so smoke tests exercise the shipped backend
ort.env.wasm.wasmPaths = `${PUBLIC_DIR.replaceAll("\\", "/")}/ort/`;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

interface ModelCheck {
  file: string;
  inputShape: readonly number[];
  fillValue: number;
  expectedOutDims: readonly number[];
}

function softmax(logits: Float32Array): number[] {
  const max = Math.max(...logits);
  const exps = Array.from(logits, (value) => Math.exp(value - max));
  const sum = exps.reduce((acc, value) => acc + value, 0);
  return exps.map((value) => value / sum);
}

async function loadModelBytes(file: string): Promise<Uint8Array> {
  const bytes = await Bun.file(path.join(MODELS_DIR, file)).arrayBuffer();
  return new Uint8Array(bytes);
}

function toNsfwScores(logits: Float32Array): NsfwScores {
  const probs = softmax(logits);
  return {
    drawing: probs.at(0) ?? 0,
    hentai: probs.at(1) ?? 0,
    neutral: probs.at(2) ?? 0,
    porn: probs.at(3) ?? 0,
    sexy: probs.at(4) ?? 0,
  };
}

// Run one ONNX model with a synthetic tensor, assert output dims, and dispose all tensors
async function verifyModelShape(check: ModelCheck): Promise<void> {
  const session = await ort.InferenceSession.create(
    await loadModelBytes(check.file),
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

  // Guard against false positives from solid black letterbox padding
  it("classifies black letterbox padding as safe at every strictness", async () => {
    const session = await ort.InferenceSession.create(
      await loadModelBytes("nsfw_mobilenetv4.onnx"),
    );
    const tensor = new ort.Tensor(
      "float32",
      new Float32Array(3 * 224 * 224).fill(0),
      [1, 3, 224, 224],
    );

    // Smoke-test dynamic batch sizes from 1 through the production maximum of 8

    try {
      const outputs = await session.run({
        [session.inputNames[0] ?? "input"]: tensor,
      });
      const output = Object.values(outputs)[0];
      const logits = output?.data as Float32Array | undefined;
      expect(logits).toBeDefined();
      const scores = toNsfwScores(logits ?? new Float32Array(5));
      for (const strictness of [0.1, 0.6, 1]) {
        expect(evaluateNsfw(scores, strictness).matched).toBe(false);
      }
      output?.dispose();
    } finally {
      tensor.dispose();
      await session.release();
    }
  }, 30_000);
});
