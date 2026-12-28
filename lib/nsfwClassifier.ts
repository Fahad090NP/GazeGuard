// MobileNetV4 ONNX NSFW classifier using the shared WebGPU/WASM ORT runtime.

import * as ort from "onnxruntime-web/webgpu";

import { MODEL_INPUT_SIZE } from "./constants.ts";
import { createOrtSession, runOrtSession } from "./genderClassifier.ts";
import type { NsfwScores } from "./types.ts";

const NSFW_PLANE = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
const NSFW_INV_255 = 1 / 255;
const nsfwChwBuffer = new Float32Array(3 * NSFW_PLANE);

let nsfwSessionPromise: Promise<ort.InferenceSession> | undefined;
let nsfwCanvas: HTMLCanvasElement | undefined;
let nsfwCtx: CanvasRenderingContext2D | undefined;

function getNsfwSurface(): CanvasRenderingContext2D {
  if (!nsfwCanvas || !nsfwCtx) {
    nsfwCanvas = document.createElement("canvas");
    nsfwCanvas.width = MODEL_INPUT_SIZE;
    nsfwCanvas.height = MODEL_INPUT_SIZE;
    const ctx = nsfwCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for NSFW classifier");
    }
    nsfwCtx = ctx;
  }
  return nsfwCtx;
}

// Lazily load and cache the local MobileNetV4 NSFW ONNX session
export function getNsfwSession(): Promise<ort.InferenceSession> {
  nsfwSessionPromise ??= createOrtSession(
    "/models/nsfw_mobilenetv4.onnx",
  ).catch((error: unknown) => {
    nsfwSessionPromise = undefined;
    throw error;
  });
  return nsfwSessionPromise;
}

// Center-crop to match timm preprocessing and avoid neutral gray letterbox bars
function drawCenterCropped(
  ctx: CanvasRenderingContext2D,
  bitmap: ImageBitmap | HTMLCanvasElement,
): void {
  const srcW = Math.max(1, bitmap.width);
  const srcH = Math.max(1, bitmap.height);
  const side = Math.min(srcW, srcH);
  const sx = (srcW - side) / 2;
  const sy = (srcH - side) / 2;
  ctx.drawImage(
    bitmap,
    sx,
    sy,
    side,
    side,
    0,
    0,
    MODEL_INPUT_SIZE,
    MODEL_INPUT_SIZE,
  );
}

// Build a [3, 224, 224] RGB tensor in [0, 1] because the ONNX graph embeds ImageNet normalization
function buildNsfwTensor(bitmap: ImageBitmap | HTMLCanvasElement): ort.Tensor {
  const ctx = getNsfwSurface();
  drawCenterCropped(ctx, bitmap);

  const { data } = ctx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  const chw = nsfwChwBuffer;

  let offset = 0;
  for (let i = 0; i < NSFW_PLANE; i += 1) {
    chw[i + 0] = (data[offset + 0] ?? 0) * NSFW_INV_255;
    chw[NSFW_PLANE + i] = (data[offset + 1] ?? 0) * NSFW_INV_255;
    chw[NSFW_PLANE * 2 + i] = (data[offset + 2] ?? 0) * NSFW_INV_255;
    offset += 4;
  }

  return new ort.Tensor("float32", chw, [
    3,
    MODEL_INPUT_SIZE,
    MODEL_INPUT_SIZE,
  ]);
}

function softmaxNsfwLogits(logits: Float32Array): NsfwScores {
  const l0 = logits.at(0) ?? 0;
  const l1 = logits.at(1) ?? 0;
  const l2 = logits.at(2) ?? 0;
  const l3 = logits.at(3) ?? 0;
  const l4 = logits.at(4) ?? 0;
  const maxLogit = Math.max(l0, l1, l2, l3, l4);

  // Exponentiate relative to max logit for numerical stability
  const e0 = Math.exp(l0 - maxLogit);
  const e1 = Math.exp(l1 - maxLogit);
  const e2 = Math.exp(l2 - maxLogit);
  const e3 = Math.exp(l3 - maxLogit);
  const e4 = Math.exp(l4 - maxLogit);
  const safeSum = Math.max(e0 + e1 + e2 + e3 + e4, 1e-9);

  return {
    drawing: e0 / safeSum,
    hentai: e1 / safeSum,
    neutral: e2 / safeSum,
    porn: e3 / safeSum,
    sexy: e4 / safeSum,
  };
}

// Classify a single bitmap into 5 NSFW categories while disposing temporary tensors
export async function classifyNsfwOnnx(
  bitmap: ImageBitmap | HTMLCanvasElement,
): Promise<NsfwScores> {
  const session = await getNsfwSession();
  const inputName = session.inputNames[0] ?? "input";
  const tensor = buildNsfwTensor(bitmap);
  let outputTensor: ort.Tensor | undefined;

  try {
    const outputs = await runOrtSession(session, { [inputName]: tensor });
    outputTensor = Object.values(outputs)[0];
    if (!outputTensor) {
      throw new Error("NSFW ONNX session returned no output tensor");
    }
    return softmaxNsfwLogits(outputTensor.data as Float32Array);
  } finally {
    outputTensor?.dispose();
    tensor.dispose();
  }
}
