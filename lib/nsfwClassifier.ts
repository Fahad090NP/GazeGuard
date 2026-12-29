// Batched MobileNetV4 FP16 ONNX NSFW classifier with aspect-aware multi-crop coverage.

import * as ort from "onnxruntime-web/webgpu";

import { MODEL_INPUT_SIZE, ZERO_NSFW } from "./constants.ts";
import { createOrtSession, runOrtSession } from "./genderClassifier.ts";
import type { NsfwScores } from "./types.ts";

const NSFW_PLANE = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
const NSFW_STRIDE = 3 * NSFW_PLANE;
const NSFW_INV_255 = 1 / 255;
const MULTI_CROP_ASPECT_THRESHOLD = 1.25;
const MAX_NSFW_CROPS = 16;
let nsfwBatchBuffer = new Float32Array(4 * NSFW_STRIDE);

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
    ctx.imageSmoothingQuality = "high";
    nsfwCtx = ctx;
  }
  return nsfwCtx;
}

function getNsfwBatchBuffer(count: number): Float32Array {
  const needed = count * NSFW_STRIDE;
  if (nsfwBatchBuffer.length < needed) {
    nsfwBatchBuffer = new Float32Array(needed);
  }
  return nsfwBatchBuffer.subarray(0, needed);
}

// Lazily load and cache the local FP16 dynamic-batch MobileNetV4 NSFW ONNX session
export function getNsfwSession(): Promise<ort.InferenceSession> {
  nsfwSessionPromise ??= createOrtSession(
    "/models/nsfw_mobilenetv4.onnx",
  ).catch((error: unknown) => {
    nsfwSessionPromise = undefined;
    throw error;
  });
  return nsfwSessionPromise;
}

export interface NsfwCropWindow {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

// Compute overlapping crops covering 100% of any aspect ratio; see docs/inference.md#nsfw-crops
export function computeNsfwCropWindows(
  width: number,
  height: number,
): NsfwCropWindow[] {
  const srcW = Math.max(1, width);
  const srcH = Math.max(1, height);
  const short = Math.min(srcW, srcH);
  const long = Math.max(srcW, srcH);
  const aspect = long / short;

  if (aspect <= MULTI_CROP_ASPECT_THRESHOLD) {
    return [
      { sx: (srcW - short) / 2, sy: (srcH - short) / 2, sw: short, sh: short },
    ];
  }

  const horizontal = srcW >= srcH;
  const count = Math.min(MAX_NSFW_CROPS, Math.ceil(aspect));
  const along = Math.max(short, long / count);
  const crossOffset = horizontal ? (srcH - short) / 2 : (srcW - short) / 2;
  const step = (long - along) / (count - 1);
  const windows: NsfwCropWindow[] = [];

  for (let i = 0; i < count; i += 1) {
    const offset = i * step;
    windows.push(
      horizontal
        ? { sx: offset, sy: crossOffset, sw: along, sh: short }
        : { sx: crossOffset, sy: offset, sw: short, sh: along },
    );
  }
  return windows;
}

// Fill neutral gray before each crop so transparent PNG/WebP alpha never turns black or bleeds
function renderNsfwCropInto(input: {
  ctx: CanvasRenderingContext2D;
  bitmap: ImageBitmap | HTMLCanvasElement;
  crop: NsfwCropWindow;
  target: Float32Array;
  baseOffset: number;
}): void {
  const { ctx, bitmap, crop, target, baseOffset } = input;
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  ctx.drawImage(
    bitmap,
    crop.sx,
    crop.sy,
    crop.sw,
    crop.sh,
    0,
    0,
    MODEL_INPUT_SIZE,
    MODEL_INPUT_SIZE,
  );

  // Convert RGBA canvas bytes into CHW [0..1] floats expected by the ONNX graph
  const { data } = ctx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  let offset = 0;
  for (let i = 0; i < NSFW_PLANE; i += 1) {
    target[baseOffset + i] = (data[offset + 0] ?? 0) * NSFW_INV_255;
    target[baseOffset + NSFW_PLANE + i] =
      (data[offset + 1] ?? 0) * NSFW_INV_255;
    target[baseOffset + NSFW_PLANE * 2 + i] =
      (data[offset + 2] ?? 0) * NSFW_INV_255;
    offset += 4;
  }
}

function softmaxNsfwLogits(logits: Float32Array, base: number): NsfwScores {
  const l0 = logits.at(base + 0) ?? 0;
  const l1 = logits.at(base + 1) ?? 0;
  const l2 = logits.at(base + 2) ?? 0;
  const l3 = logits.at(base + 3) ?? 0;
  const l4 = logits.at(base + 4) ?? 0;
  const maxLogit = Math.max(l0, l1, l2, l3, l4);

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

function nsfwRiskScore(scores: NsfwScores): number {
  return scores.porn * 1.4 + scores.hentai * 1.4 + scores.sexy;
}

interface PendingCrop {
  bitmap: ImageBitmap | HTMLCanvasElement;
  crop: NsfwCropWindow;
  ownerIndex: number;
}

// Run one batched ONNX forward pass over all supplied image crops simultaneously
async function runNsfwCropBatch(
  session: ort.InferenceSession,
  items: readonly PendingCrop[],
): Promise<NsfwScores[]> {
  if (items.length === 0) return [];
  const ctx = getNsfwSurface();
  const chw = getNsfwBatchBuffer(items.length);
  for (const [idx, item] of items.entries()) {
    renderNsfwCropInto({
      ctx,
      bitmap: item.bitmap,
      crop: item.crop,
      target: chw,
      baseOffset: idx * NSFW_STRIDE,
    });
  }

  const inputName = session.inputNames[0] ?? "input";
  const tensor = new ort.Tensor("float32", chw, [
    items.length,
    3,
    MODEL_INPUT_SIZE,
    MODEL_INPUT_SIZE,
  ]);
  let outputTensor: ort.Tensor | undefined;

  try {
    const outputs = await runOrtSession(session, { [inputName]: tensor });
    outputTensor = Object.values(outputs)[0];
    if (!outputTensor) {
      throw new Error("NSFW ONNX session returned no output tensor");
    }
    const logits = outputTensor.data as Float32Array;
    return items.map((_, idx) => softmaxNsfwLogits(logits, idx * 5));
  } finally {
    outputTensor?.dispose();
    tensor.dispose();
  }
}

// Classify multiple bitmaps and all their aspect-covering crops in batched forward passes
export async function classifyNsfwBatchOnnx(
  bitmaps: readonly (ImageBitmap | HTMLCanvasElement)[],
): Promise<NsfwScores[]> {
  if (bitmaps.length === 0) return [];
  const session = await getNsfwSession();
  const crops: PendingCrop[] = [];
  for (const [ownerIndex, bitmap] of bitmaps.entries()) {
    for (const crop of computeNsfwCropWindows(bitmap.width, bitmap.height)) {
      crops.push({ bitmap, crop, ownerIndex });
    }
  }

  const scores = await runNsfwCropBatch(session, crops);
  const worstByOwner = Array.from<NsfwScores | undefined>({
    length: bitmaps.length,
  });
  for (const [idx, item] of crops.entries()) {
    const score = scores.at(idx);
    if (!score) continue;
    const prev = worstByOwner.at(item.ownerIndex);
    if (!prev || nsfwRiskScore(score) > nsfwRiskScore(prev)) {
      worstByOwner.splice(item.ownerIndex, 1, score);
    }
  }
  return worstByOwner.map((entry) => entry ?? ZERO_NSFW);
}

// Classify a single bitmap using one batched forward pass across all its aspect-covering crops
export async function classifyNsfwOnnx(
  bitmap: ImageBitmap | HTMLCanvasElement,
): Promise<NsfwScores> {
  const results = await classifyNsfwBatchOnnx([bitmap]);
  return results.at(0) ?? ZERO_NSFW;
}
