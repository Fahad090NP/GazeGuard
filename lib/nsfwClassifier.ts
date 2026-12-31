// Batched MobileNetV4 FP16 ONNX NSFW classifier with WebGPU buckets, LUT normalization, and crop fit.

import * as ort from "onnxruntime-web/jspi";

import { MODEL_INPUT_SIZE, ZERO_NSFW } from "./constants.ts";
import {
  createOrtSession,
  getWebGpuMode,
  padWebGpuBucket,
  registerOrtSessionReset,
  runOrtSession,
} from "./genderClassifier.ts";
import type { NsfwScores } from "./types.ts";

const NSFW_PLANE = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
const NSFW_STRIDE = 3 * NSFW_PLANE;
const LETTERBOX_ASPECT_CEILING = 1.45;
const MAX_NSFW_CROPS = 16;
const MAX_NSFW_BATCH_FP16 = 8;
const MAX_NSFW_BATCH_FP32 = 4;

// Precomputed [0..255] -> [0..1] lookup table removes per-pixel multiplies in hot loops
const BYTE_TO_UNIT = Float32Array.from({ length: 256 }, (_, i) => i / 255);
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
    ctx.imageSmoothingQuality = "medium";
    nsfwCtx = ctx;
  }
  return nsfwCtx;
}

function getNsfwBatchBuffer(bucket: number): Float32Array {
  const capped = Math.min(MAX_NSFW_BATCH_FP16, Math.max(1, bucket));
  const needed = capped * NSFW_STRIDE;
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

registerOrtSessionReset(() => {
  nsfwSessionPromise = undefined;
});

export interface NsfwCropWindow {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
  letterbox?: boolean;
}

// Compute crops covering 100% of any aspect ratio, using 1 fit crop for 4:3 / 4:5 media
export function computeNsfwCropWindows(
  width: number,
  height: number,
): NsfwCropWindow[] {
  const srcW = Math.max(1, width);
  const srcH = Math.max(1, height);
  const short = Math.min(srcW, srcH);
  const long = Math.max(srcW, srcH);
  const aspect = long / short;

  // Letterbox the entire frame up to 1.45 so no near-square edge content is cropped away
  if (aspect <= LETTERBOX_ASPECT_CEILING) {
    return [{ sx: 0, sy: 0, sw: srcW, sh: srcH, letterbox: true }];
  }

  const horizontal = srcW >= srcH;
  const count = Math.min(MAX_NSFW_CROPS, Math.ceil(aspect));
  const along = Math.max(short, long / count);
  const crossOffset = ((horizontal ? srcH : srcW) - short) / 2;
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

// Draw either a square crop or a black-letterboxed fit frame into the shared canvas
function drawCropToSurface(
  ctx: CanvasRenderingContext2D,
  bitmap: ImageBitmap | HTMLCanvasElement,
  crop: NsfwCropWindow,
): void {
  // Neutral gray fills score as suggestive on this classifier, so pad with black
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  if (!crop.letterbox) {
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
    return;
  }
  const scale = MODEL_INPUT_SIZE / Math.max(1, crop.sw, crop.sh);
  const dw = Math.max(1, Math.round(crop.sw * scale));
  const dh = Math.max(1, Math.round(crop.sh * scale));
  const dx = Math.floor((MODEL_INPUT_SIZE - dw) / 2);
  const dy = Math.floor((MODEL_INPUT_SIZE - dh) / 2);
  ctx.drawImage(bitmap, crop.sx, crop.sy, crop.sw, crop.sh, dx, dy, dw, dh);
}

// Copy RGBA pixels into CHW [0..1] floats via precomputed LUT after one length guard
function renderNsfwCropInto(input: {
  ctx: CanvasRenderingContext2D;
  bitmap: ImageBitmap | HTMLCanvasElement;
  crop: NsfwCropWindow;
  target: Float32Array;
  baseOffset: number;
}): void {
  const { ctx, bitmap, crop, target, baseOffset } = input;
  drawCropToSurface(ctx, bitmap, crop);

  const { data } = ctx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  if (data.length < NSFW_PLANE * 4) {
    throw new Error("NSFW crop RGBA readback shorter than expected");
  }
  const gBase = baseOffset + NSFW_PLANE;
  const bBase = gBase + NSFW_PLANE;
  let offset = 0;
  for (let i = 0; i < NSFW_PLANE; i += 1) {
    target[baseOffset + i] = BYTE_TO_UNIT[data[offset + 0] ?? 0] ?? 0;
    target[gBase + i] = BYTE_TO_UNIT[data[offset + 1] ?? 0] ?? 0;
    target[bBase + i] = BYTE_TO_UNIT[data[offset + 2] ?? 0] ?? 0;
    offset += 4;
  }
}

// Softmax raw 5-class logits into normalized NSFW probabilities without subarray allocs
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

// Preserve the strongest evidence per class so no crop's risk is discarded by a weighted sum
export function mergeWorstScores(
  a: NsfwScores | undefined,
  b: NsfwScores,
): NsfwScores {
  if (!a) return b;
  return {
    drawing: Math.max(a.drawing, b.drawing),
    hentai: Math.max(a.hentai, b.hentai),
    neutral: Math.min(a.neutral, b.neutral),
    porn: Math.max(a.porn, b.porn),
    sexy: Math.max(a.sexy, b.sexy),
  };
}

interface PendingCrop {
  bitmap: ImageBitmap | HTMLCanvasElement;
  crop: NsfwCropWindow;
  ownerIndex: number;
}

// Run one chunked, bucket-padded ONNX forward pass capped to avoid FP32 VRAM churn
async function runNsfwCropChunk(
  session: ort.InferenceSession,
  items: readonly PendingCrop[],
  gpuMode: "f16" | "fp32" | "none",
): Promise<NsfwScores[]> {
  if (items.length === 0) return [];
  const ctx = getNsfwSurface();
  const buckets = gpuMode === "fp32" ? [1, 2, 4] : [1, 2, 4, 8];
  const bucket =
    gpuMode === "none" ? items.length : padWebGpuBucket(items.length, buckets);
  const chw = getNsfwBatchBuffer(bucket);
  for (const [idx, item] of items.entries()) {
    renderNsfwCropInto({
      ctx,
      bitmap: item.bitmap,
      crop: item.crop,
      target: chw,
      baseOffset: idx * NSFW_STRIDE,
    });
  }
  if (bucket > items.length) {
    chw.fill(0, items.length * NSFW_STRIDE);
  }

  const inputName = session.inputNames[0] ?? "input";
  const tensor = new ort.Tensor("float32", chw, [
    bucket,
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

// Classify multiple bitmaps and all their crops in bounded, bucketed forward passes
export async function classifyNsfwBatchOnnx(
  bitmaps: readonly (ImageBitmap | HTMLCanvasElement)[],
): Promise<NsfwScores[]> {
  if (bitmaps.length === 0) return [];
  const [session, gpuMode] = await Promise.all([
    getNsfwSession(),
    getWebGpuMode(),
  ]);
  const maxBatch =
    gpuMode === "fp32" ? MAX_NSFW_BATCH_FP32 : MAX_NSFW_BATCH_FP16;
  const crops: PendingCrop[] = [];
  for (const [ownerIndex, bitmap] of bitmaps.entries()) {
    for (const crop of computeNsfwCropWindows(bitmap.width, bitmap.height)) {
      crops.push({ bitmap, crop, ownerIndex });
    }
  }

  const scores: NsfwScores[] = [];
  for (let start = 0; start < crops.length; start += maxBatch) {
    const chunk = crops.slice(start, start + maxBatch);
    scores.push(...(await runNsfwCropChunk(session, chunk, gpuMode)));
  }

  const worstByOwner = Array.from<NsfwScores | undefined>({
    length: bitmaps.length,
  });
  for (const [idx, item] of crops.entries()) {
    const score = scores.at(idx);
    if (!score) continue;
    worstByOwner.splice(
      item.ownerIndex,
      1,
      mergeWorstScores(worstByOwner.at(item.ownerIndex), score),
    );
  }
  return worstByOwner.map((entry = ZERO_NSFW) => entry);
}

// Classify one bitmap across all coverage crops without skipping side margins on video
export async function classifyNsfwOnnx(
  bitmap: ImageBitmap | HTMLCanvasElement,
): Promise<NsfwScores> {
  const results = await classifyNsfwBatchOnnx([bitmap]);
  return results.at(0) ?? ZERO_NSFW;
}
