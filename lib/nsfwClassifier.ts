// MobileNetV4 ONNX NSFW classifier with aspect-aware multi-crop coverage on wide/tall media.

import * as ort from "onnxruntime-web/webgpu";

import { evaluateNsfw } from "./classifier.ts";
import { MODEL_INPUT_SIZE, ZERO_NSFW } from "./constants.ts";
import { createOrtSession, runOrtSession } from "./genderClassifier.ts";
import type { NsfwScores } from "./types.ts";

const NSFW_PLANE = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
const NSFW_INV_255 = 1 / 255;
const MULTI_CROP_ASPECT_THRESHOLD = 1.25;
const MAX_NSFW_CROPS = 16;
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
    ctx.imageSmoothingQuality = "high";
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

  // Extreme panoramas compress along the long axis so every pixel stays classified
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

// Build a [3, 224, 224] RGB tensor in [0, 1] because the ONNX graph embeds ImageNet normalization
function buildNsfwCropTensor(
  bitmap: ImageBitmap | HTMLCanvasElement,
  crop: NsfwCropWindow,
): ort.Tensor {
  const ctx = getNsfwSurface();

  // Fill neutral gray so transparent PNG/WebP alpha never turns solid black or leaks previous crops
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

function nsfwRiskScore(scores: NsfwScores): number {
  return scores.porn * 1.4 + scores.hentai * 1.4 + scores.sexy;
}

async function runSingleNsfwCrop(
  session: ort.InferenceSession,
  bitmap: ImageBitmap | HTMLCanvasElement,
  crop: NsfwCropWindow,
): Promise<NsfwScores> {
  const inputName = session.inputNames[0] ?? "input";
  const tensor = buildNsfwCropTensor(bitmap, crop);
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

// Classify a bitmap using worst-case risk across aspect-covering crops so outer thirds never leak
export async function classifyNsfwOnnx(
  bitmap: ImageBitmap | HTMLCanvasElement,
  strictness?: number,
): Promise<NsfwScores> {
  const session = await getNsfwSession();
  const crops = computeNsfwCropWindows(bitmap.width, bitmap.height);
  let worst: NsfwScores | undefined;

  for (const crop of crops) {
    const scores = await runSingleNsfwCrop(session, bitmap, crop);
    if (!worst || nsfwRiskScore(scores) > nsfwRiskScore(worst)) {
      worst = scores;
    }

    // Early-exit remaining crops once active policy or high explicit confidence already triggers
    const policyHit =
      strictness !== undefined && evaluateNsfw(scores, strictness).matched;
    if (policyHit || scores.porn + scores.hentai >= 0.45) break;
  }

  return worst ?? ZERO_NSFW;
}
