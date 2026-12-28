// MobileNetV4 FP32 ONNX classifier for batched FairFace head and upper-body gender detection.

import * as ort from "onnxruntime-web/webgpu";

import {
  computeSafeEyeRollAngle,
  createOrtSession,
  hasWebGpu,
  runOrtSession,
} from "./genderClassifier.ts";
import type { NormalizedBox } from "./types.ts";

const HEAD_INPUT_SIZE = 224;
const HEAD_PLANE = HEAD_INPUT_SIZE * HEAD_INPUT_SIZE;
const HEAD_MEAN = [0.485, 0.456, 0.406] as const;
const HEAD_STD = [0.229, 0.224, 0.225] as const;
const FACE_CROP_SCALE = 1.6;
let headBatchBuffer = new Float32Array(3 * HEAD_PLANE);

let headSessionPromise: Promise<ort.InferenceSession> | undefined;
let headCanvas: HTMLCanvasElement | undefined;
let headCtx: CanvasRenderingContext2D | undefined;

function getHeadSurface(): CanvasRenderingContext2D {
  if (!headCanvas || !headCtx) {
    headCanvas = document.createElement("canvas");
    headCanvas.width = HEAD_INPUT_SIZE;
    headCanvas.height = HEAD_INPUT_SIZE;
    const ctx = headCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error(
        "Failed to acquire 2D context for head gender classifier",
      );
    }
    headCtx = ctx;
  }
  return headCtx;
}

// Grow a single shared batch buffer on demand to cap WASM memory instead of caching per size
function getHeadBatchBuffer(bucket: number): Float32Array {
  const needed = bucket * 3 * HEAD_PLANE;
  if (headBatchBuffer.length < needed) {
    headBatchBuffer = new Float32Array(needed);
  }
  return headBatchBuffer.subarray(0, needed);
}

// Lazily load and cache the local MobileNetV4 FP32 FairFace gender ONNX session
export function getHeadGenderSession(): Promise<ort.InferenceSession> {
  headSessionPromise ??= createOrtSession("/models/gender_head.onnx").catch(
    (error: unknown) => {
      headSessionPromise = undefined;
      throw error;
    },
  );
  return headSessionPromise;
}

export interface HeadCropRect {
  source: ImageBitmap | HTMLCanvasElement;
  cx: number;
  cy: number;
  side: number;
  angle: number;
}

export interface UpperBodyGenderResult {
  gender: "female" | "male" | "unknown";
  genderScore: number;
  femaleProb: number;
}

// Build a centered square FairFace 1.6x crop (de-rotated when eye landmarks are clear)
export function buildFaceHeadCrop(
  source: ImageBitmap | HTMLCanvasElement,
  faceBox: readonly [number, number, number, number],
  keypoints?: readonly (readonly [number, number])[],
): HeadCropRect {
  const [bx, by, bw, bh] = faceBox;
  const side = Math.max(1, Math.max(bw, bh) * FACE_CROP_SCALE);
  const cx = bx + bw / 2;
  const cy = by + bh * 0.48;
  const angle = computeSafeEyeRollAngle(keypoints, bw);
  return { source, cx, cy, side, angle };
}

// Scale head+shoulders crop by person aspect so standing and seated subjects stay centered
export function buildUpperBodyCrop(
  source: ImageBitmap | HTMLCanvasElement,
  personBox: NormalizedBox,
): HeadCropRect {
  const boxW = Math.max(1, personBox.width * source.width);
  const boxH = Math.max(1, personBox.height * source.height);
  const isStanding = boxH / boxW >= 1.5;
  const side = isStanding
    ? Math.max(1, Math.min(boxW * 1.05, boxH * 0.36))
    : Math.max(1, Math.min(boxW * 0.95, boxH * 0.58));
  const cx = (personBox.x + personBox.width / 2) * source.width;
  const topY = personBox.y * source.height - boxH * 0.03;
  const cy = topY + side * 0.5;
  return { source, cx, cy, side, angle: 0 };
}

// Render a centered crop with neutral gray edge padding so border faces never shift off-center
function renderCropToChw(
  ctx: CanvasRenderingContext2D,
  crop: HeadCropRect,
  target: Float32Array,
  baseOffset: number,
): void {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, HEAD_INPUT_SIZE, HEAD_INPUT_SIZE);

  const scale = HEAD_INPUT_SIZE / Math.max(1, crop.side);
  ctx.translate(HEAD_INPUT_SIZE / 2, HEAD_INPUT_SIZE / 2);
  if (Math.abs(crop.angle) > 0.08 && Math.abs(crop.angle) < 0.85) {
    ctx.rotate(-crop.angle);
  }
  ctx.scale(scale, scale);
  ctx.drawImage(crop.source, -crop.cx, -crop.cy);
  ctx.restore();

  const { data } = ctx.getImageData(0, 0, HEAD_INPUT_SIZE, HEAD_INPUT_SIZE);
  const [meanR, meanG, meanB] = HEAD_MEAN;
  const [stdR, stdG, stdB] = HEAD_STD;
  const inv255StdR = 1 / (255 * stdR);
  const inv255StdG = 1 / (255 * stdG);
  const inv255StdB = 1 / (255 * stdB);
  const biasR = meanR / stdR;
  const biasG = meanG / stdG;
  const biasB = meanB / stdB;

  let offset = 0;
  for (let i = 0; i < HEAD_PLANE; i += 1) {
    target[baseOffset + i] = (data[offset + 0] ?? 0) * inv255StdR - biasR;
    target[baseOffset + HEAD_PLANE + i] =
      (data[offset + 1] ?? 0) * inv255StdG - biasG;
    target[baseOffset + HEAD_PLANE * 2 + i] =
      (data[offset + 2] ?? 0) * inv255StdB - biasB;
    offset += 4;
  }
}

// Decode tinylens/gender-classifier-small logits where index 0 is female and index 1 is male
function decodeHeadLogits(
  logits: Float32Array,
  base: number,
): UpperBodyGenderResult {
  const femaleLogit = logits.at(base) ?? 0;
  const maleLogit = logits.at(base + 1) ?? 0;
  const maxLogit = Math.max(femaleLogit, maleLogit);
  const eFemale = Math.exp(femaleLogit - maxLogit);
  const eMale = Math.exp(maleLogit - maxLogit);
  const femaleProb = eFemale / Math.max(eFemale + eMale, 1e-9);
  const margin = Math.min(0.99, Math.abs(femaleProb - 0.5) * 2);

  if (femaleProb >= 0.48) {
    return {
      gender: "female",
      genderScore: Math.max(margin, 0.12),
      femaleProb,
    };
  }
  if (femaleProb <= 0.36) {
    return { gender: "male", genderScore: margin, femaleProb };
  }
  return { gender: "unknown", genderScore: margin, femaleProb };
}

function resolveHeadBucket(count: number, useWebGpu: boolean): number {
  if (!useWebGpu) return count;
  return [1, 2, 4, 8, 16].find((size) => size >= count) ?? count;
}

// Run one batched WebGPU/WASM forward pass over multiple face or upper-body crops
export async function classifyHeadBatchGender(
  crops: readonly HeadCropRect[],
): Promise<UpperBodyGenderResult[]> {
  if (crops.length === 0) return [];
  const session = await getHeadGenderSession();
  const bucket = resolveHeadBucket(crops.length, await hasWebGpu());
  const batchChw = getHeadBatchBuffer(bucket);
  const ctx = getHeadSurface();
  const stride = 3 * HEAD_PLANE;

  for (const [idx, crop] of crops.entries()) {
    renderCropToChw(ctx, crop, batchChw, idx * stride);
  }
  if (bucket > crops.length) {
    batchChw.fill(0, crops.length * stride);
  }

  const inputName = session.inputNames[0] ?? "pixel_values";
  const tensor = new ort.Tensor("float32", batchChw, [
    bucket,
    3,
    HEAD_INPUT_SIZE,
    HEAD_INPUT_SIZE,
  ]);
  let outputTensor: ort.Tensor | undefined;

  try {
    // Execute batched head gender inference and dispose temporary tensors
    const outputs = await runOrtSession(session, { [inputName]: tensor });
    outputTensor = Object.values(outputs)[0];
    if (!outputTensor) {
      throw new Error("Head gender ONNX session returned no output tensor");
    }
    const logits = outputTensor.data as Float32Array;
    return crops.map((_, idx) => decodeHeadLogits(logits, idx * 2));
  } finally {
    outputTensor?.dispose();
    tensor.dispose();
  }
}

// Classify gender from the upper body of a single normalized person box
export async function classifyUpperBodyGender(
  source: ImageBitmap | HTMLCanvasElement,
  personBox: NormalizedBox,
): Promise<UpperBodyGenderResult> {
  const results = await classifyHeadBatchGender([
    buildUpperBodyCrop(source, personBox),
  ]);
  return (
    results.at(0) ?? { gender: "unknown", genderScore: 0, femaleProb: 0.5 }
  );
}
