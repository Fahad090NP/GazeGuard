// InsightFace SCRFD-500M ONNX face detector supporting dynamic resolutions and raw ImageData fast path.

import * as ort from "onnxruntime-web/webgpu";

import { SCRFD_SINGLE_SIZE } from "./constants.ts";
import { createOrtSession, runOrtSession } from "./genderClassifier.ts";

// Match classifier strictness 1.0 floor (0.22) and high crowd cap for 2x2 atlases
const SCRFD_SCORE_THRESHOLD = 0.22;
const SCRFD_NMS_IOU_THRESHOLD = 0.4;
const SCRFD_MAX_FACES = 64;
const STRIDES = [8, 16, 32] as const;
const SCRFD_INV_128 = 1 / 128;

export interface ScrfdFaceDetection {
  confidence: number;
  box: readonly [number, number, number, number];
  keypoints: readonly (readonly [number, number])[];
}

interface RawScrfdCandidate {
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  keypoints: readonly (readonly [number, number])[];
}

interface ScrfdSurface {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  chw: Float32Array;
}

let scrfdSessionPromise: Promise<ort.InferenceSession> | undefined;
const scrfdSurfaces = new Map<number, ScrfdSurface>();

// Lazily allocate and reuse a per-resolution canvas and CHW buffer for SCRFD
function getScrfdSurface(inputSize: number): ScrfdSurface {
  const existing = scrfdSurfaces.get(inputSize);
  if (existing) return existing;

  const canvas = document.createElement("canvas");
  canvas.width = inputSize;
  canvas.height = inputSize;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Failed to acquire 2D context for SCRFD detector");
  }
  const surface: ScrfdSurface = {
    canvas,
    ctx,
    chw: new Float32Array(3 * inputSize * inputSize),
  };
  scrfdSurfaces.set(inputSize, surface);
  return surface;
}

// Lazily load and cache the local SCRFD-500M ONNX inference session
export function getFaceDetectorSession(): Promise<ort.InferenceSession> {
  scrfdSessionPromise ??= createOrtSession("/models/det_500m.onnx").catch(
    (error: unknown) => {
      scrfdSessionPromise = undefined;
      throw error;
    },
  );
  return scrfdSessionPromise;
}

function normalizeRgbaToScrfdChw(
  rgba: Uint8ClampedArray,
  chw: Float32Array,
  pixelCount: number,
): void {
  let offset = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    chw[i + 0] = ((rgba[offset + 0] ?? 0) - 127.5) * SCRFD_INV_128;
    chw[pixelCount + i] = ((rgba[offset + 1] ?? 0) - 127.5) * SCRFD_INV_128;
    chw[2 * pixelCount + i] = ((rgba[offset + 2] ?? 0) - 127.5) * SCRFD_INV_128;
    offset += 4;
  }
}

function buildScrfdTensor(
  bitmap: ImageBitmap | HTMLCanvasElement,
  inputSize: number,
  preReadRgba?: Uint8ClampedArray,
): {
  tensor: ort.Tensor;
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
} {
  const { ctx, chw } = getScrfdSurface(inputSize);
  const pixelCount = inputSize * inputSize;

  // Reuse pre-read 640x640 atlas pixels directly to avoid redundant canvas blit and readback
  if (
    preReadRgba &&
    bitmap.width === inputSize &&
    bitmap.height === inputSize
  ) {
    normalizeRgbaToScrfdChw(preReadRgba, chw, pixelCount);
    return {
      tensor: new ort.Tensor("float32", chw, [1, 3, inputSize, inputSize]),
      offsetX: 0,
      offsetY: 0,
      targetWidth: inputSize,
      targetHeight: inputSize,
    };
  }

  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, inputSize, inputSize);

  const scale = Math.min(
    inputSize / Math.max(1, bitmap.width),
    inputSize / Math.max(1, bitmap.height),
  );
  const targetWidth = Math.max(1, Math.round(bitmap.width * scale));
  const targetHeight = Math.max(1, Math.round(bitmap.height * scale));
  const offsetX = Math.floor((inputSize - targetWidth) / 2);
  const offsetY = Math.floor((inputSize - targetHeight) / 2);
  ctx.drawImage(bitmap, offsetX, offsetY, targetWidth, targetHeight);

  const { data } = ctx.getImageData(0, 0, inputSize, inputSize);
  normalizeRgbaToScrfdChw(data, chw, pixelCount);
  return {
    tensor: new ort.Tensor("float32", chw, [1, 3, inputSize, inputSize]),
    offsetX,
    offsetY,
    targetWidth,
    targetHeight,
  };
}

interface StrideDecodeInput {
  inputSize: number;
  stride: number;
  scores: Float32Array;
  bboxes: Float32Array;
  kps: Float32Array;
  cx: number;
  cy: number;
}

// Read a bounds-checked typed-array float without the overhead of .at() calls
function sampleFloat(values: Float32Array, index: number): number {
  // eslint-disable-next-line security/detect-object-injection -- typed-array index is loop-bounded
  return values[index] ?? 0;
}

// Decode one anchor's distance box and 5 keypoints without repeated .at() lookups
function decodeAnchor(
  input: StrideDecodeInput,
  anchorIndex: number,
  out: RawScrfdCandidate[],
): void {
  const score = sampleFloat(input.scores, anchorIndex);
  if (score < SCRFD_SCORE_THRESHOLD) return;

  const stride = input.stride;
  const bboxes = input.bboxes;
  const kps = input.kps;
  const cx = input.cx;
  const cy = input.cy;
  const bOff = anchorIndex * 4;
  const kOff = anchorIndex * 10;
  out.push({
    confidence: score,
    x1: cx - sampleFloat(bboxes, bOff + 0) * stride,
    y1: cy - sampleFloat(bboxes, bOff + 1) * stride,
    x2: cx + sampleFloat(bboxes, bOff + 2) * stride,
    y2: cy + sampleFloat(bboxes, bOff + 3) * stride,
    keypoints: [
      [
        cx + sampleFloat(kps, kOff + 0) * stride,
        cy + sampleFloat(kps, kOff + 1) * stride,
      ],
      [
        cx + sampleFloat(kps, kOff + 2) * stride,
        cy + sampleFloat(kps, kOff + 3) * stride,
      ],
      [
        cx + sampleFloat(kps, kOff + 4) * stride,
        cy + sampleFloat(kps, kOff + 5) * stride,
      ],
      [
        cx + sampleFloat(kps, kOff + 6) * stride,
        cy + sampleFloat(kps, kOff + 7) * stride,
      ],
      [
        cx + sampleFloat(kps, kOff + 8) * stride,
        cy + sampleFloat(kps, kOff + 9) * stride,
      ],
    ],
  });
}

// Decode every grid anchor for one SCRFD feature-map stride
function decodeStrideCandidates(
  input: StrideDecodeInput,
  out: RawScrfdCandidate[],
): void {
  const cols = input.inputSize / input.stride;
  const rows = cols;
  const stride = input.stride;

  for (let row = 0; row < rows; row += 1) {
    input.cy = row * stride;
    const rowBase = row * cols * 2;
    for (let col = 0; col < cols; col += 1) {
      const anchorIndex = rowBase + col * 2;
      input.cx = col * stride;
      decodeAnchor(input, anchorIndex, out);
      decodeAnchor(input, anchorIndex + 1, out);
    }
  }
}

// Compute pairwise Intersection-over-Union for NMS filtering
function computeIou(a: RawScrfdCandidate, b: RawScrfdCandidate): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function applyNms(candidates: RawScrfdCandidate[]): RawScrfdCandidate[] {
  if (candidates.length <= 1) return candidates;
  candidates.sort((a, b) => b.confidence - a.confidence);
  const kept: RawScrfdCandidate[] = [];

  for (const candidate of candidates) {
    const overlaps = kept.some(
      (prev) => computeIou(prev, candidate) > SCRFD_NMS_IOU_THRESHOLD,
    );
    if (!overlaps) {
      kept.push(candidate);
      if (kept.length >= SCRFD_MAX_FACES) break;
    }
  }
  return kept;
}

function collectCandidates(
  outputs: ort.InferenceSession.OnnxValueMapType,
  outputNames: readonly string[],
  inputSize: number,
): RawScrfdCandidate[] {
  const outputList = outputNames.map((name) => Reflect.get(outputs, name)) as (
    ort.Tensor | undefined
  )[];
  const candidates: RawScrfdCandidate[] = [];

  // SCRFD outputs 3 strides x (scores, bboxes, keypoints) grouped as [0..2], [3..5], [6..8]
  for (const [idx, stride] of STRIDES.entries()) {
    const scores = outputList.at(idx)?.data as Float32Array | undefined;
    const bboxes = outputList.at(idx + 3)?.data as Float32Array | undefined;
    const kps = outputList.at(idx + 6)?.data as Float32Array | undefined;
    if (scores && bboxes && kps) {
      decodeStrideCandidates(
        { inputSize, stride, scores, bboxes, kps, cx: 0, cy: 0 },
        candidates,
      );
    }
  }

  for (const tensor of outputList) {
    tensor?.dispose();
  }
  return candidates;
}

// Detect faces and 5-point landmarks at the requested multiple-of-32 input resolution
export async function detectFacesScrfd(
  bitmap: ImageBitmap | HTMLCanvasElement,
  inputSize = SCRFD_SINGLE_SIZE,
  preReadRgba?: Uint8ClampedArray,
): Promise<{
  faces: ScrfdFaceDetection[];
  inputSize: number;
  layout: {
    offsetX: number;
    offsetY: number;
    targetWidth: number;
    targetHeight: number;
  };
}> {
  const session = await getFaceDetectorSession();
  const inputName = session.inputNames[0] ?? "input.1";
  const prepared = buildScrfdTensor(bitmap, inputSize, preReadRgba);

  try {
    const outputs = await runOrtSession(session, {
      [inputName]: prepared.tensor,
    });
    const candidates = collectCandidates(
      outputs,
      session.outputNames,
      inputSize,
    );

    const faces = applyNms(candidates).map((c) => ({
      confidence: c.confidence,
      box: [
        c.x1,
        c.y1,
        Math.max(1, c.x2 - c.x1),
        Math.max(1, c.y2 - c.y1),
      ] as const,
      keypoints: c.keypoints,
    }));

    // Return detections in letterboxed canvas coordinates alongside layout metrics
    return {
      faces,
      inputSize,
      layout: {
        offsetX: prepared.offsetX,
        offsetY: prepared.offsetY,
        targetWidth: prepared.targetWidth,
        targetHeight: prepared.targetHeight,
      },
    };
  } finally {
    prepared.tensor.dispose();
  }
}
