// InsightFace SCRFD-500M ONNX face detector with 5-point similarity alignment.

import * as ort from "onnxruntime-web/webgpu";

import { createOrtSession, runOrtSession } from "./genderClassifier.ts";

const SCRFD_INPUT_SIZE = 384;
const SCRFD_SCORE_THRESHOLD = 0.3;
const SCRFD_NMS_IOU_THRESHOLD = 0.4;
const SCRFD_MAX_FACES = 24;
const STRIDES = [8, 16, 32] as const;
const SCRFD_INV_128 = 1 / 128;
const scrfdChwBuffer = new Float32Array(
  3 * SCRFD_INPUT_SIZE * SCRFD_INPUT_SIZE,
);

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

let scrfdSessionPromise: Promise<ort.InferenceSession> | undefined;
let scrfdCanvas: HTMLCanvasElement | undefined;
let scrfdCtx: CanvasRenderingContext2D | undefined;

// Lazily allocate and reuse the SCRFD preprocessing canvas context
function getScrfdContext(): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  if (!scrfdCanvas || !scrfdCtx) {
    scrfdCanvas = document.createElement("canvas");
    scrfdCanvas.width = SCRFD_INPUT_SIZE;
    scrfdCanvas.height = SCRFD_INPUT_SIZE;
    const ctx = scrfdCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for SCRFD detector");
    }
    scrfdCtx = ctx;
  }
  return { canvas: scrfdCanvas, ctx: scrfdCtx };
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

function buildScrfdTensor(bitmap: ImageBitmap | HTMLCanvasElement): {
  tensor: ort.Tensor;
  scale: number;
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
} {
  const { ctx } = getScrfdContext();
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, SCRFD_INPUT_SIZE, SCRFD_INPUT_SIZE);

  const scale = Math.min(
    SCRFD_INPUT_SIZE / Math.max(1, bitmap.width),
    SCRFD_INPUT_SIZE / Math.max(1, bitmap.height),
  );
  const targetWidth = Math.max(1, Math.round(bitmap.width * scale));
  const targetHeight = Math.max(1, Math.round(bitmap.height * scale));
  const offsetX = Math.floor((SCRFD_INPUT_SIZE - targetWidth) / 2);
  const offsetY = Math.floor((SCRFD_INPUT_SIZE - targetHeight) / 2);
  ctx.drawImage(bitmap, offsetX, offsetY, targetWidth, targetHeight);

  const { data } = ctx.getImageData(0, 0, SCRFD_INPUT_SIZE, SCRFD_INPUT_SIZE);
  const pixelCount = SCRFD_INPUT_SIZE * SCRFD_INPUT_SIZE;
  const chw = scrfdChwBuffer;

  // Normalize RGB channels with SCRFD mean 127.5 and scale 128.0
  for (let i = 0; i < pixelCount; i++) {
    const offset = i * 4;
    chw[i + 0] = ((data[offset + 0] ?? 0) - 127.5) * SCRFD_INV_128;
    chw[pixelCount + i] = ((data[offset + 1] ?? 0) - 127.5) * SCRFD_INV_128;
    chw[2 * pixelCount + i] = ((data[offset + 2] ?? 0) - 127.5) * SCRFD_INV_128;
  }

  return {
    tensor: new ort.Tensor("float32", chw, [
      1,
      3,
      SCRFD_INPUT_SIZE,
      SCRFD_INPUT_SIZE,
    ]),
    scale,
    offsetX,
    offsetY,
    targetWidth,
    targetHeight,
  };
}

interface StrideDecodeInput {
  stride: number;
  scores: Float32Array;
  bboxes: Float32Array;
  kps: Float32Array;
}

function readFloat(arr: Float32Array, index: number): number {
  return arr.at(index) ?? 0;
}

// Decode distance boxes and 5 keypoints relative to each anchor center
function buildScrfdCandidate(
  input: StrideDecodeInput,
  cx: number,
  cy: number,
  anchorIndex: number,
): RawScrfdCandidate | undefined {
  const score = readFloat(input.scores, anchorIndex);
  if (score < SCRFD_SCORE_THRESHOLD) return undefined;

  const s = input.stride;
  const bOff = anchorIndex * 4;
  const kOff = anchorIndex * 10;
  const x1 = cx - readFloat(input.bboxes, bOff) * s;
  const y1 = cy - readFloat(input.bboxes, bOff + 1) * s;
  const x2 = cx + readFloat(input.bboxes, bOff + 2) * s;
  const y2 = cy + readFloat(input.bboxes, bOff + 3) * s;
  const keypoints: [number, number][] = [0, 1, 2, 3, 4].map((k) => [
    cx + readFloat(input.kps, kOff + k * 2) * s,
    cy + readFloat(input.kps, kOff + k * 2 + 1) * s,
  ]);
  return { confidence: score, x1, y1, x2, y2, keypoints };
}

function decodeStrideCandidates(
  input: StrideDecodeInput,
  out: RawScrfdCandidate[],
): void {
  const cols = SCRFD_INPUT_SIZE / input.stride;
  const rows = SCRFD_INPUT_SIZE / input.stride;
  const totalAnchors = rows * cols * 2;

  for (let anchorIndex = 0; anchorIndex < totalAnchors; anchorIndex++) {
    const cell = Math.floor(anchorIndex / 2);
    const r = Math.floor(cell / cols);
    const c = cell % cols;
    const candidate = buildScrfdCandidate(
      input,
      c * input.stride,
      r * input.stride,
      anchorIndex,
    );
    if (candidate) out.push(candidate);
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
  const sorted = candidates.toSorted((a, b) => b.confidence - a.confidence);
  const kept: RawScrfdCandidate[] = [];

  for (const candidate of sorted) {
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
): RawScrfdCandidate[] {
  const outputList = outputNames.map(
    (name) => Object.entries(outputs).find(([k]) => k === name)?.[1],
  );
  const candidates: RawScrfdCandidate[] = [];

  // SCRFD outputs 3 strides x (scores, bboxes, keypoints) grouped as [0..2], [3..5], [6..8]
  for (const [idx, stride] of STRIDES.entries()) {
    const scores = outputList.at(idx)?.data as Float32Array | undefined;
    const bboxes = outputList.at(idx + 3)?.data as Float32Array | undefined;
    const kps = outputList.at(idx + 6)?.data as Float32Array | undefined;
    if (scores && bboxes && kps) {
      decodeStrideCandidates({ stride, scores, bboxes, kps }, candidates);
    }
  }

  for (const tensor of outputList) {
    tensor?.dispose();
  }
  return candidates;
}

// Detect faces and 5-point landmarks on the letterboxed SCRFD canvas
export async function detectFacesScrfd(
  bitmap: ImageBitmap | HTMLCanvasElement,
): Promise<{
  faces: ScrfdFaceDetection[];
  canvas: HTMLCanvasElement;
  layout: {
    offsetX: number;
    offsetY: number;
    targetWidth: number;
    targetHeight: number;
  };
}> {
  const session = await getFaceDetectorSession();
  const inputName = session.inputNames[0] ?? "input.1";
  const prepared = buildScrfdTensor(bitmap);

  try {
    const outputs = await runOrtSession(session, {
      [inputName]: prepared.tensor,
    });
    const candidates = collectCandidates(outputs, session.outputNames);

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

    // Return detections in SCRFD letterboxed canvas coordinates for crop reuse
    return {
      faces,
      canvas: getScrfdContext().canvas,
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
