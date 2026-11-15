// YOLOv8n ONNX person detector returning normalized full-body bounding boxes.

import * as ort from "onnxruntime-web/webgpu";

import { createOrtSession, runOrtSession } from "./genderClassifier.ts";
import type { NormalizedBox } from "./types.ts";

const YOLO_INPUT_SIZE = 640;
const YOLO_PERSON_THRESHOLD = 0.28;
const YOLO_NMS_IOU_THRESHOLD = 0.45;
const YOLO_MAX_PERSONS = 16;
const YOLO_NUM_ANCHORS = 8400;
const YOLO_INV_255 = 1 / 255;
const yoloChwBuffer = new Float32Array(3 * YOLO_INPUT_SIZE * YOLO_INPUT_SIZE);

export interface PersonDetection {
  confidence: number;
  box: NormalizedBox;
}

let yoloSessionPromise: Promise<ort.InferenceSession> | undefined;
let yoloCanvas: HTMLCanvasElement | undefined;
let yoloCtx: CanvasRenderingContext2D | undefined;

function getYoloContext(): CanvasRenderingContext2D {
  if (!yoloCanvas || !yoloCtx) {
    yoloCanvas = document.createElement("canvas");
    yoloCanvas.width = YOLO_INPUT_SIZE;
    yoloCanvas.height = YOLO_INPUT_SIZE;
    const ctx = yoloCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for YOLO person detector");
    }
    yoloCtx = ctx;
  }
  return yoloCtx;
}

// Lazily load and cache the local YOLOv8n ONNX session
export function getPersonDetectorSession(): Promise<ort.InferenceSession> {
  yoloSessionPromise ??= createOrtSession("/models/yolov8n.onnx").catch(
    (error: unknown) => {
      yoloSessionPromise = undefined;
      throw error;
    },
  );
  return yoloSessionPromise;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function buildYoloTensor(bitmap: ImageBitmap | HTMLCanvasElement): {
  tensor: ort.Tensor;
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
} {
  const ctx = getYoloContext();
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE);

  const scale = Math.min(
    YOLO_INPUT_SIZE / Math.max(1, bitmap.width),
    YOLO_INPUT_SIZE / Math.max(1, bitmap.height),
  );
  const targetWidth = Math.max(1, Math.round(bitmap.width * scale));
  const targetHeight = Math.max(1, Math.round(bitmap.height * scale));
  const offsetX = Math.floor((YOLO_INPUT_SIZE - targetWidth) / 2);
  const offsetY = Math.floor((YOLO_INPUT_SIZE - targetHeight) / 2);
  ctx.drawImage(bitmap, offsetX, offsetY, targetWidth, targetHeight);

  const { data } = ctx.getImageData(0, 0, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE);
  const pixelCount = YOLO_INPUT_SIZE * YOLO_INPUT_SIZE;
  const chw = yoloChwBuffer;

  // Normalize RGB channels to [0, 1] NCHW layout expected by YOLOv8
  let offset = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    chw[i + 0] = (data[offset + 0] ?? 0) * YOLO_INV_255;
    chw[pixelCount + i] = (data[offset + 1] ?? 0) * YOLO_INV_255;
    chw[2 * pixelCount + i] = (data[offset + 2] ?? 0) * YOLO_INV_255;
    offset += 4;
  }

  return {
    tensor: new ort.Tensor("float32", chw, [
      1,
      3,
      YOLO_INPUT_SIZE,
      YOLO_INPUT_SIZE,
    ]),
    offsetX,
    offsetY,
    targetWidth,
    targetHeight,
  };
}

function boxIou(a: NormalizedBox, b: NormalizedBox): number {
  const ix1 = Math.max(a.x, b.x);
  const iy1 = Math.max(a.y, b.y);
  const ix2 = Math.min(a.x + a.width, b.x + b.width);
  const iy2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

interface YoloLayout {
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
}

// Suppress overlapping person detections keeping highest-confidence boxes
function applyPersonNms(raw: PersonDetection[]): PersonDetection[] {
  if (raw.length <= 1) return raw;
  raw.sort((a, b) => b.confidence - a.confidence);
  const kept: PersonDetection[] = [];
  for (const candidate of raw) {
    const overlaps = kept.some(
      (prev) => boxIou(prev.box, candidate.box) > YOLO_NMS_IOU_THRESHOLD,
    );
    if (!overlaps) {
      kept.push(candidate);
      if (kept.length >= YOLO_MAX_PERSONS) break;
    }
  }
  return kept;
}

function decodePersonBoxes(
  output: Float32Array,
  layout: YoloLayout,
): PersonDetection[] {
  const raw: PersonDetection[] = [];
  const class0Base = 4 * YOLO_NUM_ANCHORS;

  for (let i = 0; i < YOLO_NUM_ANCHORS; i++) {
    const score = output[class0Base + i] ?? 0;
    if (score < YOLO_PERSON_THRESHOLD) continue;

    const cx = output[0 * YOLO_NUM_ANCHORS + i] ?? 0;
    const cy = output[1 * YOLO_NUM_ANCHORS + i] ?? 0;
    const w = output[2 * YOLO_NUM_ANCHORS + i] ?? 0;
    const h = output[3 * YOLO_NUM_ANCHORS + i] ?? 0;

    const x1 = clamp01((cx - w / 2 - layout.offsetX) / layout.targetWidth);
    const y1 = clamp01((cy - h / 2 - layout.offsetY) / layout.targetHeight);
    const x2 = clamp01((cx + w / 2 - layout.offsetX) / layout.targetWidth);
    const y2 = clamp01((cy + h / 2 - layout.offsetY) / layout.targetHeight);
    const width = x2 - x1;
    const height = y2 - y1;
    if (width >= 0.03 && height >= 0.04) {
      raw.push({ confidence: score, box: { x: x1, y: y1, width, height } });
    }
  }

  return applyPersonNms(raw);
}

// Detect full-body person bounding boxes in normalized [0..1] image coordinates
export async function detectPersonsYolo(
  bitmap: ImageBitmap | HTMLCanvasElement,
): Promise<PersonDetection[]> {
  const session = await getPersonDetectorSession();
  const inputName = session.inputNames[0] ?? "images";
  const prepared = buildYoloTensor(bitmap);

  try {
    const outputs = await runOrtSession(session, {
      [inputName]: prepared.tensor,
    });
    const outputTensor = Object.values(outputs)[0];
    const data = outputTensor?.data as Float32Array | undefined;
    const persons = data ? decodePersonBoxes(data, prepared) : [];
    outputTensor?.dispose();
    return persons;
  } finally {
    prepared.tensor.dispose();
  }
}
