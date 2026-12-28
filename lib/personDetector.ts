// YOLOv10n ONNX NMS-free person detector returning normalized full-body bounding boxes.

import * as ort from "onnxruntime-web/webgpu";

import { createOrtSession, runOrtSession } from "./genderClassifier.ts";
import type { NormalizedBox } from "./types.ts";

const YOLO_INPUT_SIZE = 640;
const YOLO_PERSON_THRESHOLD = 0.28;
const YOLO_MAX_DETECTIONS = 300;
const YOLO_MAX_PERSONS = 16;
const YOLO_PERSON_CLASS_ID = 0;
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

// Lazily load and cache the local YOLOv10n ONNX session
export function getPersonDetectorSession(): Promise<ort.InferenceSession> {
  yoloSessionPromise ??= createOrtSession("/models/yolov10n.onnx").catch(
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

  // Normalize RGB channels to [0, 1] NCHW layout expected by YOLOv10n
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

interface YoloLayout {
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
  minWidth: number;
  minHeight: number;
}

function normCoord(
  output: Float32Array,
  idx: number,
  offset: number,
  span: number,
): number {
  return clamp01(((output.at(idx) ?? 0) - offset) / span);
}

function parsePersonBox(
  output: Float32Array,
  base: number,
  layout: YoloLayout,
): PersonDetection | undefined {
  const score = output.at(base + 4) ?? 0;
  const classId = Math.round(output.at(base + 5) ?? -1);
  if (score < YOLO_PERSON_THRESHOLD || classId !== YOLO_PERSON_CLASS_ID) {
    return undefined;
  }

  const x1 = normCoord(output, base, layout.offsetX, layout.targetWidth);
  const y1 = normCoord(output, base + 1, layout.offsetY, layout.targetHeight);
  const x2 = normCoord(output, base + 2, layout.offsetX, layout.targetWidth);
  const y2 = normCoord(output, base + 3, layout.offsetY, layout.targetHeight);
  const width = x2 - x1;
  const height = y2 - y1;

  // Reject tiny noisy detections scaled appropriately for single images or 2x2 atlases
  if (width < layout.minWidth || height < layout.minHeight) return undefined;
  return { confidence: score, box: { x: x1, y: y1, width, height } };
}

// Decode NMS-free [1, 300, 6] YOLOv10 detections ([x1, y1, x2, y2, score, classId])
function decodePersonBoxes(
  output: Float32Array,
  layout: YoloLayout,
): PersonDetection[] {
  const persons: PersonDetection[] = [];

  for (let i = 0; i < YOLO_MAX_DETECTIONS; i += 1) {
    const det = parsePersonBox(output, i * 6, layout);
    if (!det) continue;
    persons.push(det);
    if (persons.length >= YOLO_MAX_PERSONS) break;
  }

  return persons;
}

// Detect full-body person bounding boxes in normalized [0..1] image coordinates
export async function detectPersonsYolo(
  bitmap: ImageBitmap | HTMLCanvasElement,
  minBoxRatio = 0.03,
): Promise<PersonDetection[]> {
  const session = await getPersonDetectorSession();
  const inputName = session.inputNames[0] ?? "images";
  const prepared = buildYoloTensor(bitmap);
  let outputTensor: ort.Tensor | undefined;

  try {
    const outputs = await runOrtSession(session, {
      [inputName]: prepared.tensor,
    });

    // Release output tensor immediately after extracting normalized boxes
    outputTensor = Object.values(outputs)[0];
    const data = outputTensor?.data as Float32Array | undefined;
    const layout: YoloLayout = {
      ...prepared,
      minWidth: minBoxRatio,
      minHeight: minBoxRatio * 1.33,
    };
    return data ? decodePersonBoxes(data, layout) : [];
  } finally {
    outputTensor?.dispose();
    prepared.tensor.dispose();
  }
}
