// MIT-licensed YOLOv9-Wholebody34-T ONNX single-pass body and gender detector with greedy NMS.

import * as ort from "onnxruntime-web/jspi";

import { createOrtSession, runOrtSession } from "./genderClassifier.ts";
import { boxIou, clamp01 } from "./math.ts";
import type { DetectedFaceSummary, NormalizedBox } from "./types.ts";

const YOLO_INPUT_SIZE = 640;
const YOLO_ANCHORS = 8400;
const YOLO_PERSON_THRESHOLD = 0.28;
const YOLO_NMS_IOU = 0.45;
const YOLO_MAX_PERSONS = 32;

// Wholebody34 class indices inside output tensor [1, 4+34, 8400] (body/male/female share box)
const CLASS_BODY = 0;
const CLASS_MALE = 3;
const CLASS_FEMALE = 4;

const YOLO_LUT = Float32Array.from({ length: 256 }, (_, i) => i / 255);
const yoloChwBuffer = new Float32Array(3 * YOLO_INPUT_SIZE * YOLO_INPUT_SIZE);

export interface PersonDetection {
  confidence: number;
  box: NormalizedBox;
  gender?: "female" | "male" | "unknown";
  genderScore?: number;
  femaleScore?: number;
  maleScore?: number;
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
      throw new Error("Failed to acquire 2D context for YOLO detector");
    }
    ctx.imageSmoothingQuality = "high";
    yoloCtx = ctx;
  }
  return yoloCtx;
}

// Lazily load and cache the local MIT-licensed YOLOv9-Wholebody34-T FP32 ONNX session
export function getPersonDetectorSession(): Promise<ort.InferenceSession> {
  yoloSessionPromise ??= createOrtSession(
    "/models/yolov9_t_wholebody34.onnx",
  ).catch((error: unknown) => {
    yoloSessionPromise = undefined;
    throw error;
  });
  return yoloSessionPromise;
}

function normalizeRgbaToYoloChw(rgba: Uint8ClampedArray): void {
  const pixelCount = YOLO_INPUT_SIZE * YOLO_INPUT_SIZE;
  if (rgba.length < pixelCount * 4) return;
  const chw = yoloChwBuffer;
  const gBase = pixelCount;
  const bBase = pixelCount * 2;
  let offset = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    // eslint-disable-next-line security/detect-object-injection -- bounded RGBA and 256-entry LUT indices
    chw[i] = YOLO_LUT[rgba[offset + 0] ?? 0] ?? 0;
    chw[gBase + i] = YOLO_LUT[rgba[offset + 1] ?? 0] ?? 0;
    chw[bBase + i] = YOLO_LUT[rgba[offset + 2] ?? 0] ?? 0;
    offset += 4;
  }
}

interface YoloPrepared {
  tensor: ort.Tensor;
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
}

function buildYoloTensor(
  bitmap: ImageBitmap | HTMLCanvasElement,
  preReadRgba?: Uint8ClampedArray,
): YoloPrepared {
  // Reuse pre-read 640x640 atlas pixels directly to avoid a second 1.6MB canvas readback
  if (
    preReadRgba &&
    bitmap.width === YOLO_INPUT_SIZE &&
    bitmap.height === YOLO_INPUT_SIZE
  ) {
    normalizeRgbaToYoloChw(preReadRgba);
    return {
      tensor: new ort.Tensor("float32", yoloChwBuffer, [
        1,
        3,
        YOLO_INPUT_SIZE,
        YOLO_INPUT_SIZE,
      ]),
      offsetX: 0,
      offsetY: 0,
      targetWidth: YOLO_INPUT_SIZE,
      targetHeight: YOLO_INPUT_SIZE,
    };
  }

  // Letterbox non-640x640 sources with neutral gray so aspect ratio stays intact
  const ctx = getYoloContext();
  ctx.fillStyle = "#727272";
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
  normalizeRgbaToYoloChw(data);
  return {
    tensor: new ort.Tensor("float32", yoloChwBuffer, [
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

export interface YoloDecodeLayout {
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
  minWidth: number;
  minHeight: number;
  scoreThreshold: number;
}

function classifyAnchorGender(
  femaleScore: number,
  maleScore: number,
): { gender: "female" | "male" | "unknown"; genderScore: number } {
  const total = femaleScore + maleScore;
  if (total < 0.04) return { gender: "unknown", genderScore: 0 };
  const probFemale = femaleScore / total;
  return {
    gender: probFemale >= 0.5 ? "female" : "male",
    genderScore: Math.min(0.99, Math.abs(probFemale - 0.5) * 2),
  };
}

function decodeAnchorBox(
  output: Float32Array,
  anchor: number,
  layout: YoloDecodeLayout,
): NormalizedBox | undefined {
  const cx = output.at(anchor) ?? 0;
  const cy = output.at(YOLO_ANCHORS + anchor) ?? 0;
  const halfW = (output.at(2 * YOLO_ANCHORS + anchor) ?? 0) * 0.5;
  const halfH = (output.at(3 * YOLO_ANCHORS + anchor) ?? 0) * 0.5;
  const x = clamp01((cx - halfW - layout.offsetX) / layout.targetWidth);
  const y = clamp01((cy - halfH - layout.offsetY) / layout.targetHeight);
  const width = clamp01((cx + halfW - layout.offsetX) / layout.targetWidth) - x;
  const height =
    clamp01((cy + halfH - layout.offsetY) / layout.targetHeight) - y;
  return width < layout.minWidth || height < layout.minHeight
    ? undefined
    : { x, y, width, height };
}

// Read shared body/male/female scores at one anchor for consistent gender-box pairing
function readAnchorCandidate(
  output: Float32Array,
  anchor: number,
  layout: YoloDecodeLayout,
): PersonDetection | undefined {
  const bodyScore = output.at((4 + CLASS_BODY) * YOLO_ANCHORS + anchor) ?? 0;
  const maleScore = output.at((4 + CLASS_MALE) * YOLO_ANCHORS + anchor) ?? 0;
  const femaleScore =
    output.at((4 + CLASS_FEMALE) * YOLO_ANCHORS + anchor) ?? 0;
  const confidence = Math.max(bodyScore, femaleScore, maleScore);
  if (confidence < layout.scoreThreshold) return undefined;

  const box = decodeAnchorBox(output, anchor, layout);
  if (!box) return undefined;

  const { gender, genderScore } = classifyAnchorGender(femaleScore, maleScore);
  return { confidence, box, gender, genderScore, femaleScore, maleScore };
}

function applyGreedyNms(
  candidates: readonly PersonDetection[],
  iouThreshold: number,
): PersonDetection[] {
  const sorted = candidates.toSorted((a, b) => b.confidence - a.confidence);
  const kept: PersonDetection[] = [];
  for (const cand of sorted) {
    if (
      kept.some((existing) => boxIou(existing.box, cand.box) >= iouThreshold)
    ) {
      continue;
    }
    kept.push(cand);
    if (kept.length >= YOLO_MAX_PERSONS) break;
  }
  return kept;
}

// Decode raw [1, 38, 8400] YOLOv9-Wholebody34 predictions using shared body/male/female anchors
export function decodeWholebody34Boxes(
  output: Float32Array,
  layout: YoloDecodeLayout,
): PersonDetection[] {
  const candidates: PersonDetection[] = [];
  for (let a = 0; a < YOLO_ANCHORS; a += 1) {
    const det = readAnchorCandidate(output, a, layout);
    if (det) candidates.push(det);
  }
  return applyGreedyNms(candidates, YOLO_NMS_IOU);
}

// Convert wholebody detections directly into policy summaries (age 25 keeps both girls & women covered)
export function personsToFaceSummaries(
  persons: readonly PersonDetection[],
): DetectedFaceSummary[] {
  return persons.map((person) => ({
    confidence: person.confidence,
    gender: person.gender ?? "unknown",
    genderScore: person.genderScore ?? 0,
    age: 25,
    boxAreaRatio: person.box.width * person.box.height,
    box: person.box,
  }));
}

// Detect body, female, and male bounding boxes in a single MIT-licensed CNN forward pass
export async function detectPersonsYolo(
  bitmap: ImageBitmap | HTMLCanvasElement,
  minBoxRatio = 0.03,
  preReadRgba?: Uint8ClampedArray,
  scoreThreshold = YOLO_PERSON_THRESHOLD,
): Promise<PersonDetection[]> {
  const session = await getPersonDetectorSession();
  const inputName = session.inputNames[0] ?? "images";
  const prepared = buildYoloTensor(bitmap, preReadRgba);
  let outputTensor: ort.Tensor | undefined;

  try {
    const outputs = await runOrtSession(session, {
      [inputName]: prepared.tensor,
    });
    outputTensor = Object.values(outputs)[0];
    const data = outputTensor?.data as Float32Array | undefined;
    const layout: YoloDecodeLayout = {
      ...prepared,
      minWidth: minBoxRatio,
      minHeight: minBoxRatio * 1.33,
      scoreThreshold,
    };
    return data ? decodeWholebody34Boxes(data, layout) : [];
  } finally {
    outputTensor?.dispose();
    prepared.tensor.dispose();
  }
}
