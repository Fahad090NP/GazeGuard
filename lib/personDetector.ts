// MIT-licensed YOLOv9-Wholebody34-T ONNX single-pass body, head, and gender detector with NMS.

import * as ort from "onnxruntime-web/jspi";

import {
  createOrtSession,
  registerOrtSessionReset,
  runOrtSession,
} from "./genderClassifier.ts";
import { boxIou, clamp01 } from "./math.ts";
import type { DetectedFaceSummary, NormalizedBox } from "./types.ts";

const YOLO_INPUT_SIZE = 640;
const YOLO_ANCHORS = 8400;
export const YOLO_DECODE_FLOOR = 0.18;
const YOLO_DEFAULT_MIN_BOX = 0.015;
const YOLO_NMS_IOU = 0.45;
const YOLO_CLUSTER_IOU = 0.6;
const YOLO_MAX_PERSONS = 32;
const LETTERBOX_PAD_NORM = 114 / 255;

// Wholebody34 class indices inside output tensor [1, 4+34, 8400] (body/male/female share box)
const CLASS_BODY = 0;
const CLASS_MALE = 3;
const CLASS_FEMALE = 4;
const CLASS_HEAD = 7;
const CLASS_FACE = 16;

const YOLO_LUT = Float32Array.from({ length: 256 }, (_, i) => i / 255);
const yoloChwBuffer = new Float32Array(3 * YOLO_INPUT_SIZE * YOLO_INPUT_SIZE);
let lastLayoutKey = "";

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

registerOrtSessionReset(() => {
  yoloSessionPromise = undefined;
});

function getYoloContext(): CanvasRenderingContext2D {
  if (!yoloCanvas || !yoloCtx) {
    yoloCanvas = document.createElement("canvas");
    yoloCanvas.width = YOLO_INPUT_SIZE;
    yoloCanvas.height = YOLO_INPUT_SIZE;
    const ctx = yoloCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for YOLO detector");
    }
    ctx.imageSmoothingQuality = "medium";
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

function normalizeFullRgbaToChw(rgba: Uint8ClampedArray): void {
  const pixelCount = YOLO_INPUT_SIZE * YOLO_INPUT_SIZE;
  if (rgba.length < pixelCount * 4) {
    throw new Error("YOLO atlas RGBA readback shorter than expected");
  }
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
  lastLayoutKey = `0,0,${String(YOLO_INPUT_SIZE)},${String(YOLO_INPUT_SIZE)}`;
}

// Write only the active letterboxed region into yoloChwBuffer to avoid copying gray pad rows
function normalizeRectRgbaToChw(
  rgba: Uint8ClampedArray,
  rect: { offsetX: number; offsetY: number; width: number; height: number },
): void {
  const { offsetX, offsetY, width, height } = rect;
  const layoutKey = `${String(offsetX)},${String(offsetY)},${String(width)},${String(height)}`;
  if (layoutKey !== lastLayoutKey) {
    yoloChwBuffer.fill(LETTERBOX_PAD_NORM);
    lastLayoutKey = layoutKey;
  }
  const chw = yoloChwBuffer;
  const plane = YOLO_INPUT_SIZE * YOLO_INPUT_SIZE;
  const gBase = plane;
  const bBase = plane * 2;
  let srcOffset = 0;
  for (let y = 0; y < height; y += 1) {
    let dst = (offsetY + y) * YOLO_INPUT_SIZE + offsetX;
    for (let x = 0; x < width; x += 1) {
      // eslint-disable-next-line security/detect-object-injection -- bounded RGBA and 256-entry LUT indices
      chw[dst] = YOLO_LUT[rgba[srcOffset] ?? 0] ?? 0;
      chw[gBase + dst] = YOLO_LUT[rgba[srcOffset + 1] ?? 0] ?? 0;
      chw[bBase + dst] = YOLO_LUT[rgba[srcOffset + 2] ?? 0] ?? 0;
      dst += 1;
      srcOffset += 4;
    }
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
    normalizeFullRgbaToChw(preReadRgba);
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

  // Letterbox non-640x640 sources and read back only the active rows (44% less work on 16:9)
  const ctx = getYoloContext();
  const scale = Math.min(
    YOLO_INPUT_SIZE / Math.max(1, bitmap.width),
    YOLO_INPUT_SIZE / Math.max(1, bitmap.height),
  );
  const targetWidth = Math.max(1, Math.round(bitmap.width * scale));
  const targetHeight = Math.max(1, Math.round(bitmap.height * scale));
  const offsetX = Math.floor((YOLO_INPUT_SIZE - targetWidth) / 2);
  const offsetY = Math.floor((YOLO_INPUT_SIZE - targetHeight) / 2);
  ctx.drawImage(bitmap, offsetX, offsetY, targetWidth, targetHeight);
  const { data } = ctx.getImageData(
    offsetX,
    offsetY,
    targetWidth,
    targetHeight,
  );
  normalizeRectRgbaToChw(data, {
    offsetX,
    offsetY,
    width: targetWidth,
    height: targetHeight,
  });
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

// Require meaningful gender evidence and scale confidence relative to body detection strength
function classifyAnchorGender(
  femaleScore: number,
  maleScore: number,
  bodyScore: number,
): { gender: "female" | "male" | "unknown"; genderScore: number } {
  const maxGender = Math.max(femaleScore, maleScore);
  if (maxGender < 0.12) return { gender: "unknown", genderScore: 0 };
  const probFemale = femaleScore / (femaleScore + maleScore);
  const evidence = clamp01(maxGender / Math.max(0.25, bodyScore));
  return {
    gender: probFemale >= 0.5 ? "female" : "male",
    genderScore: Math.min(0.99, Math.abs(probFemale - 0.5) * 2 * evidence),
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
function readBodyCandidate(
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
  const { gender, genderScore } = classifyAnchorGender(
    femaleScore,
    maleScore,
    bodyScore,
  );
  return { confidence, box, gender, genderScore, femaleScore, maleScore };
}

function readHeadCandidate(
  output: Float32Array,
  anchor: number,
  layout: YoloDecodeLayout,
): PersonDetection | undefined {
  const headScore = output.at((4 + CLASS_HEAD) * YOLO_ANCHORS + anchor) ?? 0;
  const faceScore = output.at((4 + CLASS_FACE) * YOLO_ANCHORS + anchor) ?? 0;
  const confidence = Math.max(headScore, faceScore);
  if (confidence < layout.scoreThreshold) return undefined;

  const box = decodeAnchorBox(output, anchor, layout);
  if (!box) return undefined;
  return {
    confidence,
    box,
    gender: "unknown",
    genderScore: 0,
    femaleScore: 0,
    maleScore: 0,
  };
}

// Retain stronger gender evidence when NMS merges high-IoU overlapping body anchors
function foldStrongerGender(
  target: PersonDetection,
  cand: PersonDetection,
): void {
  const candSum = (cand.femaleScore ?? 0) + (cand.maleScore ?? 0);
  const targetSum = (target.femaleScore ?? 0) + (target.maleScore ?? 0);
  if (candSum <= targetSum) return;
  const femaleScore = cand.femaleScore ?? 0;
  const maleScore = cand.maleScore ?? 0;
  const updated = classifyAnchorGender(
    femaleScore,
    maleScore,
    target.confidence,
  );
  target.femaleScore = femaleScore;
  target.maleScore = maleScore;
  target.gender = updated.gender;
  target.genderScore = updated.genderScore;
}

// Only merge gender from a near-duplicate anchor, never from a distinct nearby person
function isDuplicateAnchorBox(
  first: NormalizedBox,
  second: NormalizedBox,
): boolean {
  const cx = second.x + second.width / 2;
  const cy = second.y + second.height / 2;
  const areaRatio =
    (second.width * second.height) / (first.width * first.height);
  return (
    cx >= first.x &&
    cx <= first.x + first.width &&
    cy >= first.y &&
    cy <= first.y + first.height &&
    areaRatio >= 0.8 &&
    areaRatio <= 1.25
  );
}

function trySuppressCandidate(
  cand: PersonDetection,
  kept: readonly PersonDetection[],
  foldGender: boolean,
): boolean {
  for (const existing of kept) {
    const overlap = boxIou(existing.box, cand.box);
    if (overlap < YOLO_NMS_IOU) continue;
    if (
      foldGender &&
      overlap >= YOLO_CLUSTER_IOU &&
      isDuplicateAnchorBox(existing.box, cand.box)
    ) {
      foldStrongerGender(existing, cand);
    }
    return true;
  }
  return false;
}

function applyGreedyNms(
  candidates: readonly PersonDetection[],
  foldGender = false,
): PersonDetection[] {
  const sorted = candidates.toSorted((a, b) => b.confidence - a.confidence);
  const kept: PersonDetection[] = [];
  for (const cand of sorted) {
    if (trySuppressCandidate(cand, kept, foldGender)) continue;
    kept.push(cand);
    if (kept.length >= YOLO_MAX_PERSONS) break;
  }
  return kept;
}

function isBoxCenterCovered(
  inner: NormalizedBox,
  outers: readonly PersonDetection[],
): boolean {
  const cx = inner.x + inner.width * 0.5;
  const cy = inner.y + inner.height * 0.5;
  return outers.some(
    ({ box }) =>
      cx >= box.x &&
      cx <= box.x + box.width &&
      cy >= box.y &&
      cy <= box.y + box.height,
  );
}

// Decode raw [1, 38, 8400] YOLOv9-Wholebody34 predictions plus uncovered head/face fallbacks
export function decodeWholebody34Boxes(
  output: Float32Array,
  layout: YoloDecodeLayout,
): PersonDetection[] {
  const bodyCandidates: PersonDetection[] = [];
  const headCandidates: PersonDetection[] = [];
  for (let a = 0; a < YOLO_ANCHORS; a += 1) {
    const body = readBodyCandidate(output, a, layout);
    if (body) bodyCandidates.push(body);
    const head = readHeadCandidate(output, a, layout);
    if (head) headCandidates.push(head);
  }
  const kept = applyGreedyNms(bodyCandidates, true);
  if (kept.length >= YOLO_MAX_PERSONS || headCandidates.length === 0) {
    return kept;
  }

  // Emit uncovered head/face boxes as unknown so close-up talking heads are never missed
  for (const head of applyGreedyNms(headCandidates)) {
    if (kept.length >= YOLO_MAX_PERSONS) break;
    if (!isBoxCenterCovered(head.box, kept)) kept.push(head);
  }
  return kept;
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

// Reject malformed ONNX outputs instead of silently decoding wrong tensor offsets
function validateDetectorOutput(
  outputTensor: ort.Tensor | undefined,
): Float32Array {
  if (!outputTensor) throw new Error("Detector returned no output tensor");
  const dims = outputTensor.dims;
  if (
    dims.length !== 3 ||
    dims[0] !== 1 ||
    dims[1] !== 4 + 34 ||
    dims[2] !== YOLO_ANCHORS ||
    !(outputTensor.data instanceof Float32Array)
  ) {
    throw new Error(`Unexpected detector output shape: ${dims.join("x")}`);
  }
  return outputTensor.data;
}

// Detect body, head, female, and male boxes in a single MIT-licensed CNN forward pass
export async function detectPersonsYolo(
  bitmap: ImageBitmap | HTMLCanvasElement,
  minBoxRatio = YOLO_DEFAULT_MIN_BOX,
  preReadRgba?: Uint8ClampedArray,
  scoreThreshold = YOLO_DECODE_FLOOR,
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
    const data = validateDetectorOutput(outputTensor);
    const layout: YoloDecodeLayout = {
      ...prepared,
      minWidth: minBoxRatio,
      minHeight: minBoxRatio * 1.33,
      scoreThreshold,
    };
    return decodeWholebody34Boxes(data, layout);
  } finally {
    outputTensor?.dispose();
    prepared.tensor.dispose();
  }
}
