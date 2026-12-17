// Local WebGPU/WASM ORT inference engine combining SCRFD face, YOLO body, gender, and MobileNetV4 NSFW.

import { evaluateNsfw, evaluatePrediction } from "./classifier.ts";
import { INFERENCE_CACHE_LIMIT } from "./constants.ts";
import {
  detectFacesScrfd,
  getFaceDetectorSession,
  type ScrfdFaceDetection,
} from "./faceDetector.ts";
import {
  getFairFaceSession,
  verifyFemaleWithFairFace,
} from "./fairfaceVerifier.ts";
import { classifyFaceGenderAge, getGenderSession } from "./genderClassifier.ts";
import {
  classifyUpperBodyGender,
  getHeadGenderSession,
} from "./headGenderClassifier.ts";
import { LruCache } from "./lruCache.ts";
import { classifyNsfwOnnx, getNsfwSession } from "./nsfwClassifier.ts";
import {
  detectPersonsYolo,
  getPersonDetectorSession,
  type PersonDetection,
} from "./personDetector.ts";
import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  DetectedFaceSummary,
  GazeGuardSettings,
  NormalizedBox,
  NsfwScores,
  RawPrediction,
} from "./types.ts";

// LRU prediction cache and deduplication map for non-video media keys
export const predictionCache = new LruCache<string, RawPrediction>(
  INFERENCE_CACHE_LIMIT,
);
const partialCacheKeys = new Set<string>();
const inFlightRequests = new Map<string, Promise<RawPrediction>>();
let warmupPromise: Promise<void> | undefined;

export function markPartialPredictionKey(key: string): void {
  partialCacheKeys.add(key);
}

export function purgePartialPredictionKeys(): void {
  for (const key of partialCacheKeys) {
    predictionCache.delete(key);
  }
  partialCacheKeys.clear();
}

// Preload core ORT sessions once and lazy-warm heavier Stage-2 sessions in the background
export function warmUpInferenceEngine(): Promise<void> {
  warmupPromise ??= Promise.all([
    getNsfwSession(),
    getFaceDetectorSession(),
    getGenderSession(),
  ])
    .then(() => {
      void getPersonDetectorSession()
        .then(() => Promise.all([getFairFaceSession(), getHeadGenderSession()]))
        .catch(() => false);
    })
    .catch((error: unknown) => {
      warmupPromise = undefined;
      throw error;
    });
  return warmupPromise;
}

interface LetterboxLayout {
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function toRawNormalizedBox(
  box: readonly [number, number, number, number],
  layout: LetterboxLayout,
): NormalizedBox {
  const x = clamp01((box[0] - layout.offsetX) / layout.targetWidth);
  const y = clamp01((box[1] - layout.offsetY) / layout.targetHeight);
  const right = clamp01(
    (box[0] + box[2] - layout.offsetX) / layout.targetWidth,
  );
  const bottom = clamp01(
    (box[1] + box[3] - layout.offsetY) / layout.targetHeight,
  );
  return {
    x,
    y,
    width: Math.max(0.01, right - x),
    height: Math.max(0.01, bottom - y),
  };
}

// Expand unmatched face box downward and outward to cover torso and shoulders
export function expandFaceToBodyBox(face: NormalizedBox): NormalizedBox {
  const x = clamp01(face.x - face.width * 0.85);
  const y = clamp01(face.y - face.height * 0.35);
  const right = clamp01(face.x + face.width * 1.85);
  const bottom = clamp01(face.y + face.height * 6.5);
  return {
    x,
    y,
    width: Math.max(0.04, right - x),
    height: Math.max(0.06, bottom - y),
  };
}

function findMatchingPersonIndex(
  face: NormalizedBox,
  persons: readonly PersonDetection[],
): number {
  const fcx = face.x + face.width / 2;
  const fcy = face.y + face.height / 2;
  let bestIdx = -1;
  let bestScore = 0;

  for (const [idx, person] of persons.entries()) {
    const p = person.box;
    const padX = p.width * 0.08;
    const padY = p.height * 0.08;
    const contains =
      fcx >= p.x - padX &&
      fcx <= p.x + p.width + padX &&
      fcy >= p.y - padY &&
      fcy <= p.y + p.height * 0.55;
    if (!contains) continue;

    // Prefer tightest containing person box near the upper body
    const areaScore = 1 / Math.max(0.01, p.width * p.height);
    if (areaScore > bestScore) {
      bestScore = areaScore;
      bestIdx = idx;
    }
  }
  return bestIdx;
}

interface SummarizeInput {
  bitmap: ImageBitmap;
  scrfdFaces: readonly ScrfdFaceDetection[];
  scrfdCanvas: HTMLCanvasElement;
  persons: readonly PersonDetection[];
  layout: LetterboxLayout;
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
}

// Merge two normalized boxes so hair and head never peek above a person box
function unionBoxes(a: NormalizedBox, b: NormalizedBox): NormalizedBox {
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  const right = Math.max(a.x + a.width, b.x + b.width);
  const bottom = Math.max(a.y + a.height, b.y + b.height);
  return { x, y, width: right - x, height: bottom - y };
}

function isHeadlessAllowed(
  nsfw: NsfwScores,
  settings: GazeGuardSettings,
): boolean {
  return (
    settings.strictness >= 0.75 ||
    (settings.blurFemaleFaces && inputBothGenders(settings)) ||
    nsfw.sexy + nsfw.porn + nsfw.hentai >= 0.2
  );
}

function inputBothGenders(settings: GazeGuardSettings): boolean {
  return settings.blurFemaleFaces && settings.blurMaleFaces;
}

interface UnclaimedPersonContext {
  bitmap: ImageBitmap;
  persons: readonly PersonDetection[];
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
  claimed: Set<number>;
  summaries: DetectedFaceSummary[];
}

const MAX_UPPER_BODY_CHECKS = 6;

// Classify unclaimed person boxes via upper-body ResNet-50 so back-turned and occluded females are caught
async function addUnclaimedPersons(ctx: UnclaimedPersonContext): Promise<void> {
  const allowHeadless = isHeadlessAllowed(ctx.nsfw, ctx.settings);
  const needsGender =
    ctx.settings.blurFemaleFaces || ctx.settings.blurMaleFaces;
  let upperChecks = 0;

  for (const [idx, person] of ctx.persons.entries()) {
    if (ctx.claimed.has(idx)) continue;
    if (needsGender && upperChecks < MAX_UPPER_BODY_CHECKS) {
      upperChecks += 1;
      const upper = await classifyUpperBodyGender(ctx.bitmap, person.box);
      ctx.summaries.push({
        confidence: person.confidence,
        gender: upper.gender,
        genderScore: upper.genderScore,
        age: 25,
        boxAreaRatio: person.box.width * person.box.height,
        box: person.box,
      });
      continue;
    }
    if (!allowHeadless) continue;
    ctx.summaries.push({
      confidence: person.confidence,
      gender: "unknown",
      genderScore: 0.04,
      age: 25,
      boxAreaRatio: person.box.width * person.box.height,
      box: person.box,
    });
  }
}

// Classify multiple bitmaps sequentially on the shared MobileNetV4 ONNX session
export async function classifyNsfwBatch(
  bitmaps: readonly ImageBitmap[],
): Promise<NsfwScores[]> {
  const scores: NsfwScores[] = [];
  for (const bitmap of bitmaps) {
    scores.push(await classifyNsfwOnnx(bitmap));
  }
  return scores;
}

interface ResolvedDemographic {
  gender: "female" | "male" | "unknown";
  genderScore: number;
  age: number;
  usedFairFace: boolean;
}

// Run fast 5-point aligned genderage first, then verify non-female hits with FairFace
async function resolveFaceDemographics(
  scrfdCanvas: HTMLCanvasElement,
  face: ScrfdFaceDetection,
  settings: GazeGuardSettings,
  allowFairFace = true,
): Promise<ResolvedDemographic> {
  const prediction = await classifyFaceGenderAge(
    scrfdCanvas,
    face.box,
    face.keypoints,
  );

  // Re-verify ambiguous non-female faces using 5-point aligned FairFace
  if (
    allowFairFace &&
    settings.blurFemaleFaces &&
    !settings.blurMaleFaces &&
    prediction.gender !== "female" &&
    prediction.genderScore < 0.92
  ) {
    const isFemale = await verifyFemaleWithFairFace(
      scrfdCanvas,
      face.keypoints,
    );
    if (isFemale) {
      return {
        ...prediction,
        gender: "female",
        genderScore: 0.78,
        usedFairFace: true,
      };
    }
    return { ...prediction, usedFairFace: true };
  }
  return { ...prediction, usedFairFace: false };
}

async function resolveAllFaceDemographics(
  scrfdCanvas: HTMLCanvasElement,
  faces: readonly ScrfdFaceDetection[],
  settings: GazeGuardSettings,
  needsGender: boolean,
): Promise<ResolvedDemographic[]> {
  const demographics: ResolvedDemographic[] = [];
  let fairFaceCalls = 0;
  let femaleCount = 0;

  for (const face of faces) {
    if (!needsGender) {
      demographics.push({
        gender: "unknown",
        genderScore: 0,
        age: 0,
        usedFairFace: false,
      });
      continue;
    }

    // Cap FairFace calls on dense multi-face collages once female targets are confirmed
    const allowFairFace = !(
      faces.length >= 6 &&
      femaleCount >= 2 &&
      fairFaceCalls >= 2
    );
    const result = await resolveFaceDemographics(
      scrfdCanvas,
      face,
      settings,
      allowFairFace,
    );
    if (result.gender === "female") femaleCount += 1;
    if (result.usedFairFace) fairFaceCalls += 1;
    demographics.push(result);
  }
  return demographics;
}

// Combine SCRFD face boxes, 5-point aligned gender/age, and YOLOv10n full-body regions
async function summarizeFacesAndBodies(
  input: SummarizeInput,
): Promise<DetectedFaceSummary[]> {
  const needsGender = input.scrfdFaces.length > 0;
  const rawFaces = input.scrfdFaces.map((face) => ({
    face,
    rawBox: toRawNormalizedBox(face.box, input.layout),
  }));
  const demographics = await resolveAllFaceDemographics(
    input.scrfdCanvas,
    input.scrfdFaces,
    input.settings,
    needsGender,
  );
  const persons = input.persons;

  const claimed = new Set<number>();
  const summaries: DetectedFaceSummary[] = [];

  for (const [idx, { face, rawBox }] of rawFaces.entries()) {
    const prediction = demographics.at(idx) ?? {
      gender: "unknown" as const,
      genderScore: 0,
      age: 0,
    };
    const boxAreaRatio = rawBox.width * rawBox.height;
    const personIdx = findMatchingPersonIndex(rawBox, persons);
    const matchedPerson = personIdx >= 0 ? persons.at(personIdx) : undefined;
    if (personIdx >= 0) claimed.add(personIdx);

    const paddedFace: NormalizedBox = {
      x: clamp01(rawBox.x - rawBox.width * 0.25),
      y: clamp01(rawBox.y - rawBox.height * 0.55),
      width: Math.min(1, rawBox.width * 1.5),
      height: Math.min(1, rawBox.height * 1.8),
    };
    summaries.push({
      confidence: face.confidence,
      gender: prediction.gender,
      genderScore: prediction.genderScore,
      age: prediction.age,
      boxAreaRatio,
      box: matchedPerson
        ? unionBoxes(matchedPerson.box, paddedFace)
        : expandFaceToBodyBox(rawBox),
    });
  }

  // Classify unclaimed person detections via upper-body ResNet-50
  await addUnclaimedPersons({
    bitmap: input.bitmap,
    persons,
    nsfw: input.nsfw,
    settings: input.settings,
    claimed,
    summaries,
  });
  return summaries;
}

interface NativeBase64 {
  fromBase64?: (value: string) => Uint8Array<ArrayBuffer>;
}

function decodeBase64(source: string): Uint8Array<ArrayBuffer> {
  const nativeFromBase64 = (Uint8Array as unknown as NativeBase64).fromBase64;
  if (nativeFromBase64) {
    return nativeFromBase64.call(Uint8Array, source);
  }

  const binary = atob(source);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    const code = binary.codePointAt(i) ?? 0;
    bytes[i + 0] = code;
  }
  return bytes;
}

function isAllowedMediaUrl(url: string): boolean {
  return (
    url.startsWith("https:") ||
    url.startsWith("http:") ||
    url.startsWith("data:") ||
    url.startsWith("blob:")
  );
}

// Decode data URLs directly via atob+Blob to skip Fetch IPC, falling back to fetch for remote URLs
export async function decodeMediaBitmap(
  request: AnalyzeMediaRequest,
): Promise<ImageBitmap> {
  const sourceUrl = request.dataUrl ?? request.src;
  if (!isAllowedMediaUrl(sourceUrl)) {
    throw new Error("Unsupported media URL scheme");
  }
  if (sourceUrl.startsWith("data:")) {
    const commaIdx = sourceUrl.indexOf(",");
    if (commaIdx !== -1 && sourceUrl.slice(0, commaIdx).includes(";base64")) {
      const header = sourceUrl.slice(5, commaIdx);
      const rawMime = header.split(";")[0];
      const mimeType = rawMime && rawMime.length > 0 ? rawMime : "image/jpeg";
      const bytes = decodeBase64(sourceUrl.slice(commaIdx + 1));
      return createImageBitmap(new Blob([bytes], { type: mimeType }));
    }
  }
  const response = await fetch(sourceUrl, {
    signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) {
    throw new Error(
      `Media fetch failed with status ${String(response.status)}`,
    );
  }
  const blob = await response.blob();
  return createImageBitmap(blob);
}

function shouldSkipFaceSummary(
  nsfw: NsfwScores,
  faceCount: number,
  personCount: number,
  settings: GazeGuardSettings,
): boolean {
  const needsFaces = settings.blurFemaleFaces || settings.blurMaleFaces;
  if (!needsFaces) return true;
  if (faceCount > 0 || personCount > 0) return false;
  const nsfwMatched =
    settings.blurNsfw && evaluateNsfw(nsfw, settings.strictness).matched;
  return nsfwMatched || nsfw.drawing >= 0.7;
}

async function runInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<RawPrediction> {
  // Decode image bitmap and ensure ORT sessions are warmed before entering serialized queue
  const [, bitmap] = await Promise.all([
    warmUpInferenceEngine(),
    decodeMediaBitmap(request),
  ]);

  return serializeInference(async () => {
    try {
      const needsPeople = settings.blurFemaleFaces || settings.blurMaleFaces;
      const [nsfw, scrfdResult, persons] = await Promise.all([
        classifyNsfwOnnx(bitmap),
        detectFacesScrfd(bitmap),
        needsPeople ? detectPersonsYolo(bitmap) : Promise.resolve([]),
      ]);

      if (
        shouldSkipFaceSummary(
          nsfw,
          scrfdResult.faces.length,
          persons.length,
          settings,
        )
      ) {
        if (!needsPeople && request.mediaKind !== "video") {
          markPartialPredictionKey(request.key);
        }
        return { nsfw, faces: [] };
      }

      const faces = await summarizeFacesAndBodies({
        bitmap,
        scrfdFaces: scrfdResult.faces,
        scrfdCanvas: scrfdResult.canvas,
        persons,
        layout: scrfdResult.layout,
        nsfw,
        settings,
      });
      return { nsfw, faces };
    } finally {
      bitmap.close();
    }
  });
}

let inferenceLock: Promise<unknown> = Promise.resolve();

// Serialize ML inference so shared SCRFD/YOLO/gender canvases never overlap across requests
export function serializeInference<T>(task: () => Promise<T>): Promise<T> {
  const result = inferenceLock.then(task);
  inferenceLock = result.catch(() => false);
  return result;
}

// Analyze a media payload with LRU caching and in-flight deduplication
export async function analyzeMediaPayload(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<AnalyzeMediaResponse> {
  const startedAt = performance.now();
  const cacheable = request.mediaKind !== "video";

  if (cacheable) {
    const cachedRaw = predictionCache.get(request.key);
    if (cachedRaw) {
      return {
        ok: true,
        decision: evaluatePrediction(cachedRaw, settings),
        raw: cachedRaw,
        cached: true,
        latencyMs: Math.round(performance.now() - startedAt),
      };
    }
  }

  try {
    let pending = cacheable ? inFlightRequests.get(request.key) : undefined;
    if (!pending) {
      pending = runInference(request, settings).finally(() => {
        if (cacheable) inFlightRequests.delete(request.key);
      });
      if (cacheable) inFlightRequests.set(request.key, pending);
    }

    const raw = await pending;
    if (cacheable) {
      predictionCache.set(request.key, raw);
    }

    return {
      ok: true,
      decision: evaluatePrediction(raw, settings),
      raw,
      cached: false,
      latencyMs: Math.round(performance.now() - startedAt),
    };
  } catch (error) {
    // Return a safe non-blurring fallback on decode or network errors
    const message = error instanceof Error ? error.message : String(error);
    console.warn("GazeGuard inference error:", message);
    return {
      ok: false,
      decision: { shouldBlur: false, reason: "error", confidence: 0 },
      cached: false,
      latencyMs: Math.round(performance.now() - startedAt),
      error: message,
    };
  }
}
