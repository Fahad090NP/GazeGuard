// Local WebGPU/WASM ORT inference engine combining SCRFD, GenderAge, MobileNetV4, and YOLOv10n.

import {
  evaluateFaces,
  evaluateNsfw,
  evaluatePrediction,
} from "./classifier.ts";
import {
  INFERENCE_CACHE_LIMIT,
  INFERENCE_TIMEOUT_MS,
  SCRFD_SINGLE_SIZE,
  SCRFD_VIDEO_SIZE,
} from "./constants.ts";
import {
  detectFacesScrfd,
  getFaceDetectorSession,
  type ScrfdFaceDetection,
} from "./faceDetector.ts";
import {
  classifyFaceBatchGenderAge,
  getGenderSession,
  hasWebGpu,
} from "./genderClassifier.ts";
import {
  buildFaceHeadCrop,
  buildUpperBodyCrop,
  classifyHeadBatchGender,
  getHeadGenderSession,
  type HeadCropRect,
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

// Neutral fallback scores used when NSFW checks are skipped or disabled
export const ZERO_NSFW: NsfwScores = {
  drawing: 0,
  hentai: 0,
  neutral: 1,
  porn: 0,
  sexy: 0,
};

// LRU prediction cache and shared in-flight deduplication map for non-video media keys
export const predictionCache = new LruCache<string, RawPrediction>(
  INFERENCE_CACHE_LIMIT,
);
export const inFlightRequests = new Map<string, Promise<RawPrediction>>();
const partialCacheKeys = new Set<string>();
const MAX_UPPER_BODY_CHECKS = 4;
const CPU_VIDEO_YOLO_INTERVAL = 5;

let warmupPromise: Promise<void> | undefined;
let cpuVideoYoloCounter = 0;
let cacheGeneration = 0;

export function getCacheGeneration(): number {
  return cacheGeneration;
}

export function markPartialPredictionKey(key: string): void {
  partialCacheKeys.add(key);
}

export function purgePartialPredictionKeys(): void {
  cacheGeneration += 1;
  for (const key of partialCacheKeys) {
    predictionCache.delete(key);
  }
  partialCacheKeys.clear();
}

// Preload core ORT sessions once and lazy-warm Stage-2 sessions in the background
export function warmUpInferenceEngine(): Promise<void> {
  warmupPromise ??= Promise.all([
    getFaceDetectorSession(),
    getGenderSession(),
    getNsfwSession(),
  ])
    .then(() => {
      void getHeadGenderSession()
        .then(() => getPersonDetectorSession())
        .catch((error: unknown) => {
          console.warn("inference: secondary model warmup failed", error);
          return false;
        });
    })
    .catch((error: unknown) => {
      warmupPromise = undefined;
      throw error;
    });
  return warmupPromise;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

export interface LetterboxLayout {
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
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

function toBitmapKeypoints(
  keypoints: readonly (readonly [number, number])[],
  layout: LetterboxLayout,
  bitmap: ImageBitmap,
): readonly (readonly [number, number])[] {
  return keypoints.map(([kx, ky]) => [
    clamp01((kx - layout.offsetX) / layout.targetWidth) * bitmap.width,
    clamp01((ky - layout.offsetY) / layout.targetHeight) * bitmap.height,
  ]);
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

// Merge two normalized boxes so hair and head never peek above a person box
export function unionBoxes(a: NormalizedBox, b: NormalizedBox): NormalizedBox {
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  const right = Math.max(a.x + a.width, b.x + b.width);
  const bottom = Math.max(a.y + a.height, b.y + b.height);
  return { x, y, width: right - x, height: bottom - y };
}

export function padFaceBox(face: NormalizedBox): NormalizedBox {
  return {
    x: clamp01(face.x - face.width * 0.25),
    y: clamp01(face.y - face.height * 0.55),
    width: Math.min(1, face.width * 1.5),
    height: Math.min(1, face.height * 1.8),
  };
}

export function findMatchingPersonIndex(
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
      fcy <= p.y + p.height * 0.58;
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

// Fuse fast InsightFace genderage probability with 92.7%-accurate MobileNetV4 FairFace probability
export function fuseGenderProbabilities(
  gaProbFemale: number,
  headProbFemale: number,
): { gender: "female" | "male"; genderScore: number; probFemale: number } {
  const probFemale = clamp01(gaProbFemale * 0.35 + headProbFemale * 0.65);
  const gender: "female" | "male" = probFemale >= 0.48 ? "female" : "male";
  const rawScore = Math.min(0.99, Math.abs(probFemale - 0.5) * 2);
  const genderScore = gender === "female" ? Math.max(rawScore, 0.12) : rawScore;
  return { gender, genderScore, probFemale };
}

// Decide whether a fast genderage prediction is uncertain enough to warrant MobileNetV4 verification
export function shouldVerifyFaceWithHead(
  probFemale: number,
  settings: GazeGuardSettings,
): boolean {
  if (settings.blurFemaleFaces && settings.blurMaleFaces) return false;
  if (settings.blurFemaleFaces) {
    const upperBound = settings.strictness >= 0.75 ? 0.85 : 0.72;
    return probFemale > 0.04 && probFemale < upperBound;
  }
  if (settings.blurMaleFaces) {
    return probFemale > 0.28 && probFemale < 0.96;
  }
  return false;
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

function toPixelFaceBox(
  box: NormalizedBox,
  bitmap: ImageBitmap,
): readonly [number, number, number, number] {
  return [
    box.x * bitmap.width,
    box.y * bitmap.height,
    box.width * bitmap.width,
    box.height * bitmap.height,
  ];
}

interface FaceStageResult {
  rawBoxes: NormalizedBox[];
  summaries: DetectedFaceSummary[];
}

// Build final face summaries combining genderage age/prob with MobileNetV4 FairFace fusion
function buildFaceSummaries(input: {
  scrfdFaces: readonly ScrfdFaceDetection[];
  rawBoxes: readonly NormalizedBox[];
  gaPredictions: readonly {
    gender: "male" | "female";
    genderScore: number;
    probFemale: number;
    age: number;
  }[];
  headByIndex: ReadonlyMap<number, number>;
}): DetectedFaceSummary[] {
  return input.scrfdFaces.map((face, idx): DetectedFaceSummary => {
    const normBox = input.rawBoxes.at(idx) ?? {
      x: 0,
      y: 0,
      width: 0.1,
      height: 0.1,
    };
    const ga = input.gaPredictions.at(idx);
    const headProb = input.headByIndex.get(idx);
    const resolved =
      ga && headProb !== undefined
        ? fuseGenderProbabilities(ga.probFemale, headProb)
        : ga;

    return {
      confidence: face.confidence,
      gender: resolved?.gender ?? "unknown",
      genderScore: resolved?.genderScore ?? 0,
      age: ga?.age ?? 0,
      boxAreaRatio: normBox.width * normBox.height,
      box: expandFaceToBodyBox(normBox),
    };
  });
}

// Classify all detected faces from the full-resolution bitmap using batched GenderAge + MobileNetV4
async function classifyDetectedFaces(
  bitmap: ImageBitmap,
  scrfdFaces: readonly ScrfdFaceDetection[],
  layout: LetterboxLayout,
  settings: GazeGuardSettings,
): Promise<FaceStageResult> {
  if (scrfdFaces.length === 0) return { rawBoxes: [], summaries: [] };

  const rawBoxes = scrfdFaces.map((face) =>
    toRawNormalizedBox(face.box, layout),
  );
  const gaItems = scrfdFaces.map((face, idx) => {
    const normBox = rawBoxes.at(idx) ?? { x: 0, y: 0, width: 1, height: 1 };
    return {
      source: bitmap,
      box: toPixelFaceBox(normBox, bitmap),
      keypoints: toBitmapKeypoints(face.keypoints, layout, bitmap),
    };
  });

  const gaPredictions = await classifyFaceBatchGenderAge(gaItems);
  const headIndices: number[] = [];
  const headCrops: HeadCropRect[] = [];

  for (const [idx, ga] of gaPredictions.entries()) {
    const normBox = rawBoxes.at(idx);
    if (!normBox || !shouldVerifyFaceWithHead(ga.probFemale, settings)) {
      continue;
    }
    headIndices.push(idx);
    const face = scrfdFaces.at(idx);
    headCrops.push(
      buildFaceHeadCrop(
        bitmap,
        toPixelFaceBox(normBox, bitmap),
        face ? toBitmapKeypoints(face.keypoints, layout, bitmap) : undefined,
      ),
    );
  }

  // Batch all borderline faces into one WebGPU/WASM MobileNetV4 FairFace call
  const headResults = await classifyHeadBatchGender(headCrops);
  const headByIndex = new Map<number, number>();
  for (const [pos, faceIdx] of headIndices.entries()) {
    const head = headResults.at(pos);
    if (head) headByIndex.set(faceIdx, head.femaleProb);
  }

  return {
    rawBoxes,
    summaries: buildFaceSummaries({
      scrfdFaces,
      rawBoxes,
      gaPredictions,
      headByIndex,
    }),
  };
}

// Decide whether overflow unclaimed persons beyond upper-body cap should pass as unknown
function isHeadlessAllowed(
  nsfw: NsfwScores,
  settings: GazeGuardSettings,
): boolean {
  return (
    settings.strictness >= 0.75 ||
    (settings.blurFemaleFaces && settings.blurMaleFaces) ||
    nsfw.sexy + nsfw.porn + nsfw.hentai >= 0.2
  );
}

function appendRemainingUnclaimed(
  unclaimed: readonly PersonDetection[],
  nsfw: NsfwScores,
  settings: GazeGuardSettings,
  summaries: DetectedFaceSummary[],
): void {
  if (
    unclaimed.length <= MAX_UPPER_BODY_CHECKS ||
    !isHeadlessAllowed(nsfw, settings)
  ) {
    return;
  }
  for (const person of unclaimed.slice(MAX_UPPER_BODY_CHECKS)) {
    summaries.push({
      confidence: person.confidence,
      gender: "unknown",
      genderScore: 0.04,
      age: 25,
      boxAreaRatio: person.box.width * person.box.height,
      box: person.box,
    });
  }
}

function claimMatchedPersons(
  rawBoxes: readonly NormalizedBox[],
  persons: readonly PersonDetection[],
  summaries: DetectedFaceSummary[],
): Set<number> {
  const claimed = new Set<number>();
  for (const [idx, rawBox] of rawBoxes.entries()) {
    const personIdx = findMatchingPersonIndex(rawBox, persons);
    const matched = personIdx >= 0 ? persons.at(personIdx) : undefined;
    const summary = summaries.at(idx);
    if (personIdx >= 0 && matched && summary) {
      claimed.add(personIdx);
      summary.box = unionBoxes(matched.box, padFaceBox(rawBox));
    }
  }
  return claimed;
}

// Match faces to YOLOv10n bodies and batch-classify unclaimed persons via MobileNetV4 upper-body crops
async function enrichWithYoloPersons(input: {
  bitmap: ImageBitmap;
  rawBoxes: readonly NormalizedBox[];
  summaries: DetectedFaceSummary[];
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
}): Promise<void> {
  const persons = await detectPersonsYolo(input.bitmap);
  const claimed = claimMatchedPersons(input.rawBoxes, persons, input.summaries);
  const unclaimed = persons.filter((_, idx) => !claimed.has(idx));
  if (unclaimed.length === 0) return;

  const toCheck = unclaimed.slice(0, MAX_UPPER_BODY_CHECKS);
  const upperResults = await classifyHeadBatchGender(
    toCheck.map((person) => buildUpperBodyCrop(input.bitmap, person.box)),
  );
  for (const [idx, person] of toCheck.entries()) {
    const upper = upperResults.at(idx);
    input.summaries.push({
      confidence: person.confidence,
      gender: upper?.gender ?? "unknown",
      genderScore: upper?.genderScore ?? 0.04,
      age: 25,
      boxAreaRatio: person.box.width * person.box.height,
      box: person.box,
    });
  }
  appendRemainingUnclaimed(
    unclaimed,
    input.nsfw,
    input.settings,
    input.summaries,
  );
}

interface NativeBase64 {
  fromBase64?: (value: string) => Uint8Array<ArrayBuffer>;
}

// Decode base64 payloads using native Uint8Array.fromBase64 when supported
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

// Try authenticated fetch first for cookie-gated feeds, falling back to credential-free fetch
async function fetchMediaBlob(url: string): Promise<Blob> {
  try {
    const authed = await fetch(url, {
      credentials: "include",
      signal: AbortSignal.timeout(8000),
    });
    if (authed.ok) return await authed.blob();
  } catch {
    // Retry without credentials below for strict wildcard CORS origins
  }
  const anon = await fetch(url, {
    credentials: "omit",
    signal: AbortSignal.timeout(8000),
  });
  if (!anon.ok) {
    throw new Error(`Media fetch failed with status ${String(anon.status)}`);
  }
  return anon.blob();
}

// Decode data URLs directly via base64+Blob, falling back to authenticated fetch for remote URLs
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
  return createImageBitmap(await fetchMediaBlob(sourceUrl));
}

async function shouldRunYoloStage(input: {
  isVideo: boolean;
  nsfw: NsfwScores;
  faceCount: number;
  settings: GazeGuardSettings;
}): Promise<boolean> {
  if (input.settings.blurMode === "region") return true;
  if (input.settings.strictness < 0.45) return false;
  if (input.faceCount === 0 && input.nsfw.drawing >= 0.72) return false;
  if (!input.isVideo) return true;
  if (await hasWebGpu()) return true;

  // On CPU-only laptops, run heavy YOLO periodically so video stays responsive
  cpuVideoYoloCounter += 1;
  return cpuVideoYoloCounter % CPU_VIDEO_YOLO_INTERVAL === 0;
}

// Race inference against a bounded timeout and invoke onTimeout so queued tasks bail cleanly
export async function withInferenceTimeout<T>(
  task: Promise<T>,
  onTimeout?: () => void,
): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      onTimeout?.();
      reject(new Error("Inference timed out"));
    }, INFERENCE_TIMEOUT_MS);
  });
  try {
    return await Promise.race([task, timeout]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

function isFullModeFaceHit(
  summaries: readonly DetectedFaceSummary[],
  settings: GazeGuardSettings,
): boolean {
  return (
    settings.blurMode === "full" && evaluateFaces(summaries, settings).matched
  );
}

function isFullModeNsfwHit(
  nsfw: NsfwScores,
  settings: GazeGuardSettings,
): boolean {
  return (
    settings.blurMode === "full" &&
    settings.blurNsfw &&
    evaluateNsfw(nsfw, settings.strictness).matched
  );
}

async function runPersonInference(
  bitmap: ImageBitmap,
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<{ raw: RawPrediction; partial: boolean }> {
  const isVideo = request.mediaKind === "video";
  const scrfd = await detectFacesScrfd(
    bitmap,
    isVideo ? SCRFD_VIDEO_SIZE : SCRFD_SINGLE_SIZE,
  );
  const { rawBoxes, summaries } = await classifyDetectedFaces(
    bitmap,
    scrfd.faces,
    scrfd.layout,
    settings,
  );

  // Short-circuit NSFW and YOLO immediately in full-blur mode when a target face is already confirmed
  if (isFullModeFaceHit(summaries, settings)) {
    return { raw: { nsfw: ZERO_NSFW, faces: summaries }, partial: true };
  }

  const nsfw = settings.blurNsfw ? await classifyNsfwOnnx(bitmap) : ZERO_NSFW;
  if (isFullModeNsfwHit(nsfw, settings)) {
    return { raw: { nsfw, faces: summaries }, partial: true };
  }

  const runYolo = await shouldRunYoloStage({
    isVideo,
    nsfw,
    faceCount: summaries.length,
    settings,
  });
  if (runYolo) {
    await enrichWithYoloPersons({
      bitmap,
      rawBoxes,
      summaries,
      nsfw,
      settings,
    });
  }
  const skippedHead = settings.blurFemaleFaces && settings.blurMaleFaces;
  const partial = !settings.blurNsfw || !runYolo || skippedHead;
  return { raw: { nsfw, faces: summaries }, partial };
}

interface InferenceRunResult {
  raw: RawPrediction;
  partial: boolean;
}

// Run NSFW-only or full staged person/face/NSFW inference inside the serialized queue
async function runInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
  isCancelled: () => boolean,
): Promise<InferenceRunResult> {
  const [warmupOutcome, bitmapOutcome] = await Promise.allSettled([
    warmUpInferenceEngine(),
    decodeMediaBitmap(request),
  ]);
  if (warmupOutcome.status === "rejected") {
    if (bitmapOutcome.status === "fulfilled") bitmapOutcome.value.close();
    throw warmupOutcome.reason;
  }
  if (bitmapOutcome.status === "rejected") {
    throw bitmapOutcome.reason;
  }
  const bitmap = bitmapOutcome.value;

  return serializeInference(async () => {
    try {
      if (isCancelled()) {
        throw new Error("Inference cancelled after timeout");
      }
      const needsPeople = settings.blurFemaleFaces || settings.blurMaleFaces;
      if (!needsPeople) {
        const nsfw = settings.blurNsfw
          ? await classifyNsfwOnnx(bitmap)
          : ZERO_NSFW;
        return { raw: { nsfw, faces: [] }, partial: true };
      }
      return await runPersonInference(bitmap, request, settings);
    } finally {
      bitmap.close();
    }
  });
}

let inferenceLock: Promise<unknown> = Promise.resolve();

// Serialize ML inference so shared SCRFD/YOLO/gender canvases never overlap across requests
export function serializeInference<T>(task: () => Promise<T>): Promise<T> {
  const result = inferenceLock.then(task);
  inferenceLock = result.catch((error: unknown) => {
    console.warn("inference: serialized task failed", error);
    return false;
  });
  return result;
}

function startDeduplicatedInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
  cacheable: boolean,
): Promise<RawPrediction> {
  const existing = cacheable ? inFlightRequests.get(request.key) : undefined;
  if (existing) return existing;

  const startGen = cacheGeneration;
  let cancelled = false;
  const pending = withInferenceTimeout(
    runInference(request, settings, () => cancelled).then((res) => {
      if (cacheable && startGen === cacheGeneration) {
        if (res.partial) markPartialPredictionKey(request.key);
        predictionCache.set(request.key, res.raw);
      }
      return res.raw;
    }),
    () => {
      cancelled = true;
    },
  ).finally(() => {
    if (cacheable) inFlightRequests.delete(request.key);
  });
  if (cacheable) inFlightRequests.set(request.key, pending);
  return pending;
}

// Analyze a media payload with LRU caching, deduplication, generation checks, and timeout safety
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
    const raw = await startDeduplicatedInference(request, settings, cacheable);
    return {
      ok: true,
      decision: evaluatePrediction(raw, settings),
      raw,
      cached: false,
      latencyMs: Math.round(performance.now() - startedAt),
    };
  } catch (error) {
    // Return a safe fallback response on decode, timeout, or network errors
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
