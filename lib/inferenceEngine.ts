// Local WebGPU/WASM ORT inference engine with stage-bitmask caching, dHash, and priority scheduling.

import {
  evaluateFaces,
  evaluateNsfw,
  evaluatePrediction,
} from "./classifier.ts";
import {
  INFERENCE_TIMEOUT_MS,
  SCRFD_SINGLE_SIZE,
  SCRFD_VIDEO_SIZE,
  ZERO_NSFW,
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
import {
  PRIORITY_PREFETCH,
  PRIORITY_VIDEO,
  PRIORITY_VIEWPORT,
  scheduleInference,
  type ScheduleOptions,
} from "./inferenceScheduler.ts";
import { clamp01 } from "./math.ts";
import { decodeMediaBitmap } from "./mediaDecoder.ts";
import { classifyNsfwOnnx, getNsfwSession } from "./nsfwClassifier.ts"; // MobileNetV4 NSFW classifier
import {
  detectPersonsYolo,
  getPersonDetectorSession,
  type PersonDetection,
} from "./personDetector.ts";
import {
  buildFlightKey,
  type CachedPrediction,
  computeBitmapDHash,
  hydratePredictionStore,
  lookupPersistentDHash,
  lookupPersistentPrediction,
  predictionCache,
  STAGE_FACES,
  STAGE_HEAD_FEMALE,
  STAGE_HEAD_MALE,
  STAGE_HEAD_STRICT,
  STAGE_NSFW,
  STAGE_REGION_BOXES,
  STAGE_YOLO,
  storePrediction,
} from "./predictionStore.ts";
import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  DetectedFaceSummary,
  EngineStatus,
  GazeGuardSettings,
  NormalizedBox,
  NsfwScores,
} from "./types.ts";

export const inFlightRequests = new Map<string, Promise<CachedPrediction>>();
const MAX_UPPER_BODY_CHECKS = 4;
const CPU_VIDEO_YOLO_INTERVAL = 5;

let warmupPromise: Promise<void> | undefined;
let cpuVideoYoloCounter = 0;
let engineState: "loading" | "ready" | "error" = "loading";
let engineBackend: "webgpu" | "wasm" = "wasm";
let engineError: string | undefined;

export function getEngineStatus(): EngineStatus {
  return {
    status: engineState,
    backend: engineBackend,
    cacheSize: predictionCache.size,
    ...(engineError ? { error: engineError } : {}),
  };
}

// Preload core ORT sessions and hydrate L2 IndexedDB cache once on offscreen startup
export function warmUpInferenceEngine(): Promise<void> {
  warmupPromise ??= (async () => {
    engineState = "loading";
    engineError = undefined;
    engineBackend = (await hasWebGpu()) ? "webgpu" : "wasm";

    await Promise.all([
      hydratePredictionStore(),
      getFaceDetectorSession(),
      getGenderSession(),
      getNsfwSession(),
    ]);
    engineState = "ready";

    // Lazy-warm Stage-2 models in the background after core models are ready
    getHeadGenderSession()
      .then(() => getPersonDetectorSession())
      .catch((error: unknown) => {
        console.warn("inference: background stage-2 warmup failed", error);
      });
  })().catch((error: unknown) => {
    warmupPromise = undefined;
    engineState = "error";
    engineError = error instanceof Error ? error.message : String(error);
    throw error;
  });
  return warmupPromise;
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
  const x = clamp01(Math.min(a.x, b.x));
  const y = clamp01(Math.min(a.y, b.y));
  const right = clamp01(Math.max(a.x + a.width, b.x + b.width));
  const bottom = clamp01(Math.max(a.y + a.height, b.y + b.height));
  return {
    x,
    y,
    width: Math.max(0.01, right - x),
    height: Math.max(0.01, bottom - y),
  };
}

export function padFaceBox(face: NormalizedBox): NormalizedBox {
  const x = clamp01(face.x - face.width * 0.25);
  const y = clamp01(face.y - face.height * 0.55);
  const right = clamp01(face.x + face.width * 1.25);
  const bottom = clamp01(face.y + face.height * 1.25);
  return {
    x,
    y,
    width: Math.max(0.01, right - x),
    height: Math.max(0.01, bottom - y),
  };
}

function matchPersonByVerticalLimit(
  face: NormalizedBox,
  persons: readonly PersonDetection[],
  heightFraction: number,
  claimed: ReadonlySet<number>,
): number {
  const fcx = face.x + face.width / 2;
  const fcy = face.y + face.height / 2;
  let bestIdx = -1;
  let bestScore = 0;

  for (const [idx, person] of persons.entries()) {
    if (claimed.has(idx)) continue;
    const p = person.box;
    const padX = p.width * 0.08;
    const padY = p.height * 0.08;
    const contains =
      fcx >= p.x - padX &&
      fcx <= p.x + p.width + padX &&
      fcy >= p.y - padY &&
      fcy <= p.y + p.height * heightFraction;
    if (!contains) continue;

    const areaScore = 1 / Math.max(0.01, p.width * p.height);
    if (areaScore > bestScore) {
      bestScore = areaScore;
      bestIdx = idx;
    }
  }
  return bestIdx;
}

// Prefer upper-body containment, falling back to full-box containment for close-ups and seated poses
export function findMatchingPersonIndex(
  face: NormalizedBox,
  persons: readonly PersonDetection[],
  claimed: ReadonlySet<number> = new Set(),
): number {
  const upperMatch = matchPersonByVerticalLimit(face, persons, 0.58, claimed);
  if (upperMatch >= 0) return upperMatch;
  return matchPersonByVerticalLimit(face, persons, 1.05, claimed);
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

// Verify uncertain, small, or profile faces with MobileNetV4 FairFace while skipping clear extremes
export function shouldVerifyFaceWithHead(
  probFemale: number,
  settings: GazeGuardSettings,
  facePixelSize = 64,
): boolean {
  if (settings.blurFemaleFaces && settings.blurMaleFaces) return false;
  if (settings.blurFemaleFaces) {
    const upperBound = settings.strictness >= 0.75 ? 0.85 : 0.72;
    const lowerBound = facePixelSize < 44 ? 0.005 : 0.012;
    return probFemale > lowerBound && probFemale < upperBound;
  }
  if (settings.blurMaleFaces) {
    return probFemale > 0.28 && probFemale < 0.96;
  }
  return false;
}

// Compute the face-stage bitmask produced by running SCRFD + GenderAge + selective Head verification
export function computeFaceStageMask(settings: GazeGuardSettings): number {
  let mask = STAGE_FACES;
  if (settings.blurFemaleFaces && !settings.blurMaleFaces) {
    mask |= STAGE_HEAD_FEMALE;
    if (settings.strictness >= 0.75) mask |= STAGE_HEAD_STRICT;
  } else if (settings.blurMaleFaces && !settings.blurFemaleFaces) {
    mask |= STAGE_HEAD_MALE;
  }
  return mask;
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
    if (!normBox) continue;
    const pxBox = toPixelFaceBox(normBox, bitmap);
    const faceSize = Math.max(pxBox[2], pxBox[3]);
    if (!shouldVerifyFaceWithHead(ga.probFemale, settings, faceSize)) continue;
    headIndices.push(idx);
    const face = scrfdFaces.at(idx);
    headCrops.push(
      buildFaceHeadCrop(
        bitmap,
        pxBox,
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

// Pair SCRFD face detections with matching YOLOv10n person boxes
function claimMatchedPersons(
  rawBoxes: readonly NormalizedBox[],
  persons: readonly PersonDetection[],
  summaries: DetectedFaceSummary[],
): Set<number> {
  const claimed = new Set<number>();
  for (const [idx, rawBox] of rawBoxes.entries()) {
    const personIdx = findMatchingPersonIndex(rawBox, persons, claimed);
    const matched = personIdx >= 0 ? persons.at(personIdx) : undefined;
    const summary = summaries.at(idx);
    if (personIdx >= 0 && matched && summary) {
      claimed.add(personIdx);
      summary.box = unionBoxes(matched.box, padFaceBox(rawBox));
    }
  }
  return claimed;
}

// Match faces to YOLOv10n bodies and batch-classify prominence-ranked unclaimed persons
async function enrichWithYoloPersons(input: {
  bitmap: ImageBitmap;
  rawBoxes: readonly NormalizedBox[];
  summaries: DetectedFaceSummary[];
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
}): Promise<void> {
  const persons = await detectPersonsYolo(input.bitmap);
  const claimed = claimMatchedPersons(input.rawBoxes, persons, input.summaries);
  const unclaimed = persons
    .filter((_, idx) => !claimed.has(idx))
    .toSorted(
      (a, b) =>
        b.confidence * Math.sqrt(b.box.width * b.box.height) -
        a.confidence * Math.sqrt(a.box.width * a.box.height),
    );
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
  const timeout = Promise.withResolvers<never>();
  const timer = setTimeout(() => {
    onTimeout?.();
    timeout.reject(new Error("Inference timed out"));
  }, INFERENCE_TIMEOUT_MS);
  try {
    return await Promise.race([task, timeout.promise]);
  } finally {
    clearTimeout(timer);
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
): Promise<CachedPrediction> {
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
  let stagesRun = computeFaceStageMask(settings);

  // Short-circuit NSFW and YOLO immediately in full-blur mode when a target face is already confirmed
  if (isFullModeFaceHit(summaries, settings)) {
    return { raw: { nsfw: ZERO_NSFW, faces: summaries }, stagesRun };
  }

  const nsfw = settings.blurNsfw ? await classifyNsfwOnnx(bitmap) : ZERO_NSFW;
  if (settings.blurNsfw) stagesRun |= STAGE_NSFW;
  if (isFullModeNsfwHit(nsfw, settings)) {
    return { raw: { nsfw, faces: summaries }, stagesRun };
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
    stagesRun |= STAGE_YOLO | STAGE_REGION_BOXES;
  }
  return { raw: { nsfw, faces: summaries }, stagesRun };
}

function resolveScheduleOptions(
  request: AnalyzeMediaRequest,
  onDropped: () => void,
): ScheduleOptions {
  if (request.mediaKind === "video" || request.priority === "video") {
    return {
      priority: PRIORITY_VIDEO,
      ...(request.videoId ? { coalesceKey: request.videoId } : {}),
      onDropped,
    };
  }
  return {
    priority:
      request.priority === "near" ? PRIORITY_PREFETCH : PRIORITY_VIEWPORT,
  };
}

// Run NSFW-only or full staged inference using dHash lookup and priority scheduling
async function runInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
  isCancelled: () => boolean,
): Promise<CachedPrediction> {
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
  const cacheable = request.mediaKind !== "video";
  const dHash = cacheable ? computeBitmapDHash(bitmap) : undefined;

  // Only short-circuit protective dHash hits; clean verdicts require exact-model inference
  if (dHash) {
    const hashHit = await lookupPersistentDHash(dHash, settings);
    if (hashHit && evaluatePrediction(hashHit.raw, settings).shouldBlur) {
      bitmap.close();
      storePrediction(request.key, hashHit, dHash);
      return hashHit;
    }
  }

  const options = resolveScheduleOptions(request, () => {
    bitmap.close();
  });

  return scheduleInference(async () => {
    try {
      if (isCancelled()) {
        throw new Error("Inference cancelled after timeout");
      }
      const needsPeople = settings.blurFemaleFaces || settings.blurMaleFaces;
      const result = needsPeople
        ? await runPersonInference(bitmap, request, settings)
        : {
            raw: {
              nsfw: settings.blurNsfw
                ? await classifyNsfwOnnx(bitmap)
                : ZERO_NSFW,
              faces: [],
            },
            stagesRun: settings.blurNsfw ? STAGE_NSFW : 0,
          };
      if (cacheable) storePrediction(request.key, result, dHash);
      return result;
    } finally {
      bitmap.close();
    }
  }, options);
}

// Forward priority-aware scheduling helper for batchEngine reuse
export function serializeInference<T>(
  task: () => Promise<T>,
  options?: ScheduleOptions,
): Promise<T> {
  return scheduleInference(task, options);
}

function startDeduplicatedInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
  cacheable: boolean,
): Promise<CachedPrediction> {
  const flightKey = buildFlightKey(request.key, settings);
  const existing = cacheable ? inFlightRequests.get(flightKey) : undefined;
  if (existing) return existing;

  let cancelled = false;
  const pending = withInferenceTimeout(
    runInference(request, settings, () => cancelled),
    () => {
      cancelled = true;
    },
  ).finally(() => {
    if (cacheable) inFlightRequests.delete(flightKey);
  });
  if (cacheable) inFlightRequests.set(flightKey, pending);
  return pending;
}

// Construct a safe non-blurring error response for failed decode or inference slots
export function makeErrorResponse(
  error: string,
  startedAt: number,
): AnalyzeMediaResponse {
  return {
    ok: false,
    decision: { shouldBlur: false, reason: "error", confidence: 0 },
    cached: false,
    latencyMs: Math.round(performance.now() - startedAt),
    error,
  };
}

// Analyze a media payload with L1/L1.5/L2 caching, deduplication, and priority scheduling
export async function analyzeMediaPayload(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<AnalyzeMediaResponse> {
  const startedAt = performance.now();
  const cacheable = request.mediaKind !== "video";

  if (cacheable) {
    const cached = await lookupPersistentPrediction(request.key, settings);
    if (cached) {
      return {
        ok: true,
        decision: evaluatePrediction(cached.raw, settings),
        raw: cached.raw,
        stagesRun: cached.stagesRun,
        cached: true,
        latencyMs: Math.round(performance.now() - startedAt),
      };
    }
  }

  try {
    const entry = await startDeduplicatedInference(
      request,
      settings,
      cacheable,
    );
    return {
      ok: true,
      decision: evaluatePrediction(entry.raw, settings),
      raw: entry.raw,
      stagesRun: entry.stagesRun,
      cached: false,
      latencyMs: Math.round(performance.now() - startedAt),
    };
  } catch (error) {
    // Return a safe fallback response on decode, timeout, superseded frame, or network errors
    const message = error instanceof Error ? error.message : String(error);
    console.warn("GazeGuard inference error:", message);
    return makeErrorResponse(message, startedAt);
  }
}
