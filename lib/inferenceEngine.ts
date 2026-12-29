// Local WebGPU/WASM ORT inference engine with stage-bitmask caching, dHash, and priority scheduling.

// Centralized imports for ORT classifiers, scheduling, geometry, and multi-tier caching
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
import {
  classifyNsfwBatchOnnx,
  classifyNsfwOnnx,
  getNsfwSession,
} from "./nsfwClassifier.ts";
import {
  detectPersonsYolo,
  getPersonDetectorSession,
} from "./personDetector.ts";
import {
  appendRemainingUnclaimed,
  claimMatchedPersons,
  computeFaceStageMask,
  expandFaceToBodyBox,
  fuseGenderProbabilities,
  isNarrowProfileFace,
  MAX_UPPER_BODY_CHECKS,
  shouldVerifyFaceWithHead,
  toPixelFaceBox,
} from "./personGeometry.ts";
import {
  buildFlightKey,
  type CachedPrediction,
  computeBitmapDHash,
  hydratePredictionStore,
  isCachedPredictionSufficient,
  lookupPersistentDHashDetailed,
  lookupPersistentPrediction,
  predictionCache,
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

// Re-export shared geometry helpers for existing modules and unit tests
export {
  computeFaceStageMask,
  expandFaceToBodyBox,
  findMatchingPersonIndex,
  fuseGenderProbabilities,
  padFaceBox,
  shouldVerifyFaceWithHead,
  unionBoxes,
} from "./personGeometry.ts";

export const inFlightRequests = new Map<string, Promise<CachedPrediction>>();
const SCRFD_VIDEO_CPU_SIZE = 320;
const CPU_VIDEO_YOLO_INTERVAL = 5;
const MAX_VIDEO_YOLO_COUNTERS = 64;

let warmupPromise: Promise<void> | undefined;
const cpuVideoYoloCounters = new Map<string, number>();
let engineState: "loading" | "ready" | "error" = "loading";
let engineBackend: "webgpu" | "wasm" = "wasm";
let engineError: string | undefined;

export function getEngineStatus(): EngineStatus {
  return {
    status: engineState,
    backend: engineBackend,
    cacheSize: predictionCache.size,
    ...(engineError && { error: engineError }),
  };
}

// Clear a poisoned warmup state and re-run initialization on explicit user retry
export function retryInferenceWarmup(): Promise<void> {
  warmupPromise = undefined;
  return warmUpInferenceEngine();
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
    engineBackend = (await hasWebGpu()) ? "webgpu" : "wasm";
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

function toUnclampedNormBox(
  box: readonly [number, number, number, number],
  layout: LetterboxLayout,
): NormalizedBox {
  return {
    x: (box[0] - layout.offsetX) / layout.targetWidth,
    y: (box[1] - layout.offsetY) / layout.targetHeight,
    width: Math.max(0.01, box[2] / layout.targetWidth),
    height: Math.max(0.01, box[3] / layout.targetHeight),
  };
}

function clampNormBox(box: NormalizedBox): NormalizedBox {
  const x = clamp01(box.x);
  const y = clamp01(box.y);
  const right = clamp01(box.x + box.width);
  const bottom = clamp01(box.y + box.height);
  return {
    x,
    y,
    width: Math.max(0.01, right - x),
    height: Math.max(0.01, bottom - y),
  };
}

// Preserve unclamped landmarks so edge-cropped face crops stay centered on the real eye axis
function toBitmapKeypoints(
  keypoints: readonly (readonly [number, number])[],
  layout: LetterboxLayout,
  bitmap: ImageBitmap,
): readonly (readonly [number, number])[] {
  return keypoints.map(([kx, ky]) => [
    ((kx - layout.offsetX) / layout.targetWidth) * bitmap.width,
    ((ky - layout.offsetY) / layout.targetHeight) * bitmap.height,
  ]);
}

// Scale YOLOv10n person score threshold smoothly with strictness
export function resolveYoloThreshold(strictness: number): number {
  return Math.max(0.22, 0.36 - strictness * 0.14);
}

// Classify multiple bitmaps and all their crops in a single batched MobileNetV4 pass
export function classifyNsfwBatch(
  bitmaps: readonly ImageBitmap[],
): Promise<NsfwScores[]> {
  return classifyNsfwBatchOnnx(bitmaps);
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
  headByIndex: ReadonlyMap<number, { prob: number; uncertainCrop: boolean }>;
}): DetectedFaceSummary[] {
  return input.scrfdFaces.map((face, idx): DetectedFaceSummary => {
    const normBox = input.rawBoxes.at(idx) ?? {
      x: 0,
      y: 0,
      width: 0.1,
      height: 0.1,
    };
    const ga = input.gaPredictions.at(idx);
    const headEntry = input.headByIndex.get(idx);
    const resolved =
      ga && headEntry !== undefined
        ? fuseGenderProbabilities(
            ga.probFemale,
            headEntry.prob,
            headEntry.uncertainCrop,
          )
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

// Always run FairFace verification on gated borderline/profile faces so stagesRun stays honest
async function classifyDetectedFaces(
  bitmap: ImageBitmap,
  scrfdFaces: readonly ScrfdFaceDetection[],
  layout: LetterboxLayout,
  settings: GazeGuardSettings,
): Promise<FaceStageResult> {
  if (scrfdFaces.length === 0) return { rawBoxes: [], summaries: [] };

  const cropBoxes = scrfdFaces.map((face) =>
    toUnclampedNormBox(face.box, layout),
  );
  const rawBoxes = cropBoxes.map((box) => clampNormBox(box));
  const gaItems = scrfdFaces.map((face, idx) => {
    const cropBox = cropBoxes.at(idx) ?? { x: 0, y: 0, width: 1, height: 1 };
    return {
      source: bitmap,
      box: toPixelFaceBox(cropBox, bitmap),
      keypoints: toBitmapKeypoints(face.keypoints, layout, bitmap),
    };
  });

  const gaPredictions = await classifyFaceBatchGenderAge(gaItems);
  const headByIndex = new Map<
    number,
    { prob: number; uncertainCrop: boolean }
  >();
  const headTargets: { idx: number; uncertainCrop: boolean }[] = [];
  const headCrops: HeadCropRect[] = [];

  for (const [idx, ga] of gaPredictions.entries()) {
    const cropBox = cropBoxes.at(idx);
    const item = gaItems.at(idx);
    if (!cropBox || !item) continue;
    const pxBox = toPixelFaceBox(cropBox, bitmap);
    const faceSize = Math.max(pxBox[2], pxBox[3]);
    const profile = isNarrowProfileFace(item.keypoints, pxBox[2]);
    if (!shouldVerifyFaceWithHead(ga.probFemale, settings, faceSize, profile)) {
      continue;
    }
    headTargets.push({ idx, uncertainCrop: profile || faceSize < 48 });
    headCrops.push(buildFaceHeadCrop(bitmap, pxBox, item.keypoints));
  }

  // Batch all borderline faces into one WebGPU/WASM MobileNetV4 FairFace call
  const headResults = await classifyHeadBatchGender(headCrops);
  for (const [pos, target] of headTargets.entries()) {
    const head = headResults.at(pos);
    if (head) {
      headByIndex.set(target.idx, {
        prob: head.femaleProb,
        uncertainCrop: target.uncertainCrop,
      });
    }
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

// Match faces to YOLOv10n bodies and batch-classify prominence-ranked unclaimed persons
async function enrichWithYoloPersons(input: {
  bitmap: ImageBitmap;
  rawBoxes: readonly NormalizedBox[];
  summaries: DetectedFaceSummary[];
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
}): Promise<void> {
  const persons = await detectPersonsYolo(
    input.bitmap,
    0.03,
    undefined,
    resolveYoloThreshold(input.settings.strictness),
  );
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
  appendRemainingUnclaimed({
    unclaimed,
    nsfw: input.nsfw,
    settings: input.settings,
    summaries: input.summaries,
  });
}

// Bound per-video CPU YOLO pacing counters across long-running tabs
function bumpVideoYoloCounter(videoId: string): number {
  if (
    !cpuVideoYoloCounters.has(videoId) &&
    cpuVideoYoloCounters.size >= MAX_VIDEO_YOLO_COUNTERS
  ) {
    const firstKey = cpuVideoYoloCounters.keys().next().value;
    if (firstKey !== undefined) cpuVideoYoloCounters.delete(firstKey);
  }
  const next = (cpuVideoYoloCounters.get(videoId) ?? 0) + 1;
  cpuVideoYoloCounters.set(videoId, next);
  return next;
}

function shouldSkipDrawingYolo(
  nsfw: NsfwScores,
  faceCount: number,
  strictness: number,
): boolean {
  return faceCount === 0 && nsfw.drawing >= 0.72 && strictness < 0.75;
}

function shouldSkipRegionYoloOnCpu(input: {
  isVideo: boolean;
  bitmapMaxDim: number;
  summaries: readonly DetectedFaceSummary[];
  settings: GazeGuardSettings;
}): boolean {
  const hasConfirmedFace = evaluateFaces(
    input.summaries,
    input.settings,
  ).matched;
  if (!hasConfirmedFace) return false;
  const hasLargeFace = input.summaries.some(
    (face) => face.boxAreaRatio >= 0.25,
  );
  return input.isVideo || hasLargeFace || input.bitmapMaxDim <= 180;
}

function shouldRunRegionYolo(
  input: {
    isVideo: boolean;
    videoId?: string;
    bitmapMaxDim: number;
    summaries: readonly DetectedFaceSummary[];
    settings: GazeGuardSettings;
  },
  useWebGpu: boolean,
): boolean {
  if (useWebGpu) return true;
  if (shouldSkipRegionYoloOnCpu(input)) return false;

  // Pace heavy CPU YOLO on clean video frames too so Smart Region never collapses to 0.4 FPS
  return (
    !input.isVideo ||
    bumpVideoYoloCounter(input.videoId ?? "default") %
      CPU_VIDEO_YOLO_INTERVAL ===
      0
  );
}

async function shouldRunYoloStage(input: {
  isVideo: boolean;
  videoId?: string;
  bitmapMaxDim: number;
  nsfw: NsfwScores;
  summaries: readonly DetectedFaceSummary[];
  settings: GazeGuardSettings;
}): Promise<boolean> {
  // NSFW already blurs the whole element in both full and region modes
  if (
    input.settings.blurNsfw &&
    evaluateNsfw(input.nsfw, input.settings.strictness).matched
  ) {
    return false;
  }
  const useWebGpu = await hasWebGpu();
  if (input.settings.blurMode === "region") {
    return shouldRunRegionYolo(input, useWebGpu);
  }
  if (
    input.settings.strictness < 0.45 ||
    shouldSkipDrawingYolo(
      input.nsfw,
      input.summaries.length,
      input.settings.strictness,
    )
  ) {
    return false;
  }
  if (useWebGpu || !input.isVideo) return true;

  // On CPU-only laptops, pace heavy YOLO per video so multiple streams stay predictable
  const count = bumpVideoYoloCounter(input.videoId ?? "default");
  return count % CPU_VIDEO_YOLO_INTERVAL === 0;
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

async function runPersonInference(
  bitmap: ImageBitmap,
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<CachedPrediction> {
  const isVideo = request.mediaKind === "video";
  let scrfdSize = SCRFD_SINGLE_SIZE;
  if (isVideo) {
    scrfdSize = (await hasWebGpu()) ? SCRFD_VIDEO_SIZE : SCRFD_VIDEO_CPU_SIZE;
  }
  const scrfd = await detectFacesScrfd(bitmap, scrfdSize);
  const { rawBoxes, summaries } = await classifyDetectedFaces(
    bitmap,
    scrfd.faces,
    scrfd.layout,
    settings,
  );
  let stagesRun = computeFaceStageMask(settings);

  // Short-circuit NSFW and YOLO immediately in full-blur mode when a target face is already confirmed
  if (
    settings.blurMode === "full" &&
    evaluateFaces(summaries, settings).matched
  ) {
    return { raw: { nsfw: ZERO_NSFW, faces: summaries }, stagesRun };
  }

  const nsfw = settings.blurNsfw ? await classifyNsfwOnnx(bitmap) : ZERO_NSFW;
  if (settings.blurNsfw) stagesRun |= STAGE_NSFW;

  const runYolo = await shouldRunYoloStage({
    isVideo,
    ...(request.videoId && { videoId: request.videoId }),
    bitmapMaxDim: Math.max(bitmap.width, bitmap.height),
    nsfw,
    summaries,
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
      ...(request.videoId && { coalesceKey: request.videoId }),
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

  // Only persist exact dHash hits; near matches return transiently to avoid transitive drift
  if (dHash) {
    const hashHit = await lookupPersistentDHashDetailed(dHash, settings);
    if (hashHit && evaluatePrediction(hashHit.entry.raw, settings).shouldBlur) {
      bitmap.close();
      if (hashHit.exact) {
        storePrediction(request.key, hashHit.entry, dHash);
      }
      return hashHit.entry;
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

// Construct a fail-closed error response on timeouts and non-blurring on generic decode failures
export function makeErrorResponse(
  error: string,
  startedAt: number,
): AnalyzeMediaResponse {
  const timedOut = /timed?\s*out/i.test(error);
  return {
    ok: false,
    decision: { shouldBlur: timedOut, reason: "error", confidence: 0 },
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
    const l1 = predictionCache.get(request.key);
    let cached: CachedPrediction | undefined;
    if (l1 !== undefined && isCachedPredictionSufficient(l1, settings)) {
      cached = l1;
    } else if (!request.cacheProbed) {
      cached = await lookupPersistentPrediction(request.key, settings);
    }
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
