// Local WebGPU/WASM ORT engine powered by MIT YOLOv9-Wholebody34-T + MobileNetV4 NSFW.

// Centralized imports for ORT classifiers, Wholebody34 detection, scheduling, and caching
import { evaluateFaces, evaluatePrediction } from "./classifier.ts";
import {
  INFERENCE_TIMEOUT_MS,
  VIDEO_INFERENCE_TIMEOUT_MS,
  ZERO_NSFW,
} from "./constants.ts";
import { hasWebGpu, retryWebGpuProbe } from "./genderClassifier.ts";
import {
  PRIORITY_PREFETCH,
  PRIORITY_VIDEO,
  PRIORITY_VIEWPORT,
  scheduleInference,
  type ScheduleOptions,
} from "./inferenceScheduler.ts";
import { decodeMediaBitmap } from "./mediaDecoder.ts";
import {
  classifyNsfwBatchOnnx,
  classifyNsfwOnnx,
  getNsfwSession,
} from "./nsfwClassifier.ts";
import {
  detectPersonsYolo,
  getPersonDetectorSession,
  personsToFaceSummaries,
  YOLO_DECODE_FLOOR,
} from "./personDetector.ts";
import {
  buildFlightKey,
  type CachedPrediction,
  computeBitmapDHash,
  hydratePredictionStore,
  isCachedPredictionSufficient,
  lookupPersistentDHashDetailed,
  lookupPersistentPrediction,
  lookupVideoDHash,
  predictionCache,
  STAGE_FACES,
  STAGE_HEAD_FEMALE,
  STAGE_HEAD_MALE,
  STAGE_HEAD_STRICT,
  STAGE_NSFW,
  STAGE_NSFW_SKIPPED,
  STAGE_REGION_BOXES,
  STAGE_YOLO,
  storePrediction,
  storeVideoDHash,
} from "./predictionStore.ts";
import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  EngineStatus,
  GazeGuardSettings,
  NsfwScores,
} from "./types.ts";
import { detectVideoPersons } from "./videoPersonDetector.ts";

// Single-pass Wholebody34 satisfies all face, gender, body, and region cache stages at once
export const WHOLEBODY_STAGE_MASK =
  STAGE_FACES |
  STAGE_HEAD_FEMALE |
  STAGE_HEAD_STRICT |
  STAGE_HEAD_MALE |
  STAGE_YOLO |
  STAGE_REGION_BOXES;

export const inFlightRequests = new Map<string, Promise<CachedPrediction>>();
const VIDEO_NSFW_REGION_INTERVAL = 4;
const MAX_VIDEO_NSFW_COUNTERS = 64;
const MIN_VIDEO_TILE_INTERVAL = 2;
const MAX_VIDEO_TILE_COUNTERS = 64;
const videoNsfwCounters = new Map<string, number>();
const videoTileCounters = new Map<string, number>();

let warmupPromise: Promise<void> | undefined;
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
  retryWebGpuProbe();
  warmupPromise = undefined;
  return warmUpInferenceEngine();
}

// Preload both local ORT sessions and hydrate L2 IndexedDB cache once on offscreen startup
export function warmUpInferenceEngine(): Promise<void> {
  warmupPromise ??= (async () => {
    engineState = "loading";
    engineError = undefined;
    engineBackend = (await hasWebGpu()) ? "webgpu" : "wasm";

    await Promise.all([
      hydratePredictionStore(),
      getPersonDetectorSession(),
      getNsfwSession(),
    ]);
    engineBackend = (await hasWebGpu()) ? "webgpu" : "wasm";
    engineState = "ready";
  })().catch((error: unknown) => {
    warmupPromise = undefined;
    engineState = "error";
    engineError = error instanceof Error ? error.message : String(error);
    throw error;
  });
  return warmupPromise;
}

export { resolveYoloThreshold } from "./math.ts";

// Classify multiple bitmaps and all their crops in a single batched MobileNetV4 pass
export function classifyNsfwBatch(
  bitmaps: readonly ImageBitmap[],
): Promise<NsfwScores[]> {
  return classifyNsfwBatchOnnx(bitmaps);
}

// Race inference against a bounded timeout, aborting in-flight fetches on expiry
export async function withInferenceTimeout<T>(
  task: Promise<T> | ((signal: AbortSignal) => Promise<T>),
  onTimeout?: () => void,
  timeoutMs = INFERENCE_TIMEOUT_MS,
): Promise<T> {
  const controller = new AbortController();
  const timeout = Promise.withResolvers<never>();
  const timer = setTimeout(() => {
    controller.abort();
    onTimeout?.();
    timeout.reject(new Error("Inference timed out"));
  }, timeoutMs);
  try {
    const work = typeof task === "function" ? task(controller.signal) : task;
    return await Promise.race([work, timeout.promise]);
  } finally {
    clearTimeout(timer);
  }
}

function shouldRunRegionVideoNsfw(videoId: string): boolean {
  if (
    !videoNsfwCounters.has(videoId) &&
    videoNsfwCounters.size >= MAX_VIDEO_NSFW_COUNTERS
  ) {
    const oldest = videoNsfwCounters.keys().next().value;
    if (oldest !== undefined) videoNsfwCounters.delete(oldest);
  }
  const count = (videoNsfwCounters.get(videoId) ?? 0) + 1;
  videoNsfwCounters.delete(videoId); // Refresh LRU order so active videos are never evicted
  videoNsfwCounters.set(videoId, count);
  return count === 1 || count % VIDEO_NSFW_REGION_INTERVAL === 0;
}

// Alternate tiled high-resolution passes with fast full-frame passes to balance recall and latency
export function shouldUseTiledVideoDetection(videoId: string): boolean {
  if (
    !videoTileCounters.has(videoId) &&
    videoTileCounters.size >= MAX_VIDEO_TILE_COUNTERS
  ) {
    const oldest = videoTileCounters.keys().next().value;
    if (oldest !== undefined) videoTileCounters.delete(oldest);
  }
  const count = (videoTileCounters.get(videoId) ?? 0) + 1;
  videoTileCounters.delete(videoId);
  videoTileCounters.set(videoId, count);
  return (count - 1) % MIN_VIDEO_TILE_INTERVAL === 0;
}

// Skip NSFW work when region video has no boxes or every detected person is already covered
export function shouldRunNsfwForFrame(
  settings: GazeGuardSettings,
  media: {
    isVideo: boolean;
    hasDetections: boolean;
    matchedPerson: boolean;
    videoId: string;
  },
): boolean {
  if (!settings.blurNsfw) return false;
  if (!media.isVideo || settings.blurMode !== "region") return true;
  if (!media.hasDetections) return false;
  const allPersonsTargeted = settings.blurFemaleFaces && settings.blurMaleFaces;
  const skipCoveredFrame = allPersonsTargeted && media.matchedPerson;
  return !skipCoveredFrame && shouldRunRegionVideoNsfw(media.videoId);
}

function resolveStagesAfterNsfw(
  stagesRun: number,
  runNsfw: boolean,
  settings: GazeGuardSettings,
  isVideo: boolean,
): number {
  if (runNsfw) return stagesRun | STAGE_NSFW;
  return isVideo && settings.blurNsfw
    ? stagesRun | STAGE_NSFW_SKIPPED
    : stagesRun;
}

// Detect people and gender at constant 0.18 floor so cached raw boxes never poison higher strictness
export async function runSinglePersonInference(
  bitmap: ImageBitmap,
  settings: GazeGuardSettings,
  isVideo = false,
  videoId = "default",
): Promise<CachedPrediction> {
  const useTiled = isVideo && shouldUseTiledVideoDetection(videoId); // Blend tiled recall with fast full passes
  const persons = useTiled
    ? await detectVideoPersons(bitmap, 0.015, YOLO_DECODE_FLOOR)
    : await detectPersonsYolo(bitmap, 0.015, undefined, YOLO_DECODE_FLOOR);
  const summaries = personsToFaceSummaries(persons);
  let stagesRun = WHOLEBODY_STAGE_MASK;
  const matchedPerson = evaluateFaces(summaries, settings).matched;

  if (matchedPerson && settings.blurMode === "full") {
    return { raw: { nsfw: ZERO_NSFW, faces: summaries }, stagesRun };
  }

  const runNsfw = shouldRunNsfwForFrame(settings, {
    isVideo,
    hasDetections: persons.length > 0,
    matchedPerson,
    videoId,
  });
  const nsfw = runNsfw ? await classifyNsfwOnnx(bitmap) : ZERO_NSFW;
  stagesRun = resolveStagesAfterNsfw(stagesRun, runNsfw, settings, isVideo);
  return { raw: { nsfw, faces: summaries }, stagesRun };
}

function resolveScheduleOptions(
  request: AnalyzeMediaRequest,
  onDropped: () => void,
): ScheduleOptions {
  if (request.mediaKind === "video" || request.priority === "video") {
    return {
      priority: PRIORITY_VIDEO,
      coalesceKey: request.videoId ?? request.key,
      onDropped,
    };
  }
  return {
    priority:
      request.priority === "near" ? PRIORITY_PREFETCH : PRIORITY_VIEWPORT,
  };
}

async function tryInferenceDHashHit(
  request: AnalyzeMediaRequest,
  dHash: string | undefined,
  settings: GazeGuardSettings,
  cacheable: boolean,
): Promise<CachedPrediction | undefined> {
  if (!dHash) return undefined;
  if (!cacheable) return lookupVideoDHash(dHash, settings);
  const hashHit = await lookupPersistentDHashDetailed(dHash, settings);
  if (!(
    hashHit &&
    evaluatePrediction(hashHit.entry.raw, settings, request.mediaKind)
      .shouldBlur
  )) {
    return undefined;
  }
  if (hashHit.exact) storePrediction(request.key, hashHit.entry, dHash);
  return hashHit.entry;
}

// Run NSFW-only or single-pass Wholebody34 inference using dHash lookup and priority scheduling
async function runInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
  isCancelled: () => boolean,
  signal: AbortSignal,
): Promise<CachedPrediction> {
  const [warmupOutcome, bitmapOutcome] = await Promise.allSettled([
    warmUpInferenceEngine(),
    decodeMediaBitmap(request, signal),
  ]);
  if (warmupOutcome.status === "rejected") {
    if (bitmapOutcome.status === "fulfilled") bitmapOutcome.value.close();
    throw warmupOutcome.reason;
  }
  if (bitmapOutcome.status === "rejected") throw bitmapOutcome.reason;
  const bitmap = bitmapOutcome.value;
  if (isCancelled()) {
    bitmap.close();
    throw new Error("Inference cancelled after timeout");
  }
  const cacheable = request.mediaKind !== "video";
  const dHash = computeBitmapDHash(bitmap);
  const dHashHit = await tryInferenceDHashHit(
    request,
    dHash,
    settings,
    cacheable,
  );
  if (dHashHit) {
    bitmap.close();
    return dHashHit;
  }

  const options = resolveScheduleOptions(request, () => {
    bitmap.close();
  });

  // Close bitmap on timeout or store ephemeral RAM dHash for video vs persistent L2 for images
  return scheduleInference(async () => {
    try {
      if (isCancelled()) {
        throw new Error("Inference cancelled after timeout");
      }
      const needsPeople = settings.blurFemaleFaces || settings.blurMaleFaces;
      const result = needsPeople
        ? await runSinglePersonInference(
            bitmap,
            settings,
            !cacheable,
            request.videoId,
          )
        : {
            raw: {
              nsfw: settings.blurNsfw
                ? await classifyNsfwOnnx(bitmap)
                : ZERO_NSFW,
              faces: [],
            },
            stagesRun: settings.blurNsfw ? STAGE_NSFW : 0,
          };

      // Never publish a frame superseded while inference was running
      if (isCancelled()) {
        throw new Error("Superseded by newer video frame");
      }
      if (cacheable) {
        storePrediction(request.key, result, dHash);
      } else if (dHash) {
        storeVideoDHash(dHash, result);
      }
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

// Only remove this flight if a newer one has not already replaced it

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
    (signal) => runInference(request, settings, () => cancelled, signal),
    () => {
      cancelled = true;
    },
    cacheable ? INFERENCE_TIMEOUT_MS : VIDEO_INFERENCE_TIMEOUT_MS,
  ).finally(() => {
    if (cacheable && inFlightRequests.get(flightKey) === pending) {
      inFlightRequests.delete(flightKey);
    }
  });
  if (cacheable) inFlightRequests.set(flightKey, pending);
  return pending;
}

// Media load failures have no pixels to judge; every inference/runtime failure must blur
const MEDIA_LOAD_ERROR_RE =
  /bitmap decode|fetch|unsupported media|createImageBitmap|image load/i;

export function shouldProtectOnError(error: string): boolean {
  return !MEDIA_LOAD_ERROR_RE.test(error);
}

// Construct a fail-closed error response on inference failures and a clean one on decode failures
export function makeErrorResponse(
  error: string,
  startedAt: number,
): AnalyzeMediaResponse {
  return {
    ok: false,
    decision: {
      shouldBlur: shouldProtectOnError(error),
      reason: "error",
      confidence: 0,
    },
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
        decision: evaluatePrediction(cached.raw, settings, request.mediaKind),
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
      decision: evaluatePrediction(entry.raw, settings, request.mediaKind),
      raw: entry.raw,
      stagesRun: entry.stagesRun,
      cached: false,
      latencyMs: Math.round(performance.now() - startedAt),
    };

    // Return a safe fallback response on decode, timeout, superseded frame, or network errors
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (!message.includes("Superseded by newer video frame")) {
      console.warn("GazeGuard inference error:", message);
    }
    return makeErrorResponse(message, startedAt); // Keep protective error decisions explicit
  }
}
