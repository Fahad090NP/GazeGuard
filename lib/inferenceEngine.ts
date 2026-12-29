// Local WebGPU/WASM ORT engine powered by MIT YOLOv9-Wholebody34-T + MobileNetV4 NSFW.

import { evaluateFaces, evaluatePrediction } from "./classifier.ts";
import { INFERENCE_TIMEOUT_MS, ZERO_NSFW } from "./constants.ts";
import { hasWebGpu } from "./genderClassifier.ts";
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
} from "./personDetector.ts";
import {
  buildFlightKey,
  type CachedPrediction,
  computeBitmapDHash,
  hydratePredictionStore,
  isCachedPredictionSufficient,
  lookupPersistentDHashDetailed,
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
  EngineStatus,
  GazeGuardSettings,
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

// Single-pass Wholebody34 satisfies all face, gender, body, and region cache stages at once
export const WHOLEBODY_STAGE_MASK =
  STAGE_FACES |
  STAGE_HEAD_FEMALE |
  STAGE_HEAD_STRICT |
  STAGE_HEAD_MALE |
  STAGE_YOLO |
  STAGE_REGION_BOXES;

export const inFlightRequests = new Map<string, Promise<CachedPrediction>>();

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

// Scale Wholebody34 confidence threshold smoothly with strictness for high female recall
export function resolveYoloThreshold(strictness: number): number {
  return Math.max(0.18, 0.42 - strictness * 0.24);
}

// Classify multiple bitmaps and all their crops in a single batched MobileNetV4 pass
export function classifyNsfwBatch(
  bitmaps: readonly ImageBitmap[],
): Promise<NsfwScores[]> {
  return classifyNsfwBatchOnnx(bitmaps);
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

// Detect people and gender in a single pass, short-circuiting NSFW on confirmed full-blur hits
async function runPersonInference(
  bitmap: ImageBitmap,
  settings: GazeGuardSettings,
): Promise<CachedPrediction> {
  const persons = await detectPersonsYolo(
    bitmap,
    0.03,
    undefined,
    resolveYoloThreshold(settings.strictness),
  );
  const summaries = personsToFaceSummaries(persons);
  let stagesRun = WHOLEBODY_STAGE_MASK;

  if (
    settings.blurMode === "full" &&
    evaluateFaces(summaries, settings).matched
  ) {
    return { raw: { nsfw: ZERO_NSFW, faces: summaries }, stagesRun };
  }

  const nsfw = settings.blurNsfw ? await classifyNsfwOnnx(bitmap) : ZERO_NSFW;
  if (settings.blurNsfw) stagesRun |= STAGE_NSFW;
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

// Run NSFW-only or single-pass Wholebody34 inference using dHash lookup and priority scheduling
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
        ? await runPersonInference(bitmap, settings)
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
