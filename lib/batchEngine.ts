// Single-pass 640x640 guttered Spatial Atlas batch engine for MIT YOLOv9-Wholebody34-T + NSFW.

import {
  commitBatchPredictions,
  type DecodedUniqueItem,
  failPendingEntries,
  partitionBatchItems,
  resolveAwaitingFlights,
  warmAndDecodeUnique,
} from "./batchFlights.ts";
import { evaluateFaces } from "./classifier.ts";
import { ZERO_NSFW } from "./constants.ts";
import {
  analyzeMediaPayload,
  classifyNsfwBatch,
  runSinglePersonInference,
  serializeInference,
  WHOLEBODY_STAGE_MASK,
  withInferenceTimeout,
} from "./inferenceEngine.ts";
import {
  type InferencePriority,
  PRIORITY_PREFETCH,
  PRIORITY_VIEWPORT,
} from "./inferenceScheduler.ts";
import {
  detectPersonsYolo,
  personsToFaceSummaries,
  YOLO_DECODE_FLOOR,
} from "./personDetector.ts";
import { type CachedPrediction, STAGE_NSFW } from "./predictionStore.ts";
import { groupAtlasPersonsByCell, packAtlas } from "./spatialAtlas.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "./types.ts";

const ATLAS_YOLO_MIN_BOX = 0.015;

// Split 4-image ultra-wide batches (>=2 aspect >=2.0) into two 1x2 atlases
function shouldSplitHighAspectBatch(bitmaps: readonly ImageBitmap[]): boolean {
  if (bitmaps.length !== 4) return false;
  let wideCount = 0;
  for (const bitmap of bitmaps) {
    const aspect = Math.max(1, bitmap.width) / Math.max(1, bitmap.height);
    if (aspect >= 2) wideCount += 1;
  }
  return wideCount >= 2;
}

// Run one Wholebody34 pass over the guttered atlas and NSFW only for unconfirmed cells
async function runAtlasChunk(
  bitmaps: readonly ImageBitmap[],
  settings: GazeGuardSettings,
): Promise<CachedPrediction[]> {
  const { canvas: atlas, cells, rgba } = packAtlas(bitmaps);
  const atlasPersons = await detectPersonsYolo(
    atlas,
    ATLAS_YOLO_MIN_BOX,
    rgba,
    YOLO_DECODE_FLOOR,
  );
  const allIndices = new Set(bitmaps.map((_, idx) => idx));
  const personsByCell = groupAtlasPersonsByCell(
    atlasPersons,
    cells,
    allIndices,
  );

  const entries: CachedPrediction[] = [];
  const uncertainIndices: number[] = [];
  const uncertainBitmaps: ImageBitmap[] = [];

  for (const [idx, bitmap] of bitmaps.entries()) {
    const summaries = personsToFaceSummaries(personsByCell.at(idx) ?? []);
    entries.push({
      raw: { nsfw: ZERO_NSFW, faces: summaries },
      stagesRun: WHOLEBODY_STAGE_MASK,
    });
    const confirmed =
      settings.blurMode === "full" &&
      evaluateFaces(summaries, settings).matched;
    if (confirmed || !settings.blurNsfw) continue;
    uncertainIndices.push(idx);
    uncertainBitmaps.push(bitmap);
  }

  if (uncertainBitmaps.length > 0) {
    const nsfwResults = await classifyNsfwBatch(uncertainBitmaps);
    for (const [pos, cellIdx] of uncertainIndices.entries()) {
      const target = entries.at(cellIdx);
      if (!target) continue;
      target.raw.nsfw = nsfwResults.at(pos) ?? ZERO_NSFW;
      target.stagesRun |= STAGE_NSFW;
    }
  }
  return entries;
}

// Run either the lightweight NSFW-only batch or single-pass Spatial Atlas pipeline
async function runBatchInference(
  valid: readonly DecodedUniqueItem[],
  settings: GazeGuardSettings,
): Promise<CachedPrediction[]> {
  const bitmaps = valid.map((entry) => entry.bitmap);
  const needsPeople = settings.blurFemaleFaces || settings.blurMaleFaces;

  if (!needsPeople) {
    const nsfwScores = settings.blurNsfw
      ? await classifyNsfwBatch(bitmaps)
      : bitmaps.map(() => ZERO_NSFW);
    const mask = settings.blurNsfw ? STAGE_NSFW : 0;
    return nsfwScores.map((nsfw) => ({
      raw: { nsfw, faces: [] },
      stagesRun: mask,
    }));
  }

  const firstBitmap = bitmaps.at(0);
  if (firstBitmap && bitmaps.length === 1) {
    return [await runSinglePersonInference(firstBitmap, settings, false)];
  }
  if (shouldSplitHighAspectBatch(bitmaps)) {
    const firstHalf = await runAtlasChunk(bitmaps.slice(0, 2), settings);
    const secondHalf = await runAtlasChunk(bitmaps.slice(2, 4), settings);
    return [...firstHalf, ...secondHalf];
  }
  return runAtlasChunk(bitmaps, settings);
}

// Execute batch inference under timeout and priority scheduling while measuring pure inference time
async function runSerializedBatchWithTimeout(
  valid: readonly DecodedUniqueItem[],
  settings: GazeGuardSettings,
  priority: InferencePriority,
): Promise<{ entries: CachedPrediction[]; inferMs: number }> {
  let cancelled = false;
  let inferMs = 0;
  const entries = await withInferenceTimeout(
    serializeInference(
      async () => {
        const inferStart = performance.now();
        try {
          if (cancelled) {
            throw new Error("Batch inference cancelled after timeout");
          }
          const result = await runBatchInference(valid, settings);
          inferMs = Math.round(performance.now() - inferStart);
          return result;
        } finally {
          for (const entry of valid) {
            entry.bitmap.close();
          }
        }
      },
      { priority },
    ),
    () => {
      cancelled = true;
    },
  );
  return { entries, inferMs };
}

// Propagate batch priority to a single-item fast path
async function analyzeSingleBatchItem(
  request: AnalyzeBatchRequest,
  settings: GazeGuardSettings,
): Promise<AnalyzeBatchResponse> {
  const first = request.items.at(0);
  if (!first) return { ok: true, results: [], batchLatencyMs: 0 };
  const single = await analyzeMediaPayload(
    first.priority || !request.priority
      ? first
      : { ...first, priority: request.priority },
    settings,
  );
  return { ok: true, results: [single], batchLatencyMs: single.latencyMs };
}

// Analyze up to 4 media requests using a guttered 640x640 Spatial Atlas with L1/L1.5/L2 caching
export async function analyzeBatchPayload(
  request: AnalyzeBatchRequest,
  settings: GazeGuardSettings,
): Promise<AnalyzeBatchResponse> {
  const startedAt = performance.now();
  const items = request.items;
  if (items.length === 0) {
    return { ok: true, results: [], batchLatencyMs: 0 };
  }
  if (items.length === 1) return analyzeSingleBatchItem(request, settings);

  const results = Array.from<AnalyzeMediaResponse>({ length: items.length });
  const { awaiting, uniqueToRun } = await partitionBatchItems(
    items,
    settings,
    results,
  );
  if (uniqueToRun.length === 0) {
    await resolveAwaitingFlights(awaiting, settings, results, startedAt);
    return {
      ok: true,
      results,
      batchLatencyMs: Math.round(performance.now() - startedAt),
    };
  }

  // Decode and warm up in parallel; dHash hits settle immediately before ONNX scheduling
  const valid = await warmAndDecodeUnique(
    uniqueToRun,
    settings,
    results,
    startedAt,
  );
  const priority =
    request.priority === "near" ? PRIORITY_PREFETCH : PRIORITY_VIEWPORT;

  if (valid.length > 0) {
    try {
      const { entries, inferMs } = await runSerializedBatchWithTimeout(
        valid,
        settings,
        priority,
      );
      const perItemMs = Math.max(1, Math.round(inferMs / valid.length));
      commitBatchPredictions({ valid, entries, settings, results, perItemMs });
    } catch (error) {
      failPendingEntries(
        valid.map((entry) => entry.pending),
        error,
        results,
        startedAt,
      );
    }
  }

  // Wait for any slots attached to pre-existing in-flight requests before returning
  if (awaiting.length > 0) {
    await resolveAwaitingFlights(awaiting, settings, results, startedAt);
  }
  return {
    ok: true,
    results,
    batchLatencyMs: Math.round(performance.now() - startedAt),
  };
}
