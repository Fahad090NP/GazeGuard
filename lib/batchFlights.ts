// Batch flight deduplication, persistent cache partitioning, bitmap decoding, and slot settlement.

import { evaluatePrediction } from "./classifier.ts";
import {
  inFlightRequests,
  makeErrorResponse,
  warmUpInferenceEngine,
} from "./inferenceEngine.ts";
import { decodeMediaBitmap } from "./mediaDecoder.ts";
import {
  buildFlightKey,
  type CachedPrediction,
  computeBitmapDHash,
  lookupPersistentDHashDetailed,
  lookupPersistentPrediction,
  storePrediction,
} from "./predictionStore.ts";
import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "./types.ts";

export interface PendingUniqueItem {
  item: AnalyzeMediaRequest;
  flightKey: string;
  slotIndices: number[];
  resolveFlight: (entry: CachedPrediction) => void;
  rejectFlight: (reason: unknown) => void;
}

export interface PartitionResult {
  awaiting: { idx: number; promise: Promise<CachedPrediction> }[];
  uniqueToRun: PendingUniqueItem[];
}

export interface DecodedUniqueItem {
  pending: PendingUniqueItem;
  bitmap: ImageBitmap;
  dHash: string | undefined;
}

function createFlightEntry(
  item: AnalyzeMediaRequest,
  flightKey: string,
  slotIdx: number,
  cacheable: boolean,
): PendingUniqueItem {
  const flight = Promise.withResolvers<CachedPrediction>();

  // Surface unawaited in-flight failures without triggering unhandledRejection
  flight.promise.catch((error: unknown) => {
    console.warn("batchFlights: in-flight inference failed", error);
  });
  if (cacheable) inFlightRequests.set(flightKey, flight.promise);
  return {
    item,
    flightKey,
    slotIndices: [slotIdx],
    resolveFlight: flight.resolve,
    rejectFlight: flight.reject,
  };
}

// Resolve L1/L2 cached hits, attach to in-flight deduplication, and coalesce duplicate batch keys
export async function partitionBatchItems(
  items: readonly AnalyzeMediaRequest[],
  settings: GazeGuardSettings,
  results: AnalyzeMediaResponse[],
): Promise<PartitionResult> {
  const awaiting: { idx: number; promise: Promise<CachedPrediction> }[] = [];
  const uniqueToRun: PendingUniqueItem[] = [];
  const batchByKey = new Map<string, PendingUniqueItem>();

  const persistedHits = await Promise.all(
    items.map(async (item) =>
      item.mediaKind === "video"
        ? undefined
        : lookupPersistentPrediction(item.key, settings),
    ),
  );

  for (const [idx, item] of items.entries()) {
    const cacheable = item.mediaKind !== "video";
    const cached = persistedHits.at(idx);
    if (cached) {
      results.splice(idx, 1, {
        ok: true,
        decision: evaluatePrediction(cached.raw, settings),
        raw: cached.raw,
        stagesRun: cached.stagesRun,
        cached: true,
        latencyMs: 0,
      });
      continue;
    }

    const flightKey = buildFlightKey(item.key, settings);
    const existingFlight = cacheable
      ? inFlightRequests.get(flightKey)
      : undefined;
    if (existingFlight) {
      awaiting.push({ idx, promise: existingFlight });
      continue;
    }

    const sameBatch = cacheable ? batchByKey.get(flightKey) : undefined;
    if (sameBatch) {
      sameBatch.slotIndices.push(idx);
      continue;
    }

    const entry = createFlightEntry(item, flightKey, idx, cacheable);
    uniqueToRun.push(entry);
    if (cacheable) batchByKey.set(flightKey, entry);
  }

  return { awaiting, uniqueToRun };
}

// Settle batch slots that attached to an already-running in-flight prediction
export async function resolveAwaitingFlights(
  awaiting: readonly { idx: number; promise: Promise<CachedPrediction> }[],
  settings: GazeGuardSettings,
  results: AnalyzeMediaResponse[],
  startedAt: number,
): Promise<void> {
  const settled = await Promise.allSettled(
    awaiting.map((entry) => entry.promise),
  );
  for (const [pos, entry] of awaiting.entries()) {
    const outcome = settled.at(pos);
    if (outcome?.status === "fulfilled") {
      results.splice(entry.idx, 1, {
        ok: true,
        decision: evaluatePrediction(outcome.value.raw, settings),
        raw: outcome.value.raw,
        stagesRun: outcome.value.stagesRun,
        cached: true,
        latencyMs: Math.round(performance.now() - startedAt),
      });
      continue;
    }
    const reason =
      outcome?.reason instanceof Error
        ? outcome.reason.message
        : "In-flight inference failed";
    results.splice(entry.idx, 1, makeErrorResponse(reason, startedAt));
  }
}

// Fill every duplicate slot sharing the same deduplicated batch key
export function commitSingleSlot(input: {
  pending: PendingUniqueItem;
  entry: CachedPrediction;
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
  latencyMs: number;
}): void {
  const decision = evaluatePrediction(input.entry.raw, input.settings);
  for (const [dupPos, slotIdx] of input.pending.slotIndices.entries()) {
    input.results.splice(slotIdx, 1, {
      ok: true,
      decision,
      raw: input.entry.raw,
      stagesRun: input.entry.stagesRun,
      cached: input.latencyMs === 0 || dupPos > 0,
      latencyMs: dupPos > 0 ? 0 : input.latencyMs,
    });
  }
}

function failDecodeSlot(
  pending: PendingUniqueItem,
  reason: unknown,
  results: AnalyzeMediaResponse[],
  startedAt: number,
): void {
  const message =
    reason instanceof Error ? reason.message : "Bitmap decode failed";
  inFlightRequests.delete(pending.flightKey);
  pending.rejectFlight(reason instanceof Error ? reason : new Error(message));
  for (const slotIdx of pending.slotIndices) {
    results.splice(slotIdx, 1, makeErrorResponse(message, startedAt));
  }
}

function settleProtectiveHashHit(input: {
  pending: PendingUniqueItem;
  bitmap: ImageBitmap;
  cacheable: boolean;
  dHash: string | undefined;
  entry: CachedPrediction;
  exact: boolean;
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
}): void {
  input.bitmap.close();
  if (input.cacheable) {
    if (input.exact) {
      storePrediction(input.pending.item.key, input.entry, input.dHash);
    }
    inFlightRequests.delete(input.pending.flightKey);
  }
  input.pending.resolveFlight(input.entry);
  commitSingleSlot({
    pending: input.pending,
    entry: input.entry,
    settings: input.settings,
    results: input.results,
    latencyMs: 0,
  });
}

// Collect decoded bitmaps, instantly resolving persistent L1.5/L2 dHash hits without touching ONNX
async function collectDecodedUnique(input: {
  uniqueToRun: readonly PendingUniqueItem[];
  decoded: readonly PromiseSettledResult<ImageBitmap>[];
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
  startedAt: number;
}): Promise<DecodedUniqueItem[]> {
  const valid: DecodedUniqueItem[] = [];
  for (const [pos, pending] of input.uniqueToRun.entries()) {
    const outcome = input.decoded.at(pos);
    if (outcome?.status !== "fulfilled") {
      failDecodeSlot(pending, outcome?.reason, input.results, input.startedAt);
      continue;
    }

    const bitmap = outcome.value;
    const cacheable = pending.item.mediaKind !== "video";
    const dHash = cacheable ? computeBitmapDHash(bitmap) : undefined;
    const hashHit = dHash
      ? await lookupPersistentDHashDetailed(dHash, input.settings)
      : undefined;

    // Only exact matches may re-key cached predictions; near matches avoid transitive box drift
    if (
      hashHit &&
      evaluatePrediction(hashHit.entry.raw, input.settings).shouldBlur
    ) {
      settleProtectiveHashHit({
        pending,
        bitmap,
        cacheable,
        dHash,
        entry: hashHit.entry,
        exact: hashHit.exact,
        settings: input.settings,
        results: input.results,
      });
      continue;
    }
    valid.push({ pending, bitmap, dHash });
  }
  return valid;
}

// Store batch predictions in L1/L1.5/L2 caches, settle flights, and fill ordered slots
export function commitBatchPredictions(input: {
  valid: readonly DecodedUniqueItem[];
  entries: readonly CachedPrediction[];
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
  perItemMs: number;
}): void {
  for (const [pos, item] of input.valid.entries()) {
    const cached = input.entries.at(pos);
    if (!cached) continue;
    if (item.pending.item.mediaKind !== "video") {
      storePrediction(item.pending.item.key, cached, item.dHash);
      inFlightRequests.delete(item.pending.flightKey);
    }
    item.pending.resolveFlight(cached);
    commitSingleSlot({
      pending: item.pending,
      entry: cached,
      settings: input.settings,
      results: input.results,
      latencyMs: input.perItemMs,
    });
  }
}

export function failPendingEntries(
  pendingList: readonly PendingUniqueItem[],
  error: unknown,
  results: AnalyzeMediaResponse[],
  startedAt: number,
): void {
  const message = error instanceof Error ? error.message : String(error);
  for (const pending of pendingList) {
    inFlightRequests.delete(pending.flightKey);
    pending.rejectFlight(error);
    for (const slotIdx of pending.slotIndices) {
      results.splice(slotIdx, 1, makeErrorResponse(message, startedAt));
    }
  }
}

// Warm ORT sessions and decode bitmaps together while closing fulfilled bitmaps if warmup rejects
export async function warmAndDecodeUnique(
  uniqueToRun: readonly PendingUniqueItem[],
  settings: GazeGuardSettings,
  results: AnalyzeMediaResponse[],
  startedAt: number,
): Promise<DecodedUniqueItem[]> {
  const [warmupOutcome, decoded] = await Promise.all([
    warmUpInferenceEngine().then(
      () => ({ ok: true as const }),
      (error: unknown) => ({ ok: false as const, error }),
    ),
    Promise.allSettled(uniqueToRun.map(({ item }) => decodeMediaBitmap(item))),
  ]);
  if (!warmupOutcome.ok) {
    for (const outcome of decoded) {
      if (outcome.status === "fulfilled") outcome.value.close();
    }
    failPendingEntries(uniqueToRun, warmupOutcome.error, results, startedAt);
    return [];
  }
  return collectDecodedUnique({
    uniqueToRun,
    decoded,
    settings,
    results,
    startedAt,
  });
}
