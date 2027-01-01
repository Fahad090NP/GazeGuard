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
  type DHashLookupResult,
  isCachedPredictionSufficient,
  lookupPersistentBatch,
  lookupPersistentDHashBatch,
  predictionCache,
  storePrediction,
} from "./predictionStore.ts";
import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "./types.ts";

// Shared types tracking deduplicated batch items and decoded bitmap slots
export interface PendingUniqueItem {
  item: AnalyzeMediaRequest;
  flightKey: string;
  slotIndices: number[];
  flightPromise: Promise<CachedPrediction>;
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
): PendingUniqueItem {
  const flight = Promise.withResolvers<CachedPrediction>();

  // Surface unawaited in-flight failures without triggering unhandledRejection
  flight.promise.catch((error: unknown) => {
    console.warn("batchFlights: in-flight inference failed", error);
  });
  return {
    item,
    flightKey,
    slotIndices: [slotIdx],
    flightPromise: flight.promise,
    resolveFlight: flight.resolve,
    rejectFlight: flight.reject,
  };
}

function resolveProbedL1Hit(
  key: string,
  settings: GazeGuardSettings,
): CachedPrediction | undefined {
  const entry = predictionCache.get(key);
  return entry && isCachedPredictionSufficient(entry, settings)
    ? entry
    : undefined;
}

function resolveBatchCachedHit(
  item: AnalyzeMediaRequest,
  idbHits: Record<string, CachedPrediction>,
  settings: GazeGuardSettings,
): CachedPrediction | undefined {
  if (item.mediaKind === "video") return undefined;
  if (item.cacheProbed) return resolveProbedL1Hit(item.key, settings);
  return Object.hasOwn(idbHits, item.key)
    ? Reflect.get(idbHits, item.key)
    : undefined;
}

function attachOrCreateSlot(input: {
  item: AnalyzeMediaRequest;
  idx: number;
  settings: GazeGuardSettings;
  batchByKey: Map<string, PendingUniqueItem>;
  awaiting: { idx: number; promise: Promise<CachedPrediction> }[];
  uniqueToRun: PendingUniqueItem[];
}): void {
  const cacheable = input.item.mediaKind !== "video";
  const flightKey = buildFlightKey(input.item.key, input.settings);
  const existingFlight = cacheable
    ? inFlightRequests.get(flightKey)
    : undefined;
  if (existingFlight) {
    input.awaiting.push({ idx: input.idx, promise: existingFlight });
    return;
  }
  const sameBatch = cacheable ? input.batchByKey.get(flightKey) : undefined;
  if (sameBatch) {
    sameBatch.slotIndices.push(input.idx);
    return;
  }
  const entry = createFlightEntry(input.item, flightKey, input.idx);
  input.uniqueToRun.push(entry);
  if (cacheable) input.batchByKey.set(flightKey, entry);
}

// Resolve L1/L2 cached hits in one shared IDB transaction, skipping L2 when already probed
export async function partitionBatchItems(
  items: readonly AnalyzeMediaRequest[],
  settings: GazeGuardSettings,
  results: AnalyzeMediaResponse[],
): Promise<PartitionResult> {
  const awaiting: { idx: number; promise: Promise<CachedPrediction> }[] = [];
  const uniqueToRun: PendingUniqueItem[] = [];
  const batchByKey = new Map<string, PendingUniqueItem>();
  const toProbe = items
    .filter((item) => item.mediaKind !== "video" && !item.cacheProbed)
    .map((item) => item.key);
  const idbHits =
    toProbe.length > 0 ? await lookupPersistentBatch(toProbe, settings) : {};

  for (const [idx, item] of items.entries()) {
    const cached = resolveBatchCachedHit(item, idbHits, settings);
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
    attachOrCreateSlot({
      item,
      idx,
      settings,
      batchByKey,
      awaiting,
      uniqueToRun,
    });
  }

  // Publish flight promises only after all same-batch duplicates share one slotIndices list
  for (const pending of uniqueToRun) {
    if (pending.item.mediaKind !== "video") {
      inFlightRequests.set(pending.flightKey, pending.flightPromise);
    }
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
function commitSingleSlot(input: {
  pending: PendingUniqueItem;
  entry: CachedPrediction;
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
  latencyMs: number;
}): void {
  const decision = evaluatePrediction(
    input.entry.raw,
    input.settings,
    input.pending.item.mediaKind,
  );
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

// Reject pending flight and propagate bitmap decode errors to all shared slots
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

function partitionDecodedBitmaps(
  uniqueToRun: readonly PendingUniqueItem[],
  decoded: readonly PromiseSettledResult<ImageBitmap>[],
  results: AnalyzeMediaResponse[],
  startedAt: number,
): {
  pendingBitmaps: {
    pending: PendingUniqueItem;
    bitmap: ImageBitmap;
    cacheable: boolean;
    dHash: string | undefined;
  }[];
  hashesToProbe: string[];
} {
  const pendingBitmaps: {
    pending: PendingUniqueItem;
    bitmap: ImageBitmap;
    cacheable: boolean;
    dHash: string | undefined;
  }[] = [];
  const hashesToProbe: string[] = [];
  for (const [pos, pending] of uniqueToRun.entries()) {
    const outcome = decoded.at(pos);
    if (outcome?.status !== "fulfilled") {
      failDecodeSlot(pending, outcome?.reason, results, startedAt);
      continue;
    }
    const cacheable = pending.item.mediaKind !== "video";
    const dHash = cacheable ? computeBitmapDHash(outcome.value) : undefined;
    if (dHash) hashesToProbe.push(dHash);
    pendingBitmaps.push({ pending, bitmap: outcome.value, cacheable, dHash });
  }
  return { pendingBitmaps, hashesToProbe };
}

// Collect decoded bitmaps, resolving L1.5/L2 dHash hits in one batched transaction
async function collectDecodedUnique(input: {
  uniqueToRun: readonly PendingUniqueItem[];
  decoded: readonly PromiseSettledResult<ImageBitmap>[];
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
  startedAt: number;
}): Promise<DecodedUniqueItem[]> {
  const { pendingBitmaps, hashesToProbe } = partitionDecodedBitmaps(
    input.uniqueToRun,
    input.decoded,
    input.results,
    input.startedAt,
  );
  const hashHits: Map<string, DHashLookupResult> =
    hashesToProbe.length > 0
      ? await lookupPersistentDHashBatch(hashesToProbe, input.settings)
      : new Map<string, DHashLookupResult>();
  const valid: DecodedUniqueItem[] = [];

  for (const entry of pendingBitmaps) {
    const hashHit = entry.dHash ? hashHits.get(entry.dHash) : undefined;
    if (
      hashHit &&
      evaluatePrediction(hashHit.entry.raw, input.settings).shouldBlur
    ) {
      settleProtectiveHashHit({
        pending: entry.pending,
        bitmap: entry.bitmap,
        cacheable: entry.cacheable,
        dHash: entry.dHash,
        entry: hashHit.entry,
        exact: hashHit.exact,
        settings: input.settings,
        results: input.results,
      });
      continue;
    }
    valid.push({
      pending: entry.pending,
      bitmap: entry.bitmap,
      dHash: entry.dHash,
    });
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
    warmUpInferenceEngine()
      .then(() => ({ ok: true as const }))
      .catch((error: unknown) => ({ ok: false as const, error })),
    Promise.allSettled(uniqueToRun.map(({ item }) => decodeMediaBitmap(item))),
  ]);
  if (!warmupOutcome.ok) {
    for (const outcome of decoded) {
      if (outcome.status === "fulfilled") outcome.value.close();
    }

    // Propagate warmup failure to every unique slot and its duplicates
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
