// High-resolution 640x640 2x2 Spatial Atlas batch inference engine with full deduplication.

import {
  evaluateFaces,
  evaluateNsfw,
  evaluatePrediction,
} from "./classifier.ts";
import { detectFacesScrfd } from "./faceDetector.ts";
import {
  type BatchGenderItem,
  classifyFaceBatchGenderAge,
} from "./genderClassifier.ts";
import {
  buildFaceHeadCrop,
  buildUpperBodyCrop,
  classifyHeadBatchGender,
  type HeadCropRect,
} from "./headGenderClassifier.ts";
import {
  analyzeMediaPayload,
  classifyNsfwBatch,
  decodeMediaBitmap,
  expandFaceToBodyBox,
  findMatchingPersonIndex,
  fuseGenderProbabilities,
  getCacheGeneration,
  inFlightRequests,
  markPartialPredictionKey,
  padFaceBox,
  predictionCache,
  serializeInference,
  shouldVerifyFaceWithHead,
  unionBoxes,
  warmUpInferenceEngine,
  withInferenceTimeout,
  ZERO_NSFW,
} from "./inferenceEngine.ts";
import { detectPersonsYolo, type PersonDetection } from "./personDetector.ts";
import {
  ATLAS_SIZE,
  type AtlasCell,
  type CellFaceEntry,
  groupAtlasPersonsByCell,
  groupScrfdFacesByCell,
  packAtlas,
} from "./spatialAtlas.ts";

// Batch engine domain types and settings contracts
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  DetectedFaceSummary,
  GazeGuardSettings,
  NormalizedBox,
  RawPrediction,
} from "./types.ts";

// Thresholds tuned for 320x320 cells inside a 640x640 2x2 Spatial Atlas
const ATLAS_YOLO_MIN_BOX = 0.015;
const MAX_BATCH_UPPER_CHECKS = 10;
const MAX_UPPER_PER_CELL = 3;

function toBitmapBox(
  normBox: NormalizedBox,
  bitmap: ImageBitmap,
): readonly [number, number, number, number] {
  return [
    normBox.x * bitmap.width,
    normBox.y * bitmap.height,
    normBox.width * bitmap.width,
    normBox.height * bitmap.height,
  ];
}

function scaleKeypoints(
  normKeypoints: readonly (readonly [number, number])[],
  bitmap: ImageBitmap,
): readonly (readonly [number, number])[] {
  return normKeypoints.map(
    ([nx, ny]) => [nx * bitmap.width, ny * bitmap.height] as const,
  );
}

function collectFlatBatchFaces(
  bitmaps: readonly ImageBitmap[],
  groupedFaces: readonly CellFaceEntry[][],
): {
  flatEntries: { entry: CellFaceEntry; bitmap: ImageBitmap }[];
  batchItems: BatchGenderItem[];
} {
  const flatEntries: { entry: CellFaceEntry; bitmap: ImageBitmap }[] = [];
  const batchItems: BatchGenderItem[] = [];

  for (const [cellIdx, bucket] of groupedFaces.entries()) {
    const bitmap = bitmaps.at(cellIdx);
    if (!bitmap) continue;
    for (const entry of bucket) {
      if (flatEntries.length >= 24) break;
      flatEntries.push({ entry, bitmap });
      batchItems.push({
        source: bitmap,
        box: toBitmapBox(entry.normBox, bitmap),
        keypoints: scaleKeypoints(entry.normKeypoints, bitmap),
      });
    }
  }
  return { flatEntries, batchItems };
}

// Run batched InsightFace genderage and batched MobileNetV4 FairFace verification on full-res bitmaps
async function runBatchedGenderStage(
  bitmaps: readonly ImageBitmap[],
  groupedFaces: CellFaceEntry[][],
  settings: GazeGuardSettings,
): Promise<void> {
  const { flatEntries, batchItems } = collectFlatBatchFaces(
    bitmaps,
    groupedFaces,
  );
  if (batchItems.length === 0) return;

  const predictions = await classifyFaceBatchGenderAge(batchItems);
  const headTargets: CellFaceEntry[] = [];
  const headCrops: HeadCropRect[] = [];

  for (const [idx, item] of flatEntries.entries()) {
    const pred = predictions.at(idx);
    if (!pred) continue;
    item.entry.gender = pred.gender;
    item.entry.genderScore = pred.genderScore;
    item.entry.probFemale = pred.probFemale;
    item.entry.age = pred.age;

    // Crop from full-resolution bitmap using cell-local normBox so coordinates never drift
    if (shouldVerifyFaceWithHead(pred.probFemale, settings)) {
      headTargets.push(item.entry);
      headCrops.push(
        buildFaceHeadCrop(
          item.bitmap,
          toBitmapBox(item.entry.normBox, item.bitmap),
          scaleKeypoints(item.entry.normKeypoints, item.bitmap),
        ),
      );
    }
  }

  const headResults = await classifyHeadBatchGender(headCrops);
  for (const [pos, entry] of headTargets.entries()) {
    const head = headResults.at(pos);
    if (!head) continue;
    const fused = fuseGenderProbabilities(entry.probFemale, head.femaleProb);
    entry.gender = fused.gender;
    entry.genderScore = fused.genderScore;
    entry.probFemale = fused.probFemale;
  }
}

function toFaceSummary(entry: CellFaceEntry): DetectedFaceSummary {
  return {
    confidence: entry.face.confidence,
    gender: entry.gender,
    genderScore: entry.genderScore,
    age: entry.age,
    boxAreaRatio: entry.normBox.width * entry.normBox.height,
    box: expandFaceToBodyBox(entry.normBox),
  };
}

interface UpperCheckItem {
  cellIndex: number;
  person: PersonDetection;
  crop: HeadCropRect;
}

// Match faces to cell person boxes and collect remaining unclaimed persons for upper-body checks
function collectCellUpperChecks(input: {
  cellIdx: number;
  cellPersons: readonly PersonDetection[];
  faceEntries: readonly CellFaceEntry[];
  prediction: RawPrediction;
  bitmap: ImageBitmap;
  upperChecks: UpperCheckItem[];
}): void {
  const claimed = new Set<number>();
  for (const [fIdx, entry] of input.faceEntries.entries()) {
    const pIdx = findMatchingPersonIndex(entry.normBox, input.cellPersons);
    const matched = pIdx >= 0 ? input.cellPersons.at(pIdx) : undefined;
    const summary = input.prediction.faces.at(fIdx);
    if (pIdx >= 0 && matched && summary) {
      claimed.add(pIdx);
      summary.box = unionBoxes(matched.box, padFaceBox(entry.normBox));
    }
  }

  let cellAdded = 0;
  for (const [pIdx, person] of input.cellPersons.entries()) {
    if (
      claimed.has(pIdx) ||
      cellAdded >= MAX_UPPER_PER_CELL ||
      input.upperChecks.length >= MAX_BATCH_UPPER_CHECKS
    ) {
      continue;
    }
    cellAdded += 1;
    input.upperChecks.push({
      cellIndex: input.cellIdx,
      person,
      crop: buildUpperBodyCrop(input.bitmap, person.box),
    });
  }
}

// Classify all unclaimed people across the batch in one MobileNetV4 call and attach results
async function classifyAndAttachUpperChecks(
  upperChecks: readonly UpperCheckItem[],
  predictions: RawPrediction[],
): Promise<void> {
  const upperResults = await classifyHeadBatchGender(
    upperChecks.map((item) => item.crop),
  );
  for (const [pos, item] of upperChecks.entries()) {
    const upper = upperResults.at(pos);
    predictions.at(item.cellIndex)?.faces.push({
      confidence: item.person.confidence,
      gender: upper?.gender ?? "unknown",
      genderScore: upper?.genderScore ?? 0.04,
      age: 25,
      boxAreaRatio: item.person.box.width * item.person.box.height,
      box: item.person.box,
    });
  }
}

// Map atlas YOLOv10n detections into cells, tighten face body boxes, and batch-classify unclaimed persons
async function applyAtlasYoloStage(input: {
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  atlasRgba: Uint8ClampedArray;
  cells: readonly AtlasCell[];
  groupedFaces: readonly CellFaceEntry[][];
  needYoloIndices: readonly number[];
  predictions: RawPrediction[];
}): Promise<void> {
  if (input.needYoloIndices.length === 0) return;

  const atlasPersons = await detectPersonsYolo(
    input.atlasCanvas,
    ATLAS_YOLO_MIN_BOX,
    input.atlasRgba,
  );
  const personsByCell = groupAtlasPersonsByCell(
    atlasPersons,
    input.cells,
    new Set(input.needYoloIndices),
  );
  const upperChecks: UpperCheckItem[] = [];

  for (const cellIdx of input.needYoloIndices) {
    const cellPersons = personsByCell.at(cellIdx) ?? [];
    const prediction = input.predictions.at(cellIdx);
    const bitmap = input.bitmaps.at(cellIdx);
    if (!prediction || !bitmap || cellPersons.length === 0) continue;
    collectCellUpperChecks({
      cellIdx,
      cellPersons,
      faceEntries: input.groupedFaces.at(cellIdx) ?? [],
      prediction,
      bitmap,
      upperChecks,
    });
  }
  await classifyAndAttachUpperChecks(upperChecks, input.predictions);
}

// Decide whether a batch cell still requires a YOLOv10n person-detection pass
function needsCellYolo(
  prediction: RawPrediction,
  settings: GazeGuardSettings,
): boolean {
  if (settings.blurMode === "region") return true;
  const nsfwMatched =
    settings.blurNsfw &&
    evaluateNsfw(prediction.nsfw, settings.strictness).matched;
  const isFlatDrawing =
    prediction.faces.length === 0 &&
    prediction.nsfw.drawing >= 0.72 &&
    !nsfwMatched;
  return !nsfwMatched && !isFlatDrawing && settings.strictness >= 0.45;
}

interface BatchCellOutcome {
  predictions: RawPrediction[];
  partialFlags: boolean[];
}

function buildInitialBatchPredictions(input: {
  bitmaps: readonly ImageBitmap[];
  groupedFaces: readonly CellFaceEntry[][];
  settings: GazeGuardSettings;
}): {
  predictions: RawPrediction[];
  partialFlags: boolean[];
  uncertainIndices: number[];
  uncertainBitmaps: ImageBitmap[];
} {
  const predictions = Array.from<RawPrediction>({
    length: input.bitmaps.length,
  });
  const basePartial =
    !input.settings.blurNsfw ||
    (input.settings.blurFemaleFaces && input.settings.blurMaleFaces);
  const partialFlags = Array.from<boolean>({
    length: input.bitmaps.length,
  }).fill(basePartial);
  const uncertainIndices: number[] = [];
  const uncertainBitmaps: ImageBitmap[] = [];

  for (const [idx, bitmap] of input.bitmaps.entries()) {
    const summaries = (input.groupedFaces.at(idx) ?? []).map((entry) =>
      toFaceSummary(entry),
    );
    const confirmed =
      input.settings.blurMode === "full" &&
      evaluateFaces(summaries, input.settings).matched;
    predictions.splice(idx, 1, { nsfw: ZERO_NSFW, faces: summaries });
    if (confirmed) {
      partialFlags.splice(idx, 1, true);
    } else {
      uncertainIndices.push(idx);
      uncertainBitmaps.push(bitmap);
    }
  }
  return { predictions, partialFlags, uncertainIndices, uncertainBitmaps };
}

async function resolveBatchCells(input: {
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  atlasRgba: Uint8ClampedArray;
  cells: readonly AtlasCell[];
  groupedFaces: CellFaceEntry[][];
  settings: GazeGuardSettings;
}): Promise<BatchCellOutcome> {
  const { predictions, partialFlags, uncertainIndices, uncertainBitmaps } =
    buildInitialBatchPredictions(input);

  // Run NSFW only for cells not already confirmed by face policy
  const nsfwResults = input.settings.blurNsfw
    ? await classifyNsfwBatch(uncertainBitmaps)
    : uncertainBitmaps.map(() => ZERO_NSFW);

  const needYoloIndices: number[] = [];
  for (const [pos, cellIdx] of uncertainIndices.entries()) {
    const prediction = predictions.at(cellIdx);
    if (!prediction) continue;
    prediction.nsfw = nsfwResults.at(pos) ?? ZERO_NSFW;
    if (needsCellYolo(prediction, input.settings)) {
      needYoloIndices.push(cellIdx);
    } else {
      partialFlags.splice(cellIdx, 1, true);
    }
  }

  // Run one shared YOLOv10n pass over the guttered 640x640 atlas for remaining cells
  await applyAtlasYoloStage({
    bitmaps: input.bitmaps,
    atlasCanvas: input.atlasCanvas,
    atlasRgba: input.atlasRgba,
    cells: input.cells,
    groupedFaces: input.groupedFaces,
    needYoloIndices,
    predictions,
  });
  return { predictions, partialFlags };
}

interface PendingUniqueItem {
  item: AnalyzeMediaRequest;
  slotIndices: number[];
  resolveFlight: (raw: RawPrediction) => void;
  rejectFlight: (reason: unknown) => void;
}

interface PartitionResult {
  awaiting: { idx: number; promise: Promise<RawPrediction> }[];
  uniqueToRun: PendingUniqueItem[];
}

function createFlightEntry(
  item: AnalyzeMediaRequest,
  slotIdx: number,
  cacheable: boolean,
): PendingUniqueItem {
  let callbacks:
    | { resolve: (raw: RawPrediction) => void; reject: (err: unknown) => void }
    | undefined;
  const flightPromise = new Promise<RawPrediction>((resolve, reject) => {
    callbacks = { resolve, reject };
  });

  // Surface unawaited in-flight failures without triggering unhandledRejection
  flightPromise.catch((error: unknown) => {
    console.warn("batchEngine: in-flight inference failed", error);
  });
  if (cacheable) inFlightRequests.set(item.key, flightPromise);
  return {
    item,
    slotIndices: [slotIdx],
    resolveFlight: (raw) => {
      callbacks?.resolve(raw);
    },
    rejectFlight: (reason) => {
      callbacks?.reject(reason);
    },
  };
}

// Resolve cached hits immediately, attach to in-flight deduplication, and coalesce duplicate batch keys
function partitionBatchItems(
  items: readonly AnalyzeMediaRequest[],
  settings: GazeGuardSettings,
  results: AnalyzeMediaResponse[],
): PartitionResult {
  const awaiting: { idx: number; promise: Promise<RawPrediction> }[] = [];
  const uniqueToRun: PendingUniqueItem[] = [];
  const batchByKey = new Map<string, PendingUniqueItem>();

  for (const [idx, item] of items.entries()) {
    const cacheable = item.mediaKind !== "video";
    const cachedRaw = cacheable ? predictionCache.get(item.key) : undefined;
    if (cachedRaw) {
      results.splice(idx, 1, {
        ok: true,
        decision: evaluatePrediction(cachedRaw, settings),
        raw: cachedRaw,
        cached: true,
        latencyMs: 0,
      });
      continue;
    }

    const existingFlight = cacheable
      ? inFlightRequests.get(item.key)
      : undefined;
    if (existingFlight) {
      awaiting.push({ idx, promise: existingFlight });
      continue;
    }

    const sameBatch = cacheable ? batchByKey.get(item.key) : undefined;
    if (sameBatch) {
      sameBatch.slotIndices.push(idx);
      continue;
    }

    const entry = createFlightEntry(item, idx, cacheable);
    uniqueToRun.push(entry);
    if (cacheable) batchByKey.set(item.key, entry);
  }

  return { awaiting, uniqueToRun };
}

// Construct a safe non-blurring error response for failed decode or inference slots
function makeErrorResponse(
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

// Settle batch slots that attached to an already-running in-flight prediction
async function resolveAwaitingFlights(
  awaiting: readonly { idx: number; promise: Promise<RawPrediction> }[],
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
        decision: evaluatePrediction(outcome.value, settings),
        raw: outcome.value,
        cached: true,
        latencyMs: Math.round(performance.now() - startedAt),
      });
    } else {
      results.splice(
        entry.idx,
        1,
        makeErrorResponse("In-flight inference failed", startedAt),
      );
    }
  }
}

interface DecodedUniqueItem {
  pending: PendingUniqueItem;
  bitmap: ImageBitmap;
}

function collectDecodedUnique(
  uniqueToRun: readonly PendingUniqueItem[],
  decoded: readonly PromiseSettledResult<ImageBitmap>[],
  results: AnalyzeMediaResponse[],
  startedAt: number,
): DecodedUniqueItem[] {
  const valid: DecodedUniqueItem[] = [];
  for (const [pos, pending] of uniqueToRun.entries()) {
    const outcome = decoded.at(pos);
    if (outcome?.status === "fulfilled") {
      valid.push({ pending, bitmap: outcome.value });
      continue;
    }
    inFlightRequests.delete(pending.item.key);
    pending.rejectFlight(new Error("Bitmap decode failed"));
    for (const slotIdx of pending.slotIndices) {
      results.splice(
        slotIdx,
        1,
        makeErrorResponse("Bitmap decode failed", startedAt),
      );
    }
  }
  return valid;
}

// Run either the lightweight NSFW-only batch or the full 640x640 2x2 Spatial Atlas pipeline
async function runBatchInference(
  valid: readonly DecodedUniqueItem[],
  settings: GazeGuardSettings,
): Promise<BatchCellOutcome> {
  const bitmaps = valid.map((entry) => entry.bitmap);
  const needsPeople = settings.blurFemaleFaces || settings.blurMaleFaces;

  if (!needsPeople) {
    const nsfwScores = settings.blurNsfw
      ? await classifyNsfwBatch(bitmaps)
      : bitmaps.map(() => ZERO_NSFW);
    return {
      predictions: nsfwScores.map((nsfw) => ({ nsfw, faces: [] })),
      partialFlags: bitmaps.map(() => true),
    };
  }

  const { canvas: atlas, cells, rgba } = packAtlas(bitmaps);
  const scrfdResult = await detectFacesScrfd(atlas, ATLAS_SIZE, rgba);
  const groupedFaces = groupScrfdFacesByCell(scrfdResult.faces, cells);
  await runBatchedGenderStage(bitmaps, groupedFaces, settings);
  return resolveBatchCells({
    bitmaps,
    atlasCanvas: atlas,
    atlasRgba: rgba,
    cells,
    groupedFaces,
    settings,
  });
}

function storeCachedBatchEntry(
  item: AnalyzeMediaRequest,
  raw: RawPrediction,
  isPartial: boolean,
  canPersist: boolean,
): void {
  if (item.mediaKind === "video") return;
  if (canPersist) {
    if (isPartial) markPartialPredictionKey(item.key);
    predictionCache.set(item.key, raw);
  }
  inFlightRequests.delete(item.key);
}

// Store batch predictions in cache when generation still matches, settle flights, and fill slots
function commitBatchPredictions(input: {
  valid: readonly DecodedUniqueItem[];
  outcome: BatchCellOutcome;
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
  perItemMs: number;
  startGen: number;
}): void {
  const canPersist = input.startGen === getCacheGeneration();
  for (const [pos, entry] of input.valid.entries()) {
    const raw = input.outcome.predictions.at(pos);
    if (!raw) continue;
    storeCachedBatchEntry(
      entry.pending.item,
      raw,
      Boolean(input.outcome.partialFlags.at(pos)),
      canPersist,
    );
    entry.pending.resolveFlight(raw);

    const decision = evaluatePrediction(raw, input.settings);
    for (const [dupPos, slotIdx] of entry.pending.slotIndices.entries()) {
      input.results.splice(slotIdx, 1, {
        ok: true,
        decision,
        raw,
        cached: dupPos > 0,
        latencyMs: dupPos > 0 ? 0 : input.perItemMs,
      });
    }
  }
}

function failPendingEntries(
  pendingList: readonly PendingUniqueItem[],
  error: unknown,
  results: AnalyzeMediaResponse[],
  startedAt: number,
): void {
  const message = error instanceof Error ? error.message : String(error);
  for (const pending of pendingList) {
    inFlightRequests.delete(pending.item.key);
    pending.rejectFlight(error);
    for (const slotIdx of pending.slotIndices) {
      results.splice(slotIdx, 1, makeErrorResponse(message, startedAt));
    }
  }
}

// Warm ORT sessions and decode bitmaps together while closing fulfilled bitmaps if warmup rejects
async function warmAndDecodeUnique(
  uniqueToRun: readonly PendingUniqueItem[],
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
  return collectDecodedUnique(uniqueToRun, decoded, results, startedAt);
}

// Execute batch inference under timeout while closing bitmaps inside serialized execution
async function runSerializedBatchWithTimeout(
  valid: readonly DecodedUniqueItem[],
  settings: GazeGuardSettings,
): Promise<BatchCellOutcome> {
  let cancelled = false;
  return withInferenceTimeout(
    serializeInference(async () => {
      try {
        if (cancelled) {
          throw new Error("Batch inference cancelled after timeout");
        }
        return await runBatchInference(valid, settings);
      } finally {
        for (const entry of valid) {
          entry.bitmap.close();
        }
      }
    }),
    () => {
      cancelled = true;
    },
  );
}

// Analyze up to 4 media requests using a crisp 640x640 2x2 Spatial Atlas with deduplication
export async function analyzeBatchPayload(
  request: AnalyzeBatchRequest,
  settings: GazeGuardSettings,
): Promise<AnalyzeBatchResponse> {
  const startedAt = performance.now();
  const items = request.items;
  if (items.length === 0) {
    return { ok: true, results: [], batchLatencyMs: 0 };
  }
  if (items.length === 1) {
    const first = items.at(0);
    if (!first) return { ok: true, results: [], batchLatencyMs: 0 };
    const single = await analyzeMediaPayload(first, settings);
    return { ok: true, results: [single], batchLatencyMs: single.latencyMs };
  }

  const results = Array.from<AnalyzeMediaResponse>({ length: items.length });
  const { awaiting, uniqueToRun } = partitionBatchItems(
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

  // Capture cache generation before decoding so settings changes never poison fresh caches
  const startGen = getCacheGeneration();
  const valid = await warmAndDecodeUnique(uniqueToRun, results, startedAt);

  if (valid.length > 0) {
    try {
      const outcome = await runSerializedBatchWithTimeout(valid, settings);
      const elapsed = Math.round(performance.now() - startedAt);
      const perItemMs = Math.max(1, Math.round(elapsed / valid.length));
      commitBatchPredictions({
        valid,
        outcome,
        settings,
        results,
        perItemMs,
        startGen,
      });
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
