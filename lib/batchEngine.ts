// High-resolution 640x640 guttered Spatial Atlas batch engine with stage-bitmask & dHash caching.

import {
  evaluateFaces,
  evaluateNsfw,
  evaluatePrediction,
} from "./classifier.ts";
import { ZERO_NSFW } from "./constants.ts";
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
  computeFaceStageMask,
  expandFaceToBodyBox,
  findMatchingPersonIndex,
  fuseGenderProbabilities,
  inFlightRequests,
  makeErrorResponse,
  padFaceBox,
  serializeInference,
  shouldVerifyFaceWithHead,
  unionBoxes,
  warmUpInferenceEngine,
  withInferenceTimeout,
} from "./inferenceEngine.ts";
import {
  type InferencePriority,
  PRIORITY_PREFETCH,
  PRIORITY_VIEWPORT,
} from "./inferenceScheduler.ts";
import { decodeMediaBitmap } from "./mediaDecoder.ts";
import { detectPersonsYolo, type PersonDetection } from "./personDetector.ts"; // Person detector for atlas coverage
import {
  buildFlightKey,
  type CachedPrediction,
  computeBitmapDHash,
  lookupPersistentDHash,
  lookupPersistentPrediction,
  STAGE_NSFW,
  STAGE_REGION_BOXES,
  STAGE_YOLO,
  storePrediction,
} from "./predictionStore.ts";
import {
  ATLAS_SIZE,
  type AtlasCell,
  type CellFaceEntry,
  groupAtlasPersonsByCell,
  groupScrfdFacesByCell,
  packAtlas,
  scaleKeypoints,
  toBitmapBox,
} from "./spatialAtlas.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  DetectedFaceSummary,
  GazeGuardSettings,
  RawPrediction,
} from "./types.ts";

// Thresholds tuned for guttered 640x640 Spatial Atlas cells with fair round-robin caps
const ATLAS_YOLO_MIN_BOX = 0.015;
const MAX_BATCH_UPPER_CHECKS = 10;
const MAX_UPPER_PER_CELL = 3;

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

    const pxBox = toBitmapBox(item.entry.normBox, item.bitmap);
    const faceSize = Math.max(pxBox[2], pxBox[3]);

    // Crop from full-resolution bitmap using cell-local normBox so coordinates never drift
    if (shouldVerifyFaceWithHead(pred.probFemale, settings, faceSize)) {
      headTargets.push(item.entry);
      headCrops.push(
        buildFaceHeadCrop(
          item.bitmap,
          pxBox,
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

// Match faces to cell person boxes and return unclaimed foreground persons for that cell
function collectUnclaimedForCell(input: {
  cellPersons: readonly PersonDetection[];
  faceEntries: readonly CellFaceEntry[];
  prediction: RawPrediction;
}): PersonDetection[] {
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
  return input.cellPersons
    .filter((_, pIdx) => !claimed.has(pIdx))
    .slice(0, MAX_UPPER_PER_CELL);
}

// Allocate unclaimed person checks round-robin across cells so Cell 0 crowds cannot starve Cells 1-3
function selectRoundRobinUpperChecks(
  unclaimedByCell: readonly {
    cellIdx: number;
    bitmap: ImageBitmap;
    persons: readonly PersonDetection[];
  }[],
): UpperCheckItem[] {
  const upperChecks: UpperCheckItem[] = [];
  for (let round = 0; round < MAX_UPPER_PER_CELL; round += 1) {
    for (const bucket of unclaimedByCell) {
      if (upperChecks.length >= MAX_BATCH_UPPER_CHECKS) return upperChecks;
      const person = bucket.persons.at(round);
      if (!person) continue;
      upperChecks.push({
        cellIndex: bucket.cellIdx,
        person,
        crop: buildUpperBodyCrop(bucket.bitmap, person.box),
      });
    }
  }
  return upperChecks;
}

// Classify all unclaimed people across the batch in one MobileNetV4 call and attach results
async function classifyAndAttachUpperChecks(
  upperChecks: readonly UpperCheckItem[],
  predictions: CachedPrediction[],
): Promise<void> {
  if (upperChecks.length === 0) return;
  const upperResults = await classifyHeadBatchGender(
    upperChecks.map((item) => item.crop),
  );
  for (const [pos, item] of upperChecks.entries()) {
    const upper = upperResults.at(pos);
    predictions.at(item.cellIndex)?.raw.faces.push({
      confidence: item.person.confidence,
      gender: upper?.gender ?? "unknown",
      genderScore: upper?.genderScore ?? 0.04,
      age: 25,
      boxAreaRatio: item.person.box.width * item.person.box.height,
      box: item.person.box,
    });
  }
}

// Map atlas YOLOv10n detections into cells, tighten face body boxes, and run fair upper-body checks
async function applyAtlasYoloStage(input: {
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  atlasRgba: Uint8ClampedArray;
  cells: readonly AtlasCell[];
  groupedFaces: readonly CellFaceEntry[][];
  needYoloIndices: readonly number[];
  entries: CachedPrediction[];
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
  const unclaimedByCell: {
    cellIdx: number;
    bitmap: ImageBitmap;
    persons: PersonDetection[];
  }[] = [];

  for (const cellIdx of input.needYoloIndices) {
    const entry = input.entries.at(cellIdx);
    const bitmap = input.bitmaps.at(cellIdx);
    if (!entry || !bitmap) continue;
    entry.stagesRun |= STAGE_YOLO | STAGE_REGION_BOXES;

    const cellPersons = personsByCell.at(cellIdx) ?? [];
    if (cellPersons.length === 0) continue;
    const persons = collectUnclaimedForCell({
      cellPersons,
      faceEntries: input.groupedFaces.at(cellIdx) ?? [],
      prediction: entry.raw,
    });
    if (persons.length > 0) unclaimedByCell.push({ cellIdx, bitmap, persons });
  }
  await classifyAndAttachUpperChecks(
    selectRoundRobinUpperChecks(unclaimedByCell),
    input.entries,
  );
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

// Seed each batch slot with face-stage results and collect unconfirmed cells for NSFW/YOLO
function buildInitialBatchEntries(input: {
  bitmaps: readonly ImageBitmap[];
  groupedFaces: readonly CellFaceEntry[][];
  settings: GazeGuardSettings;
}): {
  entries: CachedPrediction[];
  uncertainIndices: number[];
  uncertainBitmaps: ImageBitmap[];
} {
  const entries = Array.from<CachedPrediction>({
    length: input.bitmaps.length,
  });
  const baseFaceMask = computeFaceStageMask(input.settings);
  const uncertainIndices: number[] = [];
  const uncertainBitmaps: ImageBitmap[] = [];

  for (const [idx, bitmap] of input.bitmaps.entries()) {
    const summaries = (input.groupedFaces.at(idx) ?? []).map((entry) =>
      toFaceSummary(entry),
    );
    const confirmed =
      input.settings.blurMode === "full" &&
      evaluateFaces(summaries, input.settings).matched;
    entries.splice(idx, 1, {
      raw: { nsfw: ZERO_NSFW, faces: summaries },
      stagesRun: baseFaceMask,
    });
    if (!confirmed) {
      uncertainIndices.push(idx);
      uncertainBitmaps.push(bitmap);
    }
  }
  return { entries, uncertainIndices, uncertainBitmaps };
}

async function resolveBatchCells(input: {
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  atlasRgba: Uint8ClampedArray;
  cells: readonly AtlasCell[];
  groupedFaces: CellFaceEntry[][];
  settings: GazeGuardSettings;
}): Promise<CachedPrediction[]> {
  const { entries, uncertainIndices, uncertainBitmaps } =
    buildInitialBatchEntries(input);

  // Run NSFW only for cells not already confirmed by face policy
  const nsfwResults = input.settings.blurNsfw
    ? await classifyNsfwBatch(uncertainBitmaps)
    : uncertainBitmaps.map(() => ZERO_NSFW);

  const needYoloIndices: number[] = [];
  for (const [pos, cellIdx] of uncertainIndices.entries()) {
    const entry = entries.at(cellIdx);
    if (!entry) continue;
    entry.raw.nsfw = nsfwResults.at(pos) ?? ZERO_NSFW;
    if (input.settings.blurNsfw) entry.stagesRun |= STAGE_NSFW;
    if (needsCellYolo(entry.raw, input.settings)) {
      needYoloIndices.push(cellIdx);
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
    entries,
  });
  return entries;
}

interface PendingUniqueItem {
  item: AnalyzeMediaRequest;
  flightKey: string;
  slotIndices: number[];
  resolveFlight: (entry: CachedPrediction) => void;
  rejectFlight: (reason: unknown) => void;
}

interface PartitionResult {
  awaiting: { idx: number; promise: Promise<CachedPrediction> }[];
  uniqueToRun: PendingUniqueItem[];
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
    console.warn("batchEngine: in-flight inference failed", error);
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
async function partitionBatchItems(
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
async function resolveAwaitingFlights(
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
  dHash: string | undefined;
}

// Fill every duplicate slot sharing the same deduplicated batch key
function commitSingleSlot(input: {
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
  results: AnalyzeMediaResponse[],
  startedAt: number,
): void {
  inFlightRequests.delete(pending.flightKey);
  pending.rejectFlight(new Error("Bitmap decode failed"));
  for (const slotIdx of pending.slotIndices) {
    results.splice(
      slotIdx,
      1,
      makeErrorResponse("Bitmap decode failed", startedAt),
    );
  }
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
      failDecodeSlot(pending, input.results, input.startedAt);
      continue;
    }

    const bitmap = outcome.value;
    const cacheable = pending.item.mediaKind !== "video";
    const dHash = cacheable ? computeBitmapDHash(bitmap) : undefined;
    const hashHit = dHash
      ? await lookupPersistentDHash(dHash, input.settings)
      : undefined;

    // A perceptual hash may only skip inference for protective verdicts
    if (hashHit && evaluatePrediction(hashHit.raw, input.settings).shouldBlur) {
      bitmap.close();
      if (cacheable) {
        storePrediction(pending.item.key, hashHit, dHash);
        inFlightRequests.delete(pending.flightKey);
      }
      pending.resolveFlight(hashHit);
      commitSingleSlot({
        pending,
        entry: hashHit,
        settings: input.settings,
        results: input.results,
        latencyMs: 0,
      });
      continue;
    }
    valid.push({ pending, bitmap, dHash });
  }
  return valid;
}

// Run either the lightweight NSFW-only batch or the full 640x640 guttered Spatial Atlas pipeline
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

// Store batch predictions in L1/L1.5/L2 caches, settle flights, and fill ordered slots
function commitBatchPredictions(input: {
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

function failPendingEntries(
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
async function warmAndDecodeUnique(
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

// Execute batch inference under timeout and priority scheduling while closing bitmaps safely
async function runSerializedBatchWithTimeout(
  valid: readonly DecodedUniqueItem[],
  settings: GazeGuardSettings,
  priority: InferencePriority,
): Promise<CachedPrediction[]> {
  let cancelled = false;
  return withInferenceTimeout(
    serializeInference(
      async () => {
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
      },
      { priority },
    ),
    () => {
      cancelled = true;
    },
  );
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
  if (items.length === 1) {
    const first = items.at(0);
    if (!first) return { ok: true, results: [], batchLatencyMs: 0 };
    const single = await analyzeMediaPayload(first, settings);
    return { ok: true, results: [single], batchLatencyMs: single.latencyMs };
  }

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
      const entries = await runSerializedBatchWithTimeout(
        valid,
        settings,
        priority,
      );
      const elapsed = Math.round(performance.now() - startedAt);
      const perItemMs = Math.max(1, Math.round(elapsed / valid.length));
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
