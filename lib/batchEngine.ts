// High-resolution 640x640 guttered Spatial Atlas batch engine with stage-bitmask & dHash caching.

// Flight deduplication, atlas packing, and shared person geometry imports
import {
  commitBatchPredictions,
  type DecodedUniqueItem,
  failPendingEntries,
  partitionBatchItems,
  resolveAwaitingFlights,
  warmAndDecodeUnique,
} from "./batchFlights.ts";
import { evaluateFaces, evaluateNsfw } from "./classifier.ts";
import { SCRFD_SINGLE_SIZE, ZERO_NSFW } from "./constants.ts";
import { detectFacesScrfd } from "./faceDetector.ts";
import {
  type BatchGenderItem,
  classifyFaceBatchGenderAge,
  hasWebGpu,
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
  resolveYoloThreshold,
  serializeInference,
  withInferenceTimeout,
} from "./inferenceEngine.ts";
import {
  type InferencePriority,
  PRIORITY_PREFETCH,
  PRIORITY_VIEWPORT,
} from "./inferenceScheduler.ts";
import { clamp01 } from "./math.ts";
import { detectPersonsYolo, type PersonDetection } from "./personDetector.ts";
import {
  appendRemainingUnclaimed,
  claimMatchedPersons,
  computeFaceStageMask,
  expandFaceToBodyBox,
  fuseGenderProbabilities,
  isNarrowProfileFace,
  shouldVerifyFaceWithHead,
} from "./personGeometry.ts";
import {
  type CachedPrediction,
  STAGE_NSFW,
  STAGE_REGION_BOXES,
  STAGE_YOLO,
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
  AnalyzeMediaResponse,
  DetectedFaceSummary,
  GazeGuardSettings,
  RawPrediction,
} from "./types.ts";

// Thresholds tuned for guttered 640x640 Spatial Atlas cells with fair round-robin caps
const ATLAS_YOLO_MIN_BOX = 0.015;
const MAX_BATCH_FACES = 24;
const MAX_BATCH_UPPER_CHECKS = 10;
const MAX_UPPER_PER_CELL = 3;

// Gather faces round-robin across cells so Cell 0 crowds cannot starve Cells 1-3
function collectFlatBatchFaces(
  bitmaps: readonly ImageBitmap[],
  groupedFaces: readonly CellFaceEntry[][],
): {
  flatEntries: { entry: CellFaceEntry; bitmap: ImageBitmap }[];
  batchItems: BatchGenderItem[];
} {
  const flatEntries: { entry: CellFaceEntry; bitmap: ImageBitmap }[] = [];
  const batchItems: BatchGenderItem[] = [];
  const maxDepth = Math.max(0, ...groupedFaces.map((bucket) => bucket.length));

  for (let round = 0; round < maxDepth; round += 1) {
    for (const [cellIdx, bucket] of groupedFaces.entries()) {
      if (flatEntries.length >= MAX_BATCH_FACES) {
        return { flatEntries, batchItems };
      }
      const entry = bucket.at(round);
      const bitmap = bitmaps.at(cellIdx);
      if (!entry || !bitmap) continue;
      flatEntries.push({ entry, bitmap });
      batchItems.push({
        source: bitmap,
        box: toBitmapBox(entry.cropBox, bitmap),
        keypoints: scaleKeypoints(entry.normKeypoints, bitmap),
      });
    }
  }
  return { flatEntries, batchItems };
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

// Collect borderline, small, or profile face crops for secondary FairFace verification
function collectHeadTargets(
  bitmaps: readonly ImageBitmap[],
  groupedFaces: readonly CellFaceEntry[][],
  settings: GazeGuardSettings,
): {
  headTargets: { entry: CellFaceEntry; uncertainCrop: boolean }[];
  headCrops: HeadCropRect[];
} {
  const headTargets: { entry: CellFaceEntry; uncertainCrop: boolean }[] = [];
  const headCrops: HeadCropRect[] = [];
  for (const [cellIdx, bucket] of groupedFaces.entries()) {
    const bitmap = bitmaps.at(cellIdx);
    if (!bitmap) continue;
    for (const entry of bucket) {
      if (!entry.gaClassified) continue;
      const pxBox = toBitmapBox(entry.cropBox, bitmap);
      const kps = scaleKeypoints(entry.normKeypoints, bitmap);
      const profile = isNarrowProfileFace(kps, pxBox[2]);
      const faceSize = Math.max(pxBox[2], pxBox[3]);
      if (
        !shouldVerifyFaceWithHead(entry.probFemale, settings, faceSize, profile)
      ) {
        continue;
      }
      headTargets.push({ entry, uncertainCrop: profile || faceSize < 48 });
      headCrops.push(buildFaceHeadCrop(bitmap, pxBox, kps));
    }
  }
  return { headTargets, headCrops };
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
  for (const [idx, item] of flatEntries.entries()) {
    const pred = predictions.at(idx);
    if (!pred) continue;
    item.entry.gaClassified = true;
    item.entry.gender = pred.gender;
    item.entry.genderScore = pred.genderScore;
    item.entry.probFemale = pred.probFemale;
    item.entry.age = pred.age;
  }

  const { headTargets, headCrops } = collectHeadTargets(
    bitmaps,
    groupedFaces,
    settings,
  );
  const headResults = await classifyHeadBatchGender(headCrops);
  for (const [pos, target] of headTargets.entries()) {
    const head = headResults.at(pos);
    if (!head) continue;
    const fused = fuseGenderProbabilities(
      target.entry.probFemale,
      head.femaleProb,
      target.uncertainCrop,
    );
    target.entry.gender = fused.gender;
    target.entry.genderScore = fused.genderScore;
    target.entry.probFemale = fused.probFemale;
  }
}

interface UpperCheckItem {
  cellIndex: number;
  person: PersonDetection;
  crop: HeadCropRect;
}

// Allocate unclaimed person checks round-robin across cells and return any capped overflow
function selectRoundRobinUpperChecks(
  unclaimedByCell: readonly {
    cellIdx: number;
    bitmap: ImageBitmap;
    persons: readonly PersonDetection[];
  }[],
): {
  selected: UpperCheckItem[];
  overflow: { cellIdx: number; person: PersonDetection }[];
} {
  const selected: UpperCheckItem[] = [];
  const overflow: { cellIdx: number; person: PersonDetection }[] = [];
  for (let round = 0; round < MAX_UPPER_PER_CELL; round += 1) {
    for (const bucket of unclaimedByCell) {
      const person = bucket.persons.at(round);
      if (!person) continue;
      if (selected.length >= MAX_BATCH_UPPER_CHECKS) {
        overflow.push({ cellIdx: bucket.cellIdx, person });
        continue;
      }
      selected.push({
        cellIndex: bucket.cellIdx,
        person,
        crop: buildUpperBodyCrop(bucket.bitmap, person.box),
      });
    }
  }
  return { selected, overflow };
}

// Classify unclaimed people via FairFace, or mark unknown directly when both genders blur
async function classifyAndAttachUpperChecks(
  upperChecks: readonly UpperCheckItem[],
  predictions: CachedPrediction[],
  settings: GazeGuardSettings,
): Promise<void> {
  if (upperChecks.length === 0) return;
  const bothGenders = settings.blurFemaleFaces && settings.blurMaleFaces;
  const upperResults = bothGenders
    ? []
    : await classifyHeadBatchGender(upperChecks.map((item) => item.crop));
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

function appendOverflowUpperChecks(
  overflow: readonly { cellIdx: number; person: PersonDetection }[],
  entries: CachedPrediction[],
  settings: GazeGuardSettings,
): void {
  for (const item of overflow) {
    const target = entries.at(item.cellIdx);
    if (!target) continue;
    appendRemainingUnclaimed({
      unclaimed: [item.person],
      nsfw: target.raw.nsfw,
      settings,
      summaries: target.raw.faces,
      limit: 0,
    });
  }
}

// Map atlas YOLOv10n detections into cells, claim unique bodies, and handle overflow safely
async function applyAtlasYoloStage(input: {
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  atlasRgba: Uint8ClampedArray;
  cells: readonly AtlasCell[];
  groupedFaces: readonly CellFaceEntry[][];
  needYoloIndices: readonly number[];
  entries: CachedPrediction[];
  settings: GazeGuardSettings;
}): Promise<void> {
  if (input.needYoloIndices.length === 0) return;

  const atlasPersons = await detectPersonsYolo(
    input.atlasCanvas,
    ATLAS_YOLO_MIN_BOX,
    input.atlasRgba,
    resolveYoloThreshold(input.settings.strictness),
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
    const rawBoxes = (input.groupedFaces.at(cellIdx) ?? []).map(
      (face) => face.normBox,
    );
    const claimed = claimMatchedPersons(rawBoxes, cellPersons, entry.raw.faces);
    const unclaimed = cellPersons.filter((_, pIdx) => !claimed.has(pIdx));
    if (unclaimed.length === 0) continue;

    // Queue up to 3 unclaimed people per cell and forward overflow safely in strict/NSFW scenes
    unclaimedByCell.push({
      cellIdx,
      bitmap,
      persons: unclaimed.slice(0, MAX_UPPER_PER_CELL),
    });
    appendRemainingUnclaimed({
      unclaimed,
      nsfw: entry.raw.nsfw,
      settings: input.settings,
      summaries: entry.raw.faces,
      limit: MAX_UPPER_PER_CELL,
    });
  }
  const { selected, overflow } = selectRoundRobinUpperChecks(unclaimedByCell);
  await classifyAndAttachUpperChecks(selected, input.entries, input.settings);
  appendOverflowUpperChecks(overflow, input.entries, input.settings);
}

// Decide whether a batch cell still requires a YOLOv10n person-detection pass
function needsCellYolo(
  prediction: RawPrediction,
  settings: GazeGuardSettings,
  useWebGpu: boolean,
  bitmapMaxDim: number,
): boolean {
  const nsfwMatched =
    settings.blurNsfw &&
    evaluateNsfw(prediction.nsfw, settings.strictness).matched;
  if (nsfwMatched) return false;
  if (settings.blurMode === "region") {
    if (useWebGpu) return true;
    const matched = evaluateFaces(prediction.faces, settings).matched;
    const largeFace = prediction.faces.some((f) => f.boxAreaRatio >= 0.25);
    return !(matched && (largeFace || bitmapMaxDim <= 180));
  }
  const isFlatDrawing =
    prediction.faces.length === 0 &&
    prediction.nsfw.drawing >= 0.72 &&
    settings.strictness < 0.75;
  return !isFlatDrawing && settings.strictness >= 0.45;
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
    if (confirmed) {
      continue;
    }

    uncertainIndices.push(idx);
    uncertainBitmaps.push(bitmap);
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

  const useWebGpu = await hasWebGpu();
  const needYoloIndices: number[] = [];
  for (const [pos, cellIdx] of uncertainIndices.entries()) {
    const entry = entries.at(cellIdx);
    const bitmap = input.bitmaps.at(cellIdx);
    if (!entry || !bitmap) continue;
    entry.raw.nsfw = nsfwResults.at(pos) ?? ZERO_NSFW;
    if (input.settings.blurNsfw) entry.stagesRun |= STAGE_NSFW;
    if (
      needsCellYolo(
        entry.raw,
        input.settings,
        useWebGpu,
        Math.max(bitmap.width, bitmap.height),
      )
    ) {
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
    settings: input.settings,
  });
  return entries;
}

// Skip atlas packing when cache/dHash hits leave a single uncached bitmap
async function runSingleBitmapFallback(
  bitmap: ImageBitmap,
  settings: GazeGuardSettings,
): Promise<CachedPrediction> {
  const scrfd = await detectFacesScrfd(bitmap, SCRFD_SINGLE_SIZE);
  const { layout } = scrfd;
  const directFaces: CellFaceEntry[] = scrfd.faces.map((face) => {
    const cropBox = {
      x: (face.box[0] - layout.offsetX) / layout.targetWidth,
      y: (face.box[1] - layout.offsetY) / layout.targetHeight,
      width: Math.max(0.01, face.box[2] / layout.targetWidth),
      height: Math.max(0.01, face.box[3] / layout.targetHeight),
    };
    const x = clamp01(cropBox.x);
    const y = clamp01(cropBox.y);
    return {
      face,
      cropBox,
      normBox: {
        x,
        y,
        width: Math.max(0.01, clamp01(cropBox.x + cropBox.width) - x),
        height: Math.max(0.01, clamp01(cropBox.y + cropBox.height) - y),
      },
      normKeypoints: face.keypoints.map(
        ([kx, ky]) =>
          [
            (kx - layout.offsetX) / layout.targetWidth,
            (ky - layout.offsetY) / layout.targetHeight,
          ] as const,
      ),
      gaClassified: false,
      gender: "unknown",
      genderScore: 0,
      probFemale: 0.5,
      age: 0,
    };
  });
  const groupedFaces: CellFaceEntry[][] = [directFaces];
  await runBatchedGenderStage([bitmap], groupedFaces, settings);
  const summaries = (groupedFaces.at(0) ?? []).map((entry) =>
    toFaceSummary(entry),
  );
  let stagesRun = computeFaceStageMask(settings);
  if (
    settings.blurMode === "full" &&
    evaluateFaces(summaries, settings).matched
  ) {
    return { raw: { nsfw: ZERO_NSFW, faces: summaries }, stagesRun };
  }

  const nsfw = settings.blurNsfw
    ? await classifyNsfwBatch([bitmap])
    : [ZERO_NSFW];
  const nsfwScore = nsfw.at(0) ?? ZERO_NSFW;
  if (settings.blurNsfw) stagesRun |= STAGE_NSFW;
  const raw: RawPrediction = { nsfw: nsfwScore, faces: summaries };
  if (
    !needsCellYolo(
      raw,
      settings,
      await hasWebGpu(),
      Math.max(bitmap.width, bitmap.height),
    )
  ) {
    return { raw, stagesRun };
  }

  // Fall back to direct single-bitmap YOLO when cache hits leave one uncached image
  const persons = await detectPersonsYolo(
    bitmap,
    0.03,
    undefined,
    resolveYoloThreshold(settings.strictness),
  );
  stagesRun |= STAGE_YOLO | STAGE_REGION_BOXES;
  const rawBoxes = (groupedFaces.at(0) ?? []).map((face) => face.normBox);
  const claimed = claimMatchedPersons(rawBoxes, persons, raw.faces);
  const unclaimed = persons.filter((_, pIdx) => !claimed.has(pIdx));
  if (unclaimed.length > 0) {
    const entries: CachedPrediction[] = [{ raw, stagesRun }];
    const { selected } = selectRoundRobinUpperChecks([
      {
        cellIdx: 0,
        bitmap,
        persons: unclaimed.slice(0, MAX_UPPER_PER_CELL),
      },
    ]);
    await classifyAndAttachUpperChecks(selected, entries, settings);
    appendRemainingUnclaimed({
      unclaimed,
      nsfw: raw.nsfw,
      settings,
      summaries: raw.faces,
      limit: MAX_UPPER_PER_CELL,
    });
  }
  return { raw, stagesRun };
}

// Split 4-image high-aspect batches (>=2 wide) into two 1x2 atlases to protect thumbnail pixels
function shouldSplitHighAspectBatch(bitmaps: readonly ImageBitmap[]): boolean {
  if (bitmaps.length !== 4) return false;
  let wideCount = 0;
  for (const bitmap of bitmaps) {
    const aspect = Math.max(1, bitmap.width) / Math.max(1, bitmap.height);
    if (aspect >= 1.6) wideCount += 1;
  }
  return wideCount >= 2;
}

async function runAtlasChunk(
  bitmaps: readonly ImageBitmap[],
  settings: GazeGuardSettings,
): Promise<CachedPrediction[]> {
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

// Run either the lightweight NSFW-only batch or adaptive Spatial Atlas pipeline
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
    return [await runSingleBitmapFallback(firstBitmap, settings)];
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
