// Batched Spatial Atlas inference engine processing up to 10 images per GPU pass.

import { evaluateNsfw, evaluatePrediction } from "./classifier.ts";
import { detectFacesScrfd, type ScrfdFaceDetection } from "./faceDetector.ts";
import {
  type BatchGenderItem,
  classifyFaceBatchGenderAge,
} from "./genderClassifier.ts";
import {
  classifyUpperBodyGender,
  verifyFemaleWithHeadModel,
} from "./headGenderClassifier.ts";
import {
  analyzeMediaPayload,
  classifyNsfwBatch,
  decodeMediaBitmap,
  expandFaceToBodyBox,
  markPartialPredictionKey,
  predictionCache,
  serializeInference,
  warmUpInferenceEngine,
} from "./inferenceEngine.ts";
import { detectPersonsYolo } from "./personDetector.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  DetectedFaceSummary,
  GazeGuardSettings,
  NormalizedBox,
  NsfwScores,
  RawPrediction,
} from "./types.ts";

// Match SCRFD input size 1:1 to avoid extra GPU/canvas resampling
const ATLAS_SIZE = 384;
const ZERO_NSFW: NsfwScores = {
  drawing: 0,
  hentai: 0,
  neutral: 1,
  porn: 0,
  sexy: 0,
};

interface AtlasCell {
  index: number;
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

interface CellFaceEntry {
  face: ScrfdFaceDetection;
  normBox: NormalizedBox;
  normKeypoints: readonly (readonly [number, number])[];
  gender: "male" | "female" | "unknown";
  genderScore: number;
  age: number;
}

let atlasCanvas: HTMLCanvasElement | undefined;
let atlasCtx: CanvasRenderingContext2D | undefined;

function getAtlasSurface(): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  if (!atlasCanvas || !atlasCtx) {
    atlasCanvas = document.createElement("canvas");
    atlasCanvas.width = ATLAS_SIZE;
    atlasCanvas.height = ATLAS_SIZE;
    const ctx = atlasCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for atlas canvas");
    }
    atlasCtx = ctx;
  }
  return { canvas: atlasCanvas, ctx: atlasCtx };
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function getGridCols(count: number): number {
  if (count <= 4) return 2;
  return count <= 9 ? 3 : 4;
}

// Pack multiple decoded bitmaps into a single square Spatial Atlas canvas
function packAtlas(bitmaps: readonly ImageBitmap[]): {
  canvas: HTMLCanvasElement;
  cells: AtlasCell[];
} {
  const { canvas, ctx } = getAtlasSurface();
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, ATLAS_SIZE, ATLAS_SIZE);

  const count = Math.max(1, bitmaps.length);
  const cols = getGridCols(count);
  const rows = Math.ceil(count / cols);
  const cellW = Math.floor(ATLAS_SIZE / cols);
  const cellH = Math.floor(ATLAS_SIZE / rows);
  const cells: AtlasCell[] = [];

  for (const [index, bitmap] of bitmaps.entries()) {
    const col = index % cols;
    const row = Math.floor(index / cols);
    const scale = Math.min(
      cellW / Math.max(1, bitmap.width),
      cellH / Math.max(1, bitmap.height),
    );
    const dw = Math.max(1, Math.round(bitmap.width * scale));
    const dh = Math.max(1, Math.round(bitmap.height * scale));
    const dx = col * cellW + Math.floor((cellW - dw) / 2);
    const dy = row * cellH + Math.floor((cellH - dh) / 2);
    ctx.drawImage(bitmap, dx, dy, dw, dh);
    cells.push({ index, dx, dy, dw, dh });
  }

  return { canvas, cells };
}

// Map an atlas-normalized bounding box back into its owning cell's local coordinates
function mapBoxToCell(
  box: NormalizedBox,
  cells: readonly AtlasCell[],
): { cellIndex: number; localBox: NormalizedBox } | undefined {
  const cx = (box.x + box.width / 2) * ATLAS_SIZE;
  const cy = (box.y + box.height / 2) * ATLAS_SIZE;

  for (const cell of cells) {
    const inside =
      cx >= cell.dx &&
      cx <= cell.dx + cell.dw &&
      cy >= cell.dy &&
      cy <= cell.dy + cell.dh;
    if (!inside) continue;

    const x = clamp01((box.x * ATLAS_SIZE - cell.dx) / cell.dw);
    const y = clamp01((box.y * ATLAS_SIZE - cell.dy) / cell.dh);
    const right = clamp01(
      ((box.x + box.width) * ATLAS_SIZE - cell.dx) / cell.dw,
    );
    const bottom = clamp01(
      ((box.y + box.height) * ATLAS_SIZE - cell.dy) / cell.dh,
    );
    return {
      cellIndex: cell.index,
      localBox: {
        x,
        y,
        width: Math.max(0.02, right - x),
        height: Math.max(0.02, bottom - y),
      },
    };
  }
  return undefined;
}

// Group SCRFD face detections into per-cell buckets capped at 6 faces
function groupScrfdFacesByCell(
  faces: readonly ScrfdFaceDetection[],
  cells: readonly AtlasCell[],
): CellFaceEntry[][] {
  const grouped: CellFaceEntry[][] = cells.map(() => []);

  for (const face of faces) {
    const mapped = mapBoxToCell(
      {
        x: face.box[0] / ATLAS_SIZE,
        y: face.box[1] / ATLAS_SIZE,
        width: face.box[2] / ATLAS_SIZE,
        height: face.box[3] / ATLAS_SIZE,
      },
      cells,
    );
    if (!mapped) continue;
    const cell = cells.at(mapped.cellIndex);
    const bucket = grouped.at(mapped.cellIndex);
    if (bucket && cell && bucket.length < 6) {
      bucket.push({
        face,
        normBox: mapped.localBox,
        normKeypoints: face.keypoints.map(
          ([kx, ky]) =>
            [(kx - cell.dx) / cell.dw, (ky - cell.dy) / cell.dh] as const,
        ),
        gender: "unknown",
        genderScore: 0,
        age: 0,
      });
    }
  }
  return grouped;
}

// Scale normalized cell keypoints back to full-resolution bitmap coordinates
function scaleKeypoints(
  normKeypoints: readonly (readonly [number, number])[],
  bitmap: ImageBitmap,
): readonly (readonly [number, number])[] {
  return normKeypoints.map(
    ([nx, ny]) => [nx * bitmap.width, ny * bitmap.height] as const,
  );
}

function isTargetCellGender(
  entry: CellFaceEntry,
  settings: GazeGuardSettings,
): boolean {
  if (settings.blurFemaleFaces && entry.gender === "female") return true;
  return settings.blurMaleFaces && entry.gender === "male";
}

// Confirm when at least one detected face matches target gender at high confidence
function hasConfirmedTarget(
  entries: readonly CellFaceEntry[],
  settings: GazeGuardSettings,
): boolean {
  return entries.some(
    (entry) =>
      isTargetCellGender(entry, settings) &&
      entry.genderScore >= Math.max(0.25, 0.7 - settings.strictness * 0.4),
  );
}

async function runBatchedGenderStage(
  bitmaps: readonly ImageBitmap[],
  groupedFaces: CellFaceEntry[][],
): Promise<void> {
  const flatEntries: CellFaceEntry[] = [];
  const batchItems: BatchGenderItem[] = [];

  for (const [cellIdx, bucket] of groupedFaces.entries()) {
    const bitmap = bitmaps.at(cellIdx);
    if (!bitmap) continue;
    for (const entry of bucket) {
      if (flatEntries.length >= 24) break;
      flatEntries.push(entry);
      batchItems.push({
        source: bitmap,
        box: [
          entry.normBox.x * bitmap.width,
          entry.normBox.y * bitmap.height,
          entry.normBox.width * bitmap.width,
          entry.normBox.height * bitmap.height,
        ],
        keypoints: scaleKeypoints(entry.normKeypoints, bitmap),
      });
    }
  }
  if (batchItems.length === 0) return;

  // Crop from full-resolution bitmaps using 5-point alignment for sharp gender classification
  const predictions = await classifyFaceBatchGenderAge(batchItems);
  for (const [idx, entry] of flatEntries.entries()) {
    const pred = predictions.at(idx);
    if (!pred) continue;
    entry.gender = pred.gender;
    entry.genderScore = pred.genderScore;
    entry.age = pred.age;
  }
}

async function checkFairFaceIfNeeded(
  bitmap: ImageBitmap | undefined,
  settings: GazeGuardSettings,
  entries: readonly CellFaceEntry[],
): Promise<void> {
  if (!bitmap || !settings.blurFemaleFaces || settings.blurMaleFaces) return;
  for (const entry of entries) {
    if (entry.gender === "female" || entry.genderScore >= 0.85) continue;
    const [bx, by, bw, bh] = entry.face.box;
    const scaleX = bitmap.width / ATLAS_SIZE;
    const scaleY = bitmap.height / ATLAS_SIZE;
    const isFemale = await verifyFemaleWithHeadModel(bitmap, [
      bx * scaleX,
      by * scaleY,
      bw * scaleX,
      bh * scaleY,
    ]);
    if (isFemale) {
      entry.gender = "female";
      entry.genderScore = 0.78;
      return;
    }
  }
}

// Resolve uncertain cells via NSFW thresholds, FairFace fallback, or YOLO flag
async function resolveUncertainCell(
  bitmap: ImageBitmap | undefined,
  settings: GazeGuardSettings,
  nsfw: NsfwScores,
  entries: readonly CellFaceEntry[],
): Promise<{ prediction: RawPrediction; needsYolo: boolean }> {
  const nsfwMatched =
    settings.blurNsfw && evaluateNsfw(nsfw, settings.strictness).matched;
  const isFlatDrawing =
    entries.length === 0 && nsfw.drawing >= 0.75 && !nsfwMatched;
  if (isFlatDrawing) {
    return { prediction: { nsfw, faces: [] }, needsYolo: false };
  }

  await checkFairFaceIfNeeded(bitmap, settings, entries);

  return {
    prediction: { nsfw, faces: entries.map((e) => toFaceSummary(e)) },
    needsYolo:
      !nsfwMatched && entries.length === 0 && settings.strictness >= 0.45,
  };
}

// Fallback to YOLOv10n full-body + upper-body gender when no faces were detected in a cell
async function applyAtlasYoloFallback(input: {
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  cells: readonly AtlasCell[];
  needYoloIndices: readonly number[];
  predictions: RawPrediction[];
}): Promise<void> {
  if (input.needYoloIndices.length === 0) return;

  const persons = await detectPersonsYolo(input.atlasCanvas);
  const needSet = new Set(input.needYoloIndices);
  for (const person of persons) {
    const mapped = mapBoxToCell(person.box, input.cells);
    if (!mapped || !needSet.has(mapped.cellIndex)) continue;
    const cellBitmap = input.bitmaps.at(mapped.cellIndex);
    const upper = cellBitmap
      ? await classifyUpperBodyGender(cellBitmap, mapped.localBox)
      : { gender: "unknown" as const, genderScore: 0.04 };
    const target = input.predictions.at(mapped.cellIndex);
    target?.faces.push({
      confidence: person.confidence,
      gender: upper.gender,
      genderScore: upper.genderScore,
      age: 25,
      boxAreaRatio: mapped.localBox.width * mapped.localBox.height,
      box: mapped.localBox,
    });
  }
}

async function verifyUncertainCells(input: {
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  cells: readonly AtlasCell[];
  groupedFaces: CellFaceEntry[][];
  settings: GazeGuardSettings;
}): Promise<RawPrediction[]> {
  const predictions = Array.from<RawPrediction>({
    length: input.bitmaps.length,
  });
  const uncertainIndices: number[] = [];
  const uncertainBitmaps: ImageBitmap[] = [];

  for (const [idx, bitmap] of input.bitmaps.entries()) {
    const entries = input.groupedFaces.at(idx) ?? [];
    if (hasConfirmedTarget(entries, input.settings)) {
      predictions.splice(idx, 1, {
        nsfw: ZERO_NSFW,
        faces: entries.map((e) => toFaceSummary(e)),
      });
    } else {
      uncertainIndices.push(idx);
      uncertainBitmaps.push(bitmap);
    }
  }

  // Batch NSFW classification once across all cells not yet confirmed by face+gender
  const nsfwResults = await classifyNsfwBatch(uncertainBitmaps);
  const needYoloIndices: number[] = [];

  for (const [pos, cellIdx] of uncertainIndices.entries()) {
    const nsfw = nsfwResults.at(pos) ?? ZERO_NSFW;
    const entries = input.groupedFaces.at(cellIdx) ?? [];
    const checked = await resolveUncertainCell(
      input.bitmaps.at(cellIdx),
      input.settings,
      nsfw,
      entries,
    );
    predictions.splice(cellIdx, 1, checked.prediction);
    if (checked.needsYolo) needYoloIndices.push(cellIdx);
  }

  // Run one single YOLO pass across the atlas if any 0-face cell remains unflagged
  await applyAtlasYoloFallback({
    bitmaps: input.bitmaps,
    atlasCanvas: input.atlasCanvas,
    cells: input.cells,
    needYoloIndices,
    predictions,
  });
  return predictions;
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

interface DecodedBatchItem {
  idx: number;
  item: AnalyzeMediaRequest;
  bitmap: ImageBitmap;
}

// Partition batch items into cached hits and uncached requests needing inference
function collectCachedAndPending(
  items: readonly AnalyzeMediaRequest[],
  settings: GazeGuardSettings,
  results: AnalyzeMediaResponse[],
): { idx: number; item: AnalyzeMediaRequest }[] {
  const uncached: { idx: number; item: AnalyzeMediaRequest }[] = [];
  for (const [idx, item] of items.entries()) {
    const cachedRaw =
      item.mediaKind === "video" ? undefined : predictionCache.get(item.key);
    if (cachedRaw) {
      results.splice(idx, 1, {
        ok: true,
        decision: evaluatePrediction(cachedRaw, settings),
        raw: cachedRaw,
        cached: true,
        latencyMs: 0,
      });
    } else {
      uncached.push({ idx, item });
    }
  }
  return uncached;
}

function collectDecodedBitmaps(
  uncached: readonly { idx: number; item: AnalyzeMediaRequest }[],
  decoded: readonly PromiseSettledResult<ImageBitmap>[],
  results: AnalyzeMediaResponse[],
  startedAt: number,
): DecodedBatchItem[] {
  const validItems: DecodedBatchItem[] = [];
  for (const [pos, entry] of uncached.entries()) {
    const outcome = decoded.at(pos);
    if (outcome?.status === "fulfilled") {
      validItems.push({ ...entry, bitmap: outcome.value });
    } else {
      results.splice(entry.idx, 1, {
        ok: false,
        decision: { shouldBlur: false, reason: "error", confidence: 0 },
        cached: false,
        latencyMs: Math.round(performance.now() - startedAt),
        error: "Bitmap decode failed",
      });
    }
  }
  return validItems;
}

interface StoreBatchInput {
  validItems: readonly DecodedBatchItem[];
  rawList: readonly RawPrediction[];
  settings: GazeGuardSettings;
  results: AnalyzeMediaResponse[];
  elapsed: number;
}

// Persist computed batch predictions in cache and populate ordered response slots
function storeBatchResults(input: StoreBatchInput): void {
  for (const [pos, entry] of input.validItems.entries()) {
    const raw = input.rawList.at(pos);
    if (!raw) continue;
    if (entry.item.mediaKind !== "video") {
      if (raw.nsfw === ZERO_NSFW) markPartialPredictionKey(entry.item.key);
      predictionCache.set(entry.item.key, raw);
    }
    input.results.splice(entry.idx, 1, {
      ok: true,
      decision: evaluatePrediction(raw, input.settings),
      raw,
      cached: false,
      latencyMs: input.elapsed,
    });
  }
}

// Analyze up to 10 media requests using Spatial Atlas batching on GPU/WASM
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
  const uncached = collectCachedAndPending(items, settings, results);
  if (uncached.length === 0) {
    return {
      ok: true,
      results,
      batchLatencyMs: Math.round(performance.now() - startedAt),
    };
  }

  const [, decoded] = await Promise.all([
    warmUpInferenceEngine(),
    Promise.allSettled(uncached.map(({ item }) => decodeMediaBitmap(item))),
  ]);
  const validItems = collectDecodedBitmaps(
    uncached,
    decoded,
    results,
    startedAt,
  );
  if (validItems.length === 0) {
    return {
      ok: true,
      results,
      batchLatencyMs: Math.round(performance.now() - startedAt),
    };
  }

  try {
    // Pack decoded bitmaps into one Spatial Atlas and run batched SCRFD + GenderAge
    const rawList = await serializeInference(async () => {
      const bitmaps = validItems.map((v) => v.bitmap);
      const { canvas: atlas, cells } = packAtlas(bitmaps);
      const scrfdResult = await detectFacesScrfd(atlas);
      const groupedFaces = groupScrfdFacesByCell(scrfdResult.faces, cells);
      await runBatchedGenderStage(bitmaps, groupedFaces);
      return verifyUncertainCells({
        bitmaps,
        atlasCanvas: atlas,
        cells,
        groupedFaces,
        settings,
      });
    });

    const elapsed = Math.round(performance.now() - startedAt);
    storeBatchResults({ validItems, rawList, settings, results, elapsed });
    return { ok: true, results, batchLatencyMs: elapsed };
  } finally {
    // Release decoded GPU/offscreen bitmaps immediately after batch inference
    for (const entry of validItems) {
      entry.bitmap.close();
    }
  }
}
