// Batched Spatial Atlas inference engine processing up to 10 images per GPU pass.

import { evaluateNsfw, evaluatePrediction } from "./classifier.ts";
import { detectFacesScrfd, type ScrfdFaceDetection } from "./faceDetector.ts";
import { verifyFemaleWithFairFace } from "./fairfaceVerifier.ts";
import {
  type BatchGenderItem,
  classifyFaceBatchGenderAge,
} from "./genderClassifier.ts";
import {
  analyzeMediaPayload,
  classifyNsfwBatch,
  decodeMediaBitmap,
  type EngineState,
  expandFaceToBodyBox,
  getEngine,
  predictionCache,
  serializeInference,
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

// Group SCRFD face detections into per-cell buckets capped at 3 faces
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
    const bucket = grouped.at(mapped.cellIndex);
    if (bucket && bucket.length < 3) {
      bucket.push({
        face,
        normBox: mapped.localBox,
        gender: "unknown",
        genderScore: 0,
        age: 0,
      });
    }
  }
  return grouped;
}

function isTargetCellGender(
  entry: CellFaceEntry,
  settings: GazeGuardSettings,
): boolean {
  if (settings.blurFemaleFaces && entry.gender === "female") return true;
  return settings.blurMaleFaces && entry.gender === "male";
}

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
      });
    }
  }
  if (batchItems.length === 0) return;

  // Crop from full-resolution bitmaps rather than tiny atlas cells for sharp gender classification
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
  scrfdCanvas: HTMLCanvasElement,
  settings: GazeGuardSettings,
  top: CellFaceEntry | undefined,
): Promise<void> {
  if (!settings.blurFemaleFaces || settings.blurMaleFaces || !top) return;
  if (top.gender === "female" || top.genderScore >= 0.92) return;

  const isFemale = await verifyFemaleWithFairFace(
    scrfdCanvas,
    top.face.keypoints,
  );
  if (isFemale) {
    top.gender = "female";
    top.genderScore = 0.78;
  }
}

// Resolve uncertain cells via NSFW thresholds, FairFace fallback, or YOLO flag
async function resolveUncertainCell(
  scrfdCanvas: HTMLCanvasElement,
  settings: GazeGuardSettings,
  nsfw: NsfwScores,
  entries: readonly CellFaceEntry[],
): Promise<{ prediction: RawPrediction; needsYolo: boolean }> {
  const nsfwMatched =
    settings.blurNsfw && evaluateNsfw(nsfw, settings.strictness).matched;
  const isPureDrawing = nsfw.drawing >= 0.7 && !nsfwMatched;
  if (nsfwMatched || isPureDrawing) {
    return { prediction: { nsfw, faces: [] }, needsYolo: false };
  }

  await checkFairFaceIfNeeded(scrfdCanvas, settings, entries.at(0));

  return {
    prediction: { nsfw, faces: entries.map((e) => toFaceSummary(e)) },
    needsYolo: entries.length === 0 && settings.strictness >= 0.45,
  };
}

async function applyAtlasYoloFallback(input: {
  atlasCanvas: HTMLCanvasElement;
  cells: readonly AtlasCell[];
  needYoloIndices: readonly number[];
  predictions: RawPrediction[];
  settings: GazeGuardSettings;
}): Promise<void> {
  if (input.needYoloIndices.length === 0) return;

  const persons = await detectPersonsYolo(input.atlasCanvas);
  const needSet = new Set(input.needYoloIndices);
  for (const person of persons) {
    const mapped = mapBoxToCell(person.box, input.cells);
    if (!mapped || !needSet.has(mapped.cellIndex)) continue;
    const target = input.predictions.at(mapped.cellIndex);
    target?.faces.push({
      confidence: person.confidence,
      gender: input.settings.blurFemaleFaces ? "female" : "male",
      genderScore: 0.6,
      age: 25,
      boxAreaRatio: mapped.localBox.width * mapped.localBox.height,
      box: mapped.localBox,
    });
  }
}

async function verifyUncertainCells(input: {
  engine: EngineState;
  bitmaps: readonly ImageBitmap[];
  atlasCanvas: HTMLCanvasElement;
  scrfdCanvas: HTMLCanvasElement;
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
  const nsfwResults = await classifyNsfwBatch(input.engine, uncertainBitmaps);
  const needYoloIndices: number[] = [];

  for (const [pos, cellIdx] of uncertainIndices.entries()) {
    const nsfw = nsfwResults.at(pos) ?? ZERO_NSFW;
    const entries = input.groupedFaces.at(cellIdx) ?? [];
    const checked = await resolveUncertainCell(
      input.scrfdCanvas,
      input.settings,
      nsfw,
      entries,
    );
    predictions.splice(cellIdx, 1, checked.prediction);
    if (checked.needsYolo) needYoloIndices.push(cellIdx);
  }

  // Run one single YOLO pass across the atlas if any 0-face cell remains unflagged
  await applyAtlasYoloFallback({
    atlasCanvas: input.atlasCanvas,
    cells: input.cells,
    needYoloIndices,
    predictions,
    settings: input.settings,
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

  const [engine, decoded] = await Promise.all([
    getEngine(),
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
        engine,
        bitmaps,
        atlasCanvas: atlas,
        scrfdCanvas: scrfdResult.canvas,
        cells,
        groupedFaces,
        settings,
      });
    });

    const elapsed = Math.round(performance.now() - startedAt);
    for (const [pos, entry] of validItems.entries()) {
      const raw = rawList.at(pos);
      if (!raw) continue;
      if (entry.item.mediaKind !== "video") {
        predictionCache.set(entry.item.key, raw);
      }
      results.splice(entry.idx, 1, {
        ok: true,
        decision: evaluatePrediction(raw, settings),
        raw,
        cached: false,
        latencyMs: elapsed,
      });
    }

    return { ok: true, results, batchLatencyMs: elapsed };
  } finally {
    // Release decoded GPU/offscreen bitmaps immediately after batch inference
    for (const entry of validItems) {
      entry.bitmap.close();
    }
  }
}
