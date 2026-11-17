// Local WebGL/WASM inference engine combining SCRFD face, YOLOv8n body, InsightFace gender/age, and NSFWJS.

import { Human, type Config as HumanConfig } from "@vladmandic/human";

import { evaluateNsfw, evaluatePrediction } from "./classifier.ts";
import { INFERENCE_CACHE_LIMIT, MODEL_INPUT_SIZE } from "./constants.ts";
import {
  detectFacesScrfd,
  getFaceDetectorSession,
  type ScrfdFaceDetection,
} from "./faceDetector.ts";
import {
  getFairFaceSession,
  verifyFemaleWithFairFace,
} from "./fairfaceVerifier.ts";
import { classifyFaceGenderAge, getGenderSession } from "./genderClassifier.ts";
import { LruCache } from "./lruCache.ts";
import {
  detectPersonsYolo,
  getPersonDetectorSession,
  type PersonDetection,
} from "./personDetector.ts";
import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  DetectedFaceSummary,
  GazeGuardSettings,
  NormalizedBox,
  NsfwScores,
  RawPrediction,
} from "./types.ts";

// Minimal TF.js runtime surface exposed by Human to avoid duplicate bundles
interface TensorLike {
  data: () => Promise<Float32Array | Int32Array | Uint8Array>;
  dispose: () => void;
}

interface GraphModelLike {
  predict: (input: TensorLike) => TensorLike;
}

interface TfRuntimeLike {
  enableProdMode: () => void;
  zeros: (shape: number[]) => TensorLike;
  loadGraphModel: (url: string) => Promise<GraphModelLike>;
  tidy: (fn: () => TensorLike) => TensorLike;
  dispose: (tensor: TensorLike) => void;
  cast: (tensor: TensorLike, dtype: "float32") => TensorLike;
  div: (tensor: TensorLike, divisor: number) => TensorLike;
  expandDims: (tensor: TensorLike, axis: number) => TensorLike;
  stack: (tensors: TensorLike[]) => TensorLike;
  browser: {
    fromPixels: (source: HTMLCanvasElement) => TensorLike;
  };
}

export interface EngineState {
  human: Human;
  nsfwModel: GraphModelLike;
  nsfwCanvas: HTMLCanvasElement;
  nsfwCtx: CanvasRenderingContext2D;
}

export const predictionCache = new LruCache<string, RawPrediction>(
  INFERENCE_CACHE_LIMIT,
);
const partialCacheKeys = new Set<string>();
const inFlightRequests = new Map<string, Promise<RawPrediction>>();
let enginePromise: Promise<EngineState> | undefined;

export function markPartialPredictionKey(key: string): void {
  partialCacheKeys.add(key);
}

export function purgePartialPredictionKeys(): void {
  for (const key of partialCacheKeys) {
    predictionCache.delete(key);
  }
  partialCacheKeys.clear();
}

// Configure Human with only TF.js backend initialization and all built-in detectors disabled
function buildHumanConfig(backend: "humangl" | "wasm"): Partial<HumanConfig> {
  const modelBasePath = browser.runtime
    .getURL("/offscreen.html")
    .replace(/offscreen\.html$/, "models/");

  return {
    backend,
    modelBasePath,
    cacheSensitivity: 0,
    warmup: "none",
    debug: false,
    filter: { enabled: false },
    face: { enabled: false },
    body: { enabled: false },
    hand: { enabled: false },
    object: { enabled: false },
    gesture: { enabled: false },
    segmentation: { enabled: false },
  };
}

function createCanvasContext(size: number): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Failed to acquire 2D context on inference canvas");
  }
  return { canvas, ctx };
}

async function createEngine(): Promise<EngineState> {
  let human = new Human(buildHumanConfig("humangl"));
  try {
    await human.load();
    await human.init();
  } catch (error) {
    console.warn("WebGL backend init failed, falling back to WASM", error);
    human = new Human(buildHumanConfig("wasm"));
    await human.load();
    await human.init();
  }

  const tf = human.tf as unknown as TfRuntimeLike;
  tf.enableProdMode();

  const nsfwModelUrl = browser.runtime.getURL("/models/nsfwjs/model.json");
  const [nsfwModel] = await Promise.all([
    tf.loadGraphModel(nsfwModelUrl),
    getFaceDetectorSession(),
    getGenderSession(),
  ]);

  const { canvas: nsfwCanvas, ctx: nsfwCtx } =
    createCanvasContext(MODEL_INPUT_SIZE);

  // Compile WebGL shaders once at startup for batch 1 and batch 4 so dynamic sizes never stall
  nsfwCtx.fillStyle = "#808080";
  nsfwCtx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  for (const batch of [1, 4]) {
    const warmupTensor = tf.zeros([
      batch,
      MODEL_INPUT_SIZE,
      MODEL_INPUT_SIZE,
      3,
    ]);
    const warmupOut = nsfwModel.predict(warmupTensor);
    await warmupOut.data();
    tf.dispose(warmupTensor);
    warmupOut.dispose();
  }

  // Lazy-warm heavier Stage-2 sessions in the background so first-image latency stays low
  void getPersonDetectorSession()
    .then(() => getFairFaceSession())
    .catch(() => false);

  return { human, nsfwModel, nsfwCanvas, nsfwCtx };
}

export function getEngine(): Promise<EngineState> {
  enginePromise ??= createEngine().catch((error: unknown) => {
    enginePromise = undefined;
    throw error;
  });
  return enginePromise;
}

interface LetterboxLayout {
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
}

// Draw bitmap preserving aspect ratio with neutral gray letterboxing
export function drawLetterboxed(
  bitmap: ImageBitmap,
  ctx: CanvasRenderingContext2D,
  targetSize: number,
): LetterboxLayout {
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, targetSize, targetSize);

  const scale = Math.min(
    targetSize / Math.max(1, bitmap.width),
    targetSize / Math.max(1, bitmap.height),
  );
  const targetWidth = Math.max(1, Math.round(bitmap.width * scale));
  const targetHeight = Math.max(1, Math.round(bitmap.height * scale));
  const offsetX = Math.floor((targetSize - targetWidth) / 2);
  const offsetY = Math.floor((targetSize - targetHeight) / 2);

  ctx.drawImage(bitmap, offsetX, offsetY, targetWidth, targetHeight);
  return { offsetX, offsetY, targetWidth, targetHeight };
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function toRawNormalizedBox(
  box: readonly [number, number, number, number],
  layout: LetterboxLayout,
): NormalizedBox {
  const x = clamp01((box[0] - layout.offsetX) / layout.targetWidth);
  const y = clamp01((box[1] - layout.offsetY) / layout.targetHeight);
  const right = clamp01(
    (box[0] + box[2] - layout.offsetX) / layout.targetWidth,
  );
  const bottom = clamp01(
    (box[1] + box[3] - layout.offsetY) / layout.targetHeight,
  );
  return {
    x,
    y,
    width: Math.max(0.01, right - x),
    height: Math.max(0.01, bottom - y),
  };
}

// Expand unmatched face box downward and outward to cover torso and shoulders
export function expandFaceToBodyBox(face: NormalizedBox): NormalizedBox {
  const x = clamp01(face.x - face.width * 0.85);
  const y = clamp01(face.y - face.height * 0.35);
  const right = clamp01(face.x + face.width * 1.85);
  const bottom = clamp01(face.y + face.height * 6.5);
  return {
    x,
    y,
    width: Math.max(0.04, right - x),
    height: Math.max(0.06, bottom - y),
  };
}

function findMatchingPersonIndex(
  face: NormalizedBox,
  persons: readonly PersonDetection[],
): number {
  const fcx = face.x + face.width / 2;
  const fcy = face.y + face.height / 2;
  let bestIdx = -1;
  let bestScore = 0;

  for (const [idx, person] of persons.entries()) {
    const p = person.box;
    const padX = p.width * 0.08;
    const padY = p.height * 0.08;
    const contains =
      fcx >= p.x - padX &&
      fcx <= p.x + p.width + padX &&
      fcy >= p.y - padY &&
      fcy <= p.y + p.height * 0.55;
    if (!contains) continue;

    // Prefer tightest containing person box near the upper body
    const areaScore = 1 / Math.max(0.01, p.width * p.height);
    if (areaScore > bestScore) {
      bestScore = areaScore;
      bestIdx = idx;
    }
  }
  return bestIdx;
}

interface SummarizeInput {
  bitmap: ImageBitmap;
  scrfdFaces: readonly ScrfdFaceDetection[];
  scrfdCanvas: HTMLCanvasElement;
  layout: LetterboxLayout;
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
}

// Merge two normalized boxes so hair and head never peek above a person box
function unionBoxes(a: NormalizedBox, b: NormalizedBox): NormalizedBox {
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  const right = Math.max(a.x + a.width, b.x + b.width);
  const bottom = Math.max(a.y + a.height, b.y + b.height);
  return { x, y, width: right - x, height: bottom - y };
}

function isHeadlessAllowed(
  nsfw: NsfwScores,
  settings: GazeGuardSettings,
): boolean {
  return (
    settings.strictness >= 0.75 ||
    (settings.blurFemaleFaces && inputBothGenders(settings)) ||
    nsfw.sexy + nsfw.porn + nsfw.hentai >= 0.2
  );
}

function inputBothGenders(settings: GazeGuardSettings): boolean {
  return settings.blurFemaleFaces && settings.blurMaleFaces;
}

interface UnclaimedPersonContext {
  persons: readonly PersonDetection[];
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
  claimed: Set<number>;
  summaries: DetectedFaceSummary[];
}

function addUnclaimedPersons(ctx: UnclaimedPersonContext): void {
  if (!isHeadlessAllowed(ctx.nsfw, ctx.settings)) return;

  for (const [idx, person] of ctx.persons.entries()) {
    if (ctx.claimed.has(idx)) continue;
    ctx.summaries.push({
      confidence: person.confidence,
      gender: "unknown",
      genderScore: 0.04,
      age: 25,
      boxAreaRatio: person.box.width * person.box.height,
      box: person.box,
    });
  }
}

// Execute Stage-1 TF.js NSFWJS classification on the letterboxed input canvas
export async function classifyNsfw(engine: EngineState): Promise<NsfwScores> {
  const tf = engine.human.tf as unknown as TfRuntimeLike;
  const inputTensor = tf.tidy(() => {
    const pixels = tf.browser.fromPixels(engine.nsfwCanvas);
    const floats = tf.cast(pixels, "float32");
    const normalized = tf.div(floats, 255);
    return tf.expandDims(normalized, 0);
  });

  const outputTensor = engine.nsfwModel.predict(inputTensor);
  try {
    const probs = await outputTensor.data();
    return {
      drawing: probs[0] ?? 0,
      hentai: probs[1] ?? 0,
      neutral: probs[2] ?? 0,
      porn: probs[3] ?? 0,
      sexy: probs[4] ?? 0,
    };
  } finally {
    tf.dispose(inputTensor);
    outputTensor.dispose();
  }
}

// Pad partial chunks up to 4 slices so TF.js reuses one pre-compiled shader
async function runNsfwBatch4Chunk(
  engine: EngineState,
  tf: TfRuntimeLike,
  chunk: readonly ImageBitmap[],
): Promise<NsfwScores[]> {
  const inputTensor = tf.tidy(() => {
    const slices = chunk.map((bitmap) => {
      drawLetterboxed(bitmap, engine.nsfwCtx, MODEL_INPUT_SIZE);
      const pixels = tf.browser.fromPixels(engine.nsfwCanvas);
      return tf.div(tf.cast(pixels, "float32"), 255);
    });
    const last = slices.at(-1);
    while (slices.length < 4 && last) {
      slices.push(last);
    }
    return tf.stack(slices);
  });

  const outputTensor = engine.nsfwModel.predict(inputTensor);
  try {
    const probs = await outputTensor.data();
    return chunk.map((_, idx) => {
      const base = idx * 5;
      return {
        drawing: probs.at(base) ?? 0,
        hentai: probs.at(base + 1) ?? 0,
        neutral: probs.at(base + 2) ?? 0,
        porn: probs.at(base + 3) ?? 0,
        sexy: probs.at(base + 4) ?? 0,
      };
    });
  } finally {
    tf.dispose(inputTensor);
    outputTensor.dispose();
  }
}

// Classify multiple bitmaps in fixed batch-4 WebGL passes to avoid shader recompiles
export async function classifyNsfwBatch(
  engine: EngineState,
  bitmaps: readonly ImageBitmap[],
): Promise<NsfwScores[]> {
  if (bitmaps.length === 0) return [];
  if (bitmaps.length === 1) {
    const first = bitmaps.at(0);
    if (!first) return [];
    drawLetterboxed(first, engine.nsfwCtx, MODEL_INPUT_SIZE);
    return [await classifyNsfw(engine)];
  }

  const tf = engine.human.tf as unknown as TfRuntimeLike;
  const scores: NsfwScores[] = [];
  for (let start = 0; start < bitmaps.length; start += 4) {
    const chunkScores = await runNsfwBatch4Chunk(
      engine,
      tf,
      bitmaps.slice(start, start + 4),
    );
    scores.push(...chunkScores);
  }
  return scores;
}

interface ResolvedDemographic {
  gender: "female" | "male" | "unknown";
  genderScore: number;
  age: number;
  usedFairFace: boolean;
}

// Run fast 5-point aligned genderage first, then verify non-female hits with FairFace
async function resolveFaceDemographics(
  scrfdCanvas: HTMLCanvasElement,
  face: ScrfdFaceDetection,
  settings: GazeGuardSettings,
  allowFairFace = true,
): Promise<ResolvedDemographic> {
  const prediction = await classifyFaceGenderAge(
    scrfdCanvas,
    face.box,
    face.keypoints,
  );

  // Re-verify ambiguous non-female faces using 5-point aligned FairFace
  if (
    allowFairFace &&
    settings.blurFemaleFaces &&
    !settings.blurMaleFaces &&
    prediction.gender !== "female" &&
    prediction.genderScore < 0.92
  ) {
    const isFemale = await verifyFemaleWithFairFace(
      scrfdCanvas,
      face.keypoints,
    );
    if (isFemale) {
      return {
        ...prediction,
        gender: "female",
        genderScore: 0.78,
        usedFairFace: true,
      };
    }
    return { ...prediction, usedFairFace: true };
  }
  return { ...prediction, usedFairFace: false };
}

async function resolveAllFaceDemographics(
  scrfdCanvas: HTMLCanvasElement,
  faces: readonly ScrfdFaceDetection[],
  settings: GazeGuardSettings,
  needsGender: boolean,
): Promise<ResolvedDemographic[]> {
  const demographics: ResolvedDemographic[] = [];
  let fairFaceCalls = 0;
  let femaleCount = 0;

  for (const face of faces) {
    if (!needsGender) {
      demographics.push({
        gender: "unknown",
        genderScore: 0,
        age: 0,
        usedFairFace: false,
      });
      continue;
    }

    // Cap FairFace calls on dense multi-face collages once female targets are confirmed
    const allowFairFace = !(
      faces.length >= 6 &&
      femaleCount >= 2 &&
      fairFaceCalls >= 2
    );
    const result = await resolveFaceDemographics(
      scrfdCanvas,
      face,
      settings,
      allowFairFace,
    );
    if (result.gender === "female") femaleCount += 1;
    if (result.usedFairFace) fairFaceCalls += 1;
    demographics.push(result);
  }
  return demographics;
}

function isTargetDemographics(
  demo: ResolvedDemographic | undefined,
  settings: GazeGuardSettings,
): boolean {
  if (!demo || demo.gender === "unknown") return true;
  return (
    (demo.gender === "female" && settings.blurFemaleFaces) ||
    (demo.gender === "male" && settings.blurMaleFaces)
  );
}

// Combine SCRFD face boxes, 5-point aligned gender/age, and conditional YOLOv8n full-body regions
async function summarizeFacesAndBodies(
  input: SummarizeInput,
): Promise<DetectedFaceSummary[]> {
  const needsGender = input.scrfdFaces.length > 0;
  const allowHeadless = isHeadlessAllowed(input.nsfw, input.settings);
  const rawFaces = input.scrfdFaces.map((face) => ({
    face,
    rawBox: toRawNormalizedBox(face.box, input.layout),
  }));
  const demographics = await resolveAllFaceDemographics(
    input.scrfdCanvas,
    input.scrfdFaces,
    input.settings,
    needsGender,
  );

  // Skip 640x640 YOLO person pass for close-up portraits (>= 8% area) and dense face grids (>= 12 faces)
  const needsYoloBody =
    allowHeadless ||
    (rawFaces.length < 12 &&
      rawFaces.some(
        (f, idx) =>
          isTargetDemographics(demographics.at(idx), input.settings) &&
          f.rawBox.width * f.rawBox.height < 0.08,
      ));
  const persons = needsYoloBody ? await detectPersonsYolo(input.bitmap) : [];

  const claimed = new Set<number>();
  const summaries: DetectedFaceSummary[] = [];

  for (const [idx, { face, rawBox }] of rawFaces.entries()) {
    const prediction = demographics.at(idx) ?? {
      gender: "unknown" as const,
      genderScore: 0,
      age: 0,
    };
    const boxAreaRatio = rawBox.width * rawBox.height;
    const personIdx = findMatchingPersonIndex(rawBox, persons);
    const matchedPerson = personIdx >= 0 ? persons.at(personIdx) : undefined;
    if (personIdx >= 0) claimed.add(personIdx);

    const paddedFace: NormalizedBox = {
      x: clamp01(rawBox.x - rawBox.width * 0.25),
      y: clamp01(rawBox.y - rawBox.height * 0.55),
      width: Math.min(1, rawBox.width * 1.5),
      height: Math.min(1, rawBox.height * 1.8),
    };
    summaries.push({
      confidence: face.confidence,
      gender: prediction.gender,
      genderScore: prediction.genderScore,
      age: prediction.age,
      boxAreaRatio,
      box: matchedPerson
        ? unionBoxes(matchedPerson.box, paddedFace)
        : expandFaceToBodyBox(rawBox),
    });
  }

  // Append unclaimed person detections so headless figures can be evaluated by policy
  addUnclaimedPersons({
    persons,
    nsfw: input.nsfw,
    settings: input.settings,
    claimed,
    summaries,
  });
  return summaries;
}

interface NativeBase64 {
  fromBase64?: (value: string) => Uint8Array<ArrayBuffer>;
}

function decodeBase64(source: string): Uint8Array<ArrayBuffer> {
  const nativeFromBase64 = (Uint8Array as unknown as NativeBase64).fromBase64;
  if (nativeFromBase64) {
    return nativeFromBase64.call(Uint8Array, source);
  }

  const binary = atob(source);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    const code = binary.codePointAt(i) ?? 0;
    bytes[i + 0] = code;
  }
  return bytes;
}

function isAllowedMediaUrl(url: string): boolean {
  return (
    url.startsWith("https:") ||
    url.startsWith("http:") ||
    url.startsWith("data:") ||
    url.startsWith("blob:")
  );
}

// Decode data URLs directly via atob+Blob to skip Fetch IPC, falling back to fetch for remote URLs
export async function decodeMediaBitmap(
  request: AnalyzeMediaRequest,
): Promise<ImageBitmap> {
  const sourceUrl = request.dataUrl ?? request.src;
  if (!isAllowedMediaUrl(sourceUrl)) {
    throw new Error("Unsupported media URL scheme");
  }
  if (sourceUrl.startsWith("data:")) {
    const commaIdx = sourceUrl.indexOf(",");
    if (commaIdx !== -1 && sourceUrl.slice(0, commaIdx).includes(";base64")) {
      const header = sourceUrl.slice(5, commaIdx);
      const rawMime = header.split(";")[0];
      const mimeType = rawMime && rawMime.length > 0 ? rawMime : "image/jpeg";
      const bytes = decodeBase64(sourceUrl.slice(commaIdx + 1));
      return createImageBitmap(new Blob([bytes], { type: mimeType }));
    }
  }
  const response = await fetch(sourceUrl, {
    signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) {
    throw new Error(
      `Media fetch failed with status ${String(response.status)}`,
    );
  }
  const blob = await response.blob();
  return createImageBitmap(blob);
}

function shouldSkipFaceSummary(
  nsfw: NsfwScores,
  faceCount: number,
  settings: GazeGuardSettings,
): boolean {
  const needsFaces = settings.blurFemaleFaces || settings.blurMaleFaces;
  if (!needsFaces) return true;
  if (faceCount > 0) return false;
  const nsfwMatched =
    settings.blurNsfw && evaluateNsfw(nsfw, settings.strictness).matched;
  return nsfwMatched || nsfw.drawing >= 0.7;
}

async function runInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<RawPrediction> {
  // Decode image bitmap before entering the serialized inference queue
  const [engine, bitmap] = await Promise.all([
    getEngine(),
    decodeMediaBitmap(request),
  ]);

  return serializeInference(async () => {
    try {
      drawLetterboxed(bitmap, engine.nsfwCtx, MODEL_INPUT_SIZE);
      const [nsfw, scrfdResult] = await Promise.all([
        classifyNsfw(engine),
        detectFacesScrfd(bitmap),
      ]);

      if (shouldSkipFaceSummary(nsfw, scrfdResult.faces.length, settings)) {
        const needsFaces = settings.blurFemaleFaces || settings.blurMaleFaces;
        if (!needsFaces && request.mediaKind !== "video") {
          markPartialPredictionKey(request.key);
        }
        return { nsfw, faces: [] };
      }

      const faces = await summarizeFacesAndBodies({
        bitmap,
        scrfdFaces: scrfdResult.faces,
        scrfdCanvas: scrfdResult.canvas,
        layout: scrfdResult.layout,
        nsfw,
        settings,
      });
      return { nsfw, faces };
    } finally {
      bitmap.close();
    }
  });
}

let inferenceLock: Promise<unknown> = Promise.resolve();

// Serialize ML inference so shared SCRFD/YOLO/gender canvases never overlap across requests
export function serializeInference<T>(task: () => Promise<T>): Promise<T> {
  const result = inferenceLock.then(task);
  inferenceLock = result.catch(() => false);
  return result;
}

// Analyze a media payload with LRU caching and in-flight deduplication
export async function analyzeMediaPayload(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<AnalyzeMediaResponse> {
  const startedAt = performance.now();
  const cacheable = request.mediaKind !== "video";

  if (cacheable) {
    const cachedRaw = predictionCache.get(request.key);
    if (cachedRaw) {
      return {
        ok: true,
        decision: evaluatePrediction(cachedRaw, settings),
        raw: cachedRaw,
        cached: true,
        latencyMs: Math.round(performance.now() - startedAt),
      };
    }
  }

  try {
    let pending = cacheable ? inFlightRequests.get(request.key) : undefined;
    if (!pending) {
      pending = runInference(request, settings).finally(() => {
        if (cacheable) inFlightRequests.delete(request.key);
      });
      if (cacheable) inFlightRequests.set(request.key, pending);
    }

    const raw = await pending;
    if (cacheable) {
      predictionCache.set(request.key, raw);
    }

    return {
      ok: true,
      decision: evaluatePrediction(raw, settings),
      raw,
      cached: false,
      latencyMs: Math.round(performance.now() - startedAt),
    };
  } catch (error) {
    // Return a safe non-blurring fallback on decode or network errors
    const message = error instanceof Error ? error.message : String(error);
    console.warn("GazeGuard inference error:", message);
    return {
      ok: false,
      decision: { shouldBlur: false, reason: "error", confidence: 0 },
      cached: false,
      latencyMs: Math.round(performance.now() - startedAt),
      error: message,
    };
  }
}

// Preload all local models and sessions during offscreen startup
export async function warmUpInferenceEngine(): Promise<void> {
  await getEngine();
}
