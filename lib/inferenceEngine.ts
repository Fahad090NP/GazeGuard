// Local WebGL/WASM inference engine combining SCRFD face, YOLOv8n body, InsightFace gender/age, and NSFWJS.

import { Human, type Config as HumanConfig } from "@vladmandic/human";

import { evaluateNsfw, evaluatePrediction } from "./classifier.ts";
import { INFERENCE_CACHE_LIMIT, MODEL_INPUT_SIZE } from "./constants.ts";
import {
  detectFacesScrfd,
  getFaceDetectorSession,
  type ScrfdFaceDetection,
} from "./faceDetector.ts";
import { verifyFemaleWithFairFace } from "./fairfaceVerifier.ts";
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
  browser: {
    fromPixels: (source: HTMLCanvasElement) => TensorLike;
  };
}

interface EngineState {
  human: Human;
  nsfwModel: GraphModelLike;
  nsfwCanvas: HTMLCanvasElement;
  nsfwCtx: CanvasRenderingContext2D;
}

const predictionCache = new LruCache<string, RawPrediction>(
  INFERENCE_CACHE_LIMIT,
);
const inFlightRequests = new Map<string, Promise<RawPrediction>>();
let enginePromise: Promise<EngineState> | undefined;
let gpuQueue: Promise<unknown> = Promise.resolve();

// Configure Human with only BlazeFace and FaceRes for minimal latency
function buildHumanConfig(backend: "humangl" | "wasm"): Partial<HumanConfig> {
  const modelBasePath = browser.runtime
    .getURL("/models/human/blazeface.json")
    .replace(/blazeface\.json$/, "");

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
    getPersonDetectorSession(),
    getGenderSession(),
  ]);

  const { canvas: nsfwCanvas, ctx: nsfwCtx } =
    createCanvasContext(MODEL_INPUT_SIZE);

  // Compile WebGL shaders once at startup so the first real image is fast
  nsfwCtx.fillStyle = "#808080";
  nsfwCtx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  const warmupTensor = tf.zeros([1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3]);
  const warmupOut = nsfwModel.predict(warmupTensor);
  await warmupOut.data();
  tf.dispose(warmupTensor);
  warmupOut.dispose();

  return { human, nsfwModel, nsfwCanvas, nsfwCtx };
}

function getEngine(): Promise<EngineState> {
  enginePromise ??= createEngine().catch((error: unknown) => {
    enginePromise = undefined;
    throw error;
  });
  return enginePromise;
}

function enqueueGpuTask<T>(task: () => Promise<T>): Promise<T> {
  const next = gpuQueue.then(task, task);
  gpuQueue = next.catch((error: unknown) => {
    console.warn("[GazeGuard] GPU task failed:", error);
  });
  return next;
}

interface LetterboxLayout {
  offsetX: number;
  offsetY: number;
  targetWidth: number;
  targetHeight: number;
}

// Draw bitmap preserving aspect ratio with neutral gray letterboxing
function drawLetterboxed(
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
function expandFaceToBodyBox(face: NormalizedBox): NormalizedBox {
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
  scrfdFaces: readonly ScrfdFaceDetection[];
  scrfdCanvas: HTMLCanvasElement;
  layout: LetterboxLayout;
  persons: readonly PersonDetection[];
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

function addUnclaimedPersons(
  input: Pick<SummarizeInput, "persons" | "nsfw" | "settings">,
  claimed: Set<number>,
  summaries: DetectedFaceSummary[],
): void {
  const allowHeadless =
    input.settings.strictness >= 0.75 ||
    (input.settings.blurFemaleFaces && input.settings.blurMaleFaces) ||
    input.nsfw.sexy + input.nsfw.porn + input.nsfw.hentai >= 0.2;
  if (!allowHeadless) return;

  for (const [idx, person] of input.persons.entries()) {
    if (claimed.has(idx)) continue;
    summaries.push({
      confidence: person.confidence,
      gender: input.settings.blurFemaleFaces ? "female" : "male",
      genderScore: 0.6,
      age: 25,
      boxAreaRatio: person.box.width * person.box.height,
      box: person.box,
    });
  }
}

async function classifyNsfw(engine: EngineState): Promise<NsfwScores> {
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

// Run fast genderage first, then verify non-female hits with FairFace 5-point alignment
async function resolveFaceDemographics(
  scrfdCanvas: HTMLCanvasElement,
  face: ScrfdFaceDetection,
  settings: GazeGuardSettings,
): Promise<{
  gender: "female" | "male" | "unknown";
  genderScore: number;
  age: number;
}> {
  const prediction = await classifyFaceGenderAge(scrfdCanvas, face.box);
  if (
    settings.blurFemaleFaces &&
    !settings.blurMaleFaces &&
    prediction.gender !== "female"
  ) {
    const isFemale = await verifyFemaleWithFairFace(
      scrfdCanvas,
      face.keypoints,
    );
    if (isFemale) {
      return { ...prediction, gender: "female", genderScore: 0.78 };
    }
  }
  return prediction;
}

// Combine SCRFD face boxes, 5-point aligned gender/age, and YOLOv8n full-body regions
async function summarizeFacesAndBodies(
  input: SummarizeInput,
): Promise<DetectedFaceSummary[]> {
  const needsGender =
    input.settings.blurFemaleFaces !== input.settings.blurMaleFaces;
  const claimedPersons = new Set<number>();
  const summaries: DetectedFaceSummary[] = [];

  for (const face of input.scrfdFaces) {
    const rawFaceBox = toRawNormalizedBox(face.box, input.layout);
    const boxAreaRatio = rawFaceBox.width * rawFaceBox.height;
    const personIdx = findMatchingPersonIndex(rawFaceBox, input.persons);
    const matchedPerson =
      personIdx >= 0 ? input.persons.at(personIdx) : undefined;
    if (personIdx >= 0) {
      claimedPersons.add(personIdx);
    }
    const paddedFace: NormalizedBox = {
      x: clamp01(rawFaceBox.x - rawFaceBox.width * 0.25),
      y: clamp01(rawFaceBox.y - rawFaceBox.height * 0.55),
      width: Math.min(1, rawFaceBox.width * 1.5),
      height: Math.min(1, rawFaceBox.height * 1.8),
    };
    const bodyBox = matchedPerson
      ? unionBoxes(matchedPerson.box, paddedFace)
      : expandFaceToBodyBox(rawFaceBox);

    if (!needsGender) {
      summaries.push({
        confidence: face.confidence,
        gender: "unknown",
        genderScore: 0,
        age: 0,
        boxAreaRatio,
        box: bodyBox,
      });
      continue;
    }

    // Run fast genderage first and escalate non-female hits to FairFace
    const prediction = await resolveFaceDemographics(
      input.scrfdCanvas,
      face,
      input.settings,
    );
    summaries.push({
      confidence: face.confidence,
      gender: prediction.gender,
      genderScore: prediction.genderScore,
      age: prediction.age,
      boxAreaRatio,
      box: bodyBox,
    });
  }

  addUnclaimedPersons(input, claimedPersons, summaries);
  return summaries;
}

// Fetch and decode remote or data-URL media into a bitmap before GPU queuing
async function decodeMediaBitmap(
  request: AnalyzeMediaRequest,
): Promise<ImageBitmap> {
  const sourceUrl = request.dataUrl ?? request.src;
  const response = await fetch(sourceUrl);
  if (!response.ok) {
    throw new Error(
      `Media fetch failed with status ${String(response.status)}`,
    );
  }
  const blob = await response.blob();
  return createImageBitmap(blob);
}

async function runInference(
  request: AnalyzeMediaRequest,
  settings: GazeGuardSettings,
): Promise<RawPrediction> {
  const engine = await getEngine();
  const bitmap = await decodeMediaBitmap(request);

  return enqueueGpuTask(async () => {
    try {
      drawLetterboxed(bitmap, engine.nsfwCtx, MODEL_INPUT_SIZE);
      const nsfw = await classifyNsfw(engine);
      const nsfwMatched =
        settings.blurNsfw && evaluateNsfw(nsfw, settings.strictness).matched;
      const isPureDrawing = nsfw.drawing >= 0.7 && !nsfwMatched;
      const needsFaces = settings.blurFemaleFaces || settings.blurMaleFaces;

      if (nsfwMatched || isPureDrawing || !needsFaces) {
        return { nsfw, faces: [] };
      }

      const [scrfdResult, persons] = await Promise.all([
        detectFacesScrfd(bitmap),
        detectPersonsYolo(bitmap),
      ]);
      const faces = await summarizeFacesAndBodies({
        scrfdFaces: scrfdResult.faces,
        scrfdCanvas: scrfdResult.canvas,
        layout: scrfdResult.layout,
        persons,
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
function serializeInference<T>(task: () => Promise<T>): Promise<T> {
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
      pending = serializeInference(() =>
        runInference(request, settings),
      ).finally(() => {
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

export async function warmUpInferenceEngine(): Promise<void> {
  await getEngine();
}
