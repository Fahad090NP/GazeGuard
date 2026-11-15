// Local WebGL/WASM inference engine combining Human face/gender and NSFWJS models.

import {
  Human,
  type Config as HumanConfig,
  type FaceResult,
} from "@vladmandic/human";

import { evaluateNsfw, evaluatePrediction } from "./classifier.ts";
import {
  FACE_INPUT_SIZE,
  INFERENCE_CACHE_LIMIT,
  MODEL_INPUT_SIZE,
} from "./constants.ts";
import { classifyFaceGenderAge, getGenderSession } from "./genderClassifier.ts";
import { LruCache } from "./lruCache.ts";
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
  faceCanvas: HTMLCanvasElement;
  faceCtx: CanvasRenderingContext2D;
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
    face: {
      enabled: true,
      detector: {
        enabled: true,
        modelPath: "blazeface.json",
        maxDetected: 8,
        minConfidence: 0.25,
        iouThreshold: 0.3,
        rotation: false,
        return: false,
      },
      description: {
        enabled: false,
      },
      mesh: { enabled: false },
      iris: { enabled: false },
      emotion: { enabled: false },
      antispoof: { enabled: false },
      liveness: { enabled: false },
    },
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
    getGenderSession(),
  ]);

  const { canvas: nsfwCanvas, ctx: nsfwCtx } =
    createCanvasContext(MODEL_INPUT_SIZE);
  const { canvas: faceCanvas, ctx: faceCtx } =
    createCanvasContext(FACE_INPUT_SIZE);

  // Compile WebGL shaders once at startup so the first real image is fast
  faceCtx.fillStyle = "#808080";
  faceCtx.fillRect(0, 0, FACE_INPUT_SIZE, FACE_INPUT_SIZE);
  nsfwCtx.fillStyle = "#808080";
  nsfwCtx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  const warmupTensor = tf.zeros([1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3]);
  const warmupOut = nsfwModel.predict(warmupTensor);
  await warmupOut.data();
  tf.dispose(warmupTensor);
  warmupOut.dispose();
  await human.detect(faceCanvas);

  return { human, nsfwModel, nsfwCanvas, nsfwCtx, faceCanvas, faceCtx };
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

function toNormalizedFaceBox(
  box: readonly [number, number, number, number],
  layout: LetterboxLayout,
): NormalizedBox {
  const rawX = (box[0] - layout.offsetX) / layout.targetWidth;
  const rawY = (box[1] - layout.offsetY) / layout.targetHeight;
  const rawW = box[2] / layout.targetWidth;
  const rawH = box[3] / layout.targetHeight;

  // Pad face box to cover hair, ears, and neck without blurring the whole image
  const x = clamp01(rawX - rawW * 0.25);
  const y = clamp01(rawY - rawH * 0.3);
  const right = clamp01(rawX + rawW * 1.25);
  const bottom = clamp01(rawY + rawH * 1.35);

  return {
    x,
    y,
    width: Math.max(0.02, right - x),
    height: Math.max(0.02, bottom - y),
  };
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

// Normalize Human face detections and run InsightFace gender/age when needed
async function summarizeFaces(
  faces: readonly FaceResult[],
  faceCanvas: HTMLCanvasElement,
  layout: LetterboxLayout,
  needsGender: boolean,
): Promise<DetectedFaceSummary[]> {
  const canvasArea = FACE_INPUT_SIZE * FACE_INPUT_SIZE;
  const summaries: DetectedFaceSummary[] = [];

  for (const face of faces) {
    const confidence = Math.max(face.boxScore, face.faceScore, face.score);
    const width = face.box[2];
    const height = face.box[3];
    const boxAreaRatio = Math.max(0, (width * height) / canvasArea);
    const box = toNormalizedFaceBox(face.box, layout);

    if (!needsGender) {
      summaries.push({
        confidence,
        gender: "unknown",
        genderScore: 0,
        age: 0,
        boxAreaRatio,
        box,
      });
      continue;
    }

    const prediction = await classifyFaceGenderAge(faceCanvas, face.box);
    summaries.push({
      confidence,
      gender: prediction.gender,
      genderScore: prediction.genderScore,
      age: prediction.age,
      boxAreaRatio,
      box,
    });
  }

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
    let layout: LetterboxLayout;
    try {
      layout = drawLetterboxed(bitmap, engine.faceCtx, FACE_INPUT_SIZE);
      engine.nsfwCtx.drawImage(
        engine.faceCanvas,
        0,
        0,
        MODEL_INPUT_SIZE,
        MODEL_INPUT_SIZE,
      );
    } finally {
      bitmap.close();
    }

    const nsfw = await classifyNsfw(engine);
    const nsfwMatched =
      settings.blurNsfw && evaluateNsfw(nsfw, settings.strictness).matched;
    const isPureDrawing = nsfw.drawing >= 0.7 && !nsfwMatched;
    const needsFaces = settings.blurFemaleFaces || settings.blurMaleFaces;

    if (nsfwMatched || isPureDrawing || !needsFaces) {
      return { nsfw, faces: [] };
    }

    // Skip gender/age ONNX model when both genders are blurred
    const needsGender = settings.blurFemaleFaces !== settings.blurMaleFaces;
    const humanResult = await engine.human.detect(engine.faceCanvas);
    const faces = await summarizeFaces(
      humanResult.face,
      engine.faceCanvas,
      layout,
      needsGender,
    );
    return { nsfw, faces };
  });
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

export async function warmUpInferenceEngine(): Promise<void> {
  await getEngine();
}
