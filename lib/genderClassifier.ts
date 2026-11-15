// ONNX InsightFace gender and age classifier replacing biased FaceRes predictions.

import * as ort from "onnxruntime-web/webgpu";

const GENDER_INPUT_SIZE = 96;
const CROP_SCALE = 1.25;
const GENDER_PLANE = GENDER_INPUT_SIZE * GENDER_INPUT_SIZE;
const singleChwBuffer = new Float32Array(3 * GENDER_PLANE);
const batchChwBuffers = new Map<number, Float32Array>();

interface GenderPrediction {
  gender: "male" | "female";
  genderScore: number;
  age: number;
}

let sessionPromise: Promise<ort.InferenceSession> | undefined;
let cropCanvas: HTMLCanvasElement | undefined;
let cropCtx: CanvasRenderingContext2D | undefined;
let ortEnvConfigured = false;

// Strip ignored powerPreference on Windows so Chrome does not log crbug.com/369219127 in offscreen.html
function stripWindowsWebGpuPowerPreference(): void {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) return;
  if (!navigator.userAgent.includes("Windows")) return;
  const gpu = (
    navigator as Navigator & {
      gpu?: {
        requestAdapter?: (
          options?: Record<string, unknown>,
        ) => Promise<unknown>;
      };
    }
  ).gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") return;
  const originalRequestAdapter = gpu.requestAdapter.bind(gpu);
  Object.defineProperty(gpu, "requestAdapter", {
    configurable: true,
    writable: true,
    value: (options?: Record<string, unknown>) => {
      if (!options || !("powerPreference" in options)) {
        return originalRequestAdapter(options);
      }
      const sanitized = { ...options };
      Reflect.deleteProperty(sanitized, "powerPreference");
      return originalRequestAdapter(
        Object.keys(sanitized).length > 0 ? sanitized : undefined,
      );
    },
  });
}

// Configure ONNX Runtime WASM paths and threading once before creating any session
export function ensureOrtWasmEnv(): void {
  if (ortEnvConfigured) return;
  ortEnvConfigured = true;
  stripWindowsWebGpuPowerPreference();
  const modelUrl = browser.runtime.getURL("/models/genderage.onnx");
  ort.env.wasm.wasmPaths = modelUrl.replace(/models\/genderage\.onnx$/, "ort/");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.logLevel = "error";
}

function getCropSurface(): CanvasRenderingContext2D {
  if (!cropCanvas || !cropCtx) {
    cropCanvas = document.createElement("canvas");
    cropCanvas.width = GENDER_INPUT_SIZE;
    cropCanvas.height = GENDER_INPUT_SIZE;
    const ctx = cropCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for gender crop canvas");
    }
    cropCtx = ctx;
  }
  return cropCtx;
}

let ortCreateQueue: Promise<unknown> = Promise.resolve();
let ortRunQueue: Promise<unknown> = Promise.resolve();
let webGpuAvailablePromise: Promise<boolean> | undefined;

// Probe WebGPU adapter once so GPU-capable browsers bypass CPU WASM bottlenecks
export function hasWebGpu(): Promise<boolean> {
  webGpuAvailablePromise ??= (async () => {
    if (!("gpu" in navigator)) return false;
    try {
      const gpu = (
        navigator as unknown as {
          gpu: { requestAdapter: () => Promise<unknown> };
        }
      ).gpu;
      return Boolean(await gpu.requestAdapter());
    } catch {
      return false;
    }
  })();
  return webGpuAvailablePromise;
}

// Create an ONNX Runtime session using WebGPU when available, serialized to avoid init races
export function createOrtSession(
  modelPath: string,
): Promise<ort.InferenceSession> {
  const task = ortCreateQueue.then(async () => {
    ensureOrtWasmEnv();
    const useWebGpu = await hasWebGpu();
    const modelUrl = browser.runtime.getURL(
      modelPath as Parameters<typeof browser.runtime.getURL>[0],
    );
    return ort.InferenceSession.create(modelUrl, {
      executionProviders: useWebGpu ? ["webgpu", "wasm"] : ["wasm"],
      graphOptimizationLevel: "all",
      logSeverityLevel: 3,
    });
  });
  ortCreateQueue = task.catch(() => false);
  return task;
}

// Serialize all ORT session.run calls so WebGPU command encoders never collide
export function runOrtSession(
  session: ort.InferenceSession,
  feeds: Record<string, ort.Tensor>,
): Promise<ort.InferenceSession.OnnxValueMapType> {
  const task = ortRunQueue.then(() => session.run(feeds));
  ortRunQueue = task.catch(() => false);
  return task;
}

// Initialize ONNX Runtime session for InsightFace genderage model
async function createGenderSession(): Promise<ort.InferenceSession> {
  return createOrtSession("/models/genderage.onnx");
}

export function getGenderSession(): Promise<ort.InferenceSession> {
  sessionPromise ??= createGenderSession().catch((error: unknown) => {
    sessionPromise = undefined;
    throw error;
  });
  return sessionPromise;
}

// Extract centered square face crop scaled by CROP_SCALE with optional horizontal flip
function buildInputTensor(
  sourceCanvas: HTMLCanvasElement,
  box: readonly [number, number, number, number],
  flipX = false,
): ort.Tensor {
  const ctx = getCropSurface();
  const [bx, by, bw, bh] = box;
  const side = Math.max(bw, bh) * CROP_SCALE;
  const cx = bx + bw / 2;
  const cy = by + bh * 0.55;
  const sx = cx - side / 2;
  const sy = cy - side / 2;

  ctx.save();
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, GENDER_INPUT_SIZE, GENDER_INPUT_SIZE);
  if (flipX) {
    ctx.translate(GENDER_INPUT_SIZE, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(
    sourceCanvas,
    sx,
    sy,
    side,
    side,
    0,
    0,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  );
  ctx.restore();

  const { data } = ctx.getImageData(0, 0, GENDER_INPUT_SIZE, GENDER_INPUT_SIZE);
  const pixelCount = GENDER_PLANE;
  const chw = singleChwBuffer;

  // Convert RGBA HWC bytes to RGB NCHW float32 [0..255] expected by InsightFace genderage
  let offset = 0;
  for (let i = 0; i < pixelCount; i++) {
    chw[i + 0] = data[offset + 0] ?? 0;
    chw[pixelCount + i] = data[offset + 1] ?? 0;
    chw[2 * pixelCount + i] = data[offset + 2] ?? 0;
    offset += 4;
  }

  return new ort.Tensor("float32", chw, [
    1,
    3,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  ]);
}

// Softmax gender logits into female probability and scale age to years
function decodeGenderAgeRaw(logits: Float32Array): {
  probFemale: number;
  age: number;
} {
  const femaleLogit = logits[0] ?? 0;
  const maleLogit = logits[1] ?? 0;
  const ageScaled = logits[2] ?? 0;

  const maxLogit = Math.max(femaleLogit, maleLogit);
  const expFemale = Math.exp(femaleLogit - maxLogit);
  const expMale = Math.exp(maleLogit - maxLogit);
  const probFemale = expFemale / (expFemale + expMale);
  const age = Math.max(0, Math.round(ageScaled * 100));
  return { probFemale, age };
}

function toGenderPrediction(probFemale: number, age: number): GenderPrediction {
  const gender: "male" | "female" = probFemale >= 0.5 ? "female" : "male";
  const genderScore = Math.min(0.99, Math.abs(probFemale - 0.5) * 2);
  return { gender, genderScore, age };
}

async function runSingleGenderPass(
  session: ort.InferenceSession,
  sourceCanvas: HTMLCanvasElement,
  box: readonly [number, number, number, number],
  flipX: boolean,
): Promise<{ probFemale: number; age: number }> {
  const inputName = session.inputNames[0] ?? "data";
  const inputTensor = buildInputTensor(sourceCanvas, box, flipX);

  try {
    // Execute batched gender-age inference and slice out padded slots
    const outputs = await runOrtSession(session, { [inputName]: inputTensor });
    const outputTensor = Object.values(outputs)[0];
    const logits = outputTensor?.data as Float32Array | undefined;
    const raw = decodeGenderAgeRaw(logits ?? new Float32Array(3));
    outputTensor?.dispose();
    return raw;
  } finally {
    inputTensor.dispose();
  }
}

// Classify gender and age with horizontal-flip TTA on borderline predictions
export async function classifyFaceGenderAge(
  sourceCanvas: HTMLCanvasElement,
  box: readonly [number, number, number, number],
): Promise<GenderPrediction> {
  const session = await getGenderSession();
  const primary = await runSingleGenderPass(session, sourceCanvas, box, false);
  const primaryScore = Math.abs(primary.probFemale - 0.5) * 2;
  if (primaryScore >= 0.5) {
    return toGenderPrediction(primary.probFemale, primary.age);
  }

  const flipped = await runSingleGenderPass(session, sourceCanvas, box, true);
  return toGenderPrediction(
    (primary.probFemale + flipped.probFemale) / 2,
    Math.round((primary.age + flipped.age) / 2),
  );
}

export interface BatchGenderItem {
  source: HTMLCanvasElement | ImageBitmap;
  box: readonly [number, number, number, number];
}

interface BatchPixelInput {
  ctx: CanvasRenderingContext2D;
  source: HTMLCanvasElement | ImageBitmap;
  box: readonly [number, number, number, number];
  batchChw: Float32Array;
  idx: number;
}

// Crop a single face into the shared batch CHW tensor buffer
function fillBatchFacePixels(input: BatchPixelInput): void {
  const plane = GENDER_INPUT_SIZE * GENDER_INPUT_SIZE;
  const [bx, by, bw, bh] = input.box;
  const side = Math.max(bw, bh) * CROP_SCALE;
  const sx = bx + bw / 2 - side / 2;
  const sy = by + bh * 0.55 - side / 2;

  input.ctx.fillStyle = "#000000";
  input.ctx.fillRect(0, 0, GENDER_INPUT_SIZE, GENDER_INPUT_SIZE);
  input.ctx.drawImage(
    input.source,
    sx,
    sy,
    side,
    side,
    0,
    0,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  );

  const { data } = input.ctx.getImageData(
    0,
    0,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  );
  const base = input.idx * 3 * plane;
  let offset = 0;
  for (let i = 0; i < plane; i++) {
    input.batchChw[base + i] = data[offset + 0] ?? 0;
    input.batchChw[base + plane + i] = data[offset + 1] ?? 0;
    input.batchChw[base + 2 * plane + i] = data[offset + 2] ?? 0;
    offset += 4;
  }
}

// Reuse one bucket buffer per batch size to avoid multi-megabyte allocations
function getBatchBuffer(bucket: number): Float32Array {
  const existing = batchChwBuffers.get(bucket);
  if (existing) return existing;
  const created = new Float32Array(bucket * 3 * GENDER_PLANE);
  batchChwBuffers.set(bucket, created);
  return created;
}

// Classify a batch of face crops in one ONNX call using bucketed sizes on WebGPU
export async function classifyFaceBatchGenderAge(
  items: readonly BatchGenderItem[],
): Promise<GenderPrediction[]> {
  if (items.length === 0) return [];
  const session = await getGenderSession();
  const useWebGpu = await hasWebGpu();
  const bucket = useWebGpu
    ? ([4, 8, 16, 32].find((size) => size >= items.length) ?? items.length)
    : items.length;
  const batchChw = getBatchBuffer(bucket);
  const ctx = getCropSurface();

  for (const [idx, item] of items.entries()) {
    fillBatchFacePixels({
      ctx,
      source: item.source,
      box: item.box,
      batchChw,
      idx,
    });
  }

  const inputName = session.inputNames[0] ?? "data";
  const inputTensor = new ort.Tensor("float32", batchChw, [
    bucket,
    3,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  ]);

  try {
    // Execute batched gender-age inference and slice out padded slots
    const outputs = await runOrtSession(session, { [inputName]: inputTensor });
    const outputTensor = Object.values(outputs)[0];
    const logits =
      (outputTensor?.data as Float32Array | undefined) ??
      new Float32Array(bucket * 3);
    const results = items.map((_, idx) => {
      const raw = decodeGenderAgeRaw(logits.subarray(idx * 3, idx * 3 + 3));
      return toGenderPrediction(raw.probFemale, raw.age);
    });
    outputTensor?.dispose();
    return results;
  } finally {
    inputTensor.dispose();
  }
}
