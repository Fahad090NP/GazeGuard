// ONNX InsightFace gender and age classifier with shared WebGPU/WASM session management.

import * as ort from "onnxruntime-web/jspi";

const GENDER_INPUT_SIZE = 96;

// Match InsightFace attribute.py 1.5x face scale so forehead, hair, and hijab remain visible
const CROP_SCALE = 1.5;
const GENDER_PLANE = GENDER_INPUT_SIZE * GENDER_INPUT_SIZE;
let genderBatchBuffer = new Float32Array(4 * 3 * GENDER_PLANE);

export interface GenderPrediction {
  gender: "male" | "female";
  genderScore: number;
  probFemale: number;
  age: number;
}

let sessionPromise: Promise<ort.InferenceSession> | undefined;
let cropCanvas: HTMLCanvasElement | undefined;
let cropCtx: CanvasRenderingContext2D | undefined;
let ortEnvConfigured = false;

// Strip ignored powerPreference on Windows so Chrome does not log crbug.com/369219127 in offscreen.html
function stripWindowsWebGpuPowerPreference(): void {
  if (
    typeof navigator === "undefined" ||
    !("gpu" in navigator) ||
    !navigator.userAgent.includes("Windows")
  )
    return;
  const gpu = Reflect.get(navigator, "gpu") as
    | {
        requestAdapter?: (
          options?: Record<string, unknown>,
        ) => Promise<unknown>;
      }
    | undefined;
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

// Configure local ONNX Runtime WASM paths, SIMD, and single-threaded MV3 execution once
export function ensureOrtWasmEnv(): void {
  if (ortEnvConfigured) return;
  ortEnvConfigured = true;
  stripWindowsWebGpuPowerPreference();
  const modelUrl = browser.runtime.getURL("/models/genderage.onnx");
  ort.env.wasm.wasmPaths = modelUrl.replace(/models\/genderage\.onnx$/, "ort/");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  // MV3 CSP blocks ORT module-worker proxies; see docs/inference.md#mv3-runtime-constraints
  ort.env.wasm.proxy = false;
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
    ctx.imageSmoothingQuality = "high";
    cropCtx = ctx;
  }
  return cropCtx;
}

let ortCreateQueue: Promise<unknown> = Promise.resolve();
let ortRunQueue: Promise<unknown> = Promise.resolve();
let webGpuAvailablePromise: Promise<boolean> | undefined;

interface WebGpuAdapterLike {
  features?: { has: (feature: string) => boolean };
}

// Require WebGPU shader-f16 support because all bundled ONNX models use FP16 weights
export function hasWebGpu(): Promise<boolean> {
  webGpuAvailablePromise ??= (async () => {
    stripWindowsWebGpuPowerPreference();
    if (!("gpu" in navigator)) return false;
    try {
      const gpu = (
        navigator as unknown as {
          gpu: { requestAdapter: () => Promise<WebGpuAdapterLike | undefined> };
        }
      ).gpu;
      const adapter = await gpu.requestAdapter();
      return Boolean(adapter?.features?.has("shader-f16"));
    } catch {
      return false;
    }
  })();
  return webGpuAvailablePromise;
}

function createWithProviders(
  modelUrl: string,
  executionProviders: readonly string[],
): Promise<ort.InferenceSession> {
  return ort.InferenceSession.create(modelUrl, {
    executionProviders,
    graphOptimizationLevel: "all",
    logSeverityLevel: 3,
  });
}

// Create an ONNX session on WebGPU (when f16-capable), falling back cleanly to WASM on any GPU failure
export function createOrtSession(
  modelPath: string,
): Promise<ort.InferenceSession> {
  const task = ortCreateQueue.then(async () => {
    const useWebGpu = await hasWebGpu();
    ensureOrtWasmEnv();
    const modelUrl = browser.runtime.getURL(
      modelPath as Parameters<typeof browser.runtime.getURL>[0],
    );
    if (!useWebGpu) return createWithProviders(modelUrl, ["wasm"]);
    try {
      return await createWithProviders(modelUrl, ["webgpu", "wasm"]);
    } catch (error: unknown) {
      console.warn("ort: WebGPU session failed, falling back to WASM", error);
      webGpuAvailablePromise = Promise.resolve(false);
      return createWithProviders(modelUrl, ["wasm"]);
    }
  });
  ortCreateQueue = task.catch((error: unknown) => {
    console.warn("ort: session creation failed", error);
    return false;
  });
  return task;
}

function yieldToExtensionUi(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

// Serialize all ORT session.run calls and yield on CPU WASM so the popup opens immediately
export function runOrtSession(
  session: ort.InferenceSession,
  feeds: Record<string, ort.Tensor>,
): Promise<ort.InferenceSession.OnnxValueMapType> {
  const task = ortRunQueue.then(async () => {
    if (!(await hasWebGpu())) await yieldToExtensionUi();
    return session.run(feeds);
  });
  ortRunQueue = task.catch((error: unknown) => {
    console.warn("ort: session run failed", error);
    return false;
  });
  return task;
}

// Initialize ONNX Runtime session for InsightFace genderage model
export function getGenderSession(): Promise<ort.InferenceSession> {
  sessionPromise ??= createOrtSession("/models/genderage.onnx").catch(
    (error: unknown) => {
      sessionPromise = undefined;
      throw error;
    },
  );
  return sessionPromise;
}

// Compute eye-roll angle only when horizontal inter-ocular spacing is wide enough (avoids profile jitter)
export function computeSafeEyeRollAngle(
  keypoints: readonly (readonly [number, number])[] | undefined,
  boxWidth: number,
): number {
  const leftEye = keypoints?.[0];
  const rightEye = keypoints?.[1];
  if (!leftEye || !rightEye) return 0;
  const dx = rightEye[0] - leftEye[0];
  return dx <= Math.max(2, boxWidth * 0.18)
    ? 0
    : Math.atan2(rightEye[1] - leftEye[1], dx);
}

interface FaceRenderInput {
  ctx: CanvasRenderingContext2D;
  source: HTMLCanvasElement | ImageBitmap;
  box: readonly [number, number, number, number];
  keypoints?: readonly (readonly [number, number])[];
  target: Float32Array;
  baseOffset: number;
}

// Render a 1.5x centered face crop (using fast 9-arg sub-rect when unrotated) into NCHW floats
function renderFaceToChw(input: FaceRenderInput): void {
  const { ctx, source, box, keypoints, target, baseOffset } = input;
  const [bx, by, bw, bh] = box;
  const side = Math.max(1, Math.max(bw, bh) * CROP_SCALE);
  const cx = bx + bw / 2;
  const cy = by + bh * 0.5;
  const angle = computeSafeEyeRollAngle(keypoints, bw);

  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, GENDER_INPUT_SIZE, GENDER_INPUT_SIZE);
  if (Math.abs(angle) > 0.08 && Math.abs(angle) < 0.85) {
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const scale = GENDER_INPUT_SIZE / side;
    ctx.translate(GENDER_INPUT_SIZE / 2, GENDER_INPUT_SIZE / 2);
    ctx.rotate(-angle);
    ctx.scale(scale, scale);
    ctx.drawImage(source, -cx, -cy);
    ctx.restore();
  } else {
    const half = side * 0.5;
    ctx.drawImage(
      source,
      cx - half,
      cy - half,
      side,
      side,
      0,
      0,
      GENDER_INPUT_SIZE,
      GENDER_INPUT_SIZE,
    );
  }

  // Convert RGBA HWC bytes to RGB NCHW float32 [0..255] expected by InsightFace genderage
  const { data } = ctx.getImageData(0, 0, GENDER_INPUT_SIZE, GENDER_INPUT_SIZE);
  if (data.length < GENDER_PLANE * 4) return;
  const gBase = baseOffset + GENDER_PLANE;
  const bBase = gBase + GENDER_PLANE;
  let offset = 0;
  for (let i = 0; i < GENDER_PLANE; i += 1) {
    target[baseOffset + i] = data[offset + 0] ?? 0;
    target[gBase + i] = data[offset + 1] ?? 0;
    target[bBase + i] = data[offset + 2] ?? 0;
    offset += 4;
  }
}

// Softmax gender logits into female probability and scale age to years without subarray allocs
function decodeGenderAgeAt(
  logits: Float32Array,
  base: number,
): { probFemale: number; age: number } {
  const femaleLogit = logits.at(base) ?? 0;
  const maleLogit = logits.at(base + 1) ?? 0;
  const ageScaled = logits.at(base + 2) ?? 0;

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
  return { gender, genderScore, probFemale, age };
}

export interface BatchGenderItem {
  source: HTMLCanvasElement | ImageBitmap;
  box: readonly [number, number, number, number];
  keypoints?: readonly (readonly [number, number])[];
}

// Grow one shared batch buffer on demand instead of retaining a Map per dynamic batch size
function getBatchBuffer(bucket: number): Float32Array {
  const needed = bucket * 3 * GENDER_PLANE;
  if (genderBatchBuffer.length < needed) {
    genderBatchBuffer = new Float32Array(needed);
  }
  return genderBatchBuffer.subarray(0, needed);
}

// Pad WebGPU batch sizes to power-of-two buckets to minimize shader recompilations
export function padWebGpuBucket(
  count: number,
  buckets: readonly number[],
): number {
  return buckets.find((size) => size >= count) ?? count;
}

// Classify a batch of face crops in one ONNX call using bucketed sizes on WebGPU
export async function classifyFaceBatchGenderAge(
  items: readonly BatchGenderItem[],
): Promise<GenderPrediction[]> {
  if (items.length === 0) return [];
  const session = await getGenderSession();
  const bucket = (await hasWebGpu())
    ? padWebGpuBucket(items.length, [1, 2, 4, 8, 16, 32])
    : items.length;
  const batchChw = getBatchBuffer(bucket);
  const ctx = getCropSurface();
  const stride = 3 * GENDER_PLANE;

  for (const [idx, item] of items.entries()) {
    renderFaceToChw({
      ctx,
      source: item.source,
      box: item.box,
      ...(item.keypoints && { keypoints: item.keypoints }),
      target: batchChw,
      baseOffset: idx * stride,
    });
  }
  if (bucket > items.length) {
    batchChw.fill(0, items.length * stride);
  }

  const inputName = session.inputNames[0] ?? "data";
  const inputTensor = new ort.Tensor("float32", batchChw, [
    bucket,
    3,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  ]);
  let outputTensor: ort.Tensor | undefined;

  try {
    // Execute batched gender-age inference and slice out padded slots
    const outputs = await runOrtSession(session, { [inputName]: inputTensor });
    outputTensor = Object.values(outputs)[0];
    if (!outputTensor) {
      throw new Error("GenderAge ONNX session returned no output tensor");
    }
    const logits = outputTensor.data as Float32Array;
    return items.map((_, idx) => {
      const raw = decodeGenderAgeAt(logits, idx * 3);
      return toGenderPrediction(raw.probFemale, raw.age);
    });
  } finally {
    outputTensor?.dispose();
    inputTensor.dispose();
  }
}
