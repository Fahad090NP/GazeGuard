// Shared ONNX Runtime WebGPU/WASM session management, FP32 upcast, and batch bucketing.

import * as ort from "onnxruntime-web/jspi";

import { upcastOnnxFp16ToFp32 } from "./onnxFp32.ts";

let ortEnvConfigured = false;
let ortCreateQueue: Promise<unknown> = Promise.resolve();
let ortRunQueue: Promise<unknown> = Promise.resolve();
export type WebGpuMode = "f16" | "fp32" | "none";
let webGpuModePromise: Promise<WebGpuMode> | undefined;

interface WebGpuAdapterLike {
  features?: { has: (feature: string) => boolean };
}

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
  const modelUrl = browser.runtime.getURL("/models/yolov9_t_wholebody34.onnx");
  ort.env.wasm.wasmPaths = modelUrl.replace(
    /models\/yolov9_t_wholebody34\.onnx$/,
    "ort/",
  );
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  // MV3 CSP blocks ORT module-worker proxies; see docs/inference.md#mv3-runtime-constraints
  ort.env.wasm.proxy = false;
  ort.env.logLevel = "error";
}

// Detect native f16 WebGPU, fp32 WebGPU (via in-memory upcast), or CPU WASM fallback
export function getWebGpuMode(): Promise<WebGpuMode> {
  webGpuModePromise ??= (async (): Promise<WebGpuMode> => {
    stripWindowsWebGpuPowerPreference();
    if (!("gpu" in navigator)) return "none";
    try {
      const gpu = (
        navigator as unknown as {
          gpu: { requestAdapter: () => Promise<WebGpuAdapterLike | undefined> };
        }
      ).gpu;
      const adapter = await gpu.requestAdapter();
      if (!adapter) return "none";
      return adapter.features?.has("shader-f16") ? "f16" : "fp32";
    } catch {
      return "none";
    }
  })();
  return webGpuModePromise;
}

export async function hasWebGpu(): Promise<boolean> {
  return (await getWebGpuMode()) !== "none";
}

function createWithProviders(
  source: string | Uint8Array,
  executionProviders: readonly string[],
): Promise<ort.InferenceSession> {
  return ort.InferenceSession.create(source as string, {
    executionProviders,
    graphOptimizationLevel: "all",
    logSeverityLevel: 3,
  });
}

async function loadFp32ModelBytes(modelUrl: string): Promise<Uint8Array> {
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch model ${modelUrl}: ${String(response.status)}`,
    );
  }
  return upcastOnnxFp16ToFp32(new Uint8Array(await response.arrayBuffer()));
}

// Create an ONNX session on WebGPU (upcasting FP16 models on non-f16 GPUs) or WASM fallback
export function createOrtSession(
  modelPath: string,
): Promise<ort.InferenceSession> {
  const task = ortCreateQueue.then(async () => {
    const mode = await getWebGpuMode();
    ensureOrtWasmEnv();
    const modelUrl = browser.runtime.getURL(
      modelPath as Parameters<typeof browser.runtime.getURL>[0],
    );
    if (mode === "none") return createWithProviders(modelUrl, ["wasm"]);

    // YOLOv9-Wholebody34 is already pure FP32 so only FP16 auxiliary models need in-memory upcast
    const isFp32Native = modelPath.includes("yolov9_t_wholebody34");
    const source =
      mode === "fp32" && !isFp32Native
        ? await loadFp32ModelBytes(modelUrl)
        : modelUrl;
    try {
      return await createWithProviders(source, ["webgpu", "wasm"]);
    } catch (error: unknown) {
      console.warn(
        `ort: WebGPU (${mode}) session failed, falling back to WASM`,
        error,
      );
      webGpuModePromise = Promise.resolve("none");
      return createWithProviders(source, ["wasm"]);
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
    if ((await getWebGpuMode()) === "none") await yieldToExtensionUi();
    return session.run(feeds);
  });
  ortRunQueue = task.catch((error: unknown) => {
    console.warn("ort: session run failed", error);
    return false;
  });
  return task;
}

// Pad WebGPU batch sizes to power-of-two buckets to minimize shader recompilations
export function padWebGpuBucket(
  count: number,
  buckets: readonly number[],
): number {
  return buckets.find((size) => size >= count) ?? count;
}
