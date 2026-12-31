// Shared ONNX Runtime WebGPU/WASM session management, FP32 upcast, and batch bucketing.

import * as ort from "onnxruntime-web/jspi";

import { upcastOnnxFp16ToFp32 } from "./onnxFp32.ts";

let ortEnvConfigured = false;

// Single queue serializes both session creation and inference runs on the shared WebGPU device
let ortQueue: Promise<unknown> = Promise.resolve();
export type WebGpuMode = "f16" | "fp32" | "none";
let webGpuModePromise: Promise<WebGpuMode> | undefined;
const sessionResetCallbacks = new Set<() => void>();

interface WebGpuAdapterLike {
  features?: { has: (feature: string) => boolean };
  isFallbackAdapter?: boolean;
  info?: { isFallbackAdapter?: boolean };
}

// Register session caches to invalidate on WebGPU device loss or OOM recovery
export function registerOrtSessionReset(callback: () => void): void {
  sessionResetCallbacks.add(callback);
}

function resetAllOrtSessions(): void {
  webGpuModePromise = Promise.resolve("none");
  for (const reset of sessionResetCallbacks) {
    reset();
  }
}

// Allow an explicit user retry to re-probe WebGPU after a transient device failure
export function retryWebGpuProbe(): void {
  webGpuModePromise = undefined;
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
  if (
    !gpu ||
    typeof gpu.requestAdapter !== "function" ||
    Reflect.get(gpu.requestAdapter, "ggSanitized") === true
  ) {
    return;
  }
  const originalRequestAdapter = gpu.requestAdapter.bind(gpu);
  const sanitizedRequestAdapter = (
    options?: Record<string, unknown>,
  ): Promise<unknown> => {
    if (!options || !("powerPreference" in options)) {
      return originalRequestAdapter(options);
    }
    const sanitized = { ...options };
    Reflect.deleteProperty(sanitized, "powerPreference");
    return originalRequestAdapter(
      Object.keys(sanitized).length > 0 ? sanitized : undefined,
    );
  };
  Reflect.set(sanitizedRequestAdapter, "ggSanitized", true);
  Object.defineProperty(gpu, "requestAdapter", {
    configurable: true,
    writable: true,
    value: sanitizedRequestAdapter,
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

function isSoftwareAdapter(adapter: WebGpuAdapterLike): boolean {
  return Boolean(adapter.isFallbackAdapter ?? adapter.info?.isFallbackAdapter);
}

// Detect native f16 WebGPU, fp32 WebGPU (excluding software adapters), or CPU WASM fallback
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
      if (!adapter || isSoftwareAdapter(adapter)) return "none";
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

// Create an ONNX session on strict WebGPU (no silent fallback) or WASM fallback on GPU error
export function createOrtSession(
  modelPath: string,
): Promise<ort.InferenceSession> {
  const task = ortQueue.then(async () => {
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
      return await createWithProviders(source, ["webgpu"]);
    } catch (error: unknown) {
      console.warn(
        `ort: WebGPU (${mode}) session failed, falling back to WASM`,
        error,
      );
      resetAllOrtSessions();
      return createWithProviders(source, ["wasm"]);
    }
  });
  ortQueue = task.catch((error: unknown) => {
    console.warn("ort: session creation failed", error);
    return false;
  });
  return task;
}

const macrotaskQueue: (() => void)[] = [];
let yieldChannel: MessageChannel | undefined;

function getYieldChannel(): MessageChannel | undefined {
  if (typeof MessageChannel === "undefined") return undefined;
  if (!yieldChannel) {
    yieldChannel = new MessageChannel();
    yieldChannel.port1.addEventListener("message", () => {
      const next = macrotaskQueue.shift();
      next?.();
    });
    yieldChannel.port1.start();
  }
  return yieldChannel;
}

// Schedule a 0ms macrotask via MessageChannel to avoid Chromium's 4ms nested setTimeout clamp
export function scheduleMacrotask(callback: () => void): void {
  const channel = getYieldChannel();
  if (!channel) {
    setTimeout(callback, 0);
    return;
  }
  macrotaskQueue.push(callback);
  channel.port2.postMessage(undefined);
}

export function yieldToExtensionUi(): Promise<void> {
  return new Promise((resolve) => {
    scheduleMacrotask(resolve);
  });
}

function isWebGpuRuntimeError(error: unknown): boolean {
  const text = error instanceof Error ? error.message : String(error);
  return /webgpu|device.*lost|out of memory|oom|gpu/i.test(text);
}

// Serialize ORT session.run calls, yield for popup responsiveness, and recover from GPU loss
export function runOrtSession(
  session: ort.InferenceSession,
  feeds: Record<string, ort.Tensor>,
): Promise<ort.InferenceSession.OnnxValueMapType> {
  const task = ortQueue.then(async () => {
    await yieldToExtensionUi();
    try {
      return await session.run(feeds);
    } catch (error: unknown) {
      if ((await getWebGpuMode()) !== "none" && isWebGpuRuntimeError(error)) {
        console.warn("ort: WebGPU runtime failure, resetting to WASM", error);
        resetAllOrtSessions();
      }
      throw error;
    }
  });
  ortQueue = task.catch((error: unknown) => {
    console.warn("ort: session run failed", error);
    return false;
  });
  return task;
}

// Pad WebGPU batch sizes to power-of-two buckets to minimize shader recompilations

// Round up to the next supported bucket so no age evidence is discarded
export function padWebGpuBucket(
  count: number,
  buckets: readonly number[],
): number {
  return buckets.find((size) => size >= count) ?? count; // Fall back to raw count above all buckets
}
