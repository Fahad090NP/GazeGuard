// Offscreen document entrypoint handling WebGPU/WASM inference, bulk cache probes, and stats.

import { analyzeBatchPayload } from "@/lib/batchEngine.ts";
import { evaluatePrediction } from "@/lib/classifier.ts";
import { DEFAULT_SETTINGS } from "@/lib/constants.ts";
import {
  analyzeMediaPayload,
  getEngineStatus,
  retryInferenceWarmup,
  shouldProtectOnError,
  warmUpInferenceEngine,
} from "@/lib/inferenceEngine.ts";
import {
  type CachedPrediction,
  flushPredictionStoreNow,
  lookupPersistentBatch,
} from "@/lib/predictionStore.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
  LookupCacheBatchRequest,
  LookupCacheBatchResponse,
} from "@/lib/types.ts";

type OffscreenWorkPayload =
  AnalyzeMediaRequest | AnalyzeBatchRequest | LookupCacheBatchRequest;

interface OffscreenEnvelope {
  target?: string;
  payload?:
    | OffscreenWorkPayload
    | { type: "pingOffscreen" }
    | { type: "getEngineStatus" }
    | { type: "retryWarmup" }
    | { type: "flushStats" }
    | { type: "resetStats" };
  settings?: GazeGuardSettings;
}

const STATS_FLUSH_MS = 1000; // Flush buffered counters promptly so popup stats stay fresh
const STATS_FLUSH_COUNT = 20;

let pendingScanned = 0;
let pendingBlurred = 0;
let pendingCacheHits = 0;
let pendingUncached = 0;
let pendingLatencySum = 0;
let statsFlushTimer: ReturnType<typeof setTimeout> | undefined;

function resetPendingStats(): void {
  if (statsFlushTimer !== undefined) {
    clearTimeout(statsFlushTimer);
    statsFlushTimer = undefined;
  }
  pendingScanned = 0;
  pendingBlurred = 0;
  pendingCacheHits = 0;
  pendingUncached = 0;
  pendingLatencySum = 0;
}

let statsFlushInFlight: Promise<void> | undefined;

// Flush buffered offscreen inference metrics to the background worker in one IPC message
function flushStatsDelta(): void {
  if (pendingScanned === 0) {
    resetPendingStats();
    return;
  }

  const delta = {
    type: "recordStatsDelta" as const,
    scanned: pendingScanned,
    blurred: pendingBlurred,
    cacheHits: pendingCacheHits,
    uncachedCount: pendingUncached,
    latencySumMs: pendingLatencySum,
  };
  resetPendingStats();

  const delivery = browser.runtime
    .sendMessage(delta)
    .catch((error: unknown) => {
      console.warn("offscreen: stats delta flush failed", error);
    })
    .then(() => undefined);
  const tracked = delivery.finally(() => {
    if (statsFlushInFlight === tracked) statsFlushInFlight = undefined;
  });
  statsFlushInFlight = tracked;
}

// Reply only after any in-transit stats delta has reached the background worker
function replyAfterStatsFlush(sendResponse: (response: unknown) => void): void {
  void (async () => {
    await statsFlushInFlight;
    sendResponse({ ok: true });
  })().catch((error: unknown) => {
    console.warn("offscreen: stats flush wait failed", error);
    sendResponse({ ok: true });
  });
}

function scheduleOrFlushStats(): void {
  if (pendingScanned >= STATS_FLUSH_COUNT) {
    flushStatsDelta();
    return;
  }
  if (pendingScanned > 0) {
    statsFlushTimer ??= setTimeout(flushStatsDelta, STATS_FLUSH_MS);
  }
}

// Accumulate successful inference outcomes locally so high-rate bursts do not wake the SW per item
function bufferResponseStats(responses: readonly AnalyzeMediaResponse[]): void {
  for (const response of responses) {
    if (!response.ok) continue;
    pendingScanned += 1;
    if (response.decision.shouldBlur) pendingBlurred += 1;
    if (response.cached) {
      pendingCacheHits += 1;
    } else {
      pendingUncached += 1;
      pendingLatencySum += response.latencyMs;
    }
  }
  scheduleOrFlushStats();
}

// Count bulk L1/L2 reload cache hits in local stats so the popup cache ratio stays accurate
function bufferCacheProbeStats(
  hits: Record<string, CachedPrediction>,
  settings: GazeGuardSettings,
): void {
  for (const entry of Object.values(hits)) {
    pendingScanned += 1;
    pendingCacheHits += 1;
    if (evaluatePrediction(entry.raw, settings).shouldBlur) {
      pendingBlurred += 1;
    }
  }
  scheduleOrFlushStats();
}

// Dispatch bulk cache probes immediately without awaiting ONNX model warmup
async function handlePayload(
  request: OffscreenWorkPayload,
  settings: GazeGuardSettings = DEFAULT_SETTINGS,
): Promise<
  AnalyzeMediaResponse | AnalyzeBatchResponse | LookupCacheBatchResponse
> {
  const effective = settings;
  if (request.type === "lookupCacheBatch") {
    const hits = await lookupPersistentBatch(request.keys, effective);
    bufferCacheProbeStats(hits, effective);
    return { ok: true, hits };
  }
  if (request.type === "analyzeBatch") {
    const response = await analyzeBatchPayload(request, effective);
    if (response.ok) bufferResponseStats(response.results);
    return response;
  }
  const response = await analyzeMediaPayload(request, effective);
  bufferResponseStats([response]);
  return response;
}

function makePayloadError(
  payload: AnalyzeMediaRequest | AnalyzeBatchRequest | LookupCacheBatchRequest,
  errorText: string,
): unknown {
  if (payload.type === "lookupCacheBatch") {
    return { ok: false, hits: {} };
  }
  const shouldBlur = shouldProtectOnError(errorText);
  if (payload.type === "analyzeBatch") {
    const results = payload.items.map(() => ({
      ok: false,
      decision: {
        shouldBlur,
        reason: "error" as const,
        confidence: 0,
      },
      cached: false,
      latencyMs: 0,
      error: errorText,
    }));
    return {
      ok: false,
      results,
      batchLatencyMs: 0,
      error: errorText,
    };
  }

  // Runtime and inference failures keep protection active instead of exposing unjudged media
  return {
    ok: false,
    decision: { shouldBlur, reason: "error", confidence: 0 },
    cached: false,
    latencyMs: 0,
    error: errorText,
  };
}

// Flush pending IndexedDB cache writes and metrics before Chrome unloads an idle offscreen document
function flushOnUnload(): void {
  flushStatsDelta();
  flushPredictionStoreNow().catch((error: unknown) => {
    console.warn("offscreen: unload IDB flush failed", error);
  });
}

globalThis.addEventListener("pagehide", flushOnUnload);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) flushOnUnload();
});

function handleControlMessage(
  type: string,
  sendResponse: (response: unknown) => void,
): boolean {
  if (type === "pingOffscreen" || type === "flushStats") {
    if (type === "flushStats") {
      flushStatsDelta();
      replyAfterStatsFlush(sendResponse);
      return true;
    }
    sendResponse({ ok: true });
    return true;
  }

  // Let any in-transit delta land before zeroing so it cannot re-inflate reset stats

  if (type === "resetStats") {
    flushStatsDelta();
    void (async () => {
      await statsFlushInFlight;
      resetPendingStats();
      sendResponse({ ok: true });
    })().catch((error: unknown) => {
      console.warn("offscreen: reset stats flush wait failed", error);
      resetPendingStats();
      sendResponse({ ok: true });
    });
    return true;
  }
  if (type === "getEngineStatus") {
    sendResponse(getEngineStatus());
    return true;
  }
  if (type === "retryWarmup") {
    retryInferenceWarmup().catch((error: unknown) => {
      console.error("GazeGuard offscreen retry warmup failed", error);
    });
    sendResponse(getEngineStatus());
    return true;
  }
  return false;
}

// Register listener immediately so early cache probes and media batches resolve cleanly during warmup
browser.runtime.onMessage.addListener(
  (
    message: unknown,
    sender: unknown,
    sendResponse: (response: unknown) => void,
  ): boolean => {
    const senderId = (sender as { id?: string } | undefined)?.id;
    if (senderId !== browser.runtime.id) return false;
    const envelope = message as OffscreenEnvelope | undefined;
    if (
      envelope?.target !== "offscreen" ||
      !envelope.payload ||
      handleControlMessage(envelope.payload.type, sendResponse)
    ) {
      return false;
    }

    const payload = envelope.payload as OffscreenWorkPayload;
    const payloadType = Reflect.get(payload, "type") as string;
    if (
      !["analyzeMedia", "analyzeBatch", "lookupCacheBatch"].includes(
        payloadType,
      )
    ) {
      console.warn("offscreen: unknown payload type", payloadType);
      sendResponse({ ok: false, error: "Unknown offscreen payload type" });
      return false;
    }
    handlePayload(payload, envelope.settings)
      .then((result) => {
        sendResponse(result);
      })
      .catch((error: unknown) => {
        const errorText =
          error instanceof Error ? error.message : String(error);
        sendResponse(makePayloadError(payload, errorText));
      });

    // Keep the message channel open until async lookup or inference resolves
    return true;
  },
);

// Start model warmup asynchronously so chrome.offscreen.createDocument never blocks cache probes
function startBackgroundWarmup(): void {
  warmUpInferenceEngine().catch((error: unknown) => {
    console.error("GazeGuard offscreen warmup failed", error);
  });
}

startBackgroundWarmup();
