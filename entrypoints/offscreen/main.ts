// Offscreen document entrypoint handling WebGPU/WASM inference, bulk cache probes, and stats.

import { analyzeBatchPayload } from "@/lib/batchEngine.ts";
import { evaluatePrediction } from "@/lib/classifier.ts";
import { DEFAULT_SETTINGS } from "@/lib/constants.ts";
import {
  analyzeMediaPayload,
  getEngineStatus,
  retryInferenceWarmup,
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

interface OffscreenEnvelope {
  target?: string;
  payload?:
    | AnalyzeMediaRequest
    | AnalyzeBatchRequest
    | LookupCacheBatchRequest
    | { type: "pingOffscreen" }
    | { type: "getEngineStatus" }
    | { type: "retryWarmup" };
  settings?: GazeGuardSettings;
}

const STATS_FLUSH_MS = 2500;
const STATS_FLUSH_COUNT = 20;

let pendingScanned = 0;
let pendingBlurred = 0;
let pendingCacheHits = 0;
let pendingUncached = 0;
let pendingLatencySum = 0;
let statsFlushTimer: ReturnType<typeof setTimeout> | undefined;

// Flush buffered offscreen inference metrics to the background worker in one IPC message
function flushStatsDelta(): void {
  if (statsFlushTimer !== undefined) {
    clearTimeout(statsFlushTimer);
    statsFlushTimer = undefined;
  }
  if (pendingScanned === 0) return;

  const delta = {
    type: "recordStatsDelta" as const,
    scanned: pendingScanned,
    blurred: pendingBlurred,
    cacheHits: pendingCacheHits,
    uncachedCount: pendingUncached,
    latencySumMs: pendingLatencySum,
  };
  pendingScanned = 0;
  pendingBlurred = 0;
  pendingCacheHits = 0;
  pendingUncached = 0;
  pendingLatencySum = 0;

  browser.runtime.sendMessage(delta).catch((error: unknown) => {
    console.warn("offscreen: stats delta flush failed", error);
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
  request: AnalyzeMediaRequest | AnalyzeBatchRequest | LookupCacheBatchRequest,
  settings?: GazeGuardSettings,
): Promise<
  AnalyzeMediaResponse | AnalyzeBatchResponse | LookupCacheBatchResponse
> {
  const effective = settings ?? DEFAULT_SETTINGS;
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
  const timedOut = /timed?\s*out/i.test(errorText);
  if (payload.type === "analyzeBatch") {
    const results = payload.items.map(() => ({
      ok: false,
      decision: {
        shouldBlur: timedOut,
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

  // A timed-out inference is the hardest frame, so keep protection active instead of exposing it
  return {
    ok: false,
    decision: { shouldBlur: timedOut, reason: "error", confidence: 0 },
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

// Register listener immediately so early cache probes and media batches resolve cleanly during warmup
browser.runtime.onMessage.addListener(
  (
    message: unknown,
    sender: unknown,
    sendResponse: (response: unknown) => void,
  ): boolean => {
    const senderId = (sender as { id?: string } | undefined)?.id;
    if (senderId && senderId !== browser.runtime.id) return false;
    const envelope = message as OffscreenEnvelope | undefined;
    if (envelope?.target !== "offscreen" || !envelope.payload) {
      return false;
    }

    if (envelope.payload.type === "pingOffscreen") {
      sendResponse({ ok: true });
      return false;
    }

    if (envelope.payload.type === "getEngineStatus") {
      sendResponse(getEngineStatus());
      return false;
    }

    if (envelope.payload.type === "retryWarmup") {
      retryInferenceWarmup().catch((error: unknown) => {
        console.error("GazeGuard offscreen retry warmup failed", error);
      });
      sendResponse(getEngineStatus());
      return false;
    }

    const payload = envelope.payload;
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
