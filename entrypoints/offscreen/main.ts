// Offscreen document entrypoint handling WebGL/WASM inference requests.

import { analyzeBatchPayload } from "@/lib/batchEngine.ts";
import { DEFAULT_SETTINGS } from "@/lib/constants.ts";
import {
  analyzeMediaPayload,
  purgePartialPredictionKeys,
  warmUpInferenceEngine,
} from "@/lib/inferenceEngine.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "@/lib/types.ts";

interface OffscreenEnvelope {
  target?: string;
  payload?:
    | AnalyzeMediaRequest
    | AnalyzeBatchRequest
    | { type: "pingOffscreen" }
    | { type: "purgePartialCache" };
  settings?: GazeGuardSettings;
}

async function handleAnalyze(
  request: AnalyzeMediaRequest | AnalyzeBatchRequest,
  settings?: GazeGuardSettings,
): Promise<AnalyzeMediaResponse | AnalyzeBatchResponse> {
  const effective = settings ?? DEFAULT_SETTINGS;
  if (request.type === "analyzeBatch") {
    return analyzeBatchPayload(request, effective);
  }
  return analyzeMediaPayload(request, effective);
}

// Register listener immediately so early messages queue cleanly during warmup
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

    if (envelope.payload.type === "purgePartialCache") {
      purgePartialPredictionKeys();
      sendResponse({ ok: true });
      return false;
    }

    const payload = envelope.payload;
    void handleAnalyze(payload, envelope.settings)
      .then((result) => {
        sendResponse(result);
      })
      .catch((error: unknown) => {
        const errorText =
          error instanceof Error ? error.message : String(error);
        if (payload.type === "analyzeBatch") {
          sendResponse({
            ok: false,
            results: [],
            batchLatencyMs: 0,
            error: errorText,
          });
          return;
        }
        sendResponse({
          ok: false,
          decision: { shouldBlur: false, reason: "error", confidence: 0 },
          cached: false,
          latencyMs: 0,
          error: errorText,
        });
      });

    // Keep the message channel open until async inference resolves
    return true;
  },
);

// Preload models in the background after registering the message listener
try {
  await warmUpInferenceEngine();
} catch (error) {
  console.error("GazeGuard offscreen warmup failed", error);
}
