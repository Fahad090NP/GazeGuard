// Offscreen document entrypoint handling WebGL/WASM inference requests.

import {
  analyzeMediaPayload,
  warmUpInferenceEngine,
} from "@/lib/inferenceEngine.ts";
import { loadSettings } from "@/lib/storage.ts";
import type { AnalyzeMediaRequest, AnalyzeMediaResponse } from "@/lib/types.ts";

interface OffscreenEnvelope {
  target?: string;
  payload?: AnalyzeMediaRequest | { type: "pingOffscreen" };
}

async function handleAnalyze(
  request: AnalyzeMediaRequest,
): Promise<AnalyzeMediaResponse> {
  const settings = await loadSettings();
  return analyzeMediaPayload(request, settings);
}

// Register listener immediately so early messages queue cleanly during warmup
browser.runtime.onMessage.addListener(
  (
    message: unknown,
    _sender: unknown,
    sendResponse: (response: unknown) => void,
  ): boolean => {
    const envelope = message as OffscreenEnvelope | undefined;
    if (envelope?.target !== "offscreen" || !envelope.payload) {
      return false;
    }

    if (envelope.payload.type === "pingOffscreen") {
      sendResponse({ ok: true });
      return false;
    }

    void handleAnalyze(envelope.payload)
      .then((result) => {
        sendResponse(result);
      })
      .catch((error: unknown) => {
        sendResponse({
          ok: false,
          decision: { shouldBlur: false, reason: "error", confidence: 0 },
          cached: false,
          latencyMs: 0,
          error: error instanceof Error ? error.message : String(error),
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
