// Offscreen document lifecycle and resilient IPC envelope delivery for the background worker.

import type { GazeGuardSettings } from "./types.ts";

export const OFFSCREEN_PATH = "/offscreen.html";
let offscreenCreating: Promise<void> | undefined;
let offscreenReady: Promise<void> | undefined;
let offscreenEstablished = false;

export async function hasOffscreenDocument(): Promise<boolean> {
  const contexts = await browser.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [browser.runtime.getURL(OFFSCREEN_PATH)],
  });
  return contexts.length > 0;
}

// Wait until offscreen.html has registered its runtime.onMessage listener
async function waitForOffscreenReady(): Promise<void> {
  for (let attempt = 0; attempt < 30; attempt++) {
    try {
      const pong = await browser.runtime.sendMessage<
        unknown,
        { ok?: boolean } | undefined
      >({
        target: "offscreen",
        payload: { type: "pingOffscreen" },
      });
      if (pong?.ok) return;
    } catch (error: unknown) {
      // Offscreen script may still be parsing on early pings; warn only if delayed
      if (attempt >= 8) {
        console.warn("background: offscreen readiness ping delayed", error);
      }
    }
    const delayMs = attempt < 8 ? 40 : Math.min(200, 40 + (attempt - 8) * 20);
    await new Promise((resolve) => setTimeout(resolve, delayMs));
  }
  throw new Error("Offscreen document failed readiness ping");
}

// Serialize offscreen creation and trust fast-path established state unless forceVerify is set
export async function ensureOffscreenDocument(
  forceVerify = false,
): Promise<void> {
  if (offscreenReady && offscreenEstablished && !forceVerify) {
    return offscreenReady;
  }
  if (forceVerify && !(await hasOffscreenDocument())) {
    offscreenReady = undefined;
    offscreenEstablished = false;
  }
  offscreenReady ??= (async () => {
    if (!(await hasOffscreenDocument())) {
      offscreenCreating ??= browser.offscreen
        .createDocument({
          url: OFFSCREEN_PATH,
          reasons: ["BLOBS"],
          justification:
            "Decode image blobs via createImageBitmap/canvas and run local WebGPU/WASM vision models for media filtering.",
        })
        .catch(async (error: unknown) => {
          // Tolerate benign single-document race when another wake beat createDocument
          const detail = error instanceof Error ? error.message : String(error);
          if (
            /single offscreen document/i.test(detail) &&
            (await hasOffscreenDocument())
          ) {
            return;
          }
          throw error;
        })
        .finally(() => {
          offscreenCreating = undefined;
        });
      await offscreenCreating;
    }
    await waitForOffscreenReady();
    offscreenEstablished = true;
  })().catch((error: unknown) => {
    offscreenReady = undefined;
    offscreenEstablished = false;
    throw error;
  });
  return offscreenReady;
}

// Send an IPC envelope to offscreen, recreating and retrying once if offscreen died
export async function sendToOffscreen<T>(
  payload: unknown,
  settings?: GazeGuardSettings,
): Promise<T | undefined> {
  const attempted = offscreenReady;
  try {
    await ensureOffscreenDocument();
    const response = await browser.runtime.sendMessage<unknown, T | undefined>({
      target: "offscreen",
      payload,
      ...(settings && { settings }),
    });
    if (response !== undefined) return response;
  } catch (error: unknown) {
    // Only warn when a live offscreen document failed; skip normal Chrome idle eviction noise
    if (await hasOffscreenDocument()) {
      console.warn("background: offscreen message failed, recreating", error);
    }
  }
  if (offscreenReady === attempted) {
    offscreenReady = undefined;
    offscreenEstablished = false;
  }
  await ensureOffscreenDocument(true);
  return browser.runtime.sendMessage<unknown, T | undefined>({
    target: "offscreen",
    payload,
    ...(settings && { settings }),
  });
}

// Start the offscreen document without leaving a rejected promise unobserved
export function startOffscreen(): void {
  ensureOffscreenDocument(true).catch((error: unknown) => {
    console.error("GazeGuard offscreen startup failed", error);
  });
}
