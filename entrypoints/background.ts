// Background service worker managing offscreen inference, stats, and menus.

import { DEFAULT_STATS, SETTINGS_STORAGE_KEY } from "@/lib/constants.ts";
import {
  isHostnameWhitelisted,
  loadSettings,
  loadStats,
  saveSettings,
  saveStats,
  toggleWhitelistHost,
} from "@/lib/storage.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
  GazeGuardStats,
  RuntimeMessage,
} from "@/lib/types.ts";

const OFFSCREEN_PATH = "/offscreen.html";
const MENU_TOGGLE_SITE = "gazeguard-toggle-site";
const MENU_TOGGLE_PAUSE = "gazeguard-toggle-pause";

let offscreenCreating: Promise<void> | undefined;
let offscreenReady: Promise<void> | undefined;
let cachedStats: GazeGuardStats | undefined;
let cachedSettings: GazeGuardSettings | undefined;
let settingsGeneration = 0;
let statsFlushTimer: ReturnType<typeof setTimeout> | undefined;
let statsWriteQueue: Promise<void> = Promise.resolve();

async function hasOffscreenDocument(): Promise<boolean> {
  const contexts = await browser.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [browser.runtime.getURL(OFFSCREEN_PATH)],
  });
  return contexts.length > 0;
}

// Load settings once per service-worker lifetime and refresh on storage changes
async function getSettings(): Promise<GazeGuardSettings> {
  if (cachedSettings) return cachedSettings;
  const generation = settingsGeneration;
  const loaded = await loadSettings();
  if (generation === settingsGeneration) cachedSettings = loaded;
  return loaded;
}

// Wait until offscreen.html has registered its runtime.onMessage listener
async function waitForOffscreenReady(): Promise<void> {
  for (let attempt = 0; attempt < 20; attempt++) {
    try {
      const pong = await browser.runtime.sendMessage<
        unknown,
        { ok?: boolean } | undefined
      >({
        target: "offscreen",
        payload: { type: "pingOffscreen" },
      });
      if (pong?.ok) return;
    } catch {
      // Offscreen script is still parsing; retry briefly
    }
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
  throw new Error("Offscreen document failed readiness ping");
}

// Serialize offscreen creation so concurrent media bursts never race
async function ensureOffscreenDocument(): Promise<void> {
  if (offscreenReady && !(await hasOffscreenDocument())) {
    offscreenReady = undefined;
  }
  offscreenReady ??= (async () => {
    if (!(await hasOffscreenDocument())) {
      offscreenCreating ??= browser.offscreen
        .createDocument({
          url: OFFSCREEN_PATH,
          reasons: ["BLOBS"],
          justification:
            "Run local WebGL/WASM vision models for media filtering.",
        })
        .finally(() => {
          offscreenCreating = undefined;
        });
      await offscreenCreating;
    }
    await waitForOffscreenReady();
  })().catch((error: unknown) => {
    offscreenReady = undefined;
    throw error;
  });
  return offscreenReady;
}

// Send an IPC envelope to offscreen, recreating and retrying once if offscreen died
async function sendToOffscreen<T>(
  payload: unknown,
  settings: GazeGuardSettings,
): Promise<T | undefined> {
  await ensureOffscreenDocument();
  try {
    const response = await browser.runtime.sendMessage<unknown, T | undefined>({
      target: "offscreen",
      payload,
      settings,
    });
    if (response !== undefined) return response;
  } catch {
    // Recreate crashed offscreen document below and retry once
  }
  offscreenReady = undefined;
  await ensureOffscreenDocument();
  return browser.runtime.sendMessage<unknown, T | undefined>({
    target: "offscreen",
    payload,
    settings,
  });
}

// Start the offscreen document without leaving a rejected promise unobserved
function startOffscreen(): void {
  void ensureOffscreenDocument().catch((error: unknown) => {
    console.error("GazeGuard offscreen startup failed", error);
  });
}

function scheduleStatsFlush(): void {
  statsFlushTimer ??= setTimeout(() => {
    statsFlushTimer = undefined;
    if (cachedStats) {
      void saveStats(cachedStats);
    }
  }, 1500);
}

function applyAnalysisStats(responses: readonly AnalyzeMediaResponse[]): void {
  if (!cachedStats) return;
  let { scanned, blurred, cacheHits, avgLatencyMs } = cachedStats;
  for (const response of responses) {
    if (!response.ok) continue;
    scanned += 1;
    if (response.decision.shouldBlur) blurred += 1;
    if (response.cached) cacheHits += 1;

    // Average latency only over actual uncached inference calls
    const uncachedCount = scanned - cacheHits;
    if (!response.cached && uncachedCount > 0) {
      const prevTotal = avgLatencyMs * (uncachedCount - 1);
      avgLatencyMs = Math.round(
        (prevTotal + response.latencyMs) / uncachedCount,
      );
    }
  }
  cachedStats = { scanned, blurred, cacheHits, avgLatencyMs };
  scheduleStatsFlush();
}

// Serialize stat updates so concurrent batches never lose increments
function recordAnalysisStats(responses: readonly AnalyzeMediaResponse[]): void {
  statsWriteQueue = statsWriteQueue
    .then(async () => {
      cachedStats ??= await loadStats();
      applyAnalysisStats(responses);
    })
    .catch((error: unknown) => {
      console.error("GazeGuard stats update failed", error);
    });
}

// Forward media payloads and current settings to the offscreen document
async function forwardAnalysis(
  request: AnalyzeMediaRequest,
): Promise<AnalyzeMediaResponse> {
  const settings = await getSettings();
  const response = await sendToOffscreen<AnalyzeMediaResponse>(
    request,
    settings,
  );

  if (!response) {
    return {
      ok: false,
      decision: { shouldBlur: false, reason: "error", confidence: 0 },
      cached: false,
      latencyMs: 0,
      error: "No response from offscreen inference document",
    };
  }

  recordAnalysisStats([response]);
  return response;
}

// Forward a batch of media items to the offscreen Spatial Atlas engine
async function forwardBatchAnalysis(
  request: AnalyzeBatchRequest,
): Promise<AnalyzeBatchResponse> {
  const settings = await getSettings();
  const response = await sendToOffscreen<AnalyzeBatchResponse>(
    request,
    settings,
  );

  if (!response) {
    return {
      ok: false,
      results: [],
      batchLatencyMs: 0,
      error: "No response from offscreen inference document",
    };
  }

  recordAnalysisStats(response.results);
  return response;
}

// Update the toolbar badge to reflect global pause or per-site whitelist state
async function updateActionBadge(tabId?: number): Promise<void> {
  const settings = await getSettings();
  if (settings.status === "paused") {
    await browser.action.setBadgeText({ text: "OFF" });
    await browser.action.setBadgeBackgroundColor({ color: "#b45309" });
    return;
  }

  let hostname = "";
  if (tabId !== undefined) {
    try {
      const tab = await browser.tabs.get(tabId);
      if (tab.url) hostname = new URL(tab.url).hostname;
    } catch {
      hostname = "";
    }
  }

  if (hostname && isHostnameWhitelisted(hostname, settings.whitelist)) {
    await browser.action.setBadgeText({ text: "SKIP" });
    await browser.action.setBadgeBackgroundColor({ color: "#475569" });
    return;
  }

  await browser.action.setBadgeText({ text: "ON" });
  await browser.action.setBadgeBackgroundColor({ color: "#0f766e" });
}

function registerContextMenus(): void {
  void browser.contextMenus.removeAll().then(() => {
    browser.contextMenus.create({
      id: MENU_TOGGLE_SITE,
      title: "Toggle GazeGuard on this site",
      contexts: ["page", "image", "video"],
    });
    browser.contextMenus.create({
      id: MENU_TOGGLE_PAUSE,
      title: "Pause / Resume GazeGuard",
      contexts: ["page", "image", "video"],
    });
  });
}

async function handleMessage(message: RuntimeMessage): Promise<unknown> {
  // Route media analysis, batching, and stats requests from content and popup scripts
  switch (message.type) {
    case "analyzeMedia": {
      return forwardAnalysis(message);
    }
    case "analyzeBatch": {
      return forwardBatchAnalysis(message);
    }
    case "getStats": {
      await statsWriteQueue;
      cachedStats ??= await loadStats();
      return cachedStats;
    }
    case "resetStats": {
      await statsWriteQueue;
      cachedStats = { ...DEFAULT_STATS };
      await saveStats(cachedStats);
      return cachedStats;
    }
    case "pingOffscreen":
    case "togglePagePause":
    case "toggleSiteWhitelist": {
      return undefined;
    }
  }
}

export default defineBackground(() => {
  startOffscreen();

  browser.runtime.onInstalled.addListener(() => {
    registerContextMenus();
    void updateActionBadge();
    startOffscreen();
  });

  browser.runtime.onStartup.addListener(() => {
    registerContextMenus();
    void updateActionBadge();
    startOffscreen();
  });

  // Handle context menu actions for pausing or whitelisting the active site
  browser.contextMenus.onClicked.addListener((info, tab) => {
    void (async () => {
      const settings = await getSettings();
      if (info.menuItemId === MENU_TOGGLE_PAUSE) {
        const nextStatus = settings.status === "paused" ? "active" : "paused";
        await saveSettings({ ...settings, status: nextStatus });
        await updateActionBadge(tab?.id);
        return;
      }
      if (info.menuItemId === MENU_TOGGLE_SITE && tab?.url) {
        const hostname = new URL(tab.url).hostname;
        const whitelist = toggleWhitelistHost(settings.whitelist, hostname);
        await saveSettings({ ...settings, whitelist });
        await updateActionBadge(tab.id);
      }
    })();
  });

  browser.tabs.onActivated.addListener(({ tabId }) => {
    void updateActionBadge(tabId);
  });

  browser.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "sync" || !Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
      return;
    }
    settingsGeneration += 1;
    cachedSettings = undefined;
    void browser.runtime
      .sendMessage({
        target: "offscreen",
        payload: { type: "purgePartialCache" },
      })
      .catch(() => false);
    void updateActionBadge();
  });

  // Route content-script analysis and popup stats messages
  browser.runtime.onMessage.addListener(
    (
      message: unknown,
      sender: unknown,
      sendResponse: (response: unknown) => void,
    ): boolean => {
      const senderId = (sender as { id?: string } | undefined)?.id;
      if (senderId && senderId !== browser.runtime.id) {
        return false;
      }
      const payload = message as RuntimeMessage | undefined;
      if (!payload || typeof payload.type !== "string") {
        return false;
      }
      if (
        payload.type !== "analyzeMedia" &&
        payload.type !== "analyzeBatch" &&
        payload.type !== "getStats" &&
        payload.type !== "resetStats"
      ) {
        return false;
      }

      void handleMessage(payload)
        .then((result) => {
          sendResponse(result);
        })
        .catch((error: unknown) => {
          // Surface offscreen errors cleanly to the caller
          sendResponse({
            ok: false,
            error: error instanceof Error ? error.message : String(error),
          });
        });

      return true;
    },
  );
});
