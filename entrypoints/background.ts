// Background service worker managing offscreen inference, stats, and menus.

import { DEFAULT_STATS } from "@/lib/constants.ts";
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
  GazeGuardStats,
  RuntimeMessage,
} from "@/lib/types.ts";

const OFFSCREEN_PATH = "/offscreen.html";
const MENU_TOGGLE_SITE = "gazeguard-toggle-site";
const MENU_TOGGLE_PAUSE = "gazeguard-toggle-pause";

let offscreenCreating: Promise<void> | undefined;
let cachedStats: GazeGuardStats | undefined;
let statsFlushTimer: ReturnType<typeof setTimeout> | undefined;

async function hasOffscreenDocument(): Promise<boolean> {
  const contexts = await browser.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [browser.runtime.getURL(OFFSCREEN_PATH)],
  });
  return contexts.length > 0;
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
}

// Serialize offscreen creation so concurrent media bursts never race
async function ensureOffscreenDocument(): Promise<void> {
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
}

function scheduleStatsFlush(): void {
  statsFlushTimer ??= setTimeout(() => {
    statsFlushTimer = undefined;
    if (cachedStats) {
      void saveStats(cachedStats);
    }
  }, 1500);
}

async function recordAnalysisStats(
  response: AnalyzeMediaResponse,
): Promise<void> {
  if (!response.ok) return;
  cachedStats ??= await loadStats();
  const nextScanned = cachedStats.scanned + 1;
  const nextBlurred =
    cachedStats.blurred + (response.decision.shouldBlur ? 1 : 0);
  const nextCacheHits = cachedStats.cacheHits + (response.cached ? 1 : 0);

  // Average latency only over actual uncached inference calls
  const uncachedCount = nextScanned - nextCacheHits;
  let nextAvg = cachedStats.avgLatencyMs;
  if (!response.cached && uncachedCount > 0) {
    const prevUncachedCount = Math.max(0, uncachedCount - 1);
    const prevTotal = cachedStats.avgLatencyMs * prevUncachedCount;
    nextAvg = Math.round((prevTotal + response.latencyMs) / uncachedCount);
  }

  cachedStats = {
    scanned: nextScanned,
    blurred: nextBlurred,
    cacheHits: nextCacheHits,
    avgLatencyMs: nextAvg,
  };
  scheduleStatsFlush();
}

// Forward media payloads and current settings to the offscreen document
async function forwardAnalysis(
  request: AnalyzeMediaRequest,
): Promise<AnalyzeMediaResponse> {
  await ensureOffscreenDocument();
  const settings = await loadSettings();
  const response = await browser.runtime.sendMessage<
    unknown,
    AnalyzeMediaResponse | undefined
  >({
    target: "offscreen",
    payload: request,
    settings,
  });

  if (!response) {
    return {
      ok: false,
      decision: { shouldBlur: false, reason: "error", confidence: 0 },
      cached: false,
      latencyMs: 0,
      error: "No response from offscreen inference document",
    };
  }

  void recordAnalysisStats(response);
  return response;
}

// Forward a batch of media items to the offscreen Spatial Atlas engine
async function forwardBatchAnalysis(
  request: AnalyzeBatchRequest,
): Promise<AnalyzeBatchResponse> {
  await ensureOffscreenDocument();
  const settings = await loadSettings();
  const response = await browser.runtime.sendMessage<
    unknown,
    AnalyzeBatchResponse | undefined
  >({
    target: "offscreen",
    payload: request,
    settings,
  });

  if (!response) {
    return {
      ok: false,
      results: [],
      batchLatencyMs: 0,
      error: "No response from offscreen inference document",
    };
  }

  for (const item of response.results) {
    void recordAnalysisStats(item);
  }
  return response;
}

// Update the toolbar badge to reflect global pause or per-site whitelist state
async function updateActionBadge(tabId?: number): Promise<void> {
  const settings = await loadSettings();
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
      cachedStats ??= await loadStats();
      return cachedStats;
    }
    case "resetStats": {
      cachedStats = { ...DEFAULT_STATS };
      await saveStats(cachedStats);
      return cachedStats;
    }
    default: {
      return undefined;
    }
  }
}

export default defineBackground(() => {
  void ensureOffscreenDocument();

  browser.runtime.onInstalled.addListener(() => {
    registerContextMenus();
    void updateActionBadge();
    void ensureOffscreenDocument();
  });

  browser.runtime.onStartup.addListener(() => {
    registerContextMenus();
    void updateActionBadge();
    void ensureOffscreenDocument();
  });

  // Handle context menu actions for pausing or whitelisting the active site
  browser.contextMenus.onClicked.addListener((info, tab) => {
    void (async () => {
      const settings = await loadSettings();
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

  browser.storage.onChanged.addListener(() => {
    void updateActionBadge();
  });

  // Route content-script analysis and popup stats messages
  browser.runtime.onMessage.addListener(
    (
      message: unknown,
      _sender: unknown,
      sendResponse: (response: unknown) => void,
    ): boolean => {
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
