// Background service worker managing offscreen inference, per-tab badges, stats, and menus.

import { BADGE_COLORS, UI_TEXT } from "@/lib/config.ts";
import { DEFAULT_STATS, SETTINGS_STORAGE_KEY } from "@/lib/constants.ts";
import {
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
import { isHostnameWhitelisted, safeHostname } from "@/lib/url.ts";

const OFFSCREEN_PATH = "/offscreen.html";
const MENU_TOGGLE_SITE = "gazeguard-toggle-site";
const MENU_TOGGLE_PAUSE = "gazeguard-toggle-pause";
const MENU_TOGGLE_MODE = "gazeguard-toggle-mode";

let offscreenCreating: Promise<void> | undefined;
let offscreenReady: Promise<void> | undefined;
let offscreenEstablished = false;
let cachedStats: GazeGuardStats | undefined;
let cachedSettings: GazeGuardSettings | undefined;
let settingsGeneration = 0;
let statsFlushTimer: ReturnType<typeof setTimeout> | undefined;
let statsWriteQueue: Promise<void> = Promise.resolve();

// Report fire-and-forget background task failures without dropping diagnostics
function trackTask(label: string, task: () => Promise<unknown>): void {
  task().catch((error: unknown) => {
    console.warn(`background: ${label} failed`, error);
  });
}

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
    } catch (error: unknown) {
      // Offscreen script is still parsing; retry briefly
      console.warn("background: offscreen readiness ping failed", error);
    }
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
  throw new Error("Offscreen document failed readiness ping");
}

// Serialize offscreen creation so concurrent media bursts never race or wipe active startups
async function ensureOffscreenDocument(): Promise<void> {
  if (
    offscreenReady &&
    offscreenEstablished &&
    !(await hasOffscreenDocument())
  ) {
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
            "Run local WebGPU/WASM vision models for media filtering.",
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
  } catch (error: unknown) {
    // Recreate crashed offscreen document below and retry once
    console.warn("background: offscreen message failed, recreating", error);
  }
  offscreenReady = undefined;
  offscreenEstablished = false;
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
    const stats = cachedStats;
    if (stats) {
      trackTask("saveStats", () => saveStats(stats));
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

    // Average latency only over actual uncached per-item inference calls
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

async function applyTabBadge(
  tabId: number | undefined,
  text: string,
  color: string,
): Promise<void> {
  const target = tabId === undefined ? {} : { tabId };
  await browser.action.setBadgeText({ ...target, text });
  await browser.action.setBadgeBackgroundColor({ ...target, color });
}

// Update the toolbar badge per tab to reflect pause or site-specific whitelist status
async function updateActionBadge(
  tabId?: number,
  knownUrl?: string,
): Promise<void> {
  const settings = await getSettings();
  if (settings.status === "paused") {
    await applyTabBadge(tabId, "OFF", BADGE_COLORS.paused);
    return;
  }

  let hostname = safeHostname(knownUrl);
  if (!hostname && tabId !== undefined) {
    try {
      const tab = await browser.tabs.get(tabId);
      hostname = safeHostname(tab.url);
    } catch {
      hostname = "";
    }
  }

  if (hostname && isHostnameWhitelisted(hostname, settings.whitelist)) {
    await applyTabBadge(tabId, "SKIP", BADGE_COLORS.whitelisted);
    return;
  }
  await applyTabBadge(tabId, "ON", BADGE_COLORS.active);
}

// Refresh every active tab's badge when global settings or whitelist change
async function refreshActiveTabBadges(): Promise<void> {
  const activeTabs = await browser.tabs.query({ active: true });
  if (activeTabs.length === 0) {
    await updateActionBadge();
    return;
  }
  await Promise.all(
    activeTabs.map((tab) => updateActionBadge(tab.id, tab.url)),
  );
}

function registerContextMenus(): void {
  trackTask("registerContextMenus", () =>
    browser.contextMenus.removeAll().then(() => {
      browser.contextMenus.create({
        id: MENU_TOGGLE_SITE,
        title: UI_TEXT.menuToggleSite,
        contexts: ["page", "image", "video"],
      });
      browser.contextMenus.create({
        id: MENU_TOGGLE_MODE,
        title: UI_TEXT.menuToggleMode,
        contexts: ["page", "image", "video"],
      });
      browser.contextMenus.create({
        id: MENU_TOGGLE_PAUSE,
        title: UI_TEXT.menuTogglePause,
        contexts: ["page", "image", "video"],
      });
    }),
  );
}

async function handleContextMenuClick(
  menuItemId: string | number,
  tabId?: number,
  tabUrl?: string,
): Promise<void> {
  const settings = await getSettings();
  if (menuItemId === MENU_TOGGLE_PAUSE) {
    const nextStatus = settings.status === "paused" ? "active" : "paused";
    await saveSettings({ ...settings, status: nextStatus });
    await refreshActiveTabBadges();
    return;
  }
  if (menuItemId === MENU_TOGGLE_MODE) {
    const nextMode = settings.blurMode === "full" ? "region" : "full";
    await saveSettings({ ...settings, blurMode: nextMode });
    return;
  }
  if (menuItemId === MENU_TOGGLE_SITE) {
    const hostname = safeHostname(tabUrl);
    if (!hostname) return;
    const whitelist = toggleWhitelistHost(settings.whitelist, hostname);
    await saveSettings({ ...settings, whitelist });
    await updateActionBadge(tabId, tabUrl);
  }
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
    case "purgePartialCache": {
      return undefined;
    }
  }
}

export default defineBackground(() => {
  startOffscreen();

  browser.runtime.onInstalled.addListener(() => {
    registerContextMenus();
    trackTask("refreshActiveTabBadges", refreshActiveTabBadges);
    startOffscreen();
  });

  browser.runtime.onStartup.addListener(() => {
    registerContextMenus();
    trackTask("refreshActiveTabBadges", refreshActiveTabBadges);
    startOffscreen();
  });

  // Handle context menu actions for pausing, switching blur mode, or whitelisting the active site
  browser.contextMenus.onClicked.addListener((info, tab) => {
    trackTask("handleContextMenuClick", () =>
      handleContextMenuClick(info.menuItemId, tab?.id, tab?.url),
    );
  });

  browser.tabs.onActivated.addListener(({ tabId }) => {
    trackTask("updateActionBadge", () => updateActionBadge(tabId));
  });

  browser.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
    if (changeInfo.url || changeInfo.status === "loading") {
      trackTask("updateActionBadge", () =>
        updateActionBadge(tabId, changeInfo.url ?? tab.url),
      );
    }
  });

  browser.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "sync" || !Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
      return;
    }
    settingsGeneration += 1;
    cachedSettings = undefined;
    trackTask("purgePartialCache", () =>
      browser.runtime.sendMessage({
        target: "offscreen",
        payload: { type: "purgePartialCache" },
      }),
    );
    trackTask("refreshActiveTabBadges", refreshActiveTabBadges);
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

      return true; // Keep the MV3 message channel open until sendResponse runs
    },
  );
});
