// Background service worker managing offscreen lifecycle, per-tab badges, stats, and menus.

import { BADGE_COLORS, UI_TEXT } from "@/lib/config.ts";
import { DEFAULT_STATS, SETTINGS_STORAGE_KEY } from "@/lib/constants.ts";
import {
  isProtectionPaused,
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
  EngineStatus,
  GazeGuardSettings,
  GazeGuardStats,
  RuntimeMessage,
} from "@/lib/types.ts";
import { isHostnameWhitelisted, safeHostname } from "@/lib/url.ts";

// Keep constants together before runtime state and listeners
const OFFSCREEN_PATH = "/offscreen.html";
const MENU_TOGGLE_SITE = "gazeguard-toggle-site";
const MENU_TOGGLE_PAUSE = "gazeguard-toggle-pause";
const MENU_TOGGLE_MODE = "gazeguard-toggle-mode";
const MENU_REVEAL_MEDIA = "gazeguard-reveal-media";
const EWMA_WARM_THRESHOLD = 20;

let offscreenCreating: Promise<void> | undefined;
let offscreenReady: Promise<void> | undefined;
let offscreenEstablished = false;
let cachedStats: GazeGuardStats | undefined;
let cachedSettings: GazeGuardSettings | undefined;
let settingsGeneration = 0;
let statsFlushTimer: ReturnType<typeof setTimeout> | undefined;
let statsWriteQueue: Promise<void> = Promise.resolve();
let settingsWriteQueue: Promise<void> = Promise.resolve();
const tabBlurredCounts = new Map<number, number>();
let snoozeResumeTimer: ReturnType<typeof setTimeout> | undefined;

interface StatsDelta {
  scanned: number;
  blurred: number;
  cacheHits: number;
  uncachedCount: number;
  latencySumMs: number;
}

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
      // Offscreen script may still be parsing on early pings; warn only if delayed
      if (attempt >= 8) {
        console.warn("background: offscreen readiness ping delayed", error);
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
  throw new Error("Offscreen document failed readiness ping");
}

// Serialize offscreen creation and trust fast-path established state unless forceVerify is set
async function ensureOffscreenDocument(forceVerify = false): Promise<void> {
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
  settings?: GazeGuardSettings,
): Promise<T | undefined> {
  await ensureOffscreenDocument();
  try {
    const response = await browser.runtime.sendMessage<unknown, T | undefined>({
      target: "offscreen",
      payload,
      ...(settings ? { settings } : {}),
    });
    if (response !== undefined) return response;
  } catch (error: unknown) {
    // Only warn when a live offscreen document failed; skip normal Chrome idle eviction noise
    if (await hasOffscreenDocument()) {
      console.warn("background: offscreen message failed, recreating", error);
    }
  }
  offscreenReady = undefined;
  offscreenEstablished = false;
  await ensureOffscreenDocument(true);
  return browser.runtime.sendMessage<unknown, T | undefined>({
    target: "offscreen",
    payload,
    ...(settings ? { settings } : {}),
  });
}

// Start the offscreen document without leaving a rejected promise unobserved
function startOffscreen(): void {
  ensureOffscreenDocument().catch((error: unknown) => {
    console.error("GazeGuard offscreen startup failed", error);
  });
}

function flushStatsNow(): void {
  if (statsFlushTimer !== undefined) {
    clearTimeout(statsFlushTimer);
    statsFlushTimer = undefined;
  }
  const stats = cachedStats;
  if (stats) {
    trackTask("saveStats", () => saveStats(stats));
  }
}

function scheduleStatsFlush(): void {
  statsFlushTimer ??= setTimeout(flushStatsNow, 1500);
}

// Serialize settings updates so concurrent commands or menu clicks never clobber each other
function mutateSettings(
  updater: (current: GazeGuardSettings) => GazeGuardSettings,
): Promise<GazeGuardSettings> {
  const { promise, resolve, reject } =
    Promise.withResolvers<GazeGuardSettings>();
  settingsWriteQueue = settingsWriteQueue
    .then(async () => {
      const current = await getSettings();
      const next = await saveSettings(updater(current));
      cachedSettings = next;
      scheduleSnoozeResume(next);
      resolve(next);
    })
    .catch((error: unknown) => {
      reject(error);
    });
  return promise;
}

function scheduleSnoozeResume(settings: GazeGuardSettings): void {
  if (snoozeResumeTimer !== undefined) {
    clearTimeout(snoozeResumeTimer);
    snoozeResumeTimer = undefined;
  }
  const remaining = settings.snoozeUntilMs - Date.now();
  if (remaining <= 0) return;
  snoozeResumeTimer = setTimeout(
    () => {
      snoozeResumeTimer = undefined;
      trackTask("refreshActiveTabBadges", refreshActiveTabBadges);
    },
    Math.min(remaining + 200, 65 * 60 * 1000),
  );
}

// Merge batched offscreen stats using EWMA after warm-up so latency never freezes at integer values
function applyStatsDelta(delta: StatsDelta): void {
  if (!cachedStats || delta.scanned <= 0) return;
  const prevUncached = Math.max(0, cachedStats.scanned - cachedStats.cacheHits);
  const scanned = cachedStats.scanned + delta.scanned;
  const blurred = cachedStats.blurred + delta.blurred;
  const cacheHits = cachedStats.cacheHits + delta.cacheHits;
  let avgLatencyMs = cachedStats.avgLatencyMs;

  if (delta.uncachedCount > 0) {
    const sampleAvg = delta.latencySumMs / delta.uncachedCount;
    const nextUncached = prevUncached + delta.uncachedCount;
    avgLatencyMs =
      nextUncached > EWMA_WARM_THRESHOLD && avgLatencyMs > 0
        ? Math.round(avgLatencyMs * 0.85 + sampleAvg * 0.15)
        : Math.round(
            (avgLatencyMs * prevUncached + delta.latencySumMs) / nextUncached,
          );
  }

  cachedStats = { scanned, blurred, cacheHits, avgLatencyMs };
  scheduleStatsFlush();
}

// Serialize stat updates so concurrent deltas never lose increments
function recordStatsDelta(delta: StatsDelta): void {
  statsWriteQueue = statsWriteQueue
    .then(async () => {
      cachedStats ??= await loadStats();
      applyStatsDelta(delta);
    })
    .catch((error: unknown) => {
      console.error("GazeGuard stats update failed", error);
    });
}

// Fallback forwarder for callers routing single analysis via background
async function forwardAnalysis(
  request: AnalyzeMediaRequest,
): Promise<AnalyzeMediaResponse> {
  const settings = await getSettings();
  const response = await sendToOffscreen<AnalyzeMediaResponse>(
    request,
    settings,
  );
  if (response) return response;
  return {
    ok: false,
    decision: { shouldBlur: false, reason: "error", confidence: 0 },
    cached: false,
    latencyMs: 0,
    error: "No response from offscreen inference document",
  };
}

// Fallback forwarder for callers routing batch analysis via background
async function forwardBatchAnalysis(
  request: AnalyzeBatchRequest,
): Promise<AnalyzeBatchResponse> {
  const settings = await getSettings();
  const response = await sendToOffscreen<AnalyzeBatchResponse>(
    request,
    settings,
  );
  if (response) return response;
  return {
    ok: false,
    results: [],
    batchLatencyMs: 0,
    error: "No response from offscreen inference document",
  };
}

async function applyTabBadge(
  tabId: number | undefined,
  text: string,
  color: string,
): Promise<void> {
  const target = tabId === undefined ? {} : { tabId };
  try {
    await browser.action.setBadgeText({ ...target, text });
    await browser.action.setBadgeBackgroundColor({ ...target, color });
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    if (tabId !== undefined && /no tab/i.test(detail)) return;
    throw error;
  }
}

function formatActiveBadgeText(tabId: number | undefined): string {
  const blurredCount =
    tabId === undefined ? 0 : (tabBlurredCounts.get(tabId) ?? 0);
  if (blurredCount <= 0) return "ON";
  return blurredCount > 99 ? "99+" : String(blurredCount);
}

// Update the toolbar badge per tab to reflect pause, snooze, whitelist, or live blurred count
async function updateActionBadge(
  tabId?: number,
  knownUrl?: string,
): Promise<void> {
  const settings = await getSettings();
  if (isProtectionPaused(settings)) {
    await applyTabBadge(tabId, "OFF", BADGE_COLORS.paused);
    return;
  }
  let hostname = safeHostname(knownUrl);
  if (!hostname && tabId !== undefined) {
    try {
      const tab = await browser.tabs.get(tabId);
      hostname = safeHostname(tab.url);
    } catch {
      return;
    }
  }
  if (hostname && isHostnameWhitelisted(hostname, settings.whitelist)) {
    await applyTabBadge(tabId, "SKIP", BADGE_COLORS.whitelisted);
    return;
  }
  if (!hostname && tabId !== undefined) {
    await applyTabBadge(tabId, "", BADGE_COLORS.whitelisted);
    return;
  }
  await applyTabBadge(tabId, formatActiveBadgeText(tabId), BADGE_COLORS.active);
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

const WEB_DOCUMENT_PATTERNS = ["*://*/*"];

// Register HTTP(S)-only right-click menus for reveal, whitelist, blur mode, and pause controls
function registerContextMenus(): void {
  trackTask("registerContextMenus", () =>
    browser.contextMenus.removeAll().then(() => {
      browser.contextMenus.create({
        id: MENU_REVEAL_MEDIA,
        title: UI_TEXT.menuRevealMedia,
        contexts: ["image", "video", "page"],
        documentUrlPatterns: WEB_DOCUMENT_PATTERNS,
      });
      browser.contextMenus.create({
        id: MENU_TOGGLE_SITE,
        title: UI_TEXT.menuToggleSite,
        contexts: ["page", "image", "video"],
        documentUrlPatterns: WEB_DOCUMENT_PATTERNS,
      });
      browser.contextMenus.create({
        id: MENU_TOGGLE_MODE,
        title: UI_TEXT.menuToggleMode,
        contexts: ["page", "image", "video"],
        documentUrlPatterns: WEB_DOCUMENT_PATTERNS,
      });
      browser.contextMenus.create({
        id: MENU_TOGGLE_PAUSE,
        title: UI_TEXT.menuTogglePause,
        contexts: ["page", "image", "video"],
        documentUrlPatterns: WEB_DOCUMENT_PATTERNS,
      });
    }),
  );
}

async function toggleSiteWhitelist(
  tabId?: number,
  tabUrl?: string,
): Promise<void> {
  const hostname = safeHostname(tabUrl);
  if (!hostname) return;
  await mutateSettings((current) => ({
    ...current,
    whitelist: toggleWhitelistHost(current.whitelist, hostname),
  }));
  await updateActionBadge(tabId, tabUrl);
}

// Forward right-click media reveal requests to the specific frame where the user clicked
async function sendRevealToFrame(
  tabId: number | undefined,
  frameId: number | undefined,
): Promise<void> {
  if (tabId === undefined) return;
  const msg = { type: "toggleContextMedia" };
  try {
    if (frameId === undefined) {
      await browser.tabs.sendMessage(tabId, msg);
      return;
    }
    await browser.tabs.sendMessage(tabId, msg, { frameId });
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    if (/receiving end does not exist|no tab/i.test(detail)) return;
    throw error;
  }
}

// Apply context menu toggles for media reveal, pause state, blur mode, or current-site whitelist
async function handleContextMenuClick(input: {
  menuItemId: string | number;
  tabId?: number;
  tabUrl?: string;
  frameId?: number;
}): Promise<void> {
  if (input.menuItemId === MENU_REVEAL_MEDIA) {
    await sendRevealToFrame(input.tabId, input.frameId);
    return;
  }
  if (input.menuItemId === MENU_TOGGLE_PAUSE) {
    await mutateSettings((current) => ({
      ...current,
      status: isProtectionPaused(current) ? "active" : "paused",
      snoozeUntilMs: 0,
    }));
    await refreshActiveTabBadges();
    return;
  }
  if (input.menuItemId === MENU_TOGGLE_MODE) {
    await mutateSettings((current) => ({
      ...current,
      blurMode: current.blurMode === "full" ? "region" : "full",
    }));
    return;
  }
  if (input.menuItemId === MENU_TOGGLE_SITE) {
    await toggleSiteWhitelist(input.tabId, input.tabUrl);
  }
}

// Handle browser-level keyboard shortcuts declared in manifest commands
async function handleCommand(command: string): Promise<void> {
  if (command === "toggle-pause") {
    await mutateSettings((current) => ({
      ...current,
      status: isProtectionPaused(current) ? "active" : "paused",
      snoozeUntilMs: 0,
    }));
    await refreshActiveTabBadges();
    return;
  }
  if (command === "toggle-blur-mode") {
    await mutateSettings((current) => ({
      ...current,
      blurMode: current.blurMode === "full" ? "region" : "full",
    }));
    return;
  }
  if (command === "toggle-site") {
    const tabs = await browser.tabs.query({
      active: true,
      currentWindow: true,
    });
    await toggleSiteWhitelist(tabs[0]?.id, tabs[0]?.url);
  }
}

const HANDLED_MESSAGE_TYPES = new Set([
  "analyzeMedia",
  "analyzeBatch",
  "ensureOffscreen",
  "getEngineStatus",
  "retryWarmup",
  "reportBlurredCount",
  "recordStatsDelta",
  "getStats",
  "resetStats",
]);

// Query current offscreen engine status, defaulting to loading while warming up
async function fetchEngineStatus(): Promise<EngineStatus> {
  const status = await sendToOffscreen<EngineStatus>({
    type: "getEngineStatus",
  });
  return status ?? { status: "loading", backend: "wasm", cacheSize: 0 };
}

async function handleStatsReadOrReset(reset: boolean): Promise<GazeGuardStats> {
  await statsWriteQueue;
  if (reset) {
    cachedStats = { ...DEFAULT_STATS };
    await saveStats(cachedStats);
    return cachedStats;
  }
  cachedStats ??= await loadStats();
  return cachedStats;
}

// Route background lifecycle, warmup retry, stats, and fallback analysis IPC messages
async function handleMessage(message: RuntimeMessage): Promise<unknown> {
  if (message.type === "ensureOffscreen") {
    await ensureOffscreenDocument(true);
    return { ok: true };
  }
  if (message.type === "getEngineStatus") return fetchEngineStatus();
  if (message.type === "retryWarmup") {
    const status = await sendToOffscreen<EngineStatus>({ type: "retryWarmup" });
    return status ?? { status: "loading", backend: "wasm", cacheSize: 0 };
  }
  if (message.type === "recordStatsDelta") {
    recordStatsDelta(message);
    return { ok: true };
  }
  if (message.type === "analyzeMedia") return forwardAnalysis(message);
  if (message.type === "analyzeBatch") return forwardBatchAnalysis(message);
  if (message.type === "getStats") return handleStatsReadOrReset(false);
  if (message.type === "resetStats") return handleStatsReadOrReset(true);
  return undefined;
}

function handleReportBlurredCount(sender: unknown, count: unknown): void {
  const senderTabId = (sender as { tab?: { id?: number } } | undefined)?.tab
    ?.id;
  if (
    senderTabId === undefined ||
    typeof count !== "number" ||
    !Number.isFinite(count)
  ) {
    return;
  }
  const safeCount = Math.max(0, Math.round(count));
  if (tabBlurredCounts.get(senderTabId) === safeCount) return;
  tabBlurredCounts.set(senderTabId, safeCount);
  trackTask("updateActionBadge", () => updateActionBadge(senderTabId));
}

function isOffscreenEnvelope(message: unknown): boolean {
  return (
    typeof message === "object" &&
    Boolean(message) &&
    (message as { target?: unknown }).target === "offscreen"
  );
}

// Register service-worker lifecycle hooks, menus, badges, and runtime listeners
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

  // Handle context menu actions and global keyboard shortcuts
  browser.contextMenus.onClicked.addListener((info, tab) => {
    trackTask("handleContextMenuClick", () =>
      handleContextMenuClick({
        menuItemId: info.menuItemId,
        ...(tab?.id === undefined ? {} : { tabId: tab.id }),
        ...(tab?.url ? { tabUrl: tab.url } : {}),
        ...(info.frameId === undefined ? {} : { frameId: info.frameId }),
      }),
    );
  });

  browser.commands.onCommand.addListener((command) => {
    trackTask("handleCommand", () => handleCommand(command));
  });

  browser.tabs.onActivated.addListener(({ tabId }) => {
    trackTask("updateActionBadge", () => updateActionBadge(tabId));
  });

  browser.tabs.onRemoved.addListener((tabId) => {
    tabBlurredCounts.delete(tabId);
  });

  browser.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
    if (changeInfo.status === "loading") {
      tabBlurredCounts.delete(tabId);
    }
    if (changeInfo.url || changeInfo.status === "loading") {
      trackTask("updateActionBadge", () =>
        updateActionBadge(tabId, changeInfo.url ?? tab.url),
      );
    }
  });

  browser.runtime.onSuspend.addListener(flushStatsNow);

  browser.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "sync" || !Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
      return;
    }
    settingsGeneration += 1;
    cachedSettings = undefined;
    trackTask("refreshActiveTabBadges", async () => {
      scheduleSnoozeResume(await getSettings());
      await refreshActiveTabBadges();
    });
  });

  // Ignore direct content->offscreen envelopes synchronously; handle SW lifecycle/stats messages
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
      if (isOffscreenEnvelope(message)) {
        return false;
      }
      const payload = message as RuntimeMessage | undefined;
      if (
        !payload ||
        typeof payload.type !== "string" ||
        !HANDLED_MESSAGE_TYPES.has(payload.type)
      ) {
        return false;
      }

      if (payload.type === "reportBlurredCount") {
        handleReportBlurredCount(sender, payload.count);
        sendResponse({ ok: true });
        return false;
      }

      handleMessage(payload)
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
