// Viewport-prioritized content batch queue, direct offscreen IPC, coalescing, and page cache.

import { applyDecision, clearBlur } from "./blurController.ts";
import { evaluatePrediction } from "./classifier.ts";
import { MAX_BATCH_SIZE } from "./constants.ts";
import type { MediaElement } from "./domScanner.ts";
import { LruCache } from "./lruCache.ts";
import {
  type CachedPrediction,
  isCachedPredictionSufficient,
} from "./predictionStore.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "./types.ts";

const MAX_CONCURRENT_ANALYSES = 2;
const PAGE_RESPONSE_CACHE_LIMIT = 500;

export const scannedSignatures = new WeakMap<MediaElement, string>();
const pagePredictionCache = new LruCache<string, CachedPrediction>(
  PAGE_RESPONSE_CACHE_LIMIT,
);

export interface QueuedAnalysis {
  element: MediaElement;
  cacheKey: string;
  signature: string;
  generation: number;
  request: AnalyzeMediaRequest;
  isInViewport: () => boolean;
  isVisible: () => boolean;
}

const analysisQueue: QueuedAnalysis[] = [];
const coalescedWaiters = new Map<string, QueuedAnalysis[]>();
let activeAnalyses = 0;
let settingsGeneration = 0;
let flushTimer: ReturnType<typeof setTimeout> | undefined;
let siteActiveCheck: () => boolean = () => true;
let activeSettings: GazeGuardSettings | undefined;
let ensuringOffscreen: Promise<void> | undefined;

// Sync queue context with the active content script's settings and site status
export function setContentQueueContext(
  settings: GazeGuardSettings,
  isSiteActive: () => boolean,
): void {
  activeSettings = settings;
  siteActiveCheck = isSiteActive;
}

export function getQueueGeneration(): number {
  return settingsGeneration;
}

export function bumpQueueGeneration(): void {
  settingsGeneration += 1;
}

// Wake the offscreen document through background once when direct IPC finds it closed
async function ensureOffscreenAlive(): Promise<void> {
  ensuringOffscreen ??= (async () => {
    await browser.runtime.sendMessage({ type: "ensureOffscreen" });
  })().finally(() => {
    ensuringOffscreen = undefined;
  });
  await ensuringOffscreen;
}

// Send analysis envelopes directly to offscreen to skip the service-worker IPC hop
async function sendDirectToOffscreen<T>(
  payload: AnalyzeMediaRequest | AnalyzeBatchRequest,
): Promise<T | undefined> {
  const envelope = {
    target: "offscreen",
    payload,
    ...(activeSettings ? { settings: activeSettings } : {}),
  };
  try {
    const direct = await browser.runtime.sendMessage<unknown, T | undefined>(
      envelope,
    );
    if (direct !== undefined) return direct;
  } catch (error: unknown) {
    console.warn("contentQueue: direct offscreen IPC missed, waking", error);
  }
  await ensureOffscreenAlive();
  return browser.runtime.sendMessage<unknown, T | undefined>(envelope);
}

// Send a single live-video or immediate analysis payload directly to offscreen
export async function sendAnalyzeRequest(
  request: AnalyzeMediaRequest,
): Promise<AnalyzeMediaResponse> {
  const response = await sendDirectToOffscreen<AnalyzeMediaResponse>(request);
  if (response) return response;
  return {
    ok: false,
    decision: { shouldBlur: false, reason: "error", confidence: 0 },
    cached: false,
    latencyMs: 0,
    error: "No response from offscreen inference document",
  };
}

function isQueuedEntryCurrent(entry: QueuedAnalysis): boolean {
  return (
    entry.element.isConnected &&
    entry.generation === settingsGeneration &&
    scannedSignatures.get(entry.element) === entry.signature
  );
}

// Separate fast local dataUrl batches from slow remote-fetch batches within priority order
function takeMatchingBucket(ordered: QueuedAnalysis[]): QueuedAnalysis[] {
  const first = ordered.at(0);
  if (!first) return [];
  const wantsLocal = Boolean(first.request.dataUrl);
  const picked: QueuedAnalysis[] = [];
  const remaining: QueuedAnalysis[] = [];

  for (const item of ordered) {
    const isLocal = Boolean(item.request.dataUrl);
    if (picked.length < MAX_BATCH_SIZE && isLocal === wantsLocal) {
      picked.push(item);
    } else {
      remaining.push(item);
    }
  }
  analysisQueue.push(...remaining);
  return picked;
}

// Partition queued items into viewport, near-viewport, and deferred buckets while pruning stale nodes
function takeVisibleBatch(): QueuedAnalysis[] {
  const inView: QueuedAnalysis[] = [];
  const nearView: QueuedAnalysis[] = [];
  const deferred: QueuedAnalysis[] = [];

  for (const item of analysisQueue) {
    if (!isQueuedEntryCurrent(item)) {
      coalescedWaiters.delete(item.signature);
      continue;
    }
    if (item.isInViewport()) {
      inView.push(item);
    } else if (item.isVisible()) {
      nearView.push(item);
    } else {
      deferred.push(item);
    }
  }

  analysisQueue.length = 0;
  return takeMatchingBucket([...inView, ...nearView, ...deferred]);
}

function applyPredictionToTargets(
  targets: readonly QueuedAnalysis[],
  result: AnalyzeMediaResponse | undefined,
  active: boolean,
): void {
  for (const entry of targets) {
    if (!isQueuedEntryCurrent(entry)) continue;
    if (result?.ok) {
      if (active) applyDecision(entry.element, result.decision, result.raw);
      continue;
    }
    scannedSignatures.delete(entry.element);
    clearBlur(entry.element);
  }
}

// Store stage-bitmask predictions in page cache and fan out results to coalesced duplicate nodes
function applySingleBatchEntry(
  entry: QueuedAnalysis,
  result: AnalyzeMediaResponse | undefined,
  active: boolean,
): void {
  const waiters = coalescedWaiters.get(entry.signature) ?? [];
  coalescedWaiters.delete(entry.signature);

  if (result?.ok && result.raw) {
    pagePredictionCache.set(entry.cacheKey, {
      raw: result.raw,
      stagesRun: result.stagesRun ?? 0,
    });
  }
  applyPredictionToTargets([entry, ...waiters], result, active);
}

// Guard batch results against stale generations, paused/whitelisted state, and recycled SPA nodes
function applyBatchResults(
  batch: readonly QueuedAnalysis[],
  response: AnalyzeBatchResponse | undefined,
): void {
  if (!response?.ok) {
    console.warn(
      "[GazeGuard] Batch response not ok:",
      response?.error ?? "undefined",
    );
  }
  const active = siteActiveCheck();
  for (const [idx, entry] of batch.entries()) {
    const result = response?.ok ? response.results.at(idx) : undefined;
    applySingleBatchEntry(entry, result, active);
  }
}

async function processQueuedBatch(batch: QueuedAnalysis[]): Promise<void> {
  const priority = batch.some((entry) => entry.isInViewport())
    ? "viewport"
    : "near";
  try {
    const response = await sendDirectToOffscreen<AnalyzeBatchResponse>({
      type: "analyzeBatch",
      items: batch.map((entry) => entry.request),
      priority,
    });
    applyBatchResults(batch, response);
  } catch (error) {
    for (const entry of batch) {
      const waiters = coalescedWaiters.get(entry.signature) ?? [];
      coalescedWaiters.delete(entry.signature);
      applyPredictionToTargets([entry, ...waiters], undefined, false);
    }
    console.warn("[GazeGuard] Batch analysis failed:", error);
  }
}

function pumpAnalysisQueue(): void {
  if (flushTimer !== undefined) {
    clearTimeout(flushTimer);
    flushTimer = undefined;
  }

  // Pipeline up to MAX_CONCURRENT_ANALYSES batches of 4 simultaneously
  while (activeAnalyses < MAX_CONCURRENT_ANALYSES && analysisQueue.length > 0) {
    const batch = takeVisibleBatch();
    if (batch.length === 0) break;

    activeAnalyses += 1;
    processQueuedBatch(batch)
      .finally(() => {
        activeAnalyses -= 1;
        pumpAnalysisQueue();
      })
      .catch((error: unknown) => {
        console.warn("contentQueue: batch analysis failed", error);
      });
  }
}

// Coalesce identical in-flight signatures and pack unique items cleanly into 2x2 Spatial Atlases
export function enqueueElementAnalysis(item: QueuedAnalysis): void {
  const existing = coalescedWaiters.get(item.signature);
  if (existing) {
    existing.push(item);
    return;
  }
  coalescedWaiters.set(item.signature, []);
  analysisQueue.push(item);
  if (analysisQueue.length >= MAX_BATCH_SIZE) {
    queueMicrotask(pumpAnalysisQueue);
    return;
  }
  flushTimer ??= setTimeout(pumpAnalysisQueue, 12);
}

// Reuse stage-sufficient page-local predictions immediately without waking offscreen
export function tryApplyCachedPrediction(
  element: MediaElement,
  cacheKey: string,
  signature: string,
  settings: GazeGuardSettings,
): boolean {
  const cached = pagePredictionCache.get(cacheKey);
  if (!cached || !isCachedPredictionSufficient(cached, settings)) return false;
  scannedSignatures.set(element, signature);
  applyDecision(element, evaluatePrediction(cached.raw, settings), cached.raw);
  return true;
}
