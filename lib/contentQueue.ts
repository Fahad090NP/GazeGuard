// Viewport-prioritized content batch queue, bulk L1/L2 cache probe, direct IPC, and fallback retry.

import {
  applyDecision,
  clearBlur,
  markPendingBlur,
  resetElementBlurState,
} from "./blurController.ts";
import { evaluatePrediction } from "./classifier.ts";
import { MAX_BATCH_SIZE } from "./constants.ts";
import {
  captureBlobUrlAsync,
  captureImageFallbackDataUrl,
  getImageCacheKey,
  isResponsiveImageMutation,
  resolveMutatedImageSrc,
  type StaticPayload,
} from "./contentMedia.ts";
import { isSkippableUrl, type MediaElement } from "./domScanner.ts";
import { LruCache } from "./lruCache.ts";
import { buildMediaKey } from "./mediaProcessor.ts";
import {
  type CachedPrediction,
  isCachedPredictionSufficient,
  mergeCachedPrediction,
} from "./predictionStore.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
  LookupCacheBatchRequest,
  LookupCacheBatchResponse,
} from "./types.ts";
import {
  isVideoActivelyTracked,
  notifyVideoPosterFailed,
} from "./videoTracker.ts";

const MAX_CONCURRENT_ANALYSES = 2;
const PAGE_RESPONSE_CACHE_LIMIT = 500;
const MAX_CACHE_PROBE_KEYS = 64;

// Bounded in-memory caches and generation-scoped per-element scan tracking across the document
let scannedSignatures = new WeakMap<MediaElement, string>();
let retriedFetchFallback = new WeakSet<MediaElement>();
let errorRetries = new WeakMap<MediaElement, number>();
const pagePredictionCache = new LruCache<string, CachedPrediction>(
  PAGE_RESPONSE_CACHE_LIMIT,
);

export function getScannedSignature(element: MediaElement): string | undefined {
  return scannedSignatures.get(element);
}

export function setScannedSignature(
  element: MediaElement,
  signature: string,
): void {
  scannedSignatures.set(element, signature);
}

export function deleteScannedSignature(element: MediaElement): void {
  scannedSignatures.delete(element);
}

export function hasScannedSignature(element: MediaElement): boolean {
  return scannedSignatures.has(element);
}

export interface QueuedAnalysis {
  element: MediaElement;
  cacheKey: string;
  signature: string;
  generation: number;
  request: AnalyzeMediaRequest;
  isInViewport: () => boolean;
  isVisible: () => boolean;
}

const pendingCacheProbe: QueuedAnalysis[] = [];
const analysisQueue: QueuedAnalysis[] = [];
const coalescedWaiters = new Map<string, QueuedAnalysis[]>();
let activeAnalyses = 0;
let settingsGeneration = 0;
let flushTimer: ReturnType<typeof setTimeout> | undefined;
let probeScheduled = false;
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
  scannedSignatures = new WeakMap();
  retriedFetchFallback = new WeakSet();
  errorRetries = new WeakMap();
  pendingCacheProbe.length = 0;
  analysisQueue.length = 0;
  coalescedWaiters.clear();
}

// Strip UI-only lists and per-site profiles so IPC envelopes stay tiny during high-FPS bursts
function toInferenceSettings(settings: GazeGuardSettings): GazeGuardSettings {
  return settings.whitelist.length === 0 &&
    Object.keys(settings.siteProfiles).length === 0
    ? settings
    : { ...settings, whitelist: [], siteProfiles: {} };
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

async function tryDirectSend<T>(envelope: unknown): Promise<T | undefined> {
  try {
    return await browser.runtime.sendMessage<unknown, T | undefined>(envelope);
  } catch {
    return undefined;
  }
}

// Send envelopes directly to offscreen to skip the SW hop, waking silently if offscreen was idle
async function sendDirectToOffscreen<T>(
  payload: AnalyzeMediaRequest | AnalyzeBatchRequest | LookupCacheBatchRequest,
): Promise<T | undefined> {
  const envelope = {
    target: "offscreen",
    payload,
    ...(activeSettings && { settings: toInferenceSettings(activeSettings) }),
  };
  const direct = await tryDirectSend<T>(envelope);
  if (direct !== undefined) return direct;
  await ensureOffscreenAlive();
  return browser.runtime.sendMessage<unknown, T | undefined>(envelope);
}

// Send a single live-video or immediate analysis payload directly to offscreen
export async function sendAnalyzeRequest(
  request: AnalyzeMediaRequest,
): Promise<AnalyzeMediaResponse> {
  const response = await sendDirectToOffscreen<AnalyzeMediaResponse>(request);
  if (response) return response;
  console.warn(
    "contentQueue: offscreen analysis unavailable, failing closed protectively",
  );
  return {
    ok: false,
    decision: { shouldBlur: true, reason: "error", confidence: 0 },
    cached: false,
    latencyMs: 0,
    error: "No response from offscreen inference document",
  };
}

function waiterKey(
  entry: Pick<QueuedAnalysis, "generation" | "signature">,
): string {
  return `${String(entry.generation)}:${entry.signature}`;
}

function isQueuedEntryCurrent(entry: QueuedAnalysis): boolean {
  return entry.element instanceof HTMLVideoElement &&
    isVideoActivelyTracked(entry.element)
    ? false
    : entry.element.isConnected &&
        entry.generation === settingsGeneration &&
        scannedSignatures.get(entry.element) === entry.signature;
}

// Promote a surviving waiter if the original leader element detached or mutated before dispatch
function resolveCurrentLeader(
  item: QueuedAnalysis,
): QueuedAnalysis | undefined {
  if (isQueuedEntryCurrent(item)) return item;
  const key = waiterKey(item);
  const waiters = coalescedWaiters.get(key);
  coalescedWaiters.delete(key);
  if (!waiters || waiters.length === 0) return undefined;

  const surviving = waiters.filter((entry) => isQueuedEntryCurrent(entry));
  const promoted = surviving.at(0);
  if (!promoted) return undefined;
  coalescedWaiters.set(key, surviving.slice(1));
  return promoted;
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
    if (isLocal === wantsLocal && picked.length < MAX_BATCH_SIZE) {
      picked.push(item);
    } else {
      remaining.push(item);
    }
  }
  analysisQueue.push(...remaining);
  return picked;
}

// Partition queued items into viewport, near-viewport, and deferred buckets while promoting live waiters
function takeVisibleBatch(): QueuedAnalysis[] {
  const inView: QueuedAnalysis[] = [];
  const nearView: QueuedAnalysis[] = [];
  const deferred: QueuedAnalysis[] = [];

  for (const item of analysisQueue) {
    const current = resolveCurrentLeader(item);
    if (!current) continue;
    if (current.isInViewport()) {
      inView.push(current);
    } else if (current.isVisible()) {
      nearView.push(current);
    } else {
      deferred.push(current);
    }
  }

  analysisQueue.length = 0;
  return takeMatchingBucket([...inView, ...nearView, ...deferred]);
}

function resolveEffectiveDecision(
  result: AnalyzeMediaResponse | undefined,
): AnalyzeMediaResponse["decision"] | undefined {
  if (!result?.ok) return undefined;
  if (activeSettings && result.raw) {
    return evaluatePrediction(result.raw, activeSettings);
  }
  return result.decision;
}

// Allow at most 1 retry per element on transient errors so scrolling never loops forever

function markRetryAndClear(element: MediaElement): void {
  const attempts = errorRetries.get(element) ?? 0;
  if (attempts < 1) {
    errorRetries.set(element, attempts + 1);
    scannedSignatures.delete(element);
  }
  clearBlur(element);
}

// Keep a video protected until live frame sampling resolves a failed poster fetch
function handleVideoPosterFailure(video: HTMLVideoElement): void {
  notifyVideoPosterFailed(video);
  const attempts = errorRetries.get(video) ?? 0;
  if (attempts < 1) {
    errorRetries.set(video, attempts + 1);
    scannedSignatures.delete(video);
  }
  if (activeSettings?.blurVideos) {
    applyDecision(video, {
      shouldBlur: true,
      reason: "error",
      confidence: 0,
    });
  }
}

function settleTargetElement(
  entry: QueuedAnalysis,
  result: AnalyzeMediaResponse | undefined,
  decision: AnalyzeMediaResponse["decision"] | undefined,
  keepTimeoutBlur: boolean,
): void {
  if (!isQueuedEntryCurrent(entry)) return;
  if (decision && result) {
    applyDecision(entry.element, decision, result.raw, result.stagesRun);
    return;
  }
  if (keepTimeoutBlur && result) {
    applyDecision(entry.element, result.decision);
    return;
  }
  if (entry.element instanceof HTMLVideoElement) {
    handleVideoPosterFailure(entry.element);
    return;
  }
  markRetryAndClear(entry.element);
}

function applyPredictionToTargets(
  targets: readonly QueuedAnalysis[],
  result: AnalyzeMediaResponse | undefined,
  active: boolean,
): void {
  const decision = active ? resolveEffectiveDecision(result) : undefined;
  const keepTimeoutBlur = active && Boolean(result?.decision.shouldBlur);
  for (const entry of targets) {
    settleTargetElement(entry, result, decision, keepTimeoutBlur);
  }
}

function scheduleAnalysisQueue(item: QueuedAnalysis): void {
  analysisQueue.push(item);
  if (analysisQueue.length >= MAX_BATCH_SIZE) {
    queueMicrotask(pumpAnalysisQueue);
    return;
  }
  flushTimer ??= setTimeout(pumpAnalysisQueue, 12);
}

// Retry once with same-origin canvas pixel capture strictly on remote fetch/decode failures
function tryFallbackCaptureRetry(
  entry: QueuedAnalysis,
  waiters: QueuedAnalysis[],
  error: string | undefined,
): boolean {
  if (
    !error ||
    !/decode|fetch|http|network|cors/i.test(error) ||
    !isQueuedEntryCurrent(entry) ||
    !(entry.element instanceof HTMLImageElement) ||
    entry.request.dataUrl ||
    retriedFetchFallback.has(entry.element)
  ) {
    return false;
  }
  retriedFetchFallback.add(entry.element);
  const dataUrl = captureImageFallbackDataUrl(entry.element);
  if (!dataUrl) return false;

  const key = waiterKey(entry);
  coalescedWaiters.set(key, waiters);
  scheduleAnalysisQueue({
    ...entry,
    request: { ...entry.request, dataUrl },
  });
  return true;
}

// Store stage-bitmask predictions in page cache and fan out results to coalesced duplicate nodes
function applySingleBatchEntry(
  entry: QueuedAnalysis,
  result: AnalyzeMediaResponse | undefined,
  active: boolean,
): void {
  const key = waiterKey(entry);
  const waiters = coalescedWaiters.get(key) ?? [];
  coalescedWaiters.delete(key);

  if (result?.ok && result.raw) {
    const incoming = { raw: result.raw, stagesRun: result.stagesRun ?? 0 };
    pagePredictionCache.set(
      entry.cacheKey,
      mergeCachedPrediction(pagePredictionCache.get(entry.cacheKey), incoming),
    );
    applyPredictionToTargets([entry, ...waiters], result, active);
    return;
  }
  if (active && tryFallbackCaptureRetry(entry, waiters, result?.error)) {
    return;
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
    const result = response?.results.at(idx);
    applySingleBatchEntry(entry, result, active);
  }
}

function recordBatchRetry(element: MediaElement): void {
  const attempts = errorRetries.get(element) ?? 0;
  if (attempts >= 1) return;
  errorRetries.set(element, attempts + 1);
  scannedSignatures.delete(element);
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

    // Keep existing blur on transient IPC failures while allowing a single retry
  } catch (error: unknown) {
    for (const entry of batch) {
      const key = waiterKey(entry);
      const waiters = coalescedWaiters.get(key) ?? [];
      coalescedWaiters.delete(key);
      for (const target of [entry, ...waiters]) {
        recordBatchRetry(target.element);
      }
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

// Apply L1/L2 bulk cache hits immediately on frame 1 and forward only uncached misses to ONNX
function settleProbeBatch(
  batch: readonly QueuedAnalysis[],
  hits: Record<string, CachedPrediction>,
): void {
  const active = siteActiveCheck();
  for (const entry of batch) {
    const current = resolveCurrentLeader(entry);
    if (!current) continue;
    const hit = Object.hasOwn(hits, current.request.key)
      ? (Reflect.get(hits, current.request.key) as CachedPrediction | undefined)
      : undefined;
    if (hit && activeSettings) {
      applySingleBatchEntry(
        current,
        {
          ok: true,
          decision: evaluatePrediction(hit.raw, activeSettings),
          raw: hit.raw,
          stagesRun: hit.stagesRun,
          cached: true,
          latencyMs: 0,
        },
        active,
      );
      continue;
    }
    scheduleAnalysisQueue({
      ...current,
      request: { ...current.request, cacheProbed: true },
    });
  }
}

// Populate the page cache from offscreen's persistent L1/L2 entries for video pre-detection
export async function probeCachedKeys(keys: readonly string[]): Promise<void> {
  if (keys.length === 0) return;
  const response = await sendDirectToOffscreen<LookupCacheBatchResponse>({
    type: "lookupCacheBatch",
    keys: [...keys],
  });
  if (!response?.ok) return;
  for (const [key, cached] of Object.entries(response.hits)) {
    const merged = mergeCachedPrediction(pagePredictionCache.get(key), cached);
    pagePredictionCache.set(key, merged);
  }
}

// Probe offscreen's L1/L2 persistent cache in bulk so reloads never re-run ML or wait on warmup
async function runCacheProbeBatch(batch: QueuedAnalysis[]): Promise<void> {
  const keys = batch.map((entry) => entry.request.key);
  try {
    const response = await sendDirectToOffscreen<LookupCacheBatchResponse>({
      type: "lookupCacheBatch",
      keys,
    });
    settleProbeBatch(batch, response?.ok ? response.hits : {});
  } catch (error: unknown) {
    console.warn("contentQueue: bulk cache probe failed", error);
    settleProbeBatch(batch, {});
  }
}

function flushCacheProbe(): void {
  probeScheduled = false;
  while (pendingCacheProbe.length > 0) {
    const slice = pendingCacheProbe.splice(0, MAX_CACHE_PROBE_KEYS);
    const current = slice
      .map((entry) => resolveCurrentLeader(entry))
      .filter((entry): entry is QueuedAnalysis => entry !== undefined);
    if (current.length === 0) continue;
    runCacheProbeBatch(current).catch((error: unknown) => {
      console.warn("contentQueue: cache probe dispatch failed", error);
    });
  }
}

// Coalesce identical signatures per generation, probe offscreen cache in bulk, then queue misses
export function enqueueElementAnalysis(item: QueuedAnalysis): void {
  const key = waiterKey(item); // Generation-scoped deduplication key
  const existing = coalescedWaiters.get(key);
  if (existing) {
    existing.push(item);
    return;
  }
  coalescedWaiters.set(key, []);

  if (
    item.request.mediaKind === "video" ||
    item.request.key.startsWith("canvas:")
  ) {
    scheduleAnalysisQueue(item);
    return;
  }
  pendingCacheProbe.push(item);
  if (probeScheduled) {
    return;
  }

  probeScheduled = true;
  queueMicrotask(flushCacheProbe);
}

export interface VisibilityProbes {
  isInViewport: () => boolean;
  isVisible: () => boolean;
}

function enqueueStaticPayload(input: {
  element: MediaElement;
  payload: StaticPayload;
  signature: string;
  probes: VisibilityProbes;
  dataUrl?: string;
}): void {
  const resolvedDataUrl = input.dataUrl ?? input.payload.dataUrl;
  enqueueElementAnalysis({
    element: input.element,
    cacheKey: input.payload.keySrc,
    signature: input.signature,
    generation: settingsGeneration,
    isInViewport: input.probes.isInViewport,
    isVisible: input.probes.isVisible,
    request: {
      type: "analyzeMedia",
      key: buildMediaKey(input.payload.keySrc, input.element),
      mediaKind: input.payload.mediaKind,
      src: input.payload.src,
      ...(resolvedDataUrl && { dataUrl: resolvedDataUrl }),
    },
  });
}

// Capture page-origin blob: backgrounds/posters in content script before queueing to offscreen
export function queueStaticWithBlobSupport(input: {
  element: MediaElement;
  payload: StaticPayload;
  signature: string;
  probes: VisibilityProbes;
}): void {
  const needsBlobCapture =
    input.payload.src.startsWith("blob:") && !input.payload.dataUrl;
  if (!needsBlobCapture) {
    enqueueStaticPayload(input);
    return;
  }

  const startGen = settingsGeneration;
  captureBlobUrlAsync(input.payload.src)
    .then((dataUrl) => {
      if (
        startGen !== settingsGeneration ||
        !input.element.isConnected ||
        scannedSignatures.get(input.element) !== input.signature
      ) {
        return;
      }
      enqueueStaticPayload({ ...input, ...(dataUrl && { dataUrl }) });
    })
    .catch((error: unknown) => {
      console.warn("contentQueue: blob media capture failed", error);
      enqueueStaticPayload(input);
    });
}

export function getCachedPagePrediction(
  cacheKey: string,
): CachedPrediction | undefined {
  return pagePredictionCache.get(cacheKey);
}

// Reuse a cached image prediction before extracting a new static payload
export function tryApplyCachedImage(
  element: MediaElement,
  settings: GazeGuardSettings,
): boolean {
  if (!(element instanceof HTMLImageElement)) return false;
  const src = element.currentSrc || element.src;
  if (!src || isSkippableUrl(src)) return false;
  const cacheKey = getImageCacheKey(src);
  return tryApplyCachedPrediction(
    element,
    cacheKey,
    `image:${cacheKey}`,
    settings,
  );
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
  applyDecision(
    element,
    evaluatePrediction(cached.raw, settings),
    cached.raw,
    cached.stagesRun,
  );
  return true;
}

function isImageSrcRemoval(
  target: HTMLImageElement,
  attributeName: MutationRecord["attributeName"],
): boolean {
  return (
    attributeName === "src" && !target.getAttribute("src") && !target.srcset
  );
}

function resetAndArmMutatedImage(
  target: HTMLImageElement,
  settings: GazeGuardSettings,
  active: boolean,
): void {
  scannedSignatures.delete(target);
  if (!active || !settings.blurImages) return;
  resetElementBlurState(target);
  markPendingBlur(target, settings);
}

// Clear stale signatures and arm pending blur when an image's src/srcset mutates
export function invalidateMutatedImage(
  target: HTMLImageElement,
  attributeName: MutationRecord["attributeName"],
  settings: GazeGuardSettings,
  active: boolean,
): boolean {
  if (
    isResponsiveImageMutation(target, attributeName) ||
    isImageSrcRemoval(target, attributeName)
  ) {
    resetAndArmMutatedImage(target, settings, active);
    return true;
  }
  const nextSrc = resolveMutatedImageSrc(target);
  if (!nextSrc || isSkippableUrl(nextSrc)) return false;
  const cacheKey = getImageCacheKey(nextSrc);
  const nextSig = `image:${cacheKey}`;
  if (scannedSignatures.get(target) === nextSig) return false;
  scannedSignatures.delete(target);
  if (
    active &&
    settings.blurImages &&
    !tryApplyCachedPrediction(target, cacheKey, nextSig, settings)
  ) {
    resetElementBlurState(target);
    markPendingBlur(target, settings);
  }

  // Return false when no attribute required an immediate rescan
  return false;
}
