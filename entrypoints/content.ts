// Content script orchestrating viewport-prioritized media scanning, Shadow DOM, and blurring.

import {
  applyDecision,
  clearBlur,
  findBlurredTarget,
  injectPreloadBlurCss,
  markElementChecked,
  markPendingBlur,
  reevaluateTrackedElements,
  registerShadowRoot,
  resetElementBlurState,
  syncBlurStyles,
  syncOnDomRemoval,
  toggleManualReveal,
} from "@/lib/blurController.ts";
import { MAX_BATCH_SIZE, SETTINGS_STORAGE_KEY } from "@/lib/constants.ts";
import {
  extractStaticPayload,
  getElementSize,
  getImageCacheKey,
  isGazeGuardOverlayNode,
  requiresVisibleRescan,
} from "@/lib/contentMedia.ts";
import {
  collectMediaElements,
  collectShadowRoots,
  isDecorativeUiElement,
  isEligibleDimensions,
  isSkippableUrl,
  resolveSiteHostnames,
} from "@/lib/domScanner.ts";
import { LruCache } from "@/lib/lruCache.ts";
import { buildMediaKey } from "@/lib/mediaProcessor.ts";
import { loadSettings, saveSettings } from "@/lib/storage.ts"; // Shared IPC contracts and video tracker hooks
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "@/lib/types.ts";
import { isHostnameWhitelisted } from "@/lib/url.ts";
import {
  isVideoActivelyTracked,
  resetVideoForRescan,
  trackVideoElement,
} from "@/lib/videoTracker.ts";

// Track scanned signatures, queue generation, and bounded per-page response cache
const scannedSignatures = new WeakMap<HTMLElement, string>();
const MAX_CONCURRENT_ANALYSES = 2;
const PAGE_RESPONSE_CACHE_LIMIT = 500;
const VISIBLE_PRUNE_THRESHOLD = 250;
const pageResponseCache = new LruCache<string, AnalyzeMediaResponse>(
  PAGE_RESPONSE_CACHE_LIMIT,
);

interface QueuedAnalysis {
  element: HTMLElement;
  signature: string;
  generation: number;
  request: AnalyzeMediaRequest;
  isInViewport: () => boolean;
  isVisible: () => boolean;
}

const analysisQueue: QueuedAnalysis[] = [];
let activeAnalyses = 0;
let settingsGeneration = 0;
let flushTimer: ReturnType<typeof setTimeout> | undefined;
let siteActiveCheck: () => boolean = () => true;
let activeSettings: GazeGuardSettings | undefined;
let ensuringOffscreen: Promise<void> | undefined;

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
    console.warn("content: direct offscreen IPC missed, ensuring alive", error);
  }
  await ensureOffscreenAlive();
  return browser.runtime.sendMessage<unknown, T | undefined>(envelope);
}

function isQueuedEntryCurrent(entry: QueuedAnalysis): boolean {
  return (
    entry.element.isConnected &&
    entry.generation === settingsGeneration &&
    scannedSignatures.get(entry.element) === entry.signature
  );
}

// Partition queued items into viewport, 2500px pre-scan, and deferred buckets while pruning stale nodes
function takeVisibleBatch(): QueuedAnalysis[] {
  const inView: QueuedAnalysis[] = [];
  const nearView: QueuedAnalysis[] = [];
  const deferred: QueuedAnalysis[] = [];

  for (const item of analysisQueue) {
    if (!isQueuedEntryCurrent(item)) continue;
    if (item.isInViewport()) {
      inView.push(item);
    } else if (item.isVisible()) {
      nearView.push(item);
    } else {
      deferred.push(item);
    }
  }

  const ordered = [...inView, ...nearView, ...deferred];
  analysisQueue.length = 0;
  if (ordered.length > MAX_BATCH_SIZE) {
    analysisQueue.push(...ordered.slice(MAX_BATCH_SIZE));
  }
  return ordered.slice(0, MAX_BATCH_SIZE);
}

function applySingleBatchEntry(
  entry: QueuedAnalysis,
  result: AnalyzeMediaResponse | undefined,
  active: boolean,
): void {
  if (!isQueuedEntryCurrent(entry)) return;
  if (result?.ok) {
    pageResponseCache.set(entry.signature, result);
    if (active) applyDecision(entry.element, result.decision, result.raw);
    return;
  }
  scannedSignatures.delete(entry.element);
  clearBlur(entry.element);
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
      if (scannedSignatures.get(entry.element) === entry.signature) {
        scannedSignatures.delete(entry.element);
        clearBlur(entry.element);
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
        console.warn("content: batch analysis failed", error);
      });
  }
}

// Coalesce burst arrivals over 12ms so images pack cleanly into 640x640 2x2 atlases
function enqueueElementAnalysis(item: QueuedAnalysis): void {
  analysisQueue.push(item);
  if (analysisQueue.length >= MAX_BATCH_SIZE) {
    queueMicrotask(pumpAnalysisQueue);
    return;
  }
  flushTimer ??= setTimeout(pumpAnalysisQueue, 12);
}

async function sendAnalyzeRequest(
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

function tryApplyCachedImage(element: HTMLElement): boolean {
  if (!(element instanceof HTMLImageElement)) return false;
  const src = element.currentSrc || element.src;
  if (!src || isSkippableUrl(src)) return false;
  const quickSig = `image:${getImageCacheKey(src)}`;
  const cached = pageResponseCache.get(quickSig);
  if (!cached) return false;
  scannedSignatures.set(element, quickSig);
  applyDecision(element, cached.decision, cached.raw);
  return true;
}

interface VisibilityProbes {
  isInViewport: () => boolean;
  isVisible: () => boolean;
}

// Keep empty-src lazy images unchecked while clearing non-raster inline backgrounds immediately
function handleMissingStaticPayload(element: HTMLElement): void {
  if (element instanceof HTMLImageElement) {
    const src = element.currentSrc || element.src;
    if (src && element.complete) markElementChecked(element);
    return;
  }
  if (element.style.backgroundImage) {
    markElementChecked(element);
  }
}

function analyzeStaticElement(
  element: HTMLElement,
  settings: GazeGuardSettings,
  probes: VisibilityProbes,
  cachedRect?: DOMRectReadOnly,
): void {
  const { width, height } = getElementSize(element, cachedRect);
  if (
    !isEligibleDimensions(width, height, settings.minMediaSizePx) ||
    isDecorativeUiElement(element, width, height)
  ) {
    markElementChecked(element);
    return;
  }
  if (tryApplyCachedImage(element)) return;

  const payload = extractStaticPayload(element, settings);
  if (!payload) {
    handleMissingStaticPayload(element);
    return;
  }

  // Cache element signature so repeated layout passes skip duplicate IPC
  const signature = `${payload.mediaKind}:${payload.keySrc}`;
  if (scannedSignatures.get(element) === signature) return;
  scannedSignatures.set(element, signature);

  const cached = pageResponseCache.get(signature);
  if (cached) {
    applyDecision(element, cached.decision, cached.raw);
    return;
  }

  markPendingBlur(element, settings);

  enqueueElementAnalysis({
    element,
    signature,
    generation: settingsGeneration,
    isInViewport: probes.isInViewport,
    isVisible: probes.isVisible,
    request: {
      type: "analyzeMedia",
      key: buildMediaKey(payload.keySrc, element),
      mediaKind: payload.mediaKind,
      src: payload.src,
      ...(payload.dataUrl ? { dataUrl: payload.dataUrl } : {}),
    },
  });
}

const MUTATION_OPTIONS: MutationObserverInit = {
  childList: true,
  subtree: true,
  attributes: true,
  attributeFilter: ["src", "srcset", "poster", "style"],
};

// Re-arm pending blur immediately when an SPA recycles an img node, avoiding lagging currentSrc
function invalidateMutatedImage(
  target: HTMLImageElement,
  settings: GazeGuardSettings,
  active: boolean,
): void {
  const nextSrc = target.srcset
    ? target.currentSrc || target.src
    : target.src || target.currentSrc;
  if (!nextSrc || isSkippableUrl(nextSrc)) return;
  const nextSig = `image:${getImageCacheKey(nextSrc)}`;
  if (scannedSignatures.get(target) === nextSig) return;

  scannedSignatures.delete(target);
  if (active && settings.blurImages && !tryApplyCachedImage(target)) {
    resetElementBlurState(target);
    markPendingBlur(target, settings);
  }
}

function resolveMediaMutationTarget(
  rawTarget: HTMLElement,
): HTMLImageElement | HTMLVideoElement | undefined {
  const candidate =
    rawTarget instanceof HTMLSourceElement
      ? rawTarget.parentElement?.querySelector("img, video")
      : rawTarget;
  if (
    candidate instanceof HTMLImageElement ||
    candidate instanceof HTMLVideoElement
  ) {
    return candidate;
  }
  return undefined;
}

function getAncestorOriginList(): string[] {
  try {
    return [...globalThis.location.ancestorOrigins];
  } catch {
    return [];
  }
}

export default defineContentScript({
  matches: ["<all_urls>"],
  runAt: "document_start",
  allFrames: true,
  async main() {
    // Blur unverified media from frame 0 at document_start before settings/DOM settle
    injectPreloadBlurCss();

    let settings = await loadSettings();
    const siteHostnames = resolveSiteHostnames(
      globalThis.location.hostname,
      document.referrer,
      getAncestorOriginList(),
    );
    const isWhitelistedSite = (list: readonly string[]): boolean =>
      siteHostnames.some((host) => isHostnameWhitelisted(host, list));

    let siteWhitelisted = isWhitelistedSite(settings.whitelist);
    const isSiteActive = (): boolean =>
      settings.status === "active" && !siteWhitelisted;
    siteActiveCheck = isSiteActive;
    activeSettings = settings;

    syncBlurStyles(settings, isSiteActive());

    const visibleElements = new Set<HTMLElement>();
    const inViewportElements = new WeakSet<HTMLElement>();
    const observedElements = new WeakSet<HTMLElement>();
    const observedShadows = new WeakSet<ShadowRoot>();
    let visibleAddsSincePrune = 0;

    // Periodically drop detached elements from visibleElements so SPAs never leak memory
    const pruneDisconnectedVisible = (): void => {
      visibleAddsSincePrune += 1;
      if (
        visibleElements.size < VISIBLE_PRUNE_THRESHOLD ||
        visibleAddsSincePrune < 64
      ) {
        return;
      }
      visibleAddsSincePrune = 0;
      for (const el of visibleElements) {
        if (!el.isConnected) visibleElements.delete(el);
      }
    };

    const makeProbes = (element: HTMLElement): VisibilityProbes => ({
      isInViewport: () => inViewportElements.has(element),
      isVisible: () => visibleElements.has(element),
    });

    const handleVideoElement = (
      video: HTMLVideoElement,
      visible: boolean,
      cachedRect?: DOMRectReadOnly,
    ): void => {
      if (settings.blurVideos) {
        trackVideoElement({
          video,
          visible: visible && inViewportElements.has(video),
          getSettings: () => settings,
          isSiteActive,
          analyze: sendAnalyzeRequest,
          onTaintedPoster: (taintedVideo) => {
            if (
              settings.blurImages &&
              taintedVideo.poster &&
              !isSkippableUrl(taintedVideo.poster)
            ) {
              scannedSignatures.delete(taintedVideo);
              analyzeStaticElement(
                taintedVideo,
                settings,
                makeProbes(taintedVideo),
              );
            }
          },
        });
      }
      if (!visible || !settings.blurImages || isVideoActivelyTracked(video)) {
        return;
      }
      if (video.poster && !isSkippableUrl(video.poster)) {
        analyzeStaticElement(video, settings, makeProbes(video), cachedRect);
      }
    };

    const processElement = (
      element: HTMLElement,
      visible: boolean,
      cachedRect?: DOMRectReadOnly,
    ): void => {
      if (!isSiteActive()) return;
      if (element instanceof HTMLVideoElement) {
        handleVideoElement(element, visible, cachedRect);
        return;
      }
      if (!visible || !settings.blurImages) return;

      // Background-only candidates skip style work entirely when disabled
      const isDirectMedia =
        element instanceof HTMLImageElement ||
        element instanceof HTMLCanvasElement;
      if (!isDirectMedia && !settings.blurBackgrounds) return;
      analyzeStaticElement(element, settings, makeProbes(element), cachedRect);
    };

    const viewportObserver = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!(entry.target instanceof HTMLElement)) continue;
        if (entry.isIntersecting) {
          inViewportElements.add(entry.target);
        } else {
          inViewportElements.delete(entry.target);
        }
        if (entry.target instanceof HTMLVideoElement && isSiteActive()) {
          handleVideoElement(
            entry.target,
            entry.isIntersecting,
            entry.boundingClientRect,
          );
        }
      }
    });

    // Prioritize elements inside or near the viewport before off-screen media
    const intersectionObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!(entry.target instanceof HTMLElement)) continue;
          if (entry.isIntersecting) {
            visibleElements.add(entry.target);
            pruneDisconnectedVisible();
          } else {
            visibleElements.delete(entry.target);
          }
          processElement(
            entry.target,
            entry.isIntersecting,
            entry.boundingClientRect,
          );
        }
      },
      { rootMargin: "2500px" },
    );

    // Register load and error listeners so broken images clear preload blur immediately
    const observeElement = (element: HTMLElement): void => {
      if (observedElements.has(element) || isGazeGuardOverlayNode(element)) {
        return;
      }
      observedElements.add(element);
      viewportObserver.observe(element);
      intersectionObserver.observe(element);
      if (element instanceof HTMLImageElement) {
        element.addEventListener("load", () => {
          if (
            visibleElements.has(element) &&
            isSiteActive() &&
            settings.blurImages
          ) {
            analyzeStaticElement(element, settings, makeProbes(element));
          }
        });
        element.addEventListener("error", () => {
          markElementChecked(element);
        });
      }
    };

    const observeNode = (root: ParentNode): void => {
      for (const element of collectMediaElements(root)) {
        observeElement(element);
      }
      for (const shadow of collectShadowRoots(root)) {
        if (observedShadows.has(shadow)) continue;
        observedShadows.add(shadow);
        registerShadowRoot(shadow);
        mutationObserver.observe(shadow, MUTATION_OPTIONS);
      }
    };

    const handleStyleMutation = (target: HTMLElement): void => {
      if (!target.style.backgroundImage && !scannedSignatures.has(target)) {
        return;
      }
      if (!observedElements.has(target)) observeElement(target);
      if (visibleElements.has(target) && isSiteActive()) {
        processElement(target, true);
      }
    };

    // Gate style and attribute mutations tightly so unrelated 60fps animations never thrash layout
    const handleAttributeMutation = (
      rawTarget: HTMLElement,
      attributeName: string | null,
    ): void => {
      if (isGazeGuardOverlayNode(rawTarget)) return;
      if (attributeName === "style") {
        handleStyleMutation(rawTarget);
        return;
      }
      const target = resolveMediaMutationTarget(rawTarget);
      if (!target) return;
      if (!observedElements.has(target)) observeElement(target);
      if (target instanceof HTMLImageElement) {
        invalidateMutatedImage(target, settings, isSiteActive());
        if (!target.complete) return;
      }
      if (visibleElements.has(target) && isSiteActive()) {
        processElement(target, true);
      }
    };

    // Observe added/removed nodes and attribute updates across the page and open Shadow DOMs
    const mutationObserver = new MutationObserver((mutations) => {
      let sawRemoval = false;
      for (const mutation of mutations) {
        if (
          mutation.type === "attributes" &&
          mutation.target instanceof HTMLElement
        ) {
          handleAttributeMutation(mutation.target, mutation.attributeName);
          continue;
        }
        if (mutation.removedNodes.length > 0) sawRemoval = true;
        for (const node of mutation.addedNodes) {
          if (node instanceof HTMLElement && !isGazeGuardOverlayNode(node)) {
            observeNode(node);
          }
        }
      }
      if (sawRemoval) syncOnDomRemoval();
    });

    const rescanVisibleElements = (): void => {
      observeNode(document.documentElement);
      for (const element of visibleElements) {
        if (!element.isConnected) {
          visibleElements.delete(element);
          continue;
        }
        scannedSignatures.delete(element);
        if (element instanceof HTMLVideoElement) {
          resetVideoForRescan(element);
        }
        processElement(element, true);
      }
    };

    // Start observing immediately at document_start as HTML streams in
    observeNode(document.documentElement);
    mutationObserver.observe(document.documentElement, MUTATION_OPTIONS);

    // Alt+Click toggles manual reveal even inside Shadow DOM or nested card children
    document.addEventListener(
      "click",
      (event) => {
        if (!event.altKey) return;
        const target = findBlurredTarget(event);
        if (target && toggleManualReveal(target)) {
          event.preventDefault();
          event.stopPropagation();
        }
      },
      { capture: true },
    );

    document.addEventListener("keydown", (event) => {
      if (event.altKey && event.key.toLowerCase() === "g") {
        const nextStatus = settings.status === "paused" ? "active" : "paused";
        saveSettings({ ...settings, status: nextStatus }).catch(
          (error: unknown) => {
            console.warn("content: saveSettings failed", error);
          },
        );
      }
    });

    // Coalesce slider drags, bump generation to reject stale flights, and rescan when required
    let settingsReloadTimer: ReturnType<typeof setTimeout> | undefined;
    browser.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== "sync" || !Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
        return;
      }
      settingsGeneration += 1;
      pageResponseCache.clear();
      if (settingsReloadTimer !== undefined) return;
      settingsReloadTimer = setTimeout(() => {
        settingsReloadTimer = undefined;
        loadSettings()
          .then((next) => {
            const prev = settings;
            const wasActive = isSiteActive();
            settings = next;
            activeSettings = next;
            siteWhitelisted = isWhitelistedSite(next.whitelist);
            const nowActive = isSiteActive();
            reevaluateTrackedElements(settings, nowActive);

            // Trigger a visible rescan whenever newly enabled stages or thresholds invalidate cached results
            if (requiresVisibleRescan(prev, next, wasActive, nowActive)) {
              rescanVisibleElements();
            }
          })
          .catch((error: unknown) => {
            console.warn("content: loadSettings failed", error);
          });
      }, 100);
    });
  },
});
