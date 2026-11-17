// Content script orchestrating viewport-prioritized media scanning and blurring.

import {
  applyDecision,
  clearBlur,
  injectPreloadBlurCss,
  markElementChecked,
  markPendingBlur,
  reevaluateTrackedElements,
  syncBlurStyles,
  toggleManualReveal,
} from "@/lib/blurController.ts";
import { MAX_BATCH_SIZE, SETTINGS_STORAGE_KEY } from "@/lib/constants.ts";
import {
  collectMediaElements,
  collectShadowRoots,
  extractBackgroundUrl,
  isDecorativeUiElement,
  isEligibleDimensions,
  isSkippableUrl,
} from "@/lib/domScanner.ts";
import { LruCache } from "@/lib/lruCache.ts";
import {
  buildMediaKey,
  captureImageDataUrl,
  hashMediaData,
} from "@/lib/mediaProcessor.ts";
import {
  isHostnameWhitelisted,
  loadSettings,
  saveSettings,
} from "@/lib/storage.ts";
import type {
  AnalyzeBatchRequest,
  AnalyzeBatchResponse,
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "@/lib/types.ts";
import { trackVideoElement } from "@/lib/videoTracker.ts";

// Track element signatures to avoid re-scanning identical media URLs
const scannedSignatures = new WeakMap<HTMLElement, string>();
const MAX_CONCURRENT_ANALYSES = 4;
const PAGE_RESPONSE_CACHE_LIMIT = 500;
const CAPTURE_CACHE_LIMIT = 96;
const CAPTURE_CACHE_MAX_URL_LENGTH = 2048;
const pageResponseCache = new LruCache<string, AnalyzeMediaResponse>(
  PAGE_RESPONSE_CACHE_LIMIT,
);
const capturedPayloadCache = new LruCache<string, string>(CAPTURE_CACHE_LIMIT);
interface QueuedAnalysis {
  element: HTMLElement;
  signature: string;
  request: AnalyzeMediaRequest;
  isInViewport: () => boolean;
  isVisible: () => boolean;
}

const analysisQueue: QueuedAnalysis[] = [];
let activeAnalyses = 0;
let flushTimer: ReturnType<typeof setTimeout> | undefined;

// Partition queued items into viewport, 2500px pre-scan, and deferred buckets while pruning detached nodes
function takeVisibleBatch(): QueuedAnalysis[] {
  const inView: QueuedAnalysis[] = [];
  const nearView: QueuedAnalysis[] = [];
  const deferred: QueuedAnalysis[] = [];

  for (const item of analysisQueue) {
    if (!item.element.isConnected) continue;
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
  for (const [idx, entry] of batch.entries()) {
    const result = response?.ok ? response.results.at(idx) : undefined;
    if (result?.ok) {
      pageResponseCache.set(entry.signature, result);
      applyDecision(entry.element, result.decision, result.raw);
    } else {
      scannedSignatures.delete(entry.element);
      clearBlur(entry.element);
    }
  }
}

async function processQueuedBatch(batch: QueuedAnalysis[]): Promise<void> {
  try {
    const response = await browser.runtime.sendMessage<
      AnalyzeBatchRequest,
      AnalyzeBatchResponse | undefined
    >({
      type: "analyzeBatch",
      items: batch.map((entry) => entry.request),
    });
    applyBatchResults(batch, response);
  } catch (error) {
    for (const entry of batch) {
      scannedSignatures.delete(entry.element);
      clearBlur(entry.element);
    }
    console.warn("[GazeGuard] Batch analysis failed:", error);
  }
}

function pumpAnalysisQueue(): void {
  if (flushTimer !== undefined) {
    clearTimeout(flushTimer);
    flushTimer = undefined;
  }

  // Pipeline up to MAX_CONCURRENT_ANALYSES batches of 10 simultaneously
  while (activeAnalyses < MAX_CONCURRENT_ANALYSES && analysisQueue.length > 0) {
    const batch = takeVisibleBatch();
    if (batch.length === 0) break;

    activeAnalyses += 1;
    void processQueuedBatch(batch).finally(() => {
      activeAnalyses -= 1;
      pumpAnalysisQueue();
    });
  }
}

// Coalesce burst img.onload arrivals over 16ms so images pack into 10-image atlases
function enqueueElementAnalysis(item: QueuedAnalysis): void {
  analysisQueue.push(item);
  if (analysisQueue.length >= MAX_BATCH_SIZE) {
    queueMicrotask(pumpAnalysisQueue);
    return;
  }
  flushTimer ??= setTimeout(pumpAnalysisQueue, 16);
}

async function sendAnalyzeRequest(
  request: AnalyzeMediaRequest,
): Promise<AnalyzeMediaResponse> {
  return browser.runtime.sendMessage<AnalyzeMediaRequest, AnalyzeMediaResponse>(
    request,
  );
}

function getElementSize(
  element: HTMLElement,
  cachedRect?: DOMRectReadOnly,
): {
  width: number;
  height: number;
} {
  if (element instanceof HTMLImageElement) {
    const clientWidth = cachedRect ? cachedRect.width : element.clientWidth;
    const clientHeight = cachedRect ? cachedRect.height : element.clientHeight;
    return {
      width: Math.max(element.naturalWidth, clientWidth),
      height: Math.max(element.naturalHeight, clientHeight),
    };
  }
  if (cachedRect) return { width: cachedRect.width, height: cachedRect.height };
  const rect = element.getBoundingClientRect();
  return { width: rect.width, height: rect.height };
}

interface StaticPayload {
  mediaKind: "image" | "background";
  src: string;
  dataUrl?: string;
}

// Reuse captured pixels for repeated image URLs such as avatars and gallery cards
function captureImageDataUrlCached(
  element: HTMLImageElement,
  src: string,
): string | undefined {
  const cached = capturedPayloadCache.get(src);
  if (cached !== undefined) return cached;
  const dataUrl = captureImageDataUrl(
    element,
    element.naturalWidth,
    element.naturalHeight,
  );
  if (dataUrl) capturedPayloadCache.set(src, dataUrl);
  return dataUrl;
}

function extractImagePayload(
  element: HTMLImageElement,
): StaticPayload | undefined {
  if (!element.complete) return undefined;
  if (element.naturalWidth < 16 || element.naturalHeight < 16) {
    return undefined;
  }
  const src = element.currentSrc || element.src;
  if (isSkippableUrl(src)) return undefined;

  // Pass compact inline data URLs directly to skip redundant canvas re-encoding
  if (src.startsWith("data:image/") && src.length <= 24_000) {
    return { mediaKind: "image", src, dataUrl: src };
  }
  const dataUrl =
    src.length <= CAPTURE_CACHE_MAX_URL_LENGTH
      ? captureImageDataUrlCached(element, src)
      : captureImageDataUrl(
          element,
          element.naturalWidth,
          element.naturalHeight,
        );
  return { mediaKind: "image", src, ...(dataUrl ? { dataUrl } : {}) };
}

// Extract normalized media metadata and optional same-origin pixel capture
function extractStaticPayload(
  element: HTMLElement,
  settings: GazeGuardSettings,
): StaticPayload | undefined {
  if (element instanceof HTMLImageElement) {
    return extractImagePayload(element);
  }
  if (element instanceof HTMLCanvasElement) {
    const dataUrl = captureImageDataUrl(element, element.width, element.height);
    if (!dataUrl) return undefined;
    const keySrc = `canvas:${String(element.width)}x${String(element.height)}:${hashMediaData(dataUrl)}`;
    return { mediaKind: "image", src: keySrc, dataUrl };
  }
  if (element instanceof HTMLVideoElement) {
    return element.poster && !isSkippableUrl(element.poster)
      ? { mediaKind: "image", src: element.poster }
      : undefined;
  }
  if (!settings.blurBackgrounds) return undefined;
  const bgUrl = extractBackgroundUrl(getComputedStyle(element).backgroundImage);
  return bgUrl && !isSkippableUrl(bgUrl)
    ? { mediaKind: "background", src: bgUrl }
    : undefined;
}

function tryApplyCachedImage(element: HTMLElement): boolean {
  if (!(element instanceof HTMLImageElement)) return false;
  const src = element.currentSrc || element.src;
  if (!src || isSkippableUrl(src)) return false;
  const quickSig = `image:${src}`;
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
    if (element instanceof HTMLImageElement && element.complete) {
      markElementChecked(element);
    }
    return;
  }

  // Cache element signature so repeated layout passes skip duplicate IPC
  const signature = `${payload.mediaKind}:${payload.src}`;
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
    isInViewport: probes.isInViewport,
    isVisible: probes.isVisible,
    request: {
      type: "analyzeMedia",
      key: buildMediaKey(payload.src, element),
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

// Reset cached blur state immediately when a virtualized SPA recycles an img node's src
function invalidateMutatedImage(
  target: HTMLImageElement,
  settings: GazeGuardSettings,
  active: boolean,
): void {
  const nextSrc = target.currentSrc || target.src;
  const prevSig = scannedSignatures.get(target);
  if (!prevSig || prevSig === `image:${nextSrc}`) return;
  scannedSignatures.delete(target);
  if (active && settings.blurImages && !tryApplyCachedImage(target)) {
    clearBlur(target);
    delete target.dataset["ggChecked"];
    markPendingBlur(target, settings);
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
    const hostname = globalThis.location.hostname;
    let siteWhitelisted = isHostnameWhitelisted(hostname, settings.whitelist);
    const isSiteActive = (): boolean =>
      settings.status === "active" && !siteWhitelisted;

    syncBlurStyles(settings, isSiteActive());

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
          visible,
          getSettings: () => settings,
          isSiteActive,
          analyze: sendAnalyzeRequest,
        });
      }
      if (!visible || !settings.blurImages) return;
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

    const visibleElements = new WeakSet<HTMLElement>();
    const inViewportElements = new WeakSet<HTMLElement>();
    const observedElements = new WeakSet<HTMLElement>();
    const observedShadows = new WeakSet<ShadowRoot>();

    const viewportObserver = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!(entry.target instanceof HTMLElement)) continue;
        if (entry.isIntersecting) {
          inViewportElements.add(entry.target);
        } else {
          inViewportElements.delete(entry.target);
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

    const observeElement = (element: HTMLElement): void => {
      if (observedElements.has(element)) return;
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
      }
    };

    const observeNode = (root: ParentNode): void => {
      for (const element of collectMediaElements(root)) {
        observeElement(element);
      }
      for (const shadow of collectShadowRoots(root)) {
        if (observedShadows.has(shadow)) continue;
        observedShadows.add(shadow);
        mutationObserver.observe(shadow, MUTATION_OPTIONS);
      }
    };

    // Attribute changes only affect the target element, not its whole subtree
    const handleAttributeMutation = (rawTarget: HTMLElement): void => {
      const target =
        rawTarget instanceof HTMLSourceElement
          ? rawTarget.parentElement?.querySelector("img, video")
          : rawTarget;
      if (!(target instanceof HTMLElement)) return;
      if (!observedElements.has(target)) observeElement(target);
      if (target instanceof HTMLImageElement) {
        invalidateMutatedImage(target, settings, isSiteActive());
        if (!target.complete) return;
      }
      if (!visibleElements.has(target) || !isSiteActive()) return;
      if (settings.blurImages) {
        analyzeStaticElement(target, settings, makeProbes(target));
      }
    };

    // Observe added nodes and attribute updates across the page
    const mutationObserver = new MutationObserver((mutations) => {
      for (const mutation of mutations) {
        if (
          mutation.type === "attributes" &&
          mutation.target instanceof HTMLElement
        ) {
          handleAttributeMutation(mutation.target);
          continue;
        }
        for (const node of mutation.addedNodes) {
          if (node instanceof HTMLElement) {
            observeNode(node);
          }
        }
      }
    });

    const startObserving = (): void => {
      const root = document.documentElement;
      observeNode(root);
      mutationObserver.observe(root, MUTATION_OPTIONS);
    };

    // Start observing immediately at document_start as HTML streams in
    startObserving();

    // Alt+Click toggles manual reveal on a blurred element; Alt+G pauses/resumes protection
    document.addEventListener("click", (event) => {
      if (!event.altKey || !(event.target instanceof HTMLElement)) return;
      if (toggleManualReveal(event.target)) {
        event.preventDefault();
        event.stopPropagation();
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.altKey && event.key.toLowerCase() === "g") {
        const nextStatus = settings.status === "paused" ? "active" : "paused";
        void saveSettings({ ...settings, status: nextStatus });
      }
    });

    // Coalesce slider drags into one settings reload instead of a full re-scan per tick
    let settingsReloadTimer: ReturnType<typeof setTimeout> | undefined;
    browser.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== "sync" || !Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
        return;
      }
      pageResponseCache.clear();
      if (settingsReloadTimer !== undefined) return;
      settingsReloadTimer = setTimeout(() => {
        settingsReloadTimer = undefined;
        void loadSettings().then((next) => {
          // Re-apply updated settings to already tracked media without re-running ML
          settings = next;
          siteWhitelisted = isHostnameWhitelisted(hostname, next.whitelist);
          reevaluateTrackedElements(settings, isSiteActive());
        });
      }, 120);
    });
  },
});
