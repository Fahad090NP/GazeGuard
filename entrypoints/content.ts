// Content script orchestrating viewport-prioritized media scanning, Shadow DOM, SVG, and blurring.

import {
  clearBlur,
  countActiveBlurredElements,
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
import { SETTINGS_STORAGE_KEY } from "@/lib/constants.ts";
import {
  captureBlobUrlAsync,
  extractStaticPayload,
  getElementSize,
  getImageCacheKey,
  getQuickElementSignature,
  isGazeGuardOverlayNode,
  readUnderlyingBackgroundImage,
  requiresVisibleRescan,
  resolveMediaMutationTarget,
  type StaticPayload,
  stripGazeGuardClasses,
} from "@/lib/contentMedia.ts";
import {
  bumpQueueGeneration,
  enqueueElementAnalysis,
  getQueueGeneration,
  scannedSignatures,
  sendAnalyzeRequest,
  setContentQueueContext,
  tryApplyCachedPrediction,
} from "@/lib/contentQueue.ts"; // Batch queue and direct offscreen IPC helpers
import {
  collectMediaElements,
  collectShadowRoots,
  CONTAINER_BG_TAGS,
  extractBackgroundUrl,
  isDecorativeUiElement,
  isDirectMediaElement,
  isEligibleDimensions,
  isSkippableUrl,
  isSvgImageElement,
  type MediaElement,
  resolveSiteHostnames,
} from "@/lib/domScanner.ts";
import { buildMediaKey } from "@/lib/mediaProcessor.ts"; // Media key helper for deduplication
import { loadSettings } from "@/lib/storage.ts";
import type { GazeGuardSettings } from "@/lib/types.ts";
import { isHostnameWhitelisted } from "@/lib/url.ts";
import {
  isVideoActivelyTracked,
  resetVideoForRescan,
  trackVideoElement,
} from "@/lib/videoTracker.ts";

const VISIBLE_PRUNE_THRESHOLD = 250;

interface VisibilityProbes {
  isInViewport: () => boolean;
  isVisible: () => boolean;
}

function tryApplyCachedImage(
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

// Keep empty-src lazy images unchecked while clearing skippable SVG and inline backgrounds
function handleMissingStaticPayload(element: MediaElement): void {
  if (element instanceof HTMLImageElement) {
    const src = element.currentSrc || element.src;
    if (src && element.complete) markElementChecked(element);
    return;
  }
  if (isSvgImageElement(element)) {
    markElementChecked(element);
    return;
  }
  if (element.style.backgroundImage) {
    markElementChecked(element);
  }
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
    generation: getQueueGeneration(),
    isInViewport: input.probes.isInViewport,
    isVisible: input.probes.isVisible,
    request: {
      type: "analyzeMedia",
      key: buildMediaKey(input.payload.keySrc, input.element),
      mediaKind: input.payload.mediaKind,
      src: input.payload.src,
      ...(resolvedDataUrl ? { dataUrl: resolvedDataUrl } : {}),
    },
  });
}

// Capture page-origin blob: backgrounds/posters in content script before queueing to offscreen
function queueWithBlobSupport(input: {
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

  const startGen = getQueueGeneration();
  captureBlobUrlAsync(input.payload.src)
    .then((dataUrl) => {
      if (
        !input.element.isConnected ||
        startGen !== getQueueGeneration() ||
        scannedSignatures.get(input.element) !== input.signature
      ) {
        return;
      }
      enqueueStaticPayload({
        ...input,
        ...(dataUrl ? { dataUrl } : {}),
      });
    })
    .catch((error: unknown) => {
      console.warn("content: blob media capture failed", error);
      enqueueStaticPayload(input);
    });
}

// Hold preload blur on unloaded 0x0 images until load/error instead of marking checked early
function isUnloadedZeroImage(
  element: MediaElement,
  width: number,
  height: number,
): boolean {
  return (
    element instanceof HTMLImageElement &&
    !element.complete &&
    (width === 0 || height === 0)
  );
}

function analyzeStaticElement(
  element: MediaElement,
  settings: GazeGuardSettings,
  probes: VisibilityProbes,
  cachedRect?: DOMRectReadOnly,
): void {
  // Fast-path exit when this exact element + media URL was already scanned or queued
  const quickSig = getQuickElementSignature(element);
  if (quickSig && scannedSignatures.get(element) === quickSig) return;

  const { width, height } = getElementSize(element, cachedRect);
  if (isUnloadedZeroImage(element, width, height)) return;
  if (
    !isEligibleDimensions(width, height, settings.minMediaSizePx) ||
    isDecorativeUiElement(element, width, height)
  ) {
    markElementChecked(element);
    return;
  }
  if (tryApplyCachedImage(element, settings)) return;

  const payload = extractStaticPayload(element, settings);
  if (!payload) {
    handleMissingStaticPayload(element);
    return;
  }

  // Cache element signature so repeated layout passes skip duplicate IPC
  const signature = `${payload.mediaKind}:${payload.keySrc}`;
  if (scannedSignatures.get(element) === signature) return;
  scannedSignatures.set(element, signature);

  if (tryApplyCachedPrediction(element, payload.keySrc, signature, settings)) {
    return;
  }

  markPendingBlur(element, settings);
  queueWithBlobSupport({ element, payload, signature, probes });
}

const MUTATION_OPTIONS: MutationObserverInit = {
  childList: true,
  subtree: true,
  attributes: true,
  attributeOldValue: true,
  attributeFilter: [
    "src",
    "srcset",
    "poster",
    "style",
    "class",
    "href",
    "xlink:href",
  ],
};

function isUnchangedScannedImage(target: HTMLImageElement): boolean {
  const currentSrc = target.currentSrc || target.src;
  if (!currentSrc || !target.complete) return false;
  return (
    scannedSignatures.get(target) === `image:${getImageCacheKey(currentSrc)}`
  );
}

function invalidateSrcsetMutation(
  target: HTMLImageElement,
  settings: GazeGuardSettings,
  active: boolean,
): void {
  if (isUnchangedScannedImage(target)) return;
  scannedSignatures.delete(target);
  if (!active || !settings.blurImages) return;
  if (target.complete && tryApplyCachedImage(target, settings)) return;
  resetElementBlurState(target);
  markPendingBlur(target, settings);
}

function rearmMutatedImage(
  target: HTMLImageElement,
  cacheKey: string,
  nextSig: string,
  settings: GazeGuardSettings,
): void {
  if (tryApplyCachedPrediction(target, cacheKey, nextSig, settings)) return;
  resetElementBlurState(target);
  markPendingBlur(target, settings);
}

// Re-arm pending blur immediately on src/srcset swaps without re-scanning unchanged images
function invalidateMutatedImage(
  target: HTMLImageElement,
  attributeName: string | null,
  settings: GazeGuardSettings,
  active: boolean,
): void {
  if (attributeName === "srcset") {
    invalidateSrcsetMutation(target, settings, active);
    return;
  }
  if (target.srcset && isUnchangedScannedImage(target)) return;

  const nextSrc = target.src || target.currentSrc;
  if (!nextSrc || isSkippableUrl(nextSrc)) return;
  const cacheKey = getImageCacheKey(nextSrc);
  const nextSig = `image:${cacheKey}`;
  if (scannedSignatures.get(target) === nextSig) return;

  scannedSignatures.delete(target);
  if (active && settings.blurImages) {
    rearmMutatedImage(target, cacheKey, nextSig, settings);
  }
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
  matchAboutBlank: true,
  matchOriginAsFallback: true,
  runAt: "document_start",
  allFrames: true,
  async main() {
    // Blur unverified media from frame 0 at document_start before settings/DOM settle
    injectPreloadBlurCss();

    let settings = await loadSettings();
    const frameReferrer =
      globalThis.self === globalThis.top ? "" : document.referrer;
    const siteHostnames = resolveSiteHostnames(
      globalThis.location.hostname,
      frameReferrer,
      getAncestorOriginList(),
    );
    const isWhitelistedSite = (list: readonly string[]): boolean =>
      siteHostnames.some((host) => isHostnameWhitelisted(host, list));

    let siteWhitelisted = isWhitelistedSite(settings.whitelist);
    const isSiteActive = (): boolean =>
      settings.status === "active" && !siteWhitelisted;
    setContentQueueContext(settings, isSiteActive);

    syncBlurStyles(settings, isSiteActive());

    const visibleElements = new Set<MediaElement>();
    const inViewportElements = new WeakSet<MediaElement>();
    const observedElements = new WeakSet<MediaElement>();
    const observedShadows = new WeakSet<ShadowRoot>();
    const knownCustomElements = new Set<HTMLElement>();
    const pendingClassChecks = new Set<HTMLElement>();
    let classCheckRaf = 0;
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

    const makeProbes = (element: MediaElement): VisibilityProbes => ({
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
      element: MediaElement,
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
      if (!isDirectMediaElement(element) && !settings.blurBackgrounds) return;
      analyzeStaticElement(element, settings, makeProbes(element), cachedRect);
    };

    const viewportObserver = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!(
          entry.target instanceof HTMLElement || isSvgImageElement(entry.target)
        )) {
          continue;
        }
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
          if (!(
            entry.target instanceof HTMLElement ||
            isSvgImageElement(entry.target)
          )) {
            continue;
          }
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
    const observeElement = (element: MediaElement): void => {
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
      for (const shadow of collectShadowRoots(root, knownCustomElements)) {
        if (observedShadows.has(shadow)) continue;
        observedShadows.add(shadow);
        registerShadowRoot(shadow);
        mutationObserver.observe(shadow, MUTATION_OPTIONS);
      }
    };

    // Clear stale background blurs when the real underlying site background transitions to none
    const checkBackgroundElement = (target: HTMLElement): void => {
      if (!target.isConnected) return;
      const bgUrl = extractBackgroundUrl(readUnderlyingBackgroundImage(target));
      if (!bgUrl || isSkippableUrl(bgUrl)) {
        if (scannedSignatures.has(target)) {
          scannedSignatures.delete(target);
          clearBlur(target);
        }
        return;
      }
      if (!observedElements.has(target)) observeElement(target);
      if (visibleElements.has(target) && isSiteActive()) {
        processElement(target, true);
      }
    };

    const scheduleClassCheck = (target: HTMLElement): void => {
      pendingClassChecks.add(target);
      if (classCheckRaf !== 0) return;
      classCheckRaf = requestAnimationFrame(() => {
        classCheckRaf = 0;
        const batch = [...pendingClassChecks];
        pendingClassChecks.clear();
        for (const el of batch) {
          checkBackgroundElement(el);
        }
      });
    };

    const handleStyleMutation = (target: HTMLElement): void => {
      if (!target.style.backgroundImage && !scannedSignatures.has(target)) {
        return;
      }
      checkBackgroundElement(target);
    };

    // Ignore class mutations caused solely by GazeGuard toggling its own gg-* classes
    const handleClassMutation = (
      target: HTMLElement,
      oldValue: string | null,
    ): void => {
      if (!settings.blurBackgrounds || !visibleElements.has(target)) return;
      if (
        typeof oldValue === "string" &&
        stripGazeGuardClasses(oldValue) ===
          stripGazeGuardClasses(target.className)
      ) {
        return;
      }
      if (
        CONTAINER_BG_TAGS.has(target.tagName) ||
        scannedSignatures.has(target)
      ) {
        scheduleClassCheck(target);
      }
    };

    const handleMediaAttributeTarget = (
      rawTarget: Element,
      attributeName: string | null,
    ): void => {
      const target = resolveMediaMutationTarget(rawTarget);
      if (!target) return;
      if (!observedElements.has(target)) observeElement(target);
      if (target instanceof HTMLImageElement) {
        invalidateMutatedImage(target, attributeName, settings, isSiteActive());
        if (!target.complete) return;
      }
      if (visibleElements.has(target) && isSiteActive()) {
        processElement(target, true);
      }
    };

    // Gate style, class, and media attribute mutations so 60fps animations never thrash layout
    const handleAttributeMutation = (
      rawTarget: Element,
      attributeName: string | null,
      oldValue: string | null,
    ): void => {
      if (isGazeGuardOverlayNode(rawTarget)) return;
      if (rawTarget instanceof HTMLElement && attributeName === "style") {
        handleStyleMutation(rawTarget);
        return;
      }
      if (rawTarget instanceof HTMLElement && attributeName === "class") {
        handleClassMutation(rawTarget, oldValue);
        return;
      }
      handleMediaAttributeTarget(rawTarget, attributeName);
    };

    // Observe added/removed nodes and attribute updates across the page and Shadow DOMs
    const mutationObserver = new MutationObserver((mutations) => {
      let sawRemoval = false;
      for (const mutation of mutations) {
        if (
          mutation.type === "attributes" &&
          mutation.target instanceof Element
        ) {
          handleAttributeMutation(
            mutation.target,
            mutation.attributeName,
            mutation.oldValue,
          );
          continue;
        }
        if (mutation.removedNodes.length > 0) sawRemoval = true;
        for (const node of mutation.addedNodes) {
          if (node instanceof Element && !isGazeGuardOverlayNode(node)) {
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

    // Check only tracked custom elements after hydration instead of sweeping the full DOM twice
    const rescanCustomElementShadows = (): void => {
      for (const el of knownCustomElements) {
        if (!el.isConnected) {
          knownCustomElements.delete(el);
          continue;
        }
        observeNode(el);
      }
    };

    // Start observing immediately at document_start as HTML streams in
    observeNode(document.documentElement);
    mutationObserver.observe(document.documentElement, MUTATION_OPTIONS);
    document.addEventListener("DOMContentLoaded", rescanCustomElementShadows, {
      once: true,
    });
    globalThis.addEventListener("load", rescanCustomElementShadows, {
      once: true,
    });

    // Alt+Click and right-click menu toggle manual reveal even behind click-shields or Shadow DOM
    let lastContextTarget: MediaElement | undefined;
    document.addEventListener(
      "contextmenu",
      (event) => {
        lastContextTarget = findBlurredTarget(event);
      },
      { capture: true },
    );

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

    // Answer context-menu reveal, popup active-tab stats, and manual rescan commands
    browser.runtime.onMessage.addListener(
      (
        message: unknown,
        sender: unknown,
        sendResponse: (response: unknown) => void,
      ): boolean => {
        const senderId = (sender as { id?: string } | undefined)?.id;
        if (senderId && senderId !== browser.runtime.id) return false;
        const msgType = (message as { type?: string } | undefined)?.type;
        if (msgType === "toggleContextMedia") {
          const toggled = Boolean(
            lastContextTarget?.isConnected &&
            toggleManualReveal(lastContextTarget),
          );
          sendResponse({ ok: true, toggled });
          return false;
        }
        if (msgType === "getTabStats") {
          sendResponse({ blurred: countActiveBlurredElements() });
          return false;
        }
        if (msgType === "rescanTab") {
          rescanVisibleElements();
          sendResponse({ ok: true, blurred: countActiveBlurredElements() });
          return false;
        }
        return false;
      },
    );

    // Coalesce slider drags and only bump queue generation when protection stops or rescans
    let settingsReloadTimer: ReturnType<typeof setTimeout> | undefined;
    browser.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== "sync" || !Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
        return;
      }
      if (settingsReloadTimer !== undefined) return;
      settingsReloadTimer = setTimeout(() => {
        settingsReloadTimer = undefined;
        loadSettings()
          .then((next) => {
            const prev = settings;
            const wasActive = isSiteActive();
            settings = next;
            setContentQueueContext(next, isSiteActive);
            siteWhitelisted = isWhitelistedSite(next.whitelist);
            const nowActive = isSiteActive();
            const hasInsufficientStages = reevaluateTrackedElements(
              settings,
              nowActive,
            );
            const needsRescan =
              hasInsufficientStages ||
              requiresVisibleRescan(prev, next, wasActive, nowActive);

            // Keep in-flight batches alive on visual tweaks; invalidate only on pause or full rescan
            if (!nowActive) {
              bumpQueueGeneration();
            } else if (needsRescan) {
              bumpQueueGeneration();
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
