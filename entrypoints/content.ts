// Content script orchestrating viewport-prioritized media scanning, Shadow DOM, SVG, and blurring.

import {
  clearBlur,
  countActiveBlurredElements,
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
import { CLASS_BG_COVER } from "@/lib/blurStyles.ts";
import { DEFAULT_SETTINGS, SETTINGS_STORAGE_KEY } from "@/lib/constants.ts";
import {
  extractStaticPayload,
  getAncestorOriginList,
  getContentMutationOptions,
  getElementSize,
  getImageCacheKey,
  getQuickElementSignature,
  handleMissingStaticPayload,
  isGazeGuardOverlayNode,
  isIgnorableClassChange,
  isOwnExtensionSender,
  isUnloadedZeroImage,
  readUnderlyingBackgroundImage,
  readUnderlyingBackgroundImages,
  requiresVisibleRescan,
  resolveMediaMutationTarget,
  shouldResetVideosForSettings,
} from "@/lib/contentMedia.ts";
import {
  bumpQueueGeneration,
  deleteScannedSignature,
  getScannedSignature,
  hasScannedSignature,
  invalidateMutatedImage,
  queueStaticWithBlobSupport,
  sendAnalyzeRequest,
  setContentQueueContext,
  setScannedSignature,
  tryApplyCachedPrediction,
  type VisibilityProbes,
} from "@/lib/contentQueue.ts"; // Batch queue and direct offscreen IPC helpers
import {
  collectMediaAndShadows,
  CONTAINER_BG_TAGS,
  extractBackgroundUrl,
  hasLateShadowRoot,
  isDecorativeUiElement,
  isDirectMediaElement,
  isEligibleDimensions,
  isSkippableUrl,
  isSvgImageElement,
  type MediaElement,
  resolveSiteHostnames,
} from "@/lib/domScanner.ts"; // Media discovery, CSS background extraction, and decorative filtering
import { scheduleLateShadowRescan } from "@/lib/lateShadowHydration.ts";
import { findBlurredTarget } from "@/lib/overlayDom.ts";
import {
  isProtectionPaused,
  loadSettings,
  resolveEffectiveSettings,
  sanitizeSettings,
} from "@/lib/storage.ts";
import type { GazeGuardSettings } from "@/lib/types.ts";
import { isHostnameWhitelisted } from "@/lib/url.ts";
import { startVideoPreDetection } from "@/lib/videoPreDetect.ts";
import {
  isVideoActivelyTracked,
  resetVideoForRescan,
  trackVideoElement,
  wakeTrackedVideos,
} from "@/lib/videoTracker.ts";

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

// Fast-path exit when this exact element + media URL was already scanned or queued

function analyzeStaticElement(
  element: MediaElement,
  settings: GazeGuardSettings,
  probes: VisibilityProbes,
  cachedRect?: DOMRectReadOnly,
): void {
  const quickSig = getQuickElementSignature(element);
  if (quickSig && getScannedSignature(element) === quickSig) return;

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
    handleMissingStaticPayload(element, markElementChecked);
    return;
  }

  // Cache element signature so repeated layout passes skip duplicate IPC
  const signature = `${payload.mediaKind}:${payload.keySrc}`;
  if (getScannedSignature(element) === signature) return;
  setScannedSignature(element, signature);

  if (tryApplyCachedPrediction(element, payload.keySrc, signature, settings)) {
    return;
  }

  markPendingBlur(element, settings);
  queueStaticWithBlobSupport({ element, payload, signature, probes });
}

export default defineContentScript({
  matches: ["*://*/*"],
  matchAboutBlank: true,
  matchOriginAsFallback: true,
  runAt: "document_start",
  allFrames: true,
  async main() {
    if (!(document.documentElement instanceof HTMLElement)) return;

    // Blur unverified media from frame 0 at document_start before settings/DOM settle
    injectPreloadBlurCss();

    // Keep protective defaults and live listeners if storage is temporarily unavailable
    let rawSettings: GazeGuardSettings;
    try {
      rawSettings = await loadSettings();
    } catch (error: unknown) {
      console.warn(
        "content: settings load failed, using protective defaults",
        error,
      );
      rawSettings = { ...DEFAULT_SETTINGS, whitelist: [] };
    }
    const frameReferrer =
      globalThis.self === globalThis.top ? "" : document.referrer;
    const siteHostnames = resolveSiteHostnames(
      globalThis.location.hostname,
      frameReferrer,
      getAncestorOriginList(),
    );

    // Per-site rules override global defaults while keeping frame ancestry in scope
    let settings = resolveEffectiveSettings(rawSettings, siteHostnames);
    const isWhitelistedSite = (list: readonly string[]): boolean =>
      siteHostnames.some((host) => isHostnameWhitelisted(host, list));

    let siteWhitelisted = isWhitelistedSite(settings.whitelist);
    const isSiteActive = (): boolean =>
      !isProtectionPaused(settings) && !siteWhitelisted;
    let snoozeTimer: ReturnType<typeof setTimeout> | undefined;
    let badgeTimer: ReturnType<typeof setTimeout> | undefined;
    let lastReportedBadge = -1;

    const reportBadgeCount = (): void => {
      if (badgeTimer !== undefined || globalThis.self !== globalThis.top) {
        return;
      }
      badgeTimer = setTimeout(() => {
        badgeTimer = undefined;
        const count = isSiteActive() ? countActiveBlurredElements() : 0;
        if (count === lastReportedBadge) return;
        lastReportedBadge = count;
        browser.runtime
          .sendMessage({ type: "reportBlurredCount", count })
          .catch((error: unknown) => {
            console.warn("content: badge count report failed", error);
          });
      }, 450);
    };

    setContentQueueContext(settings, isSiteActive);

    syncBlurStyles(settings, isSiteActive());

    const visibleElements = new Set<MediaElement>();
    const inViewportElements = new WeakSet<MediaElement>();
    const observedElements = new WeakSet<MediaElement>();
    const observedShadows = new Set<ShadowRoot>();
    const knownCustomElements = new Set<HTMLElement>();
    const hydratedShadowHosts = new WeakSet<HTMLElement>();
    const pendingClassChecks = new Set<HTMLElement>();
    let classCheckRaf = 0;
    let visibleAddsSincePrune = 0;

    // Release detached nodes from observers and registries so infinite-scroll SPAs never leak
    const pruneDisconnectedVisible = (): void => {
      visibleAddsSincePrune += 1;
      if (visibleAddsSincePrune < 32) return;
      visibleAddsSincePrune = 0;
      for (const el of visibleElements) {
        if (el.isConnected) continue;
        visibleElements.delete(el);
        intersectionObserver.unobserve(el);
        viewportObserver.unobserve(el);
      }
      for (const shadow of observedShadows) {
        if (!shadow.host.isConnected) observedShadows.delete(shadow);
      }
      for (const el of knownCustomElements) {
        if (!el.isConnected) knownCustomElements.delete(el);
      }
      for (const el of pendingClassChecks) {
        if (!el.isConnected) pendingClassChecks.delete(el);
      }
    };

    const makeProbes = (element: MediaElement): VisibilityProbes => ({
      isInViewport: () => inViewportElements.has(element),
      isVisible: () => visibleElements.has(element),
    });

    // Track live videos for frame sampling while falling back to static poster scans when paused/DRM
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
              !(settings.blurImages && taintedVideo.poster) ||
              isSkippableUrl(taintedVideo.poster)
            ) {
              return;
            }

            deleteScannedSignature(taintedVideo);
            analyzeStaticElement(
              taintedVideo,
              settings,
              makeProbes(taintedVideo),
            );
          },
        });
        if (visible) startVideoPreDetection(video);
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

    // Register load/error listeners and viewport priority for all media candidates
    const observeElement = (element: MediaElement): void => {
      if (observedElements.has(element) || isGazeGuardOverlayNode(element)) {
        return;
      }
      observedElements.add(element);
      viewportObserver.observe(element);
      intersectionObserver.observe(element);
      if (!(element instanceof HTMLImageElement)) {
        return;
      }

      // Re-evaluate late-decoding media and stop pending blur once an element fails to load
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
    };

    const observeNode = (root: ParentNode): void => {
      if (knownCustomElements.size > 400) {
        for (const el of knownCustomElements) {
          if (!el.isConnected) knownCustomElements.delete(el);
        }
      }
      const { media, shadows } = collectMediaAndShadows(
        root,
        knownCustomElements,
      );
      for (const element of media) {
        observeElement(element);
      }
      for (const shadow of shadows) {
        if (observedShadows.has(shadow)) continue;
        observedShadows.add(shadow);
        registerShadowRoot(shadow);
        mutationObserver.observe(
          shadow,
          getContentMutationOptions(settings.blurBackgrounds),
        );
      }
    };

    const clearEmptyBackground = (target: HTMLElement): void => {
      if (
        !hasScannedSignature(target) &&
        !target.classList.contains(CLASS_BG_COVER)
      ) {
        return;
      }
      deleteScannedSignature(target);
      clearBlur(target);
    };

    // Clear stale background blurs when the real underlying site background transitions to none
    const checkBackgroundElement = (
      target: HTMLElement,
      preReadBg?: string,
    ): void => {
      if (!target.isConnected) return;
      const bgUrl = extractBackgroundUrl(
        preReadBg ?? readUnderlyingBackgroundImage(target),
      );
      if (!bgUrl || isSkippableUrl(bgUrl)) {
        clearEmptyBackground(target);
        return;
      }
      if (!observedElements.has(target)) observeElement(target);
      viewportObserver.observe(target);
      const prevSig = getScannedSignature(target);
      if (prevSig && prevSig !== `background:${getImageCacheKey(bgUrl)}`) {
        resetElementBlurState(target);
        deleteScannedSignature(target);
      }
      if (visibleElements.has(target) && isSiteActive()) {
        processElement(target, true);
      }
    };

    // Run batched background-container CSS reads in one style recalc per frame
    const scheduleClassCheck = (target: HTMLElement): void => {
      pendingClassChecks.add(target);
      if (classCheckRaf !== 0) return;
      classCheckRaf = requestAnimationFrame(() => {
        classCheckRaf = 0;
        const batch = [...pendingClassChecks];
        pendingClassChecks.clear();
        const bgs = readUnderlyingBackgroundImages(batch);
        for (const [idx, el] of batch.entries()) {
          checkBackgroundElement(el, bgs.at(idx));
        }
      });
    };

    const handleStyleMutation = (target: HTMLElement): void => {
      if (
        !target.style.backgroundImage &&
        !hasScannedSignature(target) &&
        !target.classList.contains(CLASS_BG_COVER)
      ) {
        return;
      }
      scheduleClassCheck(target);
    };

    // Ignore class mutations caused solely by GazeGuard or YouTube player chrome
    const handleClassMutation = (
      target: HTMLElement,
      oldValue: MutationRecord["oldValue"],
    ): void => {
      if (!settings.blurBackgrounds || !visibleElements.has(target)) return;
      const curClass =
        typeof target.className === "string" ? target.className : "";
      if (isIgnorableClassChange(curClass, oldValue)) return;
      if (
        CONTAINER_BG_TAGS.has(target.tagName) ||
        hasScannedSignature(target)
      ) {
        scheduleClassCheck(target);
      }
    };

    // Recheck next frame in case srcset changed without triggering a new network load

    const scheduleSrcsetRecheck = (target: HTMLImageElement): void => {
      requestAnimationFrame(() => {
        if (
          target.isConnected &&
          target.complete &&
          visibleElements.has(target) &&
          isSiteActive()
        ) {
          processElement(target, true);
        }
      });
    };

    const handleResolvedMediaChange = (
      target: HTMLImageElement | HTMLVideoElement | SVGImageElement,
      attributeName: MutationRecord["attributeName"],
    ): boolean => {
      if (target instanceof HTMLImageElement) {
        const rescan = invalidateMutatedImage(
          target,
          attributeName,
          settings,
          isSiteActive(),
        );
        if (rescan) {
          scheduleSrcsetRecheck(target);
          return false;
        }
        return target.complete;
      }
      if (
        target instanceof HTMLVideoElement &&
        (attributeName === "src" || attributeName === "poster")
      ) {
        deleteScannedSignature(target);
        resetVideoForRescan(target);
      }
      return true;
    };

    const handleMediaAttributeTarget = (
      rawTarget: Element,
      attributeName: MutationRecord["attributeName"],
      oldValue: MutationRecord["oldValue"],
    ): void => {
      if (attributeName && oldValue === rawTarget.getAttribute(attributeName)) {
        return;
      }
      const target = resolveMediaMutationTarget(rawTarget);
      if (!target) return;
      if (!observedElements.has(target)) observeElement(target);
      if (!handleResolvedMediaChange(target, attributeName)) return;
      if (visibleElements.has(target) && isSiteActive()) {
        processElement(target, true);
      }
    };

    // Gate style, class, and media attribute mutations so 60fps animations never thrash layout
    const handleAttributeMutation = (
      rawTarget: Element,
      attributeName: MutationRecord["attributeName"],
      oldValue: MutationRecord["oldValue"],
    ): void => {
      if (isGazeGuardOverlayNode(rawTarget)) return;

      // Polymer/YouTube often attaches shadow roots after document_start and signals hydration via class
      if (
        rawTarget instanceof HTMLElement &&
        hasLateShadowRoot(rawTarget, hydratedShadowHosts)
      ) {
        hydratedShadowHosts.add(rawTarget);
        observeNode(rawTarget);
      }
      if (attributeName === "style" && rawTarget instanceof HTMLElement) {
        handleStyleMutation(rawTarget);
        return;
      }
      if (attributeName === "class" && rawTarget instanceof HTMLElement) {
        handleClassMutation(rawTarget, oldValue);
        return;
      }
      handleMediaAttributeTarget(rawTarget, attributeName, oldValue);
    };

    // Observe added/removed elements and attribute updates across the page and Shadow DOMs
    const handleMutationRecord = (mutation: MutationRecord): boolean => {
      if (
        mutation.type === "attributes" &&
        mutation.target instanceof Element
      ) {
        handleAttributeMutation(
          mutation.target,
          mutation.attributeName,
          mutation.oldValue,
        );
        return false;
      }
      let removedElement = false;
      for (const node of mutation.removedNodes) {
        if (node instanceof Element && !isGazeGuardOverlayNode(node)) {
          removedElement = true;
        }
      }
      for (const node of mutation.addedNodes) {
        if (node instanceof Element && !isGazeGuardOverlayNode(node)) {
          observeNode(node);
        }
      }
      return removedElement;
    };

    const mutationObserver = new MutationObserver((mutations) => {
      let sawRemoval = false;
      for (const mutation of mutations) {
        if (handleMutationRecord(mutation)) sawRemoval = true;
      }
      if (!sawRemoval) return;
      syncOnDomRemoval();
      pruneDisconnectedVisible();
    });

    const rescanVisibleElements = (): void => {
      observeNode(document.documentElement);
      for (const element of visibleElements) {
        if (!element.isConnected) {
          visibleElements.delete(element);
          continue;
        }
        deleteScannedSignature(element);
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

    if (globalThis.self === globalThis.top) {
      setInterval(reportBadgeCount, 2000);
    }

    // Reconfigure mutation observer options when background blurring toggles
    const syncMutationOptions = (blurBackgrounds: boolean): void => {
      const opts = getContentMutationOptions(blurBackgrounds);
      mutationObserver.observe(document.documentElement, opts);
      for (const shadow of observedShadows) {
        if (!shadow.host.isConnected) {
          observedShadows.delete(shadow);
          continue;
        }
        mutationObserver.observe(shadow, opts);
      }
    };

    // Start observing immediately at document_start as HTML streams in
    observeNode(document.documentElement);
    syncMutationOptions(settings.blurBackgrounds);
    document.addEventListener("DOMContentLoaded", rescanCustomElementShadows, {
      once: true,
    });

    scheduleLateShadowRescan(rescanCustomElementShadows);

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
        if (!(target && toggleManualReveal(target))) {
          return;
        }

        event.preventDefault();
        event.stopPropagation();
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
        if (!isOwnExtensionSender(sender)) return false;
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
          reportBadgeCount();
          sendResponse({ ok: true, blurred: countActiveBlurredElements() });
          return false;
        }
        return false;
      },
    );

    // Coalesce slider drags and apply newValue directly without redundant storage reads per iframe
    let settingsReloadTimer: ReturnType<typeof setTimeout> | undefined;
    let latestStorageValue: unknown;
    const armSnoozeTimer = (target: GazeGuardSettings): void => {
      if (snoozeTimer !== undefined) {
        clearTimeout(snoozeTimer);
        snoozeTimer = undefined;
      }
      const remaining = target.snoozeUntilMs - Date.now();
      if (remaining <= 0 || target.status !== "active") return;
      const delay = Math.min(remaining + 150, 60 * 60 * 1000);
      snoozeTimer = setTimeout(() => {
        snoozeTimer = undefined;
        applyUpdatedSettings(rawSettings);
      }, delay);
    };

    const applyUpdatedSettings = (nextRaw: GazeGuardSettings): void => {
      const prev = settings;
      const wasActive = isSiteActive();
      rawSettings = nextRaw;
      const next = resolveEffectiveSettings(nextRaw, siteHostnames);
      settings = next;
      setContentQueueContext(next, isSiteActive);
      siteWhitelisted = isWhitelistedSite(nextRaw.whitelist);
      if (prev.blurBackgrounds !== next.blurBackgrounds) {
        syncMutationOptions(next.blurBackgrounds);
      }
      armSnoozeTimer(nextRaw);
      const nowActive = isSiteActive();
      const hasInsufficientStages = reevaluateTrackedElements(
        settings,
        nowActive,
      );
      const needsRescan =
        hasInsufficientStages ||
        requiresVisibleRescan(prev, next, wasActive, nowActive);

      const resetVisibleVideos = (): void => {
        if (!shouldResetVideosForSettings(prev, next)) return;
        for (const el of visibleElements) {
          if (el instanceof HTMLVideoElement) resetVideoForRescan(el);
        }
      };

      // Keep in-flight batches alive on visual tweaks; invalidate only on pause or full rescan
      if (!nowActive) {
        bumpQueueGeneration();
      } else if (needsRescan) {
        bumpQueueGeneration();
        rescanVisibleElements();

        // Resume video sampling and force a fresh visibility sweep
      } else {
        wakeTrackedVideos();
        resetVisibleVideos();
      }
      reportBadgeCount();
    };

    armSnoozeTimer(settings);
    globalThis.addEventListener("pageshow", (event) => {
      if (!(event instanceof PageTransitionEvent && event.persisted)) {
        return;
      }

      lastReportedBadge = -1;
      reportBadgeCount();
    });

    browser.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== "sync" || !Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
        return;
      }
      latestStorageValue = (
        Reflect.get(changes, SETTINGS_STORAGE_KEY) as
          { newValue?: unknown } | undefined
      )?.newValue;
      if (settingsReloadTimer !== undefined) return;
      settingsReloadTimer = setTimeout(() => {
        settingsReloadTimer = undefined;
        if (latestStorageValue !== undefined) {
          applyUpdatedSettings(sanitizeSettings(latestStorageValue));
          return;
        }
        loadSettings()
          .then(applyUpdatedSettings)
          .catch((error: unknown) => {
            console.warn("content: loadSettings failed", error);
          });
      }, 100);
    });
  },
});

// Content script entrypoint ends after registering lifecycle and media observers
