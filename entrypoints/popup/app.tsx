// Popup control center with i18n/RTL, light/dark theme, timed snooze, retry, and live stats.

// Popup module imports for localized strings, storage helpers, and card components
import type { ReactElement } from "react";
import { useEffect, useRef, useState } from "react";

import { UI_TEXT } from "@/lib/config.ts";
import {
  DEFAULT_SETTINGS,
  DEFAULT_STATS,
  SETTINGS_STORAGE_KEY,
  STATS_STORAGE_KEY,
} from "@/lib/constants.ts";
import {
  detectUiLocale,
  getUiStrings,
  type LocalizedStrings,
} from "@/lib/i18n.ts";
import {
  type BooleanSettingKey,
  getBooleanSetting,
  isProtectionPaused,
  isValidStats,
  loadSettings,
  loadStats,
  saveSettings,
  toggleWhitelistHost,
} from "@/lib/storage.ts";
import type {
  EngineStatus,
  GazeGuardSettings,
  GazeGuardStats,
  SiteProfile,
} from "@/lib/types.ts";
import { cx } from "@/lib/ui.ts";
import {
  isHostnameWhitelisted,
  isValidWhitelistHost,
  normalizeHostname,
  safeHostname,
} from "@/lib/url.ts";

import "./app.css";
import {
  ActiveSiteCard,
  AdvancedCard,
  PresetsCard,
  SlidersCard,
  StatsCard,
  WhitelistCard,
} from "./components.tsx";

const logFailure =
  (label: string) =>
  (error: unknown): void => {
    console.warn(`popup: ${label} failed`, error);
  };

// Active-tab host descriptor and live blurred media count probe
interface ActiveTabInfo {
  tabId: number | undefined;
  hostname: string;
}

interface TabProbeResult {
  connected: boolean;
  blurred: number;
}

async function fetchActiveTab(): Promise<ActiveTabInfo> {
  const tabs = await browser.tabs.query({ active: true, currentWindow: true });
  return {
    tabId: tabs[0]?.id,
    hostname: safeHostname(tabs[0]?.url),
  };
}

function isEngineStatus(value: unknown): value is EngineStatus {
  if (typeof value !== "object" || !value) return false;
  const candidate = value as Partial<EngineStatus>;
  return (
    (candidate.status === "loading" ||
      candidate.status === "ready" ||
      candidate.status === "error") &&
    (candidate.backend === "webgpu" || candidate.backend === "wasm")
  );
}

function formatEngineLabel(
  engine: EngineStatus | undefined,
  strings: LocalizedStrings,
): string {
  if (!engine || engine.status === "loading") return strings.engineLoading;
  if (engine.status === "error") return strings.engineError;
  return engine.backend === "webgpu"
    ? strings.engineWebGpu
    : strings.engineWasm;
}

function resolveStatusLabel(
  isPaused: boolean,
  isWhitelisted: boolean,
  strings: LocalizedStrings,
): string {
  if (isPaused) return strings.statusPaused;
  if (isWhitelisted) return strings.statusWhitelisted;
  return strings.statusActive;
}

// Probe frame 0 of the active tab; returns connected=false cleanly on pre-install open tabs
async function probeActiveTab(tabId: number): Promise<TabProbeResult> {
  try {
    const res = await browser.tabs.sendMessage<
      { type: string },
      { blurred?: number } | undefined
    >(tabId, { type: "getTabStats" }, { frameId: 0 });
    return {
      connected: true,
      blurred: typeof res?.blurred === "number" ? res.blurred : 0,
    };
  } catch {
    return { connected: false, blurred: 0 };
  }
}

// Poll offscreen engine status while models are warming and allow explicit retry on error
function useEngineStatus(): {
  engine: EngineStatus | undefined;
  retry: () => void;
} {
  const [engine, setEngine] = useState<EngineStatus | undefined>();
  const engineStatus = engine?.status;

  useEffect(() => {
    let active = true;
    const poll = (): void => {
      browser.runtime
        .sendMessage<{ type: string }, unknown>({ type: "getEngineStatus" })
        .then((res) => {
          if (active && isEngineStatus(res)) setEngine(res);
        })
        .catch(logFailure("getEngineStatus"));
    };
    poll();
    if (engineStatus !== undefined && engineStatus !== "loading") {
      return () => {
        active = false;
      };
    }
    const timer = setInterval(poll, 500);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [engineStatus]);

  const retry = (): void => {
    browser.runtime
      .sendMessage<{ type: string }, unknown>({ type: "retryWarmup" })
      .then((res) => {
        if (isEngineStatus(res)) {
          setEngine(res);
          return;
        }
        setEngine({
          status: "loading",
          backend: engine?.backend ?? "wasm",
          cacheSize: 0,
        });
      })
      .catch(logFailure("retryWarmup"));
  };

  return { engine, retry };
}

// Query browser keyboard shortcut bindings dynamically from the manifest commands API
function useShortcutSummary(strings: LocalizedStrings): string {
  const [summary, setSummary] = useState<string>(UI_TEXT.shortcuts);
  useEffect(() => {
    browser.commands
      .getAll()
      .then((commands) => {
        const pause = commands.find((cmd) => cmd.name === "toggle-pause");
        const mode = commands.find((cmd) => cmd.name === "toggle-blur-mode");
        const parts: string[] = [];
        if (pause?.shortcut) {
          parts.push(`${pause.shortcut}: ${strings.shortcutPause}`);
        }
        if (mode?.shortcut) {
          parts.push(`${mode.shortcut}: ${strings.shortcutMode}`);
        }
        if (parts.length > 0) setSummary(parts.join(" • "));
      })
      .catch(logFailure("commands.getAll"));
  }, [strings.shortcutMode, strings.shortcutPause]);
  return summary;
}

// Render the top popup header with status badge, retryable engine pill, and Pause/Resume button
function PopupHeader({
  statusLabel,
  isInactiveHere,
  isPaused,
  disabled,
  engine,
  strings,
  onRetryEngine,
  onTogglePause,
}: Readonly<{
  statusLabel: string;
  isInactiveHere: boolean;
  isPaused: boolean;
  disabled: boolean;
  engine: EngineStatus | undefined;
  strings: LocalizedStrings;
  onRetryEngine: () => void;
  onTogglePause: () => void;
}>): ReactElement {
  // Render popup status pills, clickable engine retry, and Pause/Resume button
  return (
    <header className="gg-header">
      <div className="gg-brand">
        <h1 className="gg-title">{strings.appName}</h1>
        <span className={cx("gg-pill", isInactiveHere && "gg-pill-paused")}>
          {statusLabel}
        </span>
        {engine?.status === "error" ? (
          <button
            type="button"
            className="gg-pill gg-pill-paused gg-pill-action"
            title={engine.error ?? strings.retryEngine}
            onClick={onRetryEngine}
          >
            {formatEngineLabel(engine, strings)}
          </button>
        ) : (
          <span className="gg-pill gg-pill-engine">
            {formatEngineLabel(engine, strings)}
          </span>
        )}
      </div>
      <div className="gg-header-actions">
        <button
          type="button"
          disabled={disabled}
          className={cx("gg-btn", isPaused && "gg-btn-primary")}
          onClick={onTogglePause}
        >
          {isPaused ? strings.resume : strings.pause}
        </button>
      </div>
    </header>
  );
}

// Convert snooze expiration timestamps to compact local clock text
function formatSnoozeTime(ms: number, locale: string): string {
  return new Date(ms).toLocaleTimeString(locale, {
    hour: "2-digit",
    minute: "2-digit",
  });
}

// Render the GazeGuard popup control panel with i18n, RTL, timed snooze, and live sync
function App(): ReactElement {
  const locale = detectUiLocale();
  const strings = getUiStrings(locale);
  const shortcutSummary = useShortcutSummary(strings);
  const [settings, setSettings] = useState<GazeGuardSettings>(DEFAULT_SETTINGS);
  const [hydrated, setHydrated] = useState(false);
  const [stats, setStats] = useState<GazeGuardStats>(DEFAULT_STATS);
  const { engine, retry } = useEngineStatus();
  const [activeTab, setActiveTab] = useState<ActiveTabInfo>({
    tabId: undefined,
    hostname: "",
  });
  const [tabState, setTabState] = useState<TabProbeResult>({
    connected: true,
    blurred: 0,
  });
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [rescanFeedback, setRescanFeedback] = useState(false);
  const [resetFeedback, setResetFeedback] = useState(false);
  const hydratedRef = useRef(false);
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const rescanTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const reprobeTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const resetTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const pendingDraftRef = useRef<GazeGuardSettings | undefined>(undefined);

  // Keep popup countdown state live while a timed snooze window is active
  useEffect(() => {
    if (settings.status !== "active" || settings.snoozeUntilMs <= 0) return;
    const remaining = settings.snoozeUntilMs - Date.now();
    if (remaining <= 0) return;
    const timer = setTimeout(
      () => {
        setNowMs(Date.now());
      },
      Math.min(remaining + 100, 60 * 60 * 1000),
    );
    return () => {
      clearTimeout(timer);
    };
  }, [settings.status, settings.snoozeUntilMs]);

  useEffect(() => {
    // Hydrate persisted settings, global stats, and active-tab blur counts on mount
    loadSettings()
      .then((loaded) => {
        setSettings(loaded);
      })
      .catch(logFailure("loadSettings"))
      .finally(() => {
        hydratedRef.current = true;
        setHydrated(true);
      });

    browser.runtime
      .sendMessage<{ type: string }, unknown>({ type: "getStats" })
      .then((res) => {
        if (isValidStats(res)) setStats(res);
      })
      .catch(logFailure("getStats"));

    fetchActiveTab()
      .then(async (info) => {
        setActiveTab(info);
        if (info.tabId === undefined || !info.hostname) return;
        setTabState(await probeActiveTab(info.tabId));
      })
      .catch(logFailure("fetchActiveTab"));

    const handleStorageChange = (
      changes: Record<string, unknown>,
      areaName: string,
    ): void => {
      if (
        areaName === "sync" &&
        Reflect.has(changes, SETTINGS_STORAGE_KEY) &&
        saveTimerRef.current === undefined
      ) {
        // Hydrate persisted settings, global stats, and active-tab blur counts on mount
        loadSettings().then(setSettings).catch(logFailure("loadSettings"));
      }
      if (areaName === "local" && Reflect.has(changes, STATS_STORAGE_KEY)) {
        loadStats().then(setStats).catch(logFailure("loadStats"));
      }
    };

    const flushPendingDraft = (): void => {
      if (saveTimerRef.current !== undefined) {
        clearTimeout(saveTimerRef.current);
        saveTimerRef.current = undefined;
      }
      const draft = pendingDraftRef.current;
      if (!draft) {
        return;
      }

      pendingDraftRef.current = undefined;
      saveSettings(draft).catch(logFailure("saveSettings"));
    };

    // Persist immediate changes cleanly and flush pending slider drags on close
    browser.storage.onChanged.addListener(handleStorageChange);
    globalThis.addEventListener("pagehide", flushPendingDraft);
    return () => {
      flushPendingDraft();
      clearTimeout(rescanTimerRef.current);
      clearTimeout(reprobeTimerRef.current);
      clearTimeout(resetTimerRef.current);
      globalThis.removeEventListener("pagehide", flushPendingDraft);
      browser.storage.onChanged.removeListener(handleStorageChange);
    };
  }, []);

  // Immediate save path for discrete toggles, presets, and whitelist actions
  const saveImmediate = (next: GazeGuardSettings): void => {
    if (!hydratedRef.current) return;
    if (saveTimerRef.current !== undefined) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = undefined;
    }
    pendingDraftRef.current = undefined;
    setNowMs(Date.now());
    setSettings(next);
    saveSettings(next).catch(logFailure("saveSettings"));
  };

  // Debounced save path for continuous slider drags
  const saveDebounced = (next: GazeGuardSettings): void => {
    if (!hydratedRef.current) return;
    setSettings(next);
    pendingDraftRef.current = next;
    if (saveTimerRef.current !== undefined) {
      clearTimeout(saveTimerRef.current);
    }
    saveTimerRef.current = setTimeout(() => {
      saveTimerRef.current = undefined;
      pendingDraftRef.current = undefined;
      saveSettings(next).catch(logFailure("saveSettings"));
    }, 100);
  };

  const toggleBoolean = (key: BooleanSettingKey): void => {
    const current = getBooleanSetting(settings, key);
    saveImmediate({ ...settings, preset: "custom", [key]: !current });
  };

  const handleAddWhitelist = (
    rawHost: string,
  ): "added" | "exists" | "invalid" => {
    const clean = normalizeHostname(rawHost);
    if (!isValidWhitelistHost(clean)) return "invalid";
    if (isHostnameWhitelisted(clean, settings.whitelist)) return "exists";
    saveImmediate({ ...settings, whitelist: [...settings.whitelist, clean] });
    return "added";
  };

  const handleSnooze = (minutes: number): void => {
    saveImmediate({
      ...settings,
      status: "active",
      snoozeUntilMs: Date.now() + minutes * 60_000,
    });
  };

  // Trigger a frame-0 rescan or reload disconnected pre-install tabs
  const handleRescanPage = (): void => {
    const tabId = activeTab.tabId;
    if (tabId === undefined) return;
    if (!tabState.connected) {
      browser.tabs
        .reload(tabId)
        .then(() => {
          globalThis.close();
        })
        .catch(logFailure("reloadTab"));
      return;
    }
    browser.tabs
      .sendMessage<{ type: string }, { blurred?: number } | undefined>(
        tabId,
        { type: "rescanTab" },
        { frameId: 0 },
      )
      .then((res) => {
        if (typeof res?.blurred === "number") {
          setTabState({ connected: true, blurred: res.blurred });
        }
        setRescanFeedback(true);
        clearTimeout(rescanTimerRef.current);
        rescanTimerRef.current = setTimeout(() => {
          setRescanFeedback(false);
        }, 900);
        clearTimeout(reprobeTimerRef.current);
        reprobeTimerRef.current = setTimeout(() => {
          probeActiveTab(tabId)
            .then(setTabState)
            .catch(logFailure("probeActiveTab"));
        }, 450);
      })
      .catch(logFailure("rescanTab"));
  };

  // Compute active status pills and snooze banner state from hydrated settings
  const hostname = activeTab.hostname;
  const isWhitelisted =
    hostname.length > 0 && isHostnameWhitelisted(hostname, settings.whitelist);
  const isSnoozed =
    settings.status === "active" && settings.snoozeUntilMs > nowMs;
  const isPaused = isProtectionPaused(settings, nowMs);
  const isInactiveHere = isPaused || isWhitelisted;
  const statusLabel = resolveStatusLabel(isPaused, isWhitelisted, strings);
  const visibleTabBlurred = isInactiveHere ? 0 : tabState.blurred;

  // Render timed snooze controls when active or snooze countdown banner when paused
  const renderSnoozeOrBanner = (): ReactElement =>
    isPaused ? (
      <div className="gg-banner-paused" role="status">
        {isSnoozed ? (
          <>
            {strings.snoozedBanner}{" "}
            <bdi>{formatSnoozeTime(settings.snoozeUntilMs, locale)}</bdi>
          </>
        ) : (
          strings.pausedBanner
        )}
      </div>
    ) : (
      <div className="gg-snooze-row">
        <button
          type="button"
          disabled={!hydrated}
          className="gg-btn gg-btn-compact"
          onClick={() => {
            handleSnooze(5);
          }}
        >
          {strings.snooze5m}
        </button>
        <button
          type="button"
          disabled={!hydrated}
          className="gg-btn gg-btn-compact"
          onClick={() => {
            handleSnooze(15);
          }}
        >
          {strings.snooze15m}
        </button>
        <button
          type="button"
          disabled={!hydrated}
          className="gg-btn gg-btn-compact"
          onClick={() => {
            handleSnooze(60);
          }}
        >
          {strings.snooze1h}
        </button>
      </div>
    );

  // Resolve active-site override controls before rendering cards
  const siteKey = normalizeHostname(hostname);
  const currentSiteProfile: SiteProfile | undefined =
    siteKey && Object.hasOwn(settings.siteProfiles, siteKey)
      ? Reflect.get(settings.siteProfiles, siteKey)
      : undefined;

  const updateCurrentSiteProfile = (profile: SiteProfile): void => {
    if (!siteKey) return;
    const nextProfiles = { ...settings.siteProfiles };
    Reflect.set(nextProfiles, siteKey, profile);
    saveImmediate({ ...settings, siteProfiles: nextProfiles });
  };

  const clearCurrentSiteProfile = (): void => {
    if (!siteKey) return;
    const nextProfiles = { ...settings.siteProfiles };
    Reflect.deleteProperty(nextProfiles, siteKey);
    saveImmediate({ ...settings, siteProfiles: nextProfiles });
  };

  // Render dynamic command shortcut summary and local stats reset button
  const resetGlobalStats = (): void => {
    browser.runtime
      .sendMessage<{ type: string }, unknown>({ type: "resetStats" })
      .then((res) => {
        if (isValidStats(res)) setStats(res);
      })
      .catch(logFailure("resetStats"));
  };

  return (
    <main className="root" aria-busy={!hydrated}>
      <PopupHeader
        statusLabel={statusLabel}
        isInactiveHere={isInactiveHere}
        isPaused={isPaused}
        disabled={!hydrated}
        engine={engine}
        strings={strings}
        onRetryEngine={retry}
        onTogglePause={() => {
          saveImmediate({
            ...settings,
            status: isPaused ? "active" : "paused",
            snoozeUntilMs: 0,
          });
        }}
      />

      {renderSnoozeOrBanner()}

      {hostname ? (
        <ActiveSiteCard
          host={hostname}
          tabBlurred={visibleTabBlurred}
          tabConnected={tabState.connected}
          rescanDone={rescanFeedback}
          isWhitelisted={isWhitelisted}
          siteProfile={currentSiteProfile}
          disabled={!hydrated}
          strings={strings}
          onRescan={handleRescanPage}
          onToggleSite={() => {
            // Persist active-site whitelist change immediately on click
            saveImmediate({
              ...settings,
              whitelist: toggleWhitelistHost(settings.whitelist, hostname),
            });
          }}
          onUpdateSiteProfile={updateCurrentSiteProfile}
          onClearSiteProfile={clearCurrentSiteProfile}
        />
      ) : undefined}

      <StatsCard stats={stats} strings={strings} />

      <PresetsCard
        settings={settings}
        disabled={!hydrated}
        strings={strings}
        onImmediateChange={saveImmediate}
        onToggle={toggleBoolean}
      />

      <SlidersCard
        settings={settings}
        hydrating={!hydrated}
        strings={strings}
        onSlideChange={saveDebounced}
      />

      <AdvancedCard
        settings={settings}
        hydrating={!hydrated}
        resetDone={resetFeedback}
        strings={strings}
        onSlideChange={saveDebounced}
        onResetDefaults={() => {
          // Reset tuning defaults while preserving the user's skipped sites list
          saveImmediate({ ...DEFAULT_SETTINGS, whitelist: settings.whitelist });
          setResetFeedback(true);
          clearTimeout(resetTimerRef.current);
          resetTimerRef.current = setTimeout(() => {
            setResetFeedback(false);
          }, 900);
        }}
      />

      <WhitelistCard
        whitelist={settings.whitelist}
        disabled={!hydrated}
        strings={strings}
        onAdd={handleAddWhitelist}
        onRemove={(host) => {
          saveImmediate({
            ...settings,
            whitelist: toggleWhitelistHost(settings.whitelist, host),
          });
        }}
      />

      <footer className="gg-footer">
        <span>{shortcutSummary}</span>
        <button type="button" className="gg-btn" onClick={resetGlobalStats}>
          {strings.resetStats}
        </button>
      </footer>
    </main>
  );
}

export default App;
