// Popup control center for GazeGuard settings, blur styles, engine status, and live statistics.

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
  type BooleanSettingKey,
  getBooleanSetting,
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

// Surface popup promise failures instead of dropping them silently
const logFailure =
  (label: string) =>
  (error: unknown): void => {
    console.warn(`popup: ${label} failed`, error);
  };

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

function formatEngineLabel(engine: EngineStatus | undefined): string {
  if (!engine || engine.status === "loading") return UI_TEXT.engineLoading;
  if (engine.status === "error") return UI_TEXT.engineError;
  return engine.backend === "webgpu"
    ? UI_TEXT.engineWebGpu
    : UI_TEXT.engineWasm;
}

function resolveStatusLabel(isPaused: boolean, isWhitelisted: boolean): string {
  if (isPaused) return UI_TEXT.statusPaused;
  if (isWhitelisted) return UI_TEXT.statusWhitelisted;
  return UI_TEXT.statusActive;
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

// Poll offscreen engine status while models are warming so the badge transitions live
function useEngineStatus(): EngineStatus | undefined {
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

  return engine;
}

function PopupHeader({
  statusLabel,
  isInactiveHere,
  isPaused,
  engine,
  onTogglePause,
}: Readonly<{
  statusLabel: string;
  isInactiveHere: boolean;
  isPaused: boolean;
  engine: EngineStatus | undefined;
  onTogglePause: () => void;
}>): ReactElement {
  return (
    <header className="gg-header">
      <div className="gg-brand">
        <h1 className="gg-title">{UI_TEXT.appName}</h1>
        <span className={cx("gg-pill", isInactiveHere && "gg-pill-paused")}>
          {statusLabel}
        </span>
        <span
          className={cx(
            "gg-pill",
            "gg-pill-engine",
            engine?.status === "error" && "gg-pill-paused",
          )}
        >
          {formatEngineLabel(engine)}
        </span>
      </div>
      <button
        type="button"
        className={cx("gg-btn", isPaused && "gg-btn-primary")}
        onClick={onTogglePause}
      >
        {isPaused ? UI_TEXT.resume : UI_TEXT.pause}
      </button>
    </header>
  );
}

// Render the GazeGuard popup control panel with instant click persistence and storage-driven sync
function App(): ReactElement {
  const [settings, setSettings] = useState<GazeGuardSettings>(DEFAULT_SETTINGS);
  const [hydrated, setHydrated] = useState(false);
  const [stats, setStats] = useState<GazeGuardStats>(DEFAULT_STATS);
  const engine = useEngineStatus();
  const [activeTab, setActiveTab] = useState<ActiveTabInfo>({
    tabId: undefined,
    hostname: "",
  });
  const [tabState, setTabState] = useState<TabProbeResult>({
    connected: true,
    blurred: 0,
  });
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

  useEffect(() => {
    // Hydrate settings, global stats, and active-tab blur count before accepting writes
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
      if (draft) {
        pendingDraftRef.current = undefined;
        saveSettings(draft).catch(logFailure("saveSettings"));
      }
    };

    // React to live settings and stats writes and flush pending slider drags if popup closes early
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

  // Save discrete button/toggle clicks immediately once initial settings hydration finishes
  const saveImmediate = (next: GazeGuardSettings): void => {
    if (!hydratedRef.current) return;
    if (saveTimerRef.current !== undefined) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = undefined;
    }
    pendingDraftRef.current = undefined;
    setSettings(next);
    saveSettings(next).catch(logFailure("saveSettings"));
  };

  // Debounce continuous slider drags to prevent excessive sync storage writes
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
    if (settings.whitelist.includes(clean)) return "exists";
    saveImmediate({ ...settings, whitelist: [...settings.whitelist, clean] });
    return "added";
  };

  // Trigger a frame-0 rescan or reload disconnected pre-install tabs cleanly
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

  // Compute derived status flags once to keep header pills and active-site counters consistent
  const hostname = activeTab.hostname;
  const isWhitelisted =
    hostname.length > 0 && isHostnameWhitelisted(hostname, settings.whitelist);
  const isPaused = settings.status === "paused";
  const isInactiveHere = isPaused || isWhitelisted;
  const statusLabel = resolveStatusLabel(isPaused, isWhitelisted);
  const visibleTabBlurred = isInactiveHere ? 0 : tabState.blurred;

  return (
    <main className="root" aria-busy={!hydrated}>
      <PopupHeader
        statusLabel={statusLabel}
        isInactiveHere={isInactiveHere}
        isPaused={isPaused}
        engine={engine}
        onTogglePause={() => {
          saveImmediate({
            ...settings,
            status: isPaused ? "active" : "paused",
          });
        }}
      />

      {isPaused ? (
        <div className="gg-banner-paused" role="status">
          {UI_TEXT.pausedBanner}
        </div>
      ) : undefined}

      {hostname ? (
        <ActiveSiteCard
          host={hostname}
          tabBlurred={visibleTabBlurred}
          tabConnected={tabState.connected}
          rescanDone={rescanFeedback}
          isWhitelisted={isWhitelisted}
          onRescan={handleRescanPage}
          onToggleSite={() => {
            // Persist active-site whitelist change immediately on button click
            saveImmediate({
              ...settings,
              whitelist: toggleWhitelistHost(settings.whitelist, hostname),
            });
          }}
        />
      ) : undefined}

      <StatsCard stats={stats} />

      <PresetsCard
        settings={settings}
        onImmediateChange={saveImmediate}
        onToggle={toggleBoolean}
      />

      <SlidersCard settings={settings} onSlideChange={saveDebounced} />

      <AdvancedCard
        settings={settings}
        resetDone={resetFeedback}
        onSlideChange={saveDebounced}
        onResetDefaults={() => {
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
        onAdd={handleAddWhitelist}
        onRemove={(host) => {
          // Persist domain removal immediately so popup closure never drops it
          saveImmediate({
            ...settings,
            whitelist: toggleWhitelistHost(settings.whitelist, host),
          });
        }}
      />

      <footer className="gg-footer">
        <span>{UI_TEXT.shortcuts}</span>
        <button
          type="button"
          className="gg-btn"
          onClick={() => {
            // Reset persisted local scan and latency counters
            browser.runtime
              .sendMessage<{ type: string }, unknown>({ type: "resetStats" })
              .then((res) => {
                if (isValidStats(res)) setStats(res);
              })
              .catch(logFailure("resetStats"));
          }}
        >
          {UI_TEXT.resetStats}
        </button>
      </footer>
    </main>
  );
}

// Export the root popup component for WXT React mounting
export default App;
