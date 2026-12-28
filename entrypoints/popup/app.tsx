// Popup control center for GazeGuard settings, blur mode, whitelist, and live statistics.

import type { ReactElement } from "react";
import { useEffect, useRef, useState } from "react";

import {
  DEFAULT_SETTINGS,
  DEFAULT_STATS,
  SETTINGS_STORAGE_KEY,
} from "@/lib/constants.ts";
import {
  type BooleanSettingKey,
  getBooleanSetting,
  isHostnameWhitelisted,
  loadSettings,
  saveSettings,
  toggleWhitelistHost,
} from "@/lib/storage.ts";
import type { GazeGuardSettings, GazeGuardStats } from "@/lib/types.ts";

import "./app.css";
import {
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

async function fetchActiveHostname(): Promise<string> {
  const tabs = await browser.tabs.query({ active: true, currentWindow: true });
  const url = tabs[0]?.url;
  if (!url) return "";
  try {
    return new URL(url).hostname;
  } catch {
    return "";
  }
}

function isValidStats(value: unknown): value is GazeGuardStats {
  if (typeof value !== "object" || value === null) return false;
  const candidate = value as Partial<GazeGuardStats>;
  return (
    typeof candidate.scanned === "number" &&
    typeof candidate.blurred === "number"
  );
}

// Render the GazeGuard popup control panel with instant click persistence and live sync
function App(): ReactElement {
  const [settings, setSettings] = useState<GazeGuardSettings>(DEFAULT_SETTINGS);
  const [stats, setStats] = useState<GazeGuardStats>(DEFAULT_STATS);
  const [hostname, setHostname] = useState("");
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );

  useEffect(() => {
    loadSettings().then(setSettings).catch(logFailure("loadSettings"));
    fetchActiveHostname()
      .then(setHostname)
      .catch(logFailure("fetchActiveHostname"));

    const refreshStats = (): void => {
      void browser.runtime
        .sendMessage<{ type: string }, unknown>({ type: "getStats" })
        .then((res) => {
          if (isValidStats(res)) setStats(res);
        })
        .catch(logFailure("getStats"));
    };

    const handleStorageChange = (
      changes: Record<string, unknown>,
      areaName: string,
    ): void => {
      if (areaName === "sync" && Reflect.has(changes, SETTINGS_STORAGE_KEY)) {
        loadSettings().then(setSettings).catch(logFailure("loadSettings"));
      }
    };

    // Poll stats and stay in sync if Alt+G or context menus change settings
    refreshStats();
    browser.storage.onChanged.addListener(handleStorageChange);
    const intervalId = globalThis.setInterval(refreshStats, 1000);
    return () => {
      globalThis.clearInterval(intervalId);
      browser.storage.onChanged.removeListener(handleStorageChange);
    };
  }, []);

  // Save discrete button/toggle clicks immediately so closing the popup never loses them
  const saveImmediate = (next: GazeGuardSettings): void => {
    if (saveTimerRef.current !== undefined) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = undefined;
    }
    setSettings(next);
    saveSettings(next).catch(logFailure("saveSettings"));
  };

  // Debounce continuous slider drags to prevent excessive sync storage writes
  const saveDebounced = (next: GazeGuardSettings): void => {
    setSettings(next);
    if (saveTimerRef.current !== undefined) {
      clearTimeout(saveTimerRef.current);
    }
    saveTimerRef.current = setTimeout(() => {
      saveTimerRef.current = undefined;
      saveSettings(next).catch(logFailure("saveSettings"));
    }, 100);
  };

  const toggleBoolean = (key: BooleanSettingKey): void => {
    const current = getBooleanSetting(settings, key);
    saveImmediate({ ...settings, preset: "custom", [key]: !current });
  };

  const isWhitelisted =
    hostname.length > 0 && isHostnameWhitelisted(hostname, settings.whitelist);
  const isPaused = settings.status === "paused";
  let statusLabel = "Active";
  if (isPaused) {
    statusLabel = "Paused";
  } else if (isWhitelisted) {
    statusLabel = "Whitelisted";
  }

  // Render header, site toggle, stats, presets, sliders, advanced options, and whitelist
  return (
    <main className="root">
      <header className="gg-header">
        <div className="gg-brand">
          <h1 className="gg-title">GazeGuard</h1>
          <span
            className={`gg-pill ${isPaused || isWhitelisted ? "gg-pill-paused" : ""}`}
          >
            {statusLabel}
          </span>
        </div>
        <button
          type="button"
          className={`gg-btn ${isPaused ? "gg-btn-primary" : ""}`}
          onClick={() => {
            saveImmediate({
              ...settings,
              status: isPaused ? "active" : "paused",
            });
          }}
        >
          {isPaused ? "Resume" : "Pause"}
        </button>
      </header>

      {hostname ? (
        <section className="gg-card">
          <div className="gg-row">
            <span className="gg-host" title={hostname}>
              {hostname}
            </span>
            <button
              type="button"
              className="gg-btn"
              onClick={() => {
                saveImmediate({
                  ...settings,
                  whitelist: toggleWhitelistHost(settings.whitelist, hostname),
                });
              }}
            >
              {isWhitelisted ? "Enable Here" : "Skip Site"}
            </button>
          </div>
        </section>
      ) : undefined}

      <StatsCard stats={stats} />

      <PresetsCard
        settings={settings}
        onImmediateChange={saveImmediate}
        onToggle={toggleBoolean}
      />

      <SlidersCard settings={settings} onSlideChange={saveDebounced} />

      <AdvancedCard settings={settings} onSlideChange={saveDebounced} />

      <WhitelistCard
        whitelist={settings.whitelist}
        onRemove={(host) => {
          // Persist domain removal immediately so popup closure never drops it
          saveImmediate({
            ...settings,
            whitelist: toggleWhitelistHost(settings.whitelist, host),
          });
        }}
      />

      <footer className="gg-footer">
        <span>Alt+G: Pause • Alt+Click: Reveal</span>
        <button
          type="button"
          className="gg-btn"
          onClick={() => {
            // Reset persisted local scan and latency counters
            void browser.runtime
              .sendMessage<{ type: string }, unknown>({ type: "resetStats" })
              .then((res) => {
                if (isValidStats(res)) setStats(res);
              })
              .catch(logFailure("resetStats"));
          }}
        >
          Reset Stats
        </button>
      </footer>
    </main>
  );
}

// Export the root popup component for WXT React mounting
export default App;
