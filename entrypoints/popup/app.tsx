// Popup control center for GazeGuard settings, presets, and local statistics.

import type { ReactElement } from "react";
import { useEffect, useRef, useState } from "react";

import { DEFAULT_SETTINGS, DEFAULT_STATS } from "@/lib/constants.ts";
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
import { PresetsCard, SlidersCard, StatsCard } from "./components.tsx";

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

// Render the GazeGuard popup control panel
function App(): ReactElement {
  const [settings, setSettings] = useState<GazeGuardSettings>(DEFAULT_SETTINGS);
  const [stats, setStats] = useState<GazeGuardStats>(DEFAULT_STATS);
  const [hostname, setHostname] = useState("");

  useEffect(() => {
    void loadSettings().then(setSettings);
    void fetchActiveHostname().then(setHostname);
    const refreshStats = (): void => {
      void browser.runtime
        .sendMessage<{ type: string }, GazeGuardStats>({ type: "getStats" })
        .then((res) => {
          setStats(res);
        });
    };

    refreshStats();
    const intervalId = globalThis.setInterval(refreshStats, 1000);
    return () => {
      globalThis.clearInterval(intervalId);
    };
  }, []);

  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );

  const updateSettings = (next: GazeGuardSettings): void => {
    setSettings(next);
    if (saveTimerRef.current !== undefined) {
      clearTimeout(saveTimerRef.current);
    }
    saveTimerRef.current = setTimeout(() => {
      saveTimerRef.current = undefined;
      void saveSettings(next);
    }, 120);
  };

  // Flip a boolean setting and mark preset as custom
  const toggleBoolean = (key: BooleanSettingKey): void => {
    const current = getBooleanSetting(settings, key);
    updateSettings({ ...settings, preset: "custom", [key]: !current });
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

  // Render header, site toggle, stats, presets, sliders, and footer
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
            updateSettings({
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
                updateSettings({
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
        onChange={updateSettings}
        onToggle={toggleBoolean}
      />

      <SlidersCard settings={settings} onChange={updateSettings} />

      <footer className="gg-footer">
        <span>Alt+G: Pause • Alt+Click: Reveal</span>
        <button
          type="button"
          className="gg-btn"
          onClick={() => {
            // Reset persisted local scan and latency counters
            void browser.runtime
              .sendMessage<{ type: string }, GazeGuardStats>({
                type: "resetStats",
              })
              .then(setStats);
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
