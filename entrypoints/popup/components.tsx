// Reusable popup UI cards for statistics, blur mode, presets, sliders, and whitelist management.

import type { ReactElement } from "react";

import {
  applyPreset,
  type BooleanSettingKey,
  getBooleanSetting,
} from "@/lib/storage.ts";
import type {
  BlurMode,
  DetectionPreset,
  GazeGuardSettings,
  GazeGuardStats,
} from "@/lib/types.ts";

// Boolean toggle descriptors rendered in the popup control grid
const TOGGLE_ITEMS: { key: BooleanSettingKey; label: string }[] = [
  { key: "blurFemaleFaces", label: "Female Faces" },
  { key: "blurMaleFaces", label: "Male Faces" },
  { key: "blurNsfw", label: "NSFW" },
  { key: "blurImages", label: "Images" },
  { key: "blurVideos", label: "Videos" },
  { key: "blurBackgrounds", label: "Backgrounds" },
  { key: "grayscale", label: "Grayscale" },
  { key: "blurryStart", label: "Blurry Start" },
  { key: "revealOnHover", label: "Hover Reveal" },
];

const PRESET_LIST: { id: Exclude<DetectionPreset, "custom">; label: string }[] =
  [
    { id: "balanced", label: "Modest" },
    { id: "strict", label: "Strict" },
    { id: "nsfwOnly", label: "NSFW" },
  ];

const BLUR_MODES: { id: BlurMode; label: string }[] = [
  { id: "full", label: "Full Blur (Zero-Leak)" },
  { id: "region", label: "Smart Region" },
];

// Render local scan, blur, cache hit-rate, and per-item latency counters
export function StatsCard({
  stats,
}: Readonly<{ stats: GazeGuardStats }>): ReactElement {
  const cacheRate =
    stats.scanned > 0
      ? `${String(Math.round((stats.cacheHits / stats.scanned) * 100))}%`
      : "0%";

  return (
    <section className="gg-card">
      <div className="gg-stats">
        <div>
          <div className="gg-stat-val">{stats.scanned}</div>
          <div className="gg-stat-lbl">Scanned</div>
        </div>
        <div>
          <div className="gg-stat-val">{stats.blurred}</div>
          <div className="gg-stat-lbl">Blurred</div>
        </div>
        <div>
          <div className="gg-stat-val">{cacheRate}</div>
          <div className="gg-stat-lbl">Cache</div>
        </div>
        <div>
          <div className="gg-stat-val">{stats.avgLatencyMs}ms</div>
          <div className="gg-stat-lbl">Avg / Item</div>
        </div>
      </div>
    </section>
  );
}

// Render blur mode segmented selector, preset pills, and detection/visual toggles
export function PresetsCard({
  settings,
  onImmediateChange,
  onToggle,
}: Readonly<{
  settings: GazeGuardSettings;
  onImmediateChange: (next: GazeGuardSettings) => void;
  onToggle: (key: BooleanSettingKey) => void;
}>): ReactElement {
  return (
    <section className="gg-card">
      <div className="gg-modes">
        {BLUR_MODES.map((mode) => (
          <button
            key={mode.id}
            type="button"
            className={`gg-preset-btn ${settings.blurMode === mode.id ? "gg-preset-active" : ""}`}
            onClick={() => {
              onImmediateChange({ ...settings, blurMode: mode.id });
            }}
          >
            {mode.label}
          </button>
        ))}
      </div>

      <div className="gg-presets">
        {PRESET_LIST.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`gg-preset-btn ${settings.preset === item.id ? "gg-preset-active" : ""}`}
            onClick={() => {
              onImmediateChange(applyPreset(settings, item.id));
            }}
          >
            {item.label}
          </button>
        ))}
        <span
          className={`gg-preset-btn gg-preset-badge ${settings.preset === "custom" ? "gg-preset-active" : ""}`}
        >
          Custom
        </span>
      </div>

      <div className="gg-grid">
        {TOGGLE_ITEMS.map((item) => (
          <label key={item.key} className="gg-check">
            <input
              type="checkbox"
              checked={getBooleanSetting(settings, item.key)}
              onChange={() => {
                onToggle(item.key);
              }}
            />
            <span>{item.label}</span>
          </label>
        ))}
      </div>
    </section>
  );
}

// Render core strictness and blur-radius sliders with live updates
export function SlidersCard({
  settings,
  onSlideChange,
}: Readonly<{
  settings: GazeGuardSettings;
  onSlideChange: (next: GazeGuardSettings) => void;
}>): ReactElement {
  return (
    <section className="gg-card">
      <label className="gg-slider-label" htmlFor="gg-strictness">
        <span>Strictness</span>
        <span>{Math.round(settings.strictness * 100)}%</span>
      </label>
      <input
        id="gg-strictness"
        type="range"
        min="0.1"
        max="1"
        step="0.05"
        value={settings.strictness}
        className="gg-slider"
        onChange={(event) => {
          onSlideChange({
            ...settings,
            preset: "custom",
            strictness: Number(event.target.value),
          });
        }}
      />

      <label className="gg-slider-label" htmlFor="gg-blur-radius">
        <span>Blur Radius</span>
        <span>{settings.blurRadiusPx}px</span>
      </label>
      <input
        id="gg-blur-radius"
        type="range"
        min="6"
        max="48"
        step="2"
        value={settings.blurRadiusPx}
        className="gg-slider"
        onChange={(event) => {
          // Update blur radius immediately without altering preset
          onSlideChange({
            ...settings,
            blurRadiusPx: Number(event.target.value),
          });
        }}
      />
    </section>
  );
}

// Collapsible advanced tuning sliders for video sampling rate, hover delay, and minimum media size
export function AdvancedCard({
  settings,
  onSlideChange,
}: Readonly<{
  settings: GazeGuardSettings;
  onSlideChange: (next: GazeGuardSettings) => void;
}>): ReactElement {
  return (
    <details className="gg-card gg-details">
      <summary className="gg-summary">Advanced Tuning</summary>
      <div className="gg-details-body">
        <label className="gg-slider-label" htmlFor="gg-video-fps">
          <span>Video Scan Rate</span>
          <span>{settings.maxVideoFps} fps</span>
        </label>
        <input
          id="gg-video-fps"
          type="range"
          min="2"
          max="24"
          step="2"
          value={settings.maxVideoFps}
          className="gg-slider"
          onChange={(event) => {
            onSlideChange({
              ...settings,
              maxVideoFps: Number(event.target.value),
            });
          }}
        />

        <label className="gg-slider-label" htmlFor="gg-hover-delay">
          <span>Hover Reveal Delay</span>
          <span>{settings.hoverDelayMs}ms</span>
        </label>
        <input
          id="gg-hover-delay"
          type="range"
          min="0"
          max="2000"
          step="100"
          value={settings.hoverDelayMs}
          className="gg-slider"
          onChange={(event) => {
            // Update hover reveal delay without altering the active detection preset
            onSlideChange({
              ...settings,
              hoverDelayMs: Number(event.target.value),
            });
          }}
        />

        <label className="gg-slider-label" htmlFor="gg-min-size">
          <span>Min Media Size</span>
          <span>{settings.minMediaSizePx}px</span>
        </label>
        <input
          id="gg-min-size"
          type="range"
          min="16"
          max="160"
          step="8"
          value={settings.minMediaSizePx}
          className="gg-slider"
          onChange={(event) => {
            onSlideChange({
              ...settings,
              preset: "custom",
              minMediaSizePx: Number(event.target.value),
            });
          }}
        />
      </div>
    </details>
  );
}

// Collapsible whitelist manager allowing one-click removal of skipped domains
export function WhitelistCard({
  whitelist,
  onRemove,
}: Readonly<{
  whitelist: readonly string[];
  onRemove: (host: string) => void;
}>): ReactElement | undefined {
  if (whitelist.length === 0) return undefined;

  return (
    <details className="gg-card gg-details">
      <summary className="gg-summary">
        Skipped Sites ({whitelist.length})
      </summary>
      <div className="gg-whitelist">
        {whitelist.map((host) => (
          <div key={host} className="gg-row">
            <span className="gg-host" title={host}>
              {host}
            </span>
            <button
              type="button"
              className="gg-btn gg-btn-compact"
              onClick={() => {
                onRemove(host);
              }}
            >
              Remove
            </button>
          </div>
        ))}
      </div>
    </details>
  );
}
