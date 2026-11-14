// Reusable popup UI cards for statistics, presets, toggles, and sliders.

import type { ReactElement } from "react";

import {
  applyPreset,
  type BooleanSettingKey,
  getBooleanSetting,
} from "@/lib/storage.ts";
import type {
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
    { id: "balanced", label: "Balanced" },
    { id: "strict", label: "Strict" },
    { id: "nsfwOnly", label: "NSFW" },
  ];

// Render local scan, blur, cache hit-rate, and latency counters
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
          <div className="gg-stat-lbl">Latency</div>
        </div>
      </div>
    </section>
  );
}

// Render preset selector pills and detection/visual boolean toggles
export function PresetsCard({
  settings,
  onChange,
  onToggle,
}: Readonly<{
  settings: GazeGuardSettings;
  onChange: (next: GazeGuardSettings) => void;
  onToggle: (key: BooleanSettingKey) => void;
}>): ReactElement {
  return (
    <section className="gg-card">
      <div className="gg-presets">
        {PRESET_LIST.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`gg-preset-btn ${settings.preset === item.id ? "gg-preset-active" : ""}`}
            onClick={() => {
              onChange(applyPreset(settings, item.id));
            }}
          >
            {item.label}
          </button>
        ))}
        <span
          className={`gg-preset-btn ${settings.preset === "custom" ? "gg-preset-active" : ""}`}
          style={{ textAlign: "center" }}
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

// Render strictness and blur-radius sliders with live updates
export function SlidersCard({
  settings,
  onChange,
}: Readonly<{
  settings: GazeGuardSettings;
  onChange: (next: GazeGuardSettings) => void;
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
          onChange({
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
          onChange({
            ...settings,
            blurRadiusPx: Number(event.target.value),
          });
        }}
      />
    </section>
  );
}
