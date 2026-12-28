// Reusable popup UI cards for statistics, blur mode, presets, sliders, and whitelist management.

import type { ReactElement } from "react";

import {
  BLUR_MODES,
  type SliderDescriptor,
  SLIDER_DESCRIPTORS,
  TOGGLE_ITEMS,
  PRESET_LIST,
  UI_TEXT,
} from "@/lib/config.ts";
import {
  applyPreset,
  type BooleanSettingKey,
  getBooleanSetting,
} from "@/lib/storage.ts";
import type { GazeGuardSettings, GazeGuardStats } from "@/lib/types.ts";
import { cx } from "@/lib/ui.ts";

// Render one labeled range input driven by a canonical slider descriptor
function SliderRow({
  descriptor,
  value,
  onChange,
}: Readonly<{
  descriptor: SliderDescriptor;
  value: number;
  onChange: (value: number) => void;
}>): ReactElement {
  return (
    <>
      <label className="gg-slider-label" htmlFor={descriptor.id}>
        <span>{descriptor.label}</span>
        <span>{descriptor.format(value)}</span>
      </label>
      <input
        id={descriptor.id}
        type="range"
        min={descriptor.min}
        max={descriptor.max}
        step={descriptor.step}
        value={value}
        className="gg-slider"
        onChange={(event) => {
          onChange(Number(event.target.value));
        }}
      />
    </>
  );
}

// Shared host row used by both the active-site card and whitelist entries
export function HostRow({
  host,
  buttonLabel,
  onClick,
}: Readonly<{
  host: string;
  buttonLabel: string;
  onClick: () => void;
}>): ReactElement {
  return (
    <div className="gg-row">
      <span className="gg-host" title={host}>
        {host}
      </span>
      <button type="button" className="gg-btn gg-btn-compact" onClick={onClick}>
        {buttonLabel}
      </button>
    </div>
  );
}

// Render local scan, blur, cache hit-rate, and per-item latency counters
export function StatsCard({
  stats,
}: Readonly<{ stats: GazeGuardStats }>): ReactElement {
  const cacheRate =
    stats.scanned > 0
      ? `${String(Math.round((stats.cacheHits / stats.scanned) * 100))}%`
      : "0%";

  const entries = [
    { label: UI_TEXT.statScanned, value: String(stats.scanned) },
    { label: UI_TEXT.statBlurred, value: String(stats.blurred) },
    { label: UI_TEXT.statCache, value: cacheRate },
    { label: UI_TEXT.statAvgLatency, value: `${String(stats.avgLatencyMs)}ms` },
  ];

  return (
    <section className="gg-card">
      <div className="gg-stats">
        {entries.map((entry) => (
          <div key={entry.label}>
            <div className="gg-stat-val">{entry.value}</div>
            <div className="gg-stat-lbl">{entry.label}</div>
          </div>
        ))}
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
            className={cx(
              "gg-preset-btn",
              settings.blurMode === mode.id && "gg-preset-active",
            )}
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
            className={cx(
              "gg-preset-btn",
              settings.preset === item.id && "gg-preset-active",
            )}
            onClick={() => {
              onImmediateChange(applyPreset(settings, item.id));
            }}
          >
            {item.label}
          </button>
        ))}
        <span
          className={cx(
            "gg-preset-btn",
            "gg-preset-badge",
            settings.preset === "custom" && "gg-preset-active",
          )}
        >
          {UI_TEXT.customPreset}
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

// Render slider groups from the canonical descriptor table
function SliderGroupCard({
  settings,
  group,
  onSlideChange,
}: Readonly<{
  settings: GazeGuardSettings;
  group: "core" | "advanced";
  onSlideChange: (next: GazeGuardSettings) => void;
}>): ReactElement {
  const sliders = SLIDER_DESCRIPTORS.filter(
    (descriptor) => descriptor.group === group,
  );
  const content = sliders.map((descriptor) => (
    <SliderRow
      key={descriptor.id}
      descriptor={descriptor}
      value={settings[descriptor.key]}
      onChange={(value) => {
        onSlideChange({
          ...settings,
          ...(descriptor.resetsPreset ? { preset: "custom" } : {}),
          [descriptor.key]: value,
        });
      }}
    />
  ));

  if (group !== "advanced") {
    return <section className="gg-card">{content}</section>;
  }
  return (
    <details className="gg-card gg-details">
      <summary className="gg-summary">{UI_TEXT.advancedTuning}</summary>
      <div className="gg-details-body">{content}</div>
    </details>
  );
}

export function SlidersCard({
  settings,
  onSlideChange,
}: Readonly<{
  settings: GazeGuardSettings;
  onSlideChange: (next: GazeGuardSettings) => void;
}>): ReactElement {
  return (
    <SliderGroupCard
      settings={settings}
      group="core"
      onSlideChange={onSlideChange}
    />
  );
}

export function AdvancedCard({
  settings,
  onSlideChange,
}: Readonly<{
  settings: GazeGuardSettings;
  onSlideChange: (next: GazeGuardSettings) => void;
}>): ReactElement {
  return (
    <SliderGroupCard
      settings={settings}
      group="advanced"
      onSlideChange={onSlideChange}
    />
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
        {UI_TEXT.skippedSites} ({whitelist.length})
      </summary>
      <div className="gg-whitelist">
        {whitelist.map((host) => (
          <HostRow
            key={host}
            host={host}
            buttonLabel={UI_TEXT.remove}
            onClick={() => {
              onRemove(host);
            }}
          />
        ))}
      </div>
    </details>
  );
}
