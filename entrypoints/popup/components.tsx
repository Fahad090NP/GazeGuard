// Reusable popup UI cards for active site, statistics, blur styles, presets, sliders, and whitelist.

import type { ReactElement } from "react";
import { useState } from "react";

import {
  BLUR_MODES,
  BLUR_STYLES,
  PRESET_LIST,
  type SliderDescriptor,
  SLIDER_DESCRIPTORS,
  TOGGLE_ITEMS,
  UI_TEXT,
} from "@/lib/config.ts";
import {
  applyPreset,
  type BooleanSettingKey,
  getBooleanSetting,
} from "@/lib/storage.ts";
import type { GazeGuardSettings, GazeGuardStats } from "@/lib/types.ts";
import { cx } from "@/lib/ui.ts";

// Format large counters compactly so 5+ digit values never break the 4-column stats grid
function formatCompactCount(value: number): string {
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 10_000) return `${String(Math.round(value / 1000))}k`;
  if (value >= 1000) return `${(value / 1000).toFixed(1)}k`;
  return String(value);
}

// Render one labeled range input driven by a canonical slider descriptor
function SliderRow({
  descriptor,
  value,
  disabled,
  onChange,
}: Readonly<{
  descriptor: SliderDescriptor;
  value: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}>): ReactElement {
  return (
    <div className={cx("gg-slider-row", disabled && "gg-control-disabled")}>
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
        disabled={disabled}
        className="gg-slider"
        onChange={(event) => {
          onChange(Number(event.target.value));
        }}
      />
    </div>
  );
}

function renderHostSubtitle(
  tabConnected: boolean,
  tabBlurred: number,
): ReactElement | undefined {
  if (!tabConnected) {
    return <span className="gg-host-warn">{UI_TEXT.reloadHint}</span>;
  }
  if (tabBlurred > 0) {
    return (
      <span className="gg-host-sub">
        {tabBlurred} {UI_TEXT.pageBlurred}
      </span>
    );
  }
  return undefined;
}

// Active-tab host bar with blurred counter, reload/rescan trigger, and Skip Site toggle
export function ActiveSiteCard({
  host,
  tabBlurred,
  tabConnected,
  rescanDone,
  isWhitelisted,
  onRescan,
  onToggleSite,
}: Readonly<{
  host: string;
  tabBlurred: number;
  tabConnected: boolean;
  rescanDone: boolean;
  isWhitelisted: boolean;
  onRescan: () => void;
  onToggleSite: () => void;
}>): ReactElement {
  let actionLabel: string = UI_TEXT.rescanPage;
  if (!tabConnected) {
    actionLabel = UI_TEXT.reloadTab;
  } else if (rescanDone) {
    actionLabel = UI_TEXT.rescanDone;
  }

  return (
    <section className="gg-card">
      <div className="gg-row">
        <div className="gg-host-meta">
          <span className="gg-host" title={host}>
            {host}
          </span>
          {renderHostSubtitle(tabConnected, tabBlurred)}
        </div>
        <div className="gg-row-actions">
          <button
            type="button"
            className="gg-btn gg-btn-compact"
            onClick={onRescan}
          >
            {actionLabel}
          </button>
          <button
            type="button"
            className="gg-btn gg-btn-compact"
            onClick={onToggleSite}
          >
            {isWhitelisted ? UI_TEXT.enableHere : UI_TEXT.skipSite}
          </button>
        </div>
      </div>
    </section>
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
  const latencyLabel =
    stats.scanned > 0 && stats.avgLatencyMs === 0
      ? "<1ms"
      : `${String(stats.avgLatencyMs)}ms`;

  const entries = [
    { label: UI_TEXT.statScanned, value: formatCompactCount(stats.scanned) },
    { label: UI_TEXT.statBlurred, value: formatCompactCount(stats.blurred) },
    { label: UI_TEXT.statCache, value: cacheRate },
    { label: UI_TEXT.statAvgLatency, value: latencyLabel },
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

// Render blur mode, blur style, preset pills, and coupled detection/visual toggles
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
            aria-pressed={settings.blurMode === mode.id}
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

      <div className="gg-styles">
        {BLUR_STYLES.map((style) => (
          <button
            key={style.id}
            type="button"
            aria-pressed={settings.blurStyle === style.id}
            className={cx(
              "gg-preset-btn",
              settings.blurStyle === style.id && "gg-preset-active",
            )}
            onClick={() => {
              // Persist blur style change immediately without resetting the active preset
              onImmediateChange({ ...settings, blurStyle: style.id });
            }}
          >
            {style.label}
          </button>
        ))}
      </div>

      <div className="gg-presets">
        {PRESET_LIST.map((item) => (
          <button
            key={item.id}
            type="button"
            aria-pressed={settings.preset === item.id}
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

      <ToggleGrid settings={settings} onToggle={onToggle} />
    </section>
  );
}

// Render two-column feature toggles with coupled disabled states
function ToggleGrid({
  settings,
  onToggle,
}: Readonly<{
  settings: GazeGuardSettings;
  onToggle: (key: BooleanSettingKey) => void;
}>): ReactElement {
  return (
    <div className="gg-grid">
      {TOGGLE_ITEMS.map((item) => {
        const disabled = item.key === "blurBackgrounds" && !settings.blurImages;
        return (
          <label
            key={item.key}
            className={cx("gg-check", disabled && "gg-control-disabled")}
          >
            <input
              type="checkbox"
              checked={getBooleanSetting(settings, item.key)}
              disabled={disabled}
              onChange={() => {
                onToggle(item.key);
              }}
            />
            <span>{item.label}</span>
          </label>
        );
      })}
    </div>
  );
}

function isSliderDisabled(
  key: SliderDescriptor["key"],
  settings: GazeGuardSettings,
): boolean {
  if (key === "maxVideoFps") return !settings.blurVideos;
  if (key === "hoverDelayMs") return !settings.revealOnHover;
  return false;
}

// Render slider groups from the canonical descriptor table with coupled disabled states
function SliderGroupCard({
  settings,
  group,
  resetDone,
  onSlideChange,
  onResetDefaults,
}: Readonly<{
  settings: GazeGuardSettings;
  group: "core" | "advanced";
  resetDone?: boolean;
  onSlideChange: (next: GazeGuardSettings) => void;
  onResetDefaults?: () => void;
}>): ReactElement {
  const sliders = SLIDER_DESCRIPTORS.filter(
    (descriptor) => descriptor.group === group,
  );
  const content = sliders.map((descriptor) => (
    <SliderRow
      key={descriptor.id}
      descriptor={descriptor}
      value={settings[descriptor.key]}
      disabled={isSliderDisabled(descriptor.key, settings)}
      onChange={(value) => {
        onSlideChange({
          ...settings,
          ...(descriptor.resetsPreset ? { preset: "custom" } : {}),
          [descriptor.key]: value,
        });
      }}
    />
  ));

  // Wrap advanced controls in a collapsible disclosure with a one-click reset action
  if (group !== "advanced") {
    return <section className="gg-card">{content}</section>;
  }
  return (
    <details className="gg-card gg-details">
      <summary className="gg-summary">{UI_TEXT.advancedTuning}</summary>
      <div className="gg-details-body">
        {content}
        {onResetDefaults ? (
          <button
            type="button"
            className="gg-btn gg-btn-compact gg-reset-btn"
            onClick={onResetDefaults}
          >
            {resetDone ? UI_TEXT.resetDone : UI_TEXT.resetDefaults}
          </button>
        ) : undefined}
      </div>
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
  resetDone,
  onSlideChange,
  onResetDefaults,
}: Readonly<{
  settings: GazeGuardSettings;
  resetDone: boolean;
  onSlideChange: (next: GazeGuardSettings) => void;
  onResetDefaults: () => void;
}>): ReactElement {
  return (
    <SliderGroupCard
      settings={settings}
      group="advanced"
      resetDone={resetDone}
      onSlideChange={onSlideChange}
      onResetDefaults={onResetDefaults}
    />
  );
}

// Always-available collapsible whitelist manager with manual entry validation and one-click removal
export function WhitelistCard({
  whitelist,
  onAdd,
  onRemove,
}: Readonly<{
  whitelist: readonly string[];
  onAdd: (host: string) => "added" | "exists" | "invalid";
  onRemove: (host: string) => void;
}>): ReactElement {
  const [draft, setDraft] = useState("");
  const [feedback, setFeedback] = useState("");

  return (
    <details className="gg-card gg-details">
      <summary className="gg-summary">
        {UI_TEXT.skippedSites} ({whitelist.length})
      </summary>
      <form
        className="gg-whitelist-form"
        onSubmit={(event) => {
          // Normalize pasted URLs or raw hostnames before persisting to whitelist
          event.preventDefault();
          const outcome = onAdd(draft);
          if (outcome === "added") {
            setDraft("");
            setFeedback("");
            return;
          }
          setFeedback(
            outcome === "exists"
              ? UI_TEXT.siteAlreadyAdded
              : UI_TEXT.siteInvalid,
          );
        }}
      >
        <input
          type="text"
          value={draft}
          placeholder={UI_TEXT.addSitePlaceholder}
          aria-label={UI_TEXT.skippedSites}
          className="gg-input"
          onChange={(event) => {
            setDraft(event.target.value);
            if (feedback) setFeedback("");
          }}
        />
        <button type="submit" className="gg-btn gg-btn-compact">
          {UI_TEXT.addSite}
        </button>
      </form>
      {feedback ? (
        <div className="gg-field-hint" role="alert">
          {feedback}
        </div>
      ) : undefined}
      {whitelist.length > 0 ? (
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
                {UI_TEXT.remove}
              </button>
            </div>
          ))}
        </div>
      ) : undefined}
    </details>
  );
}
