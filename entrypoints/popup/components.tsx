// Reusable localized popup UI cards with tooltips, accessibility, and coupled disabled states.

import type { ReactElement } from "react";
import { useState } from "react";

import {
  BLUR_MODES,
  BLUR_STYLES,
  PRESET_LIST,
  type SliderDescriptor,
  SLIDER_DESCRIPTORS,
  TOGGLE_ITEMS,
} from "@/lib/config.ts";
import type { LocalizedStrings } from "@/lib/i18n.ts";
import {
  applyPreset,
  type BooleanSettingKey,
  getBooleanSetting,
} from "@/lib/storage.ts";
import type {
  BlurMode,
  BlurStyle,
  DetectionPreset,
  GazeGuardSettings,
  GazeGuardStats,
  SiteProfile,
} from "@/lib/types.ts";
import { cx } from "@/lib/ui.ts";

// Format large counters compactly so 5+ digit values never break the 4-column stats grid
function formatCompactCount(value: number): string {
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 10_000) return `${String(Math.round(value / 1000))}k`;
  if (value >= 1000) return `${(value / 1000).toFixed(1)}k`;
  return String(value);
}

function getSliderLabel(
  key: SliderDescriptor["key"],
  strings: LocalizedStrings,
): string {
  switch (key) {
    case "strictness": {
      return strings.labelStrictness;
    }
    case "blurRadiusPx": {
      return strings.labelBlurRadius;
    }
    case "maxVideoFps": {
      return strings.labelVideoFps;
    }
    case "hoverDelayMs": {
      return strings.labelHoverDelay;
    }
    case "minMediaSizePx": {
      return strings.labelMinSize;
    }
  }
}

function getSliderTip(
  key: SliderDescriptor["key"],
  strings: LocalizedStrings,
): string | undefined {
  if (key === "strictness") return strings.tipStrictness;
  if (key === "minMediaSizePx") return strings.tipMinSize;
  if (key === "maxVideoFps") return strings.tipVideoFps;
  return undefined;
}

function getModeText(
  mode: BlurMode,
  strings: LocalizedStrings,
): { label: string; tip: string } {
  return mode === "full"
    ? { label: strings.modeFull, tip: strings.tipModeFull }
    : { label: strings.modeRegion, tip: strings.tipModeRegion };
}

function getStyleLabel(style: BlurStyle, strings: LocalizedStrings): string {
  if (style === "darkBlur") return strings.styleDarkBlur;
  if (style === "solid") return strings.styleSolid;
  return strings.styleBlur;
}

function getPresetLabel(
  preset: Exclude<DetectionPreset, "custom">,
  strings: LocalizedStrings,
): string {
  if (preset === "strict") return strings.presetStrict;
  if (preset === "nsfwOnly") return strings.presetNsfw;
  return strings.presetModest;
}

// Format slider accessible value text and tooltip hints
function SliderRow({
  descriptor,
  strings,
  value,
  disabled,
  onChange,
}: Readonly<{
  descriptor: SliderDescriptor;
  strings: LocalizedStrings;
  value: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}>): ReactElement {
  const formatted = descriptor.format(value);
  return (
    <div
      className={cx("gg-slider-row", disabled && "gg-control-disabled")}
      title={getSliderTip(descriptor.key, strings)}
    >
      <div className="gg-slider-label">
        <span>{getSliderLabel(descriptor.key, strings)}</span>
        <span>{formatted}</span>
      </div>
      <input
        id={descriptor.id}
        type="range"
        min={descriptor.min}
        max={descriptor.max}
        step={descriptor.step}
        value={value}
        aria-label={getSliderLabel(descriptor.key, strings)}
        aria-valuetext={formatted}
        disabled={disabled}
        className="gg-slider"
        onChange={(event) => {
          onChange(Number(event.target.value));
        }}
      />
    </div>
  );
}

// Display a warning hint for disconnected tabs or the live active-tab blur count
function renderHostSubtitle(
  tabConnected: boolean,
  tabBlurred: number,
  strings: LocalizedStrings,
): ReactElement | undefined {
  if (!tabConnected) {
    return <span className="gg-host-warn">{strings.reloadHint}</span>;
  }
  if (tabBlurred > 0) {
    return (
      <span className="gg-host-sub">
        {tabBlurred} {strings.pageBlurred}
      </span>
    );
  }
  return undefined;
}

// Compact per-site mode/style/strictness override controls inside ActiveSiteCard
function SiteRuleControls({
  profile,
  disabled,
  strings,
  onUpdate,
  onClear,
}: Readonly<{
  profile: SiteProfile | undefined;
  disabled: boolean;
  strings: LocalizedStrings;
  onUpdate: (next: SiteProfile) => void;
  onClear: () => void;
}>): ReactElement {
  const hasOverride = Boolean(profile && Object.keys(profile).length > 0);
  const [open, setOpen] = useState(hasOverride);
  return (
    <details
      className="gg-details"
      open={open}
      onToggle={(event) => {
        setOpen(event.currentTarget.open);
      }}
    >
      <summary className="gg-summary">
        {strings.siteOverride}
        {hasOverride ? " •" : ""}
      </summary>
      <div
        className="gg-site-rule-row"
        role="radiogroup"
        aria-label={strings.siteOverride}
      >
        <button
          type="button"
          role="radio"
          disabled={disabled}
          aria-checked={profile?.blurMode === "full"}
          className={cx(
            "gg-btn",
            "gg-btn-compact",
            profile?.blurMode === "full" && "gg-preset-active",
          )}
          onClick={() => {
            if (profile?.blurMode === "full") onClear();
            else onUpdate({ ...profile, blurMode: "full" });
          }}
        >
          {strings.modeFull}
        </button>
        <button
          type="button"
          role="radio"
          disabled={disabled}
          aria-checked={profile?.blurMode === "region"}
          className={cx(
            "gg-btn",
            "gg-btn-compact",
            profile?.blurMode === "region" && "gg-preset-active",
          )}
          onClick={() => {
            if (profile?.blurMode === "region") onClear();
            else onUpdate({ ...profile, blurMode: "region" });
          }}
        >
          {strings.modeRegion}
        </button>
        {hasOverride ? (
          <button
            type="button"
            disabled={disabled}
            className="gg-btn gg-btn-compact"
            onClick={onClear}
          >
            {strings.clearOverride}
          </button>
        ) : undefined}
      </div>
    </details>
  );
}

// Active-tab host bar with blurred counter, reload/rescan trigger, Skip Site, and per-site rules

// Reflect disconnected tabs and completed rescans in the action label

export function ActiveSiteCard({
  host,
  tabBlurred,
  tabConnected,
  rescanDone,
  isWhitelisted,
  siteProfile,
  disabled,
  strings,
  onRescan,
  onToggleSite,
  onUpdateSiteProfile,
  onClearSiteProfile,
}: Readonly<{
  host: string;
  tabBlurred: number;
  tabConnected: boolean;
  rescanDone: boolean;
  isWhitelisted: boolean;
  siteProfile: SiteProfile | undefined;
  disabled: boolean;
  strings: LocalizedStrings;
  onRescan: () => void;
  onToggleSite: () => void;
  onUpdateSiteProfile: (next: SiteProfile) => void;
  onClearSiteProfile: () => void;
}>): ReactElement {
  let actionLabel = strings.rescanPage;
  if (!tabConnected) {
    actionLabel = strings.reloadTab;
  } else if (rescanDone) {
    actionLabel = strings.rescanDone;
  }

  // Surface the active host, live blur count, and per-site controls
  return (
    <section className="gg-card">
      <div className="gg-row">
        <div className="gg-host-meta">
          <span className="gg-host" title={host}>
            {host}
          </span>
          {renderHostSubtitle(tabConnected, tabBlurred, strings)}
        </div>
        <div className="gg-row-actions">
          <button
            type="button"
            className="gg-btn gg-btn-compact"
            disabled={disabled}
            onClick={onRescan}
          >
            {actionLabel}
          </button>
          <span role="status" aria-live="polite" className="gg-sr-only">
            {actionLabel}
          </span>
          <button
            type="button"
            className="gg-btn gg-btn-compact"
            disabled={disabled}
            onClick={onToggleSite}
          >
            {isWhitelisted ? strings.enableHere : strings.skipSite}
          </button>
        </div>
      </div>
      {isWhitelisted ? undefined : (
        <SiteRuleControls
          key={host}
          profile={siteProfile}
          disabled={disabled}
          strings={strings}
          onUpdate={onUpdateSiteProfile}
          onClear={onClearSiteProfile}
        />
      )}
    </section>
  );
}

// Render local scan, blur, cache hit-rate, and per-item latency counters
export function StatsCard({
  stats,
  strings,
}: Readonly<{
  stats: GazeGuardStats;
  strings: LocalizedStrings;
}>): ReactElement {
  const cacheRate =
    stats.scanned > 0
      ? `${String(Math.min(100, Math.round((stats.cacheHits / stats.scanned) * 100)))}%`
      : "0%";
  let latencyLabel = `${String(stats.avgLatencyMs)}ms`;
  if (stats.scanned > 0 && stats.cacheHits >= stats.scanned) {
    latencyLabel = "—";

    // Only report sub-millisecond latency when an uncached inference actually ran
  } else if (stats.scanned > 0 && stats.avgLatencyMs === 0) {
    latencyLabel = "<1ms";
  }

  const entries = [
    { label: strings.statScanned, value: formatCompactCount(stats.scanned) },
    { label: strings.statBlurred, value: formatCompactCount(stats.blurred) },
    { label: strings.statCache, value: cacheRate },
    { label: strings.statAvgLatency, value: latencyLabel },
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

// Render blur mode, style, preset pills, and coupled detection/visual toggles
export function PresetsCard({
  settings,
  disabled,
  strings,
  onImmediateChange,
  onToggle,
}: Readonly<{
  settings: GazeGuardSettings;
  disabled: boolean;
  strings: LocalizedStrings;
  onImmediateChange: (next: GazeGuardSettings) => void;
  onToggle: (key: BooleanSettingKey) => void;
}>): ReactElement {
  return (
    <section className="gg-card">
      <div className="gg-modes">
        {BLUR_MODES.map((mode) => {
          const text = getModeText(mode.id, strings);
          return (
            <button
              key={mode.id}
              type="button"
              disabled={disabled}
              title={text.tip}
              aria-pressed={settings.blurMode === mode.id}
              className={cx(
                "gg-preset-btn",
                settings.blurMode === mode.id && "gg-preset-active",
              )}

              // Apply blur mode change immediately without resetting presets

              onClick={() => {
                onImmediateChange({ ...settings, blurMode: mode.id });
              }}
            >
              {text.label}
            </button>
          );
        })}
      </div>

      <div className="gg-styles">
        {BLUR_STYLES.map((style) => (
          <button
            key={style.id}
            type="button"
            disabled={disabled}
            aria-pressed={settings.blurStyle === style.id}
            className={cx(
              "gg-preset-btn",
              settings.blurStyle === style.id && "gg-preset-active",
            )}
            onClick={() => {
              onImmediateChange({ ...settings, blurStyle: style.id });
            }}
          >
            {getStyleLabel(style.id, strings)}
          </button>
        ))}
      </div>

      {renderPresetButtons(settings, disabled, strings, onImmediateChange)}

      <ToggleGrid
        settings={settings}
        disabled={disabled}
        strings={strings}
        onToggle={onToggle}
      />
    </section>
  );
}

// Preset pills paired with a live Custom badge when sliders diverge

// Keep descriptor tables label-free by resolving localized text from i18n

function renderPresetButtons(
  settings: GazeGuardSettings,
  disabled: boolean,
  strings: LocalizedStrings,
  onImmediateChange: (next: GazeGuardSettings) => void,
): ReactElement {
  return (
    <div className="gg-presets">
      {PRESET_LIST.map((item) => (
        <button
          key={item.id}
          type="button"
          disabled={disabled}
          aria-pressed={settings.preset === item.id}
          className={cx(
            "gg-preset-btn",
            settings.preset === item.id && "gg-preset-active",
          )}
          onClick={() => {
            onImmediateChange(applyPreset(settings, item.id));
          }}
        >
          {getPresetLabel(item.id, strings)}
        </button>
      ))}
      <span
        className={cx(
          "gg-preset-btn",
          "gg-preset-badge",
          settings.preset === "custom" && "gg-preset-active",
        )}
      >
        {strings.customPreset}
      </span>
    </div>
  );
}

// Resolve localized toggle labels and enforce toggle dependency rules
function getToggleLabel(
  key: BooleanSettingKey,
  strings: LocalizedStrings,
): string {
  const labels = new Map<BooleanSettingKey, string>([
    ["blurFemaleFaces", strings.toggleFemaleFaces],
    ["blurMaleFaces", strings.toggleMaleFaces],
    ["blurNsfw", strings.toggleNsfw],
    ["blurImages", strings.toggleImages],
    ["blurVideos", strings.toggleVideos],
    ["blurBackgrounds", strings.toggleBackgrounds],
    ["grayscale", strings.toggleGrayscale],
    ["blurryStart", strings.toggleBlurryStart],
    ["revealImagesOnHover", strings.toggleRevealImages],
    ["revealVideosOnHover", strings.toggleRevealVideos],
  ]);
  return labels.get(key) ?? key;
}

function isToggleDisabled(
  key: BooleanSettingKey,
  settings: GazeGuardSettings,
  disabled: boolean,
): boolean {
  if (disabled) return true;
  if (key === "blurBackgrounds" || key === "revealImagesOnHover") {
    return !settings.blurImages;
  }
  if (key === "revealVideosOnHover") return !settings.blurVideos;
  return key === "grayscale" && settings.blurStyle === "solid";
}

// Render two-column feature toggles with coupled disabled states
function ToggleGrid({
  settings,
  disabled,
  strings,
  onToggle,
}: Readonly<{
  settings: GazeGuardSettings;
  disabled: boolean;
  strings: LocalizedStrings;
  onToggle: (key: BooleanSettingKey) => void;
}>): ReactElement {
  return (
    <div className="gg-grid">
      {TOGGLE_ITEMS.map((item) => {
        const isDisabled = isToggleDisabled(item.key, settings, disabled);
        const tip =
          item.key === "blurryStart" ? strings.tipBlurryStart : undefined;
        return (
          <label
            key={item.key}
            title={tip}
            className={cx("gg-check", isDisabled && "gg-control-disabled")}
          >
            <input
              type="checkbox"
              checked={getBooleanSetting(settings, item.key)}
              disabled={isDisabled}
              onChange={() => {
                onToggle(item.key);
              }}
            />
            <span>{getToggleLabel(item.key, strings)}</span>
          </label>
        );
      })}
    </div>
  );
}

function hasAnyDetectionEnabled(settings: GazeGuardSettings): boolean {
  return (
    settings.blurFemaleFaces || settings.blurMaleFaces || settings.blurNsfw
  );
}

// Disable sliders whose backing feature or blur style is inactive
function isSliderDisabled(
  key: SliderDescriptor["key"],
  settings: GazeGuardSettings,
  hydrating: boolean,
): boolean {
  if (hydrating) return true;
  if (key === "maxVideoFps") return !settings.blurVideos;
  if (key === "hoverDelayMs") {
    return !settings.revealImagesOnHover && !settings.revealVideosOnHover;
  }
  if (key === "blurRadiusPx") return settings.blurStyle === "solid";
  if (key === "minMediaSizePx") {
    return !settings.blurImages && !settings.blurVideos;
  }
  return !hasAnyDetectionEnabled(settings);
}

// Render slider groups from the canonical descriptor table with coupled disabled states
function SliderGroupCard({
  settings,
  group,
  hydrating,
  resetDone,
  strings,
  onSlideChange,
  onResetDefaults,
}: Readonly<{
  settings: GazeGuardSettings;
  group: "core" | "advanced";
  hydrating: boolean;
  resetDone?: boolean;
  strings: LocalizedStrings;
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
      strings={strings}
      value={settings[descriptor.key]}
      disabled={isSliderDisabled(descriptor.key, settings, hydrating)}
      onChange={(value) => {
        onSlideChange({
          ...settings,
          ...(descriptor.resetsPreset && { preset: "custom" }),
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
      <summary className="gg-summary">{strings.advancedTuning}</summary>
      <div className="gg-details-body">
        {content}
        {onResetDefaults ? (
          <>
            <button
              type="button"
              disabled={hydrating}
              className="gg-btn gg-btn-compact gg-reset-btn"
              onClick={onResetDefaults}
            >
              {resetDone ? strings.resetDone : strings.resetDefaults}
            </button>
            <span role="status" aria-live="polite" className="gg-sr-only">
              {resetDone ? strings.resetDone : ""}
            </span>
          </>
        ) : undefined}
      </div>
    </details>
  );
}

// Wrapper for core detection and blur-radius sliders
export function SlidersCard({
  settings,
  hydrating,
  strings,
  onSlideChange,
}: Readonly<{
  settings: GazeGuardSettings;
  hydrating: boolean;
  strings: LocalizedStrings;
  onSlideChange: (next: GazeGuardSettings) => void;
}>): ReactElement {
  return (
    <SliderGroupCard
      settings={settings}
      group="core"
      hydrating={hydrating}
      strings={strings}
      onSlideChange={onSlideChange}
    />
  );
}

export function AdvancedCard({
  settings,
  hydrating,
  resetDone,
  strings,
  onSlideChange,
  onResetDefaults,
}: Readonly<{
  settings: GazeGuardSettings;
  hydrating: boolean;
  resetDone: boolean;
  strings: LocalizedStrings;
  onSlideChange: (next: GazeGuardSettings) => void;
  onResetDefaults: () => void;
}>): ReactElement {
  return (
    <SliderGroupCard
      settings={settings}
      group="advanced"
      hydrating={hydrating}
      resetDone={resetDone}
      strings={strings}
      onSlideChange={onSlideChange}
      onResetDefaults={onResetDefaults}
    />
  );
}

// Always-available collapsible whitelist manager with manual entry validation and one-click removal
export function WhitelistCard({
  whitelist,
  disabled,
  strings,
  onAdd,
  onRemove,
}: Readonly<{
  whitelist: readonly string[];
  disabled: boolean;
  strings: LocalizedStrings;
  onAdd: (host: string) => "added" | "exists" | "invalid";
  onRemove: (host: string) => void;
}>): ReactElement {
  const [draft, setDraft] = useState("");
  const [feedback, setFeedback] = useState("");

  return (
    <details className="gg-card gg-details">
      <summary className="gg-summary">
        {strings.skippedSites} ({whitelist.length})
      </summary>
      <form
        className="gg-whitelist-form"

        // Normalize pasted URLs or hostnames before saving to skipped sites

        onSubmit={(event) => {
          event.preventDefault();
          const outcome = onAdd(draft);
          if (outcome === "added") {
            setDraft("");
            setFeedback("");
            return;
          }
          setFeedback(
            outcome === "exists"
              ? strings.siteAlreadyAdded
              : strings.siteInvalid,
          );
        }}
      >
        <input
          type="text"
          value={draft}
          disabled={disabled}
          placeholder={strings.addSitePlaceholder}
          aria-label={strings.skippedSites}
          className="gg-input"
          onChange={(event) => {
            setDraft(event.target.value);

            // Clear inline validation hint immediately as the user edits the domain draft
            if (feedback) setFeedback("");
          }}
        />
        <button
          type="submit"
          disabled={disabled}
          className="gg-btn gg-btn-compact"
        >
          {strings.addSite}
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
                disabled={disabled}
                className="gg-btn gg-btn-compact"

                // Remove one whitelisted host

                onClick={() => {
                  onRemove(host);
                }}
              >
                {strings.remove}
              </button>
            </div>
          ))}
        </div>
      ) : undefined}
    </details>
  );
}
