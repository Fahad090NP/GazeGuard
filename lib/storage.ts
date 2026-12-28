// Settings normalization, hostname whitelisting, and browser storage helpers.

import {
  DEFAULT_SETTINGS,
  DEFAULT_STATS,
  PRESET_OVERRIDES,
  SETTINGS_STORAGE_KEY,
  STATS_STORAGE_KEY,
} from "./constants.ts";
import type {
  BlurMode,
  DetectionPreset,
  GazeGuardSettings,
  GazeGuardStats,
} from "./types.ts";

// Normalize hostnames by trimming whitespace, lowering case, and dropping leading www.
export function normalizeHostname(raw: string): string {
  const trimmed = raw.trim().toLowerCase();
  const withoutWww = trimmed.startsWith("www.") ? trimmed.slice(4) : trimmed;
  let end = withoutWww.length;
  while (end > 0 && withoutWww.charAt(end - 1) === ".") end--;
  return withoutWww.slice(0, end);
}

export function isHostnameWhitelisted(
  hostname: string,
  whitelist: readonly string[],
): boolean {
  const normalized = normalizeHostname(hostname);
  if (!normalized) return false;
  return whitelist.some((entry) => {
    const clean = normalizeHostname(entry);
    return (
      clean.length > 0 &&
      (normalized === clean || normalized.endsWith(`.${clean}`))
    );
  });
}

export function clampNumber(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function sanitizeBool(value: unknown, fallback: boolean): boolean {
  return typeof value === "boolean" ? value : fallback;
}

function sanitizeInt(
  value: unknown,
  fallback: number,
  min: number,
  max: number,
): number {
  const numeric = typeof value === "number" ? Math.round(value) : fallback;
  return clampNumber(numeric, min, max);
}

function sanitizePreset(value: unknown): DetectionPreset {
  switch (value) {
    case "balanced":
    case "strict":
    case "nsfwOnly":
    case "custom": {
      return value;
    }
    default: {
      return DEFAULT_SETTINGS.preset;
    }
  }
}

function sanitizeBlurMode(value: unknown): BlurMode {
  return value === "region" ? "region" : DEFAULT_SETTINGS.blurMode;
}

function sanitizeWhitelist(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const unique = new Set<string>();
  for (const item of raw) {
    if (typeof item !== "string") continue;
    const normalized = normalizeHostname(item);
    if (normalized) unique.add(normalized);
  }
  return [...unique];
}

// Merge partial or persisted settings with safe bounded defaults
export function sanitizeSettings(raw: unknown): GazeGuardSettings {
  if (typeof raw !== "object" || raw === null) {
    return { ...DEFAULT_SETTINGS, whitelist: [] };
  }
  const input = raw as Partial<GazeGuardSettings>;
  const rawStrictness =
    typeof input.strictness === "number"
      ? input.strictness
      : DEFAULT_SETTINGS.strictness;

  return {
    status: input.status === "paused" ? "paused" : "active",
    preset: sanitizePreset(input.preset),
    blurMode: sanitizeBlurMode(input.blurMode),
    blurImages: sanitizeBool(input.blurImages, DEFAULT_SETTINGS.blurImages),
    blurVideos: sanitizeBool(input.blurVideos, DEFAULT_SETTINGS.blurVideos),
    blurBackgrounds: sanitizeBool(
      input.blurBackgrounds,
      DEFAULT_SETTINGS.blurBackgrounds,
    ),
    blurFemaleFaces: sanitizeBool(
      input.blurFemaleFaces,
      DEFAULT_SETTINGS.blurFemaleFaces,
    ),
    blurMaleFaces: sanitizeBool(
      input.blurMaleFaces,
      DEFAULT_SETTINGS.blurMaleFaces,
    ),
    blurNsfw: sanitizeBool(input.blurNsfw, DEFAULT_SETTINGS.blurNsfw),

    // Clamp threshold and visual parameters to safe bounds
    strictness: clampNumber(rawStrictness, 0.1, 1),
    blurRadiusPx: sanitizeInt(
      input.blurRadiusPx,
      DEFAULT_SETTINGS.blurRadiusPx,
      6,
      48,
    ),
    grayscale: sanitizeBool(input.grayscale, DEFAULT_SETTINGS.grayscale),
    blurryStart: sanitizeBool(input.blurryStart, DEFAULT_SETTINGS.blurryStart),
    revealOnHover: sanitizeBool(
      input.revealOnHover,
      DEFAULT_SETTINGS.revealOnHover,
    ),
    hoverDelayMs: sanitizeInt(
      input.hoverDelayMs,
      DEFAULT_SETTINGS.hoverDelayMs,
      0,
      3000,
    ),
    minMediaSizePx: sanitizeInt(
      input.minMediaSizePx,
      DEFAULT_SETTINGS.minMediaSizePx,
      16,
      200,
    ),
    maxVideoFps: sanitizeInt(
      input.maxVideoFps,
      DEFAULT_SETTINGS.maxVideoFps,
      1,
      24,
    ),
    whitelist: sanitizeWhitelist(input.whitelist),
  };
}

function getPresetOverride(
  preset: Exclude<DetectionPreset, "custom">,
): Partial<GazeGuardSettings> {
  switch (preset) {
    case "balanced": {
      return PRESET_OVERRIDES.balanced;
    }
    case "strict": {
      return PRESET_OVERRIDES.strict;
    }
    case "nsfwOnly": {
      return PRESET_OVERRIDES.nsfwOnly;
    }
  }
}

export function applyPreset(
  current: GazeGuardSettings,
  preset: Exclude<DetectionPreset, "custom">,
): GazeGuardSettings {
  return sanitizeSettings({
    ...current,
    ...getPresetOverride(preset),
    preset,
  });
}

export function toggleWhitelistHost(
  whitelist: readonly string[],
  hostname: string,
): string[] {
  const normalized = normalizeHostname(hostname);
  if (!normalized) return [...whitelist];
  const exists = whitelist.some(
    (entry) => normalizeHostname(entry) === normalized,
  );
  if (exists) {
    return whitelist.filter((entry) => normalizeHostname(entry) !== normalized);
  }
  return [...whitelist, normalized];
}

// Persist and retrieve settings using WXT's browser.storage API
export async function loadSettings(): Promise<GazeGuardSettings> {
  const result = await browser.storage.sync.get(SETTINGS_STORAGE_KEY);
  return sanitizeSettings(Reflect.get(result, SETTINGS_STORAGE_KEY));
}

export async function saveSettings(
  next: GazeGuardSettings,
): Promise<GazeGuardSettings> {
  const clean = sanitizeSettings(next);
  await browser.storage.sync.set({ [SETTINGS_STORAGE_KEY]: clean });
  return clean;
}

// Load and save local inference statistics
export async function loadStats(): Promise<GazeGuardStats> {
  const result = await browser.storage.local.get(STATS_STORAGE_KEY);
  const raw: unknown = Reflect.get(result, STATS_STORAGE_KEY);
  if (typeof raw !== "object" || raw === null) {
    return { ...DEFAULT_STATS };
  }
  const input = raw as Partial<GazeGuardStats>;
  return {
    scanned: typeof input.scanned === "number" ? input.scanned : 0,
    blurred: typeof input.blurred === "number" ? input.blurred : 0,
    cacheHits: typeof input.cacheHits === "number" ? input.cacheHits : 0,
    avgLatencyMs:
      typeof input.avgLatencyMs === "number" ? input.avgLatencyMs : 0,
  };
}

export async function saveStats(stats: GazeGuardStats): Promise<void> {
  await browser.storage.local.set({ [STATS_STORAGE_KEY]: stats });
}

export type BooleanSettingKey =
  | "blurFemaleFaces"
  | "blurMaleFaces"
  | "blurNsfw"
  | "blurImages"
  | "blurVideos"
  | "blurBackgrounds"
  | "grayscale"
  | "blurryStart"
  | "revealOnHover";

export function getBooleanSetting(
  settings: GazeGuardSettings,
  key: BooleanSettingKey,
): boolean {
  switch (key) {
    case "blurFemaleFaces": {
      return settings.blurFemaleFaces;
    }
    case "blurMaleFaces": {
      return settings.blurMaleFaces;
    }
    case "blurNsfw": {
      return settings.blurNsfw;
    }
    case "blurImages": {
      return settings.blurImages;
    }
    case "blurVideos": {
      return settings.blurVideos;
    }
    case "blurBackgrounds": {
      return settings.blurBackgrounds;
    }

    // Visual and reveal behavior toggles
    case "grayscale": {
      return settings.grayscale;
    }
    case "blurryStart": {
      return settings.blurryStart;
    }
    case "revealOnHover": {
      return settings.revealOnHover;
    }
  }
}
