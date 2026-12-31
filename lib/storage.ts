// Settings normalization, hostname whitelisting, and browser storage helpers.

import { getSliderBounds, getSliderDescriptor } from "./config.ts";
import {
  DEFAULT_SETTINGS,
  DEFAULT_STATS,
  PRESET_OVERRIDES,
  SETTINGS_STORAGE_KEY,
  STATS_STORAGE_KEY,
} from "./constants.ts";
import { clampNumber } from "./math.ts";
import type {
  BlurMode,
  BlurStyle,
  BooleanSettingKey,
  DetectionPreset,
  GazeGuardSettings,
  GazeGuardStats,
  SiteProfile,
} from "./types.ts";
import {
  isHostnameWhitelisted,
  isValidWhitelistHost,
  normalizeHostname,
} from "./url.ts";

export const MAX_WHITELIST_ENTRIES = 200;
export const MAX_SITE_PROFILES = 80;

// Reject non-boolean persisted values while preserving known defaults
function sanitizeBool(value: unknown, fallback: boolean): boolean {
  return typeof value === "boolean" ? value : fallback;
}

function sanitizeInt(
  value: unknown,
  fallback: number,
  min: number,
  max: number,
): number {
  const numeric =
    typeof value === "number" && Number.isFinite(value)
      ? Math.round(value)
      : fallback;
  return clampNumber(numeric, min, max);
}

// Snap persisted values to the descriptor step so range thumbs never jump on interaction
function alignToStep(value: number, min: number, step: number): number {
  return min + Math.round((value - min) / step) * step;
}

function sanitizeSlider(
  key: Parameters<typeof getSliderDescriptor>[0],
  value: unknown,
  fallback: number,
): number {
  const { min, max, step } = getSliderDescriptor(key);
  const clamped = sanitizeInt(value, fallback, min, max);
  return clampNumber(alignToStep(clamped, min, step), min, max);
}

// Reject unknown or invalid preset tokens in persisted sync storage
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

// Reject unknown blur modes and preserve global default
function sanitizeBlurMode(value: unknown): BlurMode {
  return value === "region" ? "region" : DEFAULT_SETTINGS.blurMode;
}

function sanitizeBlurStyle(value: unknown): BlurStyle {
  return value === "darkBlur" || value === "solid"
    ? value
    : DEFAULT_SETTINGS.blurStyle;
}

function sanitizeWhitelist(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const unique = new Set<string>();
  for (const item of raw) {
    if (unique.size >= MAX_WHITELIST_ENTRIES) break;
    if (typeof item !== "string") continue;
    const normalized = normalizeHostname(item);
    if (normalized && isValidWhitelistHost(normalized)) unique.add(normalized);
  }
  return [...unique];
}

function parseStrictnessOverride(value: unknown): number | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  const { min, max, step } = getSliderDescriptor("strictness");
  return clampNumber(alignToStep(value, min, step), min, max);
}

function parseSingleSiteProfile(entry: unknown): SiteProfile | undefined {
  if (typeof entry !== "object" || entry === null) return undefined;
  const candidate = entry as Partial<SiteProfile>;
  const profile: SiteProfile = {
    ...((candidate.blurMode === "full" || candidate.blurMode === "region") && {
      blurMode: candidate.blurMode,
    }),
    ...((candidate.blurStyle === "blur" ||
      candidate.blurStyle === "darkBlur" ||
      candidate.blurStyle === "solid") && { blurStyle: candidate.blurStyle }),
  };
  const strictness = parseStrictnessOverride(candidate.strictness);
  if (strictness !== undefined) profile.strictness = strictness;
  return Object.keys(profile).length > 0 ? profile : undefined;
}

function sanitizeSiteProfiles(raw: unknown): Record<string, SiteProfile> {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return {};
  const result: Record<string, SiteProfile> = {};
  let count = 0;
  for (const [rawHost, entry] of Object.entries(
    raw as Record<string, unknown>,
  )) {
    if (count >= MAX_SITE_PROFILES) break;
    const host = normalizeHostname(rawHost);
    const profile =
      host && isValidWhitelistHost(host)
        ? parseSingleSiteProfile(entry)
        : undefined;
    if (!host || !profile) continue;
    Reflect.set(result, host, profile);
    count += 1;
  }
  return result;
}

function sanitizeSnoozeUntil(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? Math.round(value)
    : 0;
}

// Merge partial or persisted settings with safe bounded defaults
export function sanitizeSettings(raw: unknown): GazeGuardSettings {
  if (typeof raw !== "object" || raw === null) {
    return { ...DEFAULT_SETTINGS, whitelist: [], siteProfiles: {} };
  }
  const input = raw as Partial<GazeGuardSettings> & {
    revealOnHover?: unknown;
  };
  const legacyReveal =
    typeof input.revealOnHover === "boolean" ? input.revealOnHover : undefined;
  const rawStrictness =
    typeof input.strictness === "number" && Number.isFinite(input.strictness)
      ? input.strictness
      : DEFAULT_SETTINGS.strictness;

  return {
    status: input.status === "paused" ? "paused" : "active",
    snoozeUntilMs: sanitizeSnoozeUntil(input.snoozeUntilMs),
    preset: sanitizePreset(input.preset),
    blurMode: sanitizeBlurMode(input.blurMode),
    blurStyle: sanitizeBlurStyle(input.blurStyle),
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

    // Clamp threshold and visual parameters using the canonical slider bounds
    strictness: clampNumber(
      rawStrictness,
      getSliderBounds("strictness").min,
      getSliderBounds("strictness").max,
    ),
    blurRadiusPx: sanitizeSlider(
      "blurRadiusPx",
      input.blurRadiusPx,
      DEFAULT_SETTINGS.blurRadiusPx,
    ),
    grayscale: sanitizeBool(input.grayscale, DEFAULT_SETTINGS.grayscale),
    blurryStart: sanitizeBool(input.blurryStart, DEFAULT_SETTINGS.blurryStart),
    revealImagesOnHover: sanitizeBool(
      input.revealImagesOnHover,
      legacyReveal ?? DEFAULT_SETTINGS.revealImagesOnHover,
    ),
    revealVideosOnHover: sanitizeBool(
      input.revealVideosOnHover,
      legacyReveal ?? DEFAULT_SETTINGS.revealVideosOnHover,
    ),
    hoverDelayMs: sanitizeSlider(
      "hoverDelayMs",
      input.hoverDelayMs,
      DEFAULT_SETTINGS.hoverDelayMs,
    ),
    minMediaSizePx: sanitizeSlider(
      "minMediaSizePx",
      input.minMediaSizePx,
      DEFAULT_SETTINGS.minMediaSizePx,
    ),
    maxVideoFps: sanitizeSlider(
      "maxVideoFps",
      input.maxVideoFps,
      DEFAULT_SETTINGS.maxVideoFps,
    ),
    whitelist: sanitizeWhitelist(input.whitelist),
    siteProfiles: sanitizeSiteProfiles(input.siteProfiles),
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

export function applyPreset( // Overlay preset defaults and stamp the active preset id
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

  // Treat a parent toggle as removing both covering parents and covered children
  const covered = isHostnameWhitelisted(normalized, whitelist);
  const hasChild = whitelist.some((entry) =>
    normalizeHostname(entry).endsWith(`.${normalized}`),
  );
  if (covered || hasChild) {
    return whitelist.filter((entry) => {
      const clean = normalizeHostname(entry);
      return !(
        clean === normalized ||
        normalized.endsWith(`.${clean}`) ||
        clean.endsWith(`.${normalized}`)
      );
    });
  }
  if (whitelist.length >= MAX_WHITELIST_ENTRIES) return [...whitelist];
  return [...whitelist, normalized];
}

// Walk up parent domains (up to 8 labels) to find the closest per-site override
function findHostProfile(
  profiles: Readonly<Record<string, SiteProfile>>,
  host: string,
): SiteProfile | undefined {
  let candidate = host;
  for (let i = 0; i < 8; i += 1) {
    if (Object.hasOwn(profiles, candidate)) {
      return Reflect.get(profiles, candidate);
    }
    const dot = candidate.indexOf(".");
    if (dot === -1) return undefined;
    candidate = candidate.slice(dot + 1);
  }
  return undefined;
}

// Resolve the most specific matching per-site profile (exact host or parent domain)
export function findMatchingSiteProfile(
  profiles: Readonly<Record<string, SiteProfile>>,
  hostnames: readonly string[],
): SiteProfile | undefined {
  for (const rawHost of hostnames) {
    const host = normalizeHostname(rawHost);
    if (!host) continue;
    const found = findHostProfile(profiles, host);
    if (found) return found;
  }
  return undefined;
}

// Overlay matching per-site overrides onto global settings cleanly
export function resolveEffectiveSettings(
  settings: GazeGuardSettings,
  hostnames: readonly string[],
): GazeGuardSettings {
  const override = findMatchingSiteProfile(settings.siteProfiles, hostnames);
  if (!override) return settings;
  return {
    ...settings,
    ...(override.blurMode && { blurMode: override.blurMode }),
    ...(override.blurStyle && { blurStyle: override.blurStyle }),
    ...(override.strictness !== undefined && {
      strictness: override.strictness,
    }),
  };
}

// Check whether protection is manually paused or within an active timed snooze window
export function isProtectionPaused(
  settings: GazeGuardSettings,
  now = Date.now(),
): boolean {
  return (
    settings.status === "paused" ||
    (settings.snoozeUntilMs > 0 && settings.snoozeUntilMs > now)
  );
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

// Compute only the fields that differ from a previous settings snapshot
export function diffSettings(
  before: GazeGuardSettings,
  after: GazeGuardSettings,
): Partial<GazeGuardSettings> {
  const patch: Partial<GazeGuardSettings> = {};
  const prevValues = new Map<string, unknown>(Object.entries(before));
  for (const [key, next] of Object.entries(after)) {
    const prev = prevValues.get(key);
    const changed =
      Array.isArray(prev) && Array.isArray(next)
        ? JSON.stringify(prev) !== JSON.stringify(next)
        : prev !== next;
    if (changed) Reflect.set(patch, key, next);
  }
  return patch;
}

let settingsWriteQueue: Promise<unknown> = Promise.resolve();

// Serialize fresh read-modify-write cycles so concurrent contexts preserve each other's fields
export function updateSettings(
  updater: (current: GazeGuardSettings) => GazeGuardSettings,
): Promise<GazeGuardSettings> {
  const { promise, resolve, reject } =
    Promise.withResolvers<GazeGuardSettings>();
  settingsWriteQueue = settingsWriteQueue
    .then(async () => {
      const current = await loadSettings();
      const next = await saveSettings(updater(current));
      resolve(next);
    })
    .catch((error: unknown) => {
      reject(error);
    });
  return promise;
}

export function patchSettings(
  patch: Partial<GazeGuardSettings>,
): Promise<GazeGuardSettings> {
  return updateSettings((current) => ({ ...current, ...patch }));
}

// Validate IPC statistics payloads before updating popup state
export function isValidStats(value: unknown): value is GazeGuardStats {
  if (typeof value !== "object" || value === null) return false;
  const candidate = value as Partial<GazeGuardStats>;
  return (
    typeof candidate.scanned === "number" &&
    typeof candidate.blurred === "number"
  );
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

export type { BooleanSettingKey } from "./types.ts";

export function getBooleanSetting(
  settings: GazeGuardSettings,
  key: BooleanSettingKey,
): boolean {
  const map: Record<BooleanSettingKey, boolean> = {
    blurFemaleFaces: settings.blurFemaleFaces,
    blurMaleFaces: settings.blurMaleFaces,
    blurNsfw: settings.blurNsfw,
    blurImages: settings.blurImages,
    blurVideos: settings.blurVideos,
    blurBackgrounds: settings.blurBackgrounds,
    grayscale: settings.grayscale,
    blurryStart: settings.blurryStart,
    revealImagesOnHover: settings.revealImagesOnHover,
    revealVideosOnHover: settings.revealVideosOnHover,
  };
  return Reflect.get(map, key);
}
