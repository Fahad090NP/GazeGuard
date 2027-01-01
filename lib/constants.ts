// Centralized constants, defaults, and preset configurations for GazeGuard.

import type {
  DetectionPreset,
  GazeGuardSettings,
  GazeGuardStats,
  NsfwScores,
} from "./types.ts";

export const SETTINGS_STORAGE_KEY = "gazeguard:settings";
export const STATS_STORAGE_KEY = "gazeguard:stats";

// Default configuration values for new installations favoring zero-leak full blur
export const DEFAULT_SETTINGS: GazeGuardSettings = {
  status: "active",
  snoozeUntilMs: 0,
  preset: "balanced",
  blurMode: "full",
  blurStyle: "blur",
  blurImages: true,
  blurVideos: true,
  blurBackgrounds: true,
  blurFemaleFaces: true,
  blurMaleFaces: false,
  blurNsfw: true,
  strictness: 0.6,
  blurRadiusPx: 22,
  grayscale: false,
  blurryStart: true,
  revealImagesOnHover: false,
  revealVideosOnHover: false,
  hoverDelayMs: 650,
  minMediaSizePx: 24,
  maxVideoFps: 15,
  whitelist: [],
  siteProfiles: {},
};

export const DEFAULT_STATS: GazeGuardStats = {
  scanned: 0,
  blurred: 0,
  cacheHits: 0,
  avgLatencyMs: 0,
};

// Neutral fallback scores used when NSFW checks are skipped or disabled
export const ZERO_NSFW: NsfwScores = {
  drawing: 0,
  hentai: 0,
  neutral: 1,
  porn: 0,
  sexy: 0,
};

export const PRESET_OVERRIDES: Record<
  Exclude<DetectionPreset, "custom">,
  Partial<GazeGuardSettings>
> = {
  balanced: {
    blurFemaleFaces: true,
    blurMaleFaces: false,
    blurNsfw: true,
    strictness: 0.6,
    blurryStart: true,
    minMediaSizePx: 24,
  },
  strict: {
    blurFemaleFaces: true,
    blurMaleFaces: true,
    blurNsfw: true,
    strictness: 0.8,
    blurryStart: true,
    minMediaSizePx: 16,
  },
  nsfwOnly: {
    blurFemaleFaces: false,
    blurMaleFaces: false,
    blurNsfw: true,
    strictness: 0.6,
    blurryStart: false,
    minMediaSizePx: 32,
  },
};

// Inference limits shared across pipelines; see docs/inference.md#thresholds-and-tuning
export const MODEL_INPUT_SIZE = 224;
export const ATLAS_SIZE = 640;
export const MAX_CAPTURE_DIMENSION = 640;
export const VIDEO_CAPTURE_MAX_DIMENSION = 1280;
export const VIDEO_DECODE_MAX_DIMENSION = 1280;
export const VIDEO_TILE_MIN_ASPECT = 1.25;
export const MAX_VIDEO_DETECTION_TILES = 4;
export const MAX_BATCH_SIZE = 4;
export const INFERENCE_CACHE_LIMIT = 2000;
export const INFERENCE_TIMEOUT_MS = 18_000;
export const VIDEO_INFERENCE_TIMEOUT_MS = 5000;
export const VIDEO_POSITIVE_THRESHOLD = 1;
