// Single source of truth for design tokens, UI labels, controls, and badge styling.

import type {
  BlurMode,
  BlurStyle,
  BooleanSettingKey,
  DetectionPreset,
} from "./types.ts";

export type NumericSettingKey =
  | "strictness"
  | "blurRadiusPx"
  | "maxVideoFps"
  | "hoverDelayMs"
  | "minMediaSizePx";

export interface SliderDescriptor {
  id: string;
  key: NumericSettingKey;
  group: "core" | "advanced";
  label: string;
  min: number;
  max: number;
  step: number;
  format: (value: number) => string;
  resetsPreset: boolean;
}

// CSS custom properties injected at popup startup; the same palette drives badge colors
export const DESIGN_TOKENS = {
  "--gg-color-bg": "#0f172a",
  "--gg-color-surface": "#1e293b",
  "--gg-color-border": "#334155",
  "--gg-color-text": "#e2e8f0",
  "--gg-color-text-strong": "#f8fafc",
  "--gg-color-text-soft": "#cbd5e1",
  "--gg-color-text-muted": "#94a3b8",
  "--gg-color-btn-text": "#f1f5f9",
  "--gg-color-on-accent": "#ffffff",
  "--gg-color-accent": "#14b8a6",
  "--gg-color-accent-strong": "#0f766e",
  "--gg-color-accent-text": "#5eead4",
  "--gg-color-paused-bg": "#78350f",
  "--gg-color-paused-text": "#fcd34d",
  "--gg-badge-paused": "#b45309",
  "--gg-badge-whitelisted": "#475569",
  "--gg-radius-sm": "6px",
  "--gg-radius-md": "8px",
  "--gg-radius-lg": "10px",
  "--gg-radius-pill": "999px",
  "--gg-space-xs": "4px",
  "--gg-space-sm": "6px",
  "--gg-space-md": "8px",
  "--gg-space-lg": "10px",
  "--gg-space-xl": "14px",
  "--gg-popup-width": "360px",
  "--gg-popup-min-height": "480px",
  "--gg-popup-max-height": "580px",
  "--gg-host-max-width": "165px",
  "--gg-whitelist-max-height": "120px",
} as const;

export const BADGE_COLORS = {
  active: DESIGN_TOKENS["--gg-color-accent-strong"],
  paused: DESIGN_TOKENS["--gg-badge-paused"],
  whitelisted: DESIGN_TOKENS["--gg-badge-whitelisted"],
} as const;

// Light-mode palette overrides applied dynamically when OS prefers-color-scheme: light
export const LIGHT_THEME_OVERRIDES: Readonly<Record<string, string>> = {
  "--gg-color-bg": "#f8fafc",
  "--gg-color-surface": "#fff",
  "--gg-color-border": "#cbd5e1",
  "--gg-color-text": "#1e293b",
  "--gg-color-text-strong": "#0f172a",
  "--gg-color-text-soft": "#334155",
  "--gg-color-text-muted": "#64748b",
  "--gg-color-btn-text": "#0f172a",
  "--gg-color-accent-strong": "#0f766e",
  "--gg-color-accent-text": "#0f766e",
  "--gg-color-paused-bg": "#fef3c7",
  "--gg-color-paused-text": "#92400e",
};

// Injected page-overlay design values shared by preload and runtime blur stylesheets
export const OVERLAY_TOKENS = {
  failsafeDuration: "6.5s",
  overlayZIndex: "2147483645",
  regionRadius: "10px",
  solidRadius: "10px",
  solidSurface: DESIGN_TOKENS["--gg-color-bg"],
  bgCoverGradient:
    "linear-gradient(135deg, rgba(148, 163, 184, 0.34), rgba(100, 116, 139, 0.42))",
  regionTint: "rgba(15, 23, 42, 0.3)",
  darkRegionTint: "rgba(15, 23, 42, 0.56)",
  regionMask:
    "radial-gradient(ellipse 100% 100% at 50% 50%, #000 95%, transparent 100%)",
} as const;

export const UI_TEXT = {
  appName: "GazeGuard",
  statusActive: "Active",
  statusPaused: "Paused",
  statusWhitelisted: "Whitelisted",
  engineWebGpu: "WebGPU",
  engineWasm: "WASM",
  engineLoading: "Warming",
  engineError: "Error",
  pause: "Pause",
  resume: "Resume",
  skipSite: "Skip Site",
  enableHere: "Enable Here",
  rescanPage: "Re-scan",
  rescanDone: "Done",
  reloadTab: "Reload",
  reloadHint: "Reload tab to activate",
  pausedBanner: "Protection is paused — media is not being blurred.",
  resetStats: "Reset Stats",
  resetDefaults: "Reset Defaults",
  resetDone: "Reset!",
  addSite: "Add",
  addSitePlaceholder: "example.com",
  siteAlreadyAdded: "Already in skipped sites",
  siteInvalid: "Enter a valid domain (e.g. example.com)",
  pageBlurred: "blurred here",
  shortcuts: "Alt+G: Pause • Alt+Click: Reveal",
  customPreset: "Custom",
  advancedTuning: "Advanced Tuning",
  remove: "Remove",
  statScanned: "Scanned",
  statBlurred: "Blurred",
  statCache: "Cache",
  statAvgLatency: "Avg / Item",
  skippedSites: "Skipped Sites",
  menuToggleSite: "Toggle GazeGuard on this site",
  menuToggleMode: "Switch Blur Mode (Full / Region)",
  menuTogglePause: "Pause / Resume GazeGuard",
  menuRevealMedia: "Reveal / Hide this media",
} as const;

// Single control descriptor table drives both popup sliders and storage sanitization
export const SLIDER_DESCRIPTORS: readonly SliderDescriptor[] = [
  {
    id: "gg-strictness",
    key: "strictness",
    group: "core",
    label: "Strictness",
    min: 0.1,
    max: 1,
    step: 0.05,
    format: (value) => `${String(Math.round(value * 100))}%`,
    resetsPreset: true, // Detection sliders mark the active preset as custom
  },
  {
    id: "gg-blur-radius",
    key: "blurRadiusPx",
    group: "core",
    label: "Blur Radius",
    min: 6,
    max: 48,
    step: 2,
    format: (value) => `${String(value)}px`,
    resetsPreset: false,
  },
  {
    id: "gg-video-fps",
    key: "maxVideoFps",
    group: "advanced",
    label: "Video Scan Rate",
    min: 1,
    max: 24,
    step: 1,
    format: (value) => `${String(value)} fps`,
    resetsPreset: false,
  },
  {
    id: "gg-hover-delay",
    key: "hoverDelayMs",
    group: "advanced",
    label: "Hover Reveal Delay",
    min: 0,
    max: 3000,
    step: 50,
    format: (value) => `${String(value)}ms`,
    resetsPreset: false,
  },
  {
    id: "gg-min-size",
    key: "minMediaSizePx",
    group: "advanced",
    label: "Min Media Size",
    min: 16,
    max: 200,
    step: 4,
    format: (value) => `${String(value)}px`,
    resetsPreset: true,
  },
];

// Feature toggles, detection presets, and blur rendering options
export const TOGGLE_ITEMS: readonly {
  key: BooleanSettingKey;
  label: string;
}[] = [
  { key: "blurFemaleFaces", label: "Female Faces" },
  { key: "blurMaleFaces", label: "Male Faces" },
  { key: "blurNsfw", label: "NSFW" },
  { key: "blurImages", label: "Images" },
  { key: "blurVideos", label: "Videos" },
  { key: "blurBackgrounds", label: "Backgrounds" },
  { key: "grayscale", label: "Grayscale" },
  { key: "blurryStart", label: "Blurry Start" },
  { key: "revealImagesOnHover", label: "Hover Images" },
  { key: "revealVideosOnHover", label: "Hover Videos" },
];

export const PRESET_LIST: readonly {
  id: Exclude<DetectionPreset, "custom">;
  label: string;
}[] = [
  { id: "balanced", label: "Modest" },
  { id: "strict", label: "Strict" },
  { id: "nsfwOnly", label: "NSFW" },
];

export const BLUR_MODES: readonly { id: BlurMode; label: string }[] = [
  { id: "full", label: "Full Blur (Zero-Leak)" },
  { id: "region", label: "Smart Region" },
];

export const BLUR_STYLES: readonly { id: BlurStyle; label: string }[] = [
  { id: "blur", label: "Blur" },
  { id: "darkBlur", label: "Dark Blur" },
  { id: "solid", label: "Solid Cover" },
];

// Look up canonical slider bounds for settings sanitization
export function getSliderBounds(
  key: NumericSettingKey,
): Pick<SliderDescriptor, "min" | "max"> {
  const descriptor = SLIDER_DESCRIPTORS.find((item) => item.key === key);
  if (!descriptor) throw new Error(`Unknown numeric setting: ${key}`);
  return { min: descriptor.min, max: descriptor.max };
}
