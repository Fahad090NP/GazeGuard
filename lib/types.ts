// Core domain types for GazeGuard settings, detection results, and messaging.

export type ProtectionStatus = "active" | "paused";

export type BlurMode = "full" | "region";

export type BlurStyle = "blur" | "darkBlur" | "solid";

export type RequestPriority = "video" | "viewport" | "near";

export type DetectionReason = "nsfw" | "face" | "clean" | "skipped" | "error";

export type DetectionPreset = "balanced" | "strict" | "nsfwOnly" | "custom";

export type BooleanSettingKey =
  | "blurFemaleFaces"
  | "blurMaleFaces"
  | "blurNsfw"
  | "blurImages"
  | "blurVideos"
  | "blurBackgrounds"
  | "grayscale"
  | "blurryStart"
  | "revealImagesOnHover"
  | "revealVideosOnHover";

export interface SiteProfile {
  blurMode?: BlurMode;
  blurStyle?: BlurStyle;
  strictness?: number;
}

// Persistent extension settings synchronized across contexts
export interface GazeGuardSettings {
  status: ProtectionStatus;
  snoozeUntilMs: number;
  preset: DetectionPreset;
  blurMode: BlurMode;
  blurStyle: BlurStyle;
  blurImages: boolean;
  blurVideos: boolean;
  blurBackgrounds: boolean;
  blurFemaleFaces: boolean;
  blurMaleFaces: boolean;
  blurNsfw: boolean;
  strictness: number;
  blurRadiusPx: number;
  grayscale: boolean;
  blurryStart: boolean;
  revealImagesOnHover: boolean;
  revealVideosOnHover: boolean;
  hoverDelayMs: number;
  minMediaSizePx: number;
  maxVideoFps: number;
  whitelist: string[];
  siteProfiles: Record<string, SiteProfile>;
}

export interface GazeGuardStats {
  scanned: number;
  blurred: number;
  cacheHits: number;
  avgLatencyMs: number;
}

// Raw model output structures before policy evaluation
export interface NsfwScores {
  porn: number;
  hentai: number;
  sexy: number;
  neutral: number;
  drawing: number;
}

export interface NormalizedBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectedFaceSummary {
  confidence: number;
  gender: "male" | "female" | "unknown";
  genderScore: number;
  age: number;
  boxAreaRatio: number;
  box?: NormalizedBox;
}

export interface RawPrediction {
  nsfw: NsfwScores;
  faces: DetectedFaceSummary[];
}

export interface DetectionDecision {
  shouldBlur: boolean;
  reason: DetectionReason;
  confidence: number;
  regions?: NormalizedBox[];
}

// IPC payloads exchanged between content, background, and offscreen scripts
export interface AnalyzeMediaRequest {
  type: "analyzeMedia";
  key: string;
  mediaKind: "image" | "video" | "background";
  src: string;
  dataUrl?: string;
  priority?: RequestPriority;
  videoId?: string;
  cacheProbed?: boolean;
}

export interface AnalyzeMediaResponse {
  ok: boolean;
  decision: DetectionDecision;
  raw?: RawPrediction;
  stagesRun?: number;
  cached: boolean;
  latencyMs: number;
  error?: string;
}

export interface AnalyzeBatchRequest {
  type: "analyzeBatch";
  items: readonly AnalyzeMediaRequest[];
  priority?: RequestPriority;
}

export interface EngineStatus {
  status: "loading" | "ready" | "error";
  backend: "webgpu" | "wasm";
  cacheSize: number;
  error?: string;
}

export interface AnalyzeBatchResponse {
  ok: boolean;
  results: AnalyzeMediaResponse[];
  batchLatencyMs: number;
  error?: string;
}

export interface LookupCacheBatchRequest {
  type: "lookupCacheBatch";
  keys: readonly string[];
}

export interface LookupCacheBatchResponse {
  ok: boolean;
  hits: Record<string, { raw: RawPrediction; stagesRun: number }>;
}

// Union of all runtime messages exchanged between content, background, and offscreen
export type RuntimeMessage =
  | AnalyzeMediaRequest
  | AnalyzeBatchRequest
  | LookupCacheBatchRequest
  | { type: "ensureOffscreen" }
  | { type: "getEngineStatus" }
  | { type: "retryWarmup" }
  | { type: "reportBlurredCount"; count: number }
  | {
      type: "recordStatsDelta";
      scanned: number;
      blurred: number;
      cacheHits: number;
      uncachedCount: number;
      latencySumMs: number;
    }
  | { type: "pingOffscreen" }
  | { type: "getStats" }
  | { type: "resetStats" }
  | { type: "saveSettingsPatch"; patch: Partial<GazeGuardSettings> };
