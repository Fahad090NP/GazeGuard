// Shared live-video tracker state types kept separate to keep the tracker module compact.

import type {
  AnalyzeMediaRequest,
  AnalyzeMediaResponse,
  GazeGuardSettings,
} from "./types.ts";
import type { VideoTemporalFields } from "./videoTracks.ts";

export type AnalyzeFn = (
  request: AnalyzeMediaRequest,
) => Promise<AnalyzeMediaResponse>;

export interface TrackVideoOptions {
  video: HTMLVideoElement;
  visible: boolean;
  getSettings: () => GazeGuardSettings;
  isSiteActive: () => boolean;
  analyze: AnalyzeFn;
  onTaintedPoster?: (video: HTMLVideoElement) => void;
}

export type VideoLoopOptions = Omit<TrackVideoOptions, "video" | "visible">;

// Per-video capture, signature, timing, and temporal state shared by all tick helpers
export interface VideoState extends VideoTemporalFields {
  videoId: string;
  videoNumId: number;
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  sigCtx: CanvasRenderingContext2D;
  prevSig: Uint8Array;
  currSig: Uint8Array;
  lastAnalyzedMs: number;
  lastResponse: AnalyzeMediaResponse | undefined;
  lastSrc: string;
  taintedSrc: string | undefined;
  options: VideoLoopOptions;
  visible: boolean;
  inFlightEpoch: number | undefined;
  cachedArea: number;
  ewmaLatencyMs: number;
  hasPlayed: boolean;
  posterFailed: boolean;
  timer: ReturnType<typeof setTimeout> | undefined;
  rvfcHandle: number | undefined;
}
