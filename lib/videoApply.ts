// Live-video temporal decision application for positive frames, coasting, and blur clearing.

import { applyDecision } from "./blurController.ts";
import { VIDEO_POSITIVE_THRESHOLD } from "./constants.ts";
import type { AnalyzeMediaResponse } from "./types.ts";
import {
  buildCoastedDecision,
  resolveNegativeThreshold,
  shouldDropTracksForFullNsfw,
} from "./videoDecisions.ts";
import type { VideoState } from "./videoState.ts";
import {
  exitPiPIfBlurredVideo,
  projectTrackBox,
  updateVideoTracks,
} from "./videoTracks.ts";

export function exitPiPIfBlurred(state: VideoState): void {
  exitPiPIfBlurredVideo(
    state.video,
    state.isBlurred,
    state.options.isSiteActive() && state.options.getSettings().blurVideos,
  );
}

// Use projected tracked regions with padding and velocity lead for positive decisions
function choosePositiveDecision(
  state: VideoState,
  response: AnalyzeMediaResponse,
  aheadMs: number,
): AnalyzeMediaResponse["decision"] {
  const regions = response.decision.regions;
  if (regions && regions.length > 0 && response.decision.reason !== "error") {
    const fresh = state.tracks
      .filter((track) => track.missed === 0)
      .map((track) => projectTrackBox(track, aheadMs));
    return {
      ...response.decision,
      regions: fresh.length > 0 ? fresh : regions,
    };
  }
  if (
    response.decision.reason !== "nsfw" &&
    response.decision.reason !== "error" &&
    state.tracks.length > 0
  ) {
    return {
      ...response.decision,
      regions: state.tracks.map((track) => projectTrackBox(track, aheadMs)),
    };
  }
  return response.decision;
}

function applyPositiveFrame(
  state: VideoState,
  response: AnalyzeMediaResponse,
  dtMs: number,
  aheadMs: number,
): void {
  state.positiveStreak += 1;
  state.negativeStreak = 0;
  const regions = response.decision.regions;
  if (regions && regions.length > 0)
    state.tracks = updateVideoTracks(state.tracks, regions, dtMs);
  if (state.positiveStreak < VIDEO_POSITIVE_THRESHOLD) return;
  state.isBlurred = true;
  const decision = choosePositiveDecision(state, response, aheadMs);
  applyDecision(state.video, decision, response.raw, response.stagesRun);
  exitPiPIfBlurred(state);
}

// Count clean misses and coast existing tracks through the hysteresis window
function applyNegativeDecision(
  state: VideoState,
  response: AnalyzeMediaResponse,
  dtMs: number,
): void {
  state.negativeStreak += 1;
  state.positiveStreak = 0;
  const withinHysteresis =
    !state.video.paused &&
    state.isBlurred &&
    state.negativeStreak <
      resolveNegativeThreshold(
        state.ewmaLatencyMs,
        state.options.getSettings().maxVideoFps,
      );
  if (withinHysteresis) {
    if (state.tracks.length > 0) {
      const previousBoxes = state.tracks.map((track) => track.box);
      state.tracks = updateVideoTracks(state.tracks, [], dtMs);
      const coastBoxes =
        state.tracks.length > 0
          ? state.tracks.map((track) => track.box)
          : previousBoxes;
      const coasted = buildCoastedDecision(response.decision, coastBoxes);
      applyDecision(state.video, coasted, response.raw, response.stagesRun);
    }
    return;
  }

  // Clear blur only after the negative hysteresis window has fully elapsed
  state.isBlurred = false;
  state.tracks = [];
  applyDecision(
    state.video,
    response.decision,
    response.raw,
    response.stagesRun,
  );
}

// Clear clean unblurred videos immediately; bypass hysteresis on paused frames and coast live misses
export function applyTemporalDecision(
  state: VideoState,
  shouldBlurFrame: boolean,
  response: AnalyzeMediaResponse,
  timing: { dtMs?: number; aheadMs?: number } = {},
): void {
  const dtMs = timing.dtMs ?? 200;
  if (shouldDropTracksForFullNsfw(response.decision)) state.tracks = [];
  if (shouldBlurFrame) {
    applyPositiveFrame(state, response, dtMs, timing.aheadMs ?? 0);
    return;
  }
  applyNegativeDecision(state, response, dtMs);
}
