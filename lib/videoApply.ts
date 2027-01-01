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
import { exitPiPIfBlurredVideo, updateVideoTracks } from "./videoTracks.ts";

export function exitPiPIfBlurred(state: VideoState): void {
  exitPiPIfBlurredVideo(
    state.video,
    state.isBlurred,
    state.options.isSiteActive() && state.options.getSettings().blurVideos,
  );
}

function applyPositiveFrame(
  state: VideoState,
  response: AnalyzeMediaResponse,
  dtMs: number,
): void {
  state.positiveStreak += 1;
  state.negativeStreak = 0;
  const regions = response.decision.regions;
  if (regions && regions.length > 0)
    state.tracks = updateVideoTracks(state.tracks, regions, dtMs);
  if (state.positiveStreak < VIDEO_POSITIVE_THRESHOLD) return;
  state.isBlurred = true;

  // Current-frame boxes are exact; smoothed tracks only coast through brief face misses
  const decision =
    response.decision.reason !== "nsfw" &&
    response.decision.reason !== "error" &&
    !(regions && regions.length > 0) &&
    state.tracks.length > 0
      ? { ...response.decision, regions: state.tracks.map((t) => t.box) }
      : response.decision;
  applyDecision(state.video, decision, response.raw, response.stagesRun);
  exitPiPIfBlurred(state);
}

// Clear clean unblurred videos immediately; bypass hysteresis on paused frames and coast live misses
export function applyTemporalDecision(
  state: VideoState,
  shouldBlurFrame: boolean,
  response: AnalyzeMediaResponse,
  dtMs = 200,
): void {
  if (shouldDropTracksForFullNsfw(response.decision)) state.tracks = [];
  if (shouldBlurFrame) {
    applyPositiveFrame(state, response, dtMs);
    return;
  }

  // Count clean misses and coast existing tracks through the hysteresis window
  state.negativeStreak += 1;
  state.positiveStreak = 0;
  if (
    !state.video.paused &&
    state.isBlurred &&
    state.negativeStreak <
      resolveNegativeThreshold(
        state.ewmaLatencyMs,
        state.options.getSettings().maxVideoFps,
      )
  ) {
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

  state.isBlurred = false;
  state.tracks = [];
  applyDecision(
    state.video,
    response.decision,
    response.raw,
    response.stagesRun,
  );
}
