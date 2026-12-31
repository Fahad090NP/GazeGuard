// Unit tests for same-batch flight deduplication and external flight publication.

import { describe, expect, it } from "bun:test";

import { partitionBatchItems } from "./batchFlights.ts";
import { DEFAULT_SETTINGS, ZERO_NSFW } from "./constants.ts";
import { inFlightRequests } from "./inferenceEngine.ts";
import { buildFlightKey } from "./predictionStore.ts";
import type { AnalyzeMediaRequest, AnalyzeMediaResponse } from "./types.ts";

function makeRequest(): AnalyzeMediaRequest {
  return {
    type: "analyzeMedia",
    key: "same",
    mediaKind: "image",
    src: "https://example.com/a.jpg",
    cacheProbed: true,
  };
}

// Verify duplicate keys share one flight instead of attaching as cached awaiting slots
describe("partitionBatchItems", () => {
  it("deduplicates same-batch items into one flight with all slot indices", async () => {
    const requests = [makeRequest(), makeRequest(), makeRequest()];
    const results: AnalyzeMediaResponse[] = [];
    const { awaiting, uniqueToRun } = await partitionBatchItems(
      requests,
      DEFAULT_SETTINGS,
      results,
    );

    expect(awaiting).toHaveLength(0);
    expect(uniqueToRun).toHaveLength(1);
    expect(uniqueToRun[0]?.slotIndices).toEqual([0, 1, 2]);

    const flightKey = buildFlightKey("same", DEFAULT_SETTINGS);
    expect(inFlightRequests.get(flightKey)).toBe(uniqueToRun[0]?.flightPromise);

    uniqueToRun[0]?.resolveFlight({
      raw: { nsfw: ZERO_NSFW, faces: [] },
      stagesRun: 0,
    });
    inFlightRequests.delete(flightKey);
  });
});
