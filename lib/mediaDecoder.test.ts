// Unit tests for adaptive anonymous CDN fetch caching and offline-failure safety.

import { afterEach, describe, expect, it, spyOn } from "bun:test";

import { fetchMediaBlob, resetAnonOriginsForTest } from "./mediaDecoder.ts";

let fetchSpy: ReturnType<typeof spyOn<typeof globalThis, "fetch">> | undefined;

afterEach(() => {
  fetchSpy?.mockRestore();
  fetchSpy = undefined;
  resetAnonOriginsForTest();
});

// Verify ACAO:* origins skip repeated failing credentials:include calls after first anon success
describe("fetchMediaBlob", () => {
  it("remembers CORS anonymous-only origins without poisoning offline failures", async () => {
    const calls: string[] = [];
    let offlinePhase = false;

    fetchSpy = spyOn(globalThis, "fetch").mockImplementation(((
      _input: string | URL | Request,
      init?: RequestInit,
    ) => {
      const creds = init?.credentials ?? "same-origin";
      calls.push(creds);
      return offlinePhase || creds === "include"
        ? Promise.reject(new TypeError("Failed to fetch"))
        : Promise.resolve(new Response(new Uint8Array([1, 2, 3])));
    }) as typeof fetch);

    await fetchMediaBlob("https://cdn.example.com/a.jpg");
    await fetchMediaBlob("https://cdn.example.com/b.jpg");
    expect(calls).toEqual(["include", "omit", "omit"]);

    // Transient offline failures where both modes reject must not poison a new origin
    calls.length = 0;
    offlinePhase = true;
    await expect(
      fetchMediaBlob("https://private.example.com/c.jpg"),
    ).rejects.toThrow("Failed to fetch");

    offlinePhase = false;
    await fetchMediaBlob("https://private.example.com/d.jpg");
    expect(calls).toEqual(["include", "omit", "include", "omit"]);
  });

  it("propagates an external abort signal to the in-flight fetch", async () => {
    const signals: (AbortSignal | undefined)[] = [];
    fetchSpy = spyOn(globalThis, "fetch").mockImplementation(((
      _input: string | URL | Request,
      init?: RequestInit,
    ) => {
      signals.push(init?.signal ?? undefined);
      return Promise.reject(new TypeError("Failed to fetch"));
    }) as typeof fetch);

    // Both authenticated and anonymous fetches must observe the caller's abort signal
    const controller = new AbortController();
    await expect(
      fetchMediaBlob(
        "https://private.example.com/abort.jpg",
        controller.signal,
      ),
    ).rejects.toThrow("Failed to fetch");
    expect(signals).toHaveLength(2);
    expect(signals[0]?.aborted).toBeFalse();
    controller.abort();
    expect(signals[0]?.aborted).toBeTrue();
    expect(signals[1]?.aborted).toBeTrue();
  });
});
