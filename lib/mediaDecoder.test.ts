// Unit tests for adaptive anonymous CDN fetch caching and offline-failure safety.

import { afterEach, describe, expect, it } from "bun:test";

import { fetchMediaBlob, resetAnonOriginsForTest } from "./mediaDecoder.ts";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  resetAnonOriginsForTest();
});

// Verify ACAO:* origins skip repeated failing credentials:include calls after first anon success
describe("fetchMediaBlob", () => {
  it("remembers CORS anonymous-only origins without poisoning offline failures", async () => {
    const calls: string[] = [];
    let offlinePhase = false;

    globalThis.fetch = ((
      _input: string | URL | Request,
      init?: RequestInit,
    ) => {
      const creds = init?.credentials ?? "same-origin";
      calls.push(creds);
      if (offlinePhase || creds === "include") {
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      return Promise.resolve(new Response(new Uint8Array([1, 2, 3])));
    }) as typeof fetch;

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
});
