// Unit tests for bounded LRU cache eviction and promotion semantics.

import { describe, expect, it } from "bun:test";

import { LruCache } from "./lruCache.ts";

describe("LruCache", () => {
  it("bounds NaN capacity and preserves stored undefined values", () => {
    const cache = new LruCache<string, number | undefined>(NaN);
    cache.set("empty", undefined);
    expect(cache.has("empty")).toBe(true);
    expect(cache.get("empty")).toBeUndefined();
    cache.set("second", 2);
    expect(cache.size).toBe(1);
    expect(cache.has("empty")).toBe(false);
  });

  it("evicts the least recently used key when capacity is exceeded", () => {
    const cache = new LruCache<string, number>(2);
    cache.set("a", 1);
    cache.set("b", 2);

    // Access "a" so "b" becomes the oldest entry
    expect(cache.get("a")).toBe(1);

    cache.set("c", 3);

    expect(cache.get("b")).toBeUndefined();
    expect(cache.get("a")).toBe(1);
    expect(cache.get("c")).toBe(3);
    expect(cache.size).toBe(2);
  });

  it("updates existing keys without growing size", () => {
    const cache = new LruCache<string, number>(2);
    cache.set("a", 1);

    expect(cache.get("a")).toBe(1);

    cache.set("a", 10);

    expect(cache.get("a")).toBe(10);
    expect(cache.size).toBe(1);
  });
});
