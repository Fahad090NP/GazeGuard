// Unit tests for settings sanitization, blurMode validation, presets, and whitelisting.

import { describe, expect, it } from "bun:test";

import { DEFAULT_SETTINGS } from "./constants.ts";
import {
  applyPreset,
  sanitizeSettings,
  toggleWhitelistHost,
} from "./storage.ts";
import { isHostnameWhitelisted, normalizeHostname } from "./url.ts";

// Verify hostname normalization and wildcard subdomain whitelist matching
describe("normalizeHostname", () => {
  it("strips www prefix, trailing dots, and whitespace", () => {
    expect(normalizeHostname("  WWW.Example.COM. ")).toBe("example.com");
    expect(normalizeHostname("docs.github.com")).toBe("docs.github.com");
  });
});

describe("isHostnameWhitelisted", () => {
  it("matches exact domains and subdomains cleanly", () => {
    const list = ["example.com", "www.wikipedia.org"];

    expect(isHostnameWhitelisted("www.example.com", list)).toBe(true);
    expect(isHostnameWhitelisted("sub.example.com", list)).toBe(true);
    expect(isHostnameWhitelisted("notexample.com", list)).toBe(false);
    expect(isHostnameWhitelisted("en.wikipedia.org", list)).toBe(true);
  });
});

describe("sanitizeSettings", () => {
  it("clamps numeric bounds, validates blurMode, and deduplicates whitelist entries", () => {
    const result = sanitizeSettings({
      blurMode: "region",
      strictness: 5,
      blurRadiusPx: 2,
      maxVideoFps: 99,
      hoverDelayMs: 9999,
      minMediaSizePx: 999,
      whitelist: ["WWW.Example.com", "example.com", 123],
    });

    expect(result.blurMode).toBe("region");
    expect(result.strictness).toBe(1);
    expect(result.blurRadiusPx).toBe(6);
    expect(result.maxVideoFps).toBe(24);
    expect(result.hoverDelayMs).toBe(3000);
    expect(result.minMediaSizePx).toBe(200);
    expect(result.whitelist).toEqual(["example.com"]);

    const invalidMode = sanitizeSettings({ blurMode: "unknown" });
    expect(invalidMode.blurMode).toBe("full");
  });

  // Ensure invalid payloads fall back safely to default
  it("falls back to default settings on invalid input", () => {
    const result = sanitizeSettings("invalid");

    expect(result).toEqual({ ...DEFAULT_SETTINGS, whitelist: [] });
  });
});

// Verify preset overrides and whitelist toggling behavior
describe("presets and whitelist toggling", () => {
  it("applies strict preset and toggles hostnames", () => {
    const strict = applyPreset(DEFAULT_SETTINGS, "strict");

    expect(strict.preset).toBe("strict");
    expect(strict.blurMaleFaces).toBe(true);
    expect(strict.strictness).toBeCloseTo(0.8);

    const added = toggleWhitelistHost([], "www.youtube.com");

    expect(added).toEqual(["youtube.com"]);

    const removed = toggleWhitelistHost(added, "youtube.com");

    expect(removed).toEqual([]);
  });
});
