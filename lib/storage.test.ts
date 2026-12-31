// Unit tests for settings sanitization, blurMode validation, presets, and whitelisting.

import { describe, expect, it } from "bun:test";

import { DEFAULT_SETTINGS } from "./constants.ts";
import { detectUiLocale, isRtlLocale } from "./i18n.ts";
import {
  applyPreset,
  diffSettings,
  isProtectionPaused,
  resolveEffectiveSettings,
  sanitizeSettings,
  toggleWhitelistHost,
} from "./storage.ts";
import {
  isHostnameWhitelisted,
  isValidWhitelistHost,
  normalizeHostname,
  safeHostname,
} from "./url.ts";

// Verify hostname normalization, strict host validation, and HTTP(S)-only tab URL guards
describe("normalizeHostname", () => {
  it("strips schemes, paths, ports, www prefix, trailing dots, and whitespace", () => {
    expect(normalizeHostname("  WWW.Example.COM. ")).toBe("example.com");
    expect(normalizeHostname("docs.github.com")).toBe("docs.github.com");
    expect(normalizeHostname("javascript://evil.com")).toBe("");
    expect(normalizeHostname("HTTPS://Example.com/path")).toBe("example.com");
    expect(
      normalizeHostname("https://www.Example.com:8443/feed?tab=1#top"),
    ).toBe("example.com");
    expect(normalizeHostname("[2001:db8::1]:8080")).toBe("[2001:db8::1]");
    expect(isValidWhitelistHost("example.com")).toBe(true);
    expect(isValidWhitelistHost("[2001:db8::1]")).toBe(true);
    expect(isValidWhitelistHost("foo bar.com")).toBe(false);
    expect(isValidWhitelistHost("a..b.com")).toBe(false);
    expect(isValidWhitelistHost("-bad.com")).toBe(false);
    expect(isValidWhitelistHost("bad-.com")).toBe(false);
    expect(isValidWhitelistHost("[:]")).toBe(false);
    expect(isValidWhitelistHost("[:::]")).toBe(false);
    expect(isValidWhitelistHost("localhost")).toBe(false);
    expect(safeHostname("chrome://extensions")).toBe("");
    expect(safeHostname("about:blank")).toBe("");
    expect(safeHostname("https://news.ycombinator.com/item?id=1")).toBe(
      "news.ycombinator.com",
    );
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
      blurStyle: "darkBlur",
      strictness: 5,
      blurRadiusPx: 2,
      maxVideoFps: 99,
      hoverDelayMs: 9999,
      minMediaSizePx: 999,
      whitelist: ["WWW.Example.com", "example.com", 123],
    });

    expect(result.blurMode).toBe("region");
    expect(result.blurStyle).toBe("darkBlur");
    expect(result.strictness).toBe(1);
    expect(result.blurRadiusPx).toBe(6);
    expect(result.maxVideoFps).toBe(24);
    expect(result.hoverDelayMs).toBe(3000);
    expect(result.minMediaSizePx).toBe(200);

    // Persisted sliders snap to descriptor steps and junk hosts are dropped
    const aligned = sanitizeSettings({
      ...DEFAULT_SETTINGS,
      blurRadiusPx: 7,
      hoverDelayMs: 51,
      whitelist: ["foo bar", "example.com"],
    });
    expect(aligned.blurRadiusPx).toBe(8);
    expect(aligned.hoverDelayMs).toBe(50);
    expect(aligned.whitelist).toEqual(["example.com"]);
    expect(result.whitelist).toEqual(["example.com"]);

    const invalidMode = sanitizeSettings({
      blurMode: "unknown",
      blurStyle: "neon",
      strictness: NaN,
      blurRadiusPx: Infinity,
    });
    expect(invalidMode.blurMode).toBe("full");
    expect(invalidMode.blurStyle).toBe("blur");
    expect(invalidMode.strictness).toBe(DEFAULT_SETTINGS.strictness);
    expect(invalidMode.blurRadiusPx).toBe(DEFAULT_SETTINGS.blurRadiusPx);

    // Enforce bounded whitelist (200) and siteProfiles (80) caps
    const manyHosts = Array.from(
      { length: 220 },
      (_, idx) => `site${String(idx)}.example.com`,
    );
    const manyProfiles = Object.fromEntries(
      Array.from({ length: 95 }, (_, idx) => [
        `p${String(idx)}.example.com`,
        { blurMode: "region" },
      ]),
    );
    const capped = sanitizeSettings({
      whitelist: manyHosts,
      siteProfiles: manyProfiles,
    });
    expect(capped.whitelist).toHaveLength(200);
    expect(Object.keys(capped.siteProfiles)).toHaveLength(80);
  });

  // Ensure invalid payloads fall back safely to default
  it("falls back to default settings on invalid input", () => {
    const result = sanitizeSettings("invalid");

    expect(result).toEqual({
      ...DEFAULT_SETTINGS,
      whitelist: [],
      siteProfiles: {},
    });
  });

  it("migrates legacy revealOnHover and resolves per-site profile overrides", () => {
    const migrated = sanitizeSettings({ revealOnHover: true });
    expect(migrated.revealImagesOnHover).toBe(true);
    expect(migrated.revealVideosOnHover).toBe(true);

    const withProfile = sanitizeSettings({
      siteProfiles: {
        "WWW.Example.com": { blurMode: "region", strictness: 0.9 },
      },
    });
    const effective = resolveEffectiveSettings(withProfile, [
      "sub.example.com",
    ]);
    expect(effective.blurMode).toBe("region");
    expect(effective.strictness).toBeCloseTo(0.9, 5);
    expect(resolveEffectiveSettings(withProfile, ["other.org"]).blurMode).toBe(
      "full",
    );
  });
});

// Verify patch diffs contain only fields the user actually changed
describe("diffSettings", () => {
  it("returns only changed scalar and whitelist fields", () => {
    expect(diffSettings(DEFAULT_SETTINGS, DEFAULT_SETTINGS)).toEqual({});
    expect(
      diffSettings(DEFAULT_SETTINGS, {
        ...DEFAULT_SETTINGS,
        strictness: 0.9,
        whitelist: ["example.com"],
      }),
    ).toEqual({ strictness: 0.9, whitelist: ["example.com"] });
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

    // Removing a subdomain also removes the matching parent domain entry
    expect(toggleWhitelistHost(["example.com"], "sub.example.com")).toEqual([]);
    expect(toggleWhitelistHost(["sub.example.com"], "example.com")).toEqual([]);
  });

  it("evaluates timed snooze windows and RTL locale detection cleanly", () => {
    expect(isProtectionPaused(DEFAULT_SETTINGS, 1000)).toBe(false);
    expect(
      isProtectionPaused({ ...DEFAULT_SETTINGS, snoozeUntilMs: 5000 }, 1000),
    ).toBe(true);
    expect(
      isProtectionPaused({ ...DEFAULT_SETTINGS, snoozeUntilMs: 5000 }, 6000),
    ).toBe(false);
    expect(isRtlLocale(detectUiLocale("ar-SA"))).toBe(true);
    expect(isRtlLocale(detectUiLocale("ur-PK"))).toBe(true);

    // Turkish uses LTR layout despite its non-Latin characters
    expect(isRtlLocale(detectUiLocale("tr-TR"))).toBe(false);
    expect(detectUiLocale("en-US")).toBe("en");
  });
});
