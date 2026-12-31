// React hooks for offscreen engine status polling and localized shortcut summaries.

import { useEffect, useRef, useState } from "react";

import type { LocalizedStrings } from "@/lib/i18n.ts";
import type { EngineStatus } from "@/lib/types.ts";

export const logFailure =
  (label: string) =>
  (error: unknown): void => {
    console.warn(`popup: ${label} failed`, error);
  };

function isEngineStatus(value: unknown): value is EngineStatus {
  if (typeof value !== "object" || !value) return false;
  const candidate = value as Partial<EngineStatus>;
  return (
    (candidate.status === "loading" ||
      candidate.status === "ready" ||
      candidate.status === "error") &&
    (candidate.backend === "webgpu" || candidate.backend === "wasm")
  );
}

export function formatEngineLabel(
  engine: EngineStatus | undefined,
  strings: LocalizedStrings,
): string {
  if (!engine || engine.status === "loading") return strings.engineLoading;
  if (engine.status === "error") return strings.engineError;
  return engine.backend === "webgpu"
    ? strings.engineWebGpu
    : strings.engineWasm;
}

// Poll offscreen engine status while models are warming and allow explicit retry on error
export function useEngineStatus(): {
  engine: EngineStatus | undefined;
  retry: () => void;
} {
  const [engine, setEngine] = useState<EngineStatus | undefined>();
  const inFlightRef = useRef(false);
  const engineStatus = engine?.status;

  useEffect(() => {
    let active = true;
    const poll = (): void => {
      if (inFlightRef.current) return;
      inFlightRef.current = true;
      browser.runtime
        .sendMessage<{ type: string }, unknown>({ type: "getEngineStatus" })
        .then((res) => {
          if (active && isEngineStatus(res)) setEngine(res);
        })
        .catch(logFailure("getEngineStatus"))
        .finally(() => {
          inFlightRef.current = false;
        });
    };
    poll();

    // Keep a slow heartbeat after ready/error so Chrome idle eviction is detected
    const intervalMs =
      engineStatus === undefined || engineStatus === "loading" ? 500 : 4000;
    const timer = setInterval(poll, intervalMs);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [engineStatus]);

  const retry = (): void => {
    browser.runtime
      .sendMessage<{ type: string }, unknown>({ type: "retryWarmup" })
      .then((res) => {
        if (isEngineStatus(res)) {
          setEngine(res);
          return;
        }
        setEngine({
          status: "loading",
          backend: engine?.backend ?? "wasm",
          cacheSize: 0,
        });
      })
      .catch(logFailure("retryWarmup"));
  };

  return { engine, retry };
}

// Query browser keyboard shortcut bindings dynamically from the manifest commands API
export function useShortcutSummary(strings: LocalizedStrings): string {
  const revealHint = `${strings.shortcutAltClick}: ${strings.shortcutReveal}`;
  const [summary, setSummary] = useState<string>(revealHint);
  useEffect(() => {
    const labels: Record<string, string> = {
      "toggle-pause": strings.shortcutPause,
      "toggle-blur-mode": strings.shortcutMode,
      "toggle-site": strings.shortcutSite,
    };
    browser.commands
      .getAll()
      .then((commands) => {
        const parts: string[] = [];
        for (const cmd of commands) {
          const label = cmd.name ? labels[cmd.name] : undefined;
          if (label && cmd.shortcut) parts.push(`${cmd.shortcut}: ${label}`);
        }
        parts.push(revealHint);
        setSummary(parts.join(" • "));
      })
      .catch(logFailure("commands.getAll"));
  }, [
    revealHint,
    strings.shortcutMode,
    strings.shortcutSite,
    strings.shortcutPause,
  ]);
  return summary; // Includes the localized Alt+Click reveal hint
}
