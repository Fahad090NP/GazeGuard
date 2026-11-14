// CSS blur styling, live re-evaluation, and per-element reveal state.

import { evaluatePrediction } from "./classifier.ts";
import type {
  DetectionDecision,
  GazeGuardSettings,
  RawPrediction,
} from "./types.ts";

const STYLE_ID = "gazeguard-style";
const CLASS_BLUR = "gg-blur";
const CLASS_PENDING = "gg-blur-pending";
const CLASS_REVEALED = "gg-revealed";
const CLASS_HOVER_ENABLED = "gg-hover-enabled";

const rawPredictions = new WeakMap<HTMLElement, RawPrediction>();
const trackedElements = new Set<HTMLElement>();

function buildCss(settings: GazeGuardSettings): string {
  const gray = settings.grayscale ? " grayscale(100%)" : "";
  const blurFilter = `blur(${String(settings.blurRadiusPx)}px)${gray}`;
  const hoverRule = settings.revealOnHover
    ? `
html.${CLASS_HOVER_ENABLED} .${CLASS_BLUR}:hover {
  filter: none !important;
  transition-delay: ${String(settings.hoverDelayMs)}ms !important;
}
`
    : "";

  return `
.${CLASS_BLUR},
.${CLASS_PENDING} {
  filter: ${blurFilter} !important;
  transition: filter 0.18s ease !important;
}
.${CLASS_REVEALED} {
  filter: none !important;
}
${hoverRule}
`;
}

// Inject or update the single page stylesheet without touching inline element styles
export function syncBlurStyles(settings: GazeGuardSettings): void {
  const root = document.documentElement;
  root.classList.toggle(CLASS_HOVER_ENABLED, settings.revealOnHover);

  let style = document.querySelector(`#${STYLE_ID}`);
  if (!(style instanceof HTMLStyleElement)) {
    style = document.createElement("style");
    style.id = STYLE_ID;
    const target = document.querySelector("head") ?? root;
    target.append(style);
  }
  style.textContent = buildCss(settings);
}

export function markPendingBlur(
  element: HTMLElement,
  settings: GazeGuardSettings,
): void {
  if (settings.blurryStart && !element.classList.contains(CLASS_REVEALED)) {
    element.classList.add(CLASS_PENDING);
  }
}

export function clearBlur(element: HTMLElement): void {
  element.classList.remove(CLASS_BLUR, CLASS_PENDING);
  delete element.dataset["ggReason"];
}

export function applyDecision(
  element: HTMLElement,
  decision: DetectionDecision,
  raw?: RawPrediction,
): void {
  trackedElements.add(element);
  if (raw) {
    rawPredictions.set(element, raw);
  }
  element.classList.remove(CLASS_PENDING);

  if (decision.shouldBlur) {
    element.classList.add(CLASS_BLUR);
    element.dataset["ggReason"] = decision.reason;
  } else {
    element.classList.remove(CLASS_BLUR);
    delete element.dataset["ggReason"];
  }
}

export function toggleManualReveal(element: HTMLElement): boolean {
  if (!element.classList.contains(CLASS_BLUR)) return false;
  element.classList.toggle(CLASS_REVEALED);
  return true;
}

// Re-evaluate all previously scanned elements when settings change without re-running ML
export function reevaluateTrackedElements(
  settings: GazeGuardSettings,
  activeForSite: boolean,
): void {
  syncBlurStyles(settings);
  for (const element of trackedElements) {
    if (!element.isConnected) {
      trackedElements.delete(element);
      continue;
    }
    if (!activeForSite) {
      clearBlur(element);
      continue;
    }

    // Re-run policy evaluation in memory using cached raw model predictions
    const raw = rawPredictions.get(element);
    if (raw) {
      applyDecision(element, evaluatePrediction(raw, settings));
    }
  }
}
