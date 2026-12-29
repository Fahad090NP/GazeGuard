// Popup React root mount entrypoint with live light and dark design tokens.

import React from "react";
import { createRoot } from "react-dom/client";

import { DESIGN_TOKENS, LIGHT_THEME_OVERRIDES } from "@/lib/config.ts";
import { detectUiLocale, isRtlLocale } from "@/lib/i18n.ts";

import App from "./app.tsx";
import "./style.css";

function applyThemeTokens(isLight: boolean): void {
  const palette: Readonly<Record<string, string>> = isLight
    ? { ...DESIGN_TOKENS, ...LIGHT_THEME_OVERRIDES }
    : DESIGN_TOKENS;
  for (const [token, value] of Object.entries(palette)) {
    document.documentElement.style.setProperty(token, value);
  }
}

// Apply locale direction before React mounts to avoid mutating globals inside hooks
const activeLocale = detectUiLocale();
document.documentElement.lang = activeLocale;
document.documentElement.dir = isRtlLocale(activeLocale) ? "rtl" : "ltr";

// Apply central design tokens and follow live OS light/dark theme changes
const colorQuery = globalThis.matchMedia("(prefers-color-scheme: light)");
applyThemeTokens(colorQuery.matches);
colorQuery.addEventListener("change", (event) => {
  applyThemeTokens(event.matches);
});

const rootElement = document.querySelector("#root");
if (!rootElement) {
  throw new Error("Missing #root mount element");
}

// Mount the popup application inside React StrictMode
createRoot(rootElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
