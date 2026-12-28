// Popup React root mount entrypoint with centralized design tokens.

import React from "react";
import { createRoot } from "react-dom/client";

import { DESIGN_TOKENS } from "@/lib/config.ts";

import App from "./app.tsx";
import "./style.css";

// Apply central design tokens before rendering so every stylesheet uses one palette
for (const [token, value] of Object.entries(DESIGN_TOKENS)) {
  document.documentElement.style.setProperty(token, value);
}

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
