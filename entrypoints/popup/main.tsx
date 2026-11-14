// Popup React root mount entrypoint.

import React from "react";
import { createRoot } from "react-dom/client";

import App from "./app.tsx";
import "./style.css";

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
