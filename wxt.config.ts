// WXT browser extension configuration with MV3 permissions, commands, and local model assets.

import { defineConfig } from "wxt";

// Strip duplicate Vite-emitted ORT WASM assets since /ort/ serves asyncify
export default defineConfig({
  modules: ["@wxt-dev/module-react"],
  vite: () => ({
    plugins: [
      {
        name: "skip-duplicate-ort-wasm",
        generateBundle(_, bundle) {
          for (const key of Object.keys(bundle)) {
            if (
              key.includes("ort-wasm-simd-threaded") &&
              key.endsWith(".wasm")
            ) {
              Reflect.deleteProperty(bundle, key);
            }
          }
        },
      },
    ],
  }),
  manifest: {
    name: "GazeGuard",
    description:
      "Fast, privacy-first local AI content and face filter for the web.",
    minimum_chrome_version: "116",
    permissions: ["storage", "offscreen", "contextMenus"],
    host_permissions: ["<all_urls>"],
    commands: {
      "toggle-pause": {
        suggested_key: { default: "Alt+G" },
        description: "Pause or resume GazeGuard protection",
      },
      "toggle-blur-mode": {
        suggested_key: { default: "Alt+Shift+B" },
        description: "Switch between Full Blur and Smart Region",
      },
      "toggle-site": {
        suggested_key: { default: "Alt+Shift+W" },
        description: "Skip or re-enable GazeGuard on the current site",
      },
    },
    content_security_policy: {
      extension_pages:
        "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'",
    },
  },
});
