// WXT browser extension configuration with MV3 permissions and local model assets.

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
    permissions: ["storage", "offscreen", "contextMenus", "activeTab"],
    host_permissions: ["<all_urls>"],
    web_accessible_resources: [
      {
        resources: ["models/*", "ort/*"],
        matches: ["<all_urls>"],
      },
    ],
    content_security_policy: {
      extension_pages:
        "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'",
    },
  },
});
