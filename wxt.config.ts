// WXT browser extension configuration with MV3 permissions and local model assets.

import { defineConfig } from "wxt";

// See https://wxt.dev/api/reference/wxt/interfaces/inlineconfig.html
export default defineConfig({
  modules: ["@wxt-dev/module-react"],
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
