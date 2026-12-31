# GazeGuard Privacy Policy

GazeGuard is a privacy-first browser extension that filters images and videos **100% locally on your device**.

## Data Collection & Telemetry

- **No remote servers**: Both ONNX AI models are bundled inside the extension package and execute locally via WebGPU or WebAssembly.
- **No tracking or analytics**: GazeGuard collects zero personal data, browsing history, page URLs, images, videos, diagnostics, or telemetry.
- **No data sharing or sale**: Because no user data ever leaves your browser, nothing is shared with or sold to third parties.

## Local On-Device Storage

GazeGuard stores only the minimum local state required for speed and preferences:

- **`chrome.storage.sync`**: Saves your preferences (protection status, timed snooze expiry, preset, blur mode and style, thresholds, feature toggles,
  skipped-site whitelist, and per-site rule overrides) so they sync across your signed-in browser profiles.
- **`chrome.storage.local`**: Stores aggregate local counters (items scanned, items blurred, cache hit count, and average local inference latency) shown in the popup.
- **`chrome.storage.session`**: Keeps temporary per-tab blurred-item counts for the toolbar badge; cleared automatically when the browser session ends.
- **Extension IndexedDB (`gazeguard-cache-v2`)**: Stores compact classification scores and 64-bit perceptual hashes (capped at 10,000 entries with a 10-day TTL)
  so previously scanned media resolves instantly across page reloads without re-running AI inference. Raw images, videos, and page contents are never stored.

## Network Behavior

GazeGuard never contacts any developer server or third-party API. When a webpage displays a cross-origin image whose pixels cannot be read by an in-page canvas
due to browser CORS rules, the local offscreen document fetches that image directly from the same origin the page already loaded solely to decode it in memory
for local AI inference. Decoded frames are discarded immediately after classification.

## Permission Justifications

These descriptions match the Chrome Web Store single-purpose and permission review disclosures:

- **`storage`**: Persists user settings, per-site whitelist entries, and local popup statistics.
- **`offscreen`**: Runs the local `onnxruntime-web` WebGPU/WASM inference engine in an MV3 offscreen document, which cannot run inside a Manifest V3 service worker.
- **`contextMenus`**: Adds four localized right-click actions to reveal/hide media, toggle GazeGuard on the current site, switch blur mode (Full / Region), and pause/resume protection.
- **`alarms`**: Schedules reliable timed snooze resumption across Manifest V3 service-worker restarts.
- **Host access (`*://*/*`)**: Allows GazeGuard to protect images, CSS backgrounds, inline SVGs, and videos on every HTTP and HTTPS website the user visits
  (except user-whitelisted domains) and to decode cross-origin page images locally on-device.

## Deleting Your Data

You can reset local counters anytime via **Reset Stats** in the popup, restore defaults via **Reset Defaults**, or remove all stored settings and cached scores
permanently by uninstalling GazeGuard or clearing its site data in browser settings.
