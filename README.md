# GazeGuard

Privacy-first, local AI Chrome/MV3 extension for real-time face, gender, and NSFW media filtering.

## Architecture

- **Content Script (`entrypoints/content.ts`)**: Viewport-prioritized scanning (`IntersectionObserver` + `MutationObserver` + Shadow DOM + `allFrames`), smart decorative/UI icon filtering, same-origin pixel capture, and per-video `requestVideoFrameCallback` sampling with temporal hysteresis.
- **Background Service Worker (`entrypoints/background.ts`)**: Singleton offscreen lifecycle lock, IPC routing, context menus, toolbar badge status, and debounced local statistics.
- **Offscreen Inference (`entrypoints/offscreen/`)**: Runs `@vladmandic/human` (`blazeface` + `faceres`) and `nsfwjs` on a single shared WebGL/WASM TF.js runtime with 100% locally bundled models (`public/models/`), aspect-preserving letterboxing, and an O(1) LRU prediction cache.
- **Popup (`entrypoints/popup/`)**: Preset modes (`Balanced`, `Strict`, `NSFW`, `Custom`), per-site whitelist toggle, live sliders, and local telemetry.

## Shortcuts

- `Alt+G`: Pause or resume protection
- `Alt+Click`: Toggle reveal on a blurred element

## Scripts

```bash
bun run build       # Build Chrome MV3 extension to .output/chrome-mv3
bun test            # Run unit and fixture integration tests
bun run check:all   # Format, typecheck, ESLint, Stylelint, Markdownlint, and code rules
```
