# GazeGuard

Privacy-first, local AI Chrome/MV3 extension for real-time face, gender, and NSFW media filtering.

## Architecture

- **Content Script (`entrypoints/content.ts`)**: Viewport-prioritized scanning (`IntersectionObserver` + `MutationObserver` + Shadow DOM + `allFrames`),
  smart decorative/UI icon filtering, same-origin pixel capture, and per-video throttled frame sampling with temporal hysteresis.
- **Background Service Worker (`entrypoints/background.ts`)**: Singleton offscreen lifecycle lock, IPC routing, context menus, toolbar badge status, and debounced local statistics.
- **Offscreen Inference (`entrypoints/offscreen/`)**: Runs `YOLOv10n` (NMS-free person detection), `SCRFD-500M` (face + 5-point landmarks),
  `InsightFace genderage` + `MobileNetV4` head classifier (face & upper-body gender), and `MobileNetV4` (NSFW) on one unified
  `onnxruntime-web` WebGPU/WASM runtime with 100% locally bundled models (`public/models/`) and an O(1) LRU prediction cache.
- **Popup (`entrypoints/popup/`)**: Preset modes (`Modest`, `Strict`, `NSFW`, `Custom`), per-site whitelist toggle, live sliders, and local telemetry.

## Shortcuts

- `Alt+G`: Pause or resume protection
- `Alt+Click`: Toggle reveal on a blurred element

## Scripts

```bash
bun lint            # Run all linters, code rules, Rust checks, and format check
bun format          # Format all supported files with Bun
bun run check:all   # Run lint, typecheck, and tests
bun run build       # Build Chrome MV3 extension to .output/chrome-mv3
bun test            # Run unit and fixture integration tests
```
