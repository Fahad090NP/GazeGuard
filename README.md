# GazeGuard

Privacy-first, 100% local AI Chromium MV3 extension for real-time face, gender, and NSFW media filtering.

## Highlights

- **Zero-Leak Local AI Pipeline**: Two ONNX models bundled locally under `public/models/` run via `onnxruntime-web` WebGPU
  (FP32-native detector + in-memory FP16→FP32 NSFW upcast on non-`f16` GPUs) with automatic CPU WASM fallback—no external APIs or telemetry.
- **640x640 Guttered Spatial Atlas**: Packs up to 4 images into one atlas pass with 8px gutters, 1x2 landscape stacking, prominence ranking, and zero-copy RGBA reuse for `YOLOv9-Wholebody34-T`.
- **Stage-Bitmask Multi-Tier Caching**: Combines an L1 in-memory LRU, L1.5 persistent 64-bit perceptual dHash (matching rotated CDN tokens across reloads),
  L2 persistent IndexedDB cache (`10k` entries, 10-day TTL), and microtask bulk pre-probing so already-scanned images never re-run AI inference on page load.
- **Real-Time Video Engine**: Uses `requestVideoFrameCallback`, adaptive latency pacing, off-main-thread `OffscreenCanvas` WebP capture (JPEG fallback),
  signature-first `16x16` frame caching, quarter-second time caching, YouTube thumbnail pre-detection, and instant DRM/seek recovery.
- **Flexible Privacy Controls**: Full Blur (zero-leak) or Smart Region overlays, three styles (`Blur`, `Dark Blur`, `Solid Cover`),
  text-safe background covers, Shadow DOM, `<svg><image>`, iframe support, separate image/video hover-reveal, timed snooze (`5m/15m/1h`),
  live tab badge counts, per-site mode overrides & whitelisting, live light/dark themes, and 4 languages (`en`, `ar`, `ur`, `tr` with RTL).

## Models & Runtime (Local Bundle — ~30.3 MB Total)

- `yolov9_t_wholebody34.onnx`: **MIT-licensed** single-pass `YOLOv9-Wholebody34-T` FP32 CNN detector (`640x640`, `7.81 MB`)
  detecting bodies, females, and males in one pass with zero `GridSample`/`TopK` ops.
- `nsfw_mobilenetv4.onnx`: 5-class FP16 dynamic-batch MobileNetV4 NSFW classifier (`[B,3,224,224]`, multi-crop full-axis coverage, `4.78 MB`).
- `ort-wasm-simd-threaded.jspi.wasm`: bundled `onnxruntime-web` WebAssembly JSPI runtime (`17.09 MB`) enabling local WebGPU/WASM execution.

## Requirements & Installation

Requires Chrome, Edge, Brave, or another Chromium MV3 browser version **137+** (WebAssembly JSPI and ES2024 APIs).

```bash
bun install
bun run build
```

Load `.output/chrome-mv3` via `chrome://extensions` with **Developer mode** enabled (`Load unpacked`).

## Shortcuts

Customize browser shortcuts anytime at `chrome://extensions/shortcuts`:

- `Alt+G`: Pause or resume protection
- `Alt+Shift+B`: Switch between Full Blur and Smart Region
- `Alt+Shift+W`: Skip or re-enable GazeGuard on the current site
- `Alt+Click`: Toggle reveal on any blurred image, video, or background (works behind click-shields and inside Shadow DOM)

## Privacy & Docs

- [Privacy Policy](docs/privacy.md): Local-only processing guarantee, on-device storage breakdown, and Chrome Web Store permission justifications.
- [Inference Design](docs/inference.md): Spatial atlas, stage-bitmask caching, NSFW crop coverage, face geometry, and MV3 runtime constraints.
- [Third-Party Licenses](THIRD_PARTY_LICENSES.md): Notices for bundled models and runtime libraries.
  **Warning:** `nsfw_mobilenetv4.onnx` has unverified upstream provenance — verify its license or replace it before public store redistribution.

## License

GazeGuard is released under the [MIT License](LICENSE).

## Scripts

```bash
bun lint            # Run all linters, code rules, Rust checks, and format check
bun format          # Format all supported files with Bun
bun run check:all   # Run lint, typecheck, and tests
bun run build       # Build Chromium MV3 extension to .output/chrome-mv3
bun run zip         # Package release zip archive
bun test            # Run unit, fixture, and ONNX smoke tests
```
