# GazeGuard

Privacy-first, 100% local AI Chromium MV3 extension for real-time face, gender, and NSFW media filtering.

## Highlights

- **Zero-Leak Local AI Pipeline**: Five ONNX models bundled locally under `public/models/` run via `onnxruntime-web` WebGPU with automatic CPU WASM fallback—no external APIs or telemetry.
- **640x640 Guttered Spatial Atlas**: Packs up to 4 images into one atlas pass with 8px gutters, 1x2 landscape stacking, prominence ranking, and zero-copy RGBA reuse between `SCRFD-500M` and `YOLOv10n`.
- **Stage-Bitmask Multi-Tier Caching**: Combines an L1 in-memory LRU, L1.5 persistent 64-bit perceptual dHash (matching rotated CDN tokens across reloads),
  L2 persistent IndexedDB cache (`10k` entries, 10-day TTL), and microtask bulk pre-probing so already-scanned images never re-run AI inference on page load.
- **Real-Time Video Engine**: Uses `requestVideoFrameCallback`, adaptive latency pacing, off-main-thread `OffscreenCanvas` JPEG capture,
  single-readback frame-diff skipping, short-loop caching, and DRM poster fallback.
- **Flexible Privacy Controls**: Full Blur (zero-leak) or Smart Region overlays, three styles (`Blur`, `Dark Blur`, `Solid Cover`),
  text-safe background covers, Shadow DOM, `<svg><image>`, iframe support, separate image/video hover-reveal, timed snooze (`5m/15m/1h`),
  live tab badge counts, per-site mode overrides & whitelisting, live light/dark themes, and 4 languages (`en`, `ar`, `ur`, `tr` with RTL).

## Models (FP16 Local Bundle — 15.9 MB Total)

- `det_500m.onnx`: SCRFD-500M FP16 face detector with 5-point landmarks (`480`/`640` dynamic sizing, `1.22 MB`).
- `genderage.onnx`: InsightFace FP16 fast gender and age classifier (`96x96`, fused `Conv+BN`, `0.62 MB`).
- `gender_head.onnx`: MobileNetV4 FairFace FP16 head and upper-body gender classifier (`224x224`, dynamic batch, `4.77 MB`).
- `nsfw_mobilenetv4.onnx`: 5-class FP16 dynamic-batch MobileNetV4 NSFW classifier (`[B,3,224,224]`, multi-crop full-axis coverage, `4.78 MB`).
- `yolov10n.onnx`: NMS-free FP16 YOLOv10n person detector (`640x640`, `4.52 MB`) for headless/profile body coverage and Smart Region boxes.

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

## Scripts

```bash
bun lint            # Run all linters, code rules, Rust checks, and format check
bun format          # Format all supported files with Bun
bun run check:all   # Run lint, typecheck, and tests
bun run build       # Build Chromium MV3 extension to .output/chrome-mv3
bun run zip         # Package release zip archive
bun test            # Run unit, fixture, and ONNX smoke tests
```
