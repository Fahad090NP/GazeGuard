# Inference Design

Central rationale for GazeGuard's local ONNX pipeline, thresholds, and MV3 runtime constraints.

## Model Pipeline

All five models are bundled under `public/models/` and run locally in the offscreen document through a single `onnxruntime-web` WebGPU/WASM runtime:

- `yolov10n.onnx`: NMS-free full-body person detection at `640x640`, decoded from `[1, 300, 6]`.
- `det_500m.onnx`: SCRFD-500M face detection with 5-point landmarks at dynamic resolutions (`384`, `480`, `640`).
- `genderage.onnx`: InsightFace gender and age logits on `96x96` face crops, batched up to `MAX_BATCH_SIZE`.
- `gender_head.onnx`: MobileNetV4 head and upper-body gender classifier on `224x224` crops.
- `nsfw_mobilenetv4.onnx`: 5-class NSFW classifier on `224x224` crops; ImageNet normalization is embedded in the graph, so inputs stay in `[0, 1]`.

## NSFW Crops

Center cropping alone misses explicit content near the edges of wide or tall media. `computeNsfwCropWindows` instead guarantees 100% long-axis coverage with a bounded inference budget:

- Near-square media (aspect <= 1.35) uses one centered square crop.
- Wider or taller media uses `count = min(16, ceil(aspect))` windows with `along = max(short, long / count)`.
- For aspect <= 16, crops stay square and overlap; beyond 16:1, crops compress along the long axis so no region is skipped.
- The worst `porn * 1.4 + hentai * 1.4 + sexy` score wins, with an early exit when explicit probability reaches `0.45`.
- The shared canvas is cleared before every crop so transparent PNG/WebP pixels never blend with the previous crop.

## Face Geometry

- SCRFD score floor `0.22` matches the strictness `1.0` classifier floor; `SCRFD_MAX_FACES = 64` supports dense `2x2` atlases.
- `computeSafeEyeRollAngle` only de-rotates when inter-ocular distance exceeds `max(2, boxWidth * 0.18)`, avoiding profile-face jitter.
- `renderFaceToChw` uses a `1.5x` square crop to preserve forehead, hair, and hijab; `buildFaceHeadCrop` uses a `1.6x` crop for the head model.
- `buildUpperBodyCrop` scales differently for standing (height/width >= 1.5) and seated subjects so head and shoulders stay centered.

## MV3 Runtime Constraints

- Manifest V3 CSP permits `script-src 'self' 'wasm-unsafe-eval'` but blocks ORT module-worker proxies. Keep `ort.env.wasm.proxy = false` so all five models work on browsers without WebGPU.
- ORT session creation and `session.run` calls are serialized through dedicated queues so WebGPU command encoders never collide and shared canvases are never read concurrently.
- `ort-wasm-simd-threaded.asyncify.*` is mirrored into `public/ort/` on `postinstall` (`bun ./scripts/copyModels.ts`), and `wasmPaths` points there for offline loading.
- `public/ort/` is gitignored generated runtime code derived from `scripts/configs/assets.ts` and excluded from linting by `scripts/ignore.ts`.

## Thresholds And Tuning

All tunables live in `lib/constants.ts` rather than being scattered across modules. Strictness presets scale detection and classifier floors together;
keep `MAX_CAPTURE_DIMENSION`, `SCRFD_*_SIZE`, and atlas layout in sync so upscaling does not outrun model resolution.
