# Inference Design

Central rationale for GazeGuard's local ONNX pipeline, thresholds, and MV3 runtime constraints.

## Model Pipeline

All five models are bundled under `public/models/` and run locally in the offscreen document through a single `onnxruntime-web` WebGPU/WASM runtime:

- `yolov10n.onnx`: NMS-free FP16 full-body person detection (`4.52 MB`) at `640x640`, decoded from `[1, 300, 6]` with Ultralytics `#727272` letterbox padding.
- `det_500m.onnx`: SCRFD-500M FP16 face detection (`1.22 MB`) with 5-point landmarks at dynamic resolutions (`480`, `640`), distinct stride params (`anchors_8/16/32`), retaining edge-cropped faces.
- `genderage.onnx`: InsightFace FP16 gender/age (`0.62 MB`, 31 fused `Conv+BN` pairs) on `96x96` crops with dynamic `[batch, 3]` output metadata and `[1, 2, 4, 8, 16, 32]` WebGPU buckets.
- `gender_head.onnx`: MobileNetV4 FairFace FP16 head and upper-body gender classifier (`4.77 MB`, `0=female, 1=male`) on `224x224` crops with dynamic batching and symmetric margins.
- `nsfw_mobilenetv4.onnx`: 5-class FP16 dynamic-batch NSFW classifier (`4.78 MB`, folded entry casts) on `[batch, 3, 224, 224]` crops; normalization is embedded so inputs stay in `[0, 1]`.

## Spatial Atlas, Caching, and Scheduling

- **640x640 Guttered Spatial Atlas (`lib/spatialAtlas.ts`, `lib/batchEngine.ts`, `lib/batchFlights.ts`)**: Packs up to `MAX_BATCH_SIZE = 4` images into one `640x640` canvas
  with `8px` gutters (bypassing the atlas when only 1 uncached bitmap remains), reading RGBA once and reusing it zero-copy for `SCRFD-500M` and `YOLOv10n`.
- **Stage-Bitmask Multi-Tier Cache (`lib/predictionStore.ts`)**: Every entry carries an exact `stagesRun` bitmask (`STAGE_FACES..STAGE_REGION_BOXES`) merged by superset
  across L1 memory LRU (`2k`), L1.5 64-bit perceptual dHash (`1k`, Hamming <= 3 within aspect bucket ±1, persisted under `dhash:*`), and L2 IndexedDB (`10k` cap, 10-day TTL).
- **Bulk Cache Pre-Probe (`lookupCacheBatch`)**: Content scripts coalesce up to 64 visible image keys per microtask into a single offscreen IndexedDB read that runs before ONNX model warmup,
  avoiding duplicate inference on page reloads and hydration passes.
- **3-Tier Priority Scheduler (`lib/inferenceScheduler.ts`)**: Serializes WebGPU/WASM execution as `VIDEO (0) > VIEWPORT (1) > PREFETCH (2)`
  with latest-frame-wins coalescing per active `videoId`, closing superseded `ImageBitmap`s immediately.
- **Direct Offscreen Routing**: Content scripts message `offscreen.html` directly (waking via `background.ts` only when closed),
  and offscreen batches stats deltas back to `background.ts` using EWMA latency updates.

## NSFW Crops

Center cropping alone misses explicit content near the edges of wide or tall media. `computeNsfwCropWindows` instead guarantees 100% long-axis coverage with a bounded inference budget:

- Near-square media (aspect <= 1.25) uses one centered square crop.
- Wider or taller media uses `count = min(16, ceil(aspect))` windows with `along = max(short, long / count)`.
- For aspect <= 16, crops stay square and overlap; beyond 16:1, crops compress along the long axis so no region is skipped.
- The worst `porn * 1.4 + hentai * 1.4 + sexy` score across all crops wins, computed in one batched `[B, 3, 224, 224]` forward pass.
- The shared canvas is filled with neutral gray `#808080` before every crop so transparent PNG/WebP pixels never turn black or blend with the previous crop.

## Face Geometry

- SCRFD score floor `0.22` matches the strictness `1.0` classifier floor; `SCRFD_MAX_FACES = 64` supports dense `2x2` atlases.
- `computeSafeEyeRollAngle` only de-rotates when inter-ocular distance exceeds `max(2, boxWidth * 0.18)`, avoiding profile-face jitter.
- `renderFaceToChw` uses a `1.5x` square crop to preserve forehead, hair, and hijab; `buildFaceHeadCrop` uses a `1.6x` crop for the head model.
- `buildUpperBodyCrop` scales differently for standing (height/width >= 1.5) and seated subjects so head and shoulders stay centered.

## MV3 Runtime Constraints

- Manifest V3 CSP permits `script-src 'self' 'wasm-unsafe-eval'` but blocks ORT module-worker proxies. Keep `ort.env.wasm.proxy = false` so all five models work on browsers without WebGPU.
- ORT session creation and `session.run` calls are serialized through dedicated queues so WebGPU command encoders never collide and shared canvases are never read concurrently.
- `ort-wasm-simd-threaded.jspi.*` is mirrored into `public/ort/` on `postinstall` (`bun ./scripts/copyModels.ts`), cutting 10.3 MB vs Asyncify (requires Chromium 137+ JSPI).
- `public/ort/` is gitignored generated runtime code derived from `scripts/configs/assets.ts` and excluded from linting by `scripts/ignore.ts`.

## Thresholds And Tuning

All tunables live in `lib/constants.ts` rather than being scattered across modules. Strictness presets scale detection and classifier floors together;
keep `MAX_CAPTURE_DIMENSION`, `SCRFD_*_SIZE`, and atlas layout in sync so upscaling does not outrun model resolution.
