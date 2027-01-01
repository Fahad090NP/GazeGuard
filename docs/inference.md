# Inference Design

Central rationale for GazeGuard's local 2-model MIT-friendly ONNX pipeline, thresholds, and MV3 runtime constraints.

## Model Pipeline

Both models are bundled under `public/models/` and run locally in the offscreen document through a single `onnxruntime-web` WebGPU/WASM runtime:

- `yolov9_t_wholebody34.onnx`: **MIT-licensed** single-pass `YOLOv9-Wholebody34-T` FP32 CNN detector (`7.81 MB`) at `640x640`, decoded from `[1, 38, 8400]`
  with Ultralytics `#727272` letterbox padding and greedy NMS (`IoU 0.45`). Shared anchor scores for `body` (0), `male` (3), and `female` (4) emit full-body
  bounding boxes and gender margins in one GPU pass with zero `GridSample`/`TopK` ops and zero FP16 upcasting.
- `nsfw_mobilenetv4.onnx`: 5-class FP16 dynamic-batch NSFW classifier (`4.78 MB`, folded entry casts) on `[batch, 3, 224, 224]` crops; normalization is embedded so inputs stay in `[0, 1]`.
  On WebGPU GPUs lacking `shader-f16`, `lib/onnxFp32.ts` losslessly upcasts `nsfw_mobilenetv4.onnx` to FP32 in memory at load time.

## Spatial Atlas, Caching, and Scheduling

- **640x640 Guttered Spatial Atlas (`lib/spatialAtlas.ts`, `lib/batchEngine.ts`, `lib/batchFlights.ts`)**: Packs up to `MAX_BATCH_SIZE = 4` images into one `ATLAS_SIZE = 640` canvas
  with `8px` gutters (bypassing the atlas when only 1 uncached bitmap remains and splitting `>=2` wide `>=2.0` batches into two `1x2` atlases), reusing RGBA zero-copy for `YOLOv9-Wholebody34-T`.
- **Stage-Bitmask Multi-Tier Cache (`lib/predictionStore.ts`)**: Every entry carries an exact `stagesRun` bitmask (`STAGE_FACES..STAGE_REGION_BOXES`, plus `STAGE_NSFW_SKIPPED`)
  merged by superset across L1 memory LRU (`2k`), L1.5 64-bit perceptual dHash (`1k`, Hamming <= 3 within aspect bucket ±1, persisted protective-only under `dhash:*`),
  L2 IndexedDB (`10k` cap, 10-day TTL), a RAM-only `128`-entry video dHash cache, and per-video `16x16` luma signature cache (`24` entries).
- **JPEG Video Capture & Tiled Detection**: Video frames capture at up to `1280px` with one synchronous JPEG `0.82` draw reused for both the `16x16` luma signature and payload.
  Wide or tall frames split into overlapping square tiles (`lib/videoPersonDetector.ts`) fused across tile boundaries, alternating with fast full-frame passes so small and occluded people
  stay covered without dropping live responsiveness. Approximate luma signature hits only reuse clean predictions; positive frames always run fresh inference for exact boxes.
- **Region Video Temporal Pipeline**: Media-age stale checks include capture time, fresh detections render padded velocity-projected tracks, coasting decays velocity through clean misses,
  and region-mode NSFW skips work when no detections exist or every detected person is already targeted. `nsfw_mobilenetv4.onnx` batch buckets stay capped at `[1, 2, 4]` on non-`f16` GPUs.
- **Bulk Cache Pre-Probe (`lookupCacheBatch`)**: Content scripts coalesce up to 64 visible image keys per microtask into a single offscreen IndexedDB read without awaiting ONNX warmup,
  avoiding duplicate inference on page reloads and hydration passes while background warmup proceeds concurrently.
- **3-Tier Priority Scheduler (`lib/inferenceScheduler.ts`)**: Serializes WebGPU/WASM execution as `VIDEO (0) > VIEWPORT (1) > PREFETCH (2)`
  with latest-frame-wins coalescing per active `videoId` and a bounded periodic viewport yield after 8 consecutive video runs.
- **Direct Offscreen Routing**: Content scripts message `offscreen.html` directly (waking via `background.ts` only when closed),
  and offscreen batches stats deltas back to `background.ts` using EWMA latency updates.

## NSFW Crops

Center cropping alone misses explicit content near the edges of wide or tall media. `computeNsfwCropWindows` instead guarantees 100% long-axis coverage with a bounded inference budget:

- Near-square, `4:3`, and `4:5` media (aspect <= 1.45) uses one full-frame letterboxed crop so no edge content is lost.
- Wider or taller media uses `count = min(16, ceil(aspect))` windows with `along = max(short, long / count)`.
- For aspect <= 16, crops stay square and overlap; beyond 16:1, crops compress along the long axis so no region is skipped.
- Per-class worst scores (`max` for `drawing`/`hentai`/`porn`/`sexy`, `min` for `neutral`) are merged across all crops in one batched `[B, 3, 224, 224]` forward pass.
- The shared canvas is filled with black `#000000` before every crop; gray padding scores as suggestive on this classifier and would cause false positives.

## MV3 Runtime Constraints

- Manifest V3 CSP permits `script-src 'self' 'wasm-unsafe-eval'` but blocks ORT module-worker proxies. Keep `ort.env.wasm.proxy = false` so both models work on browsers without WebGPU.
- ORT session creation and `session.run` calls are serialized through dedicated queues so WebGPU command encoders never collide and shared canvases are never read concurrently.
- `ort-wasm-simd-threaded.jspi.*` is mirrored into `public/ort/` on `postinstall` (`bun ./scripts/copyModels.ts`), cutting 10.3 MB vs Asyncify (requires Chromium 137+ JSPI).
- `public/ort/` is gitignored generated runtime code derived from `scripts/configs/assets.ts` and excluded from linting by `scripts/ignore.ts`.

## Thresholds And Tuning

All tunables live in `lib/constants.ts` rather than being scattered across modules. `resolveYoloThreshold` scales `YOLOv9-Wholebody34-T` detection confidence from `0.42` down to `0.18`
as strictness increases (while decoding at `YOLO_DECODE_FLOOR = 0.18` and preserving uncovered `head`/`face` fallbacks as `unknown`), while `evaluateFaces` keeps girls and women covered (`age = 25`)
and avoids false-positive blurring of clear men in female-only mode.

`blurMode: "region"` keeps live video regional: NSFW hits blur detected person boxes and never full-blur a video frame,
while still images and backgrounds still fall back to full blur when no person boxes exist.
Smart Region videos also skip full-frame preload and pending blur so playback never flashes a full-element blur before the first region detection.
