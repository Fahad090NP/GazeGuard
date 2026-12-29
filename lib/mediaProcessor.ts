// Fast JPEG pixel capture, async OffscreenCanvas encoding, frame-diff fingerprinting, and keys.

import { MAX_CAPTURE_DIMENSION } from "./constants.ts";

const FRAME_SIG_SIZE = 16;
const FRAME_SIG_PIXELS = FRAME_SIG_SIZE * FRAME_SIG_SIZE;
const VIDEO_JPEG_QUALITY = 0.74;

let sharedCaptureCanvas: HTMLCanvasElement | undefined;
let sharedCaptureCtx: CanvasRenderingContext2D | undefined;

function getCaptureSurface(): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  if (!sharedCaptureCanvas || !sharedCaptureCtx) {
    sharedCaptureCanvas = document.createElement("canvas");
    const ctx = sharedCaptureCanvas.getContext("2d");
    if (!ctx) {
      throw new Error("Failed to create 2D capture context");
    }
    sharedCaptureCtx = ctx;
  }
  return { canvas: sharedCaptureCanvas, ctx: sharedCaptureCtx };
}

function scaledDimensions(
  width: number,
  height: number,
): { width: number; height: number } {
  const scale = Math.min(1, MAX_CAPTURE_DIMENSION / Math.max(1, width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

// Encode same-origin image or canvas pixels to fast JPEG data URL, returning undefined on CORS taint
export function captureImageDataUrl(
  source: HTMLImageElement | HTMLCanvasElement,
  naturalWidth: number,
  naturalHeight: number,
): string | undefined {
  try {
    const { canvas, ctx } = getCaptureSurface();
    const dims = scaledDimensions(naturalWidth, naturalHeight);
    if (canvas.width !== dims.width || canvas.height !== dims.height) {
      canvas.width = dims.width;
      canvas.height = dims.height;
    } else {
      ctx.clearRect(0, 0, dims.width, dims.height);
    }
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
    return canvas.toDataURL("image/jpeg", 0.78);
  } catch {
    // Discard permanently tainted canvas so subsequent same-origin, blob, and canvas captures succeed
    sharedCaptureCanvas = undefined;
    sharedCaptureCtx = undefined;
    return undefined;
  }
}

// Capture a video frame synchronously as JPEG (fallback when OffscreenCanvas is unavailable)
export function captureVideoFrameDataUrl(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
): string | undefined {
  if (video.videoWidth <= 0 || video.videoHeight <= 0) return undefined;
  try {
    const dims = scaledDimensions(video.videoWidth, video.videoHeight);
    if (canvas.width !== dims.width || canvas.height !== dims.height) {
      canvas.width = dims.width;
      canvas.height = dims.height;
    }
    ctx.drawImage(video, 0, 0, dims.width, dims.height);
    return canvas.toDataURL("image/jpeg", VIDEO_JPEG_QUALITY);
  } catch {
    return undefined;
  }
}

const reusableOffscreens = new WeakMap<
  HTMLCanvasElement,
  { canvas: OffscreenCanvas; ctx: OffscreenCanvasRenderingContext2D }
>();

interface NativeUint8ToBase64 {
  prototype: { toBase64?: () => string };
}

function bytesToBase64(bytes: Uint8Array): string {
  const protoToBase64 = (Uint8Array as unknown as NativeUint8ToBase64).prototype
    .toBase64;
  if (typeof protoToBase64 === "function") {
    return protoToBase64.call(bytes);
  }
  let binary = "";
  const chunk = 0x80_00;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCodePoint(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

async function blobToJpegDataUrl(blob: Blob): Promise<string | undefined> {
  const buffer = await blob.arrayBuffer();
  if (buffer.byteLength === 0) return undefined;
  return `data:image/jpeg;base64,${bytesToBase64(new Uint8Array(buffer))}`;
}

function getReusableOffscreen(
  owner: HTMLCanvasElement,
  width: number,
  height: number,
):
  | { canvas: OffscreenCanvas; ctx: OffscreenCanvasRenderingContext2D }
  | undefined {
  let entry = reusableOffscreens.get(owner);
  if (!entry) {
    const offscreen = new OffscreenCanvas(width, height);
    const offCtx = offscreen.getContext("2d", { alpha: false });
    if (!offCtx) return undefined;
    entry = { canvas: offscreen, ctx: offCtx };
    reusableOffscreens.set(owner, entry);
  } else if (entry.canvas.width !== width || entry.canvas.height !== height) {
    entry.canvas.width = width;
    entry.canvas.height = height;
  }
  return entry;
}

// Draw a video frame once onto the opaque reusable OffscreenCanvas without clearRect overhead
export function drawVideoFrameToOffscreen(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
): OffscreenCanvas | undefined {
  if (
    video.videoWidth <= 0 ||
    video.videoHeight <= 0 ||
    typeof OffscreenCanvas === "undefined"
  ) {
    return undefined;
  }
  try {
    const dims = scaledDimensions(video.videoWidth, video.videoHeight);
    const surface = getReusableOffscreen(canvas, dims.width, dims.height);
    if (!surface) return undefined;
    surface.ctx.drawImage(video, 0, 0, dims.width, dims.height);
    return surface.canvas;
  } catch {
    reusableOffscreens.delete(canvas);
    return undefined;
  }
}

// Encode an already-drawn OffscreenCanvas frame to JPEG data URL via fast base64
export async function encodeOffscreenFrame(
  offscreen: OffscreenCanvas,
  owner: HTMLCanvasElement,
): Promise<string | undefined> {
  try {
    const blob = await offscreen.convertToBlob({
      type: "image/jpeg",
      quality: VIDEO_JPEG_QUALITY,
    });
    return await blobToJpegDataUrl(blob);
  } catch {
    reusableOffscreens.delete(owner);
    return undefined;
  }
}

// Reuse a per-video OffscreenCanvas and fast base64 encoding to eliminate per-frame GC churn
export async function captureVideoFrameAsync(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
): Promise<string | undefined> {
  const offscreen = drawVideoFrameToOffscreen(video, canvas);
  if (!offscreen) return captureVideoFrameDataUrl(video, canvas, ctx);
  return encodeOffscreenFrame(offscreen, canvas);
}

// Compute a 16x16 luma fingerprint from a video or already-drawn OffscreenCanvas
export function captureFrameSignature(
  source: HTMLVideoElement | OffscreenCanvas,
  sigCtx: CanvasRenderingContext2D,
  target: Uint8Array,
): boolean {
  const width =
    source instanceof HTMLVideoElement ? source.videoWidth : source.width;
  const height =
    source instanceof HTMLVideoElement ? source.videoHeight : source.height;
  if (width <= 0 || height <= 0) return false;
  try {
    sigCtx.drawImage(source, 0, 0, FRAME_SIG_SIZE, FRAME_SIG_SIZE);
    const { data } = sigCtx.getImageData(0, 0, FRAME_SIG_SIZE, FRAME_SIG_SIZE);
    let offset = 0;
    for (let i = 0; i < FRAME_SIG_PIXELS; i += 1) {
      const r = data[offset + 0] ?? 0;
      const g = data[offset + 1] ?? 0;
      const b = data[offset + 2] ?? 0;
      target[i + 0] = (r * 77 + g * 150 + b * 29) >> 8;
      offset += 4;
    }
    return true;
  } catch {
    return false;
  }
}

function sumBlockDiff(
  a: Uint8Array,
  b: Uint8Array,
  origin: { row: number; col: number },
  len: number,
): { sum: number; count: number } {
  let sum = 0;
  let count = 0;
  for (let dy = 0; dy < 4; dy += 1) {
    const row = (origin.row + dy) * FRAME_SIG_SIZE;
    for (let dx = 0; dx < 4; dx += 1) {
      const idx = row + origin.col + dx;
      if (idx >= len) continue;
      sum += Math.abs((a[idx + 0] ?? 0) - (b[idx + 0] ?? 0));
      count += 1;
    }
  }
  return { sum, count };
}

// Compute Mean Absolute Difference and max 4x4 block diff to catch localized motion and scene cuts
export function computeFrameDiffStats(
  a: Uint8Array,
  b: Uint8Array,
): { meanDiff: number; maxBlockDiff: number } {
  const len = Math.min(a.length, b.length);
  if (len === 0) return { meanDiff: 255, maxBlockDiff: 255 };
  let total = 0;
  let maxBlockDiff = 0;
  for (let by = 0; by < 4; by += 1) {
    for (let bx = 0; bx < 4; bx += 1) {
      const block = sumBlockDiff(a, b, { row: by * 4, col: bx * 4 }, len);
      total += block.sum;
      if (block.count > 0) {
        maxBlockDiff = Math.max(maxBlockDiff, block.sum / block.count);
      }
    }
  }
  return { meanDiff: total / len, maxBlockDiff };
}

// Compute Mean Absolute Difference [0..255] between two equal-length frame luma signatures
export function computeFrameDiff(a: Uint8Array, b: Uint8Array): number {
  return computeFrameDiffStats(a, b).meanDiff;
}

export const FRAME_SIGNATURE_LENGTH = FRAME_SIG_PIXELS;

// Compute a fast deterministic hash across 1024 sampled bytes plus tail bytes for JPEG stability
export function hashMediaData(value: string): string {
  let h1 = 0x81_1c_9d_c5;
  let h2 = 0x01_00_01_93;
  const step = Math.max(1, Math.floor(value.length / 1024));
  for (let i = 0; i < value.length; i += step) {
    const code = value.codePointAt(i) ?? 0;
    h1 = Math.imul(h1 ^ code, 0x01_00_01_93);
    h2 = Math.imul(h2 ^ (code + i), 0x85_eb_ca_6b);
  }
  const tailStart = Math.max(0, value.length - 64);
  for (let i = tailStart; i < value.length; i += 1) {
    const code = value.codePointAt(i) ?? 0;
    h1 = Math.imul(h1 ^ code, 0x01_00_01_93);
  }
  return `${(h1 >>> 0).toString(16)}_${(h2 >>> 0).toString(16)}_${String(value.length)}`;
}

// Build a deterministic cache key stripping HTTP(S) #fragments without forcing layout reads
export function buildMediaKey(src: string, element: Element): string {
  if (src.startsWith("http:") || src.startsWith("https:")) {
    const hashIdx = src.indexOf("#");
    return hashIdx === -1 ? src : src.slice(0, hashIdx);
  }
  if (src) return src;
  return `${element.tagName.toLowerCase()}:inline`;
}
