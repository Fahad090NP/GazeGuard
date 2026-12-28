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

function readBlobAsDataUrl(blob: Blob): Promise<string | undefined> {
  const { promise, resolve } = Promise.withResolvers<{ dataUrl?: string }>();
  const reader = new FileReader();
  reader.addEventListener("load", () => {
    resolve(
      typeof reader.result === "string" ? { dataUrl: reader.result } : {},
    );
  });
  reader.addEventListener("error", () => {
    resolve({});
  });
  reader.readAsDataURL(blob);
  return promise.then((entry) => entry.dataUrl);
}

// Encode a video frame off the main thread via OffscreenCanvas.convertToBlob with sync fallback
export async function captureVideoFrameAsync(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
): Promise<string | undefined> {
  if (video.videoWidth <= 0 || video.videoHeight <= 0) return undefined;
  if (
    typeof OffscreenCanvas === "undefined" ||
    typeof FileReader === "undefined"
  ) {
    return captureVideoFrameDataUrl(video, canvas, ctx);
  }
  try {
    const dims = scaledDimensions(video.videoWidth, video.videoHeight);
    const offscreen = new OffscreenCanvas(dims.width, dims.height);
    const offCtx = offscreen.getContext("2d");
    if (!offCtx) return captureVideoFrameDataUrl(video, canvas, ctx);
    offCtx.drawImage(video, 0, 0, dims.width, dims.height);
    const blob = await offscreen.convertToBlob({
      type: "image/jpeg",
      quality: VIDEO_JPEG_QUALITY,
    });
    return await readBlobAsDataUrl(blob);
  } catch {
    return undefined;
  }
}

// Compute a 16x16 luma fingerprint for cheap video frame-similarity skipping
export function captureFrameSignature(
  video: HTMLVideoElement,
  sigCtx: CanvasRenderingContext2D,
  target: Uint8Array,
): boolean {
  if (video.videoWidth <= 0 || video.videoHeight <= 0) return false;
  try {
    sigCtx.drawImage(video, 0, 0, FRAME_SIG_SIZE, FRAME_SIG_SIZE);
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

// Compute Mean Absolute Difference [0..255] between two equal-length frame luma signatures
export function computeFrameDiff(a: Uint8Array, b: Uint8Array): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 255;
  let total = 0;
  for (let i = 0; i < len; i += 1) {
    total += Math.abs((a[i + 0] ?? 0) - (b[i + 0] ?? 0));
  }
  return total / len;
}

export const FRAME_SIGNATURE_LENGTH = FRAME_SIG_PIXELS;

// Compute a fast deterministic hash across sampled base64 payload bytes using Murmur3 primes
export function hashMediaData(value: string): string {
  let h1 = 0x81_1c_9d_c5;
  let h2 = 0x01_00_01_93;
  const step = Math.max(1, Math.floor(value.length / 512));
  for (let i = 0; i < value.length; i += step) {
    const code = value.codePointAt(i) ?? 0;
    h1 = Math.imul(h1 ^ code, 0x01_00_01_93);
    h2 = Math.imul(h2 ^ (code + i), 0x85_eb_ca_6b);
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
