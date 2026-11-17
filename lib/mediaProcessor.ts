// Safe pixel capture and media key generation for images, canvases, and videos.

import { MAX_CAPTURE_DIMENSION } from "./constants.ts";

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

// Encode same-origin image or canvas pixels to a compact data URL, returning undefined on CORS taint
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
    return canvas.toDataURL("image/webp", 0.68);
  } catch {
    return undefined;
  }
}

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
    return canvas.toDataURL("image/webp", 0.65);
  } catch {
    return undefined;
  }
}

// Compute a fast deterministic hash across sampled base64 payload bytes
export function hashMediaData(value: string): string {
  let h1 = 0x81_1c_9d_c5;
  let h2 = 0x01_00_01_93;
  const step = Math.max(1, Math.floor(value.length / 512));
  for (let i = 0; i < value.length; i += step) {
    const code = value.codePointAt(i) ?? 0;
    h1 = Math.imul(h1 ^ code, 0x01_00_01_93);
    h2 = Math.imul(h2 ^ (code + i), 0x81_1c_9d_c5);
  }
  return `${(h1 >>> 0).toString(16)}_${(h2 >>> 0).toString(16)}_${String(value.length)}`;
}

// Build a deterministic cache key for images and backgrounds
export function buildMediaKey(src: string, element: HTMLElement): string {
  if (src && !src.startsWith("blob:")) return src;
  const tag = element.tagName.toLowerCase();
  const rect = element.getBoundingClientRect();
  return `${tag}:${String(Math.round(rect.width))}x${String(Math.round(rect.height))}:${src}`;
}
