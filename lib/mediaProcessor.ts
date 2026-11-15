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

// Build a deterministic cache key for images and backgrounds
export function buildMediaKey(src: string, element: HTMLElement): string {
  if (src && !src.startsWith("blob:")) return src;
  const tag = element.tagName.toLowerCase();
  const rect = element.getBoundingClientRect();
  return `${tag}:${String(Math.round(rect.width))}x${String(Math.round(rect.height))}:${src}`;
}
