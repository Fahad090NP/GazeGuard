// Offscreen media bitmap decoding with native base64 and bounded auth-fallback fetching.

import type { AnalyzeMediaRequest } from "./types.ts";
import { hasUrlScheme, isAllowedMediaUrl, parseUrlOrigin } from "./url.ts";

const FETCH_TIMEOUT_MS = 3200;
const MAX_ANON_ORIGINS = 256;
const anonOnlyOrigins = new Set<string>();

interface NativeBase64 {
  fromBase64?: (value: string) => Uint8Array<ArrayBuffer>;
}

// Reset learned ACAO:* origins (used by unit tests to isolate fetch behavior)
export function resetAnonOriginsForTest(): void {
  anonOnlyOrigins.clear();
}

// Decode base64 payloads using native Uint8Array.fromBase64 when supported
function decodeBase64(source: string): Uint8Array<ArrayBuffer> {
  const nativeFromBase64 = (Uint8Array as unknown as NativeBase64).fromBase64;
  if (nativeFromBase64) {
    return nativeFromBase64.call(Uint8Array, source);
  }

  const binary = atob(source);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    const code = binary.codePointAt(i) ?? 0;
    bytes[i + 0] = code;
  }
  return bytes;
}

function isRetryableAuthError(error: unknown): boolean {
  return (
    !(error instanceof DOMException && error.name === "TimeoutError") &&
    error instanceof TypeError
  );
}

function rememberAnonOrigin(origin: string | undefined): void {
  if (!origin || anonOnlyOrigins.size >= MAX_ANON_ORIGINS) return;
  anonOnlyOrigins.add(origin);
}

// Combine the short fetch cap with the caller's inference deadline
function fetchSignal(external?: AbortSignal): AbortSignal {
  return external
    ? AbortSignal.any([AbortSignal.timeout(FETCH_TIMEOUT_MS), external])
    : AbortSignal.timeout(FETCH_TIMEOUT_MS);
}

async function tryAuthenticatedFetch(
  url: string,
  signal: AbortSignal,
): Promise<{ blob?: Blob; corsTypeError: boolean }> {
  try {
    const authed = await fetch(url, {
      credentials: "include",
      signal,
    });
    if (authed.ok) return { blob: await authed.blob(), corsTypeError: false };
    if (authed.status === 401 || authed.status === 403) {
      return { corsTypeError: true };
    }
    throw new Error(`Media fetch failed with status ${String(authed.status)}`);
  } catch (error: unknown) {
    if (!isRetryableAuthError(error)) throw error;
    console.warn("mediaDecoder: authenticated fetch failed, retrying", error);
    return { corsTypeError: true };
  }
}

// Skip credentials:include on origins learned to reject it with CORS TypeError (e.g. ACAO:*)
export async function fetchMediaBlob(
  url: string,
  externalSignal?: AbortSignal,
): Promise<Blob> {
  const signal = fetchSignal(externalSignal);
  const origin = parseUrlOrigin(url);
  let sawCorsTypeError = false;
  if (!origin || !anonOnlyOrigins.has(origin)) {
    const attempt = await tryAuthenticatedFetch(url, signal);
    if (attempt.blob) return attempt.blob;
    sawCorsTypeError = attempt.corsTypeError;
  }

  const anon = await fetch(url, {
    credentials: "omit",
    signal,
  });
  if (!anon.ok) {
    throw new Error(`Media fetch failed with status ${String(anon.status)}`);
  }
  if (sawCorsTypeError) rememberAnonOrigin(origin);
  return anon.blob();
}

const MAX_DECODED_DIMENSION = 768;
const MAX_DECODED_VIDEO_DIMENSION = 1280;

// Cap huge 4K/8K bitmaps while preserving full 1280px detail for tiled video detection
async function decodeCappedBitmap(
  blob: Blob,
  maxDimension = MAX_DECODED_DIMENSION,
): Promise<ImageBitmap> {
  const bitmap = await createImageBitmap(blob);
  const longest = Math.max(bitmap.width, bitmap.height);
  if (longest <= maxDimension) return bitmap;
  const scale = maxDimension / longest;
  const resizeWidth = Math.max(1, Math.round(bitmap.width * scale));
  const resizeHeight = Math.max(1, Math.round(bitmap.height * scale));
  try {
    const resized = await createImageBitmap(bitmap, {
      resizeWidth,
      resizeHeight,
      resizeQuality: "high",
    });
    bitmap.close();
    return resized;

    // Fall back to canvas downscaling rather than passing an uncapped 8K bitmap to ONNX
  } catch (error: unknown) {
    console.warn(
      "mediaDecoder: capped resize decode failed, using canvas",
      error,
    );
    try {
      const canvas = document.createElement("canvas");
      canvas.width = resizeWidth;
      canvas.height = resizeHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        throw new Error("Failed to acquire downscale canvas context", {
          cause: error,
        });
      }
      ctx.drawImage(bitmap, 0, 0, resizeWidth, resizeHeight);
      bitmap.close();
      return await createImageBitmap(canvas);
    } catch (fallbackError: unknown) {
      bitmap.close();
      throw fallbackError;
    }
  }
}

// Decode data URLs directly via base64+Blob, falling back to fast bounded fetch for remote URLs
export async function decodeMediaBitmap(
  request: AnalyzeMediaRequest,
  signal?: AbortSignal,
): Promise<ImageBitmap> {
  const sourceUrl = request.dataUrl ?? request.src;

  // Reject non-HTTP(S) and non-data schemes before any fetch or decode attempt
  if (!isAllowedMediaUrl(sourceUrl)) {
    throw new Error("Unsupported media URL scheme");
  }
  const maxDimension =
    request.mediaKind === "video"
      ? MAX_DECODED_VIDEO_DIMENSION
      : MAX_DECODED_DIMENSION;
  if (hasUrlScheme(sourceUrl, "data")) {
    const commaIdx = sourceUrl.indexOf(",");
    if (commaIdx !== -1 && sourceUrl.slice(0, commaIdx).includes(";base64")) {
      const header = sourceUrl.slice(5, commaIdx);
      const rawMime = header.split(";", 1)[0];
      const mimeType = rawMime && rawMime.length > 0 ? rawMime : "image/jpeg";
      const bytes = decodeBase64(sourceUrl.slice(commaIdx + 1));
      return decodeCappedBitmap(
        new Blob([bytes], { type: mimeType }),
        maxDimension,
      );
    }
  }
  return decodeCappedBitmap(
    await fetchMediaBlob(sourceUrl, signal),
    maxDimension,
  );
}
