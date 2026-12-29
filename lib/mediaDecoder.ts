// Offscreen media bitmap decoding with native base64 and bounded auth-fallback fetching.

import type { AnalyzeMediaRequest } from "./types.ts";
import { isAllowedMediaUrl } from "./url.ts";

const FETCH_TIMEOUT_MS = 3200;

interface NativeBase64 {
  fromBase64?: (value: string) => Uint8Array<ArrayBuffer>;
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
  if (error instanceof DOMException && error.name === "TimeoutError") {
    return false;
  }
  return error instanceof TypeError;
}

// Try authenticated fetch first; retry anonymous only on CORS TypeError or 401/403 (never timeouts)
async function fetchMediaBlob(url: string): Promise<Blob> {
  try {
    const authed = await fetch(url, {
      credentials: "include",
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (authed.ok) return await authed.blob();
    if (authed.status !== 401 && authed.status !== 403) {
      throw new Error(
        `Media fetch failed with status ${String(authed.status)}`,
      );
    }
  } catch (error: unknown) {
    if (!isRetryableAuthError(error)) throw error;
    console.warn("mediaDecoder: authenticated fetch failed, retrying", error);
  }

  const anon = await fetch(url, {
    credentials: "omit",
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });
  if (!anon.ok) {
    throw new Error(`Media fetch failed with status ${String(anon.status)}`);
  }
  return anon.blob();
}

const MAX_DECODED_DIMENSION = 1280;

// Cap huge 4K/8K bitmaps at 1280px to cut transient offscreen RAM 6-10x without hurting crops
async function decodeCappedBitmap(blob: Blob): Promise<ImageBitmap> {
  const bitmap = await createImageBitmap(blob);
  const longest = Math.max(bitmap.width, bitmap.height);
  if (longest <= MAX_DECODED_DIMENSION) return bitmap;
  const scale = MAX_DECODED_DIMENSION / longest;
  const resizeWidth = Math.max(1, Math.round(bitmap.width * scale));
  const resizeHeight = Math.max(1, Math.round(bitmap.height * scale));
  try {
    const resized = await createImageBitmap(blob, {
      resizeWidth,
      resizeHeight,
      resizeQuality: "high",
    });
    bitmap.close();
    return resized;
  } catch (error: unknown) {
    console.warn("mediaDecoder: capped resize decode failed", error);
    return bitmap;
  }
}

// Decode data URLs directly via base64+Blob, falling back to fast bounded fetch for remote URLs
export async function decodeMediaBitmap(
  request: AnalyzeMediaRequest,
): Promise<ImageBitmap> {
  const sourceUrl = request.dataUrl ?? request.src;
  if (!isAllowedMediaUrl(sourceUrl)) {
    throw new Error("Unsupported media URL scheme");
  }
  if (sourceUrl.startsWith("data:")) {
    const commaIdx = sourceUrl.indexOf(",");
    if (commaIdx !== -1 && sourceUrl.slice(0, commaIdx).includes(";base64")) {
      const header = sourceUrl.slice(5, commaIdx);
      const rawMime = header.split(";")[0];
      const mimeType = rawMime && rawMime.length > 0 ? rawMime : "image/jpeg";
      const bytes = decodeBase64(sourceUrl.slice(commaIdx + 1));
      return decodeCappedBitmap(new Blob([bytes], { type: mimeType }));
    }
  }
  return decodeCappedBitmap(await fetchMediaBlob(sourceUrl));
}
