// Single source of truth for third-party runtime assets mirrored into public/ort.

export const ORT_TARGET = "public/ort";
export const ORT_FILES = [
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
] as const;
