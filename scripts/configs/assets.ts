// Single source of truth for third-party runtime assets mirrored into public/ort.

export const ORT_TARGET = "public/ort";

// JSPI WASM runtime and loader copied verbatim from onnxruntime-web
export const ORT_FILES = [
  "ort-wasm-simd-threaded.jspi.wasm",
  "ort-wasm-simd-threaded.jspi.mjs",
] as const;
