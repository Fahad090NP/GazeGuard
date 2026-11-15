// Copies ONNX Runtime WebAssembly files into public/ort for offline MV3 inference.

import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

// Copy ONNX Runtime WebAssembly files for offline MV3 offscreen inference
const ORT_SOURCE = path.join(ROOT, "node_modules", "onnxruntime-web", "dist");
const ORT_TARGET = path.join(ROOT, "public", "ort");
const ORT_FILES = [
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
];

// Mirror ORT WebGPU/WASM worker runtime assets into public/ort for MV3 CSP
if (existsSync(ORT_SOURCE)) {
  mkdirSync(ORT_TARGET, { recursive: true });
  for (const file of ORT_FILES) {
    copyFileSync(path.join(ORT_SOURCE, file), path.join(ORT_TARGET, file));
  }
  console.warn(
    `copyModels: copied ${String(ORT_FILES.length)} files to public/ort.`,
  );
}
