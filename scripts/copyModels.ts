// Copies bundled Human face and gender models into public/models/human.

import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SOURCE_DIR = path.join(
  ROOT,
  "node_modules",
  "@vladmandic",
  "human-models",
  "models",
);
const TARGET_DIR = path.join(ROOT, "public", "models", "human");
const MODEL_FILES = [
  "blazeface.json",
  "blazeface.bin",
  "faceres.json",
  "faceres.bin",
];

// Skip gracefully when dependencies are not yet installed
if (!existsSync(SOURCE_DIR)) {
  console.warn("copyModels: @vladmandic/human-models not found, skipping.");
  process.exit(0);
}

mkdirSync(TARGET_DIR, { recursive: true });
for (const file of MODEL_FILES) {
  const src = path.join(SOURCE_DIR, file);
  const dst = path.join(TARGET_DIR, file);
  copyFileSync(src, dst);
}

console.warn(
  `copyModels: copied ${String(MODEL_FILES.length)} files to public/models/human.`,
);

// Copy ONNX Runtime WebAssembly files for offline MV3 offscreen inference
const ORT_SOURCE = path.join(ROOT, "node_modules", "onnxruntime-web", "dist");
const ORT_TARGET = path.join(ROOT, "public", "ort");
const ORT_FILES = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.jsep.mjs",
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
