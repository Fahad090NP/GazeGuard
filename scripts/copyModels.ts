// Copies ONNX Runtime WebAssembly files into public/ort for offline MV3 inference.

import path from "node:path";

const ROOT = path.resolve(import.meta.dir, "..");
const ORT_SOURCE = path.join(ROOT, "node_modules", "onnxruntime-web", "dist");
const ORT_TARGET = path.join(ROOT, "public", "ort");
const ORT_FILES = [
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
] as const;

// Mirror ORT WebGPU/WASM worker runtime assets into public/ort for MV3 CSP
if (await Bun.file(path.join(ORT_SOURCE, ORT_FILES[0])).exists()) {
  await Promise.all(
    ORT_FILES.map(async (file) => {
      const source = path.join(ORT_SOURCE, file);
      const target = path.join(ORT_TARGET, file);
      await Bun.write(target, Bun.file(source));
    }),
  );
  console.warn(
    `copyModels: copied ${String(ORT_FILES.length)} files to public/ort.`,
  );
}
