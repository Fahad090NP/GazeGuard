// Copies ONNX Runtime WebAssembly files into public/ort for offline MV3 inference.

import path from "node:path";

import { ORT_FILES, ORT_TARGET } from "./configs/assets.ts";

const ROOT = path.resolve(import.meta.dir, "..");
const ORT_SOURCE = path.join(ROOT, "node_modules", "onnxruntime-web", "dist");
const ORT_DESTINATION = path.join(ROOT, ORT_TARGET);

// Mirror ORT WebGPU/WASM worker runtime assets into public/ort for MV3 CSP
if (await Bun.file(path.join(ORT_SOURCE, ORT_FILES[0])).exists()) {
  await Promise.all(
    ORT_FILES.map(async (file) => {
      await Bun.write(
        path.join(ORT_DESTINATION, file),
        Bun.file(path.join(ORT_SOURCE, file)),
      );
    }),
  );
  console.warn(
    `copyModels: copied ${String(ORT_FILES.length)} files to ${ORT_TARGET}.`,
  );
}
