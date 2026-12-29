// Copies ONNX Runtime WebAssembly files into public/ort for offline MV3 inference.

import { readdir, rm } from "node:fs/promises";
import path from "node:path";

import { ORT_FILES, ORT_TARGET } from "./configs/assets.ts";

const ROOT = path.resolve(import.meta.dir, "..");
const ORT_SOURCE = path.join(ROOT, "node_modules", "onnxruntime-web", "dist");
const ORT_DESTINATION = path.join(ROOT, ORT_TARGET);
const ALLOWED_ORT_FILES = new Set<string>(ORT_FILES);

// Prune stale ORT runtimes (e.g. asyncify after switching to jspi) so bundles stay lean
async function pruneStaleOrtFiles(): Promise<void> {
  const entries = await readdir(ORT_DESTINATION);
  await Promise.all(
    entries
      .filter((name) => !ALLOWED_ORT_FILES.has(name))
      .map((name) => rm(path.join(ORT_DESTINATION, name), { force: true })),
  );
}

// Mirror ORT WebGPU/WASM JSPI worker runtime assets into public/ort for MV3 CSP
if (await Bun.file(path.join(ORT_SOURCE, ORT_FILES[0])).exists()) {
  await Promise.all(
    ORT_FILES.map(async (file) => {
      await Bun.write(
        path.join(ORT_DESTINATION, file),
        Bun.file(path.join(ORT_SOURCE, file)),
      );
    }),
  );
  await pruneStaleOrtFiles();
  console.warn(
    `copyModels: copied ${String(ORT_FILES.length)} files to ${ORT_TARGET}.`,
  );
}
