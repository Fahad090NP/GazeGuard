// Copies ONNX Runtime WebAssembly files into public/ort for offline MV3 inference.

import { existsSync } from "node:fs";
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

// Fail loudly when dependencies are missing so publish builds never ship a broken runtime
if (!existsSync(ORT_SOURCE)) {
  console.error(`copyModels: ORT runtime source missing at ${ORT_SOURCE}`);
  process.exit(1);
}

// Mirror ORT WebGPU/WASM JSPI worker runtime assets into public/ort for MV3 CSP
{
  const missing: string[] = [];
  for (const file of ORT_FILES) {
    if (!(await Bun.file(path.join(ORT_SOURCE, file)).exists())) {
      missing.push(file);
    }
  }
  if (missing.length > 0) {
    console.error(
      `copyModels: missing ORT runtime file(s) in ${ORT_SOURCE}: ${missing.join(", ")}`,
    );
    process.exit(1);
  }
  await Promise.all(
    ORT_FILES.map(async (file) => {
      await Bun.write(
        path.join(ORT_DESTINATION, file),
        Bun.file(path.join(ORT_SOURCE, file)),
      );
    }),
  );

  // Remove obsolete runtime files before reporting the copied asset count
  await pruneStaleOrtFiles();
  console.warn(
    `copyModels: copied ${String(ORT_FILES.length)} files to ${ORT_TARGET}.`,
  );
}
