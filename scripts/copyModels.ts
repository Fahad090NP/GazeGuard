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
