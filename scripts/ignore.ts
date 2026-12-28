// Centralized ignore resolution shared by linters, rule checks, and gates.

import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

// Config loaders run this module under Node, so keep root resolution runtime-neutral
const metaDir = Reflect.get(import.meta, "dir") as string | undefined;
export const ROOT = path.resolve(
  metaDir ?? path.dirname(fileURLToPath(import.meta.url)),
  "..",
);

// Vendored ORT runtime and Bun's binary lockfile are not lintable source files
export const VENDORED_IGNORES = ["bun.lock", "public/ort/**"] as const;

// Ask git for ignored paths so nested and global excludes apply without reimplementation
export function gitIgnored(): string[] {
  const result = spawnSync(
    "git",
    ["ls-files", "--others", "--ignored", "--exclude-standard", "--directory"],
    { cwd: ROOT, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 },
  );
  if (result.status !== 0) {
    throw new Error(result.stderr.trim() || "git ls-files failed");
  }
  return result.stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

// Split ignored entries into directory prefixes and loose file paths
export function ignoredPaths(): { dirs: Set<string>; files: Set<string> } {
  const dirs = new Set<string>();
  const files = new Set<string>();
  for (const entry of gitIgnored()) {
    if (entry.endsWith("/")) {
      dirs.add(entry.slice(0, -1));
    } else {
      files.add(entry);
    }
  }
  return { dirs, files };
}

// Convert central ignores into globs shared by ESLint and Stylelint
export function ignoredGlobs(): string[] {
  const { dirs, files } = ignoredPaths();
  const globs = [...dirs].map((dir) => `${dir}/**`);
  for (const file of files) {
    if ([...dirs].some((dir) => file.startsWith(`${dir}/`))) continue;
    globs.push(file);
  }
  globs.push(...VENDORED_IGNORES);
  return [...new Set(globs)];
}

// Negated globs for markdownlint-cli2 derived from the same git ignore list
export function markdownlintIgnores(): string[] {
  const { dirs, files } = ignoredPaths();
  return [
    ...[...dirs].map((dir) => `#${dir}`),
    ...[...files]
      .filter((file) => file.endsWith(".md"))
      .map((file) => `#${file}`),
    ...VENDORED_IGNORES.map((pattern) => `#${pattern}`),
  ];
}

// Check whether a repository-relative path falls under central ignores
export function isIgnoredPath(filePath: string): boolean {
  const normalized = filePath.replaceAll("\\", "/").replace(/^\.\//, "");
  if (VENDORED_IGNORES.some((pattern) => matchesGlob(normalized, pattern))) {
    return true;
  }
  const { dirs, files } = ignoredPaths();
  if (files.has(normalized)) return true;
  return [...dirs].some(
    (dir) => normalized === dir || normalized.startsWith(`${dir}/`),
  );
}

// Match simple prefix or recursive trailing-star ignore patterns
function matchesGlob(filePath: string, pattern: string): boolean {
  if (pattern.endsWith("/**")) {
    const prefix = pattern.slice(0, -3);
    return filePath === prefix || filePath.startsWith(`${prefix}/`);
  }
  return filePath === pattern;
}
