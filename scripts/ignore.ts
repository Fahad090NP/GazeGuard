// Git-derived ignore resolution shared by linters, formatters, rule checks, and gates.

import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { ORT_FILES, ORT_TARGET } from "./configs/assets.ts";

// Config loaders run this module under Node, so keep root resolution runtime-neutral
const metaDir = Reflect.get(import.meta, "dir") as string | undefined;
export const ROOT = path.resolve(
  metaDir ?? path.dirname(fileURLToPath(import.meta.url)),
  "..",
);

const norm = (filePath: string): string =>
  filePath.replaceAll("\\", "/").replace(/^\.\//, "");

// Run git and fail loudly instead of silently skipping files from checks
function git(args: string[], input?: string): string[] {
  const result = spawnSync("git", args, {
    cwd: ROOT,
    input,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (result.status !== 0) {
    throw new Error(result.stderr.trim() || `git ${args.join(" ")} failed`);
  }
  return result.stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

// Every repository-relative path tracked by git
export function trackedFiles(): string[] {
  const result = spawnSync("git", ["ls-files", "-z"], {
    cwd: ROOT,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (result.status !== 0) {
    throw new Error(result.stderr.trim() || "git ls-files failed");
  }
  return result.stdout
    .split("\0")
    .filter(Boolean)
    .map((entry) => norm(entry));
}

// Tracked paths that match .gitignore rules, which git does not ignore automatically
function ignoredTrackedFiles(): string[] {
  const files = trackedFiles();
  if (files.length === 0) return [];
  const result = spawnSync("git", ["check-ignore", "--no-index", "--stdin"], {
    cwd: ROOT,
    input: `${files.join("\n")}\n`,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });

  // Exit 1 means no tracked path matched a .gitignore pattern
  if (result.status !== 0 && result.status !== 1) {
    throw new Error(result.stderr.trim() || "git check-ignore failed");
  }
  return result.stdout
    .split(/\r?\n/)
    .map((line) => norm(line))
    .filter((line) => line !== "" && !line.startsWith("!"));
}

// Third-party ORT runtime paths derive from the single asset manifest
export function vendoredFiles(): string[] {
  return ORT_FILES.map((file) => `${ORT_TARGET}/${file}`);
}

// Bun's lockfile is generated during install and is not authored source
const GENERATED_FILES = new Set(["bun.lock"]);
let cachedIgnoredPaths: { dirs: Set<string>; files: Set<string> } | undefined;

// Combine git-ignored paths, tracked matches, and generated/vendored assets (memoized per process)
export function ignoredPaths(): { dirs: Set<string>; files: Set<string> } {
  if (cachedIgnoredPaths) return cachedIgnoredPaths;
  const ignored = git([
    "ls-files",
    "--others",
    "--ignored",
    "--exclude-standard",
    "--directory",
  ]);
  const dirs = new Set<string>();
  const files = new Set<string>();
  for (const entry of ignored) {
    if (entry.endsWith("/")) {
      dirs.add(entry.slice(0, -1));
    } else {
      files.add(norm(entry));
    }
  }
  for (const file of [
    ...ignoredTrackedFiles(),
    ...vendoredFiles(),
    ...GENERATED_FILES,
  ]) {
    files.add(norm(file));
  }
  cachedIgnoredPaths = { dirs, files };
  return cachedIgnoredPaths;
}

// Convert central ignores into globs shared by ESLint and Stylelint
export function ignoredGlobs(): string[] {
  const { dirs, files } = ignoredPaths();
  const globs = [...dirs].map((dir) => `${dir}/**`);
  for (const file of files) {
    if ([...dirs].some((dir) => file.startsWith(`${dir}/`))) continue;
    globs.push(file);
  }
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
  ];
}

// Check whether a repository-relative path falls under central ignores
export function isIgnoredPath(filePath: string): boolean {
  const normalized = norm(filePath);
  const { dirs, files } = ignoredPaths();
  return (
    files.has(normalized) ||
    dirs
      .values()
      .some((dir) => normalized === dir || normalized.startsWith(`${dir}/`))
  );
}
