// Ignore patterns resolved by git itself, so ESLint matches every .gitignore.

import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

// Git owns the ignore list, so nested and global excludes apply without reimplementation.
function gitIgnored(): string[] {
  try {
    return execFileSync(
      "git",
      [
        "ls-files",
        "--others",
        "--ignored",
        "--exclude-standard",
        "--directory",
      ],
      { cwd: root, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 },
    )
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
  } catch {
    // Outside a worktree every file stays lintable rather than silently skipped
    return [];
  }
}

// Directories collapse to a recursive glob; loose files keep their path.
export function eslintGlobs(): string[] {
  const dirs = new Set<string>();
  const files = new Set<string>();
  for (const ignoredPath of gitIgnored()) {
    if (ignoredPath.endsWith("/")) {
      dirs.add(ignoredPath.slice(0, -1));
    } else {
      files.add(ignoredPath);
    }
  }

  const globs = [...dirs].map((dir) => `${dir}/**`);
  for (const file of files) {
    // Already covered when it lives under an ignored directory
    if ([...dirs].some((dir) => file.startsWith(`${dir}/`))) continue;
    globs.push(file);
  }
  return globs;
}
