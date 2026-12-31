// Computes transitive reverse-dependencies for staged files so commit lint catches cross-file errors.

import { existsSync } from "node:fs";
import path from "node:path";

import ts from "typescript";

const LINTABLE_RE = /\.(?:ts|tsx|rs|html|jsonc?|ya?ml)$/i;

// Config and manifest edits can affect every source file, so trigger full-repo checks
const FULL_REPO_TRIGGERS = new Set([
  "eslint.config.ts",
  "stylelint.config.ts",
  "tsconfig.json",
  "package.json",
  "bun.lock",
  "bunfig.toml",
  "wxt.config.ts",
  "scripts/ignore.ts",
  "scripts/lint.ts",
  "scripts/taskRunner.ts",
  "scripts/rustCheck.ts",
  "scripts/huskyGate.ts",
  "scripts/affectedFiles.ts",
  "scripts/checkCodeRules.ts",
  "scripts/ruleChecks.ts",
  "scripts/format.ts",
  "scripts/configs/assets.ts",
  "scripts/configs/markdownlint.jsonc",
  "Cargo.toml",
  "rust/Cargo.toml",
  ".editorconfig",
  ".gitignore",
  ".gitattributes",
  ".husky/pre-commit",
  ".husky/pre-push",
  ".husky/commit-msg",
]);
const EXT_CANDIDATES = [
  "",
  ".ts",
  ".tsx",
  ".d.ts",
  ".json",
  ".css",
  "/index.ts",
  "/index.tsx",
];
const ALIAS_PREFIXES = ["@/", "~/", "@@/", "~~/"] as const;
const WORKSPACE_DIRS = [
  "entrypoints",
  "lib",
  "scripts",
  "tests",
  "rust",
] as const;

const norm = (filePath: string): string => filePath.replaceAll("\\", "/");

function resolveImport(
  fromFile: string,
  spec: string,
  known: Set<string>,
): string | undefined {
  let base: string | undefined;
  const alias = ALIAS_PREFIXES.find((prefix) => spec.startsWith(prefix));
  if (alias) {
    base = path.posix.normalize(spec.slice(alias.length));
  } else if (spec.startsWith("./") || spec.startsWith("../")) {
    base = path.posix.normalize(
      path.posix.join(path.posix.dirname(fromFile), spec),
    );
  }
  if (!base || base.startsWith("..")) return undefined;
  for (const ext of EXT_CANDIDATES) {
    const candidate = `${base}${ext}`;
    if (known.has(candidate)) return candidate;
  }
  return undefined;
}

// Collect all workspace source files for reverse-dependency scanning
function collectWorkspaceFiles(root: string): string[] {
  const glob = new Bun.Glob("**/*.{ts,tsx,rs}");
  const all: string[] = [];
  for (const dir of WORKSPACE_DIRS) {
    if (!existsSync(`${root}/${dir}`)) continue;
    for (const rel of glob.scanSync(`${root}/${dir}`)) {
      const normalized = norm(`${dir}/${rel}`);
      if (!normalized.includes("/.")) all.push(normalized);
    }
  }
  return all;
}

function recordFileEdges(
  file: string,
  text: string,
  known: Set<string>,
  reverseDeps: Map<string, Set<string>>,
): void {
  if (!/\.tsx?$/.test(file)) return;
  const { importedFiles } = ts.preProcessFile(text, true, true);
  for (const imp of importedFiles) {
    const target = resolveImport(file, imp.fileName, known);
    if (!target) continue;
    let callers = reverseDeps.get(target);
    if (!callers) {
      callers = new Set<string>();
      reverseDeps.set(target, callers);
    }
    callers.add(file);
  }
}

// Expand staged seeds via BFS across all direct and transitive importers
function expandAffectedGraph(
  seeds: readonly string[],
  reverseDeps: Map<string, Set<string>>,
): string[] {
  const affected = new Set<string>(seeds);
  const queue = [...seeds];
  while (queue.length > 0) {
    const current = queue.pop();
    if (!current) continue;
    const callers = reverseDeps.get(current);
    if (!callers) continue;
    for (const caller of callers) {
      if (affected.has(caller)) {
        continue;
      }

      affected.add(caller);
      queue.push(caller);
    }
  }
  return [...affected];
}

// Compute all workspace files transitively affected by the staged file list
export async function findAffectedLintFiles(
  stagedFiles: readonly string[],
  root: string,
): Promise<{ fullRepo: boolean; files: string[] }> {
  const normalized = stagedFiles.map((file) => norm(file));
  if (
    normalized.some((f) => FULL_REPO_TRIGGERS.has(f) || f.endsWith(".d.ts"))
  ) {
    return { fullRepo: true, files: [] };
  }

  const seeds = normalized.filter((f) => LINTABLE_RE.test(f));
  if (seeds.length === 0) return { fullRepo: false, files: [] };

  const workspaceFiles = collectWorkspaceFiles(root);
  const known = new Set([...workspaceFiles, ...seeds]);
  const reverseDeps = new Map<string, Set<string>>();

  await Promise.all(
    workspaceFiles.map(async (file) => {
      const text = await Bun.file(`${root}/${file}`).text();
      recordFileEdges(file, text, known, reverseDeps);
    }),
  );

  // Expand seeds through reverse dependencies so importers are linted too
  return {
    fullRepo: false,
    files: expandAffectedGraph(seeds, reverseDeps),
  };
}
