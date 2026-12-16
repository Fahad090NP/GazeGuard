// Computes transitive reverse-dependencies for staged files so commit lint catches cross-file errors.

import path from "node:path";
import ts from "typescript";

const LINTABLE_RE = /\.(?:ts|tsx|js|jsx|mjs|cjs|mts|cts)$/i;
const FULL_REPO_TRIGGERS = new Set([
  "eslint.config.ts",
  "tsconfig.json",
  "package.json",
  "bun.lock",
  "wxt.config.ts",
  "stylelint.config.ts",
  ".markdownlint-cli2.jsonc",
  "scripts/ignore.ts",
]);
const EXT_CANDIDATES = [
  "",
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  "/index.ts",
  "/index.tsx",
];
const WORKSPACE_DIRS = ["entrypoints", "lib", "scripts", "tests"] as const;

const norm = (filePath: string): string => filePath.replaceAll("\\", "/");

function resolveImport(
  fromFile: string,
  spec: string,
  known: Set<string>,
): string | undefined {
  let base: string | undefined;
  if (spec.startsWith("@/")) {
    base = path.posix.normalize(spec.slice(2));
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

// Collect all workspace JS/TS source files for reverse-dependency scanning
function collectWorkspaceFiles(root: string): string[] {
  const glob = new Bun.Glob("**/*.{ts,tsx,js,jsx}");
  const all: string[] = [];
  for (const dir of WORKSPACE_DIRS) {
    for (const rel of glob.scanSync(`${root}/${dir}`)) {
      const normalized = norm(`${dir}/${rel}`);
      if (
        !normalized.includes("/node_modules/") &&
        !normalized.includes("/.")
      ) {
        all.push(normalized);
      }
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
      if (!affected.has(caller)) {
        affected.add(caller);
        queue.push(caller);
      }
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

  return {
    fullRepo: false,
    files: expandAffectedGraph(seeds, reverseDeps),
  };
}
