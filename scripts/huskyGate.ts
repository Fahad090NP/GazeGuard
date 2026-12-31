// Husky gate: changed-file checks on commit, full-codebase checks on push.

import { existsSync } from "node:fs";
import path from "node:path";

import { findAffectedLintFiles } from "./affectedFiles.ts";
import { markdownlintIgnores, ROOT } from "./ignore.ts";
import { runTasks, type TaskSpec } from "./taskRunner.ts";

const mode = process.argv[2] === "push" ? "push" : "commit";
const MD_CONFIG = "scripts/configs/markdownlint.jsonc";
const FORMATTABLE = new Set([
  ".css",
  ".html",
  ".json",
  ".jsonc",
  ".md",
  ".toml",
  ".ts",
  ".tsx",
  ".yaml",
  ".yml",
]);

// Bun-native git wrapper that fails loudly on unexpected git errors
function git(args: string[], allowFailure = false): string[] | undefined {
  const result = Bun.spawnSync(["git", ...args], {
    cwd: ROOT,
    stdout: "pipe",
    stderr: "pipe",
  });
  if (result.exitCode !== 0) {
    if (allowFailure) return undefined;
    throw new Error(
      `git ${args.join(" ")} failed: ${result.stderr.toString().trim()}`,
    );
  }
  const lines = String(result.stdout).split(/\r?\n/);
  return lines.map((line) => line.trim()).filter((line) => line.length > 0);
}

const headSha = git(["rev-parse", "HEAD"], true)?.[0];
const upstream =
  mode === "push"
    ? git(["rev-parse", "--abbrev-ref", "@{u}"], true)?.[0]
    : undefined;
const mainBase =
  mode === "push" && !upstream
    ? git(["merge-base", "HEAD", "main"], true)?.[0]
    : undefined;
const usableBase =
  upstream ?? (mainBase && mainBase !== headSha ? mainBase : undefined);
const hasParent = Boolean(git(["rev-parse", "--verify", "HEAD~1"], true));
const diffRange = usableBase ? `${usableBase}..HEAD` : undefined;
let files: string[] = [];
if (mode === "commit") {
  files = git(["diff", "--cached", "--name-only", "--diff-filter=ACMRD"]) ?? [];
} else if (hasParent && diffRange) {
  files = git(["diff", "--name-only", "--diff-filter=ACMRD", diffRange]) ?? [];
} else {
  files = git(["ls-files"]) ?? [];
}

if (mode === "commit" && files.length === 0) {
  console.warn("husky-gate: nothing staged, skipping.");
  process.exit(0);
}

const present = files.filter((file) => existsSync(path.join(ROOT, file)));

// Scan added lines in the pending range so working copies cannot mask a secret
const SECRET_PATTERNS = [
  /-----BEGIN [A-Z ]*PRIVATE KEY-----/,
  /"private_key"\s*:/,
  /"client_secret"\s*:/,
  /\b(?:ghp|gho|ghu|ghs|ghr)_\w{36,}\b/,
  /\bAKIA[0-9A-Z]{16}\b/,
  /\bsk-[A-Za-z0-9_-]{32,}\b/,
];
const SECRET_GREP_PATTERN =
  '-----BEGIN [A-Z ]*PRIVATE KEY-----|"private_key"[[:space:]]*:|"client_secret"[[:space:]]*:|AKIA[0-9A-Z]{16}|(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,}|sk-[A-Za-z0-9_-]{32,}';

// Initial commit has no parent diff, so scan every tracked blob in HEAD
function scanInitialCommitSecrets(): void {
  const initial = Bun.spawnSync(
    ["git", "grep", "-n", "-I", "-E", "-e", SECRET_GREP_PATTERN, "HEAD"],
    { cwd: ROOT, stdout: "pipe", stderr: "pipe" },
  );
  if (initial.exitCode === null || initial.exitCode > 1) {
    throw new Error(`git grep failed: ${initial.stderr.toString().trim()}`);
  }
  if (initial.exitCode !== 0) return;
  console.error(
    `husky-gate: possible secret in initial commit:\n${initial.stdout.toString().trim()}`,
  );
  process.exit(1);
}

function isAddedSecretLine(line: string): boolean {
  return (
    line.startsWith("+") &&
    !line.startsWith("+++") &&
    SECRET_PATTERNS.some((pattern) => pattern.test(line))
  );
}

function scanAddedLines(): void {
  if (mode === "push" && !diffRange) {
    scanInitialCommitSecrets();
    return;
  }
  const range = [mode === "commit" ? "--cached" : (diffRange ?? "HEAD")];
  const result = Bun.spawnSync(
    ["git", "diff", "-U0", ...range, "--", ...files],
    {
      cwd: ROOT,
      stdout: "pipe",
      stderr: "pipe",
    },
  );
  if (result.exitCode !== 0) {
    throw new Error(`git diff failed: ${result.stderr.toString().trim()}`);
  }
  let file = "";
  for (const line of result.stdout.toString().split(/\r?\n/)) {
    if (line.startsWith("+++ b/")) {
      file = line.slice(6);
      continue;
    }
    if (!isAddedSecretLine(line)) continue;

    console.error(`husky-gate: possible secret added to ${file}`);
    process.exit(1);
  }
}

scanAddedLines();

if (mode === "push") {
  // Catch secrets committed with --no-verify anywhere in the tracked tree
  const tracked = Bun.spawnSync(
    ["git", "grep", "-I", "-l", "-E", "-e", SECRET_GREP_PATTERN, "HEAD"],
    { cwd: ROOT, stdout: "pipe", stderr: "pipe" },
  );
  if (tracked.exitCode === null || tracked.exitCode > 1) {
    throw new Error(`git grep failed: ${tracked.stderr.toString().trim()}`);
  }
  if (tracked.exitCode === 0 && tracked.stdout.toString().trim()) {
    console.error(
      `husky-gate: possible secret in tracked files:\n${tracked.stdout.toString().trim()}`,
    );
    process.exit(1);
  }
}

// Push checks the full codebase including build output and every linter
function pushTasks(): TaskSpec[] {
  return [
    { label: "lint (full codebase)", args: ["run", "lint"] },
    { label: "typecheck", args: ["check"] },
    { label: "tests", args: ["test"] },
    { label: "build", args: ["run", "build"] },
  ];
}

// Build style and markdown lint tasks scoped to changed files or their configs
function changedDocTasks(): TaskSpec[] {
  const tasks: TaskSpec[] = [];
  const cssFiles = present.filter((file) => file.endsWith(".css"));
  if (cssFiles.length > 0 || present.includes("stylelint.config.ts")) {
    tasks.push({
      label: "stylelint (changed)",
      args: [
        "x",
        "stylelint",
        ...(cssFiles.length > 0 ? cssFiles : ["**/*.css"]),
        "--max-warnings",
        "0",
      ],
    });
  }

  const mdFiles = present.filter((file) => file.endsWith(".md"));
  if (mdFiles.length > 0 || present.includes(MD_CONFIG)) {
    tasks.push({
      label: "markdownlint (changed)",
      args: [
        "x",
        "markdownlint-cli2",
        ...(mdFiles.length > 0
          ? mdFiles
          : ["**/*.md", ...markdownlintIgnores()]),
        "--config",
        MD_CONFIG,
      ],
    });
  }
  return tasks;
}

// Refuse commits where staged paths also have unstaged edits that could mask gate checks
function assertStagedMatchesWorktree(): void {
  const stagedPaths: string[] =
    git(["diff", "--cached", "--name-only", "--diff-filter=ACMR"]) ?? [];
  if (stagedPaths.length === 0) return;
  const dirty = git(["diff", "--name-only", "--", ...stagedPaths]) ?? [];
  if (dirty.length === 0) return;
  console.error(
    `husky-gate: staged files have unstaged changes: ${dirty.join(", ")}`,
  );
  console.error("Stage the latest edits before committing.");
  process.exit(1);
}

// Commit checks changed files plus their reverse dependencies with zero-warning tolerance
async function commitTasks(): Promise<TaskSpec[]> {
  assertStagedMatchesWorktree();

  // Ignore-source changes can alter every tool's scope, so run the full lint suite
  if (
    present.some(
      (file) => file === "scripts/ignore.ts" || file === ".gitignore",
    )
  ) {
    return [
      { label: "lint (full repo)", args: ["run", "lint"] },
      { label: "typecheck", args: ["check"] },
      { label: "rust", args: ["./scripts/rustCheck.ts"] },
      { label: "tests", args: ["test"] },
    ];
  }

  const tasks: TaskSpec[] = [
    { label: "typecheck", args: ["check"] },
    {
      label: "code:rules (changed)",
      args: ["./scripts/checkCodeRules.ts", "--staged"],
    },
    { label: "rust", args: ["./scripts/rustCheck.ts"] },
    { label: "tests", args: ["test"] },
  ];

  const lintPlan = await findAffectedLintFiles(present, ROOT);
  if (lintPlan.fullRepo) {
    tasks.unshift({
      label: "eslint (full repo)",
      args: ["x", "eslint", ".", "--max-warnings", "0"],
    });
  } else {
    const eslintFiles = lintPlan.files.filter((file) =>
      /\.(?:tsx?|html|jsonc?|ya?ml)$/i.test(file),
    );
    if (eslintFiles.length > 0) {
      tasks.unshift({
        label: `eslint (${String(eslintFiles.length)} affected)`,
        args: ["x", "eslint", "--max-warnings", "0", ...eslintFiles],
      });
    }
  }

  // Verify formatting only for Bun-supported extensions to avoid parser errors
  const formattable = present.filter((file) =>
    FORMATTABLE.has(path.extname(file)),
  );
  if (formattable.length > 0) {
    tasks.push({
      label: `format:check (${String(formattable.length)} changed)`,
      args: ["./scripts/format.ts", "--check", ...formattable],
    });
  }
  return [...tasks, ...changedDocTasks()];
}

// Print labeled results for every gate check and fail on any diagnostic
console.warn(`\nhusky-gate> ${mode}`);
const tasks = mode === "push" ? pushTasks() : await commitTasks();
if (!(await runTasks(tasks, ROOT))) process.exit(1);
