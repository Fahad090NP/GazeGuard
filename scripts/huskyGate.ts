// Husky gate: parallel secret scan, affected/full lint, types, rules, tests, and formatting.

import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { findAffectedLintFiles } from "./affectedFiles.ts";
import { markdownlintIgnores } from "./ignore.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const mode = process.argv[2] === "push" ? "push" : "commit";

interface GateResult {
  label: string;
  status: number;
  output: string;
}

const git = (args: string[]): string[] | undefined => {
  const res = spawnSync("git", args, { cwd: root, encoding: "utf8" });
  if (res.status !== 0) return undefined;
  return (res.stdout || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
};

const base =
  mode === "push"
    ? (git(["rev-parse", "--abbrev-ref", "@{u}"])?.[0] ??
      git(["merge-base", "HEAD", "main"])?.[0] ??
      "HEAD~1")
    : undefined;

const diffRange = `${base ?? "HEAD~1"}...HEAD`;
const files =
  (mode === "commit"
    ? git(["diff", "--cached", "--name-only", "--diff-filter=ACMRD"])
    : git(["diff", "--name-only", "--diff-filter=ACMRD", diffRange])) ?? [];

if (mode === "commit" && files.length === 0) {
  console.warn("husky-gate: nothing staged, skipping.");
  process.exit(0);
}

// Buffers parallel task output so logs never interleave across checks
async function runAsync(args: string[], label: string): Promise<GateResult> {
  const start = performance.now();
  const proc = Bun.spawn(["bun", ...args], {
    cwd: root,
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  const secs = ((performance.now() - start) / 1000).toFixed(2);
  return {
    label: `${label} (${secs}s)`,
    status: exitCode,
    output: `${stdout}${stderr}`.trimEnd(),
  };
}

// Scan added lines in the pending range, so working-tree copies cannot mask or fake a secret
const SECRET_PATTERNS = [
  /-----BEGIN [A-Z ]*PRIVATE KEY-----/,
  /"private_key"\s*:/,
  /"client_secret"\s*:/,
  /\b(?:ghp|gho|ghu|ghs|ghr)_\w{36,}\b/,
  /\bAKIA[0-9A-Z]{16}\b/,
];

const scanAddedLines = (): void => {
  const range = mode === "commit" ? ["--cached"] : [diffRange];
  const res = spawnSync("git", ["diff", "-U0", ...range, "--", ...files], {
    cwd: root,
    encoding: "utf8",
  });
  if (res.status !== 0) return;
  let file = "";
  for (const line of (res.stdout || "").split(/\r?\n/)) {
    if (line.startsWith("+++ b/")) {
      file = line.slice(6);
      continue;
    }
    if (!line.startsWith("+") || line.startsWith("+++")) continue;
    if (SECRET_PATTERNS.some((pattern) => pattern.test(line))) {
      console.error(`husky-gate: possible secret added to ${file}`);
      process.exit(1);
    }
  }
};
scanAddedLines();

if (mode === "push") {
  // Catch secrets committed with --no-verify anywhere in the tracked tree
  const tracked = spawnSync(
    "git",
    [
      "grep",
      "-I",
      "-l",
      "-E",
      '-----BEGIN [A-Z ]*PRIVATE KEY-----|"private_key"[[:space:]]*:|"client_secret"[[:space:]]*:|AKIA[0-9A-Z]{16}',
      "HEAD",
    ],
    { cwd: root, encoding: "utf8" },
  );
  if (tracked.status === 0 && tracked.stdout.trim()) {
    console.error(
      `husky-gate: possible secret in tracked files:\n${tracked.stdout.trim()}`,
    );
    process.exit(1);
  }
}

// Build the parallel task list for commit (affected files) or push (full repo)
async function buildTasks(): Promise<Promise<GateResult>[]> {
  const tasks: Promise<GateResult>[] = [
    runAsync(["check"], "typecheck"),
    runAsync(["run", "check:rules"], "rules"),
    runAsync(["test", "--pass-with-no-tests"], "tests"),
  ];
  if (mode === "push") {
    tasks.unshift(runAsync(["run", "lint"], "lint"));
    tasks.push(runAsync(["run", "check:rust"], "rust"));
    return tasks;
  }

  const staged =
    git(["diff", "--cached", "--name-only", "--diff-filter=ACMR"]) ?? [];
  const lintPlan = await findAffectedLintFiles(staged, root);
  if (lintPlan.fullRepo) {
    tasks.unshift(
      runAsync(
        ["x", "eslint", ".", "--max-warnings", "0"],
        "eslint (full repo)",
      ),
    );
  } else if (lintPlan.files.length > 0) {
    tasks.unshift(
      runAsync(
        ["x", "eslint", "--max-warnings", "0", ...lintPlan.files],
        `eslint (${String(lintPlan.files.length)} affected)`,
      ),
    );
  }
  if (staged.some((f) => f.endsWith(".css") || f === "stylelint.config.ts")) {
    tasks.push(
      runAsync(
        ["x", "stylelint", "**/*.css", "--max-warnings", "0"],
        "stylelint",
      ),
    );
  }
  if (
    staged.some(
      (f) => f.endsWith(".md") || f === "scripts/configs/markdownlint.jsonc",
    )
  ) {
    tasks.push(
      runAsync(
        [
          "x",
          "markdownlint-cli2",
          "**/*.md",
          ...markdownlintIgnores(),
          "--config",
          "scripts/configs/markdownlint.jsonc",
        ],
        "markdownlint",
      ),
    );
  }
  return tasks;
}

const totalStart = performance.now();
const results = await Promise.all(await buildTasks());
let failed = false;

// Print each check's output cleanly once all parallel tasks settle
for (const res of results) {
  console.warn(`\nhusky-gate> ${res.label}`);
  if (res.output) console.warn(res.output);
  if (res.status !== 0) failed = true;
}

if (failed) process.exit(1);

const totalSecs = ((performance.now() - totalStart) / 1000).toFixed(2);
console.warn(`\nhusky-gate: all checks passed in ${totalSecs}s.`);
