// Husky gate: secret scan, lint, types, rules, tests, and formatting.

import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const mode = process.argv[2] === "push" ? "push" : "commit";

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

const files =
  (mode === "commit"
    ? git(["diff", "--cached", "--name-only", "--diff-filter=ACMRD"])
    : git([
        "diff",
        "--name-only",
        "--diff-filter=ACMRD",
        `${base ?? "HEAD~1"}...HEAD`,
      ])) ?? [];

if (mode === "commit" && files.length === 0) {
  console.warn("husky-gate: nothing staged, skipping.");
  process.exit(0);
}

const run = (args: string[], label: string): void => {
  console.warn(`\nhusky-gate> ${label}`);
  const res = spawnSync("bun", args, { cwd: root, stdio: "inherit" });
  if (res.status !== 0) process.exit(res.status ?? 1);
};

// Scan added lines in the pending range, so working-tree copies cannot mask or fake a secret
const SECRET_PATTERNS = [
  /-----BEGIN [A-Z ]*PRIVATE KEY-----/,
  /"private_key"\s*:/,
  /"client_secret"\s*:/,
  /\b(?:ghp|gho|ghu|ghs|ghr)_\w{36,}\b/,
  /\bAKIA[0-9A-Z]{16}\b/,
];

const scanAddedLines = (): void => {
  const range =
    mode === "commit" ? ["--cached"] : [`${base ?? "HEAD~1"}...HEAD`];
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

run(["run", "lint"], "lint");
run(["run", "check:types"], "typecheck");
run(["run", "check:rules"], "rules");
run(["test", "--pass-with-no-tests"], "tests");

if (mode === "push") {
  // Formatting already ran on the staged files; this catches --no-verify commits
  run(["fmt", "--check", "--no-script"], "format:check");
}

console.warn("\nhusky-gate: all checks passed.");
