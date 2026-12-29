// Strict cargo fmt, clippy, and test gate for any Rust crate in the repository.

import { existsSync } from "node:fs";
import path from "node:path";

import { ROOT } from "./ignore.ts";

const MANIFESTS = ["Cargo.toml", "rust/Cargo.toml"] as const;
const CLIPPY_LINTS = [
  "-D",
  "warnings",
  "-D",
  "clippy::pedantic",
  "-D",
  "clippy::cargo",
] as const;

interface CargoTask {
  label: string;
  args: string[];
}

// Run cargo with buffered output so failures surface cleanly without interleaving
async function runCargo(
  task: CargoTask,
  cwd: string,
): Promise<{ label: string; status: number; output: string; secs: string }> {
  const start = performance.now();
  const proc = Bun.spawn(["cargo", ...task.args], {
    cwd,
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, status] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  return {
    label: task.label,
    status,
    output: `${stdout}${stderr}`.trimEnd(),
    secs: ((performance.now() - start) / 1000).toFixed(2),
  };
}

const manifest = MANIFESTS.find((entry) => existsSync(path.join(ROOT, entry)));
if (!manifest) {
  console.warn("rust> no Cargo.toml present, skipping Rust checks");
  process.exit(0);
}

const cwd = path.join(ROOT, path.dirname(manifest));
const tasks: CargoTask[] = [
  { label: "cargo:fmt", args: ["fmt", "--all", "--", "--check"] },
  {
    label: "cargo:clippy",
    args: ["clippy", "--all-targets", "--all-features", "--", ...CLIPPY_LINTS],
  },
  { label: "cargo:test", args: ["test", "--all-targets"] },
];

// Buffer all cargo results and print diagnostics only after every task settles
console.warn("rust> checking formatting, clippy, and tests");
const results = await Promise.all(tasks.map((task) => runCargo(task, cwd)));
let failed = 0;
for (const result of results) {
  const mark = result.status === 0 ? "✓" : "✖";
  console.warn(`  ${mark} ${result.label} (${result.secs}s)`);
  if (result.status === 0) {
    continue;
  }

  failed += 1;
  if (result.output) console.error(`${result.output}\n`);
}
if (failed > 0) {
  console.error(
    `rust> ${String(failed)}/${String(results.length)} check(s) failed`,
  );
  process.exit(1);
}
