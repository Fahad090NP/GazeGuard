// Professional all-in-one linter and fixer runner for the whole codebase.

import { markdownlintIgnores, ROOT } from "./ignore.ts";
import { runTasks, type TaskSpec } from "./taskRunner.ts";

const fixing = process.argv.includes("--fix");
const mdArgs = [
  "x",
  "markdownlint-cli2",
  "**/*.md",
  ...markdownlintIgnores(),
  "--config",
  "scripts/configs/markdownlint.jsonc",
];

// Checks run in parallel; fixers run sequentially because they share files
const tasks: TaskSpec[] = fixing
  ? [
      { label: "format", args: ["./scripts/format.ts"] },
      {
        label: "eslint:fix",
        args: ["x", "eslint", ".", "--fix", "--max-warnings", "0"],
      },
      {
        label: "stylelint:fix",
        args: ["x", "stylelint", "**/*.css", "--fix", "--max-warnings", "0"],
      },
      { label: "markdownlint:fix", args: [...mdArgs, "--fix"] },
    ]
  : [
      { label: "eslint", args: ["x", "eslint", ".", "--max-warnings", "0"] },
      {
        label: "stylelint",
        args: ["x", "stylelint", "**/*.css", "--max-warnings", "0"],
      },
      { label: "markdownlint", args: mdArgs },
      { label: "code:rules", args: ["./scripts/checkCodeRules.ts"] },
      { label: "rust", args: ["./scripts/rustCheck.ts"] },
      { label: "format:check", args: ["./scripts/format.ts", "--check"] },
    ];

console.warn(
  fixing
    ? "lint> fixing all linters and formatting"
    : "lint> checking all linters, rules, and formatting",
);
if (!(await runTasks(tasks, ROOT, fixing))) process.exit(1);
