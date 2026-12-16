// Enforces repository comment, size, header, filename and source rules.

import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const MAX_LINES = 800;
const MAX_COMMENT = 200;
const COMMENT_BLOCK = 50;
const SOURCE_DIRS = ["entrypoints", "lib", "scripts", "tests"];
const SOURCE_EXTENSIONS = new Set([".ts", ".tsx"]);
const STYLE_AND_DOC_EXTENSIONS = new Set([".css", ".html"]);
const BANNED_EXTENSIONS = new Set([
  ".mjs",
  ".cjs",
  ".mts",
  ".cts",
  ".js",
  ".jsx",
]);
const FILENAME_EXCEPTIONS = new Set([
  "wxt.config",
  "eslint.config",
  "stylelint.config",
]);

function gitList(args: string[]): string[] {
  const result = spawnSync("git", args, { cwd: ROOT, encoding: "utf8" });
  if (result.status !== 0) return [];
  return (result.stdout || "").split(/\r?\n/).filter(Boolean);
}

function walk(dir: string, out: string[]): void {
  if (!existsSync(dir)) return;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "node_modules" || entry.name.startsWith(".")) continue;
      walk(fullPath, out);
    } else {
      const ext = path.extname(entry.name);
      if (SOURCE_EXTENSIONS.has(ext) || STYLE_AND_DOC_EXTENSIONS.has(ext)) {
        out.push(path.relative(ROOT, fullPath).replaceAll("\\", "/"));
      }
    }
  }
}

function allSourceFiles(): string[] {
  const files: string[] = [];
  for (const dir of SOURCE_DIRS) {
    walk(path.join(ROOT, dir), files);
  }

  // Include root TypeScript configuration files
  for (const entry of readdirSync(ROOT, { withFileTypes: true })) {
    if (entry.isFile() && SOURCE_EXTENSIONS.has(path.extname(entry.name))) {
      files.push(entry.name);
    }
  }
  return files;
}

function handleCloseBrace(
  scanner: ts.Scanner,
  depths: number[],
  braceDepth: number,
): { kind: ts.SyntaxKind; braceDepth: number } {
  const nextDepth = braceDepth - 1;
  if (depths.length === 0 || depths.at(-1) !== nextDepth) {
    return { kind: scanner.scan(), braceDepth: nextDepth };
  }
  const rescanned = scanner.reScanTemplateToken(false);
  if (rescanned === ts.SyntaxKind.TemplateTail) {
    depths.pop();
    return { kind: rescanned, braceDepth: nextDepth };
  }
  return { kind: rescanned, braceDepth: nextDepth + 1 };
}

function stepScanner(
  scanner: ts.Scanner,
  kind: ts.SyntaxKind,
  depths: number[],
  state: { braceDepth: number; file: string; text: string; issues: string[] },
): ts.SyntaxKind {
  if (kind === ts.SyntaxKind.TemplateHead) {
    depths.push(state.braceDepth);
    state.braceDepth++;
    return scanner.scan();
  }
  if (kind === ts.SyntaxKind.OpenBraceToken) {
    state.braceDepth++;
    return scanner.scan();
  }
  if (kind === ts.SyntaxKind.CloseBraceToken) {
    const next = handleCloseBrace(scanner, depths, state.braceDepth);
    state.braceDepth = next.braceDepth;
    return next.kind;
  }
  if (kind === ts.SyntaxKind.MultiLineCommentTrivia) {
    const line = state.text
      .slice(0, scanner.getTokenStart())
      .split("\n").length;
    state.issues.push(
      `${state.file}:${String(line)}: block comment /* ... */ is not allowed`,
    );
  }
  return scanner.scan();
}

function commentIssues(file: string, text: string): string[] {
  const issues: string[] = [];
  const scanner = ts.createScanner(
    ts.ScriptTarget.Latest,
    false,
    ts.LanguageVariant.JSX,
    text,
  );
  let kind = scanner.scan();
  const depths: number[] = [];
  const state = { braceDepth: 0, file, text, issues };

  while (kind !== ts.SyntaxKind.EndOfFileToken) {
    kind = stepScanner(scanner, kind, depths, state);
  }
  return issues;
}

function checkCommentLine(
  file: string,
  line: string,
  lineNumber: number,
  previous: string,
): string[] {
  const issues: string[] = [];
  if (line.length > MAX_COMMENT) {
    issues.push(
      `${file}:${String(lineNumber)}: comment exceeds ${String(MAX_COMMENT)} chars`,
    );
  }
  const opensBlock = /[{([,:]$/.test(previous);
  if (
    line.trim().startsWith("//") &&
    lineNumber > 1 &&
    previous !== "" &&
    !opensBlock
  ) {
    issues.push(
      `${file}:${String(lineNumber)}: comment needs a blank line before it`,
    );
  }
  return issues;
}

function checkCodeLine(
  file: string,
  line: string,
  lineNumber: number,
): string[] {
  const issues: string[] = [];
  if (/console\.log\s*\(/.test(line)) {
    issues.push(`${file}:${String(lineNumber)}: console.log is not allowed`);
  }
  if (/\bdebugger\b/.test(line)) {
    issues.push(`${file}:${String(lineNumber)}: debugger is not allowed`);
  }
  if (
    /eslint-disable|@ts-ignore|@ts-expect-error|@ts-nocheck/.test(line) &&
    !/(?:--|:)\s*\S+/.test(line)
  ) {
    issues.push(
      `${file}:${String(lineNumber)}: suppression needs a written reason`,
    );
  }
  if (/TODO|FIXME/.test(line) && !/#\d+|https?:\/\//.test(line)) {
    issues.push(
      `${file}:${String(lineNumber)}: TODO/FIXME needs an issue reference`,
    );
  }
  return issues;
}

function checkBlockCoverage(
  file: string,
  lineCount: number,
  comments: Set<number>,
): string[] {
  const issues: string[] = [];

  // The file header does not count; every later 50-line block needs its own comment.
  for (let start = 2; start <= lineCount; start += COMMENT_BLOCK) {
    const end = Math.min(start + COMMENT_BLOCK - 1, lineCount);
    if (end - start + 1 < 10) continue;
    let found = false;
    for (let line = start; line <= end; line++) {
      if (comments.has(line)) {
        found = true;
        break;
      }
    }
    if (!found) {
      issues.push(
        `${file}:${String(start)}-${String(end)}: no comment in this block`,
      );
    }
  }
  return issues;
}

function ruleIssues(file: string, text: string): string[] {
  if (file.endsWith("checkCodeRules.ts")) return [];
  const issues: string[] = [];
  const lines = text.split(/\r?\n/);
  const comments = new Set<number>();

  for (const [index, line] of lines.entries()) {
    const lineNumber = index + 1;
    const trimmed = line.trim();
    if (trimmed.startsWith("//") || trimmed.startsWith("{/*")) {
      comments.add(lineNumber);
      const previous = lines.at(lineNumber - 2)?.trim() ?? "";
      issues.push(...checkCommentLine(file, line, lineNumber, previous));
      continue;
    }
    issues.push(...checkCodeLine(file, line, lineNumber));
  }

  issues.push(...checkBlockCoverage(file, lines.length, comments));
  if (
    /catch\s*\([^)]{0,60}\)\s*\{\s*\}/.test(text) ||
    /catch\s*\{\s*\}/.test(text)
  ) {
    issues.push(`${file}: empty catch block`);
  }
  return issues;
}

function checkLineFormatting(file: string, lines: string[]): string[] {
  const issues: string[] = [];
  let consecutiveBlanks = 0;

  for (const [index, rawLine] of lines.entries()) {
    const curr = rawLine.trim();
    const next = lines.at(index + 1)?.trim() ?? "";
    if (curr.startsWith("//") && next.startsWith("//")) {
      issues.push(`${file}:${String(index + 1)}: consecutive comment lines`);
    }
    if (curr === "") {
      consecutiveBlanks++;
      if (consecutiveBlanks > 1 && index < lines.length - 1) {
        issues.push(
          `${file}:${String(index + 1)}: more than 1 consecutive blank line`,
        );
      }
    } else {
      consecutiveBlanks = 0;
    }
  }
  return issues;
}

function checkHeader(file: string, lines: string[]): string[] {
  if (lines.length === 0) return [];
  if (!lines.at(0)?.trim().startsWith("//")) {
    return [`${file}:1: missing file header comment`];
  }
  if (lines.length < 2 || (lines.at(1)?.trim().length ?? 0) > 0) {
    return [`${file}:2: file header needs a blank line after it`];
  }
  return [];
}

function structuralIssues(file: string, text: string): string[] {
  const issues: string[] = [];
  const lines = text.split(/\r?\n/);
  if (lines.length > MAX_LINES) {
    issues.push(
      `${file}: ${String(lines.length)} lines exceeds ${String(MAX_LINES)}`,
    );
  }

  issues.push(...checkHeader(file, lines), ...checkLineFormatting(file, lines));
  const base =
    file
      .split("/")
      .pop()
      ?.replace(/\.d\.ts$/, "")
      .replace(/\.(test\.)?tsx?$/, "") ?? "";
  if (!FILENAME_EXCEPTIONS.has(base) && !/^[a-z][a-zA-Z0-9]*$/.test(base)) {
    issues.push(`${file}: filename is not camelCase`);
  }
  return issues;
}

function resolveTargets(staged: boolean, explicit: string[]): string[] {
  if (explicit.length > 0) return explicit;
  if (staged) {
    return gitList(["diff", "--cached", "--name-only", "--diff-filter=ACMR"]);
  }
  return allSourceFiles();
}

const staged = process.argv.includes("--staged");
const explicit = process.argv
  .slice(2)
  .filter((arg) => !arg.startsWith("--"))
  .map((arg) => arg.replaceAll("\\", "/"));
const trackedFiles = resolveTargets(staged, explicit);
const sourceFiles = trackedFiles.filter((file) =>
  SOURCE_EXTENSIONS.has(path.extname(file)),
);

function styleOrHtmlIssues(file: string, ext: string, text: string): string[] {
  const lines = text.split(/\r?\n/);
  const issues: string[] = [];
  if (lines.length > MAX_LINES) {
    issues.push(
      `${file}: ${String(lines.length)} lines exceeds ${String(MAX_LINES)}`,
    );
  }
  if (ext === ".css") {
    if (!lines.at(0)?.trim().startsWith("/*")) {
      issues.push(`${file}:1: CSS file needs a /* ... */ header comment`);
    } else if (lines.length < 2 || (lines.at(1)?.trim().length ?? 0) > 0) {
      issues.push(`${file}:2: CSS file header needs a blank line after it`);
    }
  }
  return issues;
}

const issues = trackedFiles.flatMap((file) => {
  if (file.startsWith("tmp/") || file.startsWith("public/ort/")) return [];
  const ext = path.extname(file);
  if (BANNED_EXTENSIONS.has(ext)) {
    return [`${file}: banned ${ext} extension; use .ts or .tsx`];
  }
  if (STYLE_AND_DOC_EXTENSIONS.has(ext)) {
    const text = readFileSync(path.join(ROOT, file), "utf8");
    return styleOrHtmlIssues(file, ext, text);
  }
  if (!SOURCE_EXTENSIONS.has(ext)) return [];
  const text = readFileSync(path.join(ROOT, file), "utf8");
  return [
    ...structuralIssues(file, text),
    ...commentIssues(file, text),
    ...ruleIssues(file, text),
  ];
});

if (issues.length > 0) {
  console.error(`check:rules found ${String(issues.length)} issue(s):`);
  for (const issue of issues) console.error(`  ${issue}`);
  process.exit(1);
}

console.warn(
  `check:rules passed for ${String(sourceFiles.length)} source file(s).`,
);
