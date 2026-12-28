// Enforces repository comment, size, header, filename, and source rules.

import { existsSync } from "node:fs";
import path from "node:path";

import ts from "typescript";

import { isIgnoredPath, ROOT } from "./ignore.ts";

const MAX_LINES = 800;
const MAX_COMMENT = 200;
const COMMENT_BLOCK = 50;
const SOURCE_DIRS = ["entrypoints", "lib", "scripts", "tests", "rust"] as const;
const SOURCE_EXTENSIONS = new Set([".ts", ".tsx", ".rs"]);
const STRUCTURED_EXTENSIONS = new Set([".css", ".html", ".jsonc", ".md"]);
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

// Run git through Bun without swallowing failures
function gitList(args: string[]): string[] {
  const result = Bun.spawnSync(["git", ...args], {
    cwd: ROOT,
    stdout: "pipe",
    stderr: "pipe",
  });
  if (result.exitCode !== 0) {
    throw new Error(
      `git ${args.join(" ")} failed: ${result.stderr.toString().trim()}`,
    );
  }
  return result.stdout
    .toString()
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

function walk(dir: string, out: string[]): void {
  if (!existsSync(dir)) return;
  for (const entry of new Bun.Glob("**/*").scanSync(dir)) {
    const fullPath = path.join(dir, entry);
    const parts = fullPath.split(path.sep);
    if (
      parts.some(
        (part) =>
          part.startsWith(".") || part === "node_modules" || part === "target",
      )
    ) {
      continue;
    }
    const ext = path.extname(fullPath);
    if (SOURCE_EXTENSIONS.has(ext) || STRUCTURED_EXTENSIONS.has(ext)) {
      out.push(path.relative(ROOT, fullPath).replaceAll("\\", "/"));
    }
  }
}

function allSourceFiles(): string[] {
  const files: string[] = [];
  for (const dir of SOURCE_DIRS) {
    walk(path.join(ROOT, dir), files);
  }
  for (const entry of new Bun.Glob("*").scanSync(ROOT)) {
    if (SOURCE_EXTENSIONS.has(path.extname(entry))) files.push(entry);
  }
  return [...new Set(files)];
}

// Rescan template continuations when an interpolation brace closes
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

// Mask string, template, and regex literals so detector patterns never match their own definitions
function maskLiterals(text: string): string {
  const scanner = ts.createScanner(
    ts.ScriptTarget.Latest,
    false,
    ts.LanguageVariant.JSX,
    text,
  );
  const parts: string[] = [];
  const depths: number[] = [];
  const state = { braceDepth: 0, file: "", text, issues: [] as string[] };
  let cursor = 0;
  let kind = scanner.scan();
  while (kind !== ts.SyntaxKind.EndOfFileToken) {
    if (kind === ts.SyntaxKind.SlashToken) {
      kind = scanner.reScanSlashToken();
    }
    const start = scanner.getTokenStart();
    const end = scanner.getTokenEnd();
    const token = text.slice(start, end);
    const isLiteral =
      kind === ts.SyntaxKind.StringLiteral ||
      kind === ts.SyntaxKind.NoSubstitutionTemplateLiteral ||
      kind === ts.SyntaxKind.TemplateHead ||
      kind === ts.SyntaxKind.TemplateMiddle ||
      kind === ts.SyntaxKind.TemplateTail ||
      kind === ts.SyntaxKind.RegularExpressionLiteral;
    parts.push(
      text.slice(cursor, start),
      isLiteral ? token.replaceAll(/\S/g, " ") : token,
    );
    cursor = end;
    kind = stepScanner(scanner, kind, depths, state);
  }
  parts.push(text.slice(cursor));
  return parts.join("");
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

// Rust strings may contain /* without opening a block comment, so scan outside quotes
function rustBlockCommentIssues(file: string, text: string): string[] {
  const issues: string[] = [];
  let inString = false;
  let line = 1;
  for (let i = 0; i < text.length; i += 1) {
    const char = text.charAt(i);
    if (char === "\n") {
      line += 1;
      inString = false;
      continue;
    }
    if (char === '"' && text.charAt(i - 1) !== "\\") {
      inString = !inString;
      continue;
    }
    if (!inString && char === "/" && text.charAt(i + 1) === "*") {
      issues.push(
        `${file}:${String(line)}: block comment /* ... */ is not allowed`,
      );
    }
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

// Rules shared by TypeScript and Rust sources
function checkSharedCodeLine(
  file: string,
  line: string,
  lineNumber: number,
): string[] {
  const issues: string[] = [];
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
    /\.catch\s*\(\s*\(\s*\)\s*=>\s*(?:\{\s*\}|false|void\s+0)\s*\)/.test(line)
  ) {
    issues.push(
      `${file}:${String(lineNumber)}: silent catch callback must handle the error`,
    );
  }
  return [...issues, ...checkSharedCodeLine(file, line, lineNumber)];
}

// Rust forbids panics, unsafe without justification, and debug output
function checkRustLine(
  file: string,
  line: string,
  lineNumber: number,
  previous: string,
): string[] {
  const issues = checkSharedCodeLine(file, line, lineNumber);
  if (/\bunsafe\b/.test(line) && !`${previous} ${line}`.includes("SAFETY:")) {
    issues.push(
      `${file}:${String(lineNumber)}: unsafe requires a SAFETY comment`,
    );
  }
  if (/\.unwrap\s*\(/.test(line)) {
    issues.push(
      `${file}:${String(lineNumber)}: unwrap is forbidden; use ? or expect with reason`,
    );
  }
  if (/\.expect\s*\(\s*(?:""|\)|[^"])/.test(line)) {
    issues.push(
      `${file}:${String(lineNumber)}: expect requires a written reason`,
    );
  }
  if (/\b(?:dbg|println|eprintln)!\s*\(/.test(line)) {
    issues.push(
      `${file}:${String(lineNumber)}: debug and print macros are forbidden`,
    );
  }
  if (/#!?\[allow\(/.test(line) && !/(?:--|:|\/\/)\s*\S+/.test(line)) {
    issues.push(
      `${file}:${String(lineNumber)}: lint allowance needs a written reason`,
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

  // The file header does not count; every complete 50-line block after it needs a comment.
  for (let start = 2; start <= lineCount; start += COMMENT_BLOCK) {
    const end = Math.min(start + COMMENT_BLOCK - 1, lineCount);
    if (end - start + 1 < COMMENT_BLOCK) continue;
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

interface LineContext {
  file: string;
  line: string;
  codeLine: string;
  previous: string;
}

function lineRuleIssues(context: LineContext, lineNumber: number): string[] {
  const { file, line, codeLine, previous } = context;
  const trimmed = line.trim();
  if (trimmed.startsWith("//") || trimmed.startsWith("{/*")) {
    return checkCommentLine(file, line, lineNumber, previous);
  }
  if (file.endsWith(".rs")) {
    return checkRustLine(file, line, lineNumber, previous);
  }
  return checkCodeLine(file, codeLine, lineNumber);
}

// Standalone and trailing comments both satisfy comment density requirements
function hasComment(line: string): boolean {
  return (
    line.trim().startsWith("//") ||
    line.trim().startsWith("{/*") ||
    /\s\/\//.test(line)
  );
}

// Check per-line rules using masked code lines and collect comment line numbers
function ruleIssues(file: string, text: string): string[] {
  const lines = text.split(/\r?\n/);
  const maskedLines = (file.endsWith(".rs") ? text : maskLiterals(text)).split(
    /\r?\n/,
  );
  const comments = new Set<number>();
  const issues: string[] = [];

  for (const [index, line] of lines.entries()) {
    const lineNumber = index + 1;
    if (hasComment(line)) comments.add(lineNumber);
    const previous = lines.at(lineNumber - 2)?.trim() ?? "";
    const codeLine = maskedLines.at(index) ?? "";
    issues.push(
      ...lineRuleIssues({ file, line, codeLine, previous }, lineNumber),
    );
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

// Limit blank runs to a single line throughout the file
function checkBlankLines(file: string, lines: string[]): string[] {
  const issues: string[] = [];
  let consecutiveBlanks = 0;
  for (const [index, rawLine] of lines.entries()) {
    if (rawLine.trim() !== "") {
      consecutiveBlanks = 0;
      continue;
    }
    consecutiveBlanks++;
    if (consecutiveBlanks > 1 && index < lines.length - 1) {
      issues.push(
        `${file}:${String(index + 1)}: more than 1 consecutive blank line`,
      );
    }
  }
  return issues;
}

// Enforce one blank line between standalone comments and between blocks
function checkLineFormatting(file: string, lines: string[]): string[] {
  const issues: string[] = [];
  for (const [index, rawLine] of lines.entries()) {
    const curr = rawLine.trim();
    const next = lines.at(index + 1)?.trim() ?? "";
    const rustDocRun =
      file.endsWith(".rs") && curr.startsWith("///") && next.startsWith("///");
    if (curr.startsWith("//") && next.startsWith("//") && !rustDocRun) {
      issues.push(`${file}:${String(index + 1)}: consecutive comment lines`);
    }
  }
  return [...issues, ...checkBlankLines(file, lines)];
}

function checkHeader(file: string, lines: string[]): string[] {
  const first = lines.at(0)?.trim() ?? "";
  if (
    !first.startsWith("//") ||
    (first.startsWith("//!") && !file.endsWith(".rs"))
  ) {
    return [`${file}:1: missing file header comment`];
  }

  // Every file header must be followed by exactly one blank line
  if (lines.length < 2 || (lines.at(1)?.trim().length ?? 0) > 0) {
    return [`${file}:2: file header needs a blank line after it`];
  }
  return [];
}

function checkFilename(file: string): string[] {
  const base =
    file
      .split("/")
      .pop()
      ?.replace(/\.d\.ts$/, "")
      .replace(/\.(test\.)?tsx?$/, "")
      .replace(/\.rs$/, "") ?? "";
  if (FILENAME_EXCEPTIONS.has(base)) return [];
  if (file.endsWith(".rs")) {
    return /^[a-z][a-z0-9_]*$/.test(base)
      ? []
      : [`${file}: Rust filename is not snake_case`];
  }
  return /^[a-z][a-zA-Z0-9]*$/.test(base)
    ? []
    : [`${file}: filename is not camelCase`];
}

// Enforce line budget, header, comment layout, and naming conventions
function structuralIssues(file: string, text: string): string[] {
  const lines = text.split(/\r?\n/);
  return [
    ...(lines.length > MAX_LINES
      ? [`${file}: ${String(lines.length)} lines exceeds ${String(MAX_LINES)}`]
      : []),
    ...checkHeader(file, lines),
    ...checkLineFormatting(file, lines),
    ...checkFilename(file),
  ];
}

function styleOrDocIssues(file: string, ext: string, text: string): string[] {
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

function resolveTargets(staged: boolean, explicit: string[]): string[] {
  if (explicit.length > 0) return explicit;
  if (staged) {
    return gitList(["diff", "--cached", "--name-only", "--diff-filter=ACMR"]);
  }
  return allSourceFiles();
}

const staged = Bun.argv.includes("--staged");
const explicit = Bun.argv
  .slice(2)
  .filter((arg) => !arg.startsWith("--"))
  .map((arg) => arg.replaceAll("\\", "/"));
const trackedFiles = resolveTargets(staged, explicit);
const sourceFiles = trackedFiles.filter((file) =>
  SOURCE_EXTENSIONS.has(path.extname(file)),
);

// Vendored and git-ignored files are excluded through the central ignore list
const texts = await Promise.all(
  trackedFiles
    .filter((file) => !isIgnoredPath(file))
    .map(
      async (file) =>
        [file, await Bun.file(path.join(ROOT, file)).text()] as const,
    ),
);
const issues = texts.flatMap(([file, text]) => {
  const ext = path.extname(file);
  if (BANNED_EXTENSIONS.has(ext)) {
    return [`${file}: banned ${ext} extension; use .ts, .tsx, or .rs`];
  }
  if (STRUCTURED_EXTENSIONS.has(ext)) return styleOrDocIssues(file, ext, text);
  if (!SOURCE_EXTENSIONS.has(ext)) return [];
  return [
    ...structuralIssues(file, text),
    ...(file.endsWith(".rs")
      ? rustBlockCommentIssues(file, text)
      : commentIssues(file, text)),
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
