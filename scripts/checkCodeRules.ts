// Enforces repository comment, size, header, filename, and source rules.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";

import ts from "typescript";

import {
  isIgnoredPath,
  ROOT,
  trackedFiles as gitTrackedFiles,
} from "./ignore.ts";

const MAX_LINES = 800;
const MAX_COMMENT = 200;
const COMMENT_BLOCK = 50;
const SOURCE_EXTENSIONS = new Set([".ts", ".tsx", ".rs"]);
const JSON_EXTENSIONS = new Set([".json", ".jsonc"]);
const TEXT_EXTENSIONS = new Set([
  ".css",
  ".html",
  ".md",
  ".toml",
  ".svg",
  ".json",
  ".jsonc",
  ".yml",
  ".yaml",
  ".txt",
]);
const CONFIG_FILES = new Set([".editorconfig", ".gitignore", ".gitattributes"]);
const LICENSE_FILES = new Set(["LICENSE", "NOTICE"]); // Exempt standard license texts from # headers
const BINARY_EXTENSIONS = new Set([
  ".png",
  ".wasm",
  ".onnx",
  ".ico",
  ".jpg",
  ".jpeg",
  ".gif",
  ".webp",
]);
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

// Resolve Git's bundled sh for syntax-checking tracked Husky and shell hooks
function findShell(): string {
  const onPath = Bun.which("sh");
  if (onPath) return onPath;
  const execPath = gitList(["--exec-path"])[0];
  if (!execPath) throw new Error("Cannot locate sh for shell hook validation");
  const candidate = path.resolve(
    execPath,
    "..",
    "..",
    "..",
    process.platform === "win32" ? "bin/sh.exe" : "bin/sh",
  );
  if (!existsSync(candidate)) {
    throw new Error(`Cannot locate sh at ${candidate}`);
  }
  return candidate;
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

// Enforce single-line comment length and blank-line spacing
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
    !opensBlock &&
    previous !== "" &&
    lineNumber > 1 &&
    line.trimStart().startsWith("//")
  ) {
    issues.push(
      `${file}:${String(lineNumber)}: comment needs a blank line before it`,
    );
  }
  return issues;
}

// Flag catch blocks that contain neither statements nor diagnostics
function hasEmptyCatch(lines: string[]): boolean {
  for (const [index, line] of lines.entries()) {
    const catchPos = line.indexOf("catch");
    if (catchPos === -1) continue;
    const bracePos = line.indexOf("{", catchPos);
    if (bracePos === -1) continue;
    let body = line.slice(bracePos + 1).trim();
    for (
      let cursor = index + 1;
      body === "" && cursor < lines.length;
      cursor += 1
    ) {
      body = (lines.at(cursor) ?? "").trim();
      if (body.startsWith("//")) body = "";
    }
    if (body === "" || body.startsWith("}")) return true;
  }
  return false;
}

// Reject unreviewed suppressions and TODOs across TypeScript and Rust sources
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

function hasCommentInRange(
  comments: ReadonlySet<number>,
  start: number,
  end: number,
): boolean {
  for (let line = start; line <= end; line++) {
    if (comments.has(line)) return true;
  }
  return false;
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
    if (!hasCommentInRange(comments, start, end)) {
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
    line.trimStart().startsWith("//") ||
    line.trimStart().startsWith("{/*") ||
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
  if (hasEmptyCatch(lines)) {
    issues.push(`${file}: empty or comment-only catch block`);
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
    if (!rustDocRun && curr.startsWith("//") && next.startsWith("//")) {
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

// Classify every git-tracked file so no file can silently escape validation
type FileKind =
  "ignored" | "banned" | "binary" | "source" | "shell" | "text" | "unknown";

// Husky hook files have no extension and live directly under .husky
function isShellFile(file: string, ext: string): boolean {
  return ext === ".sh" || (ext === "" && file.startsWith(".husky/"));
}

function classifyFile(file: string): FileKind {
  if (isIgnoredPath(file)) return "ignored";
  const ext = path.extname(file).toLowerCase();
  if (BANNED_EXTENSIONS.has(ext)) return "banned";
  if (BINARY_EXTENSIONS.has(ext)) return "binary";
  if (SOURCE_EXTENSIONS.has(ext)) return "source";
  if (isShellFile(file, ext)) return "shell";
  const base = path.basename(file);
  const isText =
    JSON_EXTENSIONS.has(ext) ||
    TEXT_EXTENSIONS.has(ext) ||
    CONFIG_FILES.has(base) ||
    LICENSE_FILES.has(base);
  return isText ? "text" : "unknown";
}

function checkTrailingWhitespace(file: string, lines: string[]): string[] {
  const issues: string[] = [];
  for (const [index, line] of lines.entries()) {
    if (line.endsWith(" ") || line.endsWith("\t")) {
      issues.push(`${file}:${String(index + 1)}: trailing whitespace`);
    }
  }
  return issues;
}

function checkJsonSyntax(file: string, text: string): string[] {
  if (!JSON_EXTENSIONS.has(path.extname(file).toLowerCase())) return [];
  try {
    Bun.JSONC.parse(text);
    return [];
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    return [`${file}: invalid JSON: ${detail}`];
  }
}

function checkLineCommentHeader(
  file: string,
  lines: string[],
  prefix: string,
  label: string,
): string[] {
  const first = lines.at(0)?.trim() ?? "";
  if (!first.startsWith(prefix)) {
    return [`${file}:1: ${label} needs a ${prefix} header comment`];
  }
  if ((lines.at(1)?.trim() ?? "x") !== "") {
    return [`${file}:2: ${label} header needs a blank line after it`];
  }
  return [];
}

// Require a doctype, single-line description, and blank line before HTML content
function checkHtmlHeader(file: string, lines: string[]): string[] {
  if (
    lines.at(0)?.trim() !== "<!doctype html>" ||
    !(lines.at(1)?.trim() ?? "").startsWith("<!--")
  ) {
    return [`${file}:1: HTML needs <!doctype html> then a <!-- ... --> header`];
  }
  if ((lines.at(2)?.trim() ?? "x") !== "") {
    return [`${file}:3: HTML header needs a blank line after it`];
  }
  return [];
}

function checkCssRules(file: string, lines: string[]): string[] {
  const comments = new Set<number>();
  for (const [index, line] of lines.entries()) {
    if (line.trimStart().startsWith("/*")) comments.add(index + 1);
  }
  return [
    ...checkLineCommentHeader(file, lines, "/*", "CSS"),
    ...checkBlockCoverage(file, lines.length, comments),
  ];
}

function isJsoncHeader(file: string, ext: string): boolean {
  return (
    ext === ".jsonc" ||
    file === "tsconfig.json" ||
    file === ".vscode/settings.json"
  );
}

type TextRule = (file: string, lines: string[]) => string[];

// Select the header and density rule for a tracked text file by format
function resolveTextRule(file: string, ext: string): TextRule | undefined {
  if (ext === ".html") return checkHtmlHeader;
  if (ext === ".css") return checkCssRules;
  if (ext === ".md") {
    return (target, lines) =>
      checkLineCommentHeader(target, lines, "# ", "Markdown");
  }
  if (CONFIG_FILES.has(path.basename(file))) {
    return (target, lines) =>
      checkLineCommentHeader(target, lines, "#", "config");
  }
  if (isJsoncHeader(file, ext)) {
    return (target, lines) =>
      checkLineCommentHeader(target, lines, "//", "JSONC");
  }
  return undefined;
}

function checkTextRules(file: string, lines: string[]): string[] {
  return (
    resolveTextRule(file, path.extname(file).toLowerCase())?.(file, lines) ?? []
  );
}

// Pin editor TypeScript to the workspace install so editor diagnostics match CI
function checkVsCodeSettings(file: string, text: string): string[] {
  if (file !== ".vscode/settings.json") return [];
  const issues: string[] = [];
  const deprecated = [
    '"typescript.tsserver.experimental.enableProjectDiagnostics"',
    '"typescript.tsdk"',
    '"typescript.enablePromptUseWorkspaceTsdk"',
  ];
  for (const key of deprecated) {
    if (text.includes(key)) {
      issues.push(`${file}: deprecated ${key}; use the js/ts.* equivalent`);
    }
  }
  if (!text.includes('"js/ts.tsdk.path"')) {
    issues.push(`${file}: missing js/ts.tsdk.path to pin workspace TypeScript`);
  }
  return issues;
}

// Enforce line budget, final newline, clean whitespace, and format rules
function commonTextIssues(file: string, text: string): string[] {
  const lines = text.split(/\r?\n/);
  return [
    ...(lines.length > MAX_LINES
      ? [`${file}: ${String(lines.length)} lines exceeds ${String(MAX_LINES)}`]
      : []),
    ...(text.endsWith("\n") ? [] : [`${file}: missing final newline`]),
    ...(file.endsWith(".md") ? [] : checkTrailingWhitespace(file, lines)),
    ...checkJsonSyntax(file, text),
    ...checkTextRules(file, lines),
    ...checkVsCodeSettings(file, text),
    ...checkBlankLines(file, lines),
  ];
}

function checkShellCommands(file: string, lines: string[]): string[] {
  const issues: string[] = [];
  for (const [index, line] of lines.entries()) {
    if (
      /\b(?:npm|npx|yarn|pnpm)\b/.test(line) &&
      !line.trimStart().startsWith("#")
    ) {
      issues.push(
        `${file}:${String(index + 1)}: use Bun instead of Node package managers`,
      );
    }
  }
  return issues;
}

// Validate tracked shell hooks for Bun-only commands and POSIX syntax
function shellIssues(file: string, text: string, shell: string): string[] {
  const lines = text.split(/\r?\n/);
  const issues: string[] = [];
  if (!lines.at(0)?.trim().startsWith("#")) {
    issues.push(`${file}:1: shell hook needs a # header comment`);
  }
  if ((lines.at(1)?.trim().length ?? 1) > 0) {
    issues.push(`${file}:2: shell hook header needs a blank line after it`);
  }
  const result = spawnSync(shell, ["-n", path.join(ROOT, file)], {
    encoding: "utf8",
  });
  if (result.status !== 0) {
    issues.push(
      `${file}: shell syntax error: ${result.stderr.trim() || "sh -n failed"}`,
    );
  }
  return [
    ...issues,
    ...checkShellCommands(file, lines),
    ...checkBlankLines(file, lines),
  ];
}

function resolveTargets(staged: boolean, explicit: string[]): string[] {
  if (explicit.length > 0) return explicit;
  if (staged) {
    return gitList(["diff", "--cached", "--name-only", "--diff-filter=ACMR"]);
  }
  return gitTrackedFiles();
}

const staged = Bun.argv.includes("--staged");
const explicit = Bun.argv
  .slice(2)
  .filter((arg) => !arg.startsWith("--"))
  .map((arg) => arg.replaceAll("\\", "/"));
const targets = resolveTargets(staged, explicit);
const shell = findShell();
const classified = targets.map((file) => [file, classifyFile(file)] as const);

// Read every text target in parallel so large tracked trees stay fast
const entries = await Promise.all(
  classified.map(
    async ([file, kind]) =>
      [
        file,
        kind,
        kind === "source" || kind === "shell" || kind === "text"
          ? await Bun.file(path.join(ROOT, file)).text()
          : "",
      ] as const,
  ),
);

// Every tracked file must belong to a known category or be centrally ignored
const issues: string[] = [];
for (const [file, kind, text] of entries) {
  if (kind === "ignored") continue;
  if (kind === "unknown") {
    issues.push(
      `${file}: uncategorized tracked file; add its rule in checkCodeRules.ts`,
    );
    continue;
  }
  if (kind === "banned") {
    issues.push(
      `${file}: banned ${path.extname(file)} extension; use .ts, .tsx, or .rs`,
    );
    continue;
  }
  if (kind === "binary") {
    if (Bun.file(path.join(ROOT, file)).size === 0) {
      issues.push(`${file}: empty binary asset`);
    }
    continue;
  }
  if (kind === "shell") {
    issues.push(...shellIssues(file, text, shell));
    continue;
  }
  if (kind === "text") {
    issues.push(...commonTextIssues(file, text));
    continue;
  }
  issues.push(
    ...structuralIssues(file, text),
    ...(file.endsWith(".rs")
      ? rustBlockCommentIssues(file, text)
      : commentIssues(file, text)),
    ...ruleIssues(file, text),
  );
}

if (issues.length > 0) {
  console.error(`check:rules found ${String(issues.length)} issue(s):`);
  for (const issue of issues) console.error(`  ${issue}`);
  process.exit(1);
}

console.warn(
  `check:rules passed for ${String(classified.length)} git-tracked file(s).`,
);
