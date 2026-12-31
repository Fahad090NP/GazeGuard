// Shared scanner-based comment, suppression, and Rust rule checks.

import ts from "typescript";

const MAX_COMMENT = 200;

interface ScannerState {
  braceDepth: number;
  file: string;
  text: string;
  issues: string[];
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
  state: ScannerState,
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
export function maskLiterals(text: string): string {
  const scanner = ts.createScanner(
    ts.ScriptTarget.Latest,
    false,
    ts.LanguageVariant.JSX,
    text,
  );
  const parts: string[] = [];
  const depths: number[] = [];
  const state: ScannerState = {
    braceDepth: 0,
    file: "",
    text,
    issues: [],
  };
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

export function commentIssues(file: string, text: string): string[] {
  const issues: string[] = [];
  const scanner = ts.createScanner(
    ts.ScriptTarget.Latest,
    false,
    ts.LanguageVariant.JSX,
    text,
  );
  let kind = scanner.scan();
  const depths: number[] = [];
  const state: ScannerState = { braceDepth: 0, file, text, issues };
  while (kind !== ts.SyntaxKind.EndOfFileToken) {
    kind = stepScanner(scanner, kind, depths, state);
  }
  return issues;
}

// Blank interior characters while preserving quotes, escapes, and newlines
function maskSpan(out: string[], start: number, end: number): void {
  const segment = out
    .slice(start, end)
    .join("")
    .replaceAll(/[^\r\n]/g, " ");
  out.splice(start, end - start, ...segment.split(""));
}

function maskQuoted(out: string[], text: string, start: number): number {
  let i = start;
  while (i < text.length) {
    const ch = text.charAt(i);
    if (ch === "\\") {
      maskSpan(out, i, i + 2);
      i += 2;
      continue;
    }
    if (ch === '"') return i + 1;
    maskSpan(out, i, i + 1);
    i += 1;
  }
  return i;
}

function maskRustRawString(
  out: string[],
  text: string,
  pos: number,
): number | undefined {
  const raw = /^(?:[bc]?)r(#*)"/.exec(text.slice(pos));
  if (!raw) return undefined;
  const closing = `"${raw[1] ?? ""}`;
  const start = pos + raw[0].length;
  const end = text.indexOf(closing, start);
  if (end === -1) return undefined;
  maskSpan(out, start, end);
  return end + closing.length;
}

function maskRustQuotedString(
  out: string[],
  text: string,
  pos: number,
): number | undefined {
  if (text.charAt(pos) === '"') {
    return maskQuoted(out, text, pos + 1);
  }
  if (text.charAt(pos) === "b" && text.charAt(pos + 1) === '"') {
    return maskQuoted(out, text, pos + 2);
  }
  return undefined;
}

function maskRustCharLiteral(
  out: string[],
  text: string,
  pos: number,
): number | undefined {
  if (
    text.charAt(pos) !== "'" ||
    !/^'(?:\\.|[^'\\\n])'/.test(text.slice(pos))
  ) {
    return undefined;
  }
  maskSpan(out, pos + 1, pos + 2);
  return pos + 3;
}

// Mask Rust string, raw-string, and char literals while leaving comments checkable
export function maskRustLiterals(text: string): string {
  const out = text.split("");
  let i = 0;
  while (i < text.length) {
    if (text.startsWith("//", i)) {
      const newline = text.indexOf("\n", i);
      i = newline === -1 ? text.length : newline + 1;
      continue;
    }
    const next =
      maskRustRawString(out, text, i) ??
      maskRustQuotedString(out, text, i) ??
      maskRustCharLiteral(out, text, i);
    i = next ?? i + 1;
  }
  return out.join("");
}

// Rust strings may contain /* without opening a block comment, so scan outside quotes
export function rustBlockCommentIssues(file: string, text: string): string[] {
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
export function checkCommentLine(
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
  if (previous !== "" && lineNumber > 1 && line.trimStart().startsWith("//")) {
    issues.push(
      `${file}:${String(lineNumber)}: comment needs a blank line before it`,
    );
  }
  return issues;
}

// Remove trailing line comments so `catch {} // reason` is still detected
function stripLineComment(line: string): string {
  return (line.split("//", 2)[0] ?? "").trim();
}

function isEmptyCatchBody(body: string): boolean {
  return body === "" || body.startsWith("}");
}

function readSameLineCatchBody(
  lines: readonly string[],
  index: number,
  bracePos: number,
): string {
  let body = stripLineComment((lines.at(index) ?? "").slice(bracePos + 1));
  for (
    let cursor = index + 1;
    body === "" && cursor < lines.length;
    cursor += 1
  ) {
    body = stripLineComment(lines.at(cursor) ?? "");
  }
  return body;
}

function readNextLineCatchBody(
  lines: readonly string[],
  index: number,
): string {
  const next = stripLineComment(lines.at(index + 1) ?? "");
  return next.startsWith("{")
    ? stripLineComment(next.slice(1) || (lines.at(index + 2) ?? ""))
    : "code";
}

// Flag catch blocks that contain neither statements nor diagnostics
export function hasEmptyCatch(lines: readonly string[]): boolean {
  for (const [index, rawLine] of lines.entries()) {
    const line = stripLineComment(rawLine);
    const catchPos = line.indexOf("catch");
    if (catchPos === -1) continue;
    const bracePos = line.indexOf("{", catchPos);
    const body =
      bracePos === -1
        ? readNextLineCatchBody(lines, index)
        : readSameLineCatchBody(lines, index, bracePos);
    if (isEmptyCatchBody(body)) return true;
  }
  return false;
}

// Reject unreviewed suppressions and untracked task markers in code and comments
export function checkSharedCodeLine(
  file: string,
  line: string,
  lineNumber: number,
): string[] {
  const issues: string[] = [];
  if (
    /eslint-disable|@ts-ignore|@ts-expect-error|@ts-nocheck/.test(line) &&
    !/\s--\s+\S+/.test(line)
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

export function checkCodeLine(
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
    /\.catch\s*\(\s*(?:\(\s*\)|\w+)\s*=>\s*(?:\{\s*\}|false|void\s+0|undefined|null)\s*\)/.test(
      line,
    )
  ) {
    issues.push(
      `${file}:${String(lineNumber)}: silent catch callback must handle the error`,
    );
  }
  return [...issues, ...checkSharedCodeLine(file, line, lineNumber)];
}

// Rust forbids panics, unsafe without justification, and debug output
export function checkRustLine(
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

  // Reject empty or unquoted expect reasons that hide why a panic is acceptable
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
