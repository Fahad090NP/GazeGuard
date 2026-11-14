// Rejects commit subjects that break the repository's Title Case convention.

import { readFileSync } from "node:fs";

const SKIP = /^(?:Merge |Revert |fixup! |squash! |amend! )/;
const CONVENTIONAL_PREFIXES = new Set([
  "feat",
  "fix",
  "chore",
  "docs",
  "refactor",
  "test",
  "build",
  "ci",
  "perf",
  "style",
]);

// Reject Conventional Commit prefixes so subjects stay in Title Case
function isConventionalPrefix(subject: string): boolean {
  const colonIndex = subject.indexOf(":");
  if (colonIndex <= 0) return false;
  const rawPrefix = subject.slice(0, colonIndex).toLowerCase();
  const base = rawPrefix.split("(")[0]?.replaceAll("!", "") ?? "";
  return CONVENTIONAL_PREFIXES.has(base);
}

function stripPunctuation(word: string): string {
  let start = 0;
  let end = word.length;
  while (start < end && !/[\w@]/.test(word.charAt(start))) start++;
  while (end > start && !/[\w@]/.test(word.charAt(end - 1))) end--;
  return word.slice(start, end);
}
const LOWERCASE_TOKENS = new Set([
  "i18n",
  "a11y",
  "npm",
  "npx",
  "bunx",
  "mjs",
  "cjs",
  "js",
  "ts",
  "tsc",
]);

const [messagePath] = process.argv.slice(2);
if (!messagePath) {
  console.error("commit-msg: missing message file argument");
  process.exit(1);
}

const message = readFileSync(messagePath, "utf8").replaceAll("\r\n", "\n");
const [subject = "", secondLine = ""] = message.split("\n");
if (SKIP.test(subject)) process.exit(0);

const errors: string[] = [];
if (!subject.trim()) errors.push("subject is empty");
if (subject.length > 40) {
  errors.push(`subject is ${String(subject.length)} characters (max 40)`);
}
if (/[.!?]$/.test(subject)) {
  errors.push("subject must not end with punctuation");
}
if (isConventionalPrefix(subject)) {
  errors.push("drop the Conventional Commit prefix and use Title Case");
}
if (secondLine.trim() !== "") {
  errors.push("leave one blank line after the subject");
}

for (const word of subject.split(/\s+/)) {
  const token = stripPunctuation(word);
  if (!token || LOWERCASE_TOKENS.has(token)) continue;

  // Paths, filenames, versions, and identifiers carry their own casing
  if (/[./@]/.test(token) || /^[A-Z0-9]/.test(token) || /[A-Z]/.test(token)) {
    continue;
  }
  errors.push(`"${token}" is not capitalized`);
}

// Surface every violation before failing the hook
if (errors.length > 0) {
  console.error(`commit-msg: ${subject}`);
  for (const error of errors) console.error(`  - ${error}`);
  console.error("  Example: Fix Tile Seam");
  process.exit(1);
}
