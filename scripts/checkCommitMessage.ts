// Rejects commit subjects that break the repository's Title Case convention.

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

// Short articles, conjunctions, and prepositions stay lowercase mid-subject
const MINOR_WORDS = new Set([
  "a",
  "an",
  "the",
  "and",
  "but",
  "or",
  "nor",
  "for",
  "yet",
  "so",
  "at",
  "by",
  "in",
  "of",
  "on",
  "to",
  "up",
  "as",
  "vs",
  "via",
  "per",
  "off",
  "out",
  "with",
  "from",
  "into",
  "onto",
  "over",
]);

const [messagePath] = Bun.argv.slice(2);
if (!messagePath) {
  console.error("commit-msg: missing message file argument");
  process.exit(1);
}

const raw = await Bun.file(messagePath).text();
const message = raw.replaceAll("\r\n", "\n");
const [subject = "", secondLine = ""] = message.split("\n", 2);
const SKIP = /^(?:Merge |Revert |fixup! |squash! |amend! )/;
if (SKIP.test(subject)) process.exit(0);
const CONVENTIONAL =
  /^(?:feat|fix|chore|docs|refactor|test|build|ci|perf|style):/i;

// Validate subject length, casing, spacing, and minor-word style
const errors: string[] = [];
if (!subject.trim()) errors.push("subject is empty");
if (subject.length > 40) {
  errors.push(`subject is ${String(subject.length)} characters (max 40)`);
}
if (/[.!?]$/.test(subject)) {
  errors.push("subject must not end with punctuation");
}
if (CONVENTIONAL.test(subject)) {
  errors.push("drop the Conventional Commit prefix and use Title Case");
}
if (secondLine.trim() !== "") {
  errors.push("leave one blank line after the subject");
}

// Strip leading and trailing punctuation while keeping identifiers and separators
function stripPunctuation(word: string): string {
  let start = 0;
  let end = word.length;
  while (start < end && !/[\w@&]/.test(word.charAt(start))) start++;
  while (end > start && !/[\w@&]/.test(word.charAt(end - 1))) end--;
  return word.slice(start, end);
}

const words = subject.split(/\s+/).filter(Boolean);
for (const [index, rawWord] of words.entries()) {
  const token = stripPunctuation(rawWord);
  if (!token || token === "&" || LOWERCASE_TOKENS.has(token)) continue;

  const lower = token.toLowerCase();
  if (lower === "and") {
    errors.push('use "&" instead of "and"');
    continue;
  }

  // Minor words stay lowercase in the middle of the subject
  const isEdge = index === 0 || index === words.length - 1;
  if (!isEdge && MINOR_WORDS.has(lower)) {
    if (/[A-Z]/.test(token)) {
      errors.push(`"${token}" should be lowercase "${lower}"`);
    }
    continue;
  }

  // Paths, acronyms, and Title Case words are allowed; mixed-case bUg is not
  if (/[./@]/.test(token) || !/[a-z]/.test(token) || /^[A-Z]/.test(token)) {
    continue;
  }
  errors.push(`"${token}" is not capitalized`);
}

// Surface every violation before failing the hook
if (errors.length > 0) {
  console.error(`commit-msg: ${subject}`);
  for (const error of errors) console.error(`  - ${error}`);
  console.error("  Example: Fix Tile Seam & Cache for Web");
  process.exit(1);
}
