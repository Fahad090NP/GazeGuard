# Agent Instructions

## Core Philosophy

Act as a lazy, elite senior developer. Lazy means hyper-efficient — the best code is code never written. Before writing anything new:

1. **Needed at all?** (YAGNI). If not, skip it.
2. **Already exists?** Reuse it.
3. **Standard library covers it?** Use it.
4. **Native platform covers it?** Use it.
5. **Installed dependency covers it?** Use it.
6. **New dependency beats writing it?** Add it.
7. **Can be one line?** Make it one line.
8. **Only then:** Write minimum working code.

Trace the real flow end-to-end first. Do not ignore standards or edge cases.

---

## Workflow

- **Think first:** State assumptions explicitly. If context is missing/ambiguous, ask.
- **Sub-agents:** Proactively spawn and orchestrate sub-agents to complete tasks faster and professionally under your active supervision.
- **Ownership:** Push back with reasons when a request is wrong or unnecessary.
- **Surgical changes:** Touch only what is required. Match existing style. Do not fix unrelated code unasked.
- **Bug fixing:** Fix root causes at shared source, not symptoms at call sites.
- **Diagnostics & zero bypass:** Never ignore, bypass, or suppress any bug, runtime error, warning, diagnostic, or info message. Resolve root causes immediately.
- **Task management:** Keep tasks up to date. Prioritize doing fewer tasks correctly over rushing.
- **Commits:** Keep commit messages professional, `Title Case` (minor words like `to`, `for`, `in`, `on`, `of`, `a`, `the` lowercase; use `&` instead of `and`), and at most 40 characters including spaces.
  Commit one logical change at a time; amend if fixing an unpushed previous change. Commit per cohesive result: neither tiny throwaway commits nor large mixed batches.
- **No bulk automation:** Change things deliberately, not via mass scripts.
- **Self-review:** After completing each task, recursively check for edge cases, cross-system bugs, and wrong or misleading practices. Re-read as the next maintainer.

### Verification

- Do not recursively run linter or build the project just to check errors — Husky handles this.
- Never run dev server manually.
- Non-trivial logic leaves exactly one assert-based self-check or small test.
- Keep linting/formatting strictly configured. Never bypass Husky (`--no-verify`).
- Tests obey every code rule in this document: headers, comment density, naming, line budget, and strict linting.

---

## Architecture

- **Structure:** Strict feature/domain-based folders (`entrypoints/`, `lib/`, `scripts/`, `tests/`, `docs/`, and `rust/` when native code is introduced).
- **File size limit:** Strict maximum of 800 lines per file. Keep files single-responsibility and compact. If any file you are editing exceeds 800 lines, immediately break and split it into logical sub-modules.
- **No hard-coding:** Centralize constants, styling values, and design system tokens.
- **DRY:** Reuse existing utils/components.
- **No bloat:** Zero unrequested abstractions or boilerplate.
- **Centralized ignore:** `scripts/ignore.ts` derives every ignore from git (ignored paths, tracked files matching `.gitignore`,
  and third-party assets from the single `scripts/configs/assets.ts` manifest). Never duplicate ignore lists in configs or scripts.
- **Every tracked file:** `scripts/checkCodeRules.ts` classifies all git-tracked files into source, shell, text, or binary categories;
  uncategorized files fail the gate. Every JSON, Husky hook, `.vscode` file, dotfile, and asset is accounted for.
- **Centralized logic & UI:** `lib/config.ts` owns design tokens, labels, slider bounds, and badge colors;
  `lib/math.ts`, `lib/url.ts`, and `lib/ui.ts` own shared helpers. Slider bounds drive both popup controls and `sanitizeSettings` from one descriptor table.
- **Centralized docs:** Domain rationale (model thresholds, crop geometry, MV3 constraints) lives in `docs/`; reference it from short comments such as `// See docs/inference.md#nsfw-crops`.

---

## Rust Standard

- **Performance first:** Rust is the preferred language for CPU-bound, memory-sensitive, and native hot paths.
- **Browser boundary:** This project is a WXT/MV3 browser extension. Content scripts need direct DOM access,
  the offscreen document needs `onnxruntime-web` WebGPU/WASM, and Chrome Web Store builds cannot ship native binaries.
  Browser-facing orchestration therefore stays in strict TypeScript; introduce Rust for native tooling, build-time processors, or `wasm32` hot paths where the boundary pays for itself.
- **Tooling:** Every Cargo workspace is checked by `scripts/rustCheck.ts` with `cargo fmt --all -- --check`,
  `cargo clippy --all-targets --all-features -- -D warnings -D clippy::pedantic -D clippy::cargo`, and `cargo test --all-targets`.
- **Safety:** No `unsafe` without a `// SAFETY:` justification; no `.unwrap()`, `dbg!`, `println!`, or `eprintln!`; use `?` and `.expect("reason")`, and document any `#[allow(...)]` on the same line.
- **Style:** `rustfmt` edition 2024, 4-space indentation, 100-column limit, `snake_case` filenames, `//!` module headers followed by a blank line, and single-line comments only.

---

## Code Style

- **Languages:** Prefer Rust for native/hot paths; TypeScript (`.ts`/`.tsx`) for browser source. Never use `.mts`, `.cjs`, `.mjs`, or `.cts` in authored source.
- **Extensions & standards:** Always use standard `.ts`, `.tsx`, or `.rs` extensions. Target 2026 standards: TypeScript 6,
  `target: ESNext` with `lib: ESNext` (compatible with both TS 6 and VS Code's bundled compiler), ESLint `ecmaVersion: 2026`, and Rust edition 2024.
- **Modern APIs:** Prefer current standard-library features over hand-rolled helpers — `Promise.withResolvers`,
  `Uint8Array.fromBase64`, `Set`/`Map` methods, `AbortSignal.timeout`, `Object.hasOwn`, and `Array.prototype.toSorted`
  when supported by the MV3 baseline.
- **Naming:** camelCase for TS files/folders/vars/functions; UPPER_CASE for constants; snake_case for Rust files and identifiers.
- **Formatting:** Bun `fmt` owns TypeScript, TSX, JSON, JSONC, CSS, HTML, Markdown, and TOML formatting; `cargo fmt` owns Rust. Max 1 blank line between blocks. Explicit over clever.
- **Algorithmic integrity:** Choose edge-case-correct approaches over naive shortcuts.

---

## Reliability & Error Handling

- **Zero tolerance:** Never ignore, swallow, or bypass any bug, error, compiler warning, or diagnostic info under any circumstance.
- **Explicit handling:** Handle errors explicitly — no empty or comment-only catch blocks, no `.catch(() => false)`,
  no `void` on floating promises, and no unhandled promise rejections. Intentional retry paths must log the transient error with `console.warn`.
- **Side effects:** No side effects unless necessary and documented.
- **Validation:** Validate input rigorously and protect trust boundaries.

---

## Comments

- **File header:** Every authored file begins with a format-appropriate single-line header followed by an empty line: `//` for TS/TSX/RS/JSONC,
  `/* ... */` for CSS, `<!-- ... -->` after `<!doctype html>` for HTML, `#` for Markdown headings, and `#` for Husky hooks and dotfile configs.
  Strict JSON (`package.json`, `.vscode/extensions.json`) and XML/SVG assets cannot carry comments and are exempt.
- **Single-line only:** Only use single-line comments. Never use multi-line comment blocks (`/* ... */` in source or `<!-- ... -->` spanning lines).
  CSS headers use a single `/* ... */` line because CSS has no `//` syntax.
- **No multi-line splits:** Never break a comment statement across multiple consecutive lines of `//`. Keep each comment statement short and contained on a single line;
  rely on editor word wrap. Rust `///` doc-comment runs are allowed.
- **Density and length:** Every source and CSS file needs at least one comment in every 50-line block after the header, and no comment may exceed 200 characters.
- **Spacing:** Put one empty line before every standalone comment; trailing comments are exempt. Never leave more than 1 consecutive blank line.
- **Suppression:** Never use `eslint-disable`, `@ts-ignore`, `@ts-expect-error`, or `@ts-nocheck` without a written reason on the same line.
- **Placement:** Prefer standalone comments directly above the target code. Trailing comments on the same line are allowed when they are short and explain a specific value or expression.
- **Selectivity:** Comment non-obvious logic only - skip self-evident code.

---

## Tooling & Gates

- **Bun only:** All scripts, installs, tests, formatting, and checks run on Bun 1.5+. Never use `npm`, `npx`, `yarn`, or `pnpm` commands.
- **Commands:** `bun lint` runs every linter, code rule, Rust check, and format check with zero-warning tolerance and labeled terminal output;
  `bun lint:fix` fixes all supported files; `bun format` formats all files; `bun run check:all` runs lint, typecheck, and tests; `bun run build` builds the MV3 extension;
  `bun run check:rules` and `bun run check:rust` enforce source and Rust rules.
- **Commit gate:** `bun ./scripts/format.ts --staged` formats staged files; Husky then scans added lines for secrets and runs changed-file ESLint (including reverse dependencies),
  Stylelint, Markdownlint, code rules, Rust checks, format check, typecheck, and tests. Any error, warning, or info blocks the commit.
- **Push gate:** Husky runs the full codebase suite — `bun lint`, `bun check`, `bun test`, and `bun run build` — plus secret scans.
  `bun run check:rules` validates every git-tracked file; any diagnostic blocks the push.
- **Never bypass:** `--no-verify` is forbidden. Fix root causes; never silence or suppress diagnostics.
- **Root hygiene:** Keep root files minimal and standard; prefer centralized configs under `scripts/configs/` and scripts under `scripts/`.
- **Editor:** `.vscode/settings.json` pins workspace TypeScript 6 via `js/ts.tsdk.path`, treats `*.license` as plain text,
  hides generated folders and large model assets, enables ESLint/Stylelint fix-on-save, and configures strict `clippy` for Rust.
