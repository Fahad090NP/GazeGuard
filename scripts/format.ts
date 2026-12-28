// Centralized Bun formatter runner driven entirely by git-derived ignores.

import { ignoredGlobs, ROOT } from "./ignore.ts";

const ignoreArgs = ignoredGlobs().map(
  (pattern) => `--ignore-pattern=${pattern}`,
);
const proc = Bun.spawn(
  ["bun", "fmt", "--no-script", ...ignoreArgs, ...Bun.argv.slice(2)],
  { cwd: ROOT, stdio: ["inherit", "inherit", "inherit"] },
);
process.exit(await proc.exited);
