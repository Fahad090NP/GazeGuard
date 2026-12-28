// Centralized Bun formatter runner that honors vendored and git ignores.

import { ROOT, VENDORED_IGNORES } from "./ignore.ts";

const ignoreArgs = VENDORED_IGNORES.map(
  (pattern) => `--ignore-pattern=${pattern}`,
);
const proc = Bun.spawn(
  ["bun", "fmt", "--no-script", ...ignoreArgs, ...Bun.argv.slice(2)],
  { cwd: ROOT, stdio: ["inherit", "inherit", "inherit"] },
);
process.exit(await proc.exited);
