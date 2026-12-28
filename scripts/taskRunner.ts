// Shared parallel task runner with buffered, labeled terminal output.

export interface TaskSpec {
  label: string;
  args: string[];
}

interface TaskResult {
  label: string;
  status: number;
  output: string;
  secs: string;
}

// Run Bun subprocesses in parallel without interleaving their output
async function runOne(spec: TaskSpec, cwd: string): Promise<TaskResult> {
  const start = performance.now();
  const proc = Bun.spawn(["bun", ...spec.args], {
    cwd,
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, status] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  return {
    label: spec.label,
    status,
    output: `${stdout}${stderr}`.trimEnd(),
    secs: ((performance.now() - start) / 1000).toFixed(2),
  };
}

// Print a compact pass/fail report and return true only when every task succeeds
export async function runTasks(
  specs: readonly TaskSpec[],
  cwd: string,
  sequential = false,
): Promise<boolean> {
  const start = performance.now();
  const results: TaskResult[] = [];
  if (sequential) {
    for (const spec of specs) {
      results.push(await runOne(spec, cwd));
    }
  } else {
    results.push(
      ...(await Promise.all(specs.map((spec) => runOne(spec, cwd)))),
    );
  }
  const failed = results.filter((result) => result.status !== 0);

  for (const result of results) {
    const mark = result.status === 0 ? "✓" : "✖";
    console.warn(`  ${mark} ${result.label} (${result.secs}s)`);
    if (result.status !== 0 && result.output) {
      console.warn(`${result.output}\n`);
    }
  }

  // Surface every diagnostic on failure instead of hiding it behind a summary
  const total = ((performance.now() - start) / 1000).toFixed(2);
  if (failed.length > 0) {
    console.error(
      `\n${String(failed.length)}/${String(results.length)} check(s) failed in ${total}s.`,
    );
    return false;
  }
  console.warn(`\nAll ${String(results.length)} check(s) passed in ${total}s.`);
  return true;
}
