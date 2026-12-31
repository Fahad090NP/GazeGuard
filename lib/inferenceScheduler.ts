// Three-tier priority inference scheduler with latest-frame-wins video coalescing.

export type InferencePriority = 0 | 1 | 2;

export const PRIORITY_VIDEO: InferencePriority = 0;
export const PRIORITY_VIEWPORT: InferencePriority = 1;
export const PRIORITY_PREFETCH: InferencePriority = 2;

interface ScheduledTask<T> {
  priority: InferencePriority;
  coalesceKey: string | undefined;
  run: () => Promise<T>;
  resolve: (value: T) => void;
  reject: (error: unknown) => void;
  onDropped: (() => void) | undefined;
}

const pendingQueue: ScheduledTask<unknown>[] = [];
let activeTask: ScheduledTask<unknown> | undefined;
let running = false;
let consecutiveVideoRuns = 0;
const MAX_CONSECUTIVE_VIDEO_RUNS = 2;
let pumpChannel: MessageChannel | undefined;

function scheduleNextPump(): void {
  if (typeof MessageChannel === "undefined") {
    setTimeout(pumpScheduler, 0);
    return;
  }
  if (!pumpChannel) {
    pumpChannel = new MessageChannel();
    pumpChannel.port1.addEventListener("message", () => {
      pumpScheduler();
    });
    pumpChannel.port1.start();
  }
  pumpChannel.port2.postMessage(undefined);
}

// Evict older queued and running tasks sharing the same coalesceKey so live video runs newest frame
function dropStaleCoalesced(coalesceKey: string): void {
  const stale = activeTask;
  if (stale?.coalesceKey === coalesceKey) {
    activeTask = undefined;
    stale.onDropped?.();
    stale.reject(new Error("Superseded by newer video frame"));
  }
  for (let i = pendingQueue.length - 1; i >= 0; i -= 1) {
    const existing = pendingQueue.at(i);
    if (existing?.coalesceKey !== coalesceKey) continue;
    pendingQueue.splice(i, 1);
    existing.onDropped?.();
    existing.reject(new Error("Superseded by newer video frame"));
  }
}

function pickBestQueueIndices(): {
  bestIdx: number;
  bestPrio: InferencePriority;
  firstViewportIdx: number;
} {
  let bestIdx = 0;
  let bestPrio = pendingQueue.at(0)?.priority ?? PRIORITY_PREFETCH;
  let firstViewportIdx = bestPrio === PRIORITY_VIEWPORT ? 0 : -1;

  for (let i = 1; i < pendingQueue.length; i += 1) {
    const prio = pendingQueue.at(i)?.priority ?? PRIORITY_PREFETCH;
    if (firstViewportIdx === -1 && prio === PRIORITY_VIEWPORT) {
      firstViewportIdx = i;
    }
    if (prio >= bestPrio) {
      continue;
    }
    bestPrio = prio;
    bestIdx = i;
  }
  return { bestIdx, bestPrio, firstViewportIdx };
}

function dequeueHighestPriority(): ScheduledTask<unknown> | undefined {
  if (pendingQueue.length === 0) return undefined;
  const { bestIdx, bestPrio, firstViewportIdx } = pickBestQueueIndices();

  // Yield every 3rd slot to waiting viewport images so live video never starves thumbnails
  if (
    bestPrio === PRIORITY_VIDEO &&
    firstViewportIdx !== -1 &&
    consecutiveVideoRuns >= MAX_CONSECUTIVE_VIDEO_RUNS
  ) {
    consecutiveVideoRuns = 0;
    return pendingQueue.splice(firstViewportIdx, 1).at(0);
  }
  consecutiveVideoRuns =
    bestPrio === PRIORITY_VIDEO ? consecutiveVideoRuns + 1 : 0;
  return pendingQueue.splice(bestIdx, 1).at(0);
}

// Drain tasks strictly one at a time in priority order while isolating errors across callers
function pumpScheduler(): void {
  if (running) return;
  const next = dequeueHighestPriority();
  if (!next) return;

  running = true;
  activeTask = next;
  const outcome = Promise.try(next.run);
  outcome
    .then((value) => {
      next.resolve(value);
    })
    .catch((error: unknown) => {
      next.reject(error);
    })
    .finally(() => {
      if (activeTask === next) activeTask = undefined;
      running = false;

      // Yield via MessageChannel so popup IPC stays responsive without 4ms timer clamping
      scheduleNextPump();
    });
}

export interface ScheduleOptions {
  priority?: InferencePriority;
  coalesceKey?: string;
  onDropped?: () => void;
}

// Enqueue serialized GPU/WASM work so live video and viewport batches preempt background prefetch
export function scheduleInference<T>(
  task: () => Promise<T>,
  options: ScheduleOptions = {},
): Promise<T> {
  const priority = options.priority ?? PRIORITY_VIEWPORT;
  if (options.coalesceKey) {
    dropStaleCoalesced(options.coalesceKey);
  }

  const deferred = Promise.withResolvers<T>();
  pendingQueue.push({
    priority,
    coalesceKey: options.coalesceKey,
    run: task,
    resolve: deferred.resolve as (value: unknown) => void,
    reject: deferred.reject,
    onDropped: options.onDropped,
  });
  pumpScheduler();
  return deferred.promise;
}
