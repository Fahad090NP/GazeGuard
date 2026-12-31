// Batched L2 IndexedDB persistence, expiry cleanup, and cache hydration for predictions.

import type { LruCache } from "./lruCache.ts";
import type { CachedPrediction } from "./predictionStore.ts";
import type { RawPrediction } from "./types.ts";

export const MODEL_VERSION = "wb34-mv4-v3";
export const IDB_TTL_MS = 10 * 24 * 60 * 60 * 1000;
export const DHASH_KEY_PREFIX = "dhash:";

const IDB_NAME = "gazeguard-cache-v2";
const IDB_STORE = "predictions";
const IDB_VERSION = 2;
const IDB_MAX_ENTRIES = 10_000;
const IDB_HYDRATE_LIMIT = 1500;
const DHASH_CACHE_LIMIT = 1000;
const IDB_FLUSH_DELAY_MS = 500;
const IDB_PRUNE_INTERVAL = 50;
const IDB_MAX_OPEN_FAILURES = 3;

export interface StoredPredictionRecord {
  key: string;
  raw: RawPrediction;
  stagesRun: number;
  version: string;
  touchedAt: number;
  expiresAt: number;
}

const pendingIdbWrites = new Map<string, StoredPredictionRecord>();
let dbPromise: Promise<IDBDatabase | undefined> | undefined;
let openedDb: IDBDatabase | undefined;
let flushTimer: ReturnType<typeof setTimeout> | undefined;
let writesSincePrune = 0;
let idbOpenFailures = 0;
let idbDisabled = false;
let idbFlushQueue: Promise<void> = Promise.resolve();

// Clear cached DB handles if the browser closes or upgrades IndexedDB (e.g. Clear Site Data)
function bindDbLifecycle(db: IDBDatabase): void {
  openedDb = db;
  const reset = (): void => {
    if (openedDb !== db) return;
    openedDb = undefined;
    dbPromise = undefined;
  };
  db.addEventListener("close", reset);
  db.addEventListener("versionchange", () => {
    db.close();
    reset();
  });
}

function recordIdbOpenFailure(): void {
  idbOpenFailures += 1;
  if (idbOpenFailures >= IDB_MAX_OPEN_FAILURES) {
    idbDisabled = true;
    pendingIdbWrites.clear();
  }
  dbPromise = undefined;
}

// Open extension-origin IndexedDB lazily; clear stale v1 records on schema upgrade to v2
export async function openPredictionDb(): Promise<IDBDatabase | undefined> {
  if (idbDisabled || typeof indexedDB === "undefined") return undefined;
  if (dbPromise) return dbPromise;

  const { promise, resolve } = Promise.withResolvers<{ db?: IDBDatabase }>();
  dbPromise = promise.then((entry) => entry.db);
  try {
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.addEventListener("upgradeneeded", (event) => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        const store = db.createObjectStore(IDB_STORE, { keyPath: "key" });
        store.createIndex("touchedAt", "touchedAt");
        return;
      }
      if (event.oldVersion < IDB_VERSION && req.transaction) {
        req.transaction.objectStore(IDB_STORE).clear();
      }
    });
    req.addEventListener("success", () => {
      idbOpenFailures = 0;
      bindDbLifecycle(req.result);
      resolve({ db: req.result });
    });
    req.addEventListener("error", () => {
      recordIdbOpenFailure();
      resolve({});
    });

    // Transient while another tab finishes closing its old DB version; keep the open pending

    req.addEventListener("blocked", () => {
      console.warn("predictionStore: indexedDB open blocked by another tab");
    });
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB open failed", error);
    recordIdbOpenFailure();
    resolve({});
  }
  return dbPromise;
}

// Evict the oldest 20% of IndexedDB records once the store exceeds IDB_MAX_ENTRIES
function pruneOverflowIdb(store: IDBObjectStore): void {
  const countReq = store.count();
  countReq.addEventListener("success", () => {
    if (countReq.result <= IDB_MAX_ENTRIES) return;
    const toDelete = Math.ceil(IDB_MAX_ENTRIES * 0.2);
    let removed = 0;
    const cursorReq = store.index("touchedAt").openCursor();
    cursorReq.addEventListener("success", () => {
      const cursor = cursorReq.result;
      if (!cursor || removed >= toDelete) return;
      cursor.delete();
      removed += 1;
      cursor.continue();
    });
  });
}

// Re-queue failed IndexedDB records within bounded memory and reschedule flush
function requeueFailedWrites(batch: readonly StoredPredictionRecord[]): void {
  if (pendingIdbWrites.size > 512) {
    console.warn("predictionStore: dropping overflow IDB requeue batch");
    return;
  }
  let added = false;
  for (const record of batch) {
    if (pendingIdbWrites.has(record.key)) continue;
    pendingIdbWrites.set(record.key, record);
    added = true;
  }
  if (added) scheduleIdbFlush();
}

// Drain buffered records into IndexedDB and prune overflow periodically
async function runSingleIdbFlush(): Promise<void> {
  if (pendingIdbWrites.size === 0) return;
  const batch = pendingIdbWrites.values().toArray();
  pendingIdbWrites.clear();

  const db = openedDb ?? (await openPredictionDb());
  if (!db) {
    if (!idbDisabled) requeueFailedWrites(batch);
    return;
  }
  const done = Promise.withResolvers<boolean>();
  try {
    const tx = db.transaction(IDB_STORE, "readwrite");
    const store = tx.objectStore(IDB_STORE);
    tx.addEventListener("complete", () => {
      done.resolve(true);
    });
    tx.addEventListener("abort", () => {
      console.warn("predictionStore: indexedDB flush aborted");
      requeueFailedWrites(batch);
      done.resolve(false);
    });
    tx.addEventListener("error", () => {
      console.warn("predictionStore: indexedDB flush transaction failed");
      requeueFailedWrites(batch);
      done.resolve(false);
    });
    for (const record of batch) store.put(record);
    writesSincePrune += batch.length;
    if (writesSincePrune >= IDB_PRUNE_INTERVAL) {
      writesSincePrune = 0;
      pruneOverflowIdb(store);
    }
    await done.promise;
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB flush failed", error);
    requeueFailedWrites(batch);
  }
}

// Serialize buffered L2 IndexedDB flushes so older suspended batches never overwrite newer records
export function flushPredictionStoreNow(): Promise<void> {
  if (flushTimer !== undefined) {
    clearTimeout(flushTimer);
    flushTimer = undefined;
  }
  idbFlushQueue = idbFlushQueue.then(runSingleIdbFlush);
  return idbFlushQueue;
}

function scheduleIdbFlush(): void {
  flushTimer ??= setTimeout(() => {
    flushTimer = undefined;
    flushPredictionStoreNow().catch((error: unknown) => {
      console.warn("predictionStore: scheduled flush failed", error);
    });
  }, IDB_FLUSH_DELAY_MS);
}

export function isIdbDisabled(): boolean {
  return idbDisabled;
}

export function queueIdbRecord(
  key: string,
  entry: CachedPrediction,
  now: number,
): void {
  pendingIdbWrites.set(key, {
    key,
    raw: entry.raw,
    stagesRun: entry.stagesRun,
    version: MODEL_VERSION,
    touchedAt: now,
    expiresAt: now + IDB_TTL_MS,
  });
  if (pendingIdbWrites.size > 0) scheduleIdbFlush();
}

// Parse IDB records safely and drop expired or stale model-version entries
export function toFreshEntry(
  record: StoredPredictionRecord | undefined,
  now: number,
): CachedPrediction | undefined {
  return record?.version !== MODEL_VERSION || record.expiresAt <= now
    ? undefined
    : { raw: record.raw, stagesRun: record.stagesRun };
}

export async function readIdbRecord(
  db: IDBDatabase,
  key: string,
): Promise<StoredPredictionRecord | undefined> {
  const { promise, resolve } = Promise.withResolvers<{
    record?: StoredPredictionRecord;
  }>();
  try {
    const tx = db.transaction(IDB_STORE, "readonly");
    const req = tx.objectStore(IDB_STORE).get(key);
    req.addEventListener("success", () => {
      const record = req.result as StoredPredictionRecord | undefined;
      resolve(record ? { record } : {});
    });
    req.addEventListener("error", () => {
      resolve({});
    });
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB read failed", error);
    resolve({});
  }
  const result = await promise;
  return result.record;
}

// Resolve batch L1/L2 cache reads using a single shared readonly transaction
export function readIdbBatch(
  db: IDBDatabase,
  keys: readonly string[],
): Promise<(StoredPredictionRecord | undefined)[]> {
  if (keys.length === 0) return Promise.resolve([]);
  const { promise, resolve } =
    Promise.withResolvers<(StoredPredictionRecord | undefined)[]>();
  const records = Array.from<StoredPredictionRecord | undefined>({
    length: keys.length,
  });
  let remaining = keys.length;
  try {
    const store = db.transaction(IDB_STORE, "readonly").objectStore(IDB_STORE);
    for (const [idx, key] of keys.entries()) {
      const req = store.get(key);
      req.addEventListener("success", () => {
        records.splice(
          idx,
          1,
          req.result as StoredPredictionRecord | undefined,
        );
        remaining -= 1;
        if (remaining === 0) resolve(records);
      });
      req.addEventListener("error", () => {
        remaining -= 1;
        if (remaining === 0) resolve(records);
      });
    }
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB batch read failed", error);
    resolve(records);
  }
  return promise;
}

// Remove expired or stale-version records discovered during reads
export async function deleteIdbKeys(
  db: IDBDatabase,
  keys: readonly string[],
): Promise<void> {
  if (keys.length === 0) return;
  const done = Promise.withResolvers<undefined>();
  try {
    const tx = db.transaction(IDB_STORE, "readwrite");
    const store = tx.objectStore(IDB_STORE);
    for (const key of keys) store.delete(key);
    tx.addEventListener("complete", () => {
      done.resolve(undefined);
    });
    tx.addEventListener("abort", () => {
      console.warn("predictionStore: indexedDB expiry cleanup aborted");
      done.resolve(undefined);
    });
    tx.addEventListener("error", () => {
      console.warn("predictionStore: indexedDB expiry cleanup failed");
      done.resolve(undefined);
    });
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB expiry cleanup failed", error);
    return;
  }
  await done.promise;
}

// Pre-hydrate newest L2 entries oldest-first so LruCache keeps the most recent hits hottest
export async function hydrateFromIdb(
  predictionCache: LruCache<string, CachedPrediction>,
  dHashCache: LruCache<string, CachedPrediction>,
): Promise<void> {
  const db = openedDb ?? (await openPredictionDb());
  if (!db) return;

  const collected: { key: string; entry: CachedPrediction }[] = [];
  const staleKeys: string[] = [];
  const { promise, resolve } = Promise.withResolvers<boolean>();
  try {
    const tx = db.transaction(IDB_STORE, "readonly");
    const cursorReq = tx
      .objectStore(IDB_STORE)
      .index("touchedAt")
      .openCursor(undefined, "prev");
    const now = Date.now();
    let urlLoaded = 0;
    let hashLoaded = 0;

    cursorReq.addEventListener("success", () => {
      const cursor = cursorReq.result;
      if (
        !cursor ||
        (urlLoaded >= IDB_HYDRATE_LIMIT && hashLoaded >= DHASH_CACHE_LIMIT)
      ) {
        resolve(true);
        return;
      }
      const record = cursor.value as StoredPredictionRecord;
      const entry = toFreshEntry(record, now);
      if (entry) {
        const isHash = record.key.startsWith(DHASH_KEY_PREFIX);
        if (isHash && hashLoaded < DHASH_CACHE_LIMIT) {
          collected.push({ key: record.key, entry });
          hashLoaded += 1;
        } else if (!isHash && urlLoaded < IDB_HYDRATE_LIMIT) {
          collected.push({ key: record.key, entry });
          urlLoaded += 1;
        }
      } else {
        staleKeys.push(record.key);
      }
      cursor.continue();
    });
    cursorReq.addEventListener("error", () => {
      resolve(true);
    });
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB hydrate failed", error);
    resolve(true);
  }
  await promise;
  await deleteIdbKeys(db, staleKeys);

  // Insert in reverse order (oldest -> newest) so newest records sit at the MRU end
  for (let i = collected.length - 1; i >= 0; i -= 1) {
    const item = collected.at(i);
    if (!item) continue;
    if (item.key.startsWith(DHASH_KEY_PREFIX)) {
      const hash = item.key.slice(DHASH_KEY_PREFIX.length);
      if (!dHashCache.has(hash)) dHashCache.set(hash, item.entry);
    } else if (!predictionCache.has(item.key)) {
      predictionCache.set(item.key, item.entry);
    }
  }
}
