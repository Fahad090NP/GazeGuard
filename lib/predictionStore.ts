// Stage-bitmask prediction store with L1 LRU, persistent L1.5 dHash, and batched L2 IndexedDB.

import { evaluatePrediction } from "./classifier.ts";
import { INFERENCE_CACHE_LIMIT } from "./constants.ts";
import { LruCache } from "./lruCache.ts";
import type { GazeGuardSettings, RawPrediction } from "./types.ts";

// Bitmask recording which model stages ran for a cached prediction
export const STAGE_FACES = 1;
export const STAGE_HEAD_FEMALE = 2;
export const STAGE_HEAD_STRICT = 4;
export const STAGE_HEAD_MALE = 8;
export const STAGE_NSFW = 16;
export const STAGE_YOLO = 32;
export const STAGE_REGION_BOXES = 64;

export interface CachedPrediction {
  raw: RawPrediction;
  stagesRun: number;
}

const IDB_NAME = "gazeguard-cache-v2";
const IDB_STORE = "predictions";
const MODEL_VERSION = "mv4-v2";
const IDB_MAX_ENTRIES = 10_000;
const IDB_HYDRATE_LIMIT = 1500;
const IDB_TTL_MS = 10 * 24 * 60 * 60 * 1000;
const IDB_FLUSH_DELAY_MS = 500;
const DHASH_CACHE_LIMIT = 1000;
const DHASH_KEY_PREFIX = "dhash:";

interface StoredPredictionRecord {
  key: string;
  raw: RawPrediction;
  stagesRun: number;
  version: string;
  touchedAt: number;
  expiresAt: number;
}

export const predictionCache = new LruCache<string, CachedPrediction>(
  INFERENCE_CACHE_LIMIT,
);
export const dHashCache = new LruCache<string, CachedPrediction>(
  DHASH_CACHE_LIMIT,
);

const pendingIdbWrites = new Map<string, StoredPredictionRecord>();
let dbPromise: Promise<IDBDatabase | undefined> | undefined;
let openedDb: IDBDatabase | undefined;
let flushTimer: ReturnType<typeof setTimeout> | undefined;
let dHashCanvas: HTMLCanvasElement | undefined;
let dHashCtx: CanvasRenderingContext2D | undefined;

function computeHeadStageMask(settings: GazeGuardSettings): number {
  if (settings.blurFemaleFaces && !settings.blurMaleFaces) {
    return settings.strictness >= 0.75
      ? STAGE_HEAD_FEMALE | STAGE_HEAD_STRICT
      : STAGE_HEAD_FEMALE;
  }
  return settings.blurMaleFaces && !settings.blurFemaleFaces
    ? STAGE_HEAD_MALE
    : 0;
}

// Compute the exact stage bitmask required to satisfy the active settings without leaks
export function computeRequiredStages(settings: GazeGuardSettings): number {
  let mask = settings.blurNsfw ? STAGE_NSFW : 0;
  if (!settings.blurFemaleFaces && !settings.blurMaleFaces) return mask;

  mask |= STAGE_FACES | computeHeadStageMask(settings);
  if (settings.strictness >= 0.45 || settings.blurMode === "region") {
    mask |= STAGE_YOLO;
  }
  if (settings.blurMode === "region") mask |= STAGE_REGION_BOXES;
  return mask;
}

// Build an in-flight deduplication key scoped to the exact stages required by settings
export function buildFlightKey(
  key: string,
  settings: GazeGuardSettings,
): string {
  return `${key}:${String(computeRequiredStages(settings))}`;
}

// Reuse a cached prediction when required stages ran, drawings skipped YOLO, or full blur already fired
export function isCachedPredictionSufficient(
  entry: CachedPrediction,
  settings: GazeGuardSettings,
): boolean {
  let needed = computeRequiredStages(settings);
  const flatDrawingSatisfiesYolo =
    settings.blurMode === "full" &&
    entry.raw.faces.length === 0 &&
    entry.raw.nsfw.drawing >= 0.72 &&
    (entry.stagesRun & (STAGE_FACES | STAGE_NSFW)) ===
      (STAGE_FACES | STAGE_NSFW);
  if (flatDrawingSatisfiesYolo) {
    needed &= ~STAGE_YOLO;
  }
  if ((entry.stagesRun & needed) === needed) return true;
  if (settings.blurMode !== "full") return false;
  return evaluatePrediction(entry.raw, settings).shouldBlur;
}

function getDHashContext(): CanvasRenderingContext2D | undefined {
  if (typeof document === "undefined") return undefined;
  if (!dHashCanvas || !dHashCtx) {
    dHashCanvas = document.createElement("canvas");
    dHashCanvas.width = 9;
    dHashCanvas.height = 8;
    dHashCtx =
      dHashCanvas.getContext("2d", { willReadFrequently: true }) ?? undefined;
  }
  return dHashCtx;
}

function pixelLuma(rgba: Uint8ClampedArray, offset: number): number {
  return (
    (rgba[offset + 0] ?? 0) * 77 +
    (rgba[offset + 1] ?? 0) * 150 +
    (rgba[offset + 2] ?? 0) * 29
  );
}

// Compute a 64-bit horizontal-gradient perceptual dHash from 9x8 RGBA pixels + aspect bucket
export function computeDHashFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): string {
  let hi = 0;
  let lo = 0;

  for (let bit = 0; bit < 64; bit += 1) {
    const row = bit >> 3;
    const col = bit & 7;
    const leftOff = (row * 9 + col) * 4;
    if (pixelLuma(rgba, leftOff) <= pixelLuma(rgba, leftOff + 4)) continue;
    if (bit < 32) {
      hi = (hi | (1 << bit)) >>> 0;
    } else {
      lo = (lo | (1 << (bit - 32))) >>> 0;
    }
  }

  const aspectBucket = Math.round(
    (Math.max(1, width) / Math.max(1, height)) * 10,
  );
  return `${hi.toString(16).padStart(8, "0")}${lo.toString(16).padStart(8, "0")}:${String(aspectBucket)}`;
}

// Compute a fast <0.05ms perceptual hash on a neutral alpha-cleared canvas for rotated CDN URLs
export function computeBitmapDHash(bitmap: ImageBitmap): string | undefined {
  const ctx = getDHashContext();
  if (!ctx) return undefined;
  try {
    ctx.fillStyle = "#808080";
    ctx.fillRect(0, 0, 9, 8);
    ctx.drawImage(bitmap, 0, 0, 9, 8);
    const { data } = ctx.getImageData(0, 0, 9, 8);
    return computeDHashFromRgba(data, bitmap.width, bitmap.height);
  } catch (error: unknown) {
    console.warn("predictionStore: dHash draw failed", error);
    return undefined;
  }
}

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

// Open extension-origin IndexedDB lazily; returns undefined cleanly outside browser runtimes
async function openPredictionDb(): Promise<IDBDatabase | undefined> {
  if (typeof indexedDB === "undefined") return undefined;
  if (dbPromise) return dbPromise;

  const { promise, resolve } = Promise.withResolvers<{ db?: IDBDatabase }>();
  dbPromise = promise.then((entry) => entry.db);
  try {
    const req = indexedDB.open(IDB_NAME, 1);
    req.addEventListener("upgradeneeded", () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        const store = db.createObjectStore(IDB_STORE, { keyPath: "key" });
        store.createIndex("touchedAt", "touchedAt");
      }
    });
    req.addEventListener("success", () => {
      bindDbLifecycle(req.result);
      resolve({ db: req.result });
    });
    req.addEventListener("error", () => {
      dbPromise = undefined;
      resolve({});
    });
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB open failed", error);
    dbPromise = undefined;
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

// Flush buffered L2 IndexedDB writes immediately (used on timer and offscreen pagehide)
export async function flushPredictionStoreNow(): Promise<void> {
  if (flushTimer !== undefined) {
    clearTimeout(flushTimer);
    flushTimer = undefined;
  }
  if (pendingIdbWrites.size === 0) return;
  const batch = [...pendingIdbWrites.values()];
  pendingIdbWrites.clear();

  const db = openedDb ?? (await openPredictionDb());
  if (!db) return;
  try {
    const tx = db.transaction(IDB_STORE, "readwrite");
    const store = tx.objectStore(IDB_STORE);
    for (const record of batch) {
      store.put(record);
    }
    pruneOverflowIdb(store);
  } catch (error: unknown) {
    console.warn("predictionStore: indexedDB flush failed", error);
  }
}

function scheduleIdbFlush(): void {
  flushTimer ??= setTimeout(() => {
    flushTimer = undefined;
    flushPredictionStoreNow().catch((error: unknown) => {
      console.warn("predictionStore: scheduled flush failed", error);
    });
  }, IDB_FLUSH_DELAY_MS);
}

function queueIdbRecord(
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
}

// Store a prediction into L1 memory, persistent L1.5 dHash cache, and buffered L2 IndexedDB
export function storePrediction(
  key: string,
  entry: CachedPrediction,
  dHash?: string,
): void {
  predictionCache.set(key, entry);
  if (dHash) dHashCache.set(dHash, entry);

  if (typeof indexedDB === "undefined" || key.startsWith("canvas:")) return;
  const now = Date.now();
  if (!key.startsWith("blob:")) {
    queueIdbRecord(key, entry, now);
  }
  if (dHash) queueIdbRecord(`${DHASH_KEY_PREFIX}${dHash}`, entry, now);
  if (pendingIdbWrites.size > 0) scheduleIdbFlush();
}

function toFreshEntry(
  record: StoredPredictionRecord | undefined,
  now: number,
): CachedPrediction | undefined {
  if (record?.version !== MODEL_VERSION || record.expiresAt <= now) {
    return undefined;
  }
  return { raw: record.raw, stagesRun: record.stagesRun };
}

async function readIdbRecord(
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

// Read one L2 IndexedDB entry when L1 misses, promoting fresh hits back into L1
export async function lookupPersistentPrediction(
  key: string,
  settings: GazeGuardSettings,
): Promise<CachedPrediction | undefined> {
  const l1 = predictionCache.get(key);
  if (l1 !== undefined) {
    return isCachedPredictionSufficient(l1, settings) ? l1 : undefined;
  }

  const db = await openPredictionDb();
  if (!db) return undefined;

  const entry = toFreshEntry(await readIdbRecord(db, key), Date.now());
  if (!entry) return undefined;
  predictionCache.set(key, entry);
  return isCachedPredictionSufficient(entry, settings) ? entry : undefined;
}

// Check L1.5 memory and L2 IndexedDB for a perceptual dHash match across restarts
export async function lookupPersistentDHash(
  dHash: string,
  settings: GazeGuardSettings,
): Promise<CachedPrediction | undefined> {
  const mem = dHashCache.get(dHash);
  if (mem !== undefined) {
    return isCachedPredictionSufficient(mem, settings) ? mem : undefined;
  }

  const db = await openPredictionDb();
  if (!db) return undefined;

  const entry = toFreshEntry(
    await readIdbRecord(db, `${DHASH_KEY_PREFIX}${dHash}`),
    Date.now(),
  );
  if (!entry) return undefined;
  dHashCache.set(dHash, entry);
  return isCachedPredictionSufficient(entry, settings) ? entry : undefined;
}

// Read multiple missed keys in one shared readonly IndexedDB transaction
function readIdbBatch(
  db: IDBDatabase,
  keys: readonly string[],
): Promise<(StoredPredictionRecord | undefined)[]> {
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

function collectBatchL1Hits(
  keys: readonly string[],
  settings: GazeGuardSettings,
): { hits: Record<string, CachedPrediction>; misses: string[] } {
  const hits: Record<string, CachedPrediction> = {};
  const misses: string[] = [];
  for (const key of keys) {
    const l1 = predictionCache.get(key);
    if (l1 !== undefined) {
      if (isCachedPredictionSufficient(l1, settings)) {
        Reflect.set(hits, key, l1);
      }
      continue;
    }
    if (!key.startsWith("canvas:") && !key.startsWith("blob:")) {
      misses.push(key);
    }
  }
  return { hits, misses };
}

// Resolve a batch of cache keys from L1 + one L2 transaction without waking ONNX warmup
export async function lookupPersistentBatch(
  keys: readonly string[],
  settings: GazeGuardSettings,
): Promise<Record<string, CachedPrediction>> {
  const { hits, misses } = collectBatchL1Hits(keys, settings);
  if (misses.length === 0) return hits;

  const db = await openPredictionDb();
  if (!db) return hits;
  const now = Date.now();
  const records = await readIdbBatch(db, misses);
  for (const [idx, key] of misses.entries()) {
    const entry = toFreshEntry(records.at(idx), now);
    if (!entry) continue;
    predictionCache.set(key, entry);
    if (isCachedPredictionSufficient(entry, settings)) {
      Reflect.set(hits, key, entry);
    }
  }
  return hits;
}

// Pre-hydrate newest L2 URL and dHash entries into L1 on offscreen startup for instant reload hits
export async function hydratePredictionStore(): Promise<void> {
  const db = openedDb ?? (await openPredictionDb());
  if (!db) return;

  const { promise, resolve } = Promise.withResolvers<boolean>();
  try {
    const tx = db.transaction(IDB_STORE, "readonly");
    const cursorReq = tx
      .objectStore(IDB_STORE)
      .index("touchedAt")
      .openCursor(undefined, "prev");
    const now = Date.now();
    let loaded = 0;

    cursorReq.addEventListener("success", () => {
      const cursor = cursorReq.result;
      if (!cursor || loaded >= IDB_HYDRATE_LIMIT) {
        resolve(true);
        return;
      }
      const record = cursor.value as StoredPredictionRecord;
      const entry = toFreshEntry(record, now);
      if (entry) {
        if (record.key.startsWith(DHASH_KEY_PREFIX)) {
          const hash = record.key.slice(DHASH_KEY_PREFIX.length);
          if (!dHashCache.has(hash)) dHashCache.set(hash, entry);
        } else if (!predictionCache.has(record.key)) {
          predictionCache.set(record.key, entry);
        }
        loaded += 1;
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
}
