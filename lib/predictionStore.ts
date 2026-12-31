// Stage-bitmask prediction store with L1 LRU, persistent L1.5 dHash, and batched L2 IndexedDB.

import { evaluatePrediction } from "./classifier.ts";
import { DEFAULT_SETTINGS, INFERENCE_CACHE_LIMIT } from "./constants.ts";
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
const IDB_VERSION = 2;
const MODEL_VERSION = "wb34-mv4-v3";
const IDB_MAX_ENTRIES = 10_000;
const IDB_HYDRATE_LIMIT = 1500;
const IDB_TTL_MS = 10 * 24 * 60 * 60 * 1000;
const IDB_FLUSH_DELAY_MS = 500;
const IDB_PRUNE_INTERVAL = 50;
const IDB_MAX_OPEN_FAILURES = 3;
const DHASH_CACHE_LIMIT = 1000;
const VIDEO_DHASH_CACHE_LIMIT = 128;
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
const videoDHashCache = new LruCache<string, CachedPrediction>(
  VIDEO_DHASH_CACHE_LIMIT,
);

const pendingIdbWrites = new Map<string, StoredPredictionRecord>();
let dbPromise: Promise<IDBDatabase | undefined> | undefined;
let openedDb: IDBDatabase | undefined;
let flushTimer: ReturnType<typeof setTimeout> | undefined;
let dHashCanvas: HTMLCanvasElement | undefined;
let dHashCtx: CanvasRenderingContext2D | undefined;
let writesSincePrune = 0;
let idbOpenFailures = 0;
let idbDisabled = false;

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
  // Strictness changes which stages run, so flights with different strictness never dedupe
  const strictnessBucket = Math.round(settings.strictness * 20);
  return `${key}:${String(computeRequiredStages(settings))}:${String(strictnessBucket)}`;
}

// Reuse a cached prediction when required stages ran or full blur already fired
export function isCachedPredictionSufficient(
  entry: CachedPrediction,
  settings: GazeGuardSettings,
): boolean {
  const needed = computeRequiredStages(settings);
  if ((entry.stagesRun & needed) === needed) return true;
  if (settings.blurMode !== "full") return false;
  return evaluatePrediction(entry.raw, settings).shouldBlur;
}

const FACE_STAGE_MASK =
  STAGE_FACES |
  STAGE_HEAD_FEMALE |
  STAGE_HEAD_STRICT |
  STAGE_HEAD_MALE |
  STAGE_YOLO |
  STAGE_REGION_BOXES;

function mergeWithNsfwComplement(
  base: CachedPrediction,
  other: CachedPrediction,
): CachedPrediction {
  const missingNsfw =
    (base.stagesRun & STAGE_NSFW) === 0 && (other.stagesRun & STAGE_NSFW) !== 0;
  if (!missingNsfw) return base;
  return {
    raw: { nsfw: other.raw.nsfw, faces: base.raw.faces },
    stagesRun: base.stagesRun | STAGE_NSFW,
  };
}

// Merge only compatible superset bitmasks so face/head/region bits never lie about what ran
export function mergeCachedPrediction(
  existing: CachedPrediction | undefined,
  incoming: CachedPrediction,
): CachedPrediction {
  if (!existing) return incoming;
  const combinedStages = existing.stagesRun | incoming.stagesRun;
  if (combinedStages === incoming.stagesRun) return incoming;
  if (combinedStages === existing.stagesRun) return existing;

  const existFaceMask = existing.stagesRun & FACE_STAGE_MASK;
  const incFaceMask = incoming.stagesRun & FACE_STAGE_MASK;
  const incSupersets = (incFaceMask & existFaceMask) === existFaceMask;
  const existSupersets = (existFaceMask & incFaceMask) === incFaceMask;
  if (!incSupersets && !existSupersets) {
    // Prefer the protective verdict over an arbitrary bitmask magnitude
    const incBlur = evaluatePrediction(
      incoming.raw,
      DEFAULT_SETTINGS,
    ).shouldBlur;
    const existBlur = evaluatePrediction(
      existing.raw,
      DEFAULT_SETTINGS,
    ).shouldBlur;
    if (incBlur !== existBlur) return incBlur ? incoming : existing;
    return popcount32(incoming.stagesRun) >= popcount32(existing.stagesRun)
      ? incoming
      : existing;
  }
  return incSupersets
    ? mergeWithNsfwComplement(incoming, existing)
    : mergeWithNsfwComplement(existing, incoming);
}

function popcount32(value: number): number {
  let x = Math.trunc(value);
  x -= (x >>> 1) & 0x55_55_55_55;
  x = (x & 0x33_33_33_33) + ((x >>> 2) & 0x33_33_33_33);
  x = (x + (x >>> 4)) & 0x0f_0f_0f_0f;
  return Math.imul(x, 0x01_01_01_01) >>> 24;
}

interface ParsedDHash {
  hi: number;
  lo: number;
  aspect: number;
}

const parsedDHashCache = new LruCache<string, ParsedDHash>(DHASH_CACHE_LIMIT); // Bounded dHash parse cache

function parseDHash(hash: string): ParsedDHash | undefined {
  const cached = parsedDHashCache.get(hash);
  if (cached) return cached;
  if (hash.length < 18) return undefined;
  const aspect = Number.parseInt(hash.slice(17), 10);
  if (!Number.isFinite(aspect)) return undefined;
  const parsed: ParsedDHash = {
    hi: Number.parseInt(hash.slice(0, 8), 16) >>> 0,
    lo: Number.parseInt(hash.slice(8, 16), 16) >>> 0,
    aspect,
  };
  parsedDHashCache.set(hash, parsed);
  return parsed;
}

function parsedDHashDistance(a: ParsedDHash, b: ParsedDHash): number {
  return Math.abs(a.aspect - b.aspect) > 1
    ? Infinity
    : popcount32((a.hi ^ b.hi) >>> 0) + popcount32((a.lo ^ b.lo) >>> 0);
}

// Compute Hamming distance between two 64-bit dHashes, returning Infinity when aspect buckets drift
export function dHashHammingDistance(a: string, b: string): number {
  const pa = parseDHash(a);
  const pb = parseDHash(b);
  return pa && pb ? parsedDHashDistance(pa, pb) : Infinity;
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

function recordIdbOpenFailure(): void {
  idbOpenFailures += 1;
  if (idbOpenFailures >= IDB_MAX_OPEN_FAILURES) {
    idbDisabled = true;
    pendingIdbWrites.clear();
  }
  dbPromise = undefined;
}

// Open extension-origin IndexedDB lazily; clear stale v1 records on schema upgrade to v2
async function openPredictionDb(): Promise<IDBDatabase | undefined> {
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
    req.addEventListener("blocked", () => {
      // Transient while another tab finishes closing its old DB version; keep the open pending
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
    if (pendingIdbWrites.has(record.key)) {
      continue;
    }

    pendingIdbWrites.set(record.key, record);
    added = true;
  }
  if (added) scheduleIdbFlush();
}

let idbFlushQueue: Promise<void> = Promise.resolve();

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
    for (const record of batch) {
      store.put(record);
    }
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

// Store a prediction into L1 memory, persistent L1.5 dHash cache, and buffered L2 IndexedDB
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

function isProtectiveForDHash(entry: CachedPrediction): boolean {
  const nsfwMass =
    entry.raw.nsfw.porn + entry.raw.nsfw.hentai + entry.raw.nsfw.sexy;
  return entry.raw.faces.length > 0 || nsfwMass >= 0.15;
}

function resolveProtectiveHash(
  dHash: string | undefined,
  merged: CachedPrediction,
): CachedPrediction | undefined {
  if (!dHash) return undefined;
  const candidate = mergeCachedPrediction(dHashCache.get(dHash), merged);
  if (!isProtectiveForDHash(candidate)) return undefined;
  dHashCache.set(dHash, candidate);
  return candidate;
}

// Store a prediction into L1 memory, protective L1.5 dHash cache, and buffered L2 IndexedDB
export function storePrediction(
  key: string,
  entry: CachedPrediction,
  dHash?: string,
): void {
  const merged = mergeCachedPrediction(predictionCache.get(key), entry);
  predictionCache.set(key, merged);
  if (
    idbDisabled ||
    typeof indexedDB === "undefined" ||
    key.startsWith("canvas:")
  ) {
    resolveProtectiveHash(dHash, merged);
    return;
  }
  const protectiveHash = resolveProtectiveHash(dHash, merged);
  const now = Date.now();
  if (!key.startsWith("blob:")) queueIdbRecord(key, merged, now);
  if (dHash && protectiveHash)
    queueIdbRecord(`${DHASH_KEY_PREFIX}${dHash}`, protectiveHash, now);
  if (pendingIdbWrites.size > 0) scheduleIdbFlush();
}

// Store ephemeral video frame predictions in RAM only so IDB stays clean
export function storeVideoDHash(dHash: string, entry: CachedPrediction): void {
  const merged = mergeCachedPrediction(videoDHashCache.get(dHash), entry);
  videoDHashCache.set(dHash, merged);
}

export function lookupVideoDHash(
  dHash: string,
  settings: GazeGuardSettings,
): CachedPrediction | undefined {
  const entry = videoDHashCache.get(dHash);
  return entry && isCachedPredictionSufficient(entry, settings)
    ? entry
    : undefined;
}

// Parse IDB records safely and drop expired or stale model-version entries
function toFreshEntry(
  record: StoredPredictionRecord | undefined,
  now: number,
): CachedPrediction | undefined {
  return record?.version !== MODEL_VERSION || record.expiresAt <= now
    ? undefined
    : { raw: record.raw, stagesRun: record.stagesRun };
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
  if (l1 !== undefined && isCachedPredictionSufficient(l1, settings)) {
    return l1;
  }
  if (key.startsWith("canvas:") || key.startsWith("blob:")) return undefined;

  const db = await openPredictionDb();
  if (!db) return undefined;

  const entry = toFreshEntry(await readIdbRecord(db, key), Date.now());
  if (!entry || !isCachedPredictionSufficient(entry, settings))
    return undefined;
  predictionCache.set(key, entry);
  return entry;
}

const DHASH_MAX_HAMMING = 3;

export interface DHashLookupResult {
  entry: CachedPrediction;
  exact: boolean;
}

// Find the closest protective (shouldBlur) near match without letting clean hits shadow blurs
function findNearProtectiveDHash(
  dHash: string,
  settings: GazeGuardSettings,
): CachedPrediction | undefined {
  const target = parseDHash(dHash);
  if (!target) return undefined;
  let bestEntry: CachedPrediction | undefined;
  let bestDist = DHASH_MAX_HAMMING + 1;
  for (const [storedHash, entry] of dHashCache.entries()) {
    const parsed = parseDHash(storedHash);
    if (!parsed) continue;
    const dist = parsedDHashDistance(target, parsed);
    if (!(
      dist < bestDist &&
      isCachedPredictionSufficient(entry, settings) &&
      evaluatePrediction(entry.raw, settings).shouldBlur
    )) {
      continue;
    }

    bestDist = dist;
    bestEntry = entry;
    if (dist === 1) break;
  }
  return bestEntry;
}

// Check exact L1.5/L2 dHash first; only fall back to protective Hamming<=3 matches without re-keying
export async function lookupPersistentDHashDetailed(
  dHash: string,
  settings: GazeGuardSettings,
): Promise<DHashLookupResult | undefined> {
  const hits = await lookupPersistentDHashBatch([dHash], settings);
  return hits.get(dHash);
}

async function loadDHashMissesFromIdb(
  dbMisses: readonly string[],
  settings: GazeGuardSettings,
  results: Map<string, DHashLookupResult>,
): Promise<void> {
  if (dbMisses.length === 0) return;
  const db = await openPredictionDb();
  if (!db) return;
  const records = await readIdbBatch(
    db,
    dbMisses.map((h) => `${DHASH_KEY_PREFIX}${h}`),
  );
  const now = Date.now();
  for (const [idx, dHash] of dbMisses.entries()) {
    const entry = toFreshEntry(records.at(idx), now);
    if (!entry) continue;
    dHashCache.set(dHash, entry);
    if (isCachedPredictionSufficient(entry, settings))
      results.set(dHash, { entry, exact: true });
  }
}

// Resolve multiple dHash misses in one shared readonly IndexedDB transaction
export async function lookupPersistentDHashBatch(
  dHashes: readonly string[],
  settings: GazeGuardSettings,
): Promise<Map<string, DHashLookupResult>> {
  const results = new Map<string, DHashLookupResult>();
  const dbMisses: string[] = [];
  for (const dHash of dHashes) {
    const mem = dHashCache.get(dHash);
    if (mem === undefined) {
      dbMisses.push(dHash);
      continue;
    }
    if (isCachedPredictionSufficient(mem, settings))
      results.set(dHash, { entry: mem, exact: true });
  }
  await loadDHashMissesFromIdb(dbMisses, settings, results);
  for (const dHash of dbMisses) {
    if (results.has(dHash)) continue;
    const near = findNearProtectiveDHash(dHash, settings);
    if (near) results.set(dHash, { entry: near, exact: false });
  }
  return results;
}

// Resolve batch L1/L2 cache reads using a single shared readonly transaction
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
    if (l1 !== undefined && isCachedPredictionSufficient(l1, settings)) {
      Reflect.set(hits, key, l1);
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

// Pre-hydrate newest L2 entries oldest-first so LruCache keeps the most recent hits hottest
export async function hydratePredictionStore(): Promise<void> {
  const db = openedDb ?? (await openPredictionDb());
  if (!db) return;

  const collected: { key: string; entry: CachedPrediction }[] = [];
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
