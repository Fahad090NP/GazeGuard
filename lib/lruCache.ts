// Bounded O(1) LRU cache for storing raw ML predictions by media key.

export class LruCache<K, V> {
  private readonly maxEntries: number;
  private readonly store = new Map<K, V>();

  public constructor(maxEntries: number) {
    const capacity = Math.floor(maxEntries);
    this.maxEntries = Number.isFinite(capacity) ? Math.max(1, capacity) : 1;
  }

  public get size(): number {
    return this.store.size;
  }

  public has(key: K): boolean {
    return this.store.has(key);
  }

  public entries(): MapIterator<[K, V]> {
    return this.store.entries();
  }

  // Promote accessed entry to most-recently-used position
  public get(key: K): V | undefined {
    if (!this.store.has(key)) return undefined;
    const value = this.store.get(key) as V;
    this.store.delete(key);
    this.store.set(key, value);
    return value;
  }

  public set(key: K, value: V): void {
    if (this.store.has(key)) {
      this.store.delete(key);
    } else if (this.store.size >= this.maxEntries) {
      const oldestKey = this.store.keys().next().value;
      if (oldestKey !== undefined) {
        this.store.delete(oldestKey);
      }
    }
    this.store.set(key, value);
  }

  public delete(key: K): boolean {
    return this.store.delete(key);
  }

  public clear(): void {
    this.store.clear();
  }
}

// Least-recently-used cache keeps hot predictions resident within a fixed entry budget
