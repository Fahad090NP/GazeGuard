// High-resolution overlapping tile person detection and box fusion for live video frames.

import {
  MAX_VIDEO_DETECTION_TILES,
  VIDEO_TILE_MIN_ASPECT,
} from "./constants.ts";
import { boxIou } from "./math.ts";
import {
  detectPersonsYolo,
  type PersonDetection,
  YOLO_DECODE_FLOOR,
} from "./personDetector.ts";
import type { NormalizedBox } from "./types.ts";

const TILE_CANVAS_SIZE = 640;
const TILE_MIN_BOX_RATIO = 0.015;
const FUSION_MIN_OVERLAP = 0.45;
const FUSION_MIN_IOU = 0.25;
const FUSION_MAX_PERSONS = 32;

export interface DetectionTile {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

// Split wide or tall frames into overlapping square tiles covering the full long axis
export function computeDetectionTiles(
  width: number,
  height: number,
): DetectionTile[] {
  const safeWidth = Math.max(1, Math.round(width));
  const safeHeight = Math.max(1, Math.round(height));
  const short = Math.min(safeWidth, safeHeight);
  const long = Math.max(safeWidth, safeHeight);
  if (long / short <= VIDEO_TILE_MIN_ASPECT) {
    return [{ sx: 0, sy: 0, sw: safeWidth, sh: safeHeight }];
  }
  const intervals = Math.ceil((long - short) / short);
  const count = Math.max(2, Math.min(MAX_VIDEO_DETECTION_TILES, intervals + 1));
  const step = (long - short) / Math.max(1, count - 1);
  const horizontal = safeWidth >= safeHeight;
  const tiles: DetectionTile[] = [];
  for (let index = 0; index < count; index += 1) {
    const offset = Math.round(index * step);
    tiles.push(
      horizontal
        ? { sx: offset, sy: 0, sw: short, sh: short }
        : { sx: 0, sy: offset, sw: short, sh: short },
    );
  }
  return tiles;
}

// Box geometry helpers for cross-tile overlap fusion
function boxArea(box: NormalizedBox): number {
  return Math.max(0, box.width) * Math.max(0, box.height);
}

function intersectionArea(a: NormalizedBox, b: NormalizedBox): number {
  const width = Math.max(
    0,
    Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x),
  );
  const height = Math.max(
    0,
    Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y),
  );
  return width * height;
}

function shouldFuseBoxes(a: NormalizedBox, b: NormalizedBox): boolean {
  const intersection = intersectionArea(a, b);
  if (intersection <= 0) return false;
  const smaller = Math.min(boxArea(a), boxArea(b));
  return (
    (smaller > 0 && intersection / smaller >= FUSION_MIN_OVERLAP) ||
    boxIou(a, b) >= FUSION_MIN_IOU
  );
}

function unionBox(a: NormalizedBox, b: NormalizedBox): NormalizedBox {
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  const right = Math.max(a.x + a.width, b.x + b.width);
  const bottom = Math.max(a.y + a.height, b.y + b.height);
  return {
    x: Math.max(0, x),
    y: Math.max(0, y),
    width: Math.min(1, right) - Math.max(0, x),
    height: Math.min(1, bottom) - Math.max(0, y),
  };
}

function mergePersonDetections(
  first: PersonDetection,
  second: PersonDetection,
): PersonDetection {
  const primary = second.confidence > first.confidence ? second : first;
  const merged: PersonDetection = {
    ...primary,
    confidence: Math.max(first.confidence, second.confidence),
    box: unionBox(first.box, second.box),
  };
  const femaleScore = Math.max(first.femaleScore ?? 0, second.femaleScore ?? 0);
  const maleScore = Math.max(first.maleScore ?? 0, second.maleScore ?? 0);
  if (femaleScore > 0) merged.femaleScore = femaleScore;
  if (maleScore > 0) merged.maleScore = maleScore;
  return merged;
}

// Incremental fusion helpers merge overlapping split boxes after sorting by confidence
function addFusedCandidate(
  kept: readonly PersonDetection[],
  candidate: PersonDetection,
): PersonDetection[] {
  const matchIdx = kept.findIndex((entry) =>
    shouldFuseBoxes(entry.box, candidate.box),
  );
  if (matchIdx === -1) {
    return [...kept, { ...candidate, box: { ...candidate.box } }];
  }
  const existing = kept.at(matchIdx);
  if (!existing) return [...kept];
  const merged: PersonDetection = {
    ...existing,
    box: unionBox(existing.box, candidate.box),
    confidence: Math.max(existing.confidence, candidate.confidence),
  };
  return kept.with(matchIdx, merged);
}

function findFusiblePair(
  kept: readonly PersonDetection[],
): { first: number; second: number } | undefined {
  for (const [first, entry] of kept.entries()) {
    for (let second = first + 1; second < kept.length; second += 1) {
      const other = kept.at(second);
      if (other && shouldFuseBoxes(entry.box, other.box)) {
        return { first, second };
      }
    }
  }
  return undefined;
}

function mergeFusiblePass(kept: readonly PersonDetection[]): PersonDetection[] {
  const pair = findFusiblePair(kept);
  if (!pair) return [...kept];
  const first = kept.at(pair.first);
  const second = kept.at(pair.second);
  if (!first || !second) return [...kept];
  const merged = mergePersonDetections(first, second);
  return kept.toSpliced(pair.second, 1).with(pair.first, merged);
}

// Fuse split and duplicate tile boxes into unioned person regions in full-frame coordinates
export function fusePersonDetections(
  persons: readonly PersonDetection[],
): PersonDetection[] {
  const sorted = persons.toSorted((a, b) => b.confidence - a.confidence);
  let kept: PersonDetection[] = [];
  for (const candidate of sorted) {
    if (kept.length >= FUSION_MAX_PERSONS) break;
    kept = addFusedCandidate(kept, candidate);
  }
  let pair = findFusiblePair(kept);
  while (pair) {
    kept = mergeFusiblePass(kept);
    pair = findFusiblePair(kept);
  }
  return kept;
}

function mapTileBox(
  box: NormalizedBox,
  tile: DetectionTile,
  width: number,
  height: number,
): NormalizedBox {
  const x = (tile.sx + box.x * tile.sw) / width;
  const y = (tile.sy + box.y * tile.sh) / height;
  const right = (tile.sx + (box.x + box.width) * tile.sw) / width;
  const bottom = (tile.sy + (box.y + box.height) * tile.sh) / height;
  return {
    x: Math.max(0, Math.min(1, x)),
    y: Math.max(0, Math.min(1, y)),
    width: Math.max(0, Math.min(1, right) - Math.max(0, x)),
    height: Math.max(0, Math.min(1, bottom) - Math.max(0, y)),
  };
}

function getTileCanvas(): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  const canvas = document.createElement("canvas");
  canvas.width = TILE_CANVAS_SIZE;
  canvas.height = TILE_CANVAS_SIZE;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Failed to acquire video tile canvas context");
  ctx.imageSmoothingQuality = "medium";
  return { canvas, ctx };
}

function usesDirectFullFrame(
  bitmap: ImageBitmap,
  tiles: readonly DetectionTile[],
): boolean {
  if (tiles.length !== 1) return false;
  const tile = tiles.at(0);
  if (!(tile?.sw === bitmap.width && tile.sh === bitmap.height)) return false;
  const ratio = bitmap.width / Math.max(1, bitmap.height);
  return ratio <= VIDEO_TILE_MIN_ASPECT && 1 / ratio <= VIDEO_TILE_MIN_ASPECT;
}

// Run YOLO on every square tile and fuse detections across tile boundaries
export async function detectVideoPersons(
  bitmap: ImageBitmap,
  minBoxRatio = TILE_MIN_BOX_RATIO,
  scoreThreshold = YOLO_DECODE_FLOOR,
): Promise<PersonDetection[]> {
  const tiles = computeDetectionTiles(bitmap.width, bitmap.height);
  if (usesDirectFullFrame(bitmap, tiles)) {
    return detectPersonsYolo(bitmap, minBoxRatio, undefined, scoreThreshold);
  }
  const { canvas, ctx } = getTileCanvas();

  // Detect each overlapping tile and map boxes back into full-frame coordinates
  const all: PersonDetection[] = [];
  for (const tile of tiles) {
    ctx.drawImage(
      bitmap,
      tile.sx,
      tile.sy,
      tile.sw,
      tile.sh,
      0,
      0,
      TILE_CANVAS_SIZE,
      TILE_CANVAS_SIZE,
    );
    const persons = await detectPersonsYolo(
      canvas,
      minBoxRatio,
      undefined,
      scoreThreshold,
    );
    for (const person of persons) {
      all.push({
        ...person,
        box: mapTileBox(person.box, tile, bitmap.width, bitmap.height),
      });
    }
  }

  // Fuse per-tile detections after mapping all boxes into full-frame coordinates
  return fusePersonDetections(all);
}
