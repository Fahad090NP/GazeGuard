// Spatial Atlas 640x640 adaptive guttered grid packing, proportional pairs, and coordinate mapping.

import { SCRFD_ATLAS_SIZE } from "./constants.ts";
import type { ScrfdFaceDetection } from "./faceDetector.ts";
import { clamp01 } from "./math.ts";
import type { PersonDetection } from "./personDetector.ts";
import type { NormalizedBox } from "./types.ts";

export const ATLAS_SIZE = SCRFD_ATLAS_SIZE;
export const ATLAS_GUTTER_PX = 8;

export interface AtlasCell {
  index: number;
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

export interface CellFaceEntry {
  face: ScrfdFaceDetection;
  normBox: NormalizedBox;
  cropBox: NormalizedBox;
  normKeypoints: readonly (readonly [number, number])[];
  gaClassified: boolean;
  gender: "male" | "female" | "unknown";
  genderScore: number;
  probFemale: number;
  age: number;
}

let atlasCanvas: HTMLCanvasElement | undefined;
let atlasCtx: CanvasRenderingContext2D | undefined;

// Lazily allocate and reuse the shared 640x640 Spatial Atlas canvas
function getAtlasSurface(): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  if (!atlasCanvas || !atlasCtx) {
    atlasCanvas = document.createElement("canvas");
    atlasCanvas.width = ATLAS_SIZE;
    atlasCanvas.height = ATLAS_SIZE;
    const ctx = atlasCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for atlas canvas");
    }
    ctx.imageSmoothingQuality = "high";
    atlasCtx = ctx;
  }
  return { canvas: atlasCanvas, ctx: atlasCtx };
}

function fitInBox(
  width: number,
  height: number,
  boxW: number,
  boxH: number,
): { scale: number; dw: number; dh: number } {
  const scale = Math.min(boxW / Math.max(1, width), boxH / Math.max(1, height));
  return {
    scale,
    dw: Math.max(1, Math.round(width * scale)),
    dh: Math.max(1, Math.round(height * scale)),
  };
}

// Score candidate cols x rows layout by worst-case downscale ratio and total filled area
function scoreGridLayout(
  sizes: readonly { width: number; height: number }[],
  cols: number,
  rows: number,
  atlasSize: number,
): { minScale: number; totalArea: number } {
  const gutter = cols > 1 || rows > 1 ? ATLAS_GUTTER_PX : 0;
  const cellW = Math.floor((atlasSize - gutter * (cols - 1)) / cols);
  const cellH = Math.floor((atlasSize - gutter * (rows - 1)) / rows);
  let minScale = Number.POSITIVE_INFINITY;
  let totalArea = 0;

  for (const s of sizes) {
    const fitted = fitInBox(s.width, s.height, cellW, cellH);
    if (fitted.scale < minScale) minScale = fitted.scale;
    totalArea += fitted.dw * fitted.dh;
  }
  return { minScale, totalArea };
}

function isBetterGridScore(
  next: { minScale: number; totalArea: number },
  best: { minScale: number; totalArea: number },
): boolean {
  if (next.minScale > best.minScale + 1e-4) return true;
  return (
    Math.abs(next.minScale - best.minScale) <= 1e-4 &&
    next.totalArea > best.totalArea
  );
}

function buildGridCandidates(
  n: number,
): readonly (readonly [number, number])[] {
  if (n === 2) {
    return [
      [1, 2],
      [2, 1],
    ];
  }
  const half = Math.ceil(n / 2);
  return [
    [1, n],
    [n, 1],
    [2, half],
    [half, 2],
  ];
}

// Pick grid shape maximizing minimum cell scale (gains +37% on 3x 16:9 and +30% on 4x 21:9)
function resolveGridShape(
  sizes: readonly { width: number; height: number }[],
  atlasSize: number,
): { cols: number; rows: number } {
  const n = sizes.length;
  if (n <= 1) return { cols: 1, rows: 1 };
  const [first, ...rest] = buildGridCandidates(n);
  let bestCols = first?.[0] ?? 2;
  let bestRows = first?.[1] ?? Math.ceil(n / 2);
  let bestScore = scoreGridLayout(sizes, bestCols, bestRows, atlasSize);
  for (const [cols, rows] of rest) {
    const score = scoreGridLayout(sizes, cols, rows, atlasSize);
    if (isBetterGridScore(score, bestScore)) {
      bestCols = cols;
      bestRows = rows;
      bestScore = score;
    }
  }
  return { cols: bestCols, rows: bestRows };
}

// Pack mixed landscape+portrait pairs proportionally for up to +58% worst-case area
function computeMixedPairLayout(
  sizes: readonly { width: number; height: number }[],
  atlasSize: number,
): AtlasCell[] | undefined {
  const s0 = sizes.at(0);
  const s1 = sizes.at(1);
  if (!s0 || !s1) return undefined;
  const a0 = Math.max(1, s0.width) / Math.max(1, s0.height);
  const a1 = Math.max(1, s1.width) / Math.max(1, s1.height);
  if ((a0 >= 1.25 && a1 <= 0.85) || (a1 >= 1.25 && a0 <= 0.85)) {
    const availW = atlasSize - ATLAS_GUTTER_PX;
    const w0 = Math.round(availW * (a0 / (a0 + a1)));
    const clampedW0 = Math.min(availW - 180, Math.max(180, w0));
    const clampedW1 = availW - clampedW0;
    const f0 = fitInBox(s0.width, s0.height, clampedW0, atlasSize);
    const f1 = fitInBox(s1.width, s1.height, clampedW1, atlasSize);
    const mixedMin = Math.min(f0.scale, f1.scale);
    const grid = resolveGridShape(sizes, atlasSize);
    const gridScore = scoreGridLayout(sizes, grid.cols, grid.rows, atlasSize);
    if (mixedMin > gridScore.minScale * 1.05) {
      return [
        {
          index: 0,
          dx: Math.floor((clampedW0 - f0.dw) / 2),
          dy: Math.floor((atlasSize - f0.dh) / 2),
          dw: f0.dw,
          dh: f0.dh,
        },
        {
          index: 1,
          dx: clampedW0 + ATLAS_GUTTER_PX + Math.floor((clampedW1 - f1.dw) / 2),
          dy: Math.floor((atlasSize - f1.dh) / 2),
          dw: f1.dw,
          dh: f1.dh,
        },
      ];
    }
  }
  return undefined;
}

// Compute adaptive guttered cell placements inside an ATLAS_SIZE x ATLAS_SIZE canvas
export function computeAtlasLayout(
  sizes: readonly { width: number; height: number }[],
  atlasSize = ATLAS_SIZE,
): AtlasCell[] {
  if (sizes.length === 2) {
    const mixed = computeMixedPairLayout(sizes, atlasSize);
    if (mixed) return mixed;
  }
  const { cols, rows } = resolveGridShape(sizes, atlasSize);
  const gutter = cols > 1 || rows > 1 ? ATLAS_GUTTER_PX : 0;
  const cellW = Math.floor((atlasSize - gutter * (cols - 1)) / cols);
  const cellH = Math.floor((atlasSize - gutter * (rows - 1)) / rows);
  const cells: AtlasCell[] = [];

  for (const [index, size] of sizes.entries()) {
    const col = index % cols;
    const row = Math.floor(index / cols);
    const { dw, dh } = fitInBox(size.width, size.height, cellW, cellH);
    const originX = col * (cellW + gutter);
    const originY = row * (cellH + gutter);
    const dx = originX + Math.floor((cellW - dw) / 2);
    const dy = originY + Math.floor((cellH - dh) / 2);
    cells.push({ index, dx, dy, dw, dh });
  }
  return cells;
}

// Pack bitmaps into the 640x640 atlas and read RGBA once for zero-copy reuse by SCRFD & YOLO
export function packAtlas(bitmaps: readonly ImageBitmap[]): {
  canvas: HTMLCanvasElement;
  cells: AtlasCell[];
  rgba: Uint8ClampedArray;
} {
  const { canvas, ctx } = getAtlasSurface();
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, ATLAS_SIZE, ATLAS_SIZE);

  const cells = computeAtlasLayout(bitmaps, ATLAS_SIZE);
  for (const cell of cells) {
    const bitmap = bitmaps.at(cell.index);
    if (bitmap) {
      ctx.drawImage(bitmap, cell.dx, cell.dy, cell.dw, cell.dh);
    }
  }
  const { data } = ctx.getImageData(0, 0, ATLAS_SIZE, ATLAS_SIZE);
  return { canvas, cells, rgba: data };
}

// Map an atlas-normalized bounding box back into its owning cell's [0..1] local coordinates
export function mapBoxToCell(
  box: NormalizedBox,
  cells: readonly AtlasCell[],
  atlasSize = ATLAS_SIZE,
): { cellIndex: number; localBox: NormalizedBox } | undefined {
  const cx = (box.x + box.width / 2) * atlasSize;
  const cy = (box.y + box.height / 2) * atlasSize;

  let chosen: AtlasCell | undefined;
  let nearest: AtlasCell | undefined;
  let nearestDist = ATLAS_GUTTER_PX * ATLAS_GUTTER_PX * 4;
  for (const cell of cells) {
    if (
      cx >= cell.dx &&
      cx <= cell.dx + cell.dw &&
      cy >= cell.dy &&
      cy <= cell.dy + cell.dh
    ) {
      chosen = cell;
      break;
    }

    // Rescue detections whose center falls inside gutters or slightly past cell borders
    const nearX = Math.min(Math.max(cx, cell.dx), cell.dx + cell.dw);
    const nearY = Math.min(Math.max(cy, cell.dy), cell.dy + cell.dh);
    const dist = (cx - nearX) ** 2 + (cy - nearY) ** 2;
    if (dist < nearestDist) {
      nearestDist = dist;
      nearest = cell;
    }
  }
  const cell = chosen ?? nearest;
  if (!cell) return undefined;

  const x = clamp01((box.x * atlasSize - cell.dx) / cell.dw);
  const y = clamp01((box.y * atlasSize - cell.dy) / cell.dh);
  const right = clamp01(((box.x + box.width) * atlasSize - cell.dx) / cell.dw);
  const bottom = clamp01(
    ((box.y + box.height) * atlasSize - cell.dy) / cell.dh,
  );
  return {
    cellIndex: cell.index,
    localBox: {
      x,
      y,
      width: Math.max(0.02, right - x),
      height: Math.max(0.02, bottom - y),
    },
  };
}

function prominenceScore(confidence: number, box: NormalizedBox): number {
  return confidence * Math.sqrt(Math.max(0.0001, box.width * box.height));
}

// Group SCRFD faces by cell and keep top 12 foreground faces ranked by confidence * sqrt(area)
export function groupScrfdFacesByCell(
  faces: readonly ScrfdFaceDetection[],
  cells: readonly AtlasCell[],
): CellFaceEntry[][] {
  const grouped: CellFaceEntry[][] = cells.map(() => []);

  for (const face of faces) {
    const mapped = mapBoxToCell(
      {
        x: face.box[0] / ATLAS_SIZE,
        y: face.box[1] / ATLAS_SIZE,
        width: face.box[2] / ATLAS_SIZE,
        height: face.box[3] / ATLAS_SIZE,
      },
      cells,
    );
    if (!mapped) continue;
    const cell = cells.at(mapped.cellIndex);
    const bucket = grouped.at(mapped.cellIndex);
    if (bucket && cell) {
      const cropBox: NormalizedBox = {
        x: (face.box[0] - cell.dx) / cell.dw,
        y: (face.box[1] - cell.dy) / cell.dh,
        width: Math.max(0.01, face.box[2] / cell.dw),
        height: Math.max(0.01, face.box[3] / cell.dh),
      };
      bucket.push({
        face,
        normBox: mapped.localBox,
        cropBox,
        normKeypoints: face.keypoints.map(
          ([kx, ky]) =>
            [(kx - cell.dx) / cell.dw, (ky - cell.dy) / cell.dh] as const,
        ),
        gaClassified: false,
        gender: "unknown",
        genderScore: 0,
        probFemale: 0.5,
        age: 0,
      });
    }
  }

  for (const bucket of grouped) {
    if (bucket.length <= 12) continue;
    bucket.sort(
      (a, b) =>
        prominenceScore(b.face.confidence, b.normBox) -
        prominenceScore(a.face.confidence, a.normBox),
    );
    bucket.length = 12;
  }
  return grouped;
}

// Partition atlas-level YOLOv10n person detections back into owning cells ranked by prominence
export function groupAtlasPersonsByCell(
  atlasPersons: readonly PersonDetection[],
  cells: readonly AtlasCell[],
  needSet: ReadonlySet<number>,
): PersonDetection[][] {
  const personsByCell: PersonDetection[][] = cells.map(() => []);
  for (const person of atlasPersons) {
    const mapped = mapBoxToCell(person.box, cells);
    if (!mapped || !needSet.has(mapped.cellIndex)) continue;
    personsByCell.at(mapped.cellIndex)?.push({
      confidence: person.confidence,
      box: mapped.localBox,
    });
  }
  for (const bucket of personsByCell) {
    if (bucket.length <= 1) continue;
    bucket.sort(
      (a, b) =>
        prominenceScore(b.confidence, b.box) -
        prominenceScore(a.confidence, a.box),
    );
  }
  return personsByCell;
}

// Convert a cell-normalized bounding box into full-resolution bitmap pixel coordinates
export function toBitmapBox(
  normBox: NormalizedBox,
  bitmap: ImageBitmap,
): readonly [number, number, number, number] {
  return [
    normBox.x * bitmap.width,
    normBox.y * bitmap.height,
    normBox.width * bitmap.width,
    normBox.height * bitmap.height,
  ];
}

// Scale cell-normalized facial landmarks into full-resolution bitmap pixel coordinates
export function scaleKeypoints(
  normKeypoints: readonly (readonly [number, number])[],
  bitmap: ImageBitmap,
): readonly (readonly [number, number])[] {
  return normKeypoints.map(
    ([nx, ny]) => [nx * bitmap.width, ny * bitmap.height] as const,
  );
}
