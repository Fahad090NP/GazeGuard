// Spatial Atlas 640x640 2x2 grid packing and coordinate mapping for batched inference.

import { SCRFD_ATLAS_SIZE } from "./constants.ts";
import type { ScrfdFaceDetection } from "./faceDetector.ts";
import type { PersonDetection } from "./personDetector.ts";
import type { NormalizedBox } from "./types.ts";

export const ATLAS_SIZE = SCRFD_ATLAS_SIZE;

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
  normKeypoints: readonly (readonly [number, number])[];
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
    atlasCtx = ctx;
  }
  return { canvas: atlasCanvas, ctx: atlasCtx };
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

// Compute square grid cell placements inside an ATLAS_SIZE x ATLAS_SIZE canvas
export function computeAtlasLayout(
  sizes: readonly { width: number; height: number }[],
  atlasSize = ATLAS_SIZE,
): AtlasCell[] {
  const count = Math.max(1, sizes.length);
  const cols = count <= 4 ? 2 : 3;
  const rows = Math.ceil(count / cols);
  const cellW = Math.floor(atlasSize / cols);
  const cellH = Math.floor(atlasSize / rows);
  const cells: AtlasCell[] = [];

  for (const [index, size] of sizes.entries()) {
    const col = index % cols;
    const row = Math.floor(index / cols);
    const scale = Math.min(
      cellW / Math.max(1, size.width),
      cellH / Math.max(1, size.height),
    );
    const dw = Math.max(1, Math.round(size.width * scale));
    const dh = Math.max(1, Math.round(size.height * scale));
    const dx = col * cellW + Math.floor((cellW - dw) / 2);
    const dy = row * cellH + Math.floor((cellH - dh) / 2);
    cells.push({ index, dx, dy, dw, dh });
  }
  return cells;
}

// Pack up to 4 decoded bitmaps into a crisp 640x640 2x2 Spatial Atlas canvas
export function packAtlas(bitmaps: readonly ImageBitmap[]): {
  canvas: HTMLCanvasElement;
  cells: AtlasCell[];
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
  return { canvas, cells };
}

// Map an atlas-normalized bounding box back into its owning cell's [0..1] local coordinates
export function mapBoxToCell(
  box: NormalizedBox,
  cells: readonly AtlasCell[],
  atlasSize = ATLAS_SIZE,
): { cellIndex: number; localBox: NormalizedBox } | undefined {
  const cx = (box.x + box.width / 2) * atlasSize;
  const cy = (box.y + box.height / 2) * atlasSize;

  for (const cell of cells) {
    const inside =
      cx >= cell.dx &&
      cx <= cell.dx + cell.dw &&
      cy >= cell.dy &&
      cy <= cell.dy + cell.dh;
    if (!inside) continue;

    const x = clamp01((box.x * atlasSize - cell.dx) / cell.dw);
    const y = clamp01((box.y * atlasSize - cell.dy) / cell.dh);
    const right = clamp01(
      ((box.x + box.width) * atlasSize - cell.dx) / cell.dw,
    );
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
  return undefined;
}

// Group SCRFD face detections into per-cell buckets capped at 6 faces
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
    if (bucket && cell && bucket.length < 6) {
      bucket.push({
        face,
        normBox: mapped.localBox,
        normKeypoints: face.keypoints.map(
          ([kx, ky]) =>
            [(kx - cell.dx) / cell.dw, (ky - cell.dy) / cell.dh] as const,
        ),
        gender: "unknown",
        genderScore: 0,
        probFemale: 0.5,
        age: 0,
      });
    }
  }
  return grouped;
}

// Partition atlas-level YOLOv10n person detections back into their owning cells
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
  return personsByCell;
}
