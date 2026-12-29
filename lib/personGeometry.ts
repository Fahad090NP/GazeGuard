// Shared face-to-person geometry, ensemble gender fusion, and stage-mask helpers.

import { clamp01 } from "./math.ts";
import type { PersonDetection } from "./personDetector.ts";
import {
  STAGE_FACES,
  STAGE_HEAD_FEMALE,
  STAGE_HEAD_MALE,
  STAGE_HEAD_STRICT,
} from "./predictionStore.ts";
import type {
  DetectedFaceSummary,
  GazeGuardSettings,
  NormalizedBox,
  NsfwScores,
} from "./types.ts";

export const MAX_UPPER_BODY_CHECKS = 4;

// Expand an unmatched face box upward (matching padFaceBox hair clearance) and downward over torso
export function expandFaceToBodyBox(face: NormalizedBox): NormalizedBox {
  const x = clamp01(face.x - face.width * 0.85);
  const y = clamp01(face.y - face.height * 0.55);
  const right = clamp01(face.x + face.width * 1.85);
  const bottom = clamp01(face.y + face.height * 6.5);
  return {
    x,
    y,
    width: Math.max(0.04, right - x),
    height: Math.max(0.06, bottom - y),
  };
}

// Merge two normalized boxes so hair and head never peek above a person box
export function unionBoxes(a: NormalizedBox, b: NormalizedBox): NormalizedBox {
  const x = clamp01(Math.min(a.x, b.x));
  const y = clamp01(Math.min(a.y, b.y));
  const right = clamp01(Math.max(a.x + a.width, b.x + b.width));
  const bottom = clamp01(Math.max(a.y + a.height, b.y + b.height));
  return {
    x,
    y,
    width: Math.max(0.01, right - x),
    height: Math.max(0.01, bottom - y),
  };
}

export function padFaceBox(face: NormalizedBox): NormalizedBox {
  const x = clamp01(face.x - face.width * 0.25);
  const y = clamp01(face.y - face.height * 0.55);
  const right = clamp01(face.x + face.width * 1.25);
  const bottom = clamp01(face.y + face.height * 1.25);
  return {
    x,
    y,
    width: Math.max(0.01, right - x),
    height: Math.max(0.01, bottom - y),
  };
}

// Convert a normalized box into pixel coordinates for bitmap cropping
export function toPixelFaceBox(
  box: NormalizedBox,
  bitmap: { width: number; height: number },
): readonly [number, number, number, number] {
  return [
    box.x * bitmap.width,
    box.y * bitmap.height,
    box.width * bitmap.width,
    box.height * bitmap.height,
  ];
}

function matchPersonByVerticalLimit(
  face: NormalizedBox,
  persons: readonly PersonDetection[],
  heightFraction: number,
  claimed: ReadonlySet<number>,
): number {
  const fcx = face.x + face.width / 2;
  const fcy = face.y + face.height / 2;
  let bestIdx = -1;
  let bestScore = 0;

  for (const [idx, person] of persons.entries()) {
    if (claimed.has(idx)) continue;
    const p = person.box;
    const padX = p.width * 0.08;
    const padY = p.height * 0.08;
    const contains =
      fcx >= p.x - padX &&
      fcx <= p.x + p.width + padX &&
      fcy >= p.y - padY &&
      fcy <= p.y + p.height * heightFraction;
    if (!contains) continue;

    const centerDx =
      Math.abs(fcx - (p.x + p.width / 2)) / Math.max(0.05, p.width);
    const areaScore =
      1 / (Math.max(0.01, p.width * p.height) * (1 + centerDx * 0.5));
    if (areaScore <= bestScore) {
      continue;
    }

    bestScore = areaScore;
    bestIdx = idx;
  }
  return bestIdx;
}

// Prefer upper-body containment, falling back to full-box containment for seated poses
export function findMatchingPersonIndex(
  face: NormalizedBox,
  persons: readonly PersonDetection[],
  claimed: ReadonlySet<number> = new Set(),
): number {
  const upperMatch = matchPersonByVerticalLimit(face, persons, 0.58, claimed);
  return upperMatch >= 0
    ? upperMatch
    : matchPersonByVerticalLimit(face, persons, 1.05, claimed);
}

// Pair face detections with unique person boxes and expand each matched box upward over hair
export function claimMatchedPersons(
  rawBoxes: readonly NormalizedBox[],
  persons: readonly PersonDetection[],
  summaries: DetectedFaceSummary[],
): Set<number> {
  const claimed = new Set<number>();
  for (const [idx, rawBox] of rawBoxes.entries()) {
    const personIdx = findMatchingPersonIndex(rawBox, persons, claimed);
    const matched = personIdx >= 0 ? persons.at(personIdx) : undefined;
    const summary = summaries.at(idx);
    if (!(matched && summary && personIdx >= 0)) {
      continue;
    }

    claimed.add(personIdx);
    summary.box = unionBoxes(matched.box, padFaceBox(rawBox));
  }
  return claimed;
}

// Allow overflow unclaimed persons beyond upper-body caps to blur as unknown in strict/NSFW scenes
export function isHeadlessAllowed(
  nsfw: NsfwScores,
  settings: GazeGuardSettings,
): boolean {
  return (
    settings.strictness >= 0.75 ||
    (settings.blurFemaleFaces && settings.blurMaleFaces) ||
    nsfw.sexy + nsfw.porn + nsfw.hentai >= 0.2
  );
}

export function appendRemainingUnclaimed(input: {
  unclaimed: readonly PersonDetection[];
  nsfw: NsfwScores;
  settings: GazeGuardSettings;
  summaries: DetectedFaceSummary[];
  limit?: number;
}): void {
  const limit = input.limit ?? MAX_UPPER_BODY_CHECKS;
  if (
    input.unclaimed.length <= limit ||
    !isHeadlessAllowed(input.nsfw, input.settings)
  ) {
    return;
  }
  for (const person of input.unclaimed.slice(limit)) {
    input.summaries.push({
      confidence: person.confidence,
      gender: "unknown",
      genderScore: 0.04,
      age: 25,
      boxAreaRatio: person.box.width * person.box.height,
      box: person.box,
    });
  }
}

// Fuse genderage with FairFace, trusting FairFace 85% on narrow-profile or small (<48px) faces
export function fuseGenderProbabilities(
  gaProbFemale: number,
  headProbFemale: number,
  uncertainCrop = false,
): { gender: "female" | "male"; genderScore: number; probFemale: number } {
  const gaWeight = uncertainCrop ? 0.15 : 0.35;
  const probFemale = clamp01(
    gaProbFemale * gaWeight + headProbFemale * (1 - gaWeight),
  );
  const gender: "female" | "male" = probFemale >= 0.5 ? "female" : "male";
  const genderScore = Math.min(0.99, Math.abs(probFemale - 0.5) * 2);
  return { gender, genderScore, probFemale };
}

// Detect narrow side-profile eye spacing where genderage frequently misclassifies hijab/profile faces
export function isNarrowProfileFace(
  keypoints: readonly (readonly [number, number])[] | undefined,
  boxWidth: number,
): boolean {
  const leftEye = keypoints?.[0];
  const rightEye = keypoints?.[1];
  return (
    Boolean(leftEye) &&
    Boolean(rightEye) &&
    boxWidth > 0 &&
    Math.abs((rightEye?.[0] ?? 0) - (leftEye?.[0] ?? 0)) / boxWidth < 0.32
  );
}

function checkFemaleHeadGate(
  probFemale: number,
  strictness: number,
  isUncertainCrop: boolean,
): boolean {
  if (strictness >= 0.9) return probFemale > 0.001 && probFemale < 0.94;
  const upperBound = strictness >= 0.75 ? 0.85 : 0.72;
  const lowerBound = isUncertainCrop ? 0.004 : 0.012;
  return probFemale > lowerBound && probFemale < upperBound;
}

// Verify uncertain, small, or profile faces with MobileNetV4 FairFace while skipping clear extremes
export function shouldVerifyFaceWithHead(
  probFemale: number,
  settings: GazeGuardSettings,
  facePixelSize = 64,
  isProfile = false,
): boolean {
  if (settings.blurFemaleFaces && settings.blurMaleFaces) return false;
  const uncertainCrop = isProfile || facePixelSize < 48;
  if (settings.blurFemaleFaces) {
    return checkFemaleHeadGate(probFemale, settings.strictness, uncertainCrop);
  }
  if (!settings.blurMaleFaces) return false;
  const upperMale = uncertainCrop ? 0.992 : 0.96;
  return probFemale > 0.25 && probFemale < upperMale;
}

// Compute the face-stage bitmask produced by running SCRFD + GenderAge + selective Head verification
export function computeFaceStageMask(settings: GazeGuardSettings): number {
  let mask = STAGE_FACES;
  if (settings.blurFemaleFaces && !settings.blurMaleFaces) {
    mask |= STAGE_HEAD_FEMALE;
    if (settings.strictness >= 0.75) mask |= STAGE_HEAD_STRICT;
  } else if (settings.blurMaleFaces && !settings.blurFemaleFaces) {
    mask |= STAGE_HEAD_MALE;
  }
  return mask;
}
