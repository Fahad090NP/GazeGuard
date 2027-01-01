// Pure policy and threshold evaluator converting raw model outputs into blur decisions.

import { resolveYoloThreshold } from "./math.ts";
import type {
  DetectedFaceSummary,
  DetectionDecision,
  GazeGuardSettings,
  NormalizedBox,
  NsfwScores,
  RawPrediction,
} from "./types.ts";

const MIN_ADULT_AGE = 12;

// Evaluate NSFW probabilities using margin-aware suggestive and combined-mass rules
export function evaluateNsfw(
  scores: NsfwScores,
  strictness: number,
): { matched: boolean; confidence: number } {
  const explicitScore = scores.porn + scores.hentai;
  const explicitThreshold = Math.max(0.12, 0.55 - strictness * 0.42);
  if (explicitScore >= explicitThreshold) {
    return { matched: true, confidence: Math.min(1, explicitScore) };
  }

  const sexyThreshold = Math.max(0.14, 0.56 - strictness * 0.4);
  const neutralRatio = Math.max(0.32, 0.92 - strictness * 0.55);
  if (
    scores.sexy >= sexyThreshold &&
    scores.sexy > scores.neutral * neutralRatio
  ) {
    return { matched: true, confidence: scores.sexy };
  }

  // Catch combined suggestive + explicit probability mass with a strictness-scaled neutral ceiling
  const combinedNsfw = explicitScore + scores.sexy;
  const combinedThreshold = Math.max(0.26, 0.78 - strictness * 0.52);
  const neutralCeiling = Math.max(0.32, 0.65 - strictness * 0.3);
  return combinedNsfw >= combinedThreshold && scores.neutral < neutralCeiling
    ? { matched: true, confidence: Math.min(1, combinedNsfw) }
    : { matched: false, confidence: 0 };
}

function isAmbiguousFemaleFallback(
  face: DetectedFaceSummary,
  settings: GazeGuardSettings,
  faceThreshold: number,
): boolean {
  if (
    settings.strictness < 0.5 ||
    !settings.blurFemaleFaces ||
    settings.blurMaleFaces ||
    face.confidence < faceThreshold
  ) {
    return false;
  }

  // Widen ambiguity band smoothly (0.06 at 0.50, 0.24 at 0.85, 0.44 at 1.00) to avoid misses
  const baseLimit = 0.06 + (settings.strictness - 0.5) * 0.2;
  const ambiguousLimit =
    settings.strictness >= 0.85
      ? baseLimit + (settings.strictness - 0.85) * 1.9
      : baseLimit;
  return face.gender === "unknown" || face.genderScore < ambiguousLimit;
}

// When both genders are enabled, every adult face or unclaimed person is a blur target

function isTargetGender(
  face: DetectedFaceSummary,
  settings: GazeGuardSettings,
  genderThreshold: number,
  faceThreshold: number,
): boolean {
  if (settings.blurFemaleFaces && settings.blurMaleFaces) {
    return true;
  }
  const matchedFemale =
    face.gender === "female" &&
    settings.blurFemaleFaces &&
    face.genderScore >= genderThreshold;
  const matchedMale =
    face.gender === "male" &&
    settings.blurMaleFaces &&
    face.genderScore >= genderThreshold;
  return (
    matchedFemale ||
    matchedMale ||
    isAmbiguousFemaleFallback(face, settings, faceThreshold)
  );
}

function isEligibleAdultFace(
  face: DetectedFaceSummary,
  faceThreshold: number,
  minAreaRatio: number,
  strictness: number,
): boolean {
  return (
    face.confidence >= faceThreshold &&
    face.boxAreaRatio >= minAreaRatio &&
    !(face.age > 0 && face.age < MIN_ADULT_AGE && strictness < 0.85)
  );
}

// Evaluate detected faces against confidence, area, age, and gender thresholds
export function evaluateFaces(
  faces: readonly DetectedFaceSummary[],
  settings: GazeGuardSettings,
): { matched: boolean; confidence: number; regions: NormalizedBox[] } {
  if (!settings.blurFemaleFaces && !settings.blurMaleFaces) {
    return { matched: false, confidence: 0, regions: [] };
  }

  const minAreaRatio = Math.max(0.0003, 0.0018 - settings.strictness * 0.0015);
  const faceThreshold = resolveYoloThreshold(settings.strictness);

  // Calibrated to evidence-scaled 2 * |p - 0.5| from YOLOv9-Wholebody34-T
  const genderThreshold = Math.max(0.02, 0.06 - settings.strictness * 0.04);
  let bestConfidence = 0;
  const regions: NormalizedBox[] = [];

  for (const face of faces) {
    if (
      !isEligibleAdultFace(
        face,
        faceThreshold,
        minAreaRatio,
        settings.strictness,
      ) ||
      !isTargetGender(face, settings, genderThreshold, faceThreshold)
    ) {
      continue;
    }
    bestConfidence = Math.max(bestConfidence, face.confidence);
    if (face.box) {
      regions.push(face.box);
    }
  }

  return { matched: bestConfidence > 0, confidence: bestConfidence, regions };
}

// Video region mode only full-blurs on explicit porn evidence, avoiding hentai and sexy false positives
export function hasStrongVideoNsfwEvidence(scores: NsfwScores): boolean {
  return scores.porn >= 0.35 && scores.porn > scores.neutral;
}

function collectPersonRegions(
  faces: readonly DetectedFaceSummary[],
): NormalizedBox[] {
  const regions: NormalizedBox[] = [];
  for (const face of faces) {
    if (face.box && face.box.width > 0 && face.box.height > 0) {
      regions.push(face.box);
    }
  }
  return regions;
}

function evaluateNsfwDecision(
  raw: RawPrediction,
  settings: GazeGuardSettings,
  mediaKind: "image" | "video" | "background",
): DetectionDecision | undefined {
  if (!settings.blurNsfw) return undefined;
  const nsfw = evaluateNsfw(raw.nsfw, settings.strictness);
  if (!nsfw.matched) return undefined;
  if (settings.blurMode === "region") {
    const regions = collectPersonRegions(raw.faces);
    if (regions.length > 0) {
      return {
        shouldBlur: true,
        reason: "nsfw",
        confidence: nsfw.confidence,
        regions,
      };
    }
    if (mediaKind === "video" && !hasStrongVideoNsfwEvidence(raw.nsfw)) {
      return undefined;
    }
  }
  return { shouldBlur: true, reason: "nsfw", confidence: nsfw.confidence };
}

// Combine NSFW and face policies into a deterministic full-element or region decision
export function evaluatePrediction(
  raw: RawPrediction,
  settings: GazeGuardSettings,
  mediaKind: "image" | "video" | "background" = "image",
): DetectionDecision {
  const nsfwDecision = evaluateNsfwDecision(raw, settings, mediaKind);
  if (nsfwDecision) return nsfwDecision;

  const face = evaluateFaces(raw.faces, settings);

  // Emit bounding regions only when region-overlay blur mode is active

  if (face.matched) {
    const includeRegions =
      settings.blurMode === "region" && face.regions.length > 0;
    return {
      shouldBlur: true,
      reason: "face",
      confidence: face.confidence,
      ...(includeRegions && { regions: face.regions }),
    };
  }

  // No NSFW or face target matched this frame
  return { shouldBlur: false, reason: "clean", confidence: 0 };
}
