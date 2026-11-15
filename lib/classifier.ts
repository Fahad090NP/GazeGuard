// Pure policy and threshold evaluator converting raw model outputs into blur decisions.

import type {
  DetectedFaceSummary,
  DetectionDecision,
  GazeGuardSettings,
  NsfwScores,
  RawPrediction,
} from "./types.ts";

const MIN_ADULT_AGE = 8;

// Evaluate NSFW probabilities while suppressing false positives on neutral/drawing media
export function evaluateNsfw(
  scores: NsfwScores,
  strictness: number,
): { matched: boolean; confidence: number } {
  const explicitScore = scores.porn + scores.hentai;
  const explicitThreshold = Math.max(0.12, 0.55 - strictness * 0.42);
  if (explicitScore >= explicitThreshold) {
    return { matched: true, confidence: Math.min(1, explicitScore) };
  }

  // Pure drawings/diagrams without high hentai/porn probability are safe
  if (scores.drawing >= 0.65 && explicitScore < explicitThreshold) {
    return { matched: false, confidence: 0 };
  }

  const sexyThreshold = Math.max(0.22, 0.72 - strictness * 0.48);
  const neutralRatio = Math.max(0.35, 0.95 - strictness * 0.55);
  const outweighsNeutral = scores.sexy > scores.neutral * neutralRatio;
  if (scores.sexy >= sexyThreshold && outweighsNeutral) {
    return { matched: true, confidence: scores.sexy };
  }

  return { matched: false, confidence: 0 };
}

function isAmbiguousFemaleFallback(
  face: DetectedFaceSummary,
  settings: GazeGuardSettings,
): boolean {
  if (
    settings.strictness < 0.75 ||
    !settings.blurFemaleFaces ||
    settings.blurMaleFaces ||
    face.confidence < 0.5
  ) {
    return false;
  }

  // Counter gender-model bias on older or darker-skinned faces at high strictness
  const ambiguousLimit = settings.strictness >= 0.85 ? 0.18 : 0.12;
  return face.gender === "unknown" || face.genderScore < ambiguousLimit;
}

function isTargetGender(
  face: DetectedFaceSummary,
  settings: GazeGuardSettings,
  genderThreshold: number,
): boolean {
  const matchedFemale =
    face.gender === "female" &&
    settings.blurFemaleFaces &&
    face.genderScore >= genderThreshold;
  const matchedMale =
    face.gender === "male" &&
    settings.blurMaleFaces &&
    face.genderScore >= genderThreshold;
  return (
    matchedFemale || matchedMale || isAmbiguousFemaleFallback(face, settings)
  );
}

// Evaluate detected faces against confidence, area, age, and gender thresholds
export function evaluateFaces(
  faces: readonly DetectedFaceSummary[],
  settings: GazeGuardSettings,
): { matched: boolean; confidence: number } {
  if (!settings.blurFemaleFaces && !settings.blurMaleFaces) {
    return { matched: false, confidence: 0 };
  }

  const minAreaRatio = Math.max(0.0008, 0.0045 - settings.strictness * 0.0037);
  const faceThreshold = Math.max(0.22, 0.52 - settings.strictness * 0.3);

  // Human reports genderScore as 2 * |p - 0.5|, so 0.14 corresponds to ~57% confidence
  const genderThreshold = Math.max(0.05, 0.25 - settings.strictness * 0.2);
  let bestConfidence = 0;

  for (const face of faces) {
    if (face.confidence < faceThreshold) continue;
    if (face.boxAreaRatio < minAreaRatio) continue;
    if (face.age > 0 && face.age < MIN_ADULT_AGE && settings.strictness < 0.9) {
      continue;
    }
    if (isTargetGender(face, settings, genderThreshold)) {
      bestConfidence = Math.max(bestConfidence, face.confidence);
    }
  }

  return { matched: bestConfidence > 0, confidence: bestConfidence };
}

// Combine NSFW and face policies into a single deterministic decision
export function evaluatePrediction(
  raw: RawPrediction,
  settings: GazeGuardSettings,
): DetectionDecision {
  if (settings.blurNsfw) {
    const nsfw = evaluateNsfw(raw.nsfw, settings.strictness);
    if (nsfw.matched) {
      return { shouldBlur: true, reason: "nsfw", confidence: nsfw.confidence };
    }
  }

  const face = evaluateFaces(raw.faces, settings);
  if (face.matched) {
    return { shouldBlur: true, reason: "face", confidence: face.confidence };
  }

  return { shouldBlur: false, reason: "clean", confidence: 0 };
}
