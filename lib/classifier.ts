// Pure policy and threshold evaluator converting raw model outputs into blur decisions.

import type {
  DetectedFaceSummary,
  DetectionDecision,
  GazeGuardSettings,
  NsfwScores,
  RawPrediction,
} from "./types.ts";

const MIN_FACE_AREA_RATIO = 0.008;
const MIN_ADULT_AGE = 13;

// Evaluate NSFW probabilities while suppressing false positives on neutral/drawing media
export function evaluateNsfw(
  scores: NsfwScores,
  strictness: number,
): { matched: boolean; confidence: number } {
  const explicitScore = scores.porn + scores.hentai;
  const explicitThreshold = 0.55 - strictness * 0.4;
  if (explicitScore >= explicitThreshold) {
    return { matched: true, confidence: Math.min(1, explicitScore) };
  }

  // Pure drawings/diagrams without high hentai/porn probability are safe
  if (scores.drawing >= 0.65 && explicitScore < explicitThreshold) {
    return { matched: false, confidence: 0 };
  }

  const sexyThreshold = 0.78 - strictness * 0.42;
  const outweighsNeutral = scores.sexy > scores.neutral * 0.85;
  if (scores.sexy >= sexyThreshold && outweighsNeutral) {
    return { matched: true, confidence: scores.sexy };
  }

  return { matched: false, confidence: 0 };
}

function isTargetGender(
  face: DetectedFaceSummary,
  settings: GazeGuardSettings,
  genderThreshold: number,
): boolean {
  if (face.gender === "female" && settings.blurFemaleFaces) {
    return face.genderScore >= genderThreshold;
  }
  if (face.gender === "male" && settings.blurMaleFaces) {
    return face.genderScore >= genderThreshold;
  }
  return false;
}

// Evaluate detected faces against confidence, area, age, and gender thresholds
export function evaluateFaces(
  faces: readonly DetectedFaceSummary[],
  settings: GazeGuardSettings,
): { matched: boolean; confidence: number } {
  if (!settings.blurFemaleFaces && !settings.blurMaleFaces) {
    return { matched: false, confidence: 0 };
  }

  const faceThreshold = 0.58 - settings.strictness * 0.25;

  // Human reports genderScore as 2 * |p - 0.5|, so 0.17 corresponds to ~58.5% confidence
  const genderThreshold = Math.max(0.08, 0.3 - settings.strictness * 0.24);
  let bestConfidence = 0;

  for (const face of faces) {
    if (face.confidence < faceThreshold) continue;
    if (face.boxAreaRatio < MIN_FACE_AREA_RATIO) continue;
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
