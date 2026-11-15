// ONNX InsightFace gender and age classifier replacing biased FaceRes predictions.

import * as ort from "onnxruntime-web/wasm";

const GENDER_INPUT_SIZE = 96;
const CROP_SCALE = 1.35;

interface GenderPrediction {
  gender: "male" | "female";
  genderScore: number;
  age: number;
}

let sessionPromise: Promise<ort.InferenceSession> | undefined;
let cropCanvas: HTMLCanvasElement | undefined;
let cropCtx: CanvasRenderingContext2D | undefined;

function getCropSurface(): CanvasRenderingContext2D {
  if (!cropCanvas || !cropCtx) {
    cropCanvas = document.createElement("canvas");
    cropCanvas.width = GENDER_INPUT_SIZE;
    cropCanvas.height = GENDER_INPUT_SIZE;
    const ctx = cropCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context for gender crop canvas");
    }
    cropCtx = ctx;
  }
  return cropCtx;
}

// Initialize ONNX Runtime WASM session for InsightFace genderage model
async function createGenderSession(): Promise<ort.InferenceSession> {
  const modelUrl = browser.runtime.getURL("/models/genderage.onnx");
  ort.env.wasm.wasmPaths = modelUrl.replace(/models\/genderage\.onnx$/, "ort/");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  return ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
  });
}

export function getGenderSession(): Promise<ort.InferenceSession> {
  sessionPromise ??= createGenderSession().catch((error: unknown) => {
    sessionPromise = undefined;
    throw error;
  });
  return sessionPromise;
}

function buildInputTensor(
  sourceCanvas: HTMLCanvasElement,
  box: readonly [number, number, number, number],
): ort.Tensor {
  const ctx = getCropSurface();
  const [bx, by, bw, bh] = box;
  const side = Math.max(bw, bh) * CROP_SCALE;
  const cx = bx + bw / 2;
  const cy = by + bh / 2;
  const sx = cx - side / 2;
  const sy = cy - side / 2;

  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, GENDER_INPUT_SIZE, GENDER_INPUT_SIZE);
  ctx.drawImage(
    sourceCanvas,
    sx,
    sy,
    side,
    side,
    0,
    0,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  );

  const { data } = ctx.getImageData(0, 0, GENDER_INPUT_SIZE, GENDER_INPUT_SIZE);
  const pixelCount = GENDER_INPUT_SIZE * GENDER_INPUT_SIZE;
  const chw = new Float32Array(3 * pixelCount);

  // Convert RGBA HWC bytes to RGB NCHW float32 [0..255] expected by InsightFace genderage
  for (let i = 0; i < pixelCount; i++) {
    const offset = i * 4;
    chw[i + 0] = data[offset + 0] ?? 0;
    chw[pixelCount + i] = data[offset + 1] ?? 0;
    chw[2 * pixelCount + i] = data[offset + 2] ?? 0;
  }

  return new ort.Tensor("float32", chw, [
    1,
    3,
    GENDER_INPUT_SIZE,
    GENDER_INPUT_SIZE,
  ]);
}

function decodeGenderAgeLogits(logits: Float32Array): GenderPrediction {
  const femaleLogit = logits[0] ?? 0;
  const maleLogit = logits[1] ?? 0;
  const ageScaled = logits[2] ?? 0;

  const maxLogit = Math.max(femaleLogit, maleLogit);
  const expFemale = Math.exp(femaleLogit - maxLogit);
  const expMale = Math.exp(maleLogit - maxLogit);
  const probFemale = expFemale / (expFemale + expMale);
  const gender: "male" | "female" = probFemale >= 0.5 ? "female" : "male";

  // Match 2 * |p - 0.5| confidence scale so threshold math stays uniform
  const genderScore = Math.min(0.99, Math.abs(probFemale - 0.5) * 2);
  const age = Math.max(0, Math.round(ageScaled * 100));
  return { gender, genderScore, age };
}

// Classify gender and age for a detected face box using InsightFace genderage.onnx
export async function classifyFaceGenderAge(
  sourceCanvas: HTMLCanvasElement,
  box: readonly [number, number, number, number],
): Promise<GenderPrediction> {
  const session = await getGenderSession();
  const inputName = session.inputNames[0] ?? "data";
  const inputTensor = buildInputTensor(sourceCanvas, box);

  try {
    const outputs = await session.run({ [inputName]: inputTensor });
    const outputTensor = Object.values(outputs)[0];
    const logits = outputTensor?.data as Float32Array | undefined;
    const prediction = decodeGenderAgeLogits(logits ?? new Float32Array(3));
    outputTensor?.dispose();
    return prediction;
  } finally {
    inputTensor.dispose();
  }
}
