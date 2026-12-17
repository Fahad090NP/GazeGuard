// ResNet-50 INT8 ONNX classifier for upper-body, profile, and occluded-head gender detection.

import * as ort from "onnxruntime-web/webgpu";

import { createOrtSession, runOrtSession } from "./genderClassifier.ts";
import type { NormalizedBox } from "./types.ts";

const HEAD_INPUT_SIZE = 224;
const HEAD_PLANE = HEAD_INPUT_SIZE * HEAD_INPUT_SIZE;
const HEAD_MEAN = [0.485, 0.456, 0.406] as const;
const HEAD_STD = [0.229, 0.224, 0.225] as const;
const headChwBuffer = new Float32Array(3 * HEAD_PLANE);

let headSessionPromise: Promise<ort.InferenceSession> | undefined;
let headCanvas: HTMLCanvasElement | undefined;
let headCtx: CanvasRenderingContext2D | undefined;

function getHeadSurface(): CanvasRenderingContext2D {
  if (!headCanvas || !headCtx) {
    headCanvas = document.createElement("canvas");
    headCanvas.width = HEAD_INPUT_SIZE;
    headCanvas.height = HEAD_INPUT_SIZE;
    const ctx = headCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error(
        "Failed to acquire 2D context for head gender classifier",
      );
    }
    headCtx = ctx;
  }
  return headCtx;
}

// Lazily load and cache the local ResNet-50 INT8 head/upper-body gender ONNX session
export function getHeadGenderSession(): Promise<ort.InferenceSession> {
  headSessionPromise ??= createOrtSession("/models/gender_head.onnx").catch(
    (error: unknown) => {
      headSessionPromise = undefined;
      throw error;
    },
  );
  return headSessionPromise;
}

function buildHeadTensor(
  source: ImageBitmap | HTMLCanvasElement,
  personBox: NormalizedBox,
): ort.Tensor {
  const ctx = getHeadSurface();
  const srcW = source.width;
  const srcH = source.height;

  // Crop top 40% of the person box with slight horizontal padding for hair/hijab context
  const padX = personBox.width * 0.08;
  const sx = Math.max(0, (personBox.x - padX) * srcW);
  const sy = Math.max(0, personBox.y * srcH);
  const sw = Math.max(
    1,
    Math.min(srcW - sx, (personBox.width + padX * 2) * srcW),
  );
  const sh = Math.max(1, Math.min(srcH - sy, personBox.height * 0.4 * srcH));

  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, HEAD_INPUT_SIZE, HEAD_INPUT_SIZE);
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, HEAD_INPUT_SIZE, HEAD_INPUT_SIZE);

  const { data } = ctx.getImageData(0, 0, HEAD_INPUT_SIZE, HEAD_INPUT_SIZE);
  const [meanR, meanG, meanB] = HEAD_MEAN;
  const [stdR, stdG, stdB] = HEAD_STD;
  const inv255StdR = 1 / (255 * stdR);
  const inv255StdG = 1 / (255 * stdG);
  const inv255StdB = 1 / (255 * stdB);
  const biasR = meanR / stdR;
  const biasG = meanG / stdG;
  const biasB = meanB / stdB;
  const chw = headChwBuffer;

  let offset = 0;
  for (let i = 0; i < HEAD_PLANE; i += 1) {
    chw[i + 0] = (data[offset + 0] ?? 0) * inv255StdR - biasR;
    chw[HEAD_PLANE + i] = (data[offset + 1] ?? 0) * inv255StdG - biasG;
    chw[HEAD_PLANE * 2 + i] = (data[offset + 2] ?? 0) * inv255StdB - biasB;
    offset += 4;
  }

  return new ort.Tensor("float32", chw, [
    1,
    3,
    HEAD_INPUT_SIZE,
    HEAD_INPUT_SIZE,
  ]);
}

export interface UpperBodyGenderResult {
  gender: "female" | "male" | "unknown";
  genderScore: number;
}

// Classify gender from the upper 40% of a detected person box (0=Male, 1=Female)
export async function classifyUpperBodyGender(
  source: ImageBitmap | HTMLCanvasElement,
  personBox: NormalizedBox,
): Promise<UpperBodyGenderResult> {
  const session = await getHeadGenderSession();
  const inputName = session.inputNames[0] ?? "pixel_values";
  const outputName = session.outputNames[0] ?? "logits";
  const tensor = buildHeadTensor(source, personBox);
  const outputs = await runOrtSession(session, { [inputName]: tensor });
  const outputTensor = Reflect.get(outputs, outputName) as
    ort.Tensor | undefined;
  if (!outputTensor) {
    throw new Error("Head gender ONNX session returned no output tensor");
  }

  const logits = outputTensor.data as Float32Array;
  const maleLogit = logits.at(0) ?? 0;
  const femaleLogit = logits.at(1) ?? 0;
  const maxLogit = Math.max(maleLogit, femaleLogit);
  const eMale = Math.exp(maleLogit - maxLogit);
  const eFemale = Math.exp(femaleLogit - maxLogit);
  const femaleProb = eFemale / Math.max(eMale + eFemale, 1e-9);

  // Fail-safe modesty threshold: >= 0.45 female probability is flagged as female
  if (femaleProb >= 0.45) {
    return { gender: "female", genderScore: Math.max(femaleProb, 0.72) };
  }
  if (femaleProb < 0.35) {
    return { gender: "male", genderScore: 1 - femaleProb };
  }
  return { gender: "unknown", genderScore: 0.5 };
}
