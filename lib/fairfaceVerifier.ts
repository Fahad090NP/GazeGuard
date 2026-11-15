// FairFace ONNX Stage-2 gender verifier using 5-point ArcFace landmark alignment.

import * as ort from "onnxruntime-web/wasm";
import { browser } from "wxt/browser";

const FAIRFACE_INPUT_SIZE = 224;
const FAIRFACE_MEAN = [0.485, 0.456, 0.406] as const;
const FAIRFACE_STD = [0.229, 0.224, 0.225] as const;
const FAIRFACE_FEMALE_CLASS_ID = 1;

// FairFace 224x224 5-point reference landmarks (~0.25 bbox padding for hair and jawline context)
const ARCFACE_224_TEMPLATE: readonly (readonly [number, number])[] = [
  [82.26, 96.77],
  [141.49, 96.44],
  [112.04, 130.43],
  [87.72, 165.17],
  [136.75, 164.9],
];

let fairfaceSessionPromise: Promise<ort.InferenceSession> | undefined;
let alignCanvas: HTMLCanvasElement | undefined;
let alignCtx: CanvasRenderingContext2D | undefined;

function getAlignContext(): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  if (!alignCanvas || !alignCtx) {
    alignCanvas = document.createElement("canvas");
    alignCanvas.width = FAIRFACE_INPUT_SIZE;
    alignCanvas.height = FAIRFACE_INPUT_SIZE;
    const ctx = alignCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Unable to initialize 2D context for FairFace alignment");
    }
    alignCtx = ctx;
  }
  return { canvas: alignCanvas, ctx: alignCtx };
}

function getFairFaceSession(): Promise<ort.InferenceSession> {
  fairfaceSessionPromise ??= (async () => {
    const modelUrl = browser.runtime.getURL("/models/fairface.onnx");
    return ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
    });
  })().catch((error: unknown) => {
    fairfaceSessionPromise = undefined;
    throw error;
  });
  return fairfaceSessionPromise;
}

// Solve 2D similarity transform mapping 5 detected keypoints to ArcFace 224x224 template
function estimateSimilarityTransform(
  src: readonly (readonly [number, number])[],
): { a: number; b: number; tx: number; ty: number } {
  let sx = 0;
  let sy = 0;
  let dx = 0;
  let dy = 0;
  const count = src.length;

  for (let i = 0; i < count; i += 1) {
    const sPt = src.at(i);
    const dPt = ARCFACE_224_TEMPLATE.at(i);
    if (!sPt || !dPt) continue;
    sx += sPt[0];
    sy += sPt[1];
    dx += dPt[0];
    dy += dPt[1];
  }
  sx /= count;
  sy /= count;
  dx /= count;
  dy /= count;

  let numA = 0;
  let numB = 0;
  let den = 0;

  for (let i = 0; i < count; i += 1) {
    const sPt = src.at(i);
    const dPt = ARCFACE_224_TEMPLATE.at(i);
    if (!sPt || !dPt) continue;
    const xs = sPt[0] - sx;
    const ys = sPt[1] - sy;
    const xd = dPt[0] - dx;
    const yd = dPt[1] - dy;
    numA += xs * xd + ys * yd;
    numB += xs * yd - ys * xd;
    den += xs * xs + ys * ys;
  }

  const safeDen = Math.max(den, 1e-6);
  const a = numA / safeDen;
  const b = numB / safeDen;
  const tx = dx - (a * sx - b * sy);
  const ty = dy - (b * sx + a * sy);
  return { a, b, tx, ty };
}

function buildFairFaceTensor(
  sourceCanvas: HTMLCanvasElement,
  keypoints: readonly (readonly [number, number])[],
): ort.Tensor {
  const { ctx } = getAlignContext();
  const { a, b, tx, ty } = estimateSimilarityTransform(keypoints);

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "rgb(128,128,128)";
  ctx.fillRect(0, 0, FAIRFACE_INPUT_SIZE, FAIRFACE_INPUT_SIZE);
  ctx.setTransform(a, b, -b, a, tx, ty);
  ctx.drawImage(sourceCanvas, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  const { data } = ctx.getImageData(
    0,
    0,
    FAIRFACE_INPUT_SIZE,
    FAIRFACE_INPUT_SIZE,
  );
  const planeSize = FAIRFACE_INPUT_SIZE * FAIRFACE_INPUT_SIZE;
  const chw = new Float32Array(3 * planeSize);
  const [meanR, meanG, meanB] = FAIRFACE_MEAN;
  const [stdR, stdG, stdB] = FAIRFACE_STD;

  const rChannel: number[] = [];
  const gChannel: number[] = [];
  const bChannel: number[] = [];

  // Normalize RGB channels to ImageNet mean/std in CHW layout
  for (let i = 0; i < planeSize; i += 1) {
    const p = i * 4;
    rChannel.push(((data.at(p) ?? 0) / 255 - meanR) / stdR);
    gChannel.push(((data.at(p + 1) ?? 0) / 255 - meanG) / stdG);
    bChannel.push(((data.at(p + 2) ?? 0) / 255 - meanB) / stdB);
  }
  chw.set(rChannel, 0);
  chw.set(gChannel, planeSize);
  chw.set(bChannel, planeSize * 2);

  return new ort.Tensor("float32", chw, [
    1,
    3,
    FAIRFACE_INPUT_SIZE,
    FAIRFACE_INPUT_SIZE,
  ]);
}

// Verify whether an aligned face crop is female using FairFace ResNet-34 ONNX
export async function verifyFemaleWithFairFace(
  sourceCanvas: HTMLCanvasElement,
  keypoints: readonly (readonly [number, number])[],
): Promise<boolean> {
  if (keypoints.length < 5) {
    return false;
  }

  const session = await getFairFaceSession();
  const inputName = session.inputNames[0];
  if (!inputName) {
    throw new Error("FairFace ONNX session has no input tensor");
  }

  const tensor = buildFairFaceTensor(sourceCanvas, keypoints);

  // FairFace outputs gender_id with 1 for female and 0 for male
  const outputs = await session.run({ [inputName]: tensor });
  const genderTensor = outputs["gender_id"];
  if (!genderTensor) {
    return false;
  }

  const rawId = (genderTensor.data as BigInt64Array | Int32Array)[0];
  return Number(rawId) === FAIRFACE_FEMALE_CLASS_ID;
}
