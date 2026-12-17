// Smoke tests verifying all bundled ONNX models load and output expected tensor shapes.

import { describe, expect, it } from "bun:test";
import path from "node:path";
import * as ort from "onnxruntime-web";

const MODELS_DIR = path.resolve(import.meta.dirname, "..", "public", "models");

describe("bundled ONNX model inference smoke", () => {
  it("runs MobileNetV4 NSFW, YOLOv10n, and ResNet-50 head gender cleanly", async () => {
    const nsfw = await ort.InferenceSession.create(
      path.join(MODELS_DIR, "nsfw_mobilenetv4.onnx"),
    );
    const nsfwOut = await nsfw.run({
      [nsfw.inputNames[0] ?? "input"]: new ort.Tensor(
        "float32",
        new Float32Array(3 * 224 * 224),
        [3, 224, 224],
      ),
    });
    const nsfwTensor = Reflect.get(nsfwOut, nsfw.outputNames[0] ?? "output") as
      ort.Tensor | undefined;
    expect(nsfwTensor?.dims).toEqual([1, 5]);

    // Verify NMS-free YOLOv10n [1, 300, 6] output shape
    const yolo = await ort.InferenceSession.create(
      path.join(MODELS_DIR, "yolov10n.onnx"),
    );
    const yoloOut = await yolo.run({
      [yolo.inputNames[0] ?? "images"]: new ort.Tensor(
        "float32",
        new Float32Array(3 * 640 * 640),
        [1, 3, 640, 640],
      ),
    });
    const yoloTensor = Reflect.get(
      yoloOut,
      yolo.outputNames[0] ?? "output0",
    ) as ort.Tensor | undefined;
    expect(yoloTensor?.dims).toEqual([1, 300, 6]);

    const head = await ort.InferenceSession.create(
      path.join(MODELS_DIR, "gender_head.onnx"),
    );
    const headOut = await head.run({
      [head.inputNames[0] ?? "pixel_values"]: new ort.Tensor(
        "float32",
        new Float32Array(3 * 224 * 224),
        [1, 3, 224, 224],
      ),
    });
    const headTensor = Reflect.get(headOut, head.outputNames[0] ?? "logits") as
      ort.Tensor | undefined;
    expect(headTensor?.dims).toEqual([1, 2]);
  }, 20_000);
});
