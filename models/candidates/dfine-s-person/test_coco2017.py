
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parents[2]

MODEL_PATH = BASE_DIR / "model.onnx"

DATASET_DIR = PROJECT_DIR / "models" / "candidates" / "coco2017"
IMAGE_DIR = DATASET_DIR / "val2017"

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_PATH = OUTPUT_DIR / "coco2017_results.json"

INPUT_HEIGHT = 640
INPUT_WIDTH = 960

# Keep low confidence detections for later threshold evaluation.
DEFAULT_THRESHOLD = 0.001

WARMUP_RUNS = 5
PROGRESS_INTERVAL = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D-FINE-S Person ONNX inference on COCO 2017 Validation."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum confidence threshold (default: {DEFAULT_THRESHOLD}).",
    )

    return parser.parse_args()


def preprocess(image: np.ndarray) -> np.ndarray:
    """
    Preprocessing according to the model card:
    - BGR -> RGB
    - direct resize to 960x640
    - float32, range [0, 1]
    - HWC -> CHW
    - batch dimension

    No letterboxing and no mean/std normalization.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(
        rgb,
        (INPUT_WIDTH, INPUT_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )

    tensor = resized.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)

    return np.ascontiguousarray(tensor, dtype=np.float32)


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-values))


def decode_detections(
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    image_width: int,
    image_height: int,
    threshold: float,
) -> list[dict]:
    scores = sigmoid(logits[0, :, 0])
    boxes = pred_boxes[0]

    detections = []

    for index, (score, box) in enumerate(zip(scores, boxes)):
        score = float(score)

        if score < threshold:
            continue

        cx, cy, width, height = map(float, box)

        x1 = (cx - width / 2.0) * image_width
        y1 = (cy - height / 2.0) * image_height
        x2 = (cx + width / 2.0) * image_width
        y2 = (cy + height / 2.0) * image_height

        x1 = float(np.clip(x1, 0, image_width))
        y1 = float(np.clip(y1, 0, image_height))
        x2 = float(np.clip(x2, 0, image_width))
        y2 = float(np.clip(y2, 0, image_height))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "query_index": index,
            "score": score,
            "bbox_xyxy": [
                round(x1, 2),
                round(y1, 2),
                round(x2, 2),
                round(y2, 2),
            ],
        })

    # D-FINE is query-based. No NMS is applied.
    return detections


def create_session() -> ort.InferenceSession:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    input_info = session.get_inputs()[0]
    output_names = [item.name for item in session.get_outputs()]

    print(f"Input: {input_info.name} {input_info.shape}")
    print(f"Outputs: {output_names}")

    if input_info.name != "pixel_values":
        raise RuntimeError(
            f"Unexpected input name: {input_info.name}"
        )

    if input_info.shape != [1, 3, INPUT_HEIGHT, INPUT_WIDTH]:
        raise RuntimeError(
            f"Unexpected input shape: {input_info.shape}"
        )

    if not {"logits", "pred_boxes"}.issubset(output_names):
        raise RuntimeError(
            f"Unexpected output names: {output_names}"
        )

    return session


def main() -> None:
    args = parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError(
            f"No JPG images found in: {IMAGE_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Images: {len(image_paths)}")
    print(f"Model: {MODEL_PATH}")
    print(f"Image directory: {IMAGE_DIR}")
    print(f"Minimum confidence: {args.threshold:.3f}")
    print(f"Warm-up runs: {WARMUP_RUNS}")
    print()

    session = create_session()

    results = []
    inference_times = []

    for image_index, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        image_height, image_width = image.shape[:2]
        tensor = preprocess(image)

        # Warm-up on the first image; exclude it from measurements.
        if image_index == 1:
            for _ in range(WARMUP_RUNS):
                session.run(
                    ["logits", "pred_boxes"],
                    {"pixel_values": tensor},
                )

        start = time.perf_counter()

        logits, pred_boxes = session.run(
            ["logits", "pred_boxes"],
            {"pixel_values": tensor},
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        inference_times.append(elapsed_ms)

        detections = decode_detections(
            logits,
            pred_boxes,
            image_width,
            image_height,
            args.threshold,
        )

        results.append({
            "file_name": image_path.name,
            "image_width": image_width,
            "image_height": image_height,
            "inference_ms": round(elapsed_ms, 3),
            "detection_count": len(detections),
            "detections": detections,
        })

        if (
            image_index % PROGRESS_INTERVAL == 0
            or image_index == len(image_paths)
        ):
            print(
                f"Progress: {image_index}/{len(image_paths)} "
                f"({image_index / len(image_paths) * 100.0:.1f}%)"
            )

    times = np.asarray(inference_times, dtype=np.float64)

    summary = {
        "model": str(MODEL_PATH),
        "provider": "CPUExecutionProvider",
        "input_shape": [1, 3, INPUT_HEIGHT, INPUT_WIDTH],
        "preprocessing": {
            "color": "RGB",
            "resize": [INPUT_WIDTH, INPUT_HEIGHT],
            "resize_mode": "direct",
            "scale": "1/255",
            "normalization": False,
        },
        "threshold": args.threshold,
        "warmup_runs": WARMUP_RUNS,
        "image_count": len(results),
        "total_detections": sum(
            item["detection_count"] for item in results
        ),
        "timing": {
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "mean_fps": float(1000.0 / np.mean(times)),
            "total_inference_seconds": float(np.sum(times) / 1000.0),
        },
        "images": results,
    }

    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("========== SUMMARY ==========")
    print(f"Images:          {len(results)}")
    print(f"Detections:      {summary['total_detections']}")
    print(f"Mean:            {summary['timing']['mean_ms']:.2f} ms")
    print(f"Median:          {summary['timing']['median_ms']:.2f} ms")
    print(f"P95:             {summary['timing']['p95_ms']:.2f} ms")
    print(f"Mean FPS:        {summary['timing']['mean_fps']:.2f}")
    print(
        "Total inference: "
        f"{summary['timing']['total_inference_seconds']:.1f} s"
    )
    print(f"JSON:            {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
