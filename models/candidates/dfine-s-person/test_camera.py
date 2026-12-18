
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.onnx"

INPUT_HEIGHT = 640
INPUT_WIDTH = 960

DEFAULT_THRESHOLD = 0.40


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D-FINE-S live camera person detection."
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (default: 0).",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Confidence threshold (default: {DEFAULT_THRESHOLD}).",
    )

    return parser.parse_args()


def preprocess(image: np.ndarray) -> np.ndarray:
    """
    Same preprocessing as the COCO evaluation:
    - BGR -> RGB
    - direct resize to 960x640
    - float32, range [0, 1]
    - HWC -> CHW
    - batch dimension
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

    for score, box in zip(scores, boxes):
        score = float(score)

        if score < threshold:
            continue

        cx, cy, width, height = map(float, box)

        x1 = (cx - width / 2.0) * image_width
        y1 = (cy - height / 2.0) * image_height
        x2 = (cx + width / 2.0) * image_width
        y2 = (cy + height / 2.0) * image_height

        x1 = int(np.clip(x1, 0, image_width))
        y1 = int(np.clip(y1, 0, image_height))
        x2 = int(np.clip(x2, 0, image_width))
        y2 = int(np.clip(y2, 0, image_height))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "score": score,
            "bbox": (x1, y1, x2, y2),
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

    print(f"Model: {MODEL_PATH}")
    print(f"Input: {input_info.name} {input_info.shape}")
    print(f"Outputs: {output_names}")
    print(f"Provider: {session.get_providers()}")
    print()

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


def draw_detections(
    image: np.ndarray,
    detections: list[dict],
) -> np.ndarray:
    output = image.copy()

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        score = detection["score"]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        label = f"Person: {score:.2f}"

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    return output


def main() -> None:
    args = parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    session = create_session()

    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        raise RuntimeError(
            f"Cannot open camera index {args.camera}"
        )

    print(f"Camera: {args.camera}")
    print(f"Confidence threshold: {args.threshold:.2f}")
    print("Press ESC to exit.")
    print()

    window_name = "D-FINE-S Person Detection"

    previous_frame_time = time.perf_counter()

    try:
        while True:
            ret, frame = camera.read()

            if not ret:
                print("Cannot read frame from camera.")
                break

            frame_height, frame_width = frame.shape[:2]

            tensor = preprocess(frame)

            inference_start = time.perf_counter()

            logits, pred_boxes = session.run(
                ["logits", "pred_boxes"],
                {"pixel_values": tensor},
            )

            inference_ms = (
                time.perf_counter() - inference_start
            ) * 1000.0

            detections = decode_detections(
                logits,
                pred_boxes,
                frame_width,
                frame_height,
                args.threshold,
            )

            current_time = time.perf_counter()

            frame_interval = current_time - previous_frame_time
            previous_frame_time = current_time

            fps = (
                1.0 / frame_interval
                if frame_interval > 0.0
                else 0.0
            )

            display = draw_detections(frame, detections)

            cv2.putText(
                display,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"Inference: {inference_ms:.1f} ms",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"Detections: {len(detections)}",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"Threshold: {args.threshold:.2f}",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            cv2.imshow(window_name, display)

            if cv2.waitKey(1) == 27:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
