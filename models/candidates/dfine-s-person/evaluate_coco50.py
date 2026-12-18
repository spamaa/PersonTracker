from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parents[2]

DATASET_DIR = PROJECT_DIR / "models" / "candidates" / "coco2017"
MANIFEST_PATH = DATASET_DIR / "sample50" / "manifest.json"
RESULTS_PATH = BASE_DIR / "results" / "results.json"

CONFIDENCE_THRESHOLDS = [
    0.25,
    0.35,
    0.50,
    0.65,
    0.75,
]

IOU_THRESHOLD = 0.50
IOU_THRESHOLDS = np.arange(0.50, 0.951, 0.05)


def image_id(image: dict) -> int:
    if "id" in image:
        return int(image["id"])
    if "image_id" in image:
        return int(image["image_id"])
    raise KeyError("Image has no id/image_id field.")


def bbox_xywh_to_xyxy(bbox: list) -> tuple:
    x, y, width, height = map(float, bbox)
    return x, y, x + width, y + height


def iou_xyxy(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0.0:
        return 0.0

    return intersection / union


def crowd_overlap(detection: tuple, crowd: tuple) -> float:
    """
    COCO crowd matching uses intersection / detection area,
    not ordinary IoU.
    """
    dx1, dy1, dx2, dy2 = detection
    cx1, cy1, cx2, cy2 = crowd

    ix1 = max(dx1, cx1)
    iy1 = max(dy1, cy1)
    ix2 = min(dx2, cx2)
    iy2 = min(dy2, cy2)

    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    detection_area = max(0.0, dx2 - dx1) * max(0.0, dy2 - dy1)

    if detection_area <= 0.0:
        return 0.0

    return intersection / detection_area


def load_data(results_path: Path = RESULTS_PATH):
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    results = json.loads(
        results_path.read_text(encoding="utf-8")
    )
    
    images_by_name = {
        image["file_name"]: image
        for image in manifest["images"]
    }

    groups_by_id = {
        image_id(image): image["group"]
        for image in manifest["images"]
    }

    ground_truth = defaultdict(list)

    for annotation in manifest["annotations"]:
        if annotation.get("category_id") != 1:
            continue

        bbox = bbox_xywh_to_xyxy(annotation["bbox"])

        ground_truth[int(annotation["image_id"])].append({
            "bbox": bbox,
            "iscrowd": bool(annotation.get("iscrowd", 0)),
            "ignore": bool(annotation.get("ignore", 0)),
        })

    predictions = defaultdict(list)

    for image_result in results["images"]:
        filename = image_result["file_name"]

        if filename not in images_by_name:
            raise RuntimeError(
                f"Image missing from manifest: {filename}"
            )

        current_id = image_id(images_by_name[filename])

        for detection in image_result["detections"]:
            predictions[current_id].append({
                "bbox": tuple(detection["bbox_xyxy"]),
                "score": float(detection["score"]),
            })

    return groups_by_id, ground_truth, predictions


def match_image(
    detections: list,
    annotations: list,
    threshold: float,
) -> tuple:
    """
    Match detections to regular GT objects first.
    Crowd annotations can absorb multiple detections.
    """
    regular_gt = [
        item for item in annotations
        if not item["iscrowd"] and not item["ignore"]
    ]

    crowd_gt = [
        item for item in annotations
        if item["iscrowd"] or item["ignore"]
    ]

    matched = set()
    true_positive = 0
    false_positive = 0
    ignored = 0

    ordered = sorted(
        detections,
        key=lambda item: item["score"],
        reverse=True,
    )

    for detection in ordered:
        best_index = -1
        best_iou = threshold

        for index, annotation in enumerate(regular_gt):
            if index in matched:
                continue

            overlap = iou_xyxy(
                detection["bbox"],
                annotation["bbox"],
            )

            if overlap >= best_iou:
                best_iou = overlap
                best_index = index

        if best_index >= 0:
            matched.add(best_index)
            true_positive += 1
            continue

        crowd_match = any(
            crowd_overlap(
                detection["bbox"],
                annotation["bbox"],
            ) >= threshold
            for annotation in crowd_gt
        )

        if crowd_match:
            ignored += 1
        else:
            false_positive += 1

    false_negative = len(regular_gt) - len(matched)

    return true_positive, false_positive, false_negative, ignored


def calculate_metrics(
    groups_by_id: dict,
    ground_truth: dict,
    predictions: dict,
    threshold: float,
    selected_ids: set | None = None,
) -> dict:
    tp = fp = fn = ignored = 0

    image_ids = set(groups_by_id)

    if selected_ids is not None:
        image_ids &= selected_ids

    for current_id in image_ids:
        detections = [
            item for item in predictions[current_id]
            if item["score"] >= threshold
        ]

        current = match_image(
            detections,
            ground_truth[current_id],
            threshold=IOU_THRESHOLD,
        )

        tp += current[0]
        fp += current[1]
        fn += current[2]
        ignored += current[3]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "ignored": ignored,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def calculate_ap(
    ground_truth: dict,
    predictions: dict,
    image_ids: set,
    iou_threshold: float,
) -> float:
    """
    101-point interpolated AP.
    One class: person.
    """
    total_gt = sum(
        1
        for current_id in image_ids
        for item in ground_truth[current_id]
        if not item["iscrowd"] and not item["ignore"]
    )

    if total_gt == 0:
        return float("nan")

    ordered_predictions = []

    for current_id in image_ids:
        for detection in predictions[current_id]:
            ordered_predictions.append((
                detection["score"],
                current_id,
                detection["bbox"],
            ))

    ordered_predictions.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    matched = {
        current_id: set()
        for current_id in image_ids
    }

    tp_values = []
    fp_values = []

    for score, current_id, detection_bbox in ordered_predictions:
        annotations = ground_truth[current_id]

        regular_gt = [
            item for item in annotations
            if not item["iscrowd"] and not item["ignore"]
        ]

        crowd_gt = [
            item for item in annotations
            if item["iscrowd"] or item["ignore"]
        ]

        best_index = -1
        best_iou = iou_threshold

        for index, annotation in enumerate(regular_gt):
            if index in matched[current_id]:
                continue

            overlap = iou_xyxy(
                detection_bbox,
                annotation["bbox"],
            )

            if overlap >= best_iou:
                best_iou = overlap
                best_index = index

        if best_index >= 0:
            matched[current_id].add(best_index)
            tp_values.append(1)
            fp_values.append(0)
            continue

        crowd_match = any(
            crowd_overlap(
                detection_bbox,
                annotation["bbox"],
            ) >= iou_threshold
            for annotation in crowd_gt
        )

        if crowd_match:
            # Ignore detection: it does not enter TP/FP arrays.
            continue

        tp_values.append(0)
        fp_values.append(1)

    if not tp_values:
        return 0.0

    tp_cumulative = np.cumsum(tp_values)
    fp_cumulative = np.cumsum(fp_values)

    recall = tp_cumulative / total_gt
    precision = tp_cumulative / (
        tp_cumulative + fp_cumulative
    )

    interpolated = []

    for recall_level in np.linspace(0.0, 1.0, 101):
        valid = precision[recall >= recall_level]

        interpolated.append(
            float(np.max(valid)) if len(valid) else 0.0
        )

    return float(np.mean(interpolated))



def main():
    parser = argparse.ArgumentParser(
        description="Evaluate person detection results on COCO sample50."
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_PATH,
        help="Path to inference results JSON.",
    )

    args = parser.parse_args()
    results_path = args.results.resolve()

    if not results_path.is_file():
        raise FileNotFoundError(
            f"Results file not found: {results_path}"
        )

    groups_by_id, ground_truth, predictions = load_data(results_path)
    
    all_ids = set(groups_by_id)

    print(f"Images: {len(all_ids)}")
    print(f"IoU threshold: {IOU_THRESHOLD:.2f}")
    print()

    print("========== CONFIDENCE THRESHOLD SWEEP ==========")

    print(
        f"{'Threshold':>10s} "
        f"{'TP':>5s} "
        f"{'FP':>5s} "
        f"{'FN':>5s} "
        f"{'Precision':>11s} "
        f"{'Recall':>9s} "
        f"{'F1':>9s}"
    )

    sweep_results = []

    for confidence_threshold in CONFIDENCE_THRESHOLDS:
        result = calculate_metrics(
            groups_by_id,
            ground_truth,
            predictions,
            confidence_threshold,
        )

        sweep_results.append({
            "confidence_threshold": confidence_threshold,
            **result,
        })

        print(
            f"{confidence_threshold:10.2f} "
            f"{result['TP']:5d} "
            f"{result['FP']:5d} "
            f"{result['FN']:5d} "
            f"{result['precision']:11.4f} "
            f"{result['recall']:9.4f} "
            f"{result['f1']:9.4f}"
        )

    best_f1 = max(
        sweep_results,
        key=lambda item: item["f1"],
    )

    print()
    print("========== BEST F1 ==========")
    print(
        f"Threshold: {best_f1['confidence_threshold']:.2f}"
    )
    print(f"Precision: {best_f1['precision']:.4f}")
    print(f"Recall:    {best_f1['recall']:.4f}")
    print(f"F1:        {best_f1['f1']:.4f}")

    output_path = results_path.parent / "threshold_sweep.json"

    output_path.write_text(
        json.dumps(sweep_results, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
