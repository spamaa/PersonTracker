
# PersonTracker - D-FINE-S confidence threshold evaluation on COCO 2017.

import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[2]

ANNOTATIONS_PATH = (
    PROJECT_DIR
    / "models"
    / "candidates"
    / "coco2017"
    / "annotations"
    / "instances_val2017.json"
)

RESULTS_PATH = SCRIPT_DIR / "results" / "coco2017_results.json"
OUTPUT_PATH = SCRIPT_DIR / "results" / "dfine_threshold_sweep.json"

PERSON_CATEGORY_ID = 1
IOU_THRESHOLDS = [0.50, 0.75]
CONFIDENCE_THRESHOLDS = [
    round(value * 0.01, 2)
    for value in range(35, 51)
]


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def convert_detections(model_data, image_ids):
    results = []

    for image in model_data["images"]:
        image_id = image_ids[image["file_name"]]

        for detection in image.get("detections", []):
            x1, y1, x2, y2 = map(
                float,
                detection["bbox_xyxy"],
            )

            width = x2 - x1
            height = y2 - y1
            score = float(detection["score"])

            if width <= 0 or height <= 0:
                continue

            results.append({
                "image_id": image_id,
                "category_id": PERSON_CATEGORY_ID,
                "bbox": [x1, y1, width, height],
                "score": score,
            })

    return results


def calculate_metrics(tp, fp, fn):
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
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    print("Loading COCO annotations...")
    coco_gt = COCO(str(ANNOTATIONS_PATH))

    model_data = load_json(RESULTS_PATH)

    coco_image_ids = {
        image["file_name"]: image["id"]
        for image in coco_gt.dataset["images"]
    }

    model_image_names = {
        image["file_name"]
        for image in model_data["images"]
    }

    if model_image_names != set(coco_image_ids):
        raise ValueError(
            "Model results do not contain exactly the COCO image set."
        )

    detections = convert_detections(
        model_data,
        coco_image_ids,
    )

    print(f"Images: {len(model_image_names)}")
    print(f"Valid detections: {len(detections)}")

    coco_dt = coco_gt.loadRes(detections)

    evaluator = COCOeval(
        coco_gt,
        coco_dt,
        iouType="bbox",
    )

    evaluator.params.catIds = [PERSON_CATEGORY_ID]
    evaluator.params.imgIds = sorted(coco_image_ids.values())

    # D-FINE-S generates up to 300 predictions per image.
    evaluator.params.maxDets = [1, 10, 300]

    evaluator.evaluate()

    iou_indices = {
        threshold: min(
            range(len(evaluator.params.iouThrs)),
            key=lambda index: abs(
                evaluator.params.iouThrs[index] - threshold
            ),
        )
        for threshold in IOU_THRESHOLDS
    }

    results = []

    for confidence_threshold in CONFIDENCE_THRESHOLDS:
        row = {
            "confidence_threshold": confidence_threshold,
            "metrics": {},
        }

        for iou_threshold, iou_index in iou_indices.items():
            tp = 0
            fp = 0
            fn = 0

            for eval_image in evaluator.evalImgs:
                if eval_image is None:
                    continue

                # Only the "all" area range is relevant.
                if eval_image["aRng"] != evaluator.params.areaRng[0]:
                    continue

                scores = eval_image["dtScores"]
                matches = eval_image["dtMatches"][iou_index]
                dt_ignore = eval_image["dtIgnore"][iou_index]
                gt_ignore = eval_image["gtIgnore"]

                selected = [
                    index
                    for index, score in enumerate(scores)
                    if score >= confidence_threshold
                ]

                image_tp = sum(
                    1
                    for index in selected
                    if matches[index] > 0 and not dt_ignore[index]
                )

                image_fp = sum(
                    1
                    for index in selected
                    if matches[index] == 0 and not dt_ignore[index]
                )

                image_gt = sum(
                    1 for ignored in gt_ignore if not ignored
                )

                tp += image_tp
                fp += image_fp
                fn += image_gt - image_tp

            row["metrics"][str(iou_threshold)] = calculate_metrics(
                tp,
                fp,
                fn,
            )

        results.append(row)

    output = {
        "dataset": "COCO 2017 Validation",
        "model": "D-FINE-S",
        "images": len(model_image_names),
        "iou_thresholds": IOU_THRESHOLDS,
        "confidence_thresholds": CONFIDENCE_THRESHOLDS,
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print()
    print("=" * 90)
    print(
        f"{'Conf.':>6} "
        f"{'IoU':>5} "
        f"{'TP':>8} "
        f"{'FP':>8} "
        f"{'FN':>8} "
        f"{'Precision':>11} "
        f"{'Recall':>9} "
        f"{'F1':>9}"
    )
    print("=" * 90)

    for row in results:
        for iou_threshold in IOU_THRESHOLDS:
            metrics = row["metrics"][str(iou_threshold)]

            print(
                f"{row['confidence_threshold']:>6.2f} "
                f"{iou_threshold:>5.2f} "
                f"{metrics['TP']:>8} "
                f"{metrics['FP']:>8} "
                f"{metrics['FN']:>8} "
                f"{metrics['precision']:>11.4f} "
                f"{metrics['recall']:>9.4f} "
                f"{metrics['f1']:>9.4f}"
            )

    print()
    print(f"Saved results: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
