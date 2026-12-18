
# PersonTracker - COCO 2017 Validation evaluation using official COCOeval.

import json
import math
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

RESULTS_DIR = SCRIPT_DIR / "results"

DFINE_RESULTS_PATH = RESULTS_DIR / "coco2017_results.json"
OUTPUT_PATH = RESULTS_DIR / "coco2017_evaluation.json"

PERSON_CATEGORY_ID = 1
EXPECTED_IMAGE_COUNT = 5000


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_images(
    model_name: str,
    model_data: dict,
    coco_gt: COCO,
) -> dict:
    model_images = model_data.get("images")

    if not isinstance(model_images, list):
        raise ValueError(
            f"{model_name}: JSON field 'images' must be a list."
        )

    if len(model_images) != EXPECTED_IMAGE_COUNT:
        raise ValueError(
            f"{model_name}: expected {EXPECTED_IMAGE_COUNT} images, "
            f"found {len(model_images)}."
        )

    coco_images = {
        image["file_name"]: image["id"]
        for image in coco_gt.dataset["images"]
    }

    if len(coco_images) != EXPECTED_IMAGE_COUNT:
        raise ValueError(
            "Unexpected number of images in COCO annotations: "
            f"{len(coco_images)}."
        )

    image_ids = {}
    duplicates = set()
    unknown = set()

    for image in model_images:
        file_name = image.get("file_name")

        if not isinstance(file_name, str):
            raise ValueError(
                f"{model_name}: image without a valid file_name."
            )

        if file_name in image_ids:
            duplicates.add(file_name)

        if file_name not in coco_images:
            unknown.add(file_name)
        else:
            image_ids[file_name] = coco_images[file_name]

    if duplicates:
        raise ValueError(
            f"{model_name}: duplicate filenames: "
            f"{sorted(duplicates)[:5]}"
        )

    if unknown:
        raise ValueError(
            f"{model_name}: unknown filenames: "
            f"{sorted(unknown)[:5]}"
        )

    missing = set(coco_images) - set(image_ids)

    if missing:
        raise ValueError(
            f"{model_name}: missing {len(missing)} COCO images. "
            f"Examples: {sorted(missing)[:5]}"
        )

    return image_ids


def convert_detections(
    model_name: str,
    model_data: dict,
    image_ids: dict,
) -> tuple[list, int]:
    coco_detections = []
    invalid_boxes = 0

    for image in model_data["images"]:
        file_name = image["file_name"]
        image_id = image_ids[file_name]

        detections = image.get("detections", [])

        if not isinstance(detections, list):
            raise ValueError(
                f"{model_name}: detections must be a list "
                f"for {file_name}."
            )

        for detection in detections:
            bbox_xyxy = detection.get("bbox_xyxy")
            score = detection.get("score")

            if (
                not isinstance(bbox_xyxy, list)
                or len(bbox_xyxy) != 4
            ):
                raise ValueError(
                    f"{model_name}: invalid bbox format "
                    f"for {file_name}."
                )

            x1, y1, x2, y2 = map(float, bbox_xyxy)
            score = float(score)

            values = [x1, y1, x2, y2, score]

            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"{model_name}: non-finite detection value "
                    f"for {file_name}."
                )

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"{model_name}: invalid confidence score "
                    f"for {file_name}: {score}"
                )

            width = x2 - x1
            height = y2 - y1

            if width <= 0.0 or height <= 0.0:
                invalid_boxes += 1
                continue

            coco_detections.append({
                "image_id": image_id,
                "category_id": PERSON_CATEGORY_ID,
                "bbox": [x1, y1, width, height],
                "score": score,
            })

    return coco_detections, invalid_boxes


def create_detection_api(
    coco_gt: COCO,
    detections: list,
) -> COCO:
    if detections:
        return coco_gt.loadRes(detections)

    coco_dt = COCO()
    coco_dt.dataset = {
        "images": coco_gt.dataset["images"],
        "categories": coco_gt.dataset["categories"],
        "annotations": [],
    }
    coco_dt.createIndex()

    return coco_dt


def evaluate_model(
    model_name: str,
    results_path: Path,
    coco_gt: COCO,
) -> dict:
    print()
    print("=" * 60)
    print(f"Evaluating: {model_name}")
    print("=" * 60)

    model_data = load_json(results_path)

    image_ids = validate_images(
        model_name,
        model_data,
        coco_gt,
    )

    detections, invalid_boxes = convert_detections(
        model_name,
        model_data,
        image_ids,
    )

    print(f"Images:         {len(image_ids)}")
    print(f"Detections:     {len(detections)}")
    print(f"Invalid boxes:  {invalid_boxes}")

    coco_dt = create_detection_api(
        coco_gt,
        detections,
    )

    evaluator = COCOeval(
        coco_gt,
        coco_dt,
        iouType="bbox",
    )

    evaluator.params.catIds = [PERSON_CATEGORY_ID]
    evaluator.params.imgIds = sorted(image_ids.values())

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats

    metrics = {
        "images": len(image_ids),
        "detections": len(detections),
        "invalid_boxes": invalid_boxes,
        "AP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "AP_small": float(stats[3]),
        "AP_medium": float(stats[4]),
        "AP_large": float(stats[5]),
        "AR1": float(stats[6]),
        "AR10": float(stats[7]),
        "AR100": float(stats[8]),
        "AR_small": float(stats[9]),
        "AR_medium": float(stats[10]),
        "AR_large": float(stats[11]),
    }

    return metrics


def main():
    print("Loading COCO 2017 Validation annotations...")
    coco_gt = COCO(str(ANNOTATIONS_PATH))

    print(f"COCO images: {len(coco_gt.dataset['images'])}")

    if len(coco_gt.dataset["images"]) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Unexpected number of COCO validation images."
        )

    metrics = evaluate_model(
        "D-FINE-S",
        DFINE_RESULTS_PATH,
        coco_gt,
    )

    output = {
        "dataset": "COCO 2017 Validation",
        "image_count": EXPECTED_IMAGE_COUNT,
        "category": "person",
        "category_id": PERSON_CATEGORY_ID,
        "evaluation": "COCOeval",
        "iou_thresholds": "0.50:0.05:0.95",
        "results": {
            "D-FINE-S": metrics,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print()
    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(
        f"{'Model':<12}"
        f"{'AP':>10}"
        f"{'AP50':>10}"
        f"{'AP75':>10}"
        f"{'AR100':>10}"
    )

    print(
        f"{'D-FINE-S':<12}"
        f"{metrics['AP']:>10.4f}"
        f"{metrics['AP50']:>10.4f}"
        f"{metrics['AP75']:>10.4f}"
        f"{metrics['AR100']:>10.4f}"
    )

    print()
    print(f"Saved evaluation: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
