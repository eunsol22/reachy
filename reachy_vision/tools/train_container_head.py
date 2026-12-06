"""Train a small household-container classifier on fixed YOLO image features."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from item_classifier import embed, item_crop

CLASSES = {
    "plastic bottle": {4, 5}, "glass bottle": {6},
    "can": {10, 12}, "carton": {16}, "cup": {20, 21, 22, 23, 24},
    "box": {17, 19}, "other": set(range(60)) - {4, 5, 6, 10, 12, 16, 17, 19, 20, 21, 22, 23, 24},
}
ANNOTATIONS = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
MIN_SIDE = 25 / 640
LIMIT = 105
TRASHNET_SAMPLES = {
    "can": {"metal": (38, 384, 405, 336, 300, 149, 376, 97, 303, 231, 54, 299, 359, 55, 198, 291, 101,
                      400, 130, 202, 248, 261, 242, 203)},
    "plastic bottle": {"plastic": (38, 96, 384, 5, 391, 300, 342, 376, 165, 468, 51, 94, 359, 394, 471, 331,
                                  291, 128, 334, 130, 202, 27)},
    "glass bottle": {"glass": (413, 79, 384, 405, 391, 300, 149, 229, 438, 303, 121, 29, 231, 77, 423, 480,
                              37, 268, 424, 363, 95, 114, 471, 341, 198, 128, 102, 334, 130, 366)},
    "box": {"cardboard": (149, 294, 165, 133, 341, 385, 384, 27)},
    "other": {"paper": (183, 52, 359, 168, 65, 431, 483, 157, 57, 119),
              "metal": (44, 74, 27, 342, 94, 294, 165, 394, 385, 172, 61),
              "plastic": (336, 229, 294, 35, 398, 424, 363, 102, 261)},
}


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "Reachy-course-vision/1.0"}), timeout=11) as response:
        return response.read()


def rank(value):
    return hashlib.sha256(str(value).encode("ascii")).hexdigest()


def choose(directory):
    source = directory / "annotations.json"
    if not source.exists():
        source.write_bytes(fetch(ANNOTATIONS))
    data = json.loads(source.read_bytes())
    by_image = {im["id"]: im for im in data["images"]}
    by_category = {cid: key for key, values in CLASSES.items() for cid in values}
    groups = defaultdict(dict)
    for obj in data["annotations"]:
        im = by_image[obj["image_id"]]
        if min(obj["bbox"][2:]) / max(im["width"], im["height"]) < MIN_SIDE:
            continue
        label = by_category[obj["category_id"]]
        prior = groups[label].get(im["id"])
        if prior is None or obj["area"] > prior[1]["area"]:
            groups[label][im["id"]] = (im, obj)
    examples = []
    for key in CLASSES:
        rows = sorted(groups[key].values(), key=lambda row: rank(row[0]["id"]))
        examples.extend((key, im, obj) for im, obj in rows[:LIMIT if key != "other" else LIMIT + 45])
    return examples


def load_crop(directory, entry, offline):
    label, im, obj = entry
    path = directory / "images" / f"{im['id']}.jpg"
    if offline and not path.exists():
        return None
    try:
        raw = path.read_bytes() if path.exists() else fetch(im["flickr_640_url"])
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if abs(w / h - im["width"] / im["height"]) > 0.07:
            return None
        if not path.exists():
            path.write_bytes(raw)
    except (OSError, ValueError):
        return None
    x, y, bw, bh = obj["bbox"]
    sx, sy = w / im["width"], h / im["height"]
    box = x * sx, y * sy, (x + bw) * sx, (y + bh) * sy
    return im["id"], obj["id"], label, item_crop(frame, box)


def clean_product_crops(path):
    rows = []
    with ZipFile(path) as archive:
        for label, sources in TRASHNET_SAMPLES.items():
            for family, indexes in sources.items():
                for index in indexes:
                    entry = f"dataset-resized/{family}/{family}{index}.jpg"
                    content = np.frombuffer(archive.read(entry), np.uint8)
                    frame = cv2.imdecode(content, cv2.IMREAD_COLOR)
                    h, w = frame.shape[:2]
                    # Preserve the complete product from the already centered studio photo.
                    box = (w * 0.08, h * 0.08, w * 0.92, h * 0.92)
                    rows.append((-len(rows) - 1, entry, label, item_crop(frame, box)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trashnet", type=Path, help="optional TrashNet dataset-resized.zip with reviewed studio examples")
    parser.add_argument("--offline", action="store_true", help="use annotations and photos already in cache")
    args = parser.parse_args()
    (args.cache / "images").mkdir(parents=True, exist_ok=True)
    if args.offline and not (args.cache / "annotations.json").exists():
        parser.error("--offline requires annotations.json in the cache")
    wanted = choose(args.cache)
    print("TACO selected", Counter(row[0] for row in wanted), flush=True)
    with ThreadPoolExecutor(max_workers=18) as pool:
        rows = [row for row in pool.map(lambda entry: load_crop(args.cache, entry, args.offline), wanted)
                if row is not None]
    if args.trashnet:
        extra = clean_product_crops(args.trashnet)
        rows.extend(extra)
        print("TrashNet curated training", Counter(row[2] for row in extra), flush=True)
    splits = np.array([image_id >= 0 and int(rank(image_id), 16) % 5 == 0 for image_id, _, _, _ in rows])
    y = np.array([label for _, _, label, _ in rows])
    assert set(y[~splits]) == set(CLASSES), Counter(y[~splits])
    print("Train", Counter(y[~splits]), "validation", Counter(y[splits]), flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    x = embed([crop for _, _, _, crop in rows])
    augmented = embed([cv2.rotate(row[3], cv2.ROTATE_90_CLOCKWISE)
                       for row, held_out in zip(rows, splits) if not held_out])
    classifier = LogisticRegression(C=18.0, class_weight="balanced", max_iter=300)
    classifier.fit(np.concatenate((x[~splits], augmented)), np.tile(y[~splits], 2))
    predicted = classifier.predict(x[splits])
    probabilities = classifier.predict_proba(x[splits])
    reports = []
    for row, prediction, probability in zip((item for item, test in zip(rows, splits) if test), predicted, probabilities):
        reports.append({"image_id": row[0], "annotation_id": row[1], "expected": row[2],
                        "prediction": prediction.tolist(), "score": round(float(probability.max()), 4)})
    (args.cache / "validation.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for name in classifier.classes_:
        mask = y[splits] == name
        print(name, int((predicted[mask] == name).sum()), "/", int(mask.sum()), flush=True)
    np.savez_compressed(args.output, classes=classifier.classes_, weights=classifier.coef_.astype(np.float32),
                        bias=classifier.intercept_.astype(np.float32))


if __name__ == "__main__":
    main()
