"""Fetch annotated Open Images V5 or COCO 2017 validation photos."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


ANNOTATIONS = "https://storage.googleapis.com/openimages/v5/"
IMAGES = "https://open-images-dataset.s3.amazonaws.com/validation/"
COCO = "https://huggingface.co/datasets/merve/coco/resolve/main/annotations/instances_val2017.json"
GROUPS = (
    "Book", "Scissors", "Umbrella", "Bottle", "Tin can", "Coffee cup",
    "Mug", "Mobile phone", "Kitchen knife", "Box", "Clothing", "Screwdriver",
    "Hair dryer", "Pencil case", "Wine glass", "Backpack", "Spoon",
)


def cache(url, path):
    if not path.exists():
        with urlopen(url, timeout=30) as response:
            path.write_bytes(response.read())
    return path


def open_images(root, limit):
    classes = cache(ANNOTATIONS + "class-descriptions-boxable.csv", root / "classes.csv")
    with classes.open(encoding="utf-8", newline="") as file:
        labels = {key: name for key, name in csv.reader(file)}
    boxes = cache(ANNOTATIONS + "validation-annotations-bbox.csv", root / "boxes.csv")
    candidates = defaultdict(list)
    image_labels = defaultdict(Counter)
    with boxes.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            label = labels.get(row["LabelName"])
            image_id = row["ImageID"]
            if label in GROUPS:
                image_labels[image_id][label] += 1
            if label not in GROUPS or any(row[k] == "1" for k in
                                         ("IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction")):
                continue
            xyxy = [float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax")]
            x1, y1, x2, y2 = xyxy
            if max(x2 - x1, y2 - y1) < 0.18 or min(x2 - x1, y2 - y1) < 0.045:
                continue
            candidates[label].append({"id": image_id, "label": label, "xyxy": xyxy})

    entries = []
    used = set()
    for label in GROUPS:
        count = 0
        for row in sorted(candidates[label], key=lambda row: hashlib.sha256(row["id"].encode()).digest()):
            key = row["id"]
            if key in used or image_labels[key][label] != 1:
                continue
            if any(image_labels[key][other] for other in ("Book", "Scissors", "Umbrella") if other != label):
                continue
            used.add(key)
            entries.append(dict(row, url=IMAGES + key + ".jpg"))
            count += 1
            if count >= limit:
                break
    return entries


def coco(root, limit):
    data = json.loads(cache(COCO, root / "instances_val2017.json").read_bytes())
    categories = {row["id"]: row["name"] for row in data["categories"]}
    images = {row["id"]: row for row in data["images"]}
    candidates = defaultdict(list)
    labels = {"scissors": "Scissors", "umbrella": "Umbrella", "book": "Book",
              "cell phone": "Mobile phone", "toothbrush": "Toothbrush"}
    for annotation in data["annotations"]:
        label = labels.get(categories[annotation["category_id"]])
        if label is None or annotation["iscrowd"]:
            continue
        im = images[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        width, height = im["width"], im["height"]
        if max(w / width, h / height) < 0.18 or min(w / width, h / height) < 0.045:
            continue
        key = Path(im["file_name"]).stem
        xyxy = [x / width, y / height, (x + w) / width, (y + h) / height]
        candidates[label].append({"id": key, "label": label, "xyxy": xyxy,
                                  "url": im["flickr_url"].replace("http:", "https:", 1)})
    entries = []
    used = set()
    for label in labels.values():
        for row in sorted(candidates[label], key=lambda row: hashlib.sha256(row["id"].encode()).digest()):
            if row["id"] not in used:
                entries.append(row)
                used.add(row["id"])
            if sum(entry["label"] == label for entry in entries) >= limit:
                break
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=24, help="maximum photos per group")
    parser.add_argument("--coco", action="store_true", help="use the COCO 2017 validation split")
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    entries = coco(root, args.count) if args.coco else open_images(root, args.count)

    def download(row):
        key = row["id"]
        try:
            path = cache(row["url"], root / (key + ".jpg"))
            if path.stat().st_size > 0:
                return row
        except OSError as error:
            print(f"{key}: {error}")
        return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        entries = [row for row in pool.map(download, entries) if row]
    (root / "manifest.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(dict(Counter(row["label"] for row in entries)))


if __name__ == "__main__":
    main()
