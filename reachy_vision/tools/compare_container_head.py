"""Compare the previous camera path and the transfer-learning path on the same photos."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo_service
from object_detection import load_image
from tools.eval_demo import demo_frames


LABELS = {
    "Tin can": {"캔"},
    "Coffee cup": {"컵", "머그컵"},
    "Mug": {"컵", "머그컵"},
    "Bottle": {"병", "페트병", "플라스틱병", "유리병"},
    "Box": {"상자"},
    "Clothing": set(),
    "Kitchen knife": set(),
}
TACO_LABELS = {
    "can": {"캔"}, "carton": {"종이팩"}, "cup": {"컵", "머그컵"}, "box": {"상자"},
    "plastic bottle": {"병", "페트병", "플라스틱병"}, "glass bottle": {"병", "유리병"},
}


def open_images(directory, limit):
    selected = Counter()
    manifest = json.loads((directory / "manifest.json").read_bytes())
    for entry in manifest:
        label = entry["label"]
        if label not in LABELS or selected[label] >= limit:
            continue
        selected[label] += 1
        image = load_image(directory / f"{entry['id']}.jpg")
        yield "Open Images", entry["id"], label, LABELS[label], demo_frames(image, entry["xyxy"])


def taco(directory):
    annotations = json.loads((directory / "annotations.json").read_bytes())
    boxes = {ann["id"]: ann["bbox"] for ann in annotations["annotations"]}
    sizes = {im["id"]: (im["width"], im["height"]) for im in annotations["images"]}
    for row in json.loads((directory / "validation.json").read_bytes()):
        label = row["expected"]
        if label not in TACO_LABELS:
            continue
        key = row["image_id"]
        image = load_image(directory / "images" / f"{key}.jpg")
        w, h = sizes[key]
        x, y, bw, bh = boxes[row["annotation_id"]]
        xyxy = (x / w, y / h, (x + bw) / w, (y + bh) / h)
        yield "TACO validation", str(row["annotation_id"]), label, TACO_LABELS[label], demo_frames(image, xyxy)


def outcome(expected, name):
    if name is None:
        return "miss" if expected else "reject"
    return "correct" if name in expected else "wrong"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("open_images", type=Path)
    parser.add_argument("--taco-cache", type=Path)
    parser.add_argument("--limit-per-label", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    demo_service.warmup()
    assert demo_service.get_container_head() is not None, "learned model is missing"
    cases = list(open_images(args.open_images, args.limit_per_label))
    if args.taco_cache:
        cases.extend(taco(args.taco_cache))
    counts = Counter()
    ms = [[], []]
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "id", "label", "expected", "prior_name", "new_name", "prior_outcome",
                         "new_outcome", "prior_ms", "new_ms"))
        for source, key, label, expected, frames in cases:
            with patch.object(demo_service, "get_container_head", return_value=None):
                before = demo_service.answer("이거 뭐야?", frames)["data"]
            after = demo_service.answer("이거 뭐야?", frames)["data"]
            if any(data["status"] not in {"ok", "unknown", "dark"} for data in (before, after)):
                raise RuntimeError((source, key, before, after))
            names = before.get("name"), after.get("name")
            results = tuple(outcome(expected, name) for name in names)
            for mode, data, result in zip(("prior", "new"), (before, after), results):
                counts[source, label, mode, result] += 1
                ms[mode == "new"].append(data["elapsed_ms"])
            writer.writerow((source, key, label, "/".join(sorted(expected)), *names, *results,
                             before["elapsed_ms"], after["elapsed_ms"]))
    for source, label in dict.fromkeys((key[0], key[1]) for key in counts):
        values = [{outcome: counts[source, label, mode, outcome] for outcome in ("correct", "wrong", "miss", "reject")}
                  for mode in ("prior", "new")]
        print(source, label, *values)
    for mode, values in zip(("prior", "new"), ms):
        print(mode, len(values), "p50/p95 ms", np.round(np.percentile(values, (50, 95)), 2))


if __name__ == "__main__":
    main()
