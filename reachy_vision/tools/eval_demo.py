"""Evaluate the actual vision and disposal service using annotated validation photos."""

from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_service import answer, warmup
from object_detection import load_image


EXPECTED = {
    "Book": ("책",), "Scissors": ("가위",), "Umbrella": ("우산",),
    "Mobile phone": ("휴대폰",), "Toothbrush": ("칫솔",), "Hair dryer": ("헤어드라이어",),
    "Bottle": ("병", "페트병"), "Water bottle": ("페트병",), "Glass bottle": ("병",),
    "Coffee cup": ("컵", "머그컵"), "Mug": ("컵", "머그컵"), "Tin can": ("캔",),
    "Box": ("상자",), "Backpack": ("백팩", "가방"), "Spoon": ("숟가락",),
    "Wine glass": ("와인잔", "컵"),
}


def demo_frames(image, xyxy):
    """Frame the annotated target as if a presenter had placed it in the center."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (v * length for v, length in zip(xyxy, (w, h, w, h)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * 2.12
    output = []
    for dx, dy, zoom, exposure in ((-0.04, 0.02, 1.04, 0.91), (0.02, -0.04, 0.96, 1.05),
                                    (0.0, 0.0, 1.0, 1.0)):
        scale = 480 / (side * zoom)
        transform = np.array([[scale, 0, 320 - (cx + dx * side) * scale],
                              [0, scale, 240 - (cy + dy * side) * scale]], dtype=np.float32)
        frame = cv2.warpAffine(image, transform, (640, 480), borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(108, 108, 108))
        output.append(cv2.convertScaleAbs(frame, alpha=exposure))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--question", default="이거 뭐야?")
    args = parser.parse_args()
    entries = json.loads((args.directory / "manifest.json").read_bytes())
    if not entries:
        parser.error("no evaluation photos")
    warmup()
    groups = defaultdict(Counter)
    timings = []
    rows = []
    for entry in entries:
        image = load_image(args.directory / (entry["id"] + ".jpg"))
        if image is None:
            raise ValueError(f"missing image: {entry['id']}")
        expected = EXPECTED.get(entry["label"], ())
        result = answer(args.question, demo_frames(image, entry["xyxy"]))
        actual = result["data"]["name"]
        status = result["data"]["status"]
        if status not in {"ok", "unknown", "dark", "unsupported"}:
            raise RuntimeError(result)
        if actual is None:
            outcome = "miss" if expected else "reject"
        else:
            outcome = "correct" if actual in expected else "wrong"
        groups[entry["label"]][outcome] += 1
        timings.append(result["data"]["elapsed_ms"])
        rows.append([entry["id"], entry["label"], "/".join(expected), actual, outcome, timings[-1]])
    for group, scores in groups.items():
        print(f"{group:16s} {dict(scores)}", flush=True)
    print(f"n={len(timings)}, p50={np.median(timings):.0f} ms, p95={np.percentile(timings, 95):.0f} ms")
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "label", "expected", "actual", "outcome", "ms"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
