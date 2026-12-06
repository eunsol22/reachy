"""Check visually selected TrashNet bottles and cans through the demo service."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_service import answer, warmup

SAMPLES = {
    "water": ("plastic", (49, 129, 185, 353, 393, 401, 409, 425)),
    "glass": ("glass", (1, 45, 56, 67, 78, 100, 133, 155, 166, 177, 210, 221, 243, 265, 320, 397, 408)),
    "can": ("metal", (18, 69, 103, 137, 154, 188, 205, 273, 307, 358, 375)),
}


def samples(frame):
    output = []
    for dx, dy, exposure in ((6, -4, 0.94), (-7, 5, 1.04)):
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(frame, matrix, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        output.append(cv2.convertScaleAbs(shifted, alpha=exposure))
    return [*output, frame]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    warmup()
    with ZipFile(args.archive) as archive, args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "file", "name", "status", "ms"))
        counts = Counter()
        for group, (folder, indexes) in SAMPLES.items():
            for index in indexes:
                name = f"{folder}{index}.jpg"
                content = np.frombuffer(archive.read(f"dataset-resized/{folder}/{name}"), np.uint8)
                frame = cv2.resize(cv2.imdecode(content, cv2.IMREAD_COLOR), (640, 480))
                data = answer("이거 뭐야?", samples(frame))["data"]
                writer.writerow((group, name, data["name"], data["status"], data["elapsed_ms"]))
                counts[group, data["name"]] += 1
                print(group, name, data["name"], data["elapsed_ms"], flush=True)
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
