"""TrashNet 사진에서 물체 마스크를 미리 만든다 (배경 합성 증강용). GrabCut, 1장 약 0.3초.

    python make_masks.py --data dataset-resized --out masks --workers 4

TrashNet은 흰 판 위에서 찍은 사진이라 그대로 학습하면 '흰 배경 + 물체'에 맞춰진다.
웹캠에서는 물체 뒤에 방·옷·손이 보이므로, 물체만 오려 다양한 배경 위에 붙여 학습한다(train_waste.py --bg-dir).
가장자리 4% 안쪽 사각형을 초기값으로 주는 GrabCut → 가장 큰 덩어리 → 구멍 메우기.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np


def grab_mask(img: np.ndarray) -> np.ndarray | None:
    small = cv2.resize(img, (256, 192))
    h, w = small.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.04), int(h * 0.04), int(w * 0.92), int(h * 0.92))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    m = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[big, cv2.CC_STAT_AREA] < 0.02 * h * w:
        return None
    m = (lbl == big).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    return cv2.resize(filled, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


def work(args):
    src, dst = args
    if dst.exists():
        return 1
    img = cv2.imread(str(src))
    m = grab_mask(img) if img is not None else None
    if m is None:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), m)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset-resized")
    ap.add_argument("--out", default="masks")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    jobs = [(p, out / p.parent.name / (p.stem + ".png")) for p in sorted(data.glob("*/*.jpg"))]
    with Pool(args.workers) as pool:
        ok = sum(pool.imap_unordered(work, jobs, chunksize=8))
    print(f"마스크 {ok}/{len(jobs)}장 -> {out}")


if __name__ == "__main__":
    main()
