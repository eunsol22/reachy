"""Hugging Face TrashBusters/combined (6클래스, 29,849장)를 클래스별 폴더로 저장한다. Colab용 (약 2GB 다운로드).

    pip install datasets
    python export_trashbusters.py --out trashbusters                 # train/validation/test 전부
    python export_trashbusters.py --out trashbusters --context real_world unknown   # 촬영 환경 골라서

데이터 카드 기준 (https://huggingface.co/datasets/TrashBusters/combined)
- 라이선스: MIT (카드 표기). 원본은 Kaggle 공개 데이터 4종을 합친 것:
  TrashNet, Recyclable and Household Waste Classification(실제 환경 사진 real_world 포함),
  Garbage Classification V2(논문 CC BY 4.0), TriCascade WasteImage.
  보고서·시연 자료에는 원본 출처를 함께 적는다.
- 클래스 이름이 TrashNet과 같다(cardboard, glass, metal, paper, plastic, trash).
- TrashNet 사진이 일부 포함되어 있으므로, 우리 TrashNet 테스트셋 정확도를 볼 때는 섞여 들어갔을 수 있다는 점을 적는다.
"""

import argparse
from collections import Counter
from pathlib import Path

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="trashbusters")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--context", nargs="*", default=[], help="image_context 필터 (real_world, default, unknown)")
    ap.add_argument("--max-per-class", type=int, default=0, help="클래스당 최대 장수 (0이면 전부)")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("TrashBusters/combined")
    out = Path(args.out)
    for split in args.splits:
        cnt = Counter()
        for i, ex in enumerate(ds[split]):
            name = ex["label_name"]
            if name not in CLASSES:
                continue
            if args.context and ex.get("image_context") not in args.context:
                continue
            if args.max_per_class and cnt[name] >= args.max_per_class:
                continue
            d = out / split / name
            d.mkdir(parents=True, exist_ok=True)
            ex["image"].convert("RGB").save(d / f"{ex.get('source_dataset', 'src')}_{i:06d}.jpg", quality=90)
            cnt[name] += 1
        print(split, dict(cnt))


if __name__ == "__main__":
    main()
