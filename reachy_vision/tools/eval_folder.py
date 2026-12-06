"""사진 폴더로 분리배출 인식을 한꺼번에 평가한다 (카메라·리치·Ollama 없이).

폴더 구조: <root>/<재질>/*.jpg   재질 = cardboard, glass, metal, paper, plastic, trash
(collect_images.py로 찍은 data/webcam 폴더를 그대로 쓸 수 있다)

    python tools/eval_folder.py --root data/webcam
    python tools/eval_folder.py --root data/webcam --per-class 30 --csv outputs/eval_webcam.csv

출력:
- 상태 비율: ok(확실하게 안내) / uncertain(확실하지 않다고 말하고 안내) / mixed / unclear(다시 보여 달라고 함) …
- 재질 정답률: 안내한 것 중 최종 재질(물체 사전확률과 결합한 뒤)이 폴더 재질과 같은 비율
  (plastic 폴더의 비닐류, trash 폴더의 비닐류·재활용 어려움은 정답으로 본다)
- 틀리게 안내한 비율: 확실하다고(ok) 말했는데 재질이 틀린 비율 ← 시연에서 가장 피해야 하는 것
- 탐지 이름 상위 목록
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해

import argparse
import collections
import csv
import random
import time
from pathlib import Path

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
OK_MATERIAL = {"cardboard": {"cardboard", "paper"}, "paper": {"paper", "cardboard"}, "glass": {"glass"},
               "metal": {"metal"}, "plastic": {"plastic"}, "trash": {"trash"}}
VINYL = {"비닐류", "과자 봉지", "비닐봉지", "사탕 껍질", "랩"}


def judge(label: str, data: dict) -> bool | None:
    """안내한 재질이 맞았는지. 안내하지 않았으면 None."""
    st = data.get("status")
    if st not in ("ok", "uncertain"):
        return None
    final = (data.get("material") or {}).get("final", {}).get("class")
    item = (data.get("item") or {}).get("name", "")
    if item in VINYL or data.get("item", {}).get("category") == "비닐류":
        return label in ("plastic", "trash")
    if data.get("item", {}).get("category") == "품목사전":
        return None          # 품목 사전 안내는 재질 판단이 아니라서 따로 센다
    return final in OK_MATERIAL[label]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--per-class", type=int, default=0, help="재질별 최대 장수 (0이면 전부)")
    ap.add_argument("--files", help="평가할 파일 목록 JSON (예: training/results/.../splits.json의 test)")
    ap.add_argument("--csv")
    ap.add_argument("--detector", default=None, help="예: hybrid, yoloe_household_s.pt")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--retriever", default="embed")
    args = ap.parse_args()

    import recycling_assistant as ra
    from object_detection import load_image

    ra.init_legacy(retriever=args.retriever, use_llm=False, detector_model=args.detector)
    root = Path(args.root)
    files = []
    if args.files:
        import json
        key = "test"
        fl = json.load(open(args.files))[key]
        files = [(Path(f).parent.name, Path(f)) for f in fl]
    else:
        for c in CLASSES:
            fs = sorted((root / c).glob("*.jpg")) + sorted((root / c).glob("*.png"))
            if args.per_class:
                random.Random(0).shuffle(fs)
                fs = fs[:args.per_class]
            files += [(c, f) for f in fs]
    if not files:
        raise SystemExit(f"{root}/<재질>/*.jpg 사진이 없습니다.")

    rows, t_all = [], 0.0
    status = collections.Counter()
    per = collections.defaultdict(lambda: collections.Counter())
    names = collections.Counter()
    for label, f in files:
        img = load_image(f)
        if img is None:
            continue
        t0 = time.perf_counter()
        r = ra.handle_legacy("이거 어떻게 버려?", [img])
        t_all += time.perf_counter() - t0
        d = r["data"]
        ok = judge(label, d)
        st = d.get("status")
        status[st] += 1
        per[label][st] += 1
        per[label]["right" if ok else ("wrong" if ok is False else "skip")] += 1
        if ok is False and st == "ok":
            per[label]["wrong_sure"] += 1
        names[(d.get("yolo") or {}).get("name_en") or "-"] += 1
        rows.append(dict(file=str(f), label=label, status=st, yolo=(d.get("yolo") or {}).get("name_en"),
                         final=(d.get("material") or {}).get("final", {}).get("class"),
                         item=(d.get("item") or {}).get("name"), correct=ok, speech=r["speech"]))
        if not args.quiet:
            print(f"{label:9s} {st:9s} {str(rows[-1]['yolo']):18s} {str(rows[-1]['final']):9s} {'O' if ok else ('X' if ok is False else '-')} {r['speech'][:60]}")

    n = len(rows)
    answered = [r for r in rows if r["correct"] is not None]
    right = sum(1 for r in answered if r["correct"])
    wrong_sure = sum(1 for r in rows if r["correct"] is False and r["status"] == "ok")
    print(f"\n사진 {n}장, 평균 {t_all / max(n, 1) * 1000:.0f}ms/장")
    print("상태:", {k: f"{v / n:.0%}" for k, v in status.most_common()})
    print(f"안내한 것 중 재질 정답률: {right}/{len(answered)} = {right / max(len(answered), 1):.1%}")
    print(f"확실하다고 했는데 틀림: {wrong_sure}/{n} = {wrong_sure / max(n, 1):.1%}")
    print("재질별: ", {c: f"정답 {per[c]['right']} 오답 {per[c]['wrong']} 확신오답 {per[c]['wrong_sure']} 다시요청 {per[c]['unclear']}"
                     for c in CLASSES if per[c]})
    print("탐지 이름 상위:", names.most_common(10))
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("저장:", args.csv)


if __name__ == "__main__":
    main()
