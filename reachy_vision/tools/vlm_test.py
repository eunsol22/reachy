"""저장된 사진으로 물건 인식 비교: YOLO vs gemma3 (이미지 입력). Ollama가 켜져 있어야 한다.

    python tools/vlm_test.py                          # outputs/questions/*.jpg (demo.py가 질문마다 저장한 화면)
    python tools/vlm_test.py 사진폴더 --model gemma3:4b

사진마다 YOLO가 고른 물체, gemma3가 말한 이름·재질, 걸린 시간을 출력하고 outputs/vlm_test.csv로 저장한다.
보고서의 'YOLO vs 멀티모달 LLM' 비교표로 쓸 수 있다.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해

import argparse
import csv
import time
from pathlib import Path

import vlm_recognizer as vlm
import vision_assistant as va
from object_detection import load_image

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(ROOT / "outputs" / "questions"))
    ap.add_argument("--model", default=vlm.VLM_MODEL)
    args = ap.parse_args()
    vlm.VLM_MODEL = args.model
    ok, msg = vlm.status()
    if not ok:
        raise SystemExit(f"gemma3를 쓸 수 없습니다: {msg}")
    files = sorted(Path(args.folder).glob("*.jpg")) + sorted(Path(args.folder).glob("*.png"))
    if not files:
        raise SystemExit(f"{args.folder}에 사진이 없습니다. demo.py로 질문을 몇 번 하면 outputs/questions에 저장됩니다.")
    va.init_legacy()
    det = va.get_detector()
    print(f"사진 {len(files)}장, YOLO: {det.name}, VLM: {args.model}\n(첫 장은 모델 로딩 때문에 느릴 수 있음)\n")
    rows = []
    for f in files:
        img = load_image(f)
        sel = det.select(det.detect(img))
        t = sel.target
        t0 = time.perf_counter()
        r = vlm.recognize([img], t.box if t else None, timeout=180, use_cache=False)
        ms = int((time.perf_counter() - t0) * 1000)
        yolo = f"{t.name_ko} {t.conf:.2f}" if t else "(없음)"
        g = f"{r.name or '(없음)'} / {r.material} / {'확실' if r.sure else '짐작'}" + (f" / {r.other_parts}" if r.other_parts else "") if r else "실패"
        print(f"{f.name:28s} YOLO {yolo:14s} | gemma3 {g}  ({ms} ms)")
        rows.append({"file": f.name, "yolo": yolo, "gemma3_name": r.name if r else "", "material": r.material if r else "",
                     "other_parts": r.other_parts if r else "", "sure": r.sure if r else "", "ms": ms})
    out = ROOT / "outputs" / "vlm_test.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    times = [r["ms"] for r in rows[1:]] or [rows[0]["ms"]]
    print(f"\n평균 {sum(times) / len(times) / 1000:.1f}초 (첫 장 제외). 저장: {out}")


if __name__ == "__main__":
    main()
