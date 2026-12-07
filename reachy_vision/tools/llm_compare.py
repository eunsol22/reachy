"""LLM 답변 테스트와 모델 비교. Ollama 앱이 켜져 있어야 한다.

    python tools/llm_compare.py                         # 자동 선택된 모델로 질문 14개 → LLM 답 / 카드 답 비교
    python tools/llm_compare.py --model gemma3:4b
    python tools/llm_compare.py --compare qwen3.5:4b,gemma3:4b,exaone3.5:2.4b   # 모델 여러 개 비교 → 표

받아 둔 모델만 비교된다 (없으면 'ollama pull 모델이름').
결과는 outputs/llm_compare.csv에도 저장된다. 보고서에 넣을 표로 쓸 수 있다.

표 보는 법
- 통과율: LLM 답이 검증(근거에 없는 장소·숫자, 다른 품목 이름, 영어 등)을 통과한 비율. 떨어지면 카드로 답한다.
- 평균 시간: 첫 질문(모델 로딩)은 빼고 잰다.
- 답을 직접 읽어 보고 가장 자연스러운 모델을 answer_generator.PREFERRED_MODELS 맨 앞에 두거나
  RECYCLE_LLM 환경변수로 지정한다 (예: set RECYCLE_LLM=gemma3:4b).
"""


import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해
import argparse
import csv
import time
from pathlib import Path

import answer_generator as ag
from item_rules import infer_item, item_from_text
from rag_retriever import Retriever

# (질문, 카메라 결과 흉내: (YOLO 이름, 재질) 또는 None=질문 속 이름, 인식 상태)
CASES = [
    ("이거 어떻게 버려?", ("bottle", "plastic"), "sure"),
    ("이거 분리수거 어떻게 해?", ("can", "metal"), "uncertain"),
    ("이거 어떻게 버려?", ("cup", "paper"), "sure"),
    ("이거 어떻게 버려?", (None, "cardboard"), "material"),
    ("이거 어떻게 버려?", ("snack bag", "trash"), "sure"),
    ("이거 어떻게 버려?", (None, "trash"), "cautious"),
    ("페트병 라벨은 떼야 돼?", None, "text"),
    ("소주병은 어디에 버려?", None, "text"),
    ("깨진 유리컵 어떻게 버려?", None, "text"),
    ("우유팩 어떻게 버려?", None, "text"),
    ("부탄가스 다 쓴 거 어떻게 버려?", None, "text"),
    ("건전지 어떻게 버려?", None, "text"),
    ("영수증 어떻게 버려?", None, "text"),
    ("칫솔 어떻게 버려?", "칫솔", "text"),        # 품목 사전
]


def evidence_for(r: Retriever, q, cam, status):
    from recycling_assistant import select_evidence
    if isinstance(cam, str):                      # 품목 사전
        hit = r.lookup(cam)
        return cam, [hit.chunk], "품목사전", None
    item = item_from_text(q) if cam is None else infer_item(cam[0], cam[1])
    hits = r.search(item.query, item.category, k=8)
    if not r.confident(hits, item.category):
        return item.name_ko, [], item.category, item.card
    return item.name_ko, select_evidence(hits, item.category, r.min_score), item.category, item.card


def run_model(model: str, r: Retriever, verbose: bool = True) -> list[dict]:
    ag.OLLAMA_MODEL = model
    rows = []
    ag.warmup(background=False)                   # 모델 로딩 시간은 빼고 잰다
    for q, cam, status in CASES:
        name, chunks, cat, card = evidence_for(r, q, cam, status)
        if not chunks:
            continue
        material = {"cardboard": "골판지", "trash": "재활용이 어려운"}.get(cam[1], "") if isinstance(cam, tuple) else ""
        t0 = time.perf_counter()
        ans, src, err = ag.generate(name, chunks, status, question=q, material_name=material, category=cat, card_key=card)
        dt = time.perf_counter() - t0
        tmpl = ag.template_answer(name, chunks, status, q, material, cat, card)
        rows.append(dict(model=model, question=q, status=status, item=name, source=src, error=err or "",
                         seconds=round(dt, 2), answer=ans, card_answer=tmpl))
        if verbose:
            print(f"■ {q}  [{name} / {ag.STATUS_KO[status]}]")
            print(f"  LLM({src}, {dt:.1f}s{', 탈락: ' + err if err else ''}): {ans}")
            print(f"  카드: {tmpl}\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="비우면 자동 선택")
    ap.add_argument("--compare", default=None, help="쉼표로 구분한 모델 이름들")
    ap.add_argument("--retriever", default="embed")
    args = ap.parse_args()

    r = Retriever(args.retriever)
    print(f"검색: {r.method}, 청크 {len(r.chunks)}개")
    try:
        installed = ag.installed_models()
    except Exception as e:
        raise SystemExit(f"Ollama 서버에 연결할 수 없습니다 ({e.__class__.__name__}). Ollama 앱을 켜 주세요.")
    print("설치된 모델:", installed)
    models = args.compare.split(",") if args.compare else [args.model or ag.pick_model()]
    all_rows = []
    for m in models:
        if not ag._has(installed, m):
            print(f"\n[{m}] 설치되어 있지 않아 건너뜁니다. (ollama pull {m})")
            continue
        print(f"\n================ {m} ================")
        all_rows += run_model(m, r, verbose=True)

    if not all_rows:
        return
    print("\n| 모델 | 통과율 | 평균 시간(초) | 탈락 이유 |\n|---|---|---|---|")
    for m in dict.fromkeys(x["model"] for x in all_rows):
        rs = [x for x in all_rows if x["model"] == m]
        ok = sum(x["source"] == "llm" for x in rs)
        errs = ", ".join(sorted({x["error"].split("(")[0] for x in rs if x["error"]})) or "-"
        print(f"| {m} | {ok}/{len(rs)} | {sum(x['seconds'] for x in rs) / len(rs):.1f} | {errs} |")
    out = Path(__file__).resolve().parent.parent / "outputs" / "llm_compare.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print("\n저장:", out)


if __name__ == "__main__":
    main()
