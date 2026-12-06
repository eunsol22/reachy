"""시연에 쓸 물건들의 '웹 검색 답변'을 미리 만들어 data/web_cards.json에 저장한다.

CPU에서는 [웹 검색 + gemma3 답변]이 질문마다 30~60초 걸려서 시연 중에 할 수 없다.
그래서 RAG에서 문서를 미리 색인하듯, 물건마다 미리 한 번
    가이드라인 근거(품목 규칙·품목 사전) + DuckDuckGo 검색 결과 → gemma3가 2~3문장 → 근거 검증
을 해 두고, 시연 중에는 저장된 답을 바로 말한다 (물건 인식은 gemma3, 답은 즉시).

    python tools/build_web_knowledge.py                      # 기본 목록 약 50개 (CPU에서 30~50분)
    python tools/build_web_knowledge.py --items "화장품 병,가위,칫솔,머리빗"   # 시연할 물건만 (몇 분)
    python tools/build_web_knowledge.py --list               # 만들어 둔 답 보기
    python tools/build_web_knowledge.py --overwrite --items 가위            # 다시 만들기

필요: Ollama + gemma3:4b, ddgs (웹 검색), 인터넷. 이미 만든 물건은 건너뛴다(중간에 꺼도 이어서 된다).
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해

import argparse
import time
from datetime import date

import answer_generator as ag
import web_cards
import web_search
from item_rules import item_from_text, dictionary_name_in_text, DICT_ALIASES
from rag_retriever import Retriever

# (이름, 별칭). 별칭은 gemma3나 질문에서 다르게 부를 때를 위한 것
DEFAULT_ITEMS = [
    ("페트병", ["생수병", "음료수 페트병", "투명 페트병"]), ("유리병", ["음료수 병", "잼 병"]), ("소주병", ["맥주병"]),
    ("캔", ["음료수 캔", "맥주 캔", "알루미늄 캔"]), ("통조림 캔", ["참치 캔"]), ("부탄가스", ["가스 캔"]),
    ("스프레이 캔", ["스프레이", "살충제"]), ("종이컵", []), ("플라스틱 컵", ["일회용 컵", "테이크아웃 컵"]),
    ("우유팩", ["종이팩", "두유팩"]), ("택배 상자", ["택배 박스", "종이 상자", "박스"]), ("신문지", ["신문"]),
    ("영수증", []), ("과자 봉지", ["라면 봉지", "과자봉지"]), ("비닐봉지", ["비닐 봉투"]), ("스티로폼", ["스티로폼 상자"]),
    ("배달 용기", ["플라스틱 용기", "도시락 용기"]), ("컵라면 용기", ["컵라면"]), ("칫솔", []), ("치약", ["치약 튜브"]),
    ("가위", []), ("칼", ["부엌칼", "과도"]), ("숟가락", ["수저", "스푼"]), ("포크", []), ("나무젓가락", []),
    ("머리빗", ["빗", "헤어브러시"]), ("화장품 병", ["화장품 용기", "화장품 유리병", "로션 병", "스킨 병", "향수병"]),
    ("샴푸 통", ["샴푸병", "린스 통", "바디워시 통"]), ("건전지", ["폐건전지"]), ("보조배터리", ["보조 배터리"]),
    ("형광등", []), ("전구", ["LED 전구"]), ("휴대폰", ["핸드폰", "스마트폰", "휴대전화"]), ("이어폰", []),
    ("충전기", ["충전 케이블"]), ("마우스", []), ("리모컨", []), ("우산", []), ("마스크", []), ("볼펜", ["펜"]),
    ("테이프", ["박스 테이프"]), ("휴지", ["티슈"]), ("물티슈", []), ("아이스팩", []), ("깨진 유리", ["깨진 유리컵"]),
    ("거울", []), ("머그컵", ["도자기 컵"]), ("텀블러", []), ("인형", ["곰 인형"]), ("옷걸이", []), ("남은 약", ["약", "알약"]),
]


def evidence(r: Retriever, name: str):
    """가이드라인 근거: 질문 속 품목 규칙 → 품목 사전 → 없음"""
    from recycling_assistant import select_evidence
    it = item_from_text(name)
    if it is not None:
        hits = r.search(it.query, it.category, k=8)
        if r.confident(hits, it.category):
            return select_evidence(hits, it.category, r.min_score), it.category, it.card
    head = dictionary_name_in_text(name, [c["heading"] for c in r.dictionary])
    hit = (next(c for c in r.dictionary if c["heading"] == head) if head
           else getattr(r.lookup(name, DICT_ALIASES.get(name, "")), "chunk", None))
    if hit is not None:
        return [hit], "품목사전", None
    return [], "기타", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", help="쉼표로 구분 (비우면 기본 목록)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--retriever", default="embed")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if args.list:
        items = web_cards.load(force=True).get("items", {})
        for k, v in items.items():
            print(f"■ {k} ({', '.join(v.get('aliases', []))})\n  {v['answer']}\n  출처: "
                  + ", ".join(s["host"] for s in v.get("sources", [])))
        print(f"\n{len(items)}개: {web_cards.PATH}")
        return

    ok, msg = ag.ollama_status(args.model)
    if not ok:
        raise SystemExit(msg)
    if not web_search.available():
        raise SystemExit('ddgs가 없습니다: uv pip install --python "C:\\Python312\\python.exe" ddgs')
    ag.OLLAMA_MODEL = args.model or msg
    ag.ANSWER_MODE = "llm"
    ag.LLM_TIMEOUT = 300
    alias = dict(DEFAULT_ITEMS)
    names = [n.strip() for n in args.items.split(",")] if args.items else [n for n, _ in DEFAULT_ITEMS]
    have = web_cards.load(force=True).get("items", {})
    r = Retriever(args.retriever)
    print(f"모델 {ag.OLLAMA_MODEL}, 검색 {r.method}, 물건 {len(names)}개 (이미 있음 {sum(n in have for n in names)}개)\n")
    t_all, done, failed = time.perf_counter(), 0, []
    for i, name in enumerate(names, 1):
        if name in have and not args.overwrite:
            continue
        t0 = time.perf_counter()
        chunks, cat, card = evidence(r, name)
        found = web_search.search(web_search.disposal_query(name), keep=4, timeout=10)
        ag.reset_speed()
        ans, src, err = ag.generate(name, chunks, "text", question=f"{name} 어떻게 버려?", category=cat,
                                    card_key=card, web=found, use_llm=True, use_web_card=False, web_only=not chunks)
        dt = time.perf_counter() - t0
        print(f"[{i}/{len(names)}] {name} ({dt:.0f}초, 가이드 {len(chunks)} · 웹 {len(found)})")
        if src != "llm":
            print(f"   실패: {err} → 건너뜀 (시연 중에는 가이드라인 카드로 답함)")
            failed.append(name)
            continue
        print(f"   {ans}")
        for w in found:
            print(f"   - {w['title']} ({w['host']})")
        web_cards.save_item(name, {"answer": ans, "aliases": alias.get(name, []), "built": date.today().isoformat(),
                                   "model": ag.OLLAMA_MODEL, "guide": [c.get("id") for c in chunks],
                                   "sources": [{"title": w["title"], "host": w["host"], "href": w["href"]} for w in found]})
        done += 1
    print(f"\n새로 만든 답 {done}개, 실패 {len(failed)}개 {failed}, 총 {(time.perf_counter() - t_all) / 60:.1f}분")
    print(f"저장: {web_cards.PATH}  (python tools/build_web_knowledge.py --list 로 확인)")


if __name__ == "__main__":
    main()
