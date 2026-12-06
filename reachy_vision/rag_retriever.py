"""가이드라인 청크 검색. 한국어 문장 임베딩(sentence-transformers) + numpy 코사인 유사도, 비교용 TF-IDF.

서버형 DB 없이 인덱스를 로컬 파일(data/guide/)로 저장한다.

    python rag_retriever.py --build                     # 인덱스 생성 (임베딩 + TF-IDF)
    python rag_retriever.py --query "페트병 버리는 법"   # 두 방식 결과 비교
    python rag_retriever.py --eval                      # 품목별 검색어로 두 방식 정확도 비교 (보고서용)
    python rag_retriever.py --calibrate                 # 실제 규칙 검색어 vs 관련 없는 검색어 점수 → 기준 점수 제안
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GUIDE_DIR = Path(__file__).resolve().parent / "data" / "guide"
CHUNKS_PATH = GUIDE_DIR / "guide_chunks.json"
EMBED_MODEL = "jhgan/ko-sroberta-multitask"

# 이 점수보다 낮으면 "확인하기 어려워요"로 답한다. 실제 PDF로 --eval, --query 결과를 보고 조정한다.
MIN_SCORE = {"embed": 0.35, "tfidf": 0.2}      # tfidf: 실제 가이드라인으로 --calibrate (규칙 최저 0.29, 무관 최고 0.13)
# 같은 품목으로 인정하는 분류 (가이드라인 세부요령 표에서 PET는 합성수지류 용기에 들어 있다)
CATEGORY_FAMILY = {"페트병": {"페트병", "플라스틱류"}}
DICT_CATEGORY = "품목사전"     # 부록 품목 사전: 유사도 검색 대상이 아니라 품목 이름으로 직접 찾는다
# 찾은 청크의 품목이 추정 품목과 다를 때 요구하는 더 높은 점수 (엉뚱한 품목 안내 방지)
MIN_SCORE_OTHER = {"embed": 0.5, "tfidf": 0.32}


@dataclass
class Hit:
    chunk: dict
    score: float

    def to_dict(self, text_chars: int = 120) -> dict:
        c = self.chunk
        page = c["page_start"] if c["page_start"] == c["page_end"] else f"{c['page_start']}-{c['page_end']}"
        return {"id": c["id"], "category": c["category"], "heading": c.get("heading", ""),
                "page": page, "score": round(self.score, 3), "text": c["text"][:text_chars]}


def load_chunks(path: Path = CHUNKS_PATH) -> tuple[list[dict], dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. 먼저 python pdf_processor.py <PDF> 를 실행하세요.")
    data = json.load(open(path, encoding="utf-8"))
    return data["chunks"], data.get("meta", {})


def chunk_doc(c: dict) -> str:
    """검색 대상 문장: 품목 이름 + 제목 + 본문"""
    return f"{c['category']} {c.get('heading', '')}\n{c['text']}"


def _hash(chunks) -> str:
    return hashlib.md5(json.dumps([c["text"] for c in chunks], ensure_ascii=False).encode()).hexdigest()[:12]


class TfidfIndex:
    """글자 n-gram TF-IDF. 한국어 형태소 분석기 없이도 조사·어미 변화에 덜 민감하다."""
    method = "tfidf"

    def __init__(self, chunks):
        self.chunks = chunks
        path = GUIDE_DIR / "index_tfidf.pkl"
        h = _hash(chunks)
        if path.exists():
            try:
                saved = pickle.load(open(path, "rb"))
                if saved.get("hash") == h:
                    self.vec, self.mat = saved["vec"], saved["mat"]
                    return
            except Exception:       # scikit-learn 버전이 달라 못 읽으면 다시 만든다
                pass
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.mat = self.vec.fit_transform([chunk_doc(c) for c in chunks])
        pickle.dump({"hash": h, "vec": self.vec, "mat": self.mat}, open(path, "wb"))

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        return (self.mat @ q.T).toarray().ravel()   # TF-IDF 벡터는 이미 L2 정규화되어 있어 내적 = 코사인


class EmbedIndex:
    """sentence-transformers 문장 임베딩. 정규화 벡터의 내적 = 코사인 유사도."""
    method = "embed"

    def __init__(self, chunks, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device="cpu")
        npy, meta = GUIDE_DIR / "index_embed.npy", GUIDE_DIR / "index_embed.json"
        h = _hash(chunks)
        if npy.exists() and meta.exists():
            m = json.load(open(meta, encoding="utf-8"))
            if m.get("hash") == h and m.get("model") == model_name:
                self.emb = np.load(npy)
                return
        self.emb = self.model.encode([chunk_doc(c) for c in chunks], normalize_embeddings=True,
                                     batch_size=16, show_progress_bar=False).astype(np.float32)
        np.save(npy, self.emb)
        json.dump({"hash": h, "model": model_name, "n": len(chunks)}, open(meta, "w", encoding="utf-8"))

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return self.emb @ q


class Retriever:
    def __init__(self, method: str = "embed", chunks_path: Path = CHUNKS_PATH):
        all_chunks, self.meta = load_chunks(chunks_path)
        self.chunks = [c for c in all_chunks if c["category"] != DICT_CATEGORY]
        self.dictionary = [c for c in all_chunks if c["category"] == DICT_CATEGORY]
        self.method = method
        self.fallback_reason = None
        if method == "embed":
            try:
                self.index = EmbedIndex(self.chunks)
            except Exception as e:   # 패키지·모델 다운로드 실패 시 시연이 멈추지 않게 TF-IDF로
                self.fallback_reason = repr(e)[:200]
                print(f"[rag] 임베딩 검색을 쓸 수 없어 TF-IDF로 대신합니다: {self.fallback_reason}")
                self.method = "tfidf"
                self.index = TfidfIndex(self.chunks)
        else:
            self.index = TfidfIndex(self.chunks)
        self.min_score = MIN_SCORE[self.method]
        self.min_score_other = MIN_SCORE_OTHER[self.method]

    @property
    def source(self) -> dict:
        return {"title": self.meta.get("title", ""), "publisher": self.meta.get("publisher", ""),
                "year": self.meta.get("year", ""), "file": self.meta.get("file", "")}

    def lookup(self, *names: str) -> Hit | None:
        """부록 품목 사전에서 품목 이름으로 찾는다. '면도기(일회용)', '빗, 헤어브러시'처럼 괄호·쉼표로 묶인 이름도 맞춘다."""
        import re
        wanted = {n.replace(" ", "") for n in names if n}
        for c in self.dictionary:
            head = c["heading"].replace(" ", "")
            tokens = {head, re.sub(r"\(.*?\)", "", head)} | {t for t in re.split(r"[,/]", re.sub(r"\(.*?\)", "", head)) if t}
            if wanted & tokens:
                return Hit(c, 1.0)
        return None

    def search(self, query: str, category: str | None = None, k: int = 3) -> list[Hit]:
        """category가 있으면 그 품목 청크에서 먼저 찾고, 기준 미달이면 전체에서 찾는다."""
        scores = self.index.scores(query)
        order_all = np.argsort(-scores)
        if category:
            fam = CATEGORY_FAMILY.get(category, {category})
            idx = [i for i in order_all if self.chunks[i]["category"] in fam]
            if idx and scores[idx[0]] >= self.min_score:
                return [Hit(self.chunks[i], float(scores[i])) for i in idx[:k]]
        return [Hit(self.chunks[i], float(scores[i])) for i in order_all[:k]]

    def confident(self, hits: list[Hit], category: str | None = None) -> bool:
        """1위 점수가 기준 이상인지. 추정 품목과 다른 품목의 청크면 더 높은 기준을 적용한다."""
        if not hits:
            return False
        top = hits[0]
        if category and top.chunk["category"] not in CATEGORY_FAMILY.get(category, {category}):
            return top.score >= self.min_score_other
        return top.score >= self.min_score


# 품목별 검색어와 기대 품목 (--eval). item_rules.py의 검색어와 사용자가 실제로 말할 법한 질문을 함께 쓴다.
EVAL_QUERIES = [
    ("투명 페트병 음료 생수병 라벨 뚜껑", "페트병"), ("페트병 어떻게 버려", "페트병"),
    ("유리병 음료수병 소주병 맥주병", "유리병류"), ("일반 유리제품 유리잔 맥주컵", "유리병류"),
    ("음료수 캔 통조림 캔 금속캔", "금속캔"), ("부탄가스 스프레이 버리기", "금속캔"),
    ("종이 상자류 골판지 테이프 제거", "종이류"), ("신문지 책 버리는 법", "종이류"),
    ("우유팩 종이팩 내용물 헹구기", "종이팩·종이컵"), ("종이컵 버리는 법", "종이팩·종이컵"),
    ("플라스틱 컵 일회용 용기", "플라스틱류"), ("샴푸 세제 용기 버리기", "플라스틱류"),
    ("비닐봉지 과자 봉지 비닐류", "비닐류"), ("뽁뽁이 에어캡", "비닐류"),
    ("스티로폼 버리는 방법", "발포합성수지"), ("고철 철사 못 공구", "고철류"),
    ("폐건전지 전용 수거함", "기타"), ("폐형광등 버리는 법", "기타"), ("남은 약 의약품 버리기", "기타"),
]


def evaluate(methods):
    chunks, _ = load_chunks()
    cats = {c["category"] for c in chunks}
    for m in methods:
        r = Retriever(m)
        ok, ok3, rows = 0, 0, []
        usable = [(q, e) for q, e in EVAL_QUERIES if e in cats]
        for q, exp in usable:
            hits = r.search(q, k=3)       # 품목 필터 없이 순수 검색 성능
            top = [h.chunk["category"] for h in hits]
            fam = CATEGORY_FAMILY.get(exp, {exp})
            ok += top[0] in fam
            ok3 += bool(fam & set(top))
            rows.append((q, exp, top[0], hits[0].score, hits[0].chunk["page_start"]))
        print(f"\n[{r.method}] top-1 {ok}/{len(usable)}, top-3 {ok3}/{len(usable)}  (기준 점수 {r.min_score})")
        for q, exp, got, sc, pg in rows:
            mark = "O" if got in CATEGORY_FAMILY.get(exp, {exp}) else "X"
            print(f"  {mark} {q:28s} 기대 {exp:8s} → {got:8s} {sc:.3f} p.{pg}")


# 관련 없는 검색어 + 일부러 엉뚱하게 준 품목 분류 (이 점수들보다 기준이 높아야 한다)
NEGATIVE_QUERIES = [("자동차 타이어 교체", "기타"), ("오늘 날씨 어때", "종이류"), ("노트북 충전기", "금속캔"),
                    ("고양이 사료", "플라스틱류"), ("축구공", "비닐류"), ("음식물 쓰레기 물기", "기타"),
                    ("스마트폰 액정", "유리병류"), ("운동화 끈", "종이팩·종이컵")]


def calibrate(methods):
    """품목 규칙의 실제 검색어(통과해야 함)와 관련 없는 검색어(거부해야 함)의 1위 점수를 비교해 기준을 제안한다."""
    from item_rules import RULES, MATERIAL_ONLY
    pos_q = [(q, cat) for _, _, _, cat, q in RULES] + [(v[2], v[1]) for v in MATERIAL_ONLY.values()]
    for m in methods:
        r = Retriever(m)
        if r.method != m:
            continue
        pos = [(r.search(q, c)[0], q, c) for q, c in pos_q]
        neg = [(r.search(q, c)[0], q, c) for q, c in NEGATIVE_QUERIES]
        same = lambda h, c: h.chunk["category"] in CATEGORY_FAMILY.get(c, {c})
        p_same = [h.score for h, q, c in pos if same(h, c)]
        n_all = [h.score for h, q, c in neg]
        print(f"\n[{r.method}] 현재 기준 {r.min_score} / 다른 품목일 때 {r.min_score_other}")
        print(f"  규칙 검색어(같은 품목 청크) 최저 {min(p_same):.3f}, 평균 {sum(p_same) / len(p_same):.3f}")
        print(f"  관련 없는 검색어 최고 {max(n_all):.3f}")
        for h, q, c in sorted(pos, key=lambda x: x[0].score)[:5]:
            print(f"    낮은 규칙 검색어 {h.score:.3f} {q} [{c}] → {h.chunk['category']}")
        for h, q, c in sorted(neg, key=lambda x: -x[0].score)[:3]:
            print(f"    높은 관련 없는 검색어 {h.score:.3f} {q} [{c}] → {h.chunk['category']}")
        lo, hi = max(n_all), min(p_same)
        if lo < hi:
            print(f"  → 제안: MIN_SCORE['{r.method}'] = {round((lo + hi) / 2, 2)} (두 값의 가운데). "
                  f"MIN_SCORE_OTHER는 그보다 0.1~0.15 높게")
        else:
            print("  !! 관련 없는 검색어 점수가 규칙 검색어보다 높습니다. 기준을 올리고 item_rules 검색어를 가이드라인 표현에 맞추세요.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query")
    ap.add_argument("--category")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--methods", nargs="+", default=["embed", "tfidf"])
    args = ap.parse_args()

    if args.build:
        for m in args.methods:
            r = Retriever(m)
            print(f"[{r.method}] 인덱스 준비 완료: 청크 {len(r.chunks)}개")
    if args.query:
        for m in args.methods:
            r = Retriever(m)
            print(f"\n[{r.method}] '{args.query}' (기준 {r.min_score})")
            for h in r.search(args.query, args.category):
                d = h.to_dict(80)
                print(f"  {d['score']:.3f} {d['category']} p.{d['page']}  {d['text']!r}")
    if args.eval:
        evaluate(args.methods)
    if args.calibrate:
        calibrate(args.methods)


if __name__ == "__main__":
    main()
