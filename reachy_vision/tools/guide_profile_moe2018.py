"""환경부 「재활용품 분리배출 가이드라인」(36쪽, PDF 생성일 2018-08-30) 전용 청크 생성기.

pdf_processor.py --profile moe2018 로 실행한다. 페이지 디자인이 복잡해서(그림 라벨이 본문 사이에 끼고,
10쪽은 페트병·플라스틱·비닐이 한 페이지에 섞여 있음) 제목 줄 자동 분할 대신 페이지 구조에 맞춰 뽑는다.
모든 청크 본문은 PDF에서 추출한 원문 그대로다(공백·글머리 기호만 정리).

    13~15쪽 세부요령 표  → 행 하나 = 청크 하나 (배출방법·해당품목·비해당품목, 가장 정돈된 근거)
    6·7·9·11쪽 품목 페이지 → 표에 없는 비해당 품목·생활 팁 보완
    5·12·16·19·20쪽      → 기타(형광등·건전지·폐식용유·의류·폐가전·유해·불연성·아이스팩 등)
    21~25쪽 FAQ          → 문답 하나 = 청크 하나
    28~34쪽 부록 품목 사전 → 품목 하나 = 청크 하나 (category "품목사전", 검색이 아니라 품목 이름으로 직접 찾는다)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해

import re

TITLE = "재활용품 분리배출 가이드라인"
PUBLISHER = "환경부"
YEAR = "2018"     # 표지에 연도 표기가 없어 PDF 생성일(2018-08-30) 기준

# 세부요령 표의 (분류, 세부품목) → 품목 분류 (pdf_processor.CATEGORIES 이름과 같게)
TABLE_CATEGORY = [
    (r"종이팩", "종이팩·종이컵"), (r"종이컵", "종이팩·종이컵"), (r"유리병", "유리병류"),
    (r"금속캔|캔류", "금속캔"), (r"비닐", "비닐류"), (r"스티로폼", "발포합성수지"),
    (r"합성\s*수지|PET|용기·트레이", "플라스틱류"), (r"종이류|고지류|신문|책자|상자", "종이류"),
    (r"고철|비철", "고철류"), (r"의류|섬유", "기타"),
]

# FAQ 질문 키워드 → 품목 분류 (앞에 있는 것이 우선)
FAQ_CATEGORY = [
    (r"종이팩|우유팩|살균팩|멸균팩", "종이팩·종이컵"), (r"종이컵", "종이팩·종이컵"), (r"책자", "종이류"),
    (r"페트", "페트병"), (r"유리", "유리병류"), (r"캔|호일|부탄|페인트", "금속캔"),
    (r"스티로폼", "발포합성수지"), (r"과자|라면 봉지|봉투|뽁뽁이|버블랩|비닐", "비닐류"),
    (r"아이스팩|의약품|감기약|가루약", "기타"),
    (r"샴푸|세제|막걸리|펌핑|고무대야|완구|알약|플라스틱", "플라스틱류"),
    (r"종이|영수증|고지서|타월|휴지|전단지|책자", "종이류"),
]

# 품목 페이지 (쪽, 품목 분류, 제목, 시작 문구, 끝 문구) — 끝 문구가 None이면 페이지 끝까지
PAGE_SECTIONS = [
    (6, "종이류", "종이류 분리배출 요령", "종이류", None),
    (7, "종이팩·종이컵", "종이팩·종이컵 분리배출 요령", "종이팩·종이컵", "종이류와 종이팩은 왜"),
    (9, "유리병류", "유리병 분리배출 요령", "유리병", "가정 경제를 위한 TIP"),
    (9, "유리병류", "빈용기보증금 제도", "가정 경제를 위한 TIP", None),
    (11, "발포합성수지", "발포합성수지(스티로폼) 분리배출 요령", "발포합성수지", None),
    (5, "기타", "생활계 폐기물 분류 및 배출방법", "02.", None),
    (12, "기타", "기타 품목(의류, 폐식용유, 영농폐기물, 폐형광등, 폐건전지)", None, None),
    (16, "기타", "폐가전제품 및 대형폐기물", None, None),
    (19, "기타", "유해폐기물(폐형광등, 폐건전지, 폐의약품)", None, None),
    (20, "기타", "가연성·불연성 폐기물, 연탄재, 아이스팩, 에어캡", None, None),
]

# 페이지에서 특정 줄만 원문 그대로 모은 청크 (쪽, 품목 분류, 제목, 줄 정규식들)
PAGE_LINES = [
    (27, "기타", "재활용이 어려운 폐기물과 혼합 재질 품목 배출 원칙",
     [r"^재활용이 어려운 폐기물로서", r"^- 다양한 재질로 혼합", r"^- 단일 재질의 품목", r"^※ 품목별 분리배출 방법은"]),
]

DICT_PAGES = range(28, 35)                              # 부록 품목 사전
SECTION_LETTERS = set("가나다라마바사아자차카타파하") | {"품목"}    # 사전의 자음 구역 제목
DICT_COLS = [(64, 129, 180, 286), (310, 375, 426, 532)]  # (품목 x, 구분 x, 배출방법 x, 끝 x) 왼쪽·오른쪽 단
PAGE_FOOTER = re.compile(r"^\s*\d+\s*재활용품 분리배출\s*$|^\s*재활용품 분리배출\s*\d+\s*$")


CONTROL = re.compile("[" + "".join(map(chr, list(range(0, 9)) + list(range(11, 32)) + [127])) + "]")


def _clean_lines(text: str) -> list[str]:
    out = []
    for ln in CONTROL.sub("", text).split("\n"):
        ln = re.sub(r"\s+", " ", ln).strip()
        if ln and not PAGE_FOOTER.match(ln):
            out.append(ln)
    return out


def _cat(text: str, table) -> str | None:
    for pat, cat in table:
        if re.search(pat, text):
            return cat
    return None


def _split(text: str, limit: int = 500) -> list[str]:
    parts, cur = [], ""
    for ln in text.split("\n"):
        if cur and len(cur) + len(ln) + 1 > limit:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n{ln}" if cur else ln
    if cur:
        parts.append(cur)
    return parts


# ---------------------------------------------------------------- 13~15쪽 세부요령 표

def table_chunks(doc):
    out = []
    for pno in (13, 14, 15):
        for t in doc[pno - 1].find_tables().tables:
            group = ""
            for row in t.extract()[1:]:                       # 첫 행은 머리글
                g, item, body = [CONTROL.sub("", c or "").strip() for c in (row + ["", "", ""])[:3]]
                group = re.sub(r"\s+", "", g) or group        # 병합된 '분류' 칸은 위 행 값을 이어 쓴다
                if not body:
                    continue
                item1 = re.sub(r"\s*\n\s*", " ", item)
                cat = _cat(f"{group} {item1}", TABLE_CATEGORY) or "기타"
                lines = _clean_lines(body)
                out.append({"category": cat, "heading": f"세부요령: {group} - {item1}",
                            "page_start": pno, "page_end": pno,
                            "text": f"{group} {item1}\n" + "\n".join(lines)})
    return out


# ---------------------------------------------------------------- 품목 페이지

def page_chunks(doc):
    out = []
    for pno, cat, title, start, end in PAGE_SECTIONS:
        lines = _clean_lines(doc[pno - 1].get_text("text"))
        text = "\n".join(lines)
        if start:
            i = text.find(start)
            text = text[i:] if i >= 0 else text
        if end:
            j = text.find(end)
            text = text[:j] if j > 0 else text
        for part in _split(text.strip()):
            if len(part) >= 30:
                out.append({"category": cat, "heading": title, "page_start": pno, "page_end": pno, "text": part})
    return out


def line_chunks(doc):
    out = []
    for pno, cat, title, pats in PAGE_LINES:
        page = _clean_lines(doc[pno - 1].get_text("text"))
        lines = [ln for p in pats for ln in page if re.search(p, ln)]     # 정규식 순서대로 (읽는 순서)
        if lines:
            out.append({"category": cat, "heading": title, "page_start": pno, "page_end": pno,
                        "text": "\n".join(lines), "lines_chunk": True})
    return out


# ---------------------------------------------------------------- 21~25쪽 FAQ

def faq_chunks(doc):
    out, prev = [], "기타"
    for pno in range(21, 26):
        text = "\n".join(_clean_lines(doc[pno - 1].get_text("text")))
        for qa in re.findall(r"(Q\s*:.*?)(?=\nQ\s*:|\Z)", text, flags=re.S):
            q = qa.split("\n")[0]
            # 문답 뒤에 붙은 다음 구역 제목(유리병, 페트병 등 짧은 줄)은 뗀다
            lines = qa.strip().split("\n")
            while lines and len(lines[-1]) <= 14 and not lines[-1].startswith(("A", "*", "단", "Best", "Good", "Bad")):
                lines.pop()
            cat = _cat(q, FAQ_CATEGORY) or prev
            prev = cat
            out.append({"category": cat, "heading": "FAQ: " + q[3:].strip()[:40],
                        "page_start": pno, "page_end": pno, "text": "\n".join(lines)})
    return out


# ---------------------------------------------------------------- 28~34쪽 부록 품목 사전

def _hlines(page):
    out = []
    for dr in page.get_drawings():
        for it in dr["items"]:
            if it[0] == "l" and abs(it[1].y - it[2].y) < 0.6:
                out.append((min(it[1].x, it[2].x), max(it[1].x, it[2].x), it[1].y))
            elif it[0] == "re" and it[1].height < 1.6 and it[1].width > 20:
                out.append((it[1].x0, it[1].x1, (it[1].y0 + it[1].y1) / 2))
    return out


def _dict_rows(page, pno):
    """품목 하나 = 품목 칸까지 가로지르는 테두리 선 사이. 그 안의 '대상 :' 줄은 줄마다 구분 라벨을 붙인다."""
    words, lines, rows = page.get_text("words"), _hlines(page), []
    for x0, xk, xm, x1 in DICT_COLS:
        # 품목 칸(x0~xk)을 덮는 선만 품목 경계로 쓴다 (같은 품목 안의 줄 구분선은 품목 칸을 덮지 않는다)
        ys = sorted({round(y) for a, b, y in lines if a <= x0 + 8 and b >= xk - 8 and b <= x1 + 40})
        for y0, y1 in zip(ys, ys[1:]):
            if y1 - y0 <= 6:
                continue
            ws = [w[:4] + (CONTROL.sub("", w[4]),) + w[5:] for w in words
                  if x0 - 2 <= (w[0] + w[2]) / 2 < x1 and y0 < (w[1] + w[3]) / 2 < y1]
            ws = [w for w in ws if w[4]]
            key = lambda w: (round(w[1]), w[0])
            item = " ".join(w[4] for w in sorted([w for w in ws if (w[0] + w[2]) / 2 < xk], key=key))
            kind = [w for w in ws if xk <= (w[0] + w[2]) / 2 < xm]
            mlines = []
            for w in sorted([w for w in ws if (w[0] + w[2]) / 2 >= xm], key=key):
                if mlines and abs(mlines[-1][0] - w[1]) < 3:
                    mlines[-1][1].append(w[4])
                else:
                    mlines.append([w[1], [w[4]]])
            method = []
            for y, toks in mlines:
                t = re.sub(r"^배출방법\s*", "", " ".join(toks)).strip()
                if not t:
                    continue
                if t.startswith("대상"):
                    lab = "".join(w[4] for w in kind if abs((w[1] + w[3]) / 2 - (y + 4)) < 7)
                    t = f"{t} → {lab}" if lab else t
                elif method and method[-1].startswith("대상") and not t.startswith(("※", "-")):
                    method[-1] += " " + t          # '대상 : 가정용 플라스틱 / 쓰레받기'처럼 줄바꿈된 대상 이름
                    continue
                method.append(t)
            item = re.sub(r"^품목\s*", "", item).strip()
            rows.append({"item": item, "method": method, "kind": "".join(w[4] for w in kind).replace("구분", ""),
                         "page": pno})
    return rows


def dictionary_chunks(doc):
    rows = []
    for pno in DICT_PAGES:
        rows += _dict_rows(doc[pno - 1], pno)
    out = []
    for r in rows:
        if not r["item"] or not r["method"] or r["item"] in SECTION_LETTERS:
            continue
        method = " / ".join(r["method"])
        out.append({"category": "품목사전", "heading": r["item"], "page_start": r["page"], "page_end": r["page"],
                    "text": f"{r['item']}: {method}", "kind": r["kind"]})
    return out


def build(pdf_path: str) -> tuple[list[dict], dict]:
    import pymupdf
    doc = pymupdf.open(pdf_path)
    chunks = table_chunks(doc) + page_chunks(doc) + line_chunks(doc) + faq_chunks(doc) + dictionary_chunks(doc)
    doc.close()
    meta = {"title": TITLE, "publisher": PUBLISHER, "year": YEAR,
            "note": "표지에 발행 연도가 없어 PDF 생성일(2018-08-30) 기준. 지자체별로 배출 방법이 다를 수 있음(가이드라인 본문)."}
    return chunks, meta
