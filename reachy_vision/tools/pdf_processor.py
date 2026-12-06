"""분리배출 가이드라인 PDF → 페이지별 텍스트 확인 → 품목 단위 청크(guide_chunks.json).

    python tools/pdf_processor.py data/guide/가이드라인.pdf            # 환경부 2018 가이드라인이면 전용 생성기를 자동 사용
    python tools/pdf_processor.py data/guide/다른문서.pdf --profile auto --title "..." --year 2024

순서
1) 페이지별 텍스트를 뽑아 data/guide/guide_pages.txt에 저장한다. 이 파일을 직접 열어 깨진 곳이 없는지 확인한다.
2) 품목 제목(종이류, 페트병, …)이 나오는 줄을 기준으로 구역을 나누고, 구역을 약 500자 청크로 자른다.
   청크마다 품목(category), 페이지 번호, 문서명·연도를 붙인다.
   (환경부 「재활용품 분리배출 가이드라인」 36쪽 PDF는 페이지 구조가 복잡해서 guide_profile_moe2018.py가
    세부요령 표·품목 페이지·FAQ·부록 품목 사전을 원문 그대로 따로 뽑는다. --profile moe2018)
3) 자동 구역 나누기가 틀리면 data/guide/page_map.json에 "품목: [시작쪽, 끝쪽]"을 적고 다시 실행한다.
   그러면 그 페이지의 청크는 지정한 품목으로 분류된다. 예:
       {"종이류": [5, 6], "페트병": [13, 14]}
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해

import argparse
import json
import re
from datetime import date
from pathlib import Path

GUIDE_DIR = Path(__file__).resolve().parent.parent / "data" / "guide"
CHUNKS_PATH = GUIDE_DIR / "guide_chunks.json"

# 목차의 품목 단위. 앞에 있는 것이 우선 (예: "종이팩"이 "종이"보다 먼저 검사되어야 한다)
CATEGORIES = [
    ("종이팩·종이컵", r"종이\s*팩|종이\s*컵"),
    ("종이류", r"종이\s*류|골판지|종이\s*상자"),
    ("금속캔", r"금속\s*캔|캔\s*류|철\s*캔|알루미늄\s*캔"),
    ("고철류", r"고\s*철"),
    ("유리병류", r"유리\s*병"),
    ("페트병", r"페\s*트\s*병|PET\s*병"),
    ("발포합성수지", r"발포\s*합성\s*수지|스티로폼"),
    ("비닐류", r"비\s*닐"),
    ("플라스틱류", r"플라스틱"),
    ("기타", r"의류|섬유|전지|건전지|형광등|폐가전|기\s*타"),
    ("세부요령", r"세부\s*요령|세부\s*배출|품목별"),
]
CHUNK_CHARS = 500
MIN_CHUNK_CHARS = 30        # 이보다 짧은 청크(제목만 있는 조각)는 버린다
TOC_MIN_HEADINGS = 4        # 한 페이지에 품목 제목이 이만큼 이상이면 목차 페이지로 보고 건너뛴다
HEADING_MAX_CHARS = 15      # 이보다 긴 줄은 제목으로 보지 않는다 (본문의 짧은 줄이 제목으로 잡히는 것 방지)


def extract_pages(pdf_path: Path) -> list[str]:
    import pymupdf   # pip 패키지 이름: pymupdf
    doc = pymupdf.open(str(pdf_path))
    pages = [p.get_text("text", sort=True) for p in doc]
    doc.close()
    return pages


# PDF에서 나오는 여러 종류의 하이픈·글머리 기호를 일반 하이픈으로 통일 (문자 코드로 적어 둔다)
HYPHENS = "".join(map(chr, [0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xF0A7, 0xF0B7]))
INVISIBLE = "".join(map(chr, [0x200B, 0xFEFF]))


def clean(text: str) -> str:
    text = text.replace(chr(0xA0), " ")
    text = re.sub(f"[{INVISIBLE}]", "", text)
    text = re.sub("[" + "".join(map(chr, list(range(0, 9)) + list(range(11, 32)) + [127])) + "]", "", text)   # 제어 문자
    text = re.sub(f"[{HYPHENS}]", "-", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def quality(pages: list[str]) -> dict:
    """텍스트 추출이 제대로 됐는지 대략 본다: 글자 수, 한글 비율, 이상한 문자 비율."""
    joined = "".join(pages)
    n = max(len(joined), 1)
    hangul = sum("가" <= c <= "힣" for c in joined)
    weird = sum(c in "�" or (0xE000 <= ord(c) <= 0xF8FF) for c in joined)   # 대체문자·사용자정의 영역
    empty = [i + 1 for i, p in enumerate(pages) if len(p.strip()) < 30]
    return {"pages": len(pages), "chars": len(joined), "hangul_ratio": round(hangul / n, 3),
            "weird_ratio": round(weird / n, 4), "nearly_empty_pages": empty}


def heading_category(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > HEADING_MAX_CHARS:
        return None
    for cat, pat in CATEGORIES:
        if re.search(pat, s):
            return cat
    return None


def load_page_map() -> dict[int, str]:
    path = GUIDE_DIR / "page_map.json"
    if not path.exists():
        return {}
    pm = {}
    for cat, (a, b) in json.load(open(path, encoding="utf-8")).items():
        for p in range(int(a), int(b) + 1):
            pm[p] = cat
    return pm


def split_chunks(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """줄 단위로 모아 limit 글자 안팎의 청크로 자른다."""
    out, cur = [], ""
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if cur and len(cur) + len(line) + 1 > limit:
            out.append(cur)
            cur = ""
        cur = (cur + "\n" + line) if cur else line
    if cur:
        out.append(cur)
    return out


def build_chunks(pages: list[str], title: str, year: str, file_name: str) -> list[dict]:
    page_map = load_page_map()
    # 1) 페이지 → 줄 → 제목 기준 구역 (구역은 페이지를 넘을 수 있다)
    sections, cur = [], {"category": "일반", "heading": "", "lines": []}
    for pno, page in enumerate(pages, start=1):
        lines = clean(page).split("\n")
        if pno not in page_map and sum(heading_category(ln) is not None for ln in lines) >= TOC_MIN_HEADINGS:
            print(f"  p.{pno}: 품목 제목이 많아 목차로 보고 건너뜀")
            continue
        for line in lines:
            pcat = page_map.get(pno)
            if pcat:                                   # 페이지 지정이 있으면 제목보다 우선
                if pcat != cur["category"]:
                    if cur["lines"]:
                        sections.append(cur)
                    cur = {"category": pcat, "heading": pcat, "lines": []}
            else:
                hcat = heading_category(line)
                if hcat and hcat != cur["category"]:
                    if cur["lines"]:
                        sections.append(cur)
                    cur = {"category": hcat, "heading": line.strip(), "lines": []}
            cur["lines"].append((pno, line))
    if cur["lines"]:
        sections.append(cur)

    # 2) 구역 → 청크 (페이지 정보 유지)
    chunks = []
    for sec in sections:
        buf, pages_in = "", []
        for pno, line in sec["lines"] + [(None, None)]:
            flush = line is None or (buf and len(buf) + len(line) + 1 > CHUNK_CHARS)
            if flush and len(buf.strip()) < MIN_CHUNK_CHARS and line is not None:
                flush = False                       # 너무 짧으면 다음 줄과 합친다
            if flush and len(buf.strip()) >= MIN_CHUNK_CHARS:
                chunks.append({
                    "id": f"c{len(chunks):03d}",
                    "category": sec["category"],
                    "heading": sec["heading"],
                    "page_start": min(pages_in), "page_end": max(pages_in),
                    "text": buf.strip(),
                    "source": {"title": title, "year": year, "file": file_name},
                })
                buf, pages_in = "", []
            if flush:
                buf, pages_in = "", []
            if line is None:
                break
            buf = (buf + "\n" + line) if buf else line
            pages_in.append(pno)
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--title", default="재활용품 분리배출 가이드라인")
    ap.add_argument("--year", default="", help="발행 연도 (PDF 표지에서 확인해 적는다)")
    ap.add_argument("--profile", default="detect", choices=["detect", "auto", "moe2018"],
                    help="detect: 환경부 2018 가이드라인이면 moe2018, 아니면 auto(제목 줄 기준 자동 분할)")
    args = ap.parse_args()

    pdf = Path(args.pdf)
    pages = extract_pages(pdf)
    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    with open(GUIDE_DIR / "guide_pages.txt", "w", encoding="utf-8") as f:
        for i, p in enumerate(pages, start=1):
            f.write(f"\n\n===== p.{i} =====\n{clean(p)}")
    q = quality(pages)
    print("추출 품질:", q)
    if q["hangul_ratio"] < 0.2 or q["weird_ratio"] > 0.01:
        print("!! 한글 비율이 낮거나 깨진 문자가 많습니다. guide_pages.txt를 열어 확인하세요."
              " 표·이미지로 된 페이지는 page_map.json과 수작업 보정이 필요할 수 있습니다.")
    if q["nearly_empty_pages"]:
        print("!! 텍스트가 거의 없는 페이지(이미지일 가능성):", q["nearly_empty_pages"])

    profile = args.profile
    if profile == "detect":
        is_moe = len(pages) == 36 and "재활용품 분리배출" in pages[0] and "분리 배출 품목 사전" in pages[1]
        profile = "moe2018" if is_moe else "auto"
    print("청크 방식:", profile)
    if profile == "moe2018":
        import guide_profile_moe2018 as prof
        chunks, meta = prof.build(str(pdf))
        meta["file"] = pdf.name
        for i, c in enumerate(chunks):
            c["id"] = f"c{i:03d}"
            c["source"] = {"title": meta["title"], "year": meta["year"], "file": pdf.name}
    else:
        chunks = build_chunks(pages, args.title, args.year, pdf.name)
        meta = {"title": args.title, "year": args.year, "file": pdf.name}
    meta.update(created=date.today().isoformat(), chunks=len(chunks), profile=profile)
    json.dump({"meta": meta, "chunks": chunks}, open(CHUNKS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    from collections import Counter
    print(f"\n청크 {len(chunks)}개 저장: {CHUNKS_PATH}")
    for cat, n in Counter(c["category"] for c in chunks).most_common():
        pages_ = sorted({c["page_start"] for c in chunks if c["category"] == cat})
        print(f"  {cat:10s} {n:3d}개  페이지 {pages_[:12]}{' …' if len(pages_) > 12 else ''}")
    missing = [c for c, _ in CATEGORIES if c not in {ch["category"] for ch in chunks} and c != "세부요령"]
    if missing:
        print("!! 청크가 없는 품목:", missing, "→ page_map.json으로 지정하세요.")
    print("\n다음: python rag_retriever.py --build")


if __name__ == "__main__":
    main()
