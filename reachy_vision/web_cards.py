"""미리 만들어 둔 '웹 검색 답변' (data/web_cards.json).

CPU에서는 웹 검색 + gemma3 답변 생성이 질문마다 30~60초 걸린다. 그래서 시연에 쓸 물건들은
tools/build_web_knowledge.py로 미리 [웹 검색 → 가이드라인과 함께 근거로 → gemma3가 2~3문장 → 검증]해서
저장해 두고, 시연 중에는 찾아서 바로 말한다. RAG에서 문서를 미리 색인해 두는 것과 같은 생각이다.

    {"items": {"가위": {"answer": "...", "aliases": ["주방 가위"], "sources": [{"title", "href"}], "built": "2026-12-05"}}}
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PATH = Path(__file__).resolve().parent / "data" / "web_cards.json"
_data: dict | None = None
_mtime = 0.0


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def load(force: bool = False) -> dict:
    """파일이 바뀌면 다시 읽는다 (시연 중에 만들어 넣어도 바로 반영)."""
    global _data, _mtime
    try:
        m = PATH.stat().st_mtime
    except OSError:
        _data, _mtime = {"items": {}}, 0.0
        return _data
    if force or _data is None or m != _mtime:
        try:
            _data = json.loads(PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _data = {"items": {}}
        _mtime = m
    return _data


def find(name: str) -> tuple[str, dict] | None:
    """이름 → (저장된 이름, 항목). 정확히 같거나, 별칭이거나, 한쪽이 다른 쪽으로 끝나면 (긴 것 우선)."""
    n = _norm(name)
    if len(n) < 2:
        return None
    items = load().get("items", {})
    best = None
    for key, it in items.items():
        names = [key] + list(it.get("aliases", []))
        for cand in names:
            c = _norm(cand)
            if len(c) < 2:
                continue
            if c == n:
                return key, it
            # 끝이 같을 때만 (머리 명사가 같음): '주방 가위' ~ '가위'는 같게, '종이컵' ~ '종이'는 다르게
            if n.endswith(c) or c.endswith(n):
                score = min(len(c), len(n))
                if best is None or score > best[0]:
                    best = (score, key, it)
    return (best[1], best[2]) if best else None


def save_item(name: str, entry: dict):
    data = load(force=True)
    data.setdefault("items", {})[name] = entry
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(PATH)
    load(force=True)
