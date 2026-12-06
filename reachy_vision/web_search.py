"""DuckDuckGo 웹 검색 (강의 chap16 'Tool calling 예제'의 web_search 도구와 같은 ddgs 패키지).

    uv pip install --python "C:\\Python312\\python.exe" ddgs

강의 예제는 LLM이 도구 호출(tool calling)로 검색 여부를 정했지만, 여기서는 코드가 직접 검색한다.
- gemma3:4b는 tool calling을 지원하지 않는다 (강의 chap16 51쪽). qwen3.5:4b로 바꾸면 이미지 인식용 gemma3와
  모델 두 개를 번갈아 메모리에 올려야 해서 CPU에서 매우 느려진다.
- 분리배출 질문은 '항상 검색이 필요한' 질문이라 LLM에게 검색할지 물어볼 이유가 없다.
그래서 가이드라인 검색(RAG)과 웹 검색을 코드가 함께 하고, 그 결과를 근거로 LLM이 한 번만 답한다.

ddgs가 없거나 인터넷이 안 되면 빈 결과 → 가이드라인만으로 답한다.
"""

from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlparse

REGION = "kr-kr"
MAX_RESULTS = 6           # 받아 올 개수 (걸러 낸 뒤 KEEP개만 쓴다)
KEEP = 3
TIMEOUT = 6.0             # 초. 넘으면 검색 없이 답한다
# 믿을 만한 곳(정부·지자체·공공기관)을 앞에, 쇼핑·질문 게시판은 뒤로
TRUSTED = (".go.kr", ".or.kr", "me.go.kr", "keco.or.kr", "kora.or.kr", "seoul.go.kr")
LOW = ("shopping", "coupang", "gmarket", "11st", "auction", "aliexpress", "youtube.com", "kin.naver.com")

_available: bool | None = None


def available() -> bool:
    global _available
    if _available is None:
        import importlib.util
        import sys
        try:
            _available = "ddgs" in sys.modules or importlib.util.find_spec("ddgs") is not None
        except (ImportError, ValueError):
            _available = False
    return _available


def _rank(r: dict) -> int:
    host = urlparse(r.get("href", "")).netloc.lower()
    if any(host.endswith(t) or t in host for t in TRUSTED):
        return 0
    if any(t in host for t in LOW):
        return 2
    return 1


def _clean(text: str, n: int = 260) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:n] + ("…" if len(text) > n else "")


def search(query: str, max_results: int = MAX_RESULTS, keep: int = KEEP, timeout: float = TIMEOUT,
           backend=None) -> list[dict]:
    """[{'title', 'href', 'host', 'body'}]. 실패하면 []. backend: 테스트용 가짜 검색 함수 (query, n) -> list"""
    if backend is None and not available():
        return []
    out: list = []

    def run():
        try:
            if backend is not None:
                out.extend(backend(query, max_results))
            else:
                from ddgs import DDGS
                out.extend(DDGS(timeout=int(timeout)).text(query, region=REGION, max_results=max_results))
        except Exception as e:
            print(f"[web] 검색 실패: {e.__class__.__name__}: {str(e)[:80]}")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    results = []
    seen = set()
    for r in list(out):
        body = _clean(r.get("body", ""))
        if len(body) < 20 or body in seen:
            continue
        seen.add(body)
        results.append({"title": _clean(r.get("title", ""), 60), "href": r.get("href", ""),
                        "host": urlparse(r.get("href", "")).netloc, "body": body})
    results.sort(key=_rank)
    return results[:keep]


def disposal_query(name: str) -> str:
    return f"{name} 분리배출 방법"


class Background:
    """검색을 미리 시작해 두고 나중에 결과를 받는다 (가이드라인 검색·재질 판단과 동시에 진행)."""

    def __init__(self, query: str, enabled: bool = True, backend=None):
        self.query, self.results, self.ms = query, [], 0
        self._t = None
        if enabled and (backend is not None or available()):
            self._t = threading.Thread(target=self._run, args=(backend,), daemon=True)
            self._t.start()

    def _run(self, backend):
        t0 = time.perf_counter()
        self.results = search(self.query, backend=backend)
        self.ms = int((time.perf_counter() - t0) * 1000)

    def get(self, timeout: float = TIMEOUT) -> list[dict]:
        if self._t is not None:
            self._t.join(timeout)
        return list(self.results)
