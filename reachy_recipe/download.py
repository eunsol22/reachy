"""Download the official COOKRCP01 snapshot and save it as an atomic CSV."""

import csv
import json
import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

from .recipes import REQUIRED_COLUMNS


API = "https://openapi.foodsafetykorea.go.kr/api"
SERVICE = "COOKRCP01"
PAGE_SIZE = 100
DEFAULT_CSV = Path("data/recipes.csv")


def fetch_page(key: str, start: int, end: int) -> tuple[int, list[dict]]:
    url = f"{API}/{quote(key, safe='')}/{SERVICE}/json/{start}/{end}"
    try:
        with urlopen(url, timeout=30) as response:
            payload = json.load(response)
    except HTTPError as error:
        raise ValueError(f"식품안전나라 서버가 HTTP {error.code}을 반환했어요.") from None
    except (URLError, TimeoutError, UnicodeError, json.JSONDecodeError):
        raise ValueError("식품안전나라 API 응답을 읽지 못했어요. 네트워크 상태를 확인해 주세요.") from None

    try:
        data = payload.get(SERVICE, payload)
        code = data["RESULT"]["CODE"]
        if code != "INFO-000":
            raise ValueError(f"식품안전나라 API 오류 {code}. 서비스 이용 승인과 인증키를 확인해 주세요.")
        return int(data["total_count"]), data.get("row", [])
    except (AttributeError, KeyError, TypeError):
        raise ValueError("식품안전나라 응답 형식이 예상과 달라요.") from None


def download_csv(output: Path, *, sample: bool = False) -> int:
    key = "sample" if sample else os.environ.get("FOODSAFETY_API_KEY", "").strip()
    if not key or (not sample and key.casefold() == "sample"):
        raise ValueError("전체 레시피를 받으려면 FOODSAFETY_API_KEY를 설정해 주세요.")
    total, rows = fetch_page(key, 1, 5 if sample else PAGE_SIZE)
    expected = min(total, 5) if sample else total
    start = len(rows) + 1
    while start <= expected:
        page_total, page = fetch_page(key, start, min(start + PAGE_SIZE - 1, expected))
        if page_total != total or not page:
            raise ValueError("다운로드 중 데이터 건수가 바뀌었어요. 다시 실행해 주세요.")
        rows.extend(page)
        start += len(page)

    if not rows or len(rows) != expected:
        raise ValueError(f"총 {expected}건 중 {len(rows)}건을 받았어요. CSV를 저장하지 않았어요.")
    if any(not isinstance(row, dict) or not REQUIRED_COLUMNS <= row.keys() for row in rows):
        raise ValueError("받은 레시피에서 필수 열이 빠졌어요.")
    ids = {str(row["RCP_SEQ"]).strip() for row in rows}
    if len(ids) != expected or "" in ids:
        raise ValueError("받은 레시피에 중복되거나 비어 있는 일련번호가 있어요.")

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=output.parent, delete=False,
        ) as stream:
            temp = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return len(rows)
