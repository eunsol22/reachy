"""Load COOKRCP01 and rank sparse ingredient vectors by cosine similarity."""

import csv
import re
import unicodedata
from dataclasses import dataclass
from io import StringIO
from math import sqrt
from pathlib import Path


STEP_COLUMNS = tuple(f"MANUAL{index:02}" for index in range(1, 21))
REQUIRED_COLUMNS = {"RCP_SEQ", "RCP_NM", "RCP_PARTS_DTLS", STEP_COLUMNS[0]}

ALIASES = {
    "계란": ("달걀", "달걀노른자", "계란노른자", "달걀흰자", "계란흰자",
           "달걀 노른자", "계란 노른자", "달걀 흰자", "계란 흰자"),
    "대파": ("굵은 파", "굵은파", "파"),
    "마늘": ("다진마늘", "다진 마늘", "통마늘"),
    "소고기": ("쇠고기", "우육", "소 고기"),
    "돼지고기": ("돈육", "돼지 고기"),
    "닭고기": ("닭", "닭 고기"),
    "고춧가루": ("고추가루", "고추 가루", "고춧 가루"),
    "후추": ("흰 후추", "흰후추", "검은 후추", "검은후추", "후춧가루"),
    "깨": ("참깨", "통깨", "깨소금"),
    "식용유": ("식용 유",),
    "오이": ("백오이", "다다기오이", "백 오이"),
    "부추": ("조선부추", "조선 부추"),
}
CANONICAL = {
    name: canonical
    for canonical, variants in ALIASES.items()
    for name in (canonical, *variants)
}
PANTRY = frozenset({
    "물", "소금", "설탕", "후추", "식용유", "올리브유", "참기름", "들기름",
    "간장", "국간장", "진간장", "식초", "깨",
})
SECTION_LABELS = {
    "재료", "주재료", "부재료", "양념", "양념장", "소스", "고명", "곁들임", "약간",
    "적당량", "기타", "약간씩", "선택", "약간량", "준비",
}
WORD = re.compile(r"[가-힣A-Za-z]+")
QUANTITY = re.compile(
    r"\d+(?:[.,/]\d+)?(?:\s*[-~–]\s*\d+(?:[./]\d+)?)?\s*"
    r"(?:kg|mg|ml|g|l|큰술|작은술|스푼|티스푼|컵|개|장|알|쪽|모|줌|줄기|마리|"
    r"덩이|포기|조각|봉지|봉|팩|꼬집|방울|대|공기)|약간씩?|적당량|조금",
    re.IGNORECASE,
)
STEP_NUMBER = re.compile(r"^\s*(?:\d{1,2}\s*[.)、:]|\(\d{1,2}\))\s*")
STEP_IMAGE_MARK = re.compile(r"(?<=[.!?])[a-z]$")
SECTION_HEADING = re.compile(r"^[ \t]*[●■▶※○•·]+[ \t]*[^:\n]+:[ \t]*", re.MULTILINE)
DISH_SUFFIXES = ("무침", "볶음", "국", "죽", "찜", "구이", "비빔밥")
QUERY_PARTICLES = (
    "이랑|하고|이며|에서|으로|이라도|라도|이나|랑|와|과|도|만|은|는|이|가|을|를|에|"
    "있어요|있어|있고|있습니다|있는데|없어요|없어|없고|없습니다|없는|빼고|제외"
)
PRESENCE = re.compile(
    r"(?P<absent>없(?:어요|어|고|습니다|는데|는)|빼고|제외하고)"
    r"|있(?:어요|어|고|습니다|는데)"
)


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def compact(text: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", normalized(text))


def ingredient_names(details: str, title: str) -> frozenset[str]:
    details = normalized(details)
    title_key = compact(title)
    heading, separator, body = details.partition("\n")
    heading_key = compact(heading)
    if separator and heading_key and (
        heading_key == title_key or (title_key.endswith(heading_key) and heading_key.endswith(DISH_SUFFIXES))
    ):
        details = body
    details = SECTION_HEADING.sub("", details)
    details = re.sub(r"[\[({][^\n\])}]*[\])}]", " ", details)
    details = QUANTITY.sub("\n", details)
    details = re.sub(r"[,:;ㆍ·•\n]+", "\n", details)
    names = set()
    for item in details.splitlines():
        words = WORD.findall(item)
        if not words or "".join(words) == title_key or words[-1] in SECTION_LABELS:
            continue
        term = words[-1]
        for length in (3, 2):
            phrase = " ".join(words[-length:])
            if phrase in CANONICAL:
                term = phrase
                break
        if term == "파" and len(words) >= 2 and words[-2] in {"쪽", "실", "대"}:
            term = words[-2] + term
        names.add(CANONICAL.get(term, term))
    return frozenset(names)


@dataclass(frozen=True)
class Recipe:
    id: str
    name: str
    ingredients: frozenset[str]
    details: str
    steps: tuple[str, ...]


@dataclass(frozen=True)
class Match:
    recipe: Recipe
    score: float
    matched: tuple[str, ...]
    missing: tuple[str, ...]


def load_recipes(path: Path) -> list[Recipe]:
    payload = path.read_bytes()
    for encoding in ("utf-8-sig", "cp949"):
        try:
            decoded = payload.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV 인코딩은 UTF-8 또는 CP949여야 해요.")

    reader = csv.DictReader(StringIO(decoded, newline=""))
    fields = set(reader.fieldnames or [])
    if not REQUIRED_COLUMNS.issubset(fields):
        missing = ", ".join(sorted(REQUIRED_COLUMNS - fields))
        raise ValueError(f"COOKRCP01 형식의 CSV가 필요해요. 누락된 열은 {missing}입니다.")
    recipes = []
    for row in reader:
        name = (row.get("RCP_NM") or "").strip()
        details = (row.get("RCP_PARTS_DTLS") or "").strip()
        steps = []
        for column in STEP_COLUMNS:
            step = STEP_NUMBER.sub("", (row.get(column) or "").strip())
            if row.get(f"MANUAL_IMG{column[-2:]}"):
                step = STEP_IMAGE_MARK.sub("", step)
            if step:
                steps.append(" ".join(step.split()))
        ingredients = ingredient_names(details, name)
        if name and ingredients and steps:
            recipes.append(Recipe(row["RCP_SEQ"], name, ingredients, details, tuple(steps)))
    if not recipes:
        raise ValueError("재료와 조리 단계가 모두 있는 레시피가 없어요.")
    return recipes


class RecipeIndex:
    def __init__(self, recipes: list[Recipe]):
        # A frozenset is a sparse multi-hot vector. Cache its Euclidean norm.
        self.vectors = [(recipe, sqrt(len(recipe.ingredients))) for recipe in recipes]
        vocabulary = set(CANONICAL)
        for recipe in recipes:
            vocabulary.update(recipe.ingredients)
        entries = "|".join(re.escape(term) for term in sorted(vocabulary, key=lambda t: (-len(t), t)))
        self.mentions = re.compile(
            rf"(?<![가-힣a-z])(?:{entries})(?=(?:(?:{QUERY_PARTICLES})*)"
            rf"(?:[^가-힣a-z]|$))"
        )

    def extract_ingredients(self, text: str) -> frozenset[str]:
        def mentions(clause: str) -> set[str]:
            return {CANONICAL.get(match.group(), match.group()) for match in self.mentions.finditer(clause)}

        ingredients: set[str] = set()
        text = normalized(text)
        start = 0
        for verb in PRESENCE.finditer(text):
            found = mentions(text[start:verb.start()])
            if verb.group("absent"):
                ingredients.difference_update(found)
            else:
                ingredients.update(found)
            start = verb.end()
        return frozenset(ingredients | mentions(text[start:]))

    def recommend(self, ingredients: frozenset[str], limit: int = 3) -> list[Match]:
        if not ingredients:
            return []
        query_norm = sqrt(len(ingredients))
        matches = []
        for recipe, norm in self.vectors:
            overlap = ingredients & recipe.ingredients
            if overlap:
                matches.append(Match(
                    recipe, len(overlap) / (query_norm * norm),
                    tuple(sorted(overlap)), tuple(sorted(recipe.ingredients - ingredients - PANTRY)),
                ))
        matches.sort(key=lambda match: (-match.score, -len(match.matched), len(match.missing),
                                        match.recipe.name, match.recipe.id))
        unique = {}
        for match in matches:
            unique.setdefault(compact(match.recipe.name), match)
        return list(unique.values())[:limit]
