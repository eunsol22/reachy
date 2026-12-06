"""YOLO 탐지 결과 + CNN 재질 → 품목 추정 규칙과 가이드라인 검색 키워드.

TrashNet 재질은 6개뿐이라(종이, 골판지, 유리, 금속, 플라스틱, trash) 페트병과 플라스틱 컵,
종이와 종이팩을 구별하지 못한다. 같은 프레임의 YOLO 결과로 품목을 좁힌다.

규칙은 위에서부터 먼저 맞는 것을 쓴다. 표에 한 줄 추가하면 규칙이 늘어난다.
    yolo: YOLO 클래스 이름들 (COCO와 생활용품 어휘 이름을 함께 적는다)
    material: CNN 재질 (문자열이면 정확히 일치해야 적용)
              집합이면 "YOLO 우선 규칙": TrashNet에 없는 재질(비닐, 종이팩 등)을 YOLO로 보완한다.
              CNN 재질이 집합 안에 있거나, CNN이 확신하지 못할 때(LOOSE_OVERRIDE 미만)만 적용한다.
              CNN이 다른 재질을 확신하면 YOLO 오탐으로 보고 적용하지 않는다.
    category: 가이드라인 청크의 품목 분류 (guide_chunks.json의 category와 같은 이름이어야 한다)
"""

from __future__ import annotations

from dataclasses import dataclass

# (yolo 이름들, 재질, 품목 한국어, 가이드라인 품목 분류, 검색어[, 답변 카드])
# 답변 카드를 안 적으면 품목 이름으로 answer_cards에서 찾는다. ""이면 카드 없이 가이드 문장으로 답한다.
_PET = {"bottle", "plastic bottle", "water bottle", "plastic water bottle", "clear plastic bottle"}
_PLASTIC_CONTAINER = {"plastic container", "plastic food container", "takeout food container", "shampoo bottle",
                      "detergent bottle", "plastic lid"}
_Q_PLASTIC = "플라스틱 합성수지 용기 트레이류 음료용기 세정용기"
_ALL = frozenset({"cardboard", "glass", "metal", "paper", "plastic", "trash"})
RULES = [
    (_PET | {"soju bottle", "beer bottle", "wine bottle"}, "plastic", "페트병", "페트병", "투명 페트병 PET 음료 용기 생수병 라벨 뚜껑"),
    ({"soju bottle", "beer bottle"}, "glass", "{yolo}", "유리병류", "소주병 맥주병 청량음료 병 빈용기보증금 소매점 반납",
     "소주병이나 맥주병"),
    ({"bottle", "glass bottle", "wine glass", "wine bottle", "glass jar", "clear plastic bottle", "plastic water bottle"},
     "glass", "유리병", "유리병류", "유리병 음료수병 소주병 맥주병"),
    ({"bottle"}, "metal", "금속 용기", "금속캔", "금속캔 스프레이 부탄가스 용기"),
    ({"cup", "paper cup"}, "paper", "종이컵", "종이팩·종이컵", "종이컵 내용물 비우고 헹구기"),
    ({"cup", "paper cup", "tumbler", "mug", "plastic cup", "yogurt cup"}, "plastic", "플라스틱 컵", "플라스틱류",
     "합성수지 용기 트레이류 음료용기 플라스틱 컵"),
    ({"cup", "mug", "bowl", "plate", "wine glass", "drinking glass"}, "glass", "유리컵", "유리병류", "일반 유리제품 유리잔 맥주컵 내열유리"),
    ({"can", "aluminum can", "soda can", "tin can"}, "metal", "캔", "금속캔", "음료수캔 맥주캔 통조림캔 금속캔"),
    ({"cardboard box", "corrugated cardboard", "egg carton"}, {"cardboard", "paper"}, "종이 상자", "종이류", "종이 상자류 골판지 테이프 제거"),
    ({"milk carton", "juice box"}, {"paper", "cardboard", "plastic", "trash"}, "종이팩", "종이팩·종이컵", "우유팩 종이팩 내용물 헹구기"),
    ({"snack bag", "plastic bag", "candy wrapper"}, {"plastic", "trash"}, "비닐류", "비닐류", "비닐봉지 과자 봉지 비닐류"),
    ({"book", "notebook", "envelope", "sticky notes", "newspaper", "magazine", "sheet of paper", "paper bag"}, "paper",
     "{yolo}", "종이류", "신문지 책자 노트 종이류", "종이"),
    ({"spray bottle", "spray can"}, {"metal", "plastic"}, "스프레이 용기", "금속캔", "스프레이 부탄가스 내용물 비우기"),
    (_PLASTIC_CONTAINER, {"plastic", "trash", "paper", "glass"}, "{yolo}", "플라스틱류", _Q_PLASTIC, "플라스틱"),
    ({"styrofoam"}, {"plastic", "trash", "paper", "cardboard"}, "스티로폼", "발포합성수지", "스티로폼 완충재 발포합성수지"),
    ({"receipt"}, {"paper", "cardboard", "trash", "plastic"}, "영수증", "종이류", "종이조각 고지서 영수증은 어떻게 배출하나요", ""),
    # v7: COCO가 잘 찾는 손에 드는 물건. 재질이 달라도 카드가 재질별로 안내하므로 재질 판단과 상관없이 정한다.
    ({"spoon", "fork"}, _ALL, "{yolo}", "고철류", "고철류 스테인레스 비철금속 이물질이 섞이지 않도록", "수저"),
    ({"knife"}, _ALL, "{yolo}", "고철류", "고철류 스테인레스 비철금속 이물질이 섞이지 않도록", "칼"),
    ({"remote", "mouse", "hair drier"}, _ALL, "{yolo}", "기타", "폐가전제품 소형가전 무상방문 수거 대상품목", "소형 가전"),
    ({"tissue"}, {"paper", "cardboard", "trash", "plastic"}, "휴지", "종이류", "휴지는 재활용이 가능한가요", ""),
]

# YOLO 결과가 없거나 규칙에 없을 때 재질만으로 검색
MATERIAL_ONLY = {
    "cardboard": ("종이 상자", "종이류", "종이 상자류 골판지"),
    "paper": ("종이", "종이류", "신문지 책자 노트 종이류"),
    "glass": ("유리병", "유리병류", "유리병류 음료수병"),
    "metal": ("금속캔", "금속캔", "음료·주류캔 식료품캔 철캔 알루미늄캔"),
    "plastic": ("플라스틱", "플라스틱류", "플라스틱 합성수지 용기 트레이류 음료용기 세정용기"),
    "trash": ("재활용이 어려운 품목", "기타", "재활용이 어려운 폐기물 쓰레기종량제 봉투 혼합 재질 분리"),
}


# 규칙표에 없는 물체는 가이드라인 부록 '품목 사전'에서 이름으로 찾는다.
# YOLO 한국어 이름과 사전 표기가 다를 때만 적는다 (같으면 적지 않아도 된다: 마스크, 칫솔, 가위, 우산, 면봉 …)
DICT_ALIASES = {
    "휴대폰": "휴대전화", "손목시계": "시계", "건전지": "전지", "전구": "백열전구", "펜": "볼펜",
    "치약": "치약용기", "곰 인형": "인형류", "장난감": "장난감류", "비닐봉지": "비닐봉지", "상자": "종이상자",
    "꽃병": "화병", "라이터": "라이터", "면도기": "면도기", "머그컵": "머그컵", "공책": "수첩",
    "휴지심": "종이심", "금속 뚜껑": "유리병 뚜껑", "피자 상자": "피자박스",
    "바나나": "바나나껍질", "오렌지": "오렌지껍질", "곰 인형": "인형류", "인형": "인형류",
    "사과": "상한 음식", "당근": "상한 음식", "브로콜리": "상한 음식", "샌드위치": "상한 음식", "도넛": "상한 음식",
    "케이크": "상한 음식", "헤드셋": "헤드폰", "드라이기": "헤어드라이어", "머리빗": "빗", "헤어브러시": "빗",
    "연필": "연필", "빗": "빗", "모자": "모자", "텔레비전": "텔레비전", "노트북": "노트북",
}


@dataclass
class Item:
    name_ko: str       # 리치가 말할 품목 이름
    category: str      # 가이드라인 품목 분류
    query: str         # 검색어 (한국어)
    rule: str          # 어떤 규칙이 적용됐는지 (디버깅용)
    material: str
    yolo: str | None
    card: str | None = None   # 답변 카드 이름 (answer_cards.CARDS). None이면 name_ko, ""이면 카드 없이 가이드 문장으로


# 물체별 재질 사전확률. CNN 확률과 곱해 재질을 정한다(베이즈 결합).
# TrashNet CNN은 흰 배경 사진으로 배워서 웹캠에서는 확신이 낮다. 물체를 알면 가능한 재질이 좁혀진다.
# 예: 실제 페트병 화면에서 CNN은 종이 0.37 / 플라스틱 0.18 / 유리 0.16 / 금속 0.04였지만
#     병의 사전확률(플라스틱 0.6, 유리 0.3, 금속 0.1)을 곱하면 플라스틱 0.67로 페트병이 된다.
# 값은 가정에서 흔한 비율을 어림한 것이다. 시연 물체에 맞게 조정할 수 있다.
MATERIAL_PRIOR = {
    "bottle": {"plastic": 0.6, "glass": 0.3, "metal": 0.1},
    "plastic bottle": {"plastic": 0.9, "glass": 0.05, "metal": 0.05},
    "glass bottle": {"glass": 0.9, "plastic": 0.1},
    "wine glass": {"glass": 0.95, "plastic": 0.05},
    "cup": {"paper": 0.45, "plastic": 0.4, "glass": 0.1, "metal": 0.05},
    "paper cup": {"paper": 0.9, "plastic": 0.1},
    "mug": {"glass": 0.5, "plastic": 0.3, "metal": 0.2},
    "tumbler": {"plastic": 0.5, "metal": 0.5},
    "can": {"metal": 0.95, "plastic": 0.05},
    "spray bottle": {"metal": 0.6, "plastic": 0.4},
    "cardboard box": {"cardboard": 0.85, "paper": 0.15},
    "milk carton": {"paper": 0.8, "cardboard": 0.2},
    "book": {"paper": 0.9, "cardboard": 0.1}, "notebook": {"paper": 0.9, "cardboard": 0.1},
    "envelope": {"paper": 0.9, "cardboard": 0.1}, "sticky notes": {"paper": 1.0},
    "snack bag": {"plastic": 0.7, "trash": 0.3}, "plastic bag": {"plastic": 0.8, "trash": 0.2},
    "bowl": {"glass": 0.4, "plastic": 0.4, "metal": 0.2}, "plate": {"glass": 0.4, "plastic": 0.4, "metal": 0.2},
    # v6 확장 어휘 (YOLOE)
    "plastic water bottle": {"plastic": 0.85, "glass": 0.15}, "clear plastic bottle": {"plastic": 0.85, "glass": 0.15},
    "soju bottle": {"glass": 0.85, "plastic": 0.15}, "beer bottle": {"glass": 0.85, "plastic": 0.15},
    "wine bottle": {"glass": 0.95, "plastic": 0.05}, "glass jar": {"glass": 0.85, "plastic": 0.15},
    "drinking glass": {"glass": 0.8, "plastic": 0.2},
    "plastic cup": {"plastic": 0.85, "paper": 0.15}, "yogurt cup": {"plastic": 0.9, "paper": 0.1},
    "aluminum can": {"metal": 0.95, "plastic": 0.05}, "soda can": {"metal": 0.95, "plastic": 0.05},
    "tin can": {"metal": 0.95, "plastic": 0.05}, "spray can": {"metal": 0.9, "plastic": 0.1},
    **{n: {"plastic": 0.8, "glass": 0.1, "paper": 0.1} for n in _PLASTIC_CONTAINER},
    **{n: {"paper": 0.85, "cardboard": 0.15} for n in ("newspaper", "magazine", "sheet of paper", "paper bag", "receipt")},
    "juice box": {"paper": 0.8, "cardboard": 0.2},
    "corrugated cardboard": {"cardboard": 0.8, "paper": 0.2}, "egg carton": {"cardboard": 0.6, "paper": 0.4},
    "candy wrapper": {"plastic": 0.7, "trash": 0.3}, "styrofoam": {"plastic": 0.6, "trash": 0.4},
    "tissue": {"paper": 0.5, "trash": 0.5},
}


def fuse_material(cnn_probs: dict, yolo_name: str | None, trust: float = 1.0) -> dict:
    """CNN 재질 확률 × 물체별 재질 사전확률 → 정규화. 물체를 모르면 CNN 그대로.
    trust: 물체 이름을 얼마나 믿는지 (0~1). 1보다 작으면 사전확률을 균등분포와 섞는다.
           확장 어휘(YOLOE) 탐지는 이름이 틀리는 경우가 많아서 낮춰 쓴다."""
    prior = MATERIAL_PRIOR.get(yolo_name or "")
    if not prior or trust <= 0:
        return dict(cnn_probs)
    if trust < 1:
        u = 1 / max(len(cnn_probs), 1)
        prior = {m: trust * prior.get(m, 0.0) + (1 - trust) * u for m in cnn_probs}
    post = {m: cnn_probs.get(m, 0.0) * prior.get(m, 0.0) for m in cnn_probs}
    z = sum(post.values())
    if z <= 1e-9:                    # CNN이 가능한 재질에 거의 0을 줬으면 사전확률을 그대로
        return {m: prior.get(m, 0.0) for m in cnn_probs}
    return {m: v / z for m, v in post.items()}


LOOSE_OVERRIDE = 0.7   # CNN 재질 확률이 이보다 높으면 YOLO 우선 규칙보다 CNN을 믿는다

# 분리배출 대상으로 의미 있는 YOLO 클래스 (규칙표에 나오는 이름 + 품목 사전으로 안내하는 작은 물건)
WASTE_CLASSES = set().union(*(names for names, *_ in RULES)) | {
    "battery", "light bulb", "pizza box", "aluminum foil", "hair brush", "toilet paper roll", "plastic wrap", "metal lid"}


def _loose_ok(mat_rule, material: str, prob: float) -> bool:
    return isinstance(mat_rule, (set, frozenset)) and (material in mat_rule or prob < LOOSE_OVERRIDE)


def infer_item(yolo_name: str | None, material: str, prob: float = 1.0, allow_loose: bool = True) -> Item:
    """품목 추정. 1) YOLO+재질 정확히 일치 → 2) YOLO 우선 규칙(재질이 어울리거나 CNN이 불확실할 때) → 3) 재질만."""
    if yolo_name:
        from object_mapping import to_korean
        for names, mat, item, cat, q, *card in RULES:
            if yolo_name in names and mat == material:
                item = to_korean(yolo_name) if item == "{yolo}" else item    # '{yolo}'는 YOLO 이름 그대로 (책, 공책 …)
                return Item(item, cat, q, f"{yolo_name} + {material}", material, yolo_name, card[0] if card else None)
        for names, mat, item, cat, q, *card in RULES:
            if allow_loose and yolo_name in names and _loose_ok(mat, material, prob):
                item = to_korean(yolo_name) if item == "{yolo}" else item
                return Item(item, cat, q, f"{yolo_name} 우선 (재질 {material} {prob:.2f})", material, yolo_name,
                            card[0] if card else None)
    item, cat, q = MATERIAL_ONLY[material]
    return Item(item, cat, q, f"재질만 ({material})", material, yolo_name)


def is_material_free(yolo_name: str | None) -> bool:
    """YOLO만으로 품목을 정할 수 있는 클래스인지 (CNN이 애매해도 안내할 수 있는 경우)."""
    return bool(yolo_name) and any(yolo_name in names and isinstance(mat, (set, frozenset)) for names, mat, *_ in RULES)


# 재질이 뻔한 물건. 재질 CNN이 이와 다른 재질을 확신하면 물체 이름이 틀렸다고 본다
# (쓰레기 사진 평가에서 누워 있는 유리병을 '칫솔', 상자 모서리를 '포크'로 부르는 경우가 있었다)
_PL = {"plastic", "trash"}
PLAUSIBLE_MATERIALS = {
    "toothbrush": _PL, "mouse": _PL, "remote": _PL, "hair drier": _PL, "cell phone": _PL | {"glass", "metal"},
    "spoon": _PL | {"metal"}, "fork": _PL | {"metal"}, "knife": _PL | {"metal"}, "scissors": _PL | {"metal"},
    "teddy bear": _PL | {"paper", "cardboard"}, "face mask": _PL | {"paper"},
}


# 품목 사전 항목 이름이 실제로 버리는 것과 다를 때 말할 이름 (바나나 → 바나나껍질 항목 → "바나나 껍질은 …")
DICT_SPOKEN = {"바나나": "바나나 껍질", "오렌지": "오렌지 껍질"}


# 질문 문장에 나온 물건 이름 → 품목 (사용자가 직접 말한 이름은 카메라 추정보다 확실하다)
# (정규식, 말할 이름, 가이드라인 품목 분류, 검색어, 답변 카드). 위에서부터 먼저 맞는 것을 쓴다.
# 말할 이름이 "{said}"면 사용자가 말한 그대로 부른다 ("과자 봉지는 비닐류로 …", "택배 박스는 종이류로 …").
TEXT_ITEMS = [
    (r"깨진\s*(유리|병|컵|접시|거울)", "깨진 유리", "유리병류", "깨진 유리 신문지 종량제 봉투", "깨진 유리"),
    (r"페트\s*병|생수\s*병", "{said}", "페트병", "투명 페트병 PET 음료 용기 생수병 라벨 뚜껑", "페트병"),
    (r"PET", "페트병", "페트병", "투명 페트병 PET 음료 용기 생수병 라벨 뚜껑", "페트병"),
    (r"소주\s*병|맥주\s*병|청량음료\s*병", "{said}", "유리병류", "소주병 맥주병 청량음료 병 빈용기보증금 소매점 반납",
     "소주병이나 맥주병"),
    (r"유리\s*병|와인\s*병|음료수\s*병", "{said}", "유리병류", "유리병 음료수병 소주병 맥주병", "유리병"),
    (r"유리\s*컵|유리잔|맥주\s*컵", "{said}", "유리병류", "일반 유리제품 유리잔 맥주컵 내열유리", "유리컵"),
    (r"종이\s*컵", "종이컵", "종이팩·종이컵", "종이컵 내용물 비우고 헹구기", "종이컵"),
    (r"플라스틱\s*컵|일회용\s*컵|테이크아웃\s*컵", "{said}", "플라스틱류", "합성수지 용기 트레이류 음료용기 플라스틱 컵", "플라스틱"),
    (r"우유\s*팩|종이\s*팩|두유\s*팩|주스\s*팩", "{said}", "종이팩·종이컵", "우유팩 종이팩 내용물 헹구기", "종이팩"),
    (r"부탄\s*가스|스프레이|살충제", "{said}", "금속캔", "스프레이 부탄가스 내용물 비우기", "스프레이 용기"),
    (r"캔(?!들)|통조림", "{said}", "금속캔", "음료수캔 맥주캔 통조림캔 금속캔", "캔"),
    (r"택배\s*(상자|박스)|종이\s*(상자|박스)|(?<!피자)(?<!피자 )박스|골판지", "{said}", "종이류", "종이 상자류 골판지 테이프 제거", "종이 상자"),
    (r"과자\s*봉지|라면\s*봉지|비닐\s*봉지|비닐|뽁뽁이|에어캡", "{said}", "비닐류", "비닐봉지 과자 봉지 비닐류", "비닐류"),
    (r"스티로폼", "스티로폼", "발포합성수지", "스티로폼 완충재 발포합성수지", "스티로폼"),
    (r"영수증|고지서|종이\s*조각", "{said}", "종이류", "종이조각 고지서 영수증은 어떻게 배출하나요", ""),
    (r"휴지(?!통)|티슈", "{said}", "종이류", "휴지는 재활용이 가능한가요", ""),
    (r"신문지?|공책|노트(?!북)|잡지|전단지|책(?!상|장)", "{said}", "종이류", "신문지 책자 노트 종이류", "종이"),
    (r"숟가락|수저|스푼|포크|젓가락(?<!나무젓가락)", "{said}", "고철류", "고철류 스테인레스 비철금속 이물질이 섞이지 않도록", "수저"),
    (r"(?<![가-힣])칼(?!국수)|식칼|과도", "{said}", "고철류", "고철류 스테인레스 비철금속 이물질이 섞이지 않도록", "칼"),
    (r"리모컨|마우스(?!패드)|드라이기|헤어\s*드라이어|이어폰|충전기|전기\s*면도기", "{said}", "기타",
     "폐가전제품 소형가전 무상방문 수거 대상품목", "소형 가전"),
    (r"형광등", "형광등", "기타", "폐형광등 전용수거함 깨지지 않도록", "형광등"),
    (r"보조\s*배터리|리튬\s*배터리", "{said}", "기타", "폐건전지 리튬 배터리 전용수거함 폐가전", "보조배터리"),
    (r"(?<![가-힣])가위", "가위", "고철류", "고철류 가위 재질에 맞게 고철 플라스틱 분리", "가위"),
    (r"건전지|폐건전지", "건전지", "기타", "폐건전지 전지 제품에서 분리 주민센터 전용수거함", "건전지"),
    (r"폐?의약품|남은\s*약|약봉지|알약", "남은 약", "기타", "폐의약품 약국 보건소 전용수거함", "의약품"),
    (r"플라스틱\s*(용기|통|병)|샴푸\s*(통|병|용기)?|세제\s*(통|병|용기)", "{said}", "플라스틱류",
     "플라스틱 합성수지 용기 트레이류 음료용기 세정용기", "플라스틱"),
]


def item_from_text(text: str) -> Item | None:
    """질문 문장에서 품목을 찾는다. 없으면 None."""
    import re
    for pat, name, cat, q, card in TEXT_ITEMS:
        m = re.search(pat, text or "")
        if m:
            spoken = re.sub(r"\s+", " ", m.group(0)).strip() if name == "{said}" else name
            return Item(spoken, cat, q, f"질문 속 '{spoken}'", "", None, card)
    return None


def dictionary_name_in_text(text: str, headings: list[str]) -> str | None:
    """질문 문장에 부록 품목 사전의 이름이 있으면 그 표제어를 돌려준다 (긴 이름 먼저, 단어 경계 확인).
    예: '이 빗 어떻게 버려?' → '빗, 헤어브러시'"""
    import re
    boundary = r"(?=$|[\s은는이가을를도랑좀?.,!]|어떻|버)"
    for k, v in DICT_ALIASES.items():          # 휴대폰 → 휴대전화, 건전지 → 전지 …
        if k != v:
            text = re.sub(rf"(?<![가-힣]){re.escape(k)}{boundary}", v, text or "")
    names = []
    for h in headings:
        base = re.sub(r"\(.*?\)", "", h)
        for tok in re.split(r"[,/]", base):
            tok = tok.strip()
            if tok:
                names.append((tok, h))
    for tok, h in sorted(names, key=lambda x: -len(x[0])):
        if re.search(rf"(?<![가-힣]){re.escape(tok)}{boundary}", text or ""):
            return h
    return None
