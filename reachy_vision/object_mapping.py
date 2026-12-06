"""COCO 80개 클래스의 한국어 이름과 조사 처리. (생활용품 어휘의 한국어 이름은 household_vocab.py)"""

from __future__ import annotations

COCO_KO = {
    "person": "사람", "bicycle": "자전거", "car": "자동차", "motorcycle": "오토바이",
    "airplane": "비행기", "bus": "버스", "train": "기차", "truck": "트럭",
    "boat": "배", "traffic light": "신호등", "fire hydrant": "소화전",
    "stop sign": "정지 표지판", "parking meter": "주차 요금기", "bench": "벤치",
    "bird": "새", "cat": "고양이", "dog": "강아지", "horse": "말", "sheep": "양",
    "cow": "소", "elephant": "코끼리", "bear": "곰", "zebra": "얼룩말",
    "giraffe": "기린", "backpack": "백팩", "umbrella": "우산", "handbag": "핸드백",
    "tie": "넥타이", "suitcase": "여행 가방", "frisbee": "원반", "skis": "스키",
    "snowboard": "스노보드", "sports ball": "공", "kite": "연",
    "baseball bat": "야구 방망이", "baseball glove": "야구 글러브",
    "skateboard": "스케이트보드", "surfboard": "서핑보드",
    "tennis racket": "테니스 라켓", "bottle": "병", "wine glass": "와인잔",
    "cup": "컵", "fork": "포크", "knife": "칼", "spoon": "숟가락", "bowl": "그릇",
    "banana": "바나나", "apple": "사과", "sandwich": "샌드위치", "orange": "오렌지",
    "broccoli": "브로콜리", "carrot": "당근", "hot dog": "핫도그", "pizza": "피자",
    "donut": "도넛", "cake": "케이크", "chair": "의자", "couch": "소파",
    "potted plant": "화분", "bed": "침대", "dining table": "식탁", "toilet": "변기",
    "tv": "텔레비전", "laptop": "노트북", "mouse": "마우스", "remote": "리모컨",
    "keyboard": "키보드", "cell phone": "휴대폰", "microwave": "전자레인지",
    "oven": "오븐", "toaster": "토스터", "sink": "싱크대", "refrigerator": "냉장고",
    "book": "책", "clock": "시계", "vase": "꽃병", "scissors": "가위",
    "teddy bear": "곰 인형", "hair drier": "헤어드라이어", "toothbrush": "칫솔",
}


def to_korean(name_en: str) -> str:
    """영문 클래스명을 한국어로. 생활용품 어휘 → COCO 순으로 찾고, 없으면 영문 그대로."""
    from household_vocab import VOCAB_KO
    return VOCAB_KO.get(name_en) or COCO_KO.get(name_en, name_en)


def has_batchim(word: str) -> bool:
    """마지막 글자에 받침이 있는지. 한글이 아니면 False로 본다."""
    if not word:
        return False
    ch = word[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - ord("가")) % 28 != 0
    return False


def ieyo(word: str) -> str:
    """'컵' -> '컵이에요', '가위' -> '가위예요'"""
    return word + ("이에요" if has_batchim(word) else "예요")


def wa(word: str) -> str:
    """'컵' -> '컵과', '가위' -> '가위와'"""
    return word + ("과" if has_batchim(word) else "와")
