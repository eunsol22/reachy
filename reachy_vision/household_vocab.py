"""YOLOE(오픈 어휘 탐지 모델)에 넣을 생활용품 어휘.

YOLOE는 학습 없이 텍스트(영어)로 찾을 물체를 지정할 수 있다. (v6: 분리배출 물건 37개를 더해 생활용품 130종) 여기 목록을 바꾼 뒤
build_vocab_model.py를 다시 실행하면 models/yoloe_household.pt가 새로 만들어진다.

OBJECTS: 인식 대상 (영어 프롬프트, 리치가 말할 한국어 이름)
ABSORBERS: 항상 화면에 있는 것들. 일부러 어휘에 넣어 두고 대상에서는 뺀다.
           넣지 않으면 모델이 손이나 의자를 가장 비슷한 생활용품 이름으로 잘못 부를 수 있다.
"""

# 분리배출에서 자주 보는 물건 (v6에서 추가). 재질이 이름에 드러나는 프롬프트를 써서
# "병"보다 구체적인 이름(페트병, 소주병, 종이컵 …)을 직접 찾게 한다.
WASTE_OBJECTS = [
    ("plastic water bottle", "페트병"), ("clear plastic bottle", "페트병"),
    ("plastic container", "플라스틱 용기"), ("plastic food container", "플라스틱 용기"),
    ("takeout food container", "배달 용기"), ("plastic cup", "플라스틱 컵"),
    ("shampoo bottle", "샴푸 통"), ("detergent bottle", "세제 통"), ("yogurt cup", "요구르트 컵"),
    ("plastic lid", "플라스틱 뚜껑"), ("plastic toy", "장난감"),
    ("wine bottle", "와인병"), ("beer bottle", "맥주병"), ("soju bottle", "소주병"), ("glass jar", "유리병"),
    ("drinking glass", "유리컵"),
    ("aluminum can", "캔"), ("soda can", "캔"), ("tin can", "통조림 캔"), ("spray can", "스프레이 캔"),
    ("aluminum foil", "호일"), ("metal lid", "금속 뚜껑"),
    ("newspaper", "신문지"), ("magazine", "잡지"), ("sheet of paper", "종이"), ("paper bag", "종이 가방"),
    ("receipt", "영수증"), ("juice box", "종이팩"),
    ("pizza box", "피자박스"), ("egg carton", "달걀판"), ("toilet paper roll", "휴지심"),
    ("corrugated cardboard", "골판지"),
    ("candy wrapper", "사탕 껍질"), ("plastic wrap", "랩"), ("styrofoam", "스티로폼"),
    ("tissue", "휴지"), ("hair brush", "빗"),
]

OBJECTS = [
    # 전자기기
    ("cell phone", "휴대폰"), ("remote control", "리모컨"), ("computer mouse", "마우스"),
    ("keyboard", "키보드"), ("laptop", "노트북"), ("earphones", "이어폰"),
    ("headphones", "헤드폰"), ("phone charger", "충전기"), ("power bank", "보조배터리"),
    ("calculator", "계산기"), ("wristwatch", "손목시계"), ("game controller", "게임 컨트롤러"),
    ("camera", "카메라"), ("USB flash drive", "USB 메모리"), ("battery", "건전지"),
    ("light bulb", "전구"), ("flashlight", "손전등"),
    # 문구
    ("pen", "펜"), ("pencil", "연필"), ("eraser", "지우개"), ("ruler", "자"),
    ("scissors", "가위"), ("stapler", "스테이플러"), ("tape", "테이프"), ("glue stick", "딱풀"),
    ("notebook", "공책"), ("book", "책"), ("sticky notes", "포스트잇"), ("envelope", "봉투"),
    ("credit card", "카드"),
    # 개인 소지품·생활용품
    ("wallet", "지갑"), ("glasses", "안경"), ("sunglasses", "선글라스"), ("key", "열쇠"),
    ("face mask", "마스크"), ("cap", "모자"), ("umbrella", "우산"), ("comb", "빗"),
    ("toothbrush", "칫솔"), ("toothpaste", "치약"), ("lipstick", "립스틱"), ("perfume", "향수"),
    ("nail clipper", "손톱깎이"), ("razor", "면도기"), ("tissue box", "휴지"),
    ("cotton swab box", "면봉"), ("hand sanitizer", "손 소독제"), ("lotion", "로션"),
    ("spray bottle", "분무기"), ("towel", "수건"), ("glove", "장갑"), ("sock", "양말"),
    ("shoe", "신발"), ("handbag", "핸드백"), ("backpack", "가방"), ("hair dryer", "헤어드라이어"),
    ("medicine bottle", "약병"), ("candle", "양초"), ("lighter", "라이터"), ("clock", "시계"),
    ("vase", "꽃병"), ("teddy bear", "곰 인형"), ("toy", "장난감"), ("ball", "공"),
    # 주방·용기·음식
    ("cup", "컵"), ("mug", "머그컵"), ("paper cup", "종이컵"), ("tumbler", "텀블러"),
    ("plastic bottle", "페트병"), ("glass bottle", "유리병"), ("can", "캔"),
    ("milk carton", "우유팩"), ("plastic bag", "비닐봉지"), ("cardboard box", "상자"),
    ("bowl", "그릇"), ("plate", "접시"), ("spoon", "숟가락"), ("fork", "포크"),
    ("chopsticks", "젓가락"), ("knife", "칼"),
    ("banana", "바나나"), ("apple", "사과"), ("orange", "오렌지"), ("tomato", "토마토"),
    ("potato", "감자"), ("onion", "양파"), ("carrot", "당근"), ("egg", "달걀"),
    ("bread", "빵"), ("snack bag", "과자 봉지"), ("chocolate bar", "초콜릿"),
    ("candy", "사탕"), ("cup noodles", "컵라면"),
]

ABSORBERS = [
    "person", "hand", "face", "chair", "table", "desk", "computer monitor", "television",
    "door", "window", "curtain", "bed", "sofa", "shelf", "cabinet", "lamp", "potted plant",
    "picture frame", "ceiling light", "air conditioner", "refrigerator", "whiteboard",
]

VOCAB_KO = dict(OBJECTS)
VOCAB_KO.update(dict(WASTE_OBJECTS))
_seen: set[str] = set()
PROMPTS = [en for en, _ in WASTE_OBJECTS + OBJECTS if not (en in _seen or _seen.add(en))] + ABSORBERS
