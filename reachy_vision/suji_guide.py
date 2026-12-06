"""공통 분리배출 안내와 환경부 품목사전의 정확 일치 검색."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

from object_mapping import has_batchim


NATIONAL = "https://www.wasteguide.or.kr/front/bbsList.do?bbsId=BBS_0003"
DICTIONARY = "https://www.wasteguide.or.kr"
SCISSORS = f"{DICTIONARY}/front/dischargeMethod/dictionaryView.do?niIdx=306"
UMBRELLA = f"{DICTIONARY}/front/dischargeMethod/dictionaryView.do?niIdx=303"
TUMBLER = f"{DICTIONARY}/front/dischargeMethod/dictionaryView.do?niIdx=77"
MEDICINE = f"{DICTIONARY}/front/dischargeMethod/dictionaryView.do?niIdx=708"
APPLIANCES = "https://www.15990903.or.kr/portal/cnts/selectContents.do?cntnts_id=A1000005"
CATALOG = Path(__file__).resolve().parent / "data" / "guide" / "guide_chunks.json"
SMALL_ELECTRONICS = (
    "소형 폐가전으로 배출해 주세요. 한두 개는 가까운 소형 폐가전 수거함이나 지정 수거처의 접수 여부를 확인하세요."
)
NONCOMBUSTIBLE = "불연성 폐기물로 분리하고, 배출할 때 쓸 전용 봉투나 마대는 거주지 안내를 확인해 주세요."
PET_PREPARATION = "내용물을 비우고 라벨을 뗀 뒤, 눌러서 뚜껑을 닫고 투명 페트병 수거함에 넣어 주세요."


@dataclass(frozen=True)
class Guide:
    name: str
    speech: str
    sources: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    conditional: bool = False


GUIDES = (
    Guide("책", "책은 종이류로 내놓아요. 비닐 포장이나 스프링이 붙어 있으면 먼저 떼어 주세요.",
          (NATIONAL,), ("책자", "공책", "노트", "책 한 권")),
    Guide("신문지", "신문지는 물기에 젖지 않게 모아서 묶은 뒤 종이류로 내놓아요.",
          (NATIONAL,), ("신문",)),
    Guide("우산", "우산은 가능하면 천과 금속 살을 떼어 천은 종량제 봉투에, 금속 살은 고철류에 내놓아요. "
          "분리하기 어려우면 종량제 봉투에 넣을 수 있는지 확인해 주세요.",
          (UMBRELLA,), ("접이식 우산", "장우산", "양산"), True),
    Guide("가위", "날이 날카로운 가위는 두꺼운 종이로 감싼 뒤 종량제 봉투에 넣어 주세요. "
          "날이 무디고 전부 금속이면 고철류로 내놓을 수 있어요.",
          (SCISSORS,), ("문구용 가위", "종이 가위", "주방 가위"), True),
    Guide("투명 페트병", PET_PREPARATION, (NATIONAL,), ("무색 페트병", "투명 생수 페트병", "투명 생수병")),
    Guide("페트병", "투명한 생수나 음료용 페트병이라면 " + PET_PREPARATION +
          " 색이 있거나 음료용이 아닌 페트 용기는 비우고 헹궈 플라스틱류로 내놓아요.",
          (NATIONAL,), ("PET병", "생수병", "패트병", "페트 용기"), True),
    Guide("플라스틱병", "투명한 음료용 페트병이면 " + PET_PREPARATION +
          " 일반 플라스틱 용기라면 비우고 헹군 다음 다른 재질의 부속품을 떼어 플라스틱류에 내놓아요.",
          (NATIONAL,), ("플라스틱 병", "플라스틱으로 된 병"), True),
    Guide("병", "투명한 음료용 페트병이면 " + PET_PREPARATION +
          " 음료가 담겼던 유리병이면 비우고 헹궈 유리병류로 내놓아요.", (NATIONAL,), ("물병",), True),
    Guide("캔", "음료나 통조림 캔은 내용물을 비우고 헹군 다음 다른 재질의 뚜껑을 떼어 금속캔으로 내놓아요. "
          "가스나 스프레이 캔이면 내용물과 압력이 남아 있는지 먼저 확인해 주세요.",
          (NATIONAL,), ("깡통",), True),
    Guide("음료 캔", "내용물을 비우고 물로 헹군 뒤 다른 재질의 뚜껑을 떼어 금속캔으로 내놓아요.",
          (NATIONAL,), ("음료수 캔", "맥주 캔", "알루미늄 캔", "금속 캔", "통조림 캔", "통조림 깡통")),
    Guide("스프레이캔", "가스나 내용물과 압력이 남은 용기는 일반 금속캔에 섞지 말고 지정 배출 방법을 확인해 주세요. "
          "완전히 비운 용기는 배출 표시를 확인해 금속캔류로 내놓아요.",
          (NATIONAL,), ("스프레이 용기", "가스통", "부탄가스통", "부탄가스", "살충제 캔"), True),
    Guide("유리병", "음료나 식품이 담겼던 유리병은 비우고 헹군 뒤 이물질이 들어가지 않게 유리병류로 내놓아요. "
          "빈용기 보증금 표시가 있으면 판매점에 반납할 수 있어요.",
          (NATIONAL,), ("소주병", "맥주병", "음료 유리병", "와인병")),
    Guide("종이 상자", "테이프와 비닐 코팅 부분을 떼어 내고 납작하게 접어서 종이류로 내놓아요.",
          (NATIONAL,), ("택배 상자", "택배 박스", "골판지 상자", "종이 박스", "골판지")),
    Guide("상자", "골판지 상자면 테이프를 떼고 접어 종이류로 내놓아요. 다른 재질이면 표시된 배출 방법을 확인해 주세요.",
          (NATIONAL,), ("박스",), True),
    Guide("건전지", "쓸 수 없게 된 건전지는 제품에서 빼서 폐건전지 전용 수거함에 넣어 주세요.",
          (NATIONAL,), ("폐건전지", "알카라인 건전지", "충전식 건전지")),
    Guide("보조배터리", "보조배터리는 일반쓰레기나 금속캔에 섞지 말고, 보조배터리를 받는 폐배터리 지정 수거처에 맡겨 주세요. "
          "부풀거나 손상된 경우에는 먼저 수거처에 상태를 알려 주세요.", (NATIONAL, DICTIONARY),
          ("리튬 배터리", "리튬이온 배터리", "부푼 보조배터리"), True),
    Guide("종이팩", "내용물을 비우고 헹군 뒤 납작하게 펴서 말려 주세요. 일반 종이류와 따로 종이팩 전용 수거함에 넣어요.",
          (NATIONAL,), ("우유팩", "주스팩", "우유 종이팩", "멸균팩", "두유팩")),
    Guide("도자기 머그컵", "도자기 컵은 " + NONCOMBUSTIBLE,
          (NATIONAL,), ("도자기 컵", "세라믹 머그컵", "도자기 머그잔", "도자기 그릇", "도자기류"), True),
    Guide("머그컵", "도자기나 내열유리 머그컵은 " + NONCOMBUSTIBLE +
          " 금속이나 재활용 표시가 있는 플라스틱이면 재질에 맞는 수거함을 확인하세요.",
          (NATIONAL,), ("머그잔", "머그"), True),
    Guide("컵", "종이컵이면 비우고 헹궈 종이컵 배출 기준에 맞춰 내놓아요. 일회용 플라스틱 컵은 헹궈 플라스틱류에, "
          "도자기나 내열유리 컵은 불연성 폐기물 기준에 맞춰 배출해 주세요.",
          (NATIONAL,), ("그릇", "와인잔", "유리컵"), True),
    Guide("종이컵", "내용물을 비우고 물로 헹군 뒤 눌러서 모아 배출해 주세요. 양면 코팅 제품이나 보증금 표시가 있는 컵은 표시된 방법을 확인하세요.",
          (NATIONAL,), ("일회용 종이컵",), True),
    Guide("플라스틱 컵", "일회용 플라스틱 컵이면 내용물을 비우고 헹군 뒤 플라스틱류에 내놓아요. 뚜껑과 빨대는 분리해 주세요.",
          (NATIONAL,), ("일회용 플라스틱 컵",), True),
    Guide("텀블러", "뚜껑과 몸통을 나누고 금속은 고철류에, 단일 플라스틱은 해당 플라스틱류에 내놓아요. "
          "분리하기 어려운 혼합 재질은 종량제 봉투 배출 여부를 확인해 주세요.",
          (TUMBLER,), ("보온병", "스테인리스 텀블러", "스텐 텀블러"), True),
    Guide("헤어드라이어", SMALL_ELECTRONICS, (APPLIANCES,), ("드라이기", "헤어드라이기", "드라이어", "머리 말리는 드라이기")),
    Guide("휴대폰", SMALL_ELECTRONICS, (APPLIANCES,), ("핸드폰", "스마트폰", "휴대전화")),
    Guide("키보드", SMALL_ELECTRONICS, (APPLIANCES,), ("컴퓨터 키보드",)),
    Guide("소형 가전", SMALL_ELECTRONICS, (APPLIANCES,), ("소형 폐가전", "리모컨", "마우스", "컴퓨터 마우스")),
    Guide("깨진 유리", "깨진 유리는 수거하는 사람이 다치지 않게 두꺼운 종이로 감싸 표시해 주세요. " + NONCOMBUSTIBLE,
          (NATIONAL,), ("깨진 유리컵", "깨진 유리병", "깨진 거울"), True),
    Guide("거울", "작은 거울은 " + NONCOMBUSTIBLE + " 큰 거울은 대형폐기물로 접수하는 기준을 확인해 주세요.",
          (NATIONAL,), ("벽거울", "전신 거울"), True),
    Guide("형광등", "형광등은 깨지지 않게 폐형광등 전용 수거함에 넣어요. 이미 깨졌다면 일반 수거함에 넣기 전에 해당 처리 방법을 확인하세요.",
          (NATIONAL,), ("폐형광등",), True),
    Guide("폐의약품", "먹다 남은 약은 폐의약품 전용 수거함에 넣어 주세요. 가까운 약국, 보건소, 주민센터에 수거함이 있는지 확인할 수 있어요.",
          (MEDICINE,), ("남은 약", "먹다 남은 약", "약", "알약", "감기약", "물약", "폐약")),
    Guide("영수증", "마트 영수증처럼 감열지로 된 종이는 종량제 봉투에 넣어 주세요.",
          (NATIONAL,), ("감열지", "마트 영수증", "택배 송장")),
    Guide("사용한 휴지", "사용한 휴지와 물티슈는 종량제 봉투에 넣어 주세요.",
          (NATIONAL,), ("휴지", "화장지", "물티슈")),
    Guide("헌옷", "깨끗해서 다시 입을 수 있는 옷은 헌옷 수거함에 넣어 주세요. "
          "오염됐거나 심하게 해진 옷은 종량제 봉투로 배출해요.",
          (NATIONAL,), ("옷", "의류", "헌 의류", "티셔츠"), True),
    Guide("빨대", "작은 일회용 빨대는 컵과 분리해 주세요. 보통 종량제 봉투로 배출하고, 제품의 분리배출 표시가 있으면 그 표시를 따르세요.",
          (NATIONAL, DICTIONARY), ("플라스틱 빨대", "종이 빨대"), True),
    Guide("칫솔", "솔과 손잡이가 붙어 있는 일반 칫솔은 종량제 봉투에 넣어 주세요. 전동칫솔은 폐가전 수거처를 확인하세요.",
          (NATIONAL, APPLIANCES), ("일반 칫솔",), True),
    Guide("손목시계", "손목시계는 먼저 뒷면의 건전지를 빼서 폐건전지 수거함에 넣어 주세요. 시계 본체는 금속과 줄이 섞여 있어서 종량제 봉투에 넣으면 돼요.",
          (NATIONAL,), ("손목 시계", "전자시계", "아날로그 시계"), False),
    Guide("시계", "시계는 건전지를 빼서 폐건전지 수거함에 넣고, 본체는 종량제 봉투에 넣어 주세요. 봉투에 안 들어가는 큰 시계는 대형폐기물로 신고해 주세요.",
          (NATIONAL,), ("벽시계", "탁상시계"), False),
    Guide("화장품 병", "내용물을 비우고 펌프나 뚜껑을 뗀 뒤, 유리병이면 유리병류로, 플라스틱 병이면 플라스틱류로 내놓아요. "
          "펌프는 안에 금속 스프링이 있어서 종량제 봉투에 넣어 주세요.",
          (NATIONAL,), ("화장품 용기", "화장품 유리병", "파운데이션 병", "로션 병", "스킨 병"), True),
    Guide("머리빗", "플라스틱으로만 된 빗은 플라스틱류로 내놓아요. 나무 빗이나 쿠션이 달린 빗처럼 재질이 섞인 빗은 종량제 봉투에 넣어 주세요.",
          (NATIONAL,), ("빗", "헤어브러시", "헤어 브러시", "브러시 빗"), True),
    Guide("작은 플라스틱 용기", "안을 비우고 헹군 뒤 다른 재질의 라벨이나 뚜껑을 떼어 플라스틱류로 내놓아요.",
          (NATIONAL,), ("샴푸 통", "세제 통", "배달 용기", "플라스틱 용기")),
    Guide("비닐봉지", "내용물과 이물질을 털어 깨끗한 것만 비닐류로 배출하고, 오염이 지워지지 않으면 종량제 봉투에 넣어요.",
          (NATIONAL,), ("과자 봉지", "빵 봉지", "뽁뽁이", "라면 봉지", "비닐"), True),
    Guide("종이", "깨끗하고 마른 종이는 종이류로 배출해요. 감열지 영수증, 오염된 종이, 다른 재질이 붙은 종이는 따로 분리해 주세요.",
          (NATIONAL,), ("폐지", "종이 쪼가리"), True),
    Guide("플라스틱", "재활용 표시가 있는 플라스틱 용기나 트레이는 비우고 헹군 뒤 다른 재질의 부속품을 떼어 배출해요. "
          "복합재질이나 전자제품이면 제품 종류와 표시부터 확인해 주세요.",
          (NATIONAL,), ("플라스틱 재질", "피피", "PP 용기", "PE 용기"), True),
    Guide("고철", "이물질을 떼고 철이나 스테인리스로 된 부품은 고철류 수거함에 넣어요. "
          "전기가 들어가는 제품은 폐가전으로 따로 배출해 주세요.", (NATIONAL,), ("고철류",)),
    Guide("프라이팬", "프라이팬처럼 대부분 금속인 조리도구는 이물질을 치우고 고철류로 내놓아 주세요.",
          (f"{DICTIONARY}/front/dischargeMethod/dictionaryView.do?niIdx=565",), ("후라이팬", "프라이 팬")),
)


def _key(text):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text).casefold())


@lru_cache(maxsize=1)
def _guides_by_alias():
    """Keep ambiguous dictionary names qualified and prefer reviewed current cards."""
    found = defaultdict(list)
    try:
        catalog = json.loads(CATALOG.read_bytes())["chunks"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        catalog = []
    for row in catalog:
        if row["category"] != "품목사전":
            continue
        heading = row["heading"].strip()
        body = row["text"].partition(":")[2].strip().replace(" / ", " ")
        if not body or not re.search(r"배출|처리|신고|반납", body):
            continue
        # These old entries need an updated pathway or a safety-specific card.
        if any(word in heading for word in ("가스", "농약", "살충제", "배터리", "형광등", "페트병", "빨대", "폐유")):
            continue
        body = re.sub(r"(?:쓰레기\s*)?종량제\s*봉투", "종량제 봉투", body).rstrip(" .")
        body = re.sub(r"(?:하여\s*)?배출$", "배출해 주세요", body)
        if not re.search(r"[요다]$", body):
            body += "해 주세요"
        topic = "은" if has_batchim(heading.rstrip(")")) else "는"
        source = f"재활용품 분리배출 가이드라인(2018) {row['page_start']}쪽"
        guide = Guide(heading, f"{heading}{topic} {body}.", (source, NATIONAL),
                      conditional=bool(re.search(r"경우|크기|재질|지역|참조|참고", body)))
        for title in (heading, *heading.split(",")):
            for alias in (title, re.sub(r"\([^)]*\)", "", title)):
                key = _key(alias)
                if key and guide not in found[key]:
                    found[key].append(guide)
    guides = {key: matches[0] for key, matches in found.items() if len(matches) == 1}
    for guide in GUIDES:
        for alias in (guide.name, *guide.aliases):
            guides[_key(alias)] = guide
    return guides


def guide_for(name):
    return _guides_by_alias().get(_key(name))


_ACTION = re.compile(r"분리\s*(?:배출|수거|해서)?|재활용|폐기(?:처리)?|"
                     r"버리[가-힣]*|버려[가-힣]*|버릴[가-힣]*|내놓[가-힣]*|내놔[가-힣]*")
_FILL = (
    r"(?:이건|(?:이거|이것|저거|그거)(?:는|은|를|을)?|어떻게|어디[에로다]?|"
    r"어떤\s*(?:쓰레기통|수거함)(?:에|으로)?|무슨|안녕|리치야|그럼|혹시|그러면|좀|"
    r"(?:수지구|구로구|용인시)|[가-힣]{2,6}(?:구|시|군)(?:에서는|에서)|"
    r"다\s*(?:쓴|마신)|오래된|고장\s*난|쓰던)"
)
_END = (
    r"(?:하는\s*(?:법|방법)|할\s*수\s*(?:있어(?:요)?|있나요)|해야\s*해요?|하면\s*돼요?|하면|해\s*줘(?:요)?|"
    r"해야|해요?|되나요|돼요?|가능(?:해요?|한가요)?|넣(?:어|어요|으면\s*돼요?)|방법|요령|"
    r"알려\s*(?:줘(?:요)?|주세요)|부탁해(?:요)?)"
)
_TAIL = re.compile(r"(?:인데요|인데|이라면|은|는|이|가|을|를|도)$")


def is_recycling_question(text: str) -> bool:
    return bool(_ACTION.search(text) or re.search(r"쓰레기통|종량제|수거함", text))


def question_subject(text: str) -> tuple[str, Guide | None]:
    """Find a whole named item or let the caller use the camera for deictic questions."""
    text = re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFKC", text or "").casefold())
    text = _ACTION.sub(" ", text)
    text = re.sub(rf"(?<!\w)(?:{_FILL}|{_END})(?!\w)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or re.fullmatch(
        r"(?:(?:내\s*손에|손에|내가)\s*)?(?:들고\s*있는\s*|든\s*)?"
        r"(?:이\s*)?(?:물건|제품|쓰레기|거|것)(?:은|는|을|를|이|가)?", text
    ):
        return "camera", None
    if text.startswith("이 "):
        text = text[2:]
    guide = guide_for(text) or guide_for(_TAIL.sub("", text))
    return ("named", guide) if guide else ("unsupported", None)


# ---------------------------------------------------------------- 등록한 시연 물건 (재질을 등록할 때 정함)
# 이름만으로는 재질에 따라 답이 갈리는 물건. 등록한 재질로 한 가지 답을 말한다.
MATERIAL_DEPENDENT = {"머그컵", "컵", "텀블러", "머리빗", "화장품 병", "플라스틱병", "병", "상자", "그릇", "도자기 머그컵"}
_CONTAINER_WORDS = re.compile(r"병|통|용기|컵|캔|팩|봉지|상자|박스|트레이|도시락|그릇|텀블러")
BY_MATERIAL = {
    "금속": ("{t} 금속이라 고철류로 내놓으면 돼요.", "플라스틱 뚜껑이나 고무 패킹은 떼어서 따로 버려 주세요."),
    "도자기": ("{t} 도자기라서 재활용이 안 돼요. 불연성 폐기물로 버려 주세요.",
             "불연성 폐기물용 마대나 봉투는 사는 곳 안내를 확인해 주세요."),
    "유리": ("{t} 유리라서 {wash}유리병류로 내놓아요.", "다른 재질로 된 뚜껑은 떼어 주세요."),
    "플라스틱": ("{t} 플라스틱이라 {wash}플라스틱류로 내놓아요.", "다른 재질이 붙어 있으면 떼어 주세요."),
    "종이": ("{t} 종이류로 내놓아요.", "비닐이나 테이프가 붙어 있으면 떼어 주세요."),
    "골판지": ("{t} 테이프를 떼고 납작하게 접어서 종이류로 내놓아요.", ""),
    "비닐": ("{t} 이물질을 털어서 깨끗한 것만 비닐류로 내놓아요.", ""),
    "스티로폼": ("{t} 이물질 없이 깨끗한 것만 스티로폼끼리 모아 내놓아요.", "붙어 있는 테이프나 스티커는 떼어 주세요."),
    "나무": ("{t} 나무라서 재활용이 안 돼요. 종량제 봉투에 넣어 주세요.", ""),
    "고무": ("{t} 고무라서 재활용이 안 돼요. 종량제 봉투에 넣어 주세요.", ""),
    "천": ("{t} 종량제 봉투에 넣어 주세요.", ""),
}
EXTRA_TIPS = {("화장품 병", "유리"): "펌프는 안에 금속 스프링이 있어서 떼어 종량제 봉투에 넣어 주세요.",
              ("화장품 병", "플라스틱"): "펌프는 안에 금속 스프링이 있어서 떼어 종량제 봉투에 넣어 주세요."}


def registered_guide(name: str, material: str, guide_name: str = "") -> Guide | None:
    """등록한 물건 이름과 재질로 안내. 이름만으로 답이 정해지는 물건(가위·칫솔·페트병)은 그 답을 쓴다.
    guide_name: items.json에 적어 둔 안내 이름 (예: 페트병 → 투명 페트병). 있으면 그 안내를 쓴다."""
    chosen = guide_for(guide_name) if guide_name else None
    if chosen is not None:
        speech = chosen.speech
        if not speech.startswith(name):
            speech = name + ("은 " if has_batchim(name) else "는 ") + speech
        return Guide(name, speech, chosen.sources)
    guide = guide_for(name)
    dependent = guide is None or guide.name in MATERIAL_DEPENDENT or name in MATERIAL_DEPENDENT
    if guide is not None and not dependent:
        first = re.split(r"[.!?]", guide.speech)[0]
        if name in first or guide.name in first:
            return guide
        return Guide(name, name + ("은 " if has_batchim(name) else "는 ") + guide.speech, guide.sources)
    if material not in BY_MATERIAL:            # 섞임·모름
        return guide
    first, tip = BY_MATERIAL[material]
    topic = name + ("은" if has_batchim(name) else "는")
    wash = "안을 비우고 헹군 뒤 " if _CONTAINER_WORDS.search(name) else ""
    extra = EXTRA_TIPS.get((name, material))
    tips = [extra] if extra else ([tip] if tip and (wash or material in ("금속", "도자기", "유리", "플라스틱")) else [])
    if material == "금속" and not _CONTAINER_WORDS.search(name):
        tips = ["다른 재질이 붙어 있으면 떼어 주세요."]
    speech = " ".join([first.format(t=topic, wash=wash), *tips]).strip()
    sources = tuple(guide.sources) if guide else (NATIONAL,)
    return Guide(name, speech, sources)
