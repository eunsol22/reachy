"""자체 점검: 품목 규칙, 애매함 판단, 답변 후처리, 템플릿, handle() 분기 테스트.

카메라·리치·학습 모델·PDF·Ollama 없이 실행된다(가짜 부품을 끼워서 분기만 검사).
    python tools/self_test.py
"""


import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해
import numpy as np

import answer_generator as ag
import recycling_assistant as ra
import vlm_recognizer as vlm
import web_search

import web_cards
web_cards.PATH = _Path(__file__).resolve().parent / "_no_such_web_cards.json"   # 만들어 둔 웹 답이 있어도 점검에 안 섞이게
vlm.ENABLED = False          # 기본은 YOLO 경로 (gemma3 경로는 아래에서 따로 켠다)
ra.USE_WEB = False           # 웹 검색도 아래에서 가짜 검색으로만
from item_rules import infer_item, is_material_free, RULES, MATERIAL_ONLY
from object_detection import Detection, Selection
from waste_classifier import MaterialResult, crop_region

fails = 0


def check(title, got, expected):
    global fails
    ok = got == expected
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {title}: {got!r}" + ("" if ok else f"  (기대: {expected!r})"))


# ---------------------------------------------------------------- 품목 규칙
check("bottle+plastic → 페트병", infer_item("bottle", "plastic").name_ko, "페트병")
check("bottle+glass → 유리병", infer_item("bottle", "glass").name_ko, "유리병")
check("cup+paper → 종이컵", infer_item("cup", "paper").name_ko, "종이컵")
check("cup+plastic → 플라스틱 컵", infer_item("cup", "plastic").name_ko, "플라스틱 컵")
check("YOLO 어휘 이름도 규칙 적용 (plastic bottle)", infer_item("plastic bottle", "plastic").name_ko, "페트병")
check("YOLO 없음 → 재질만", infer_item(None, "metal").rule, "재질만 (metal)")
check("책 규칙은 YOLO 이름으로 말함", infer_item("book", "paper").name_ko, "책")
check("원문 오타는 말할 때만 교정", ag.to_speech("종량제 종투에 담을 수 없는 경우 대형페기물로 배출"), "종량제 봉투에 담을 수 없는 경우 대형폐기물로 배출.")
check("규칙에 없는 조합 → 재질만", infer_item("bottle", "paper").name_ko, "종이")
check("과자 봉지는 재질 무관 비닐류", infer_item("snack bag", "trash").name_ko, "비닐류")
check("YOLO 우선 규칙 클래스 판정", (is_material_free("milk carton"), is_material_free("bottle"), is_material_free(None)), (True, False, False))
check("CNN이 금속을 확신하면 YOLO '과자 봉지' 오탐 무시", infer_item("snack bag", "metal", 0.95).name_ko, "금속캔")
check("CNN이 불확실하면 YOLO '과자 봉지' 우선", infer_item("snack bag", "metal", 0.5).name_ko, "비닐류")
cats = {"종이류", "종이팩·종이컵", "금속캔", "고철류", "유리병류", "페트병", "플라스틱류", "비닐류", "발포합성수지", "기타", "세부요령"}
check("규칙의 품목 분류가 목차 이름과 일치", sorted(({r[3] for r in RULES} | {v[1] for v in MATERIAL_ONLY.values()}) - cats), [])

# ---------------------------------------------------------------- 자르기
check("박스 없으면 가운데", crop_region((480, 640, 3), None)[1], "center")
r, m = crop_region((480, 640, 3), (300, 200, 360, 300))
check("박스 있으면 박스 기준 + 여백 + 화면 안", (m, r[0] >= 0 and r[2] <= 640 and r[3] <= 480, r[0] < 300 and r[2] > 360), ("box", True, True))

# ---------------------------------------------------------------- 답변 후처리
check("TTS 정리: 기호·괄호·마크다운 제거, 3문장", ag.to_speech("**페트병**은 (중요) 비워 주세요.\n- 라벨을 떼요. 뚜껑을 닫아요. 넷째 문장."),
      "페트병은 비워 주세요. 라벨을 떼요. 뚜껑을 닫아요.")
check("TTS 정리: 되묻는 문장은 뺀다", ag.to_speech("캔은 헹궈서 버려 주세요. 더 궁금한 거 있어요?"), "캔은 헹궈서 버려 주세요.")
chunk = {"category": "페트병", "page_start": 3, "page_end": 3, "heading": "세부요령: 페트병",
         "text": "● 배출방법\n- 내용물을 비우고 물로 헹구는 등 이물질을 제거하여 배출\n- 부착상표, 부속품 등 본체와 다른 재질은 제거한 후 배출"}
can = dict(chunk, category="금속캔", heading="세부요령: 금속캔",
           text="● 배출방법\n- 내용물을 비우고 물로 헹구는 등 이물질을 제거하여 배출\n- 담배꽁초 등 이물질을 넣지 않고 배출")
brush = {"category": "품목사전", "page_start": 30, "heading": "칫솔", "text": "칫솔: 쓰레기종량제 봉투로 배출"}

# 말투 바꾸기 (공문서 → 말)
from answer_cards import colloquial, compose, CARDS
check("말투: 헹구기 문장", colloquial("내용물을 비우고 물로 헹구는 등 이물질을 제거하여 배출"), "안을 비우고 물로 한 번 헹군 다음 버려 주세요.")
check("말투: 부착상표", colloquial("부착상표 등 스티로폼과 다른 재질은 제거한 후 배출"), "라벨 같은 다른 재질은 떼어 내고 버려 주세요.")
check("말투: 합니다체", colloquial("깨진 유리는 신문지에 싸서 종량제 봉투로 배출합니다."), "깨진 유리는 신문지에 싸서 종량제 봉투에 버려 주세요.")
check("말투: 보증금", colloquial("소주, 맥주 등 빈용기보증금 대상 유리병은 소매점 등으로 반납하여 보증금 환급"),
      "소주, 맥주 같은 보증금 대상 유리병은 소매점 같은 곳으로 반납하면 보증금을 돌려받을 수 있어요.")
check("말투: 'A, B는' → 'A랑 B는'", colloquial("페트병 라벨, 뚜껑은 가급적 분리해서 별도 배출합니다."), "페트병 라벨이랑 뚜껑은 되도록 분리해서 따로 버려 주세요.")
all_cards = [compose(k, c, st, "플라스틱") for k, c in CARDS.items() for st in ("sure", "uncertain", "material")]
check("카드 답에 공문서 말투(배출해/이물질/가급적/부착상표) 없음",
      [t for t in all_cards if any(w in t.replace("분리배출", "") for w in ("배출", "이물질", "가급적", "부착상표"))], [])
check("카드 답은 3문장·150자 이내", [t for t in all_cards if t.count(".") > 3 or len(t) > 150], [])

# 템플릿 (LLM 없이)
check("템플릿: 페트병 카드", ag.template_answer("페트병", [chunk], "sure"),
      "페트병은 플라스틱류로 분리배출하면 돼요. 안을 비우고 물로 한 번 헹궈 주세요. 라벨이랑 뚜껑은 되도록 떼어서 따로 버려 주세요.")
check("템플릿: 확실하지 않음", ag.template_answer("캔", [can], "uncertain").startswith("확실하진 않지만 캔 같아요. 그렇다면 캔류로"), True)
check("템플릿: 재질만 앎", ag.template_answer("플라스틱", [chunk], "material", material_name="플라스틱")
      .startswith("플라스틱으로 된 물건 같아요. 플라스틱류로 분리배출하면 돼요."), True)
check("템플릿: 재활용 어려움", ag.template_answer("재활용이 어려운 품목", [chunk], "cautious").startswith("재활용이 어려운 물건 같아요."), True)
check("템플릿: 카드 없는 품목은 근거 문장을 말투만 바꿔서", ag.template_answer("화장품 용기", [chunk], "sure", card_key=""),
      "화장품 용기는 안을 비우고 물로 한 번 헹군 다음 버려 주세요. 라벨이나 뚜껑처럼 다른 재질은 떼어 내고 버려 주세요.")
faq = {"category": "페트병", "page_start": 9, "heading": "FAQ: 페트병 라벨, 뚜껑은 어떻게 배출하나요?",
       "text": "Q : 페트병 라벨, 뚜껑은 어떻게 배출하나요?\nA : 페트병 라벨, 뚜껑은 가급적 분리해서 별도 배출합니다."}
t = ag.template_answer("페트병", [faq, chunk], "text", question="페트병 라벨은 떼야 돼?")
check("템플릿: 세부 질문(라벨)이면 FAQ 답부터, 같은 팁은 반복 안 함",
      (t.startswith("페트병 라벨이랑 뚜껑은 되도록 분리해서 따로 버려 주세요. 페트병은 플라스틱류로"), t.count("라벨")), (True, 1))
check("템플릿: 세부 질문이 아니면 FAQ보다 카드", ag.template_answer("페트병", [faq, chunk], "text", question="페트병 어떻게 버려?")
      .startswith("페트병은 플라스틱류로 분리배출하면 돼요."), True)
check("사전 답변: 단순 항목", ag.dictionary_answer("라이터", {"text": "라이터 (일회용): 모두 사용한 후 / 종량제 봉투로 배출"}),
      "라이터는 모두 사용한 다음 종량제 봉투에 버려 주세요.")
check("사전 답변: 재질별 항목", ag.dictionary_answer("컵", {"text": "컵: 대상 : 도자기·유리 컵 → 불연성종량제 / 대상 : 플라스틱컵 → 플라스틱"}),
      "컵은 재질에 따라 달라요. 도자기·유리 컵은 불연성 쓰레기로, 플라스틱컵은 플라스틱류로 버려 주세요.")
check("사전 답변: ※ 참고 문구 제외", ag.dictionary_answer("휴대폰", {"text": "휴대전화: 폐가전제품으로 배출 / ※우체국 보상판매 이용 가능"}),
      "휴대폰은 폐가전제품으로 버려 주세요.")
check("사전 답변: 본문에 주제어가 있으면 '○○의 경우'", ag.dictionary_answer("피자박스", {"text": "피자박스: 기름에 오염된 내부 종이는 / 종량제봉투로 배출"}),
      "피자박스의 경우 기름에 오염된 내부 종이는 종량제 봉투에 버려 주세요.")

# 프롬프트 (예전 RAG 챗봇처럼 시스템 프롬프트 + 예시 대화 + 근거)
msgs = ag.build_messages("페트병", [faq, chunk], "uncertain", question="페트병 라벨은 떼야 돼?")
u = msgs[-1]["content"]
check("프롬프트: 시스템 + 예시 3쌍 + 질문", ([m["role"] for m in msgs][:2], len(msgs), "지어내지" in msgs[0]["content"]), (["system", "user"], 8, True))
check("프롬프트: 질문·인식 상태·핵심 요령·원문 쪽수", ("[질문] 페트병 라벨은 떼야 돼?" in u, "확실하지 않음" in u,
                                              "- 안을 비우고 물로 한 번 헹궈 주세요." in u, "(페트병, 9쪽)" in u), (True, True, True, True))
check("문자열 LLM용 프롬프트에도 예시와 입력", ("예시 답:" in ag.build_prompt("페트병", [chunk]), "[핵심 요령]" in ag.build_prompt("페트병", [chunk])), (True, True))

# LLM 답 검증: 바꿔 끼운 LLM 함수로 여러 경우를 흉내 낸다
def llm(text):
    ag.set_llm(lambda prompt: text)

def boom(prompt):
    raise TimeoutError("timed out")

llm("페트병이네요. 안을 비우고 물로 헹군 다음, 라벨은 떼서 플라스틱류로 버려 주세요.")
check("LLM 자연스러운 답 → 채택", ag.generate("페트병", [chunk]), ("페트병이네요. 안을 비우고 물로 헹군 다음, 라벨은 떼서 플라스틱류로 버려 주세요.", "llm", None))
llm("페트병은 동 주민센터에 가져다 주세요. 안을 비워 주세요.")
check("근거에 없는 장소 → 카드로", ag.generate("페트병", [chunk])[1:], ("template", "근거에 없는 배출 장소(주민센터)"))
llm("페트병은 3번 헹궈서 버려 주세요.")
check("근거에 없는 숫자 → 카드로", ag.generate("페트병", [chunk])[1:], ("template", "근거에 없는 숫자(3)"))
llm("페트병은 아무 데나 두시면 알아서 가져가요.")
check("근거와 맞는 요령 없음 → 카드로", ag.generate("페트병", [chunk])[1:], ("template", "근거와 맞는 요령이 없음"))
llm("페트병은 PET라서 헹궈서 버려요.")
check("영어 → 카드로", ag.generate("페트병", [chunk])[1:], ("template", "영어 섞임(PET)"))
llm("칫솔은 플라스틱류로 분리배출하면 돼요.")
check("종량제 품목을 분리배출하라고 함 → 사전 답으로", ag.generate("칫솔", [brush], "text", category="품목사전"),
      ("칫솔은 종량제 봉투에 버려 주세요.", "template", "종량제 품목을 분리배출한다고 함"))
llm("칫솔은 분리배출 대상이 아니라서 종량제 봉투에 버리면 돼요.")
check("'분리배출 대상이 아니라서'는 통과", ag.generate("칫솔", [brush], "text", category="품목사전")[1], "llm")
llm("페트병은 안을 비우고 헹궈 주세요.")
check("캔 질문에 페트병으로 답하면 → 카드로", ag.generate("캔", [can])[1:], ("template", "다른 품목 이름으로 답함"))
llm("<think>음</think>캔은 안을 비우고 헹군 다음 캔류로 버려 주세요.")
r_ = ag.generate("캔", [can], "uncertain")
check("think 태그 제거 + 확실하지 않으면 앞에 붙임", (r_[0], r_[1]), ("확실하진 않지만 캔 같아요. 캔은 안을 비우고 헹군 다음 캔류로 버려 주세요.", "llm"))
ag.set_llm(boom)
check("LLM 실패(시간 초과) → 카드", ag.generate("페트병", [chunk])[1:], ("template", "TimeoutError: timed out"))
_calls = []
ag.set_llm(lambda p: _calls.append(1) or "페트병은 안을 비우고 헹궈 주세요.")
check("한 번 시간 초과 뒤에는 LLM을 부르지 않고 바로 카드 (시연 중 매번 기다리지 않게)",
      (ag.generate("페트병", [chunk])[1], len(_calls)), ("template", 0))
ag.reset_speed()
check("reset_speed() 뒤에는 다시 LLM", ag.generate("페트병", [chunk])[1], "llm")
check("use_llm=False → 카드", ag.generate("페트병", [chunk], use_llm=False)[1], "template")
ag.ANSWER_MODE = "card"
llm("페트병이네요. 안을 비우고 물로 헹군 다음 버려 주세요.")
check("ANSWER_MODE=card → 항상 카드", ag.generate("페트병", [chunk])[1], "template")
ag.ANSWER_MODE = "llm"
check("다른 품목으로 답하면 감지", (ag.wrong_subject("페트병은 내용물을 비워요.", "캔", "금속캔"),
                                  ag.wrong_subject("캔은 내용물을 비워요.", "캔", "금속캔"),
                                  ag.wrong_subject("내용물을 비우고 헹궈 주세요.", "캔", "금속캔")), (True, False, False))
llm("페트병이네요. 안을 비우고 물로 헹군 다음, 라벨은 떼서 플라스틱류로 버려 주세요.")


# ---------------------------------------------------------------- handle() 분기 (가짜 부품)
class FakeDet:
    name = "fake"

    def __init__(self, name=None, box=(250, 150, 400, 400)):
        self.name_en, self.box = name, box

    def detect(self, frame):
        if not self.name_en:
            return []
        x1, y1, x2, y2 = self.box
        return [Detection(self.name_en, self.name_en, 0.8, self.box, (x2 - x1) * (y2 - y1) / (640 * 480))]

    def select(self, dets):
        return Selection(dets[0] if dets else None, [], dets)


class FakeClf:
    name = "fake.pth"

    def __init__(self, probs):
        self.probs = probs

    def classify(self, frames, boxes=None):
        top = sorted(self.probs.items(), key=lambda kv: -kv[1])
        mode = "box" if boxes and any(b is not None for b in boxes) else "center"
        return MaterialResult(top, dict(self.probs), mode, len(frames))


class FakeRet:
    method, min_score = "tfidf", 0.1
    source = {"title": "테스트", "year": "0000", "file": "-"}

    def __init__(self, score):
        self.score = score

    def search(self, q, category=None, k=3):
        from rag_retriever import Hit
        return [Hit(dict(chunk, id="c000", heading="페트병"), self.score)]

    def confident(self, hits, category=None):
        return hits[0].score >= self.min_score

    dictionary = [{"id": "d001", "category": "품목사전", "heading": "빗, 헤어브러시", "page_start": 30, "page_end": 30,
                   "text": "빗, 헤어브러시: 재질에 맞게 배출하되 / 나무 빗 등은 쓰레기종량제 / 봉투로 배출"}]

    def lookup(self, *names):
        from rag_retriever import Hit
        for n in names:
            if n in DICT:
                return Hit({"id": "d000", "category": "품목사전", "heading": n, "page_start": 29, "page_end": 29,
                            "text": DICT[n]}, 1.0)
        return None


DICT = {"face mask": "마스크: 쓰레기종량제 봉투로 배출"}


def probs(top, p1, p2=None):
    rest = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    d = {c: 0.0 for c in rest}
    d[top] = p1
    others = [c for c in rest if c != top]
    d[others[0]] = p2 if p2 is not None else (1 - p1) / 2
    d[others[1]] = 1 - p1 - d[others[0]]
    return d


def run(det_name, prob, score, frames=None, box=(250, 150, 400, 400)):
    ra.va._detector = FakeDet(det_name, box)
    ra._classifier = FakeClf(prob)
    ra._retriever = FakeRet(score)
    stages = []
    img = np.full((480, 640, 3), 120, np.uint8)
    r = ra.handle_legacy("이거 어떻게 버려?", frames if frames is not None else [img] * 4, progress=stages.append)
    return r, stages


r, st = run("bottle", probs("plastic", 0.9), 0.5)
check("정상: 페트병 안내 + nod", (r["data"]["status"], r["motion"], r["data"]["item"]["name"], r["data"]["answer_source"]), ("ok", "nod", "페트병", "llm"))
check("진행 단계 콜백 (검색 때 antenna_wiggle용)", st, ["analyze", "search", "generate"])
check("data에 근거 페이지", r["data"]["retrieval"]["hits"][0]["page"], 3)
# 물체별 재질 사전확률 결합 (실제 페트병 화면 값)
from item_rules import fuse_material
real = {"paper": 0.37, "plastic": 0.18, "trash": 0.16, "glass": 0.16, "cardboard": 0.09, "metal": 0.04}
f = fuse_material(real, "bottle")
check("실제 페트병 화면: CNN 종이 0.37 → 병 사전확률 결합 후 플라스틱", (max(f, key=f.get), round(f["plastic"], 2)), ("plastic", 0.67))
check("물체를 모르면 CNN 그대로", fuse_material(real, None)["paper"], 0.37)
r, _ = run("bottle", real, 0.5)
check("병 + CNN 종이 오판 → 페트병으로 안내", (r["data"]["item"]["name"], r["data"]["status"]), ("페트병", "ok"))
cup = {"paper": 0.40, "plastic": 0.42, "glass": 0.08, "metal": 0.04, "cardboard": 0.03, "trash": 0.03}
ra.va._detector = FakeDet("cup"); ra._classifier = FakeClf(cup); ra._retriever = FakeRet(0.5)
r = ra.handle_legacy("x", [np.full((480, 640, 3), 120, np.uint8)] * 3)
check("컵 + 종이·플라스틱 반반 → 확실하지 않다고 말하고 안내 + tilt (컵 사전확률로 종이컵)",
      (r["data"]["status"], r["motion"], r["speech"].startswith("확실하진 않지만 종이컵 같아요.")), ("uncertain", "tilt", True))
r, _ = run(None, {"paper": 0.42, "plastic": 0.35, "glass": 0.1, "metal": 0.05, "cardboard": 0.04, "trash": 0.04}, 0.5)
check("모르는 물건 + 두 재질 비슷 → 혼합 재질 원칙 안내", (r["data"]["status"], r["speech"].startswith("여러 재질이 섞인 물건 같아요.")), ("mixed", True))
r, _ = run(None, {"paper": 0.3, "plastic": 0.2, "glass": 0.2, "metal": 0.15, "cardboard": 0.1, "trash": 0.05}, 0.5)
check("모르는 물건 + 전부 낮음 → 다시 보여 달라고", (r["data"]["status"], r["speech"]), ("unclear", ra.MSG_UNCLEAR))
r, _ = run(None, probs("metal", 0.9), 0.5)
check("모르는 물건이지만 재질 확실 → 재질로 안내 (재질만 안다고 말함)", r["speech"].startswith("금속으로 된 물건 같아요."), True)
check("조사 으로/로", (ra.euro("페트병"), ra.euro("플라스틱 컵"), ra.euro("비닐"), ra.euro("유리")), ("페트병으로", "플라스틱 컵으로", "비닐로", "유리로"))
from item_rules import item_from_text, dictionary_name_in_text
check("질문 속 품목: 페트병", item_from_text("이 페트병 어떻게 버려?").name_ko, "페트병")
check("질문 속 품목: 소주병 → 보증금 카드", (item_from_text("소주병은 어디에 버려").name_ko, item_from_text("소주병은 어디에 버려").card),
      ("소주병", "소주병이나 맥주병"))
check("질문 속 품목: 와인병 → 유리병 카드, 이름은 말한 그대로", (item_from_text("와인병은?").name_ko, item_from_text("와인병은?").card), ("와인병", "유리병"))
check("질문 속 품목: 과자 봉지 → 말한 이름 + 비닐류", (item_from_text("과자봉지 어떻게 버려").name_ko, item_from_text("과자봉지 어떻게 버려").category),
      ("과자봉지", "비닐류"))
check("질문 속 품목: 노트북은 종이(노트)가 아님", item_from_text("노트북 버리는 법"), None)
check("질문 속 품목: 피자박스는 종이 상자 규칙이 아니라 품목 사전으로", item_from_text("피자박스 어떻게 버려"), None)
check("질문 속 품목: 깨진 유리컵 → 깨진 유리", item_from_text("깨진 유리컵 어떻게 버려").name_ko, "깨진 유리")
check("질문에 품목 없음", item_from_text("이거 어떻게 버려?"), None)
heads = ["빗, 헤어브러시", "책", "책상, 책장", "컵"]
check("질문 속 사전 이름: 빗", dictionary_name_in_text("이 빗 어떻게 버려?", heads), "빗, 헤어브러시")
check("긴 이름 먼저: 책상", dictionary_name_in_text("책상 버리는 법 알려줘", heads), "책상, 책장")
check("별칭: 휴대폰 → 휴대전화", dictionary_name_in_text("휴대폰 버리는 법", ["휴대전화", "볼펜"]), "휴대전화")
check("별칭 치환이 다른 단어를 망치지 않음 (볼펜)", dictionary_name_in_text("볼펜 버리는 법", ["휴대전화", "볼펜"]), "볼펜")
check("단어 중간은 안 맞춤 ('컵라면'의 컵)", dictionary_name_in_text("컵라면 먹고 싶다", heads), None)
ra.va._detector = FakeDet(None); ra._classifier = FakeClf(probs("paper", 0.3)); ra._retriever = FakeRet(0.5)
r = ra.handle_legacy("이 빗 어떻게 버려?", None)
check("카메라 없이도 질문 속 이름으로 품목 사전 안내", (r["data"]["status"], r["speech"]),
      ("ok", "빗은 재질에 맞게 버리되 나무 빗 같은 건 종량제 봉투에 버려 주세요."))
r = ra.handle_legacy("페트병 어떻게 버려?", [np.full((480, 640, 3), 120, np.uint8)] * 2)
check("질문 속 '페트병'이 카메라보다 우선", (r["data"]["item"]["name"], r["data"]["confidence"]), ("페트병", "text"))
from object_detection import select_target as st2, EXCLUDED_CLASSES, BACKGROUND_CLASSES
EXCL = EXCLUDED_CLASSES | BACKGROUND_CLASSES


def d(name, conf, area):
    return Detection(name, name, conf, (0, 0, 10, 10), area)


check("손에 들 가능성이 낮은 클래스(테니스 라켓 0.51)는 거른다",
      st2([d("tennis racket", 0.51, 0.1)], 0.5, EXCL).target, None)
check("…0.7 이상이면 인정", st2([d("tennis racket", 0.75, 0.1)], 0.5, EXCL).target.name_en, "tennis racket")
r, _ = run("snack bag", probs("plastic", 0.45), 0.5)
check("재질 애매해도 과자 봉지는 비닐류로 안내", (r["data"]["status"], r["data"]["item"]["name"]), ("ok", "비닐류"))
r, _ = run("bus", probs("plastic", 0.9), 0.5, box=(0, 0, 120, 100))
check("규칙 밖 물체가 구석에 있으면 무시하고 가운데 자르기", (r["data"]["yolo"]["name_en"], r["data"]["material"]["crop_mode"]), (None, "center"))
r, _ = run("laptop", probs("plastic", 0.9), 0.5)
check("규칙 밖 물체라도 가운데에 크게 있으면 그 박스로 자르기", (r["data"]["yolo"]["name_en"], r["data"]["material"]["crop_mode"]), ("laptop", "box"))
r, _ = run("bottle", probs("plastic", 0.9), 0.5, box=(10, 10, 120, 200))
check("규칙표 물체(병)는 구석에 있어도 선택", r["data"]["item"]["name"], "페트병")
ag.set_llm(boom)
r, _ = run("face mask", probs("trash", 0.4), 0.5)
check("규칙 밖 물체(마스크)는 품목 사전으로 안내 (재질이 애매해도)",
      (r["data"]["status"], r["data"]["retrieval"]["method"], r["speech"]), ("ok", "dictionary", "face mask는 종량제 봉투에 버려 주세요."))
r, _ = run("backpack", probs("plastic", 0.9), 0.5)
check("사전에 없는 물체는 재질로 안내", r["data"]["item"]["name"], "플라스틱")
ag.set_llm(lambda prompt: "페트병은 내용물을 비우고 물로 헹군 뒤 라벨을 제거해 배출해요.")
r, _ = run(None, probs("trash", 0.9), 0.5)
check("trash → 조심스러운 안내", r["speech"].startswith("재활용이 어려운 물건 같아요."), True)
r, _ = run(None, probs("trash", 0.9), 0.01)
check("trash + 검색 실패 → 단정하지 않음", (r["speech"], r["motion"]), (ra.MSG_HARD_TO_RECYCLE, "tilt"))
r, _ = run("bottle", probs("plastic", 0.9), 0.01)
check("검색 점수 기준 미달 → 지어내지 않음", (r["data"]["status"], r["speech"]), ("no_guide", ra.MSG_NO_GUIDE))
r, _ = run("bottle", probs("plastic", 0.9), 0.5, frames=[])
check("프레임 없음 → 카메라 확인", r["speech"], ra.MSG_NO_CAMERA)
r, _ = run("bottle", probs("plastic", 0.9), 0.5, frames=[np.full((480, 640, 3), 5, np.uint8)])
check("어두움", r["speech"], ra.MSG_TOO_DARK)
ag.set_llm(boom)
r, _ = run("bottle", probs("plastic", 0.9), 0.5)
check("LLM 실패해도 안내 (템플릿) + nod", (r["data"]["answer_source"], r["motion"]), ("template", "nod"))
check("speech 3문장 이내", r["speech"].count(".") <= 3, True)

# ---------------------------------------------------------------- v6: 확장 어휘(YOLOE) 이름은 높은 신뢰도일 때만 믿는다
class FakeExt(FakeDet):
    def __init__(self, name, conf):
        super().__init__(name)
        self.conf = conf

    def detect(self, frame):
        x1, y1, x2, y2 = self.box
        return [Detection(self.name_en, self.name_en, self.conf, self.box, (x2 - x1) * (y2 - y1) / (640 * 480), "ext")]


def run_ext(name, conf, prob):
    ra.va._detector = FakeExt(name, conf)
    ra._classifier = FakeClf(prob)
    ra._retriever = FakeRet(0.5)
    return ra.handle_legacy("이거 어떻게 버려?", [np.full((480, 640, 3), 120, np.uint8)] * 3)


ag.set_llm(boom)
plastic_cnn = {"plastic": 0.7, "glass": 0.1, "paper": 0.1, "metal": 0.04, "cardboard": 0.03, "trash": 0.03}
r = run_ext("soju bottle", 0.5, plastic_cnn)
check("YOLOE '소주병' 0.5 → 이름 무시, CNN 재질(플라스틱)로", (r["data"]["item"]["name"], r["data"]["material"]["final"]["class"]),
      ("플라스틱", "plastic"))
r = run_ext("soju bottle", 0.9, {"glass": 0.6, "plastic": 0.3, "paper": 0.04, "metal": 0.03, "cardboard": 0.02, "trash": 0.01})
check("YOLOE '소주병' 0.9 + 유리 → 소주병 (보증금 카드)", (r["data"]["item"]["name"], "보증금" in r["speech"]), ("소주병", True))
r = run_ext("plastic wrap", 0.5, {"paper": 0.75, "cardboard": 0.1, "plastic": 0.05, "glass": 0.04, "metal": 0.03, "trash": 0.03})
check("YOLOE '랩' 0.5 (구겨진 종이 오탐) → 품목 사전으로 가지 않고 종이로", (r["data"]["item"]["category"], r["data"]["item"]["name"]),
      ("종이류", "종이"))
from item_rules import fuse_material as fm
check("사전확률 믿음 0이면 CNN 그대로", fm(plastic_cnn, "soju bottle", 0.0), plastic_cnn)
f5 = fm(plastic_cnn, "soju bottle", 0.5)
check("믿음 0.5면 사전확률에 없는 재질도 0이 되지 않음", (f5["paper"] > 0, max(f5, key=f5.get)), (True, "plastic"))
r, _ = run("takeout food container", probs("plastic", 0.8), 0.5)
check("배달 용기 → 이름 그대로 + 플라스틱 카드", (r["data"]["item"]["name"], r["speech"].startswith("배달 용기는 플라스틱류로")), ("배달 용기", True))
r, _ = run("receipt", probs("paper", 0.8), 0.5)
check("영수증 → 카드 없이 가이드 문장(FAQ)", r["data"]["item"]["name"], "영수증")
from vision_assistant import build_speech
check("시각 인식: 신뢰도 낮으면 '같아요'", build_speech("컵", ["책"], sure=False), "컵 같아요. 옆에 책도 보여요.")
check("사전 이름 별칭: 휴지심 → 종이심", __import__("item_rules").DICT_ALIASES["휴지심"], "종이심")

# ---------------------------------------------------------------- v7: COCO 우선 투표, 손에 드는 물건 규칙, 약한 확장 어휘 + 사전
from object_detection import vote


def sel(name, conf, source):
    d = Detection(name, name, conf, (250, 150, 400, 400), 0.1, source) if name else None
    return Selection(d, [], [])


v = vote([sel("toothbrush", 0.6, "coco"), sel("hair brush", 0.55, "ext"), sel("hair brush", 0.7, "ext"),
          sel("toothbrush", 0.5, "coco"), sel("hair brush", 0.5, "ext"), sel(None, 0, "")])
check("투표: COCO 칫솔 2표가 확장 어휘 헤어브러시 3표보다 우선", (v.target.name_en, v.target.source), ("toothbrush", "coco"))
v = vote([sel("hair brush", 0.6, "ext"), sel("hair brush", 0.7, "ext"), sel("hair brush", 0.5, "ext"),
          sel(None, 0, ""), sel(None, 0, ""), sel(None, 0, "")])
check("투표: COCO가 못 찾으면 확장 어휘 (절반 이상)", v.target.name_en, "hair brush")
v = vote([sel("cup", 0.6, "coco"), sel("hair brush", 0.7, "ext"), sel("hair brush", 0.6, "ext"),
          sel("hair brush", 0.6, "ext"), sel(None, 0, ""), sel(None, 0, "")])
check("투표: COCO 1프레임뿐이면 다수 쪽", v.target.name_en, "hair brush")
v = vote([sel("hair brush", 0.6, "ext"), sel(None, 0, ""), sel(None, 0, ""), sel(None, 0, "")])
check("투표: 확장 어휘가 절반 미만이면 답하지 않음", v.target, None)

ag.set_llm(boom)
cnn_unsure = {"cardboard": 0.4, "plastic": 0.35, "glass": 0.1, "paper": 0.08, "metal": 0.05, "trash": 0.02}
r, _ = run("spoon", cnn_unsure, 0.5)
check("숟가락(COCO) + 재질 엉뚱 → 고철 카드 (재질 판단과 상관없이)",
      (r["data"]["status"], r["speech"]), ("ok", "숟가락은 금속이면 고철로 분리배출하면 돼요. "
                                         "플라스틱이면 플라스틱류로, 나무로 된 건 종량제 봉투에 버려 주세요. 다른 재질이 붙어 있으면 떼어 주세요."))
r, _ = run("knife", cnn_unsure, 0.5)
check("칼 → 고철 + 종이로 감싸기", (r["data"]["status"], "감싸" in r["speech"]), ("ok", True))
r, _ = run("remote", cnn_unsure, 0.5)
check("리모컨 → 소형 가전 + 건전지 빼기", (r["speech"].startswith("리모컨은 작은 가전제품이라 폐가전제품으로"), "건전지" in r["speech"]),
      (True, True))
r = run_ext("face mask", 0.55, cnn_unsure)
check("확장 어휘 0.55 + 재질도 애매 + 품목 사전에 있음 → '확실하진 않지만' 사전 안내",
      (r["data"]["status"], r["motion"], r["speech"]), ("uncertain", "tilt", "확실하진 않지만 face mask 같아요. face mask는 종량제 봉투에 버려 주세요."))
r = run_ext("face mask", 0.55, {"paper": 0.8, "cardboard": 0.1, "plastic": 0.04, "glass": 0.03, "metal": 0.02, "trash": 0.01})
check("확장 어휘 0.55인데 재질 CNN이 확실 → 이름 대신 재질로", r["data"]["item"]["name"], "종이")
import types
_sys.modules.setdefault("motions_stub", types.SimpleNamespace(play_motion=None, connect_for_standalone_test=None))
import demo   # noqa: E402  (리치 연결 없이 route()만 쓴다)
check("라우팅", [demo.route(t) for t in ["내가 들고 있는 게 뭐야?", "이거 어떻게 버려?", "숟가락 어떻게 분리배출해?",
                                       "이거 재활용 돼?", "내일 날씨 어때?", "이게 뭐지"]],
      ["vision", "recycle", "recycle", "recycle", "other", "vision"])
check("질문 속 이름: 숟가락·리모컨·칼", [(i.name_ko, i.card) for i in map(__import__("item_rules").item_from_text,
                                                              ["숟가락 어떻게 분리배출해?", "리모컨 버려", "과도 어떻게 버려"])],
      [("숟가락", "수저"), ("리모컨", "소형 가전"), ("과도", "칼")])

# ---------------------------------------------------------------- v8: gemma3 이미지 인식 + 웹 검색
check("VLM 답 읽기: JSON", vlm.parse('{"name":"화장품 병(유리)","material":"유리","other_parts":"플라스틱 뚜껑, 펌프","sure":true}'),
      {"name": "화장품 병", "material": "유리", "other_parts": "플라스틱 뚜껑 펌프", "sure": True})
check("VLM 답 읽기: 앞뒤 군더더기·이상한 재질·문자열 sure",
      vlm.parse('답: {"name":"Toothbrush 칫솔","material":"플라스틱 재질","other_parts":"","sure":"false"} 끝'),
      {"name": "칫솔", "material": "플라스틱", "other_parts": "", "sure": False})
check("VLM 답 읽기: JSON 아님 → None", vlm.parse("잘 모르겠어요"), None)
img = np.zeros((480, 640, 3), np.uint8)
c, cb = vlm.crop(img, (300, 200, 340, 260))
check("자르기: 작은 박스는 넓혀서 (화면의 8% 이상)", (cb[2] - cb[0]) * (cb[3] - cb[1]) >= 0.08 * 640 * 480, True)
check("자르기: 박스 없으면 전체", vlm.crop(img, None)[1], (0, 0, 640, 480))
sharp = np.zeros((100, 100, 3), np.uint8); sharp[::2] = 255
check("가장 선명한 프레임 고르기", vlm.pick_frame([np.full((100, 100, 3), 128, np.uint8), sharp]) is sharp, True)
_orig_post = ag._post
ag._post = lambda path, body, timeout, host=None: (
    {"message": {"content": '{"name":"머리빗","material":"플라스틱","other_parts":"","sure":true}'}}
    if body["messages"][0].get("images") and body["format"]["required"] else {})
vr = vlm.recognize([img])
check("recognize(): 이미지·JSON 형식으로 요청 → 결과", (vr.name, vr.material, vr.sure, vr.material_class), ("머리빗", "플라스틱", True, "plastic"))
ag._post = _orig_post

VR = vlm.VlmResult
vlm.ENABLED = True
_real_recognize = vlm.recognize


def run_vlm(result, prob=None, det="cell phone"):
    vlm.recognize = lambda frames, box=None, timeout=None: result
    ra.va._detector = FakeDet(det)
    ra._classifier = FakeClf(prob or {"cardboard": 0.2, "plastic": 0.2, "glass": 0.2, "paper": 0.2, "metal": 0.1, "trash": 0.1})
    ra._retriever = FakeRet(0.5)
    return ra.handle_legacy("이거 어떻게 버려?", [np.full((480, 640, 3), 120, np.uint8)] * 3)


ag.set_llm(boom)
r = run_vlm(VR("화장품 병", "유리", "플라스틱 뚜껑, 펌프", True))
check("gemma3 '화장품 병'+유리 (YOLO는 휴대폰) → 유리병 카드 + 다른 재질 떼기",
      (r["data"]["item"]["name"], r["speech"]),
      ("화장품 병", "화장품 병은 유리병류로 분리배출하면 돼요. 플라스틱 뚜껑, 펌프처럼 다른 재질은 떼어서 따로 버려 주세요. "
                  "안을 비우고 물로 한 번 헹궈 주세요."))
DICT["가위"] = "가위: 재질에 맞게 배출하되, / 여러재질이 섞인 경우, / 종량제 봉투로 배출"
r = run_vlm(VR("가위", "금속", "플라스틱 손잡이", True))
check("gemma3 '가위' → 가위 카드 (날은 고철, 손잡이는 떼기)", (r["data"]["item"]["category"], r["speech"].startswith("가위는 쇠로 된 날은 고철로")), ("고철류", True))
r = run_vlm(VR("칫솔", "플라스틱", "", False))
check("gemma3가 짐작(sure=false)이면 '확실하진 않지만' + tilt",
      (r["data"]["status"], r["motion"], r["speech"].startswith("확실하진 않지만 칫솔 같아요")), ("uncertain", "tilt", True))
check("  (칫솔은 FakeRet 사전에 없어서 재질(플라스틱)로)", r["speech"].startswith("확실하진 않지만 칫솔 같아요. 그렇다면 플라스틱류로"), True)
r = run_vlm(VR("페트병", "플라스틱", "라벨", True))
check("gemma3 '페트병' → 페트병 카드", r["speech"].startswith("페트병은 플라스틱류로 분리배출하면 돼요."), True)
r = run_vlm(VR("인형", "섞임", "", True))
check("gemma3 재질 '섞임' → 여러 재질 카드", r["speech"].startswith("인형은 되도록 재질별로 나눠서"), True)
r = run_vlm(VR("과자 봉지", "비닐", "", True))
check("gemma3 '과자 봉지' → 비닐류", r["data"]["item"]["category"], "비닐류")
r = run_vlm(VR("", "모름"), det="cup", prob=probs("paper", 0.8))
check("gemma3가 물건 없다고 하면 YOLO 경로로", (r["data"]["item"]["name"], "vlm" in r["data"]), ("종이컵", True))
r = run_vlm(None, det="cup", prob=probs("paper", 0.8))
check("gemma3 실패(None) → YOLO 경로", r["data"]["item"]["name"], "종이컵")
import vision_assistant as vas
FakeDet.conf_threshold, FakeDet.name = 0.4, "fake"
vas._detector = FakeDet("cell phone")
vlm.recognize = lambda frames, box=None, timeout=None: VR("화장품 병", "유리", "", True)
check("시각 인식: gemma3 이름만 (재질은 말하지 않음)", vas.handle_legacy("뭐야?", [np.full((480, 640, 3), 120, np.uint8)] * 3)["speech"],
      "화장품 병이에요.")
vlm.recognize = lambda frames, box=None, timeout=None: VR("머리빗", "플라스틱", "", False)
r = vas.handle_legacy("뭐야?", [np.full((480, 640, 3), 120, np.uint8)] * 3)
check("시각 인식: 짐작이면 '같아요' + tilt", (r["speech"], r["motion"]), ("머리빗 같아요.", "tilt"))
vlm.recognize = _real_recognize
vlm.ENABLED = False

# 웹 검색 (가짜 ddgs)
fake = types.ModuleType("ddgs")


class _DDGS:
    def __init__(self, timeout=5):
        pass

    def text(self, query, region=None, max_results=5):
        return [{"title": "쇼핑", "href": "https://www.coupang.com/x", "body": "가위 최저가 판매 세일 중입니다 지금 구매하세요 특가"},
                {"title": "가위 버리는 법", "href": "https://www.seoul.go.kr/a", "body": "쇠로 된 가위는 고철로, 손잡이가 플라스틱이면 떼어서 버리고 떼기 어려우면 종량제 봉투에 버립니다."},
                {"title": "짧음", "href": "https://b.com", "body": "짧다"}]


fake.DDGS = _DDGS
_sys.modules["ddgs"] = fake
web_search._available = None
res = web_search.search("가위 분리배출 방법")
check("웹 검색: 짧은 결과 빼고, 정부 사이트(go.kr)를 앞으로", [w["host"] for w in res], ["www.seoul.go.kr", "www.coupang.com"])
bg = web_search.Background("가위 분리배출 방법")
check("웹 검색: 미리 시작해 두고 나중에 받기", len(bg.get()), 2)
ra.USE_WEB = True
ag.reset_speed()
_prompts = []
ag.set_llm(lambda p: _prompts.append(p) or "가위는 쇠로 된 부분은 고철로 버리고, 손잡이가 플라스틱이면 떼어서 버려 주세요. 떼기 어려우면 종량제 봉투에 버리면 돼요.")
ra._retriever = FakeRet(0.5)
r = ra.handle_legacy("가위 어떻게 버려?", None)
check("이름으로 물으면 품목 사전 + 웹 검색 → LLM이 둘을 근거로", (r["data"]["answer_source"], "[웹 검색 결과]" in _prompts[-1],
                                                     "seoul.go.kr" in _prompts[-1], len(r["data"]["web"]["results"])),
      ("llm", True, True, 2))
ag.set_llm(lambda p: "전자담배는 배터리 전용 수거함이나 주민센터 폐건전지 수거함에 넣어 주세요.")
fake.DDGS.text = lambda self, q, region=None, max_results=5: [
    {"title": "전자담배 배출", "href": "https://www.me.go.kr/b", "body": "다 쓴 전자담배는 주민센터나 아파트의 폐건전지 수거함, 배터리 전용 수거함에 배출합니다."}]
r = ra.handle_legacy("전자담배 어떻게 버려?", None)
check("가이드라인에 없는 물건을 이름으로 물으면 웹 검색만으로 답", (r["data"]["status"], r["data"]["item"]["category"], r["data"]["answer_source"]),
      ("ok", "웹 검색", "llm"))
ag.set_llm(lambda p: "보조배터리는 편의점에 가져다 주세요.")
r = ra.handle_legacy("보조배터리 어떻게 버려?", [np.full((480, 640, 3), 120, np.uint8)] * 3)
check("웹 결과에 없는 장소(편의점)를 말하면 버리고 카메라 경로로", r["data"]["item"]["category"] != "웹 검색", True)
check("LLM 모드면 웹 검색을 시작한다", ra._start_web("가위") is not None, True)
ag.ANSWER_MODE = "card"
check("  카드 모드 → 웹 검색 안 함", ra._start_web("가위"), None)
ag.ANSWER_MODE = "llm"
ra.USE_WEB = False
ag.reset_speed()
ag.set_llm(None)

# ---------------------------------------------------------------- v9: '없음' 처리, 미리 알아보기, 미리 만든 웹 검색 답
check("VLM other_parts '없음' → 빈 문자열 (v8 실제 결과)",
      vlm.parse('{"name":"칫솔","material":"플라스틱","other_parts":"없음","sure":true}')["other_parts"], "")
import time as _time
_calls_v = []


def _slow_now(frames, box=None, timeout=None):
    _calls_v.append(box)
    _time.sleep(0.3)
    return VR("화장품 병", "유리", "", True)


_orig_now = vlm._recognize_now
vlm._recognize_now = _slow_now
vlm.invalidate()
box1 = (200, 100, 300, 400)
check("미리 알아보기 시작", vlm.prefetch([img], box1, "cell phone"), True)
check("  알아보는 중에는 또 시작하지 않음", vlm.prefetch([img], box1, "cell phone"), False)
check("  상태: 보는 중", vlm.prefetch_state()[0], "running")
r_ = vlm.recognize([img], (205, 110, 305, 405))
check("질문이 오면 알아보는 중인 것을 기다렸다가 씀 (새로 부르지 않음)", (r_.name, len(_calls_v)), ("화장품 병", 1))
check("  끝나면 상태: 준비됨", vlm.prefetch_state()[0], "ready")
check("같은 자리 물건이면 바로 (새로 부르지 않음)", (vlm.recognize([img], box1).name, len(_calls_v)), ("화장품 병", 1))
vlm.recognize([img], (500, 300, 600, 470))
check("다른 자리 물건이면 새로 알아봄", len(_calls_v), 2)
vlm.invalidate()
vlm.recognize([img], box1)
check("물건을 내려놓으면(invalidate) 다시 알아봄", len(_calls_v), 3)
check("vlm_test처럼 use_cache=False면 항상 새로", (vlm.recognize([img], box1, use_cache=False) is not None, len(_calls_v)), (True, 4))
vlm._recognize_now = _orig_now
vlm.invalidate()

import tempfile
web_cards.PATH = _Path(tempfile.mkdtemp()) / "web_cards.json"
check("웹 카드 없으면 None", web_cards.find("가위"), None)
web_cards.save_item("가위", {"answer": "가위는 쇠 부분은 고철로, 손잡이가 플라스틱이면 떼어서 플라스틱류로 버려 주세요.",
                           "aliases": ["주방가위"], "sources": [{"title": "t", "host": "www.seoul.go.kr", "href": "h"}]})
web_cards.save_item("화장품 병", {"answer": "화장품 병은 안을 비우고 펌프를 뗀 다음 유리병류로 버려 주세요.",
                               "aliases": ["화장품 용기", "로션 병"], "sources": []})
web_cards.save_item("종이", {"answer": "종이는 종이류로.", "aliases": [], "sources": []})
check("웹 카드 찾기: 정확히 / 별칭 / 끝이 같음 / 끝이 다르면 아님",
      [(web_cards.find(n) or ("-",))[0] for n in ["가위", "로션 병", "주방 가위", "종이컵", "화장품 유리병"]],
      ["가위", "화장품 병", "가위", "-", "-"])
ag.ANSWER_MODE = "card"
check("generate: 웹 카드가 가이드라인 카드보다 먼저", ag.generate("가위", [brush], "text", category="품목사전")[1], "web_card")
check("generate: 짐작이면 '확실하진 않지만'", ag.generate("가위", [brush], "uncertain")[0].startswith("확실하진 않지만 가위 같아요. 가위는"), True)
ag.ANSWER_MODE = "llm"
ag.set_llm(lambda p: "페트병 라벨은 떼서 따로 버리고 몸통은 헹궈서 플라스틱류로 버려 주세요.")
web_cards.save_item("페트병", {"answer": "페트병은 미리 만든 답이에요. 헹궈서 플라스틱류로.", "aliases": [], "sources": []})
check("세부 질문(라벨은?)이고 LLM을 쓸 수 있으면 웹 카드 대신 실시간", ag.generate("페트병", [chunk], question="라벨은 떼야 돼?")[1], "llm")
check("  일반 질문이면 웹 카드", ag.generate("페트병", [chunk], question="이거 어떻게 버려?")[1], "web_card")
ag.set_llm(None)
ag.ANSWER_MODE = "card"
web_cards.save_item("보조배터리", {"answer": "보조배터리는 주민센터 폐건전지 수거함에 넣어 주세요.", "aliases": [], "sources": []})
r = ra.handle_legacy("다 쓴 보조배터리 어떻게 버려?", None)
check("가이드라인에 없는 물건을 이름으로 → 웹 카드 (LLM 없이 즉시)", (r["data"]["status"], r["data"]["answer_source"], r["speech"][:6]),
      ("ok", "web_card", "보조배터리는"))
vlm.ENABLED = True
r = run_vlm(VR("화장품 용기", "유리", "펌프", True))
check("gemma3 '화장품 용기' → 웹 카드 '화장품 병' (별칭)", (r["data"]["answer_source"], r["speech"]),
      ("web_card", "화장품 병은 안을 비우고 펌프를 뗀 다음 유리병류로 버려 주세요."))
vlm.ENABLED = False
ag.ANSWER_MODE = "llm"

# ---------------------------------------------------------------- v10: 등록한 시연 물건 인식기
import cv2
import item_classifier as ic
c = ic.item_crop(np.zeros((480, 640, 3), np.uint8), (300, 100, 340, 400))
check("등록 자르기: 길쭉한 박스도 정사각형 224 (분류 모델이 가운데만 잘라 보지 않게)", c.shape, (224, 224, 3))
check("등록 자르기: 박스 없으면 가운데", ic.item_crop(np.full((480, 640, 3), 50, np.uint8), None).shape, (224, 224, 3))

_tmp = _Path(tempfile.mkdtemp())
ic.DATA_DIR, ic.MODEL_PATH = _tmp / "items", _tmp / "items.pt"
_rng = np.random.default_rng(0)


def _shape(kind, k):
    im = np.full((480, 640, 3), 128, np.uint8)
    cx, cy = 320 + int(_rng.integers(-60, 60)), 240 + int(_rng.integers(-40, 40))
    if kind == "빨간 공":
        cv2.circle(im, (cx, cy), 80 + k, (0, 0, 220), -1)
    elif kind == "파란 상자":
        cv2.rectangle(im, (cx - 90, cy - 60), (cx + 90, cy + 60), (220, 60, 0), -1)
    elif kind == "초록 막대":
        cv2.rectangle(im, (cx - 20, cy - 150), (cx + 20, cy + 150), (0, 200, 0), -1)
    return im


from object_detection import save_image as _save
for kind in ["빨간 공", "파란 상자", "초록 막대", ic.NONE]:
    (ic.DATA_DIR / kind).mkdir(parents=True)
    for i in range(24):
        im = _shape(kind, i) if kind != ic.NONE else cv2.add(np.full((480, 640, 3), 128, np.uint8), _rng.integers(0, 20, (480, 640, 3), dtype=np.uint8))
        _save(ic.DATA_DIR / kind / f"s{1 + i // 12}_{i:03d}.jpg", ic.item_crop(im, None))
(ic.DATA_DIR / "items.json").write_text('{"빨간 공": {"material": "고무"}, "파란 상자": {"material": "골판지"}, "초록 막대": {"material": "플라스틱"}}', encoding="utf-8")
m = ic.train(log=lambda *a: None)
check("등록 학습: 회차를 나눠 검증한 정확도가 나온다", (m["val_acc"] is not None, m["val_acc"] >= 0.9), (True, True))
check("등록 학습: 재질은 등록할 때 정한 것", m["materials"], {"빨간 공": "고무", "파란 상자": "골판지", "초록 막대": "플라스틱"})
preds = [ic.predict([_shape(k, 5)] * 3, [None] * 3) for k in ["빨간 공", "파란 상자", "초록 막대"]]
check("등록 물건 인식: 셋 다 맞고 인정", [(p.name, p.accepted) for p in preds], [("빨간 공", True), ("파란 상자", True), ("초록 막대", True)])
_bg = cv2.add(np.full((480, 640, 3), 128, np.uint8), _rng.integers(0, 20, (480, 640, 3), dtype=np.uint8))
p_none = ic.predict([_bg] * 3, [None] * 3)
check("빈 화면 → 등록 물건 아님", p_none.accepted, False)
check("registered()", ic.registered(), ["빨간 공", "초록 막대", "파란 상자"])

# 손잡이 경로: 인식기가 인정하면 그 이름·재질로
_orig_predict = ic.predict
ic.predict = lambda frames, boxes: ic.ItemResult("텀블러", 0.95, 0.9, 0.97, True, "금속", "머그컵", 5)
ag.set_llm(boom)
r = run_vlm(None, det="cup")
check("등록 물건 '텀블러'(금속) → 고철 (재질 CNN·YOLO '컵' 무시)",
      (r["data"]["item"]["name"], r["data"]["item"]["category"], r["speech"].startswith("텀블러는 금속이라 고철로")),
      ("텀블러", "고철류", True))
FakeDet.conf_threshold, FakeDet.name = 0.4, "fake"
vas._detector = FakeDet("cup")
r = vas.handle_legacy("이거 뭐야?", [np.full((480, 640, 3), 120, np.uint8)] * 3)
check("시각 인식: 등록 물건 이름만 (재질은 말하지 않음)", (r["speech"], r["data"]["target"]["source"]), ("텀블러예요.", "registered"))
ic.predict = lambda frames, boxes: ic.ItemResult("머리빗", 0.95, 0.9, 0.97, True, "플라스틱", "칫솔", 5)
DICT["빗"] = "빗, 헤어브러시: 재질에 맞게 배출하되 / 나무 빗 등은 쓰레기종량제 / 봉투로 배출"
r = run_vlm(None)
check("사전이 '재질에 맞게'뿐이고 재질을 알면 재질로 구체적으로", r["speech"].startswith("머리빗은 플라스틱류로"), True)
ic.predict = lambda frames, boxes: ic.ItemResult("페트병", 0.4, 0.05, 0.7, False, "플라스틱", "칫솔", 5, "확률 낮음")
r = run_vlm(None, det="cup", prob=probs("paper", 0.8))
check("인정 안 되면 원래 경로 (YOLO 컵 + 종이 → 종이컵)", (r["data"]["item"]["name"], r["data"]["registered"]["accepted"]), ("종이컵", False))
ic.predict = _orig_predict
ic.MODEL_PATH = _tmp / "none.pt"
ic.reload()
ag.set_llm(None)

print("\n결과:", "모두 PASS" if fails == 0 else f"{fails}개 FAIL")
