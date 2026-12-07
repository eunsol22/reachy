"""팀 통합용 분리배출 API. v10 비교 실험은 init_legacy/handle_legacy로 실행한다."""

from __future__ import annotations

import re
import time
from typing import Callable

import numpy as np

import answer_generator
import vision_assistant as va
import vlm_recognizer as vlm
import web_search
import item_classifier
from camera import brightness, DARK_THRESHOLD
from item_rules import (Item, infer_item, is_material_free, fuse_material, item_from_text, dictionary_name_in_text,
                        WASTE_CLASSES, DICT_ALIASES, DICT_SPOKEN, MATERIAL_PRIOR, PLAUSIBLE_MATERIALS)
from object_mapping import has_batchim
from object_detection import Detection, Selection, vote
from rag_retriever import Retriever, CATEGORY_FAMILY
from waste_classifier import WasteClassifier, MATERIAL_KO, DEFAULT_WEIGHTS, crop_region

PRE_MOTION = "thinking"          # 분석 시작 전 (메인이 실행)
SEARCH_MOTION = "antenna_wiggle"  # 가이드라인 검색 중 (progress("search")일 때 메인이 실행)
POST_MOTION = "look_front"

# 재질이 확실하다고 볼 기준 (물체별 사전확률과 결합한 뒤의 확률)
AMBIG_TOP1 = 0.5        # 물체를 알 때: 1위 0.5 이상, 1·2위 차이 0.15 이상
AMBIG_MARGIN = 0.15
UNKNOWN_TOP1 = 0.6      # 물체를 모를 때: CNN만 믿으므로 더 엄격하게
UNKNOWN_MARGIN = 0.25
MIXED_P2 = 0.25         # 물체를 모르고 2위 재질도 이만큼 높으면 '여러 재질이 섞인 물건'으로 보고 혼합 재질 원칙을 안내

MSG_NO_CAMERA = va.MSG_NO_CAMERA
MSG_TOO_DARK = va.MSG_TOO_DARK
MSG_AMBIGUOUS = "두 가지 재질이 섞여 있거나 잘 안 보여요. 분리해서 하나씩 보여주세요."   # (이전 버전 호환용)
MSG_UNCLEAR = "뭔지 잘 모르겠어요. 물건을 화면 가운데에 가까이 보여 주시거나, 이름을 말해 주시면 버리는 방법을 알려 드릴게요."
MIXED_QUERY = "다양한 재질로 혼합 구성된 품목 구성 성분 분리 재질별 분리 배출"
MATERIAL_NAME = {"cardboard": "골판지", "glass": "유리", "metal": "금속", "paper": "종이",
                 "plastic": "플라스틱", "trash": "재활용이 어려운"}
MSG_NO_GUIDE = "가이드에서 정확한 방법을 찾지 못했어요. 물건 이름을 말해 주시면 다시 찾아볼게요."
MSG_HARD_TO_RECYCLE = "재활용이 어려운 물건 같아요. 정확한 방법은 가이드에서 찾지 못했어요."
MSG_MODEL_ERROR = "분리배출 모델을 불러오지 못했어요. 잠시 후 다시 시도해 주세요."


# 규칙표에 없는 물체는 화면 가운데에 크게 있을 때만 '들고 있는 물체'로 본다 (배경 물체를 잘라 분류하는 것 방지)
CENTER_REGION = 0.6     # 박스 중심이 화면 가운데 60% 안
MIN_HELD_AREA = 0.03    # 화면의 3% 이상
WASTE_MIN_CONF = 0.45   # 규칙표 물체로 인정할 최소 신뢰도
DICT_MIN_CONF = 0.45    # 규칙표 밖 물체를 품목 사전으로 안내할 때 필요한 YOLO 신뢰도 (투표 평균)
# 확장 어휘(YOLOE) 이름을 얼마나 믿을지. 쓰레기 사진 550장 평가(eval_folder.py)에서 YOLOE 이름은 자주 틀려서
# (구겨진 종이 → 랩, 유리병 → 스티로폼 …) 이름을 믿을수록 '확실하다며 틀린 안내'가 늘었다.
# 그래서 신뢰도 EXT_STRONG_CONF 이상일 때만 이름으로 품목을 정하고, 그보다 낮으면 박스 위치(자르기)에만 쓴다.
#   믿음 0.6/0.3: 합성 75.5%·확신오답 12.9%, TrashNet 88.6%·7.1%
#   믿음 0.8/0  : 합성 81.3%·확신오답  9.4%, TrashNet 93.8%·3.7%   ← 기본값
EXT_STRONG_CONF = 0.8
EXT_WEAK_TRUST = 0.0
EXT_HEDGE_CONF = 0.55   # 이보다 높은 확장 어휘 이름은, 재질도 애매할 때 "확실하진 않지만 ○○ 같아요"로 품목 사전 안내

_classifier: WasteClassifier | None = None
_retriever: Retriever | None = None
_use_llm = True


USE_WEB = True          # 웹 검색으로 가이드라인을 보충 (ddgs가 없거나 인터넷이 안 되면 자동으로 빠진다)


def init():
    """카메라 질문에 쓸 공용 모델만 미리 실행한다."""
    va.init()


def init_legacy(weights: str = DEFAULT_WEIGHTS, retriever: str = "embed", use_llm: bool = True,
                detector_model: str | None = None):
    """분류 모델과 검색 인덱스를 미리 로딩한다. YOLO 탐지기는 시각 인식 기능과 같은 것을 공유한다."""
    global _classifier, _retriever, _use_llm
    _classifier = WasteClassifier(weights)
    try:
        _retriever = Retriever(retriever)
    except FileNotFoundError as e:
        # 가이드라인을 아직 넣지 않았어도 재질 분류·품목 추정까지는 테스트할 수 있게 계속한다.
        print(f"[recycling] 가이드라인 인덱스 없음 -> 배출 방법 안내 없이 동작합니다.\n  {e}")
        _retriever = None
    _use_llm = use_llm
    if use_llm and answer_generator.ANSWER_MODE == "llm" and answer_generator.ollama_status()[0]:
        answer_generator.warmup()           # 첫 질문이 모델 로딩 때문에 느리지 않게 (백그라운드)
    if detector_model is not None or va._detector is None:
        va.init_legacy(detector_model or va.DEFAULT_MODEL)
    return _classifier, _retriever


def is_recycling_question(text: str) -> bool:
    from suji_guide import is_recycling_question as matches

    return matches(text or "")


def pick_waste_target(sel: Selection, shape) -> Detection | None:
    """분리배출에서 '버릴 물체'로 볼 탐지 결과. 규칙표에 있는 물체(병·컵·캔 등)를 먼저 고르고,
    없으면 화면 가운데에 크게 있는 물체만 고른다. 둘 다 없으면 None (→ 화면 가운데를 잘라 분류)."""
    from object_detection import MIN_AREA_RATIO
    h, w = shape[:2]
    waste = [d for d in sel.candidates
             if d.name_en in WASTE_CLASSES and d.conf >= WASTE_MIN_CONF and d.area_ratio >= MIN_AREA_RATIO]
    if waste:
        return max(waste, key=lambda d: d.score)
    t = sel.target
    if t is not None:
        cx, cy = (t.box[0] + t.box[2]) / 2 / w, (t.box[1] + t.box[3]) / 2 / h
        m = (1 - CENTER_REGION) / 2
        if m <= cx <= 1 - m and m <= cy <= 1 - m and t.area_ratio >= MIN_HELD_AREA:
            return t
    return None


def euro(word: str) -> str:
    """'페트병' → '페트병으로', '종이컵' → '종이컵으로', '캔' → '캔으로', '플라스틱 컵' → '플라스틱 컵으로', '비닐' → '비닐로'"""
    last = word[-1] if word else ""
    if "가" <= last <= "힣" and has_batchim(word) and (ord(last) - ord("가")) % 28 != 8:   # ㄹ 받침은 '로'
        return word + "으로"
    return word + "로"


def _mixed_material_answer(stage, common, elapsed):
    """여러 재질이 섞인 물건: 가이드라인 부록(27쪽)의 혼합 재질 원칙을 근거로 안내한다."""
    stage("search")
    hits = _retriever.search(MIXED_QUERY, "기타", k=3)
    common["retrieval"] = {"method": _retriever.method, "min_score": _retriever.min_score,
                           "category_match": True, "hits": [h.to_dict() for h in hits[:3]]}
    common["source"] = _retriever.source
    if not _retriever.confident(hits, "기타"):
        return _result(MSG_UNCLEAR, "tilt", status="unclear", elapsed_ms=elapsed(), **common)
    stage("generate")
    from answer_cards import CARDS
    card = CARDS["여러 재질"]
    speech = answer_generator.to_speech(
        f"여러 재질이 섞인 물건 같아요. {card['dest']} {card['tips'][0]}")
    common.update(answer_source="template", llm_error=None, elapsed_ms=elapsed())
    return _result(speech, "tilt", status="mixed", **common)


def _text_answer(text, stage, elapsed, common: dict) -> dict | None:
    """질문 문장 속 물건 이름으로 안내. 이름이 없으면 None."""
    if _retriever is None or not text:
        return None
    common = dict(common)
    said = item_from_text(text)
    if said is not None:
        common["item"] = {"name": said.name_ko, "category": said.category, "rule": said.rule, "query": said.query}
        common["confidence"] = "text"
        return _guide_answer(said, "text", "ok", "nod", stage, common, elapsed, question=text,
                             web=_start_web(said.name_ko))
    head_name = dictionary_name_in_text(text, [c["heading"] for c in _retriever.dictionary])
    if not head_name:
        return _web_only_answer(text, stage, elapsed, common)
    hit = next(c for c in _retriever.dictionary if c["heading"] == head_name)
    web = _start_web(head_name.split(",")[0].split("(")[0].strip())
    spoken = head_name.split(",")[0].split("(")[0].strip()
    for k, v in DICT_ALIASES.items():          # 사용자가 말한 이름으로 답한다 (휴대폰 → '휴대폰은 …')
        if (k != v and k in text and v.replace(" ", "") not in text.replace(" ", "")
                and v.replace(" ", "") in head_name.replace(" ", "")):
            spoken = k
            break
    stage("search")
    common["item"] = {"name": spoken, "category": "품목사전", "rule": f"질문 속 '{spoken}' → 품목 사전", "query": spoken}
    common["retrieval"] = {"method": "dictionary", "min_score": None, "category_match": True,
                           "hits": [{"id": hit["id"], "category": "품목사전", "heading": head_name,
                                     "page": hit["page_start"], "score": 1.0, "text": hit["text"][:120]}]}
    common["source"] = _retriever.source
    stage("generate")
    answer, src, err = answer_generator.generate(spoken, [hit], "text", question=text, category="품목사전",
                                                 use_llm=_use_llm, web=_web_results(web, common))
    common.update(answer_source=src, llm_error=err, elapsed_ms=elapsed(), confidence="text")
    return _result(answer, "nod", status="ok", **common)


# gemma3 재질 → (가이드라인 품목 분류, 검색어, 답변 카드)
_VLM_MATERIAL_ITEM = {
    "비닐": ("비닐류", "비닐봉지 과자 봉지 비닐류", "비닐류"),
    "스티로폼": ("발포합성수지", "스티로폼 완충재 발포합성수지", "스티로폼"),
    "섞임": ("기타", "다양한 재질로 혼합 구성된 품목 재질별 분리", "여러 재질"),
}
_CAN_LIKE = ("캔", "통조림", "스프레이", "가스")


def _vlm_answer(text, vr, cnn_material, stage, common, elapsed) -> dict:
    """gemma3가 알아본 물건 이름으로 안내: 질문 속 품목 규칙 → 품목 사전 → 재질 순서로 찾는다."""
    name = vr.name
    src = "등록 물건" if vr.model == "registered" else "gemma3"
    status = "sure" if vr.sure else "uncertain"
    ok = ("ok", "nod") if vr.sure else ("uncertain", "tilt")
    common["confidence"] = status
    web = _start_web(name)
    detail = f"재질: {vr.material}" + (f", 다른 재질 부분: {vr.other_parts}" if vr.other_parts else "")
    more = [f"{vr.other_parts}처럼 다른 재질은 떼어서 따로 버려 주세요."] if vr.other_parts else None

    item = item_from_text(name)                      # 페트병, 종이컵, 숟가락 … (답변 카드가 있는 품목)
    if item is not None:
        item = Item(name, item.category, item.query, f"{src} '{name}' → 품목 규칙", item.material, None, item.card)
    elif _retriever is not None:                     # 칫솔, 가위, 우산 … (품목 사전 293개)
        head = dictionary_name_in_text(name, [c["heading"] for c in _retriever.dictionary])
        hit = (next(c for c in _retriever.dictionary if c["heading"] == head) if head
               else getattr(_retriever.lookup(name, DICT_ALIASES.get(name, "")), "chunk", None))
        # 사전이 '재질에 맞게'라고만 하는데 재질을 알면(등록할 때 정함) 재질로 더 구체적으로 안내한다
        if (hit is not None and "재질에 맞게" in hit["text"] and "섞" not in hit["text"] and vr.material_class
                and vr.material not in ("섞임", "모름")):
            hit = None
        if hit is not None:
            stage("search")
            common["item"] = {"name": name, "category": "품목사전", "rule": f"{src} '{name}' → 품목 사전 '{hit['heading']}'",
                              "query": name}
            common["retrieval"] = {"method": "dictionary", "min_score": None, "category_match": True,
                                   "hits": [{"id": hit["id"], "category": "품목사전", "heading": hit["heading"],
                                             "page": hit["page_start"], "score": 1.0, "text": hit["text"][:120]}]}
            common["source"] = _retriever.source
            stage("generate")
            answer, src, err = answer_generator.generate(name, [hit], status, question=text, category="품목사전",
                                                         use_llm=_use_llm, web=_web_results(web, common), detail=detail)
            common.update(answer_source=src, llm_error=err, elapsed_ms=elapsed())
            return _result(answer, ok[1], status=ok[0], **common)
    if item is None:                                 # 이름으로 못 찾으면 재질로 (화장품 병 + 유리 → 유리병류)
        if vr.material == "금속" and not any(w in name for w in _CAN_LIKE):    # 텀블러·냄비 … → 고철
            item = Item(name, "고철류", f"고철류 스테인레스 비철금속 {name}", f"'{name}' + 금속", "metal", None, "고철")
        elif vr.material in _VLM_MATERIAL_ITEM:
            cat, q, card = _VLM_MATERIAL_ITEM[vr.material]
            item = Item(name, cat, f"{q} {name}", f"{src} '{name}' + {vr.material}", "", None, card)
        else:
            mcls = vr.material_class or cnn_material     # gemma3가 재질을 모르면 재질 CNN
            base = infer_item(None, mcls)
            item = Item(name, base.category, f"{base.query} {name}", f"{src} '{name}' + {vr.material or mcls}",
                        mcls, None, base.name_ko)
    common["item"] = {"name": item.name_ko, "category": item.category, "rule": item.rule, "query": item.query}
    return _guide_answer(item, status, ok[0], ok[1], stage, common, elapsed, question=text, web=web, detail=detail,
                         more=more)


_ASK = re.compile(r"\s*(?:은|는|을|를|이|가|도)?\s*(?:어떻게|어디에|어디|어떡|분리\s*배출|분리\s*수거|버려|버리|버릴|재활용)")
_DEMONSTRATIVE = re.compile(r"^(?:이|그|저|요)?\s*(?:거|것|건|게|물건|쓰레기)?$|^(?:이거|그거|저거|이것|그것|저것|얘|내가.*)$")


def object_name_in_question(text: str) -> str | None:
    """'보조배터리 어떻게 버려?' → '보조배터리'. 이름이 없으면('이거 어떻게 버려?') None."""
    m = _ASK.search(text or "")
    if not m:
        return None
    name = re.sub(r"[^가-힣a-zA-Z0-9 ]", " ", text[:m.start()]).strip()
    name = re.sub(r"^(?:이|그|저|요|다\s*쓴|다쓴|헌|낡은|고장\s*난)\s+", "", name).strip()
    if not name or _DEMONSTRATIVE.match(name) or len(name) > 15:
        return None
    return name


def _web_only_answer(text, stage, elapsed, common) -> dict | None:
    """가이드라인(품목 64개 + 사전 293개)에 없는 물건을 이름으로 물으면 웹 검색 결과로 답한다.
    예전 RAG 챗봇의 'RAG에 없으면 웹 검색' 경로와 같다. LLM·웹을 못 쓰면 None (→ 카메라로)."""
    name = object_name_in_question(text)
    if not name:
        return None
    import web_cards
    found = web_cards.find(name)                    # 미리 만들어 둔 웹 검색 답변
    if found:
        common = dict(common)
        common.update(item={"name": name, "category": "웹 검색 카드", "rule": f"질문 속 '{name}' → 미리 만든 웹 검색 답 '{found[0]}'",
                            "query": found[0]}, answer_source="web_card", llm_error=None, elapsed_ms=elapsed(),
                      confidence="text")
        return _result(found[1]["answer"], "nod", status="ok", **common)
    web = _start_web(name)
    if web is None:
        return None
    stage("search")
    found = _web_results(web, common)
    if not found:
        return None
    stage("generate")
    answer, src, err = answer_generator.generate(name, [], "text", question=text, category="기타", use_llm=True,
                                                 web=found, card_key="", web_only=True)
    if src != "llm":
        return None
    common = dict(common)
    common.update(item={"name": name, "category": "웹 검색", "rule": f"질문 속 '{name}' → 가이드라인에 없음 → 웹 검색",
                        "query": web.query}, answer_source=src, llm_error=err, elapsed_ms=elapsed(), confidence="text")
    return _result(answer, "nod", status="ok", **common)


def _start_web(name: str) -> web_search.Background | None:
    """웹 검색을 미리 시작한다 (LLM을 쓸 때만: 카드 답에는 웹 결과를 넣을 수 없다)."""
    if not (USE_WEB and _use_llm and answer_generator.ANSWER_MODE == "llm") or answer_generator._too_slow:
        return None
    return web_search.Background(web_search.disposal_query(name))


def _web_results(web: web_search.Background | None, common: dict) -> list[dict]:
    if web is None:
        return []
    found = web.get()
    common["web"] = {"query": web.query, "ms": web.ms, "results": [{"title": w["title"], "host": w["host"],
                                                                    "href": w["href"]} for w in found]}
    return found


_SUBTOPIC = re.compile(r"라벨|뚜껑|깨진|깨졌|색깔|색상|담배|이물질|씻|헹|구멍|스프링|코팅|테이프|말라|남은|내용물|수거함|색")


def _guide_answer(item, status, ok_status, ok_motion, stage, common, elapsed, question: str = "",
                  material_name: str = "", web: web_search.Background | None = None, detail: str = "",
                  more: list[str] | None = None) -> dict:
    """3) 가이드라인 검색 → 4) 검색된 청크를 근거로 답변.
    status: text / sure / uncertain / material / cautious (answer_generator.generate 참고)"""
    cautious = status == "cautious"
    if _retriever is None:      # PDF를 아직 처리하지 않은 경우
        return _result(MSG_HARD_TO_RECYCLE if cautious else MSG_NO_GUIDE, "tilt", status="no_guide_index",
                       elapsed_ms=elapsed(), **common)
    stage("search")
    hits = []
    if question and _SUBTOPIC.search(question):
        # '페트병 라벨은 떼야 돼?'처럼 세부 질문이면 질문 문장으로도 찾아 본다 (FAQ가 잡히면 그것부터 답한다)
        q_hits = _retriever.search(f"{item.name_ko} {question}", item.category, k=8)
        if q_hits and _is_faq(q_hits[0].chunk) and _retriever.confident(q_hits, item.category):
            hits = q_hits
    hits = hits or _retriever.search(item.query, item.category, k=8)
    common["retrieval"] = {"method": _retriever.method, "min_score": _retriever.min_score,
                           "category_match": bool(hits) and hits[0].chunk["category"] == item.category,
                           "hits": [h.to_dict() for h in hits[:3]]}
    common["source"] = _retriever.source
    if not _retriever.confident(hits, item.category):
        found = _web_results(web, common)
        if found and _use_llm:          # 가이드라인에 없으면 웹 검색 결과만으로 (예전 RAG 챗봇의 웹 검색 대체 경로)
            stage("generate")
            answer, src, err = answer_generator.generate(item.name_ko, [], status, question=question,
                                                         category=item.category, use_llm=True, web=found,
                                                         detail=detail, web_only=True)
            common.update(answer_source=src, llm_error=err, elapsed_ms=elapsed())
            if src == "llm":
                return _result(answer, ok_motion, status=ok_status, **common)
        msg = MSG_HARD_TO_RECYCLE if cautious else MSG_NO_GUIDE
        return _result(msg, "tilt", status="no_guide", elapsed_ms=elapsed(), **common)
    stage("generate")
    use = select_evidence(hits, item.category, _retriever.min_score)
    found = _web_results(web, common)
    answer, src, err = answer_generator.generate(item.name_ko, use, status, question=question,
                                                 material_name=material_name, category=item.category,
                                                 use_llm=_use_llm, card_key=item.card, web=found, detail=detail,
                                                 more=more)
    common.update(answer_source=src, llm_error=err, elapsed_ms=elapsed())
    if not answer:
        return _result(MSG_HARD_TO_RECYCLE if cautious else MSG_NO_GUIDE, "tilt", status="no_guide", **common)
    return _result(answer, ok_motion, status=ok_status, **common)


def _is_table(c: dict) -> bool:
    return c.get("heading", "").startswith("세부요령")


def _is_faq(c: dict) -> bool:
    return c.get("heading", "").startswith("FAQ")


def select_evidence(hits, category: str, min_score: float) -> list[dict]:
    """답변 근거로 쓸 청크 (최대 2개).
    1위가 세부요령 표면 그것만 (한 품목의 배출방법이 온전히 들어 있다).
    1위가 FAQ면 그 답 + 같은 품목의 세부요령 표 (구체적인 경우 + 일반 배출방법).
    1위가 품목 페이지·기타면 그것만 (한 페이지에 여러 품목이 섞여 있어 다른 청크를 붙이면 엉뚱한 문장이 섞일 수 있다)."""
    top = hits[0].chunk
    if _is_faq(top):
        fam = CATEGORY_FAMILY.get(category, {category}) | {top["category"]}
        tables = [h for h in hits[1:] if _is_table(h.chunk) and h.chunk["category"] in fam and h.score >= min_score * 0.5]
        return [top] + [tables[0].chunk] if tables else [top]
    return [top]


def _result(speech, motion, **data) -> dict:
    return {"speech": speech, "motion": motion, "data": data}


def handle(text: str, frame, progress: Callable[[str], None] | None = None) -> dict:
    """팀 통합 진입점. 품목을 명시한 질문은 frame 없이 처리한다."""
    from demo_service import answer

    response = answer(text, frame, intent="recycle")
    if progress:
        progress("answer")
    return response


def handle_legacy(text: str, frame, progress: Callable[[str], None] | None = None) -> dict:
    t0 = time.perf_counter()

    def stage(name):
        if progress:
            try:
                progress(name)
            except Exception:
                pass

    def elapsed():
        return round((time.perf_counter() - t0) * 1000)

    try:
        if _classifier is None:
            init_legacy()
        detector = va.get_detector()
    except Exception as e:
        return _result(MSG_MODEL_ERROR, "tilt", status="model_error", error=repr(e)[:300])

    frames = va._pick_frames(frame)
    # 0) 질문에 물건 이름이 있으면("이 빗 어떻게 버려?", "페트병 어떻게 버려?") 그 이름으로 안내 (카메라 없어도 됨)
    said = _text_answer(text, stage, elapsed, {"_frame": frames[-1]} if frames else {})
    if said is not None:
        return said

    if not frames:
        return _result(MSG_NO_CAMERA, "tilt", status="no_camera")
    lum = float(np.median([brightness(f) for f in frames]))
    if lum < DARK_THRESHOLD:
        return _result(MSG_TOO_DARK, "tilt", status="too_dark", brightness=round(lum, 1), _frame=frames[-1])

    # 1) 물체 탐지 + 투표 (어떤 물체인지, 프레임별 박스)
    stage("analyze")
    all_dets = [detector.detect(f) for f in frames]
    sels = [detector.select(d) for d in all_dets]
    raw_boxes = [s.target.box if s.target else None for s in sels]          # 등록 인식기는 등록할 때와 같은 박스로
    picks = [pick_waste_target(s, f.shape) for s, f in zip(sels, frames)]
    sels = [Selection(p, [], s.candidates) for p, s in zip(picks, sels)]
    v = vote(sels)
    yolo = v.target.name_en if v.target else None
    boxes = [s.target.box if (s.target and s.target.name_en == yolo) else None for s in sels]

    # 2) 재질 분류 (박스를 잘라서, 여러 장 확률 평균) → 물체별 재질 사전확률과 결합
    mat = _classifier.classify(frames, boxes)
    ext = v.target is not None and v.target.source == "ext"
    strong = not ext or v.target.conf >= EXT_STRONG_CONF
    cnn_sure = mat.top1[1] >= UNKNOWN_TOP1 and (mat.top1[1] - mat.top2[1]) >= UNKNOWN_MARGIN
    # 이름과 재질이 안 맞으면 이름을 믿지 않는다 (예: 누워 있는 유리병을 '칫솔'로 봄 + CNN은 유리 확신)
    conflict = bool(yolo in PLAUSIBLE_MATERIALS and cnn_sure and mat.top1[0] not in PLAUSIBLE_MATERIALS[yolo])
    strong = strong and not conflict
    fused = fuse_material(mat.probs, yolo, 1.0 if strong else EXT_WEAK_TRUST)
    order = sorted(fused.items(), key=lambda kv: -kv[1])
    (m1, p1), (_, p2) = order[0], order[1]
    item = infer_item(yolo if strong else None, m1, p1)    # 약한 확장 어휘 이름은 박스(자르기)에만 쓴다
    best = v.best_index if v.target else len(frames) - 1
    mat_d = mat.to_dict()
    mat_d["fused"] = {k: round(val, 3) for k, val in order}
    mat_d["final"] = {"class": m1, "ko": MATERIAL_KO[m1], "prob": round(p1, 3),
                      "prior": yolo if yolo in MATERIAL_PRIOR else None}
    common = dict(
        brightness=round(lum, 1),
        material=mat_d,
        yolo=({"name_en": yolo, "name_ko": v.target.name_ko, "conf": round(v.target.conf, 3), "votes": v.counts}
              if yolo else {"name_en": None, "votes": v.counts}),
        item={"name": item.name_ko, "category": item.category, "rule": item.rule, "query": item.query},
        classifier=_classifier.name,
        _frame=frames[best], _detections=all_dets[best], _selection=v,
        _crop=crop_region(frames[best].shape, boxes[best])[0],
    )

    # 2-0) 등록한 시연 물건이면 그 이름과 등록할 때 정한 재질로 (가장 정확하고 빠름)
    if item_classifier.available():
        ir = item_classifier.predict(frames, raw_boxes)
        if ir is not None:
            common["registered"] = ir.to_dict()
            if ir.accepted:
                common["item_source"] = "registered"
                return _vlm_answer(text, vlm.VlmResult(ir.name, ir.material or "모름", "", True, ir.ms, "registered"),
                                   m1, stage, common, elapsed)

    # 2-1) gemma3(이미지 입력)가 물건 이름·재질을 말하면 그것을 따른다 (YOLO 80종에 없는 물건도 알아본다)
    if vlm.enabled():
        stage("vlm")
        vr = vlm.recognize(frames, boxes[best] or (v.target.box if v.target else None))
        if vr is not None:
            common["vlm"] = vr.to_dict()
            if vr.name:
                return _vlm_answer(text, vr, m1, stage, common, elapsed)

    # 규칙표에 없는 물체(휴대폰, 마스크, 칫솔 …)는 가이드라인 부록 '품목 사전'에 있으면 그대로 안내한다.
    # 확장 어휘(YOLOE)가 찾은 이름은 틀릴 수 있어서, 재질 CNN도 확신하지 못할 때만 "확실하진 않지만 ○○ 같아요"로 안내한다.
    if (_retriever is not None and yolo and item.rule.startswith("재질만") and v.target.conf >= DICT_MIN_CONF
            and not conflict and (strong or (not cnn_sure and v.target.conf >= EXT_HEDGE_CONF))):
        name_ko = v.target.name_ko
        hit = _retriever.lookup(name_ko, DICT_ALIASES.get(name_ko, ""))
        if hit is not None:
            stage("search")
            spoken = DICT_SPOKEN.get(name_ko, name_ko)
            common["item"] = {"name": spoken, "category": "품목사전", "rule": f"{yolo} → 품목 사전 '{hit.chunk['heading']}'",
                              "query": name_ko}
            common["retrieval"] = {"method": "dictionary", "min_score": None, "category_match": True,
                                   "hits": [hit.to_dict()]}
            common["source"] = _retriever.source
            common["confidence"] = "sure" if strong else "uncertain"
            stage("generate")
            answer, src, err = answer_generator.generate(spoken, [hit.chunk], "sure" if strong else "uncertain",
                                                         question=text, category="품목사전", use_llm=_use_llm)
            common.update(answer_source=src, llm_error=err, elapsed_ms=elapsed())
            return _result(answer, "nod" if strong else "tilt", status="ok" if strong else "uncertain", **common)

    # 재질 판단이 얼마나 확실한가
    yolo_decided = is_material_free(yolo) and "우선" in item.rule      # 과자 봉지 → 비닐류처럼 YOLO가 품목을 정한 경우
    known_object = (yolo in MATERIAL_PRIOR and strong) or not item.rule.startswith("재질만")
    if known_object:
        sure = p1 >= AMBIG_TOP1 and (p1 - p2) >= AMBIG_MARGIN
    else:   # 무슨 물건인지 모르면 CNN만 믿어야 하므로 더 엄격하게 (학습에 없던 물건을 엉뚱한 재질로 볼 수 있다)
        sure = p1 >= UNKNOWN_TOP1 and (p1 - p2) >= UNKNOWN_MARGIN
    sure = sure or yolo_decided

    if not sure and not known_object:
        # 물건을 모르고 재질도 애매: 두 재질이 비슷하게 나오면 혼합 재질 원칙을, 아니면 다시 보여 달라고
        if p2 >= MIXED_P2 and _retriever is not None:
            return _mixed_material_answer(stage, common, elapsed)
        return _result(MSG_UNCLEAR, "tilt", status="unclear", elapsed_ms=elapsed(), **common)

    cautious = m1 == "trash" and not yolo_decided
    if cautious:
        status = "cautious"                     # 재활용이 어려운 물건 같음
    elif not sure:
        status = "uncertain"                    # 물건은 알지만 재질이 애매
    elif item.rule.startswith("재질만"):
        status = "material"                     # 물건은 모르고 재질만 안다
    else:
        status = "sure"
    common["confidence"] = "sure" if sure else "uncertain"

    return _guide_answer(item, status, "ok" if sure else "uncertain", "nod" if sure else "tilt",
                         stage, common, elapsed, question=text, material_name=MATERIAL_NAME[m1])

