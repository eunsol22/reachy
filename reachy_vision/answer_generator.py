"""검색된 가이드라인 청크를 근거로, 사람이 말하듯 자연스러운 2~3문장 답을 만든다.

흐름 (예전 RAG 챗봇과 같은 구조: 검색 → 근거만 주고 LLM이 문장을 만든다)
1) LLM: Ollama 채팅 API(/api/chat). 시스템 프롬프트로 '리치' 말투를 정하고, 예시 대화 3개를 보여 준다.
   사용자의 실제 질문, 인식 상태(확실함/확실하지 않음/재질만 앎), 핵심 요령(말투를 바꾼 것), 가이드 원문을 넣는다.
2) 검증: 근거에 없는 배출 장소·숫자, 종량제 품목을 재활용된다고 한 답, 다른 품목 이름으로 시작한 답,
   근거와 겹치는 요령이 하나도 없는 답은 버린다.
3) 대체 경로(LLM이 꺼져 있거나 검증에 떨어지거나 시간 초과): answer_cards의 카드 또는
   가이드라인 문장을 말투만 바꿔 조립한다. 이 경로만으로도 시연이 되도록 만들었다.

모델: RECYCLE_LLM 환경변수 → 없으면 설치된 모델 중 PREFERRED_MODELS 순서로 고른다.
팀 음성 대화 담당의 LLM 함수로 바꿔 끼우려면:
    import answer_generator
    answer_generator.set_llm(lambda prompt: team_llm(prompt))   # 문자열을 받아 문자열을 돌려주는 함수
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.request
from typing import Callable

from answer_cards import (find_card, compose, compose_statements, colloquial, is_complete, eun, euro,
                          HEDGE, gat, has_own_topic)

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST
# 한국어가 자연스러운 순서. 설치된 것 중 앞에 있는 것을 쓴다 (tools/llm_compare.py --compare로 직접 비교해 보고 바꿔도 된다)
# gemma3:4b를 맨 앞에 둔다: 물건 인식(이미지)에도 같은 모델을 쓰면 모델 하나만 메모리에 올리면 된다.
PREFERRED_MODELS = ["gemma3:4b", "qwen3.5:4b", "exaone3.5:2.4b", "qwen3:4b", "gemma3:1b"]
OLLAMA_MODEL: str | None = os.environ.get("RECYCLE_LLM") or None    # None이면 자동 선택
LLM_TIMEOUT = 30          # 초. 넘으면 카드로 답하고, 그 뒤로는 계속 카드로 답한다 (시연 중 매번 기다리지 않게)
TEMPERATURE = 0.3
MAX_SENTENCES = 3
ANSWER_MODE = "llm"       # "llm": LLM 우선, "card": 항상 카드/템플릿 (가장 빠르고 매번 같은 답)

STATUS_KO = {"sure": "확실함", "text": "사용자가 이름을 말함", "uncertain": "확실하지 않음",
             "material": "물건은 모르고 재질만 앎", "cautious": "재활용이 어려운 물건 같음"}

_custom_llm: Callable[[str], str] | None = None
_resolved_model: str | None = None
_too_slow = False         # 한 번 시간 초과가 나면 True → 이후 카드로 답한다 (reset_speed()로 되돌림)


def reset_speed():
    global _too_slow
    _too_slow = False


def set_llm(fn: Callable[[str], str] | None):
    """LLM 함수를 바꿔 끼운다. None이면 다시 Ollama."""
    global _custom_llm
    _custom_llm = fn


# ------------------------------------------------------------------ Ollama

def _post(path: str, body: dict, timeout: float, host: str | None = None) -> dict:
    req = urllib.request.Request(f"{host or OLLAMA_HOST}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def installed_models(host: str | None = None) -> list[str]:
    with urllib.request.urlopen(f"{host or OLLAMA_HOST}/api/tags", timeout=3) as r:
        return [m["name"] for m in json.loads(r.read().decode()).get("models", [])]


def _has(names: list[str], model: str) -> bool:
    return model in names or (":" not in model and f"{model}:latest" in names)


def pick_model(host: str | None = None) -> str:
    """사용할 모델 이름. OLLAMA_MODEL이 정해져 있으면 그것, 아니면 설치된 모델 중 선호 순서."""
    global _resolved_model
    if OLLAMA_MODEL:
        return OLLAMA_MODEL
    if _resolved_model:
        return _resolved_model
    try:
        names = installed_models(host)
    except Exception:
        return PREFERRED_MODELS[0]
    for m in PREFERRED_MODELS:
        if _has(names, m):
            _resolved_model = m
            return m
    return PREFERRED_MODELS[0]


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def ollama_chat(messages: list[dict], model: str | None = None, host: str | None = None,
                timeout: float | None = None) -> str:
    """Ollama /api/chat. 표준 라이브러리만 쓴다. qwen 계열의 생각(think) 출력은 끈다."""
    model = model or pick_model(host)
    body = {"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "30m",
            "options": {"temperature": TEMPERATURE, "top_p": 0.9, "num_predict": 180}}
    try:
        out = _post("/api/chat", body, timeout or LLM_TIMEOUT, host)
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        body.pop("think")                 # 'think' 옵션을 모르는 예전 Ollama
        out = _post("/api/chat", body, timeout or LLM_TIMEOUT, host)
    return _strip_think(out.get("message", {}).get("content", ""))


def ollama_generate(prompt: str, model: str | None = None, host: str | None = None,
                    timeout: float | None = None) -> str:
    """(하위 호환) 문자열 하나로 묻기."""
    return ollama_chat([{"role": "user", "content": prompt}], model, host, timeout)


def ollama_status(model: str | None = None, host: str | None = None) -> tuple[bool, str]:
    """Ollama 서버가 켜져 있고 모델이 받아져 있는지. 성공하면 (True, 쓸 모델 이름)."""
    try:
        names = installed_models(host)
    except Exception as e:
        return False, f"Ollama 서버에 연결할 수 없습니다 ({e.__class__.__name__}). Ollama 앱이 켜져 있는지 확인하세요."
    model = model or pick_model(host)
    if not _has(names, model):
        return False, (f"모델 {model}이 없습니다. 'ollama pull {model}' 후 다시 실행하세요. "
                       f"(있는 모델: {names}, 추천 순서: {PREFERRED_MODELS})")
    return True, model


def warmup(background: bool = True):
    """첫 질문이 느리지 않게 모델을 미리 메모리에 올린다.
    실제 질문과 같은 시스템 프롬프트·예시 대화를 보내 두면 Ollama가 그 앞부분 계산을 재사용해서
    이후 질문마다 처리할 글자가 크게 줄어든다."""
    def run():
        try:
            dummy = [{"category": "페트병", "page_start": 14, "text": "내용물을 비우고 물로 헹구는 등 이물질을 제거하여 배출"}]
            ollama_chat(build_messages("페트병", dummy), timeout=180)
        except Exception:
            pass
    if background:
        threading.Thread(target=run, daemon=True).start()
    else:
        run()


# ------------------------------------------------------------------ 프롬프트

SYSTEM_PROMPT = """너는 책상 위의 작은 생활 도우미 로봇 '리치'야. 자취생에게 쓰레기 버리는 방법을 말로 알려 준다.
지킬 것:
1. [핵심 요령], [가이드 원문], [웹 검색 결과]에 있는 방법만 말한다. 없는 장소, 방법, 숫자는 지어내지 않는다.
   가이드(2018년)와 웹 검색 결과가 다르면 정부·지자체 웹 자료를 따른다. 이 물건과 관계없는 검색 결과는 무시한다.
   재질에 따라 버리는 곳이 다르면 이 물건의 재질에 맞는 방법을 말한다.
2. 친근한 존댓말(해요체)로 2~3문장, 110자 안쪽. 귀로 듣기 좋게 짧게 끊어 말한다.
3. 공문서 말투는 일상 말로 바꾼다: 배출 → 버려요, 이물질을 제거 → 깨끗이 헹궈요, 부착상표 → 라벨, 가급적 → 되도록.
4. 사용자가 특정한 것(라벨, 뚜껑, 깨진 경우 등)을 물었으면 그 답부터 말한다.
5. 인식 상태가 '확실하지 않음'이면 '확실하진 않지만 ○○ 같아요'로 시작하고, '물건은 모르고 재질만 앎'이면 '○○으로 된 물건 같아요'로 시작한다.
6. 목록, 기호, 괄호, 따옴표, 영어, 이모지를 쓰지 않는다. 인사나 되묻는 말은 하지 않는다."""

FEW_SHOT = [
    ("[인식] 페트병 / 인식 상태: 확실함\n[질문] 이거 어떻게 버려?\n"
     "[핵심 요령]\n- 플라스틱류로 분리배출하면 돼요.\n- 안을 비우고 물로 한 번 헹궈 주세요.\n- 라벨이랑 뚜껑은 되도록 떼어서 따로 버려 주세요.\n"
     "[가이드 원문]\n내용물을 비우고 물로 헹구는 등 이물질을 제거하여 배출\n페트병 라벨, 뚜껑은 가급적 분리해서 별도 배출",
     "페트병이네요. 안을 비우고 물로 한 번 헹군 다음, 라벨이랑 뚜껑은 떼서 따로 버려 주세요. 몸통은 플라스틱류로 내놓으면 돼요."),
    ("[인식] 캔 / 인식 상태: 확실하지 않음\n[질문] 이거 분리수거 어떻게 해?\n"
     "[핵심 요령]\n- 캔류로 분리배출하면 돼요.\n- 안을 비우고 물로 한 번 헹궈 주세요.\n- 담배꽁초 같은 건 넣지 마세요.\n"
     "[가이드 원문]\n내용물을 비우고 물로 헹구는 등 이물질을 제거하여 배출\n담배꽁초 등 이물질을 넣지 않고 배출",
     "확실하진 않지만 캔 같아요. 캔이라면 안을 비우고 헹군 다음 캔류로 버리면 되고, 담배꽁초 같은 건 넣지 마세요."),
    ("[인식] 칫솔 / 인식 상태: 사용자가 이름을 말함\n[질문] 칫솔은 어떻게 버려?\n"
     "[핵심 요령]\n- 종량제 봉투에 버려 주세요.\n[가이드 원문]\n칫솔: 쓰레기종량제 봉투로 배출",
     "칫솔은 분리배출 대상이 아니라서 종량제 봉투에 버리면 돼요."),
]


def _evidence_text(chunks: list[dict], max_chars: int = 350) -> str:
    """가이드 원문 (짧게). CPU에서는 프롬프트 길이가 곧 응답 시간이라 청크 2개, 각 350자까지만."""
    parts = []
    for c in chunks[:2]:
        t = re.sub(r"\n{2,}", "\n", c["text"]).strip()
        parts.append(f"({c.get('category', '')}, {c.get('page_start', '?')}쪽)\n{t[:max_chars]}")
    return "\n\n".join(parts)


def key_points(item: str, chunks: list[dict], category: str = "", card_key: str | None = None) -> list[str]:
    """LLM에 줄 핵심 요령 (말투를 바꾼 문장). 카드가 있으면 카드, 없으면 근거 문장."""
    card = find_card(item, category, card_key)
    if chunks and chunks[0].get("category") == "품목사전":
        pts = [dictionary_answer(item, chunks[0])]
    elif card:
        pts = [s.strip() for s in re.split(r"(?<=[.요])\s+", card["dest"]) if s.strip()] + card["tips"]
    else:
        pts = [colloquial(s) for s in _statements(chunks) if is_complete(s)]
    return pts[:5]


def _web_text(web: list[dict] | None) -> str:
    return "\n".join(f"- ({w['host']}) {w['title']}: {w['body']}" for w in (web or []))


def build_messages(item: str, chunks: list[dict], status: str = "sure", question: str = "",
                   material_name: str = "", category: str = "", card_key: str | None = None,
                   web: list[dict] | None = None, detail: str = "") -> list[dict]:
    label = item if status != "material" else f"{item} (재질: {material_name})"
    if detail:
        label += f" ({detail})"
    pts = "\n".join(f"- {p}" for p in key_points(item, chunks, category, card_key))
    user = (f"[인식] {label} / 인식 상태: {STATUS_KO.get(status, status)}\n"
            f"[질문] {question.strip() or '이거 어떻게 버려?'}\n"
            f"[핵심 요령]\n{pts}\n[가이드 원문]\n{_evidence_text(chunks)}")
    if web:
        user += f"\n[웹 검색 결과]\n{_web_text(web)}"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in FEW_SHOT:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user})
    return msgs


def build_prompt(item: str, chunks: list[dict], status: str = "sure", question: str = "",
                 material_name: str = "", category: str = "", card_key: str | None = None,
                 web: list[dict] | None = None, detail: str = "") -> str:
    """set_llm으로 바꿔 끼운 '문자열 → 문자열' LLM용 한 덩어리 프롬프트."""
    m = build_messages(item, chunks, status, question, material_name, category, card_key, web, detail)
    ex = "\n\n".join(f"예시 입력:\n{u}\n예시 답:\n{a}" for u, a in FEW_SHOT)
    return f"{m[0]['content']}\n\n{ex}\n\n입력:\n{m[-1]['content']}\n답:"


# ------------------------------------------------------------------ 후처리

_HYPHENS = "".join(map(chr, [0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212]))
# 가이드라인 원문의 오타. 근거 데이터는 원문 그대로 두고 말할 때만 고친다.
SPEECH_TYPO = {"종투": "봉투", "대형페기물": "대형폐기물", "대형으로처리": "대형폐기물로 처리", "명합지갑": "명함지갑"}


def to_speech(text: str, max_sentences: int = MAX_SENTENCES) -> str:
    """TTS용으로 정리: 마크다운·기호·괄호 제거, 원문 오타 교정, 되묻는 문장 제거, 최대 3문장."""
    text = re.sub(f"[{_HYPHENS}]", "-", text or "")
    text = re.sub("[" + "".join(map(chr, list(range(0, 10)) + list(range(11, 32)) + [127])) + "]", " ", text)
    for a, b in SPEECH_TYPO.items():
        text = text.replace(a, b)
    t = re.sub(r"\*\*|__|`|#+", "", text)
    t = re.sub(r"(^|\n)\s*([-*•·◦▪■□○●◆◇※]|\d+[.)])\s*", r"\1", t)
    t = re.sub(r"[>\[\]•◦▪■□○●◆◇※→⇒➜✓✔]+", " ", t)
    t = re.sub(r"\([^)]*\)", "", t)
    t = re.sub(r"[\"'“”‘’]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    sents = [s.strip() for s in re.findall(r"[^.!?。]+[.!?。]?", t) if len(s.strip()) > 1]
    sents = [s for s in sents if not s.endswith("?")]               # LLM이 되묻는 문장
    sents = [s for i, s in enumerate(sents) if s not in sents[:i]]  # 같은 문장 반복
    out = " ".join(sents[:max_sentences]).strip()
    if out and out[-1] not in ".!?":
        out += "."
    return re.sub(r"\s+([.,!])", r"\1", out)


# ------------------------------------------------------------------ 검증

# 답에 나오면 근거에도 있어야 하는 배출 장소
DEST_PATTERNS = {
    "종량제 봉투": r"종량제", "수거함": r"수거함", "주민센터": r"주민\s*센터", "약국·보건소": r"약국|보건소",
    "반납·보증금": r"반납|소매점|마트|회수기|보증금", "대형폐기물": r"대형\s*폐기물", "폐가전": r"폐가전|가전제품|방문\s*수거",
    "불연성": r"불연성", "편의점": r"편의점", "고철": r"고철", "음식물": r"음식물\s*(?:류|쓰레기)",
}
# 말투가 달라도 같은 요령 (예: 근거 '헹구는' ↔ 답 '헹궈')
SHARED_TIPS = [r"비우|비운|비워", r"헹구|헹궈|헹군|씻", r"라벨|부착상표|상표", r"뚜껑", r"떼|제거|분리", r"펴서|펴",
               r"묶", r"압착|눌러|납작", r"종량제", r"수거함", r"반납|보증금", r"신문지|감싸|싸서", r"가스|노즐",
               r"말려|말린|말리", r"플라스틱류|종이류|비닐류|캔류|유리병류|고철|종이팩|스티로폼|발포",
               r"대형\s*폐기물", r"폐가전|가전제품", r"불연성", r"재질에\s*맞게|재질별"]
_RECYCLE_CLAIM = r"분리\s*배출|분리수거|재활용\s*(?:이\s*)?(?:가능|돼요|됩니다|할\s*수)"
_RECYCLE_EVIDENCE = r"분리|재활용|류로|류에|수거함|반납|고철|종이팩|유리병|캔|플라스틱|비닐|재질에"


def check_answer(answer: str, item: str, evidence: str, category: str = "") -> str | None:
    """LLM 답을 검증한다. 문제가 있으면 이유, 없으면 None."""
    if len(answer) < 12:
        return "너무 짧음"
    if len(answer) > 220:
        return "너무 긺"
    for w in re.findall(r"[A-Za-z]{2,}", answer):
        if w.lower() not in evidence.lower():
            return f"영어 섞임({w})"
    for n in re.findall(r"\d+", answer):
        if n not in evidence:
            return f"근거에 없는 숫자({n})"
    for name, pat in DEST_PATTERNS.items():
        if re.search(pat, answer) and not re.search(pat, evidence):
            return f"근거에 없는 배출 장소({name})"
    positive = re.sub(r"(분리\s*배출|분리수거|재활용)[^.]{0,10}?(아니|안\s|안돼|어려|불가|못|없)", "", answer)
    if re.search("종량제", evidence) and not re.search(_RECYCLE_EVIDENCE, evidence) and re.search(_RECYCLE_CLAIM, positive):
        return "종량제 품목을 분리배출한다고 함"
    if not any(re.search(p, answer) and re.search(p, evidence) for p in SHARED_TIPS):
        return "근거와 맞는 요령이 없음"
    if wrong_subject(answer, item, category):
        return "다른 품목 이름으로 답함"
    return None


def wrong_subject(answer: str, item: str, category: str = "") -> bool:
    """첫 문장이 이 품목이 아니라 다른 품목 이름으로 시작하는지 (예: 캔을 물었는데 '페트병은 …')."""
    from item_rules import RULES, MATERIAL_ONLY
    names = {r[2] for r in RULES} | {v[0] for v in MATERIAL_ONLY.values()} | {r[3] for r in RULES}
    first = re.split(r"(?<=[.!?])\s", answer.strip())[0]
    if item in first or (category and category in first):
        return False
    mine = {item, category}
    others = [n for n in names if n not in mine and not any(n in m or m in n for m in mine if m)]
    return any(n in first for n in others)


def grounded(answer: str, chunks: list[dict], min_overlap: float = 0.3) -> bool:
    """(하위 호환) 답의 글자 2-gram 중 근거에 있는 비율."""
    def grams(s):
        s = re.sub(r"\s+", "", s)
        return {s[i:i + 2] for i in range(len(s) - 1)}
    a = grams(answer)
    if not a:
        return False
    ref = set().union(*(grams(c["text"]) for c in chunks))
    return len(a & ref) / len(a) >= min_overlap


def _ensure_status(answer: str, item: str, status: str, material_name: str) -> str:
    """LLM이 인식 상태를 빠뜨려도 단정하지 않게 앞에 붙인다."""
    if status == "uncertain" and not re.search(r"확실하|같아요|것 같", answer):
        return to_speech(HEDGE.format(gat(item)) + " " + answer)
    if status == "material" and not re.search(r"같아요|보여요", answer):
        return to_speech(f"{euro(material_name)} 된 물건 같아요. " + answer)
    if status == "cautious" and "재활용이 어려" not in answer:
        return to_speech("재활용이 어려운 물건 같아요. " + answer)
    return answer


# ------------------------------------------------------------------ 템플릿 (LLM 대체 경로)

_DICT_LABEL = {"고철": "고철로", "플라스틱": "플라스틱류로", "종량제봉투": "종량제 봉투에", "불연성종량제": "불연성 쓰레기로",
               "종이": "종이류로", "비닐": "비닐류로", "대형": "대형폐기물로", "가전제품": "폐가전제품으로",
               "불연성": "불연성 쓰레기로", "종이팩": "종이팩으로", "고철재질별분리": "고철로"}


def dictionary_answer(item: str, chunk: dict, status: str = "sure") -> str:
    """부록 품목 사전 항목을 말로: '칫솔: 쓰레기종량제 봉투로 배출' → '칫솔은 종량제 봉투에 버려 주세요.'
    '대상 : 플라스틱 그릇 → 플라스틱'처럼 재질별로 나뉜 항목은 재질별로 읽어 준다."""
    body = chunk["text"].split(":", 1)[1].strip() if ":" in chunk["text"] else chunk["text"]
    parts = [p.strip() for p in body.split(" / ") if p.strip()]
    targets = [p for p in parts if p.startswith("대상")]
    head = HEDGE.format(gat(item)) + " " if status == "uncertain" else ""
    if targets:
        pieces = []
        for t in targets:
            what, _, lab = t.partition("→")
            what = what.replace("대상", "").strip(" :")
            dest = _DICT_LABEL.get(lab.strip(), euro(lab.strip()))
            pieces.append(f"{eun(what)} {dest}")
        return to_speech(f"{head}{eun(item)} 재질에 따라 달라요. " + ", ".join(pieces) + " 버려 주세요.")
    raw = " ".join(p for p in parts if not p.startswith("※"))     # ※ 참고 문구는 뺀다
    text = colloquial(raw)
    # 본문에 이미 주제어가 있으면('기름에 오염된 내부 종이는 …') '피자박스의 경우 …'로
    if re.match(rf"^[^,.]{{0,8}}{re.escape(item)}(은|는|이|가) ", text):    # '사용한 랩은 …'처럼 본문이 이름으로 시작하면 그대로
        return to_speech(f"{head}{text}", MAX_SENTENCES + (1 if head else 0))
    subj = f"{item}의 경우" if has_own_topic(raw) else eun(item)
    return to_speech(f"{head}{subj} {text}", MAX_SENTENCES + (1 if head else 0))


ACTION_WORDS = ("비우", "헹구", "헹궈", "제거", "떼", "분리", "압착", "찌그러", "펴서", "묶어", "넣", "배출", "버려", "버린")


def chunk_statements(chunk: dict) -> list[str]:
    """청크에서 '배출 요령' 문장만 원문 순서대로 뽑는다.
    세부요령 표: '● 배출방법' 아래 '-' 줄 / FAQ: 'A :' 답변 줄 / 품목 페이지: '●' 줄 / 그 밖: '-' 줄"""
    lines = [ln.strip() for ln in chunk["text"].split("\n") if ln.strip()]
    out = []
    if any(ln.startswith("Q :") for ln in lines):                       # FAQ
        ans = [ln for ln in lines if ln.startswith("A :")]
        if ans:
            out.append(ans[0][3:].strip())
        return out
    if chunk.get("lines_chunk"):
        return [ln.lstrip("-● ").strip() for ln in lines if not ln.startswith(("☞", "※"))]
    in_method = any(ln.startswith("● 배출방법") for ln in lines)
    active = not in_method
    for ln in lines:
        if ln.startswith("● 배출방법"):
            active = True
            continue
        if ln.startswith(("● 해당품목", "● 비해당품목")):
            active = False
            continue
        if active and ln.startswith(("-", "●")):
            out.append(ln.lstrip("-● ").strip())
    if not out:
        for raw in re.split(r"\n|(?<=[.다요])\s", chunk["text"]):
            raw = raw.strip()
            if raw and not raw.startswith(("Q", "※", "*", "☞")) and any(w in raw for w in ACTION_WORDS):
                out.append(raw)
    return out


def _statements(chunks: list[dict]) -> list[str]:
    seen, out = set(), []
    for c in chunks:
        for st in chunk_statements(c):
            s = to_speech(st, 1)
            key = re.sub(r"\W", "", s)
            if 8 <= len(s) <= 90 and key not in seen:
                seen.add(key)
                out.append(s)
    return out


_STOP = {"이거", "이건", "이게", "어떻게", "버려", "버려요", "버리", "버리면", "버릴", "버리는", "분리배출", "분리수거", "그럼",
         "그러면", "해야", "하나요", "돼요", "되나요", "어떡해", "알려줘", "알려", "주세요", "있어", "이것", "그거", "근데"}


def faq_for_question(chunks: list[dict], question: str, item: str) -> str | None:
    """근거 1위가 FAQ이고, 질문에 FAQ 주제(라벨, 뚜껑, 깨진 …)가 들어 있으면 그 FAQ 답."""
    if not chunks or not question or not chunks[0].get("heading", "").startswith("FAQ"):
        return None
    head = chunks[0]["heading"]
    words = {re.sub(r"(은|는|이|가|을|를|도|에|의|랑|이랑|하고)$", "", w) for w in re.findall(r"[가-힣]{2,}", question)}
    words = {w for w in words if len(w) >= 2 and w not in _STOP and w not in item and item not in w}
    if not any(w in head for w in words):
        return None
    st = chunk_statements(chunks[0])
    return colloquial(to_speech(st[0], 1)) if st and is_complete(st[0]) else None


def template_answer(item: str, chunks: list[dict], status: str = "sure", question: str = "",
                    material_name: str = "", category: str = "", card_key: str | None = None,
                    more: list[str] | None = None) -> str:
    """LLM 없이 답한다: 품목 사전 → 사전 문장, 카드가 있으면 카드, 없으면 근거 문장을 말투만 바꿔서."""
    if chunks and chunks[0].get("category") == "품목사전":
        return dictionary_answer(item, chunks[0], status)
    card = find_card(item, category or (chunks[0].get("category", "") if chunks else ""), card_key)
    faq = faq_for_question(chunks, question, item)
    if card:
        return to_speech(compose(item, card, status, material_name, [faq] if faq else None, more), 4)
    sts = _statements(chunks)
    if faq:
        sts = [chunk_statements(chunks[0])[0]] + sts
    return to_speech(compose_statements(item, sts, status, material_name), 4)


# ------------------------------------------------------------------ 진입점

_SUBTOPIC_Q = re.compile(r"라벨|뚜껑|깨진|깨졌|색깔|담배|이물질|씻|헹|구멍|스프링|코팅|테이프|남은|내용물|수거함")

def generate(item: str, chunks: list[dict], status: str = "sure", question: str = "", material_name: str = "",
             category: str = "", use_llm: bool = True, card_key: str | None = None,
             web: list[dict] | None = None, detail: str = "",
             more: list[str] | None = None, web_only: bool = False,
             use_web_card: bool = True) -> tuple[str, str, str | None]:
    """(답변, 출처 "llm"/"template", LLM을 못 쓴 이유)

    status: sure(확실함) / text(사용자가 이름을 말함) / uncertain(물건은 알지만 확실하지 않음)
            material(재질만 앎) / cautious(재활용이 어려운 물건 같음)"""
    global _too_slow
    category = category or (chunks[0].get("category", "") if chunks else "")
    # 0) 미리 만들어 둔 웹 검색 답변 (tools/build_web_knowledge.py). 세부 질문(라벨은? 깨지면?)이고 LLM을 바로 쓸 수 있으면 건너뛴다
    if use_web_card and not (question and _SUBTOPIC_Q.search(question) and ANSWER_MODE == "llm" and use_llm):
        import web_cards
        found = web_cards.find(item)
        if found:
            ans = found[1]["answer"]
            if status == "uncertain":
                ans = to_speech(HEDGE.format(gat(item)) + " " + ans, MAX_SENTENCES + 1)
            return ans, "web_card", None
    err = None
    if use_llm and ANSWER_MODE == "llm" and _too_slow:
        err = "앞서 LLM 시간 초과 → 이번 실행에서는 카드로 답함"
    elif use_llm and ANSWER_MODE == "llm" and (chunks or (web_only and web)):
        try:
            if _custom_llm:
                raw = _custom_llm(build_prompt(item, chunks, status, question, material_name, category, card_key,
                                               web, detail))
            else:
                raw = ollama_chat(build_messages(item, chunks, status, question, material_name, category, card_key,
                                                 web, detail))
            ans = to_speech(_strip_think(raw))
            card = find_card(item, category, card_key)
            evidence = "\n".join(c["text"] for c in chunks) + (
                "\n" + card["dest"] + " " + " ".join(card["tips"]) if card and category != "품목사전" else "")
            evidence += "\n" + "\n".join(w["title"] + " " + w["body"] for w in (web or []))
            err = check_answer(ans, item, evidence, category) if ans else "빈 답변"
            if err is None:
                return _ensure_status(ans, item, status, material_name), "llm", None
        except Exception as e:
            err = f"{e.__class__.__name__}: {str(e)[:120]}"
    elif use_llm and ANSWER_MODE != "llm":
        err = "ANSWER_MODE=card"
    if err and ("timed out" in err or "Timeout" in err):
        _too_slow = True
    return template_answer(item, chunks, status, question, material_name, category, card_key, more), "template", err


def polite(sentence: str) -> str:
    """(하위 호환) 가이드라인 문장을 말하는 말투로."""
    return colloquial(sentence)


def josa(word: str, with_batchim: str, without: str) -> str:
    from object_mapping import has_batchim
    return word + (with_batchim if has_batchim(word) else without)
