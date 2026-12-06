"""멀티모달 LLM(gemma3:4b, Ollama)으로 "손에 든 물건이 무엇인지, 무슨 재질인지" 알아낸다.

왜 필요한가
- YOLO(COCO 80종)는 배운 80종 중 하나로만 답한다. 목록에 없는 화장품 병을 보여 주면 '모르겠다'가 아니라
  가장 비슷한 '휴대폰'이라고 한다(닫힌 집합 분류의 한계). 확장 어휘(YOLOE)도 이름이 자주 틀렸다.
- gemma3:4b는 이미지를 입력으로 받는 멀티모달 모델이라(강의 chap15 'Gemma3 이미지 입력 예제')
  물건 이름을 정해진 목록 없이 말할 수 있고 재질도 함께 본다.

흐름: 최근 프레임 중 가장 선명한 것 → YOLO가 찾은 위치 주변을 넉넉히 잘라서(없으면 전체) →
      Ollama /api/chat (images) + JSON 형식 강제(format) → {"name", "material", "other_parts", "sure"}

YOLO는 그대로 쓴다: 미리보기의 실시간 박스, 자를 위치, 그리고 gemma3를 못 쓸 때의 대체 경로.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

import answer_generator as ag

VLM_MODEL = "gemma3:4b"       # 이미지 입력이 되는 모델 (gemma3:4b 이상, qwen3.5:4b 등). ollama pull gemma3:4b
VLM_TIMEOUT = 60              # 초. 실측(CPU, gemma3:4b): 사진 한 장 약 37초. 넘으면 이번 실행에서는 YOLO로
MAX_SIDE = 640                # 보낼 이미지 긴 변 (모델 안에서 다시 줄이므로 더 크게 보낼 필요 없음)
CROP_MARGIN = 0.6             # YOLO 박스 주변을 박스 크기의 이 비율만큼 더 넣는다 (박스가 조금 틀려도 물건이 들어오게)

MATERIALS = ["플라스틱", "유리", "금속", "종이", "골판지", "비닐", "스티로폼", "나무", "천", "고무", "도자기", "섞임", "모름"]
# gemma3 재질 → 재질 CNN 클래스 (item_rules / 답변 카드에서 쓰는 이름)
MATERIAL_CLASS = {"플라스틱": "plastic", "유리": "glass", "금속": "metal", "종이": "paper", "골판지": "cardboard",
                  "비닐": "plastic", "스티로폼": "plastic", "나무": "trash", "천": "trash", "고무": "trash",
                  "도자기": "trash"}

# 프롬프트는 짧게: CPU에서는 처리할 글자 수가 곧 시간이다 (v8의 긴 설명 대비 약 1/3). 재질 목록은 SCHEMA가 강제한다.
PROMPT = ("손에 든 물건 하나(없으면 가운데 물건). name: 물건 종류를 짧은 한국어로(상표·색 빼고. 예: 페트병, 화장품 병, 칫솔), "
          "안 보이면 \"없음\". material: 몸통 재질, 여러 재질이 비슷하게 섞였으면 섞임. "
          "other_parts: 몸통과 재질이 다른 부분, 없으면 빈 문자열. sure: 종류가 확실하면 true.")

SCHEMA = {"type": "object",
          "properties": {"name": {"type": "string"}, "material": {"type": "string", "enum": MATERIALS},
                         "other_parts": {"type": "string"}, "sure": {"type": "boolean"}},
          "required": ["name", "material", "other_parts", "sure"]}


@dataclass
class VlmResult:
    name: str
    material: str                 # MATERIALS 중 하나
    other_parts: str = ""
    sure: bool = False
    ms: int = 0
    model: str = ""
    raw: str = ""
    crop_box: tuple | None = None
    image: np.ndarray | None = field(default=None, repr=False)

    @property
    def material_class(self) -> str | None:
        return MATERIAL_CLASS.get(self.material)

    def to_dict(self) -> dict:
        return {"name": self.name, "material": self.material, "other_parts": self.other_parts, "sure": self.sure,
                "ms": self.ms, "model": self.model}


ENABLED: bool | None = None     # None이면 Ollama에 VLM_MODEL이 있을 때 자동으로 쓴다. demo.py --fast는 False
_status: tuple[bool, str] | None = None


def enabled() -> bool:
    return status()[0] if ENABLED is None else ENABLED


def status(refresh: bool = False) -> tuple[bool, str]:
    """(쓸 수 있는지, 모델 이름 또는 이유). Ollama가 꺼져 있거나 모델이 없으면 False."""
    global _status
    if _status is None or refresh:
        try:
            names = ag.installed_models()
            _status = (True, VLM_MODEL) if ag._has(names, VLM_MODEL) else (
                False, f"{VLM_MODEL} 없음 → 'ollama pull {VLM_MODEL}' (있는 모델: {names})")
        except Exception as e:
            _status = (False, f"Ollama 연결 안 됨 ({e.__class__.__name__})")
    return _status


def sharpness(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def pick_frame(frames: list[np.ndarray]) -> np.ndarray:
    """가장 선명한 프레임 (물건을 움직이는 중에 찍힌 흐린 프레임을 피한다). 최근 쪽에 약간 가중."""
    if len(frames) == 1:
        return frames[0]
    scores = [sharpness(f) * (1 + 0.05 * i) for i, f in enumerate(frames)]
    return frames[int(np.argmax(scores))]


def crop(img: np.ndarray, box: tuple | None) -> tuple[np.ndarray, tuple]:
    """YOLO 박스 주변을 넉넉히 자른다. 박스가 없으면 전체."""
    h, w = img.shape[:2]
    if box is None:
        x1, y1, x2, y2 = 0, 0, w, h
    else:
        bx1, by1, bx2, by2 = box
        mx, my = (bx2 - bx1) * CROP_MARGIN, (by2 - by1) * CROP_MARGIN
        x1, y1 = int(max(0, bx1 - mx)), int(max(0, by1 - my))
        x2, y2 = int(min(w, bx2 + mx)), int(min(h, by2 + my))
        if (x2 - x1) * (y2 - y1) < 0.08 * w * h:          # 너무 작게 잘리면 물건이 뭔지 모를 수 있어 넓힌다
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            half_w, half_h = 0.2 * w, 0.2 * h
            x1, y1 = int(max(0, cx - half_w)), int(max(0, cy - half_h))
            x2, y2 = int(min(w, cx + half_w)), int(min(h, cy + half_h))
    out = img[y1:y2, x1:x2]
    s = MAX_SIDE / max(out.shape[:2])
    if s < 1:
        out = cv2.resize(out, (int(out.shape[1] * s), int(out.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return out, (x1, y1, x2, y2)


def to_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode()


def clean_name(name: str) -> str:
    """'화장품 병(유리)' → '화장품 병'. 영어·기호 제거, 너무 길면 자른다."""
    name = re.sub(r"\(.*?\)|\[.*?\]", "", name or "")
    name = re.sub(r"[^가-힣0-9 ]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name[:15].strip()


def parse(raw: str) -> dict | None:
    """모델 답(JSON)을 읽는다. 앞뒤에 다른 글이 붙어도 첫 {...}를 찾는다."""
    raw = ag._strip_think(raw)
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    name = clean_name(str(d.get("name", "")))
    mat = str(d.get("material", "모름")).strip()
    if mat not in MATERIALS:
        mat = next((x for x in MATERIALS if x in mat), "모름")
    sure = d.get("sure")
    sure = sure if isinstance(sure, bool) else str(sure).lower() in ("true", "1", "yes", "확실")
    other = clean_name(str(d.get("other_parts", ""))).strip()
    if re.fullmatch(r"(해당\s*)?(없음|없다|없어요|없습니다|없고|없음 없음|모름|무)?", other):
        other = ""                                       # gemma3가 '없음'이라고 쓰는 경우 (v8 실제 결과)
    return {"name": name, "material": mat, "other_parts": other,
            "sure": bool(sure)}


# ------------------------------------------------------------------ 미리 알아보기 (prefetch)
# CPU에서는 gemma3가 사진 한 장에 30초 넘게 걸린다. 그래서 demo.py는 물건을 들고 1초쯤 가만히 있으면
# 질문하기 전에 미리 알아보기 시작하고(prefetch), 질문이 오면 그 결과를 바로 쓴다(같은 위치의 물건일 때).
CACHE_SECONDS = 45            # 미리 알아본 결과를 쓰는 시간
_lock = threading.Lock()
_job: dict | None = None      # {"box", "yolo", "t0", "thread", "result"}
_cache: dict | None = None    # {"box", "yolo", "t", "result"}


def _iou(a, b) -> float:
    if a is None or b is None:
        return 1.0 if a is b else 0.0
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _same(entry: dict, box, yolo) -> bool:
    return _iou(entry["box"], box) >= 0.3 and (entry["yolo"] is None or yolo is None or entry["yolo"] == yolo)


def prefetch(frames: list[np.ndarray], box: tuple | None, yolo: str | None = None) -> bool:
    """뒤에서 미리 알아보기 시작. 이미 같은 물건을 알아봤거나 알아보는 중이면 아무것도 안 한다."""
    global _job
    with _lock:
        if _job is not None and _job["thread"].is_alive():
            return False
        if _cache is not None and time.time() - _cache["t"] < CACHE_SECONDS and _same(_cache, box, yolo):
            return False
        frames = [f.copy() for f in frames]
        job = {"box": box, "yolo": yolo, "t0": time.time(), "result": None}

        def run():
            global _cache
            r = _recognize_now(frames, box, None)
            job["result"] = r
            with _lock:
                if r is not None:
                    _cache = {"box": box, "yolo": yolo, "t": time.time(), "result": r}
        job["thread"] = threading.Thread(target=run, daemon=True)
        _job = job
        job["thread"].start()
        return True


def invalidate():
    """물건이 화면에서 사라졌을 때 (다른 물건으로 바꿔 들 수 있으므로) 미리 알아본 결과를 버린다."""
    global _cache
    with _lock:
        _cache = None


def prefetch_state() -> tuple[str, float, VlmResult | None]:
    """미리보기 표시용: ("running", 경과 초, None) / ("ready", 지난 초, 결과) / ("", 0, None)"""
    with _lock:
        if _job is not None and _job["thread"].is_alive():
            return "running", time.time() - _job["t0"], None
        if _cache is not None and time.time() - _cache["t"] < CACHE_SECONDS:
            return "ready", time.time() - _cache["t"], _cache["result"]
    return "", 0.0, None


def recognize(frames: list[np.ndarray], box: tuple | None = None, timeout: float | None = None,
              yolo: str | None = None, use_cache: bool = True) -> VlmResult | None:
    """물건 이름·재질. 같은 물건을 미리 알아본 결과가 있으면 바로, 알아보는 중이면 기다렸다가 쓴다."""
    if use_cache:
        with _lock:
            c, j = _cache, _job
        if c is not None and time.time() - c["t"] < CACHE_SECONDS and _same(c, box, yolo):
            return c["result"]
        if j is not None and j["thread"].is_alive() and _same(j, box, yolo):
            j["thread"].join(timeout or VLM_TIMEOUT)
            if j["result"] is not None:
                return j["result"]
    return _recognize_now(frames, box, timeout)


def _recognize_now(frames: list[np.ndarray], box: tuple | None = None, timeout: float | None = None) -> VlmResult | None:
    """프레임들에서 물건 이름·재질. 실패하면 None (호출한 쪽이 YOLO 경로로 넘어간다)."""
    if not frames:
        return None
    img, cbox = crop(pick_frame(frames), box)
    body = {"model": VLM_MODEL, "stream": False, "keep_alive": "30m", "format": SCHEMA,
            "messages": [{"role": "user", "content": PROMPT, "images": [to_b64(img)]}],
            "options": {"temperature": 0, "num_predict": 60}}
    t0 = time.perf_counter()
    try:
        out = ag._post("/api/chat", body, timeout or VLM_TIMEOUT)
        raw = out.get("message", {}).get("content", "")
    except Exception as e:
        global ENABLED
        print(f"[vlm] 실패: {e.__class__.__name__}: {str(e)[:100]}")
        if "timed out" in str(e) or isinstance(e, TimeoutError):
            ENABLED = False         # 시연 중 매번 기다리지 않게 이번 실행에서는 YOLO로 (데모를 다시 켜면 다시 시도)
            print(f"[vlm] {VLM_TIMEOUT}초 안에 답이 없어 이번 실행에서는 YOLO로 물건 이름을 정합니다.")
        return None
    d = parse(raw)
    ms = int((time.perf_counter() - t0) * 1000)
    if not d or not d["name"] or d["name"] in ("없음", "모름", "물건"):
        return VlmResult("", "모름", ms=ms, model=VLM_MODEL, raw=raw, crop_box=cbox, image=img) if d else None
    return VlmResult(d["name"], d["material"], d["other_parts"], d["sure"], ms, VLM_MODEL, raw, cbox, img)


def warmup(background: bool = True):
    """이미지 인코더까지 메모리에 올려 둔다 (첫 질문이 느리지 않게)."""
    def run():
        try:
            _recognize_now([np.full((240, 320, 3), 200, np.uint8)], timeout=300)
        except Exception:
            pass
    if background:
        threading.Thread(target=run, daemon=True).start()
    else:
        run()
