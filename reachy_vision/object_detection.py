"""객체 탐지 모델 로딩, 탐지, '들고 있는 물체' 선택, 여러 프레임 투표, 미리보기 그리기.

모두 사전학습 모델이고 새로 학습하지 않는다.
- yolov8n.pt: COCO 80종. 종류는 적지만 신뢰도가 안정적이다. 없으면 자동으로 내려받는다.
- yoloe_household.pt: YOLOE nano에 household_vocab.py의 생활용품 130종을 텍스트로 지정한 모델.
  COCO에 없는 지갑, 안경, 열쇠, 펜, 마스크 등도 찾는다. 대신 오탐이 COCO 모델보다 많다.
- "hybrid" (기본): COCO 모델이 먼저 보고, 대상을 못 찾은 프레임에서만 YOLOE 어휘 모델로 찾는다.
  COCO에 있는 물체는 COCO 모델의 안정성을 그대로 쓰고, 없는 물체만 확장 어휘로 보완한다.
"""

from __future__ import annotations

import math
import threading
from collections import Counter
from dataclasses import dataclass, asdict, field
from pathlib import Path

import cv2
import numpy as np

from household_vocab import ABSORBERS
from object_mapping import to_korean

MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL = "hybrid"
# COCO 80종 모델. v7에서 yolov8n(COCO mAP 37.3) → yolo11s(47.0)로 바꿨다. CPU에서 약 2배 느리지만
# 칫솔·숟가락처럼 가는 물체를 프레임마다 놓치던 것이 가장 큰 문제여서 정확도를 택했다. 느리면 yolo11n.pt(39.5).
COCO_MODEL = "yolo11s.pt"
EXT_MODEL = "yoloe_household.pt"   # hybrid에서 쓰는 확장 어휘 모델 (yoloe_household_s.pt로 바꾸면 더 정확, 더 느림)
FALLBACK_MODEL = COCO_MODEL        # 어휘 모델 파일이 없을 때 사용 (ultralytics가 자동 다운로드)

# 모델별 기본 신뢰도 임계값. YOLOE는 점수가 전반적으로 낮게 나와서 조금 낮춘다.
CONF_THRESHOLD_COCO = 0.4    # 칫솔·숟가락처럼 가는 물체는 점수가 낮게 나온다. 대신 2프레임 이상 같아야 답한다(vote)
CONF_THRESHOLD_YOLOE = 0.4
CONF_THRESHOLD = CONF_THRESHOLD_COCO   # (하위 호환용)
CANDIDATE_CONF = 0.2            # 이 값 이상은 후보로 받아서 화면·디버깅에 표시
MAX_OTHERS = 2                  # "옆에 ○○도 보여요"에 덧붙일 최대 개수
MIN_AREA_RATIO = 0.005          # 프레임의 0.5%보다 작은 박스는 무시 (멀리 있는 작은 오탐 방지)
MIN_AGREE = 0.5                 # 여러 프레임 중 이 비율 이상이 같은 물체여야 답한다

# 물체를 든 사용자는 항상 잡히므로 대상에서 뺀다. YOLOE 어휘의 손·얼굴·가구도 여기 포함.
EXCLUDED_CLASSES = {"person"} | set(ABSORBERS)
# 집 안에서 손에 들 가능성이 낮은 COCO 클래스. 비슷하게 생긴 다른 물건을 이 이름으로 잘못 부르는 경우가 많아서
# (예: 빗 → 테니스 라켓) 더 높은 신뢰도를 요구한다. 못 넘으면 "정확하게 인식하지 못했어요"가 틀린 이름보다 낫다.
UNLIKELY_HANDHELD = {
    "tennis racket", "baseball bat", "baseball glove", "skis", "snowboard", "surfboard", "skateboard",
    "kite", "frisbee", "tie", "fire hydrant", "stop sign", "parking meter", "traffic light",
    "airplane", "train", "bus", "truck", "boat", "car", "motorcycle", "bicycle",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "toilet", "hot dog", "pizza",
}
UNLIKELY_CONF = 0.7
# COCO 모델에서 방 배경에 자주 잡히는 큰 물체. 박스가 커서 손에 든 물체보다 점수가 높아지는 것을 막는다.
BACKGROUND_CLASSES = {
    "chair", "couch", "bed", "dining table", "tv", "potted plant", "refrigerator",
    "oven", "sink", "toilet", "bench", "microwave",
}


@dataclass
class Detection:
    name_en: str
    name_ko: str
    conf: float
    box: tuple[int, int, int, int]   # x1, y1, x2, y2 (픽셀)
    area_ratio: float                # 박스 면적 / 프레임 면적
    source: str = ""                 # 어느 모델이 찾았는지 (hybrid에서 "coco" / "ext")

    @property
    def score(self) -> float:
        """대상 선택 점수 = 신뢰도 × 박스 면적 비율"""
        return self.conf * self.area_ratio

    def to_dict(self) -> dict:
        d = asdict(self)
        d["conf"] = round(self.conf, 3)
        d["area_ratio"] = round(self.area_ratio, 4)
        d["score"] = round(self.score, 4)
        return d


@dataclass
class Selection:
    target: Detection | None
    others: list[Detection]
    candidates: list[Detection]      # 임계값 미만 포함, 제외 클래스 제외한 전체 후보


@dataclass
class Vote:
    """여러 프레임 투표 결과."""
    target: Detection | None         # 가장 많이 뽑힌 물체 (conf는 그 물체가 뽑힌 프레임들의 평균)
    others: list[Detection]
    best_index: int                  # 미리보기에 보여 줄 프레임 번호
    counts: dict[str, int] = field(default_factory=dict)   # {"cup": 4, "(없음)": 2}
    frames: int = 0


def resolve_model_path(model: str) -> str:
    """'yolov8n.pt'처럼 이름만 주면 models/ 아래 경로로 바꾼다. 없으면 ultralytics가 그 경로로 내려받는다."""
    p = Path(model)
    if p.is_absolute() or p.parent != Path("."):
        return str(p)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODEL_DIR / p.name)


def default_conf(model_path: str) -> float:
    return CONF_THRESHOLD_YOLOE if "yoloe" in Path(model_path).name.lower() else CONF_THRESHOLD_COCO


class ObjectDetector:
    def __init__(self, model: str = DEFAULT_MODEL, conf_threshold: float | None = None,
                 imgsz: int = 640, exclude_background: bool = True, device: str | None = None):
        from ultralytics import YOLO   # 무거운 import는 여기서

        path = resolve_model_path(model)
        # 직접 만든 어휘 모델은 인터넷에서 받을 수 없으므로, 없으면 COCO 모델로 대신한다.
        if not Path(path).exists() and "household" in Path(path).name:
            print(f"[detector] {path} 가 없어 {FALLBACK_MODEL}(COCO)로 대신합니다. "
                  f"models 폴더에 yoloe_household.pt를 넣으면 확장 어휘를 씁니다.")
            path = resolve_model_path(FALLBACK_MODEL)
        self.model_path = path
        self.model = YOLO(self.model_path)
        self.conf_threshold = conf_threshold if conf_threshold is not None else default_conf(path)
        self.imgsz = imgsz
        self.device = device
        self.excluded = set(EXCLUDED_CLASSES)
        if exclude_background:
            self.excluded |= BACKGROUND_CLASSES
        # 미리보기 루프와 질문 처리 스레드가 같은 모델을 동시에 부르지 않도록 잠근다.
        self._lock = threading.Lock()
        self.warmup()

    @property
    def name(self) -> str:
        return Path(self.model_path).name

    @property
    def num_object_classes(self) -> int:
        """대상이 될 수 있는 클래스 수 (person·손·가구 등 제외)."""
        return sum(1 for n in self.model.names.values() if n not in self.excluded)

    def warmup(self) -> None:
        """첫 추론이 느리므로 시작할 때 빈 이미지로 한 번 돌려 둔다."""
        self.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """CANDIDATE_CONF 이상인 모든 탐지 결과(person 포함)를 반환."""
        h, w = frame.shape[:2]
        kwargs = dict(conf=CANDIDATE_CONF, imgsz=self.imgsz, verbose=False)
        if self.device:
            kwargs["device"] = self.device
        with self._lock:
            result = self.model.predict(frame, **kwargs)[0]
        dets = []
        names = result.names
        for xyxy, conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                   result.boxes.conf.cpu().numpy(),
                                   result.boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = (int(v) for v in xyxy)
            name = names[int(cls)]
            area = max(0, x2 - x1) * max(0, y2 - y1) / float(w * h)
            dets.append(Detection(name, to_korean(name), float(conf), (x1, y1, x2, y2), area))
        return dets

    def select(self, detections: list[Detection]) -> Selection:
        return select_target(detections, self.conf_threshold, self.excluded)


class HybridDetector:
    """COCO 모델 우선, 대상을 못 찾으면 확장 어휘 모델. ObjectDetector와 같은 방식으로 쓴다."""

    def __init__(self, conf_threshold: float | None = None, exclude_background: bool = True,
                 ext_model: str = EXT_MODEL):
        self.coco = ObjectDetector(COCO_MODEL, conf_threshold, exclude_background=exclude_background)
        self.ext = None
        if Path(resolve_model_path(ext_model)).exists():
            self.ext = ObjectDetector(ext_model, exclude_background=exclude_background)
        else:
            print(f"[detector] {ext_model} 가 없어 COCO 모델만 씁니다.")
        self.model_path = "hybrid"

    @property
    def name(self) -> str:
        return f"hybrid({self.coco.name} + {self.ext.name})" if self.ext else self.coco.name

    @property
    def conf_threshold(self):
        return {"coco": self.coco.conf_threshold, "ext": self.ext.conf_threshold if self.ext else None}

    @property
    def num_object_classes(self) -> int:
        names = {to_korean(n) for n in self.coco.model.names.values() if n not in self.coco.excluded}
        if self.ext:
            names |= {to_korean(n) for n in self.ext.model.names.values() if n not in self.ext.excluded}
        return len(names)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        dets = self.coco.detect(frame)
        for d in dets:
            d.source = "coco"
        if self.ext is not None and self.coco.select(dets).target is None:
            ext = self.ext.detect(frame)
            for d in ext:
                d.source = "ext"
            dets += ext
        return dets

    def select(self, detections: list[Detection]) -> Selection:
        coco = [d for d in detections if d.source != "ext"]
        sel = self.coco.select(coco)
        if sel.target is not None or self.ext is None:
            return sel
        return self.ext.select([d for d in detections if d.source == "ext"])


def create_detector(model: str = DEFAULT_MODEL, conf_threshold: float | None = None,
                    exclude_background: bool = True):
    """model: "hybrid"(기본), "yolov8n.pt", "yoloe_household.pt" 등."""
    if model == "hybrid":
        return HybridDetector(conf_threshold, exclude_background)
    return ObjectDetector(model, conf_threshold, exclude_background=exclude_background)


def select_target(detections: list[Detection], conf_threshold: float = CONF_THRESHOLD,
                  excluded: set[str] = EXCLUDED_CLASSES, max_others: int = MAX_OTHERS,
                  min_area: float = MIN_AREA_RATIO) -> Selection:
    """대상 선택 규칙 (프레임 1장).

    1) 제외 클래스(person, 손, 배경 가구)를 뺀다.
    2) 신뢰도 임계값 이상, 최소 면적 이상만 남긴다. 손에 들 가능성이 낮은 클래스(테니스 라켓 등)는 0.7 이상.
    3) (신뢰도 × 박스 면적)이 가장 큰 것을 '들고 있는 물체'로 본다.
    4) 나머지 중 대상과 다른 종류를 점수 순으로 최대 max_others개 덧붙인다.
    """
    candidates = sorted((d for d in detections if d.name_en not in excluded),
                        key=lambda d: d.score, reverse=True)
    passed = [d for d in candidates if d.area_ratio >= min_area and
              d.conf >= (max(conf_threshold, UNLIKELY_CONF) if d.name_en in UNLIKELY_HANDHELD else conf_threshold)]
    if not passed:
        return Selection(None, [], candidates)
    target = passed[0]
    others, seen = [], {target.name_ko}
    for d in passed[1:]:
        if d.name_ko in seen:        # 같은 종류는 한 번만 ("컵도 보여요" 중복 방지)
            continue
        others.append(d)
        seen.add(d.name_ko)
        if len(others) >= max_others:
            break
    return Selection(target, others, candidates)


COCO_MIN_FRAMES = 2     # COCO 모델이 이만큼의 프레임에서 같은 물체를 찾으면 그 이름을 우선한다
EXT_VOTE_WEIGHT = 0.5   # 확장 어휘(YOLOE) 탐지 한 표의 무게. 이름이 자주 틀려서 COCO의 절반으로 센다


def vote(selections: list[Selection], min_agree: float = MIN_AGREE) -> Vote:
    """여러 프레임의 선택 결과로 투표한다.

    1) COCO 모델이 COCO_MIN_FRAMES 이상 같은 물체를 찾았으면 그 물체 (확장 어휘가 다른 프레임에서
       다른 이름을 말해도 COCO를 따른다. 예: 칫솔 2표 + 확장 어휘 '헤어브러시' 3표 → 칫솔)
    2) 아니면 신뢰도 합(확장 어휘는 절반)이 가장 큰 물체가 전체 프레임의 min_agree 이상일 때
    한두 프레임에만 잠깐 나온 오탐이나, 물체를 움직이는 순간의 흔들림을 걸러 낸다.
    """
    n = len(selections)
    counts = Counter(s.target.name_en if s.target else "(없음)" for s in selections)
    found = [name for name in counts if name != "(없음)"]
    if n == 0 or not found:
        return Vote(None, [], 0, dict(counts), n)

    def frames_of(name, source=None):
        return [i for i, s in enumerate(selections)
                if s.target and s.target.name_en == name and (source is None or (s.target.source == "ext") == (source == "ext"))]

    def score(name):
        return sum(selections[i].target.conf * (EXT_VOTE_WEIGHT if selections[i].target.source == "ext" else 1.0)
                   for i in frames_of(name))

    coco = [nm for nm in found if len(frames_of(nm, "coco")) >= min(COCO_MIN_FRAMES, n)]
    if coco:
        name = max(coco, key=lambda nm: sum(selections[i].target.conf for i in frames_of(nm, "coco")))
        idx = frames_of(name, "coco")
    else:
        name = max(found, key=score)
        idx = frames_of(name)
        if len(idx) < math.ceil(min_agree * n):
            best_index = max(idx, key=lambda i: selections[i].target.conf)
            return Vote(None, [], best_index, dict(counts), n)
    best_index = max(idx, key=lambda i: selections[i].target.conf)
    best = selections[best_index]
    t = best.target
    mean_conf = sum(selections[i].target.conf for i in idx) / len(idx)
    target = Detection(t.name_en, t.name_ko, mean_conf, t.box, t.area_ratio, t.source)
    return Vote(target, best.others, best_index, dict(counts), n)


# ---------------------------------------------------------------- 미리보기 그리기

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf",          # 맑은 고딕 (Windows 기본)
    "C:/Windows/Fonts/malgunbd.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
_font_cache: dict[int, object] = {}


def _get_font(size: int):
    if size in _font_cache:
        return _font_cache[size]
    font = None
    try:
        from PIL import ImageFont
        for path in _FONT_CANDIDATES:
            if Path(path).exists():
                font = ImageFont.truetype(path, size)
                break
    except ImportError:
        pass
    _font_cache[size] = font
    return font


def put_texts(frame: np.ndarray, items: list[tuple[str, tuple[int, int], tuple[int, int, int], int]]) -> np.ndarray:
    """한글 텍스트 여러 개를 한 번에 그린다. items: (text, (x, y), BGR색, 글자크기).
    한글 폰트를 못 찾으면 OpenCV 기본 글꼴로 그린다(한글은 ?로 보임)."""
    font = _get_font(20)
    if font is None:
        for text, (x, y), color, size in items:
            cv2.putText(frame, text, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 30, color, 2)
        return frame
    from PIL import Image, ImageDraw
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    for text, (x, y), color, size in items:
        f = _get_font(size)
        b, g, r = color
        l, t, rr, bb = draw.textbbox((x, y), text, font=f)
        draw.rectangle((l - 3, t - 3, rr + 3, bb + 3), fill=(0, 0, 0))
        draw.text((x, y), text, font=f, fill=(r, g, b))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


GREEN, YELLOW, GRAY, RED, WHITE = (0, 220, 0), (0, 220, 255), (160, 160, 160), (0, 0, 255), (255, 255, 255)


def draw_detections(frame: np.ndarray, detections: list[Detection], selection: Selection | None = None,
                    header: str | None = None, footer: str | None = None) -> np.ndarray:
    """탐지 박스 + 한국어 이름 + 신뢰도를 그린 새 이미지를 반환.

    초록 = 선택된 대상, 노랑 = 함께 보이는 물체, 회색 = 제외되었거나 신뢰도 미달.
    """
    out = frame.copy()
    target = selection.target if selection else None
    others = selection.others if selection else []
    texts = []
    def same(a, b):
        return b is not None and a.name_en == b.name_en and a.box == b.box

    for d in detections:
        if same(d, target):
            color, thick = GREEN, 3
        elif any(same(d, o) for o in others):
            color, thick = YELLOW, 2
        else:
            color, thick = GRAY, 1
        x1, y1, x2, y2 = d.box
        if color == GRAY and (d.name_en in EXCLUDED_CLASSES or d.conf < 0.5):
            continue   # 사람·손과 신뢰도 낮은 박스는 그리지 않는다 (대상 이름이 가려지지 않게)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = f"{d.name_ko} {d.conf:.2f}"
        if same(d, target):
            label = "[대상] " + label
        texts.append((label, (x1 + 2, max(34, y1 - 26)), color, 22 if same(d, target) else 18))   # 위쪽 상태줄과 겹치지 않게
    if header:
        texts.append((header, (8, 8), WHITE, 18))
    if footer:
        texts.append((footer, (8, out.shape[0] - 36), WHITE, 22))
    return put_texts(out, texts)


def window_closed(name: str) -> bool:
    """미리보기 창을 X로 닫았는지. 닫았는데 imshow를 계속 부르면 창이 다시 열리므로 루프를 끝낼 때 쓴다."""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def save_image(path, img) -> bool:
    """한글 경로에도 저장되는 imwrite (Windows OpenCV는 경로에 한글이 있으면 조용히 실패한다)."""
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img)
    if ok:
        buf.tofile(str(path))
    return ok


def load_image(path):
    """한글 경로에서도 읽히는 imread. 실패하면 None."""
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None
