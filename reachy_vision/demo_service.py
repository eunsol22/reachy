"""Fast, local vision and common disposal guidance for the demo and team app."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from camera import DARK_THRESHOLD, brightness
from container_head import get_container_head
from object_mapping import COCO_KO, ieyo
from suji_guide import guide_for, is_recycling_question, question_subject, registered_guide
import item_classifier


WEIGHTS = Path(__file__).resolve().parent / "models" / "yolo11s.pt"
HOUSEHOLD_WEIGHTS = WEIGHTS.with_name("yoloe_household_s.pt")
BOTTLE_WEIGHTS = WEIGHTS.with_name("yolo11s-cls.pt")
IMAGE_SIZE = 512
FOCUS_SIZE = 0.90
THRESHOLDS = {
    "scissors": 0.55, "umbrella": 0.54, "bottle": 0.53, "cup": 0.55,
    "book": 0.56, "hair drier": 0.54, "cell phone": 0.56, "toothbrush": 0.52,
    "laptop": 0.58, "keyboard": 0.57, "mouse": 0.56, "remote": 0.56,
    "backpack": 0.61, "bowl": 0.57, "spoon": 0.60, "fork": 0.60, "wine glass": 0.59,
}
HOUSEHOLD_ALIASES = {
    "plastic water bottle": "water bottle", "clear plastic bottle": "water bottle",
    "plastic bottle": "bottle", "glass bottle": "bottle", "beer bottle": "bottle",
    "wine bottle": "bottle", "soju bottle": "bottle", "glass jar": "bottle",
    "aluminum can": "can", "soda can": "can", "tin can": "can",
    "milk carton": "carton", "juice box": "carton", "cardboard box": "box",
    "paper cup": "cup", "plastic cup": "cup", "drinking glass": "cup",
    "hair dryer": "hair drier", "notebook": "book",
}
HOUSEHOLD_THRESHOLDS = {
    "scissors": 0.56, "umbrella": 0.52, "water bottle": 0.56, "bottle": 0.57,
    "can": 0.61, "cup": 0.55, "mug": 0.55, "tumbler": 0.56,
    "carton": 0.59, "box": 0.57, "hair drier": 0.55, "book": 0.58,
}
OBJECT_NAMES = {
    **COCO_KO, "water bottle": "페트병", "can": "캔", "carton": "종이팩",
    "box": "상자", "mug": "머그컵", "tumbler": "텀블러",
    "plastic bottle": "플라스틱병", "glass bottle": "유리병",
}
REFINEMENTS = {
    "bottle": {"water bottle", "tumbler", "can", "carton"},
    "cup": {"mug", "tumbler", "can"},
    "toothbrush": {"water bottle", "bottle"},
}
CONTAINERS = {"water bottle", "bottle", "can", "carton", "mug", "tumbler"}
CONTAINER_HINTS = CONTAINERS | {"cup", "toothbrush", "vase"}
BACKGROUND = {"person", "hand", "face", "chair", "dining table", "table", "desk", "couch", "sofa"}
UNKNOWN = "잘 모르겠어요. 물건 하나가 화면 가운데에 전부 보이게 다시 보여 주세요."
UNKNOWN_DISPOSAL = "어떤 물건인지 잘 모르겠어요. 물건 전체를 다시 보여 주시거나 이름을 알려 주세요."
DARK = "화면이 어두워요. 조금 더 밝은 곳에서 보여 주세요."
NO_CAMERA = "카메라 화면이 안 보여요. 연결을 확인해 주세요."
UNSUPPORTED = "그 물건은 이름만으로 배출 방법을 확인하기 어려워요. 주된 재질이나 제품의 분리배출 표시를 알려 주세요."


def focus_box(shape):
    height, width = shape[:2]
    size = int(min(height, width) * FOCUS_SIZE)
    x, y = (width - size) // 2, (height - size) // 2
    return x, y, x + size, y + size


def route(text: str) -> str:
    text = text or ""
    if is_recycling_question(text):
        return "recycle"
    if re.search(r"뭐\s*(?:야|예요|에요|지|죠|니|냐|인가|같아)|뭘까|무엇|뭔\s*(?:지|가|데)|"
                 r"어떤\s*물건|물건\s*이름|이름이?\s*뭐|인식해\s*줘", text):
        return "vision"
    return "other"


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return (x2 - x1) * (y2 - y1)


class Detector:
    def __init__(self, weights=WEIGHTS, *, task="detect", aliases=None):
        if not weights.is_file():
            raise FileNotFoundError(f"인식 모델 파일을 찾을 수 없습니다. {weights}")
        import torch
        from ultralytics import YOLO

        # Small CPU batches are slower if PyTorch spawns one thread per logical core.
        self.model = YOLO(str(weights), task=task)
        self.aliases = aliases or {}
        self.thread_count = min(4, torch.get_num_threads())
        self.lock = Lock()

    def predict(self, images, size=IMAGE_SIZE):
        import torch

        with self.lock, torch.inference_mode():
            # The setting is local to this vision project's process during prediction.
            previous_threads = torch.get_num_threads()
            try:
                if previous_threads != self.thread_count:
                    torch.set_num_threads(self.thread_count)
                return self.model.predict(
                    images, imgsz=size, device="cpu", conf=0.24, iou=0.55,
                    max_det=28, verbose=False,
                )
            finally:
                if previous_threads != self.thread_count:
                    torch.set_num_threads(previous_threads)

    def __call__(self, images):
        batch = []
        for output in self.predict(images):
            detections = []
            for box, score, index in zip(output.boxes.xyxyn, output.boxes.conf, output.boxes.cls):
                name = output.names[int(index)]
                detections.append(Detection(self.aliases.get(name, name), float(score), tuple(map(float, box))))
            batch.append(detections)
        return batch


@lru_cache(maxsize=1)
def get_detector():
    return Detector()


@lru_cache(maxsize=1)
def get_household_detector():
    if HOUSEHOLD_WEIGHTS.is_file():
        return Detector(HOUSEHOLD_WEIGHTS, task="segment", aliases=HOUSEHOLD_ALIASES)
    return None


@lru_cache(maxsize=1)
def get_bottle_classifier():
    if BOTTLE_WEIGHTS.is_file():
        return Detector(BOTTLE_WEIGHTS, task="classify")
    return None


def warmup():
    frame = np.full((480, 640, 3), 114, dtype=np.uint8)
    get_detector()([frame] * 3)
    household = get_household_detector()
    if household is not None:
        household([frame] * 2)
    classifier = get_bottle_classifier()
    if classifier is not None:
        classifier.predict([frame, frame], size=224)
    head = get_container_head()
    if head is not None:
        head.classify([frame, frame], [None, None])
    if item_classifier.available():
        registered_items([frame, frame])


# ---------------------------------------------------------------- 등록한 시연 물건 (tools/register_items.py)
_register_detector = None
_register_lock = Lock()


def _register_boxes(frames):
    """등록할 때와 똑같이 자른다: 등록 도구가 쓴 탐지기(vision_assistant)가 고른 물체 박스, 없으면 화면 가운데."""
    global _register_detector
    with _register_lock:
        if _register_detector is None:
            import vision_assistant
            _register_detector = vision_assistant.get_detector()
        boxes = []
        for frame in frames:
            target = _register_detector.select(_register_detector.detect(frame)).target
            boxes.append(target.box if target is not None else None)
    return boxes


def registered_items(frames):
    """등록한 물건이면 ItemResult (accepted로 인정 여부), 등록 인식기가 없으면 None."""
    if not item_classifier.available():
        return None
    images = [f for f in (frames if isinstance(frames, (list, tuple)) else [frames]) if _valid_frame(f) is not None]
    if not images or brightness(images[-1]) < DARK_THRESHOLD:
        return None
    images = images[-3:]
    return item_classifier.predict(images, _register_boxes(images))


def registered_names() -> list[str]:
    return item_classifier.registered() if item_classifier.available() else []


def _in_focus(detection: Detection) -> bool:
    x1, y1, x2, y2 = detection.box
    return (
        0.20 <= (x1 + x2) / 2 <= 0.80
        and 0.20 <= (y1 + y2) / 2 <= 0.80
        and max(x2 - x1, y2 - y1) >= 0.20
        and detection.area >= 0.015
    )


def _iou(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.box
    bx1, by1, bx2, by2 = b.box
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    return intersection / (a.area + b.area - intersection) if intersection else 0.0


def _vote(detections: list[Detection], thresholds, adjustment=0.0):
    focused = [d for d in detections if d.label not in BACKGROUND and _in_focus(d)]
    candidates = [
        d for d in focused
        if d.label in thresholds and d.score >= thresholds[d.label] + adjustment
    ]
    if not candidates:
        return None
    target = max(candidates, key=lambda d: d.score)
    for other in focused:
        if other is target:
            continue
        overlap = _iou(target, other)
        if other.label != target.label and overlap >= 0.45 and other.score >= target.score - 0.10:
            return None
        if (overlap < 0.45 and 0.55 * target.area <= other.area <= 1.8 * target.area
                and other.score >= 0.47):
            return None
    return target


def _valid_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 64):
        return None
    return frame


def _agreed(predictions, thresholds):
    single = len(predictions) == 1
    latest = _vote(predictions[-1], thresholds, 0.06 if single else 0.0)
    if latest is None or single:
        return latest
    for detections in reversed(predictions[:-1]):
        prior = _vote(detections, thresholds, -0.07)
        if prior is not None:
            return latest if prior.label == latest.label and _iou(prior, latest) >= 0.24 else None
    return None


def _rotated_container(household, images, hints, target):
    horizontal = any(
        d.label in CONTAINER_HINTS and _in_focus(d)
        and (d.box[2] - d.box[0]) * images[-1].shape[1]
        >= 1.1 * (d.box[3] - d.box[1]) * images[-1].shape[0]
        for d in hints
    )
    if not horizontal:
        return None
    rotated = [cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE) for frame in images]
    thresholds = {key: HOUSEHOLD_THRESHOLDS[key] for key in CONTAINERS}
    detail = _agreed(household(rotated), thresholds)
    if detail is None:
        return None
    x1, y1, x2, y2 = detail.box
    detail = Detection(detail.label, detail.score, (1 - y2, x1, 1 - y1, x2))
    if target is not None and _iou(detail, target) < 0.33:
        return None
    return detail


def _bottle_type(frame, detection, classifier):
    """Use ImageNet water-bottle evidence before speaking the narrower name."""
    if classifier is None:
        return Detection("bottle", detection.score, detection.box)
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = detection.box
    cx, cy = (x1 + x2) * width / 2, (y1 + y2) * height / 2
    side = max((x2 - x1) * width, (y2 - y1) * height)
    crops = []
    for factor in (1.18, 1.55):
        scale = 224 / (side * factor)
        matrix = np.float32([[scale, 0, 112 - cx * scale], [0, scale, 112 - cy * scale]])
        crops.append(cv2.warpAffine(frame, matrix, (224, 224), borderMode=cv2.BORDER_REPLICATE))
    outputs = classifier.predict(crops, size=224)
    scores = [
        float(result.probs.top1conf) if result.names[result.probs.top1] == "water_bottle" else 0.0
        for result in outputs
    ]
    if min(scores) >= 0.37 and np.mean(scores) >= 0.50:
        return Detection("water bottle", detection.score, detection.box)
    return Detection("bottle", detection.score, detection.box)


def _classify_container(images, detections, target, head):
    if target and target.label in {"water bottle", "mug", "tumbler", "can", "carton"}:
        return target
    if target is None:
        if any(obj.label == "knife" and obj.score >= 0.68 and _in_focus(obj) for obj in detections):
            return None
        proposals = [
            obj for obj in detections if obj.label not in BACKGROUND
            and _in_focus(obj) and 0.025 <= obj.area <= 0.72
        ]
        proposal = max(proposals, key=lambda obj: obj.score + (0.15 if obj.label in CONTAINER_HINTS else 0),
                       default=None)
    else:
        proposal = target
    images = images[-2:]
    boxes = []
    for image in images:
        if proposal is None:
            boxes.append(None)
        else:
            h, w = image.shape[:2]
            boxes.append(tuple(value * size for value, size in zip(proposal.box, (w, h, w, h))))
    prediction = head.classify(images, boxes)
    if prediction is None:
        return target
    label, score = prediction
    if target and target.label != label and label in {"cup", "box"} and score < 0.82:
        return target
    if label in {"plastic bottle", "glass bottle"} and score < 0.81 and (
            not target or target.label != "bottle"):
        return target
    if proposal is None and score < 0.80:
        return target
    box = proposal.box if proposal else (0.2, 0.2, 0.8, 0.8)
    return Detection(label, score, box)


def recognize(frames, detector=None, household=None):
    """Use up to three chronological samples. A stale older vote cannot win."""
    if frames is None or isinstance(frames, np.ndarray):
        frames = [frames]
    samples = [_valid_frame(frame) for frame in list(frames)[-3:]]
    if not samples or samples[-1] is None:
        return None, "no_camera"
    light = [crop is not None and brightness(crop) >= DARK_THRESHOLD for crop in samples]
    if not light[-1]:
        return None, "dark"
    usable = [crop is not None and lit and float(crop.std()) >= 7.0 for crop, lit in zip(samples, light)]
    if not usable[-1]:
        return None, "unknown"
    if len(samples) > 1 and sum(usable) < 2:
        return None, "unknown"
    images = [frame for frame, ok in zip(samples, usable) if ok]
    primary = detector if detector is not None else get_detector()
    predictions = primary(images)
    target = _agreed(predictions, THRESHOLDS)
    if target is not None and target.label not in REFINEMENTS:
        return target, "ok"
    if household is None and detector is None:
        household = get_household_detector()
    hints = predictions[-1]
    if household is not None:
        recent = images[-2:]
        household_predictions = household(recent)
        hints = [*hints, *household_predictions[-1]]
        detail = _agreed(household_predictions, HOUSEHOLD_THRESHOLDS)
        if detail is None or (target is not None and detail.label not in REFINEMENTS[target.label]):
            detail = _rotated_container(household, recent, hints, target) or detail
        if detail and (target is None or (
                detail.label in REFINEMENTS[target.label] and _iou(detail, target) >= 0.33)):
            if detail.label == "water bottle" and detector is None:
                detail = _bottle_type(images[-1], detail, get_bottle_classifier())
            target = detail
        elif target and target.label == "bottle" and detector is None:
            target = _bottle_type(images[-1], target, get_bottle_classifier())
    if detector is None:
        head = get_container_head()
        if head is not None:
            target = _classify_container(images, hints, target, head)
    return (target, "ok") if target is not None else (None, "unknown")


def answer(text: str, frames=None, *, intent=None, detector=None) -> dict:
    """Return the speech, motion and data contract consumed by the team app."""
    started = perf_counter()
    intent = intent or route(text)

    def result(speech, status, name=None, guide=None, score=None):
        data = {"status": status, "name": name, "elapsed_ms": round((perf_counter() - started) * 1000, 1)}
        if guide is not None:
            data.update(sources=list(guide.sources), conditional=guide.conditional)
        if score is not None:
            data["confidence"] = round(score, 3)
        motion = "nod" if status in {"ok", "text_ok"} else "tilt"
        return {"speech": speech, "motion": motion, "data": data}

    if intent == "other":
        return {"speech": "", "motion": None, "data": {"status": "other", "elapsed_ms": 0.0}}
    if intent == "recycle":
        subject, guide = question_subject(text)
        named = _named_registered(text)
        if named:                                # "머그컵 어떻게 버려?" → 등록할 때 정한 재질로
            g = registered_guide(named, item_classifier.material_of(named), item_classifier.guide_of(named))
            if g is not None:
                return result(g.speech, "text_ok", named, g)
        if subject == "named":
            return result(guide.speech, "text_ok", guide.name, guide)
        if subject == "unsupported":
            return result(UNSUPPORTED, "unsupported")
    registered = None
    if detector is None:
        try:
            registered = registered_items(frames)
        except (OSError, RuntimeError, ImportError, ValueError) as error:
            registered = None
            print(f"[등록 물건] {error}", flush=True)
    if registered is not None and registered.accepted:
        if intent == "vision":
            outcome = result(ieyo(registered.name) + ".", "ok", registered.name, score=registered.prob)
        else:
            g = registered_guide(registered.name, registered.material, item_classifier.guide_of(registered.name))
            speech = g.speech if g else ieyo(registered.name) + ". " + UNSUPPORTED
            outcome = result(speech, "ok" if g else "unsupported", registered.name, g, registered.prob)
        outcome["data"].update(source="registered", registered=registered.to_dict())
        return outcome
    try:
        detection, status = recognize(frames, detector)
    except (OSError, RuntimeError, ImportError) as error:
        outcome = result("물건 인식기를 불러오지 못했어요. 모델 연결을 확인해 주세요.", "model_error")
        outcome["data"]["error"] = str(error)
        return outcome
    extra = {"registered": registered.to_dict()} if registered is not None else {}
    if status != "ok":
        speech = {"dark": DARK, "no_camera": NO_CAMERA}.get(
            status, UNKNOWN if intent == "vision" else UNKNOWN_DISPOSAL)
        out = result(speech, status)
    else:
        name = OBJECT_NAMES[detection.label]
        guide = None if intent == "vision" else guide_for(name)
        if intent == "vision":
            out = result(ieyo(name) + ".", "ok", name, score=detection.score)
        elif guide is None:
            out = result(ieyo(name) + ". " + UNSUPPORTED, "unsupported", name, score=detection.score)
        else:
            out = result(guide.speech, "ok", name, guide, detection.score)
    out["data"].update(extra)
    return out


def _named_registered(text: str) -> str | None:
    """질문에 등록한 물건 이름이 있으면 그 이름 (긴 이름 먼저)."""
    t = re.sub(r"\s+", "", text or "")
    for name in sorted(registered_names(), key=len, reverse=True):
        if re.sub(r"\s+", "", name) in t:
            return name
    return None
