"""팀 통합용 시각 인식 API. v10 비교 실험은 init_legacy/handle_legacy로 실행한다."""

from __future__ import annotations

import time

import numpy as np

from camera import brightness, DARK_THRESHOLD
from demo_service import answer, route, warmup
from object_detection import create_detector, DEFAULT_MODEL, MIN_AGREE, vote
from object_mapping import ieyo, wa

PRE_MOTION = "thinking"     # 처리 전에 메인 프로그램이 실행할 동작
POST_MOTION = "look_front"  # 반응 동작 후 정면 복귀
MAX_VOTE_FRAMES = 8         # 투표에 쓰는 최대 프레임 수 (많으면 고르게 뽑는다)

MSG_NO_CAMERA = "카메라 연결을 확인해 주세요."
MSG_TOO_DARK = "화면이 너무 어두워요. 조명을 켜 주세요."
MSG_NOT_FOUND = "정확하게 인식하지 못했어요. 물체를 조금 더 가까이 보여주세요."
MSG_MODEL_ERROR = "인식 모델을 불러오지 못했어요. 잠시 후 다시 시도해 주세요."

_detector = None


def init():
    """시연 인식기를 미리 한 번 실행한다."""
    warmup()


def init_legacy(model: str = DEFAULT_MODEL, conf_threshold: float | None = None,
                exclude_background: bool = True):
    """모델을 미리 로딩한다. 호출하지 않으면 첫 handle()에서 기본값으로 로딩한다.
    model: "hybrid"(기본, COCO 우선 + 생활용품 어휘 보완), "yolov8n.pt", "yoloe_household.pt"
    conf_threshold: None이면 모델별 기본값 (hybrid에서는 COCO 쪽에만 적용)"""
    global _detector
    _detector = create_detector(model, conf_threshold, exclude_background)
    return _detector


def get_detector():
    if _detector is None:
        return init_legacy()
    return _detector


def is_vision_question(text: str) -> bool:
    return route(text) == "vision"


SURE_CONF = 0.6     # 이보다 낮으면(확장 어휘는 0.7) "○○ 같아요"로 조심스럽게 말한다


def build_speech(target_ko: str, others_ko: list[str], sure: bool = True) -> str:
    speech = (ieyo(target_ko) + ".") if sure else f"{target_ko} 같아요."
    if len(others_ko) == 1:
        speech += f" 옆에 {others_ko[0]}도 보여요."
    elif len(others_ko) >= 2:
        speech += f" 옆에 {wa(others_ko[0])} {others_ko[1]}도 보여요."
    return speech


def _result(speech: str, motion: str | None, **data) -> dict:
    return {"speech": speech, "motion": motion, "data": data}


def _valid(f) -> bool:
    return isinstance(f, np.ndarray) and f.ndim == 3 and f.shape[2] == 3


def _pick_frames(frame) -> list[np.ndarray]:
    frames = [f for f in (frame if isinstance(frame, (list, tuple)) else [frame]) if _valid(f)]
    if len(frames) > MAX_VOTE_FRAMES:   # 고르게 뽑기 (최신 프레임 포함)
        idx = np.linspace(0, len(frames) - 1, MAX_VOTE_FRAMES).round().astype(int)
        frames = [frames[i] for i in idx]
    return frames


def handle(text: str, frame) -> dict:
    """최신 프레임을 마지막에 담은 BGR 리스트 또는 BGR 사진 한 장을 받는다."""
    return answer(text, frame, intent="vision")


def handle_legacy(text: str, frame) -> dict:
    t0 = time.perf_counter()
    frames = _pick_frames(frame)
    if not frames:
        return _result(MSG_NO_CAMERA, "tilt", status="no_camera")

    lum = float(np.median([brightness(f) for f in frames]))
    if lum < DARK_THRESHOLD:
        return _result(MSG_TOO_DARK, "tilt", status="too_dark", brightness=round(lum, 1),
                       _frame=frames[-1])

    try:
        detector = get_detector()
        all_dets = [detector.detect(f) for f in frames]
    except Exception as e:  # 모델 파일 손상 등
        return _result(MSG_MODEL_ERROR, "tilt", status="model_error", error=repr(e))

    selections = [detector.select(d) for d in all_dets]
    v = vote(selections, MIN_AGREE)
    best = v.best_index
    common = dict(
        model=detector.name,
        brightness=round(lum, 1),
        conf_threshold=detector.conf_threshold,
        frames=v.frames,
        votes=v.counts,                                    # 예: {"cup": 5, "(없음)": 1}
        candidates=[d.to_dict() for d in selections[best].candidates[:5]],
        elapsed_ms=round((time.perf_counter() - t0) * 1000),
        # '_'로 시작하는 키는 미리보기 그리기용 객체 (JSON 변환 대상 아님)
        _frame=frames[best],
        _detections=all_dets[best],
        _selection=v,
    )

    # 등록한 시연 물건이면 그 이름 (tools/register_items.py로 내 웹캠 사진을 찍어 학습한 인식기)
    import item_classifier as ic
    if ic.available():
        ir = ic.predict(frames, [s.target.box if s.target else None for s in selections])
        if ir is not None:
            common["registered"] = ir.to_dict()
            if ir.accepted:
                common["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
                return _result(ieyo(ir.name) + ".", "nod", status="ok",
                               target={"name_ko": ir.name, "name_en": None, "conf": round(ir.prob, 3), "source": "registered"},
                               yolo=v.target.to_dict() if v.target else None, **common)

    # gemma3(이미지 입력)가 있으면 물건 이름은 gemma3에게 묻는다. YOLO 80종에 없는 물건(화장품 병, 머리빗 …)도
    # 알아보고, 목록에 없는 물건을 비슷한 다른 이름(휴대폰)으로 부르는 일을 막는다. YOLO는 위치(자르기)에 쓴다.
    import vlm_recognizer as vlm
    if vlm.enabled():
        box = v.target.box if v.target else (selections[best].target.box if selections[best].target else None)
        vr = vlm.recognize(frames, box)
        if vr is not None:
            common["vlm"] = vr.to_dict()
            common["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
            if not vr.name:
                return _result(MSG_NOT_FOUND, "tilt", status="not_found", **common)
            speech = (ieyo(vr.name) + ".") if vr.sure else f"{vr.name} 같아요."     # 이름만 (재질은 분리배출에서)
            return _result(speech, "nod" if vr.sure else "tilt", status="ok" if vr.sure else "uncertain",
                           target={"name_ko": vr.name, "name_en": v.target.name_en if v.target else None,
                                   "conf": 1.0 if vr.sure else 0.5, "source": "gemma3"},
                           yolo=v.target.to_dict() if v.target else None, **common)

    if v.target is None:
        return _result(MSG_NOT_FOUND, "tilt", status="not_found", **common)

    sure = v.target.conf >= (SURE_CONF + 0.1 if v.target.source == "ext" else SURE_CONF)
    speech = build_speech(v.target.name_ko, [d.name_ko for d in v.others], sure)
    return _result(speech, "nod", status="ok",
                   target=v.target.to_dict(),
                   others=[d.to_dict() for d in v.others],
                   **common)
