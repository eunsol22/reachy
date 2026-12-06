"""웹캠 연결, 프레임 캡처, 밝기 검사.

카메라를 여는 코드는 이 파일에만 둔다. 시각 인식과 분리배출 안내 모두 이 모듈을 쓴다.
통합 프로그램에서는 메인 프로그램이 Camera를 한 번만 열고, 각 기능에는 frame만 넘긴다.

참고: reachy-mini SDK 1.15.1 기준으로 --sim 데몬의 mini.media.get_frame()은
PC 웹캠이 아니라 MuJoCo 가상 카메라(eye_camera) 렌더 화면을 돌려준다.
그래서 웹캠은 OpenCV로 직접 연다. 
"""

from __future__ import annotations

import platform
import time

import cv2
import numpy as np

# 평균 밝기(0~255)가 이 값보다 낮으면 "너무 어둡다"고 판단한다.
DARK_THRESHOLD = 40.0


def _backends() -> list[tuple[str, int]]:
    """운영체제별로 시도할 OpenCV 캡처 백엔드 순서."""
    if platform.system() == "Windows":
        # DSHOW가 열리는 속도가 빠르고 안정적이다. 안 되면 MSMF, 그다음 기본값.
        return [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]
    return [("ANY", cv2.CAP_ANY)]


class Camera:
    """OpenCV 웹캠 래퍼.

    사용 예:
        with Camera(0) as cam:
            frame = cam.read()   # BGR (h, w, 3) 또는 None
    """

    def __init__(self, index: int = 0, width: int = 640, height: int = 480,
                 warmup_frames: int = 5):
        self.index = index
        self.width = width
        self.height = height
        self.warmup_frames = warmup_frames
        self.cap: cv2.VideoCapture | None = None
        self.backend_name: str | None = None

    def open(self) -> bool:
        """카메라를 연다. 성공하면 True."""
        self.close()
        for name, api in _backends():
            cap = cv2.VideoCapture(self.index, api)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            # 처음 몇 프레임은 노출이 맞지 않아 검게 나오는 경우가 많아서 버린다.
            ok = False
            for _ in range(self.warmup_frames):
                ok, _frame = cap.read()
                time.sleep(0.03)
            if ok:
                self.cap = cap
                self.backend_name = name
                return True
            cap.release()
        return False

    @property
    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self) -> np.ndarray | None:
        """프레임 1장을 BGR numpy 배열로 반환. 실패하면 None."""
        if not self.is_opened:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def brightness(frame: np.ndarray) -> float:
    """프레임의 평균 밝기(그레이스케일 평균, 0~255)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def is_too_dark(frame: np.ndarray, threshold: float = DARK_THRESHOLD) -> bool:
    return brightness(frame) < threshold


def _set_cv_log(level_name: str):
    """OpenCV 로그 수준 변경. 카메라 번호를 찾을 때 나오는 무서운 ERROR 메시지를 숨긴다."""
    try:
        lg = cv2.utils.logging
        prev = lg.getLogLevel()
        lg.setLogLevel(getattr(lg, level_name))
        return prev
    except Exception:
        return None


def find_cameras(max_index: int = 3) -> list[int]:
    """열리는 카메라 번호 목록. 노트북 내장 캠 + 가상 캠(OBS 등)이 있을 때 번호 찾기용.
    없는 번호를 열어 보는 과정에서 OpenCV가 오류 로그를 찍는데, 실제 오류가 아니므로 숨긴다."""
    prev = _set_cv_log("LOG_LEVEL_SILENT")
    api = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    found = []
    try:
        for i in range(max_index):
            cap = cv2.VideoCapture(i, api)
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
            cap.release()
    finally:
        if prev is not None:
            cv2.utils.logging.setLogLevel(prev)
    return found
