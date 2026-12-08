import sys
import time
import cv2

from pathlib import Path
from threading import Thread, Lock
from concurrent.futures import ThreadPoolExecutor

VISION_DIR = (
    Path(__file__).resolve().parent / "reachy_vision"
)

if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from camera import Camera
from demo_service import route, answer, warmup

from demo import (
    RecentFrames,
    preview,
    QUESTION_VISION,
    QUESTION_RECYCLE
)

from object_detection import window_closed


class VisionService:

    def __init__(self, camera_index=0):

        self.camera = Camera(camera_index)

        self.running = False
        self.thread = None

        self.frames = RecentFrames()

        self.frame_lock = Lock()
        self.inference_lock = Lock()

        self.latest_result = None
        self.busy = False

        self.window_name = "Reachy Vision"

    def start(self):

        if self.running:
            return True

        if not self.camera.open():
            print("웹캠 연결 실패")
            return False

        self.running = True

        self.thread = Thread(
            target=self.run_preview,
            daemon=True
        )

        self.thread.start()

        print("웹캠 연결 성공!")
        print("Space: 물체 인식")
        print("R: 분리배출 안내")
        print("Q: 웹캠 종료")

        return True

    def run_preview(self):

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_NORMAL
        )

        pending = None

        try:

            with ThreadPoolExecutor(max_workers=1) as worker:

                while self.running:

                    frame = self.camera.read()

                    if frame is not None:

                        with self.frame_lock:

                            self.frames.push(
                                frame,
                                time.monotonic()
                            )

                    else:

                        with self.frame_lock:
                            self.frames.clear()

                    # 키보드 인식 결과 확인
                    if pending is not None and pending.done():

                        try:

                            result = pending.result()

                            if result:
                                print("\n리치:", result["speech"])
                                print("상세 정보:", result["data"])

                        except Exception as e:

                            print("비전 실행 오류:", e)

                        pending = None

                    # 기존 은솔님 미리보기 함수 사용
                    view = preview(
                        frame,
                        self.latest_result,
                        self.busy
                    )

                    cv2.imshow(
                        self.window_name,
                        view
                    )

                    key = cv2.waitKey(1) & 0xFF

                    # 종료
                    if (
                        key in {ord("q"), ord("Q"), 27}
                        or window_closed(self.window_name)
                    ):

                        self.running = False
                        break

                    # 키보드로 인식 실행
                    if pending is None and not self.busy:

                        # Space : 물체 인식
                        if key == ord(" "):

                            pending = worker.submit(
                                self.respond,
                                QUESTION_VISION
                            )

                        # R : 분리배출 안내
                        elif key in {ord("r"), ord("R")}:

                            pending = worker.submit(
                                self.respond,
                                QUESTION_RECYCLE
                            )

                    time.sleep(0.03)

        finally:

            self.running = False

            self.camera.close()

            cv2.destroyAllWindows()

    def warmup(self):

        print("비전 모델 초기화 중...")

        with self.inference_lock:
            warmup()

        print("비전 모델 초기화 완료!")

    def classify(self, text):

        return route(text)

    def get_frames(self):

        if not self.running:
            return []

        with self.frame_lock:

            return [
                frame.copy()
                for frame in self.frames.snapshot(
                    time.monotonic()
                )
            ]

    def respond(self, text):

        intent = self.classify(text)

        if intent == "other":
            return None

        # 키보드와 음성에서 동시에
        # 모델을 실행하지 않도록 제한
        with self.inference_lock:

            self.busy = True

            try:

                # 물건 이름으로 분리배출 질문
                if intent == "recycle":

                    result = answer(
                        text,
                        frames=[]
                    )

                    if result["data"]["status"] == "text_ok":

                        self.latest_result = result

                        return result

                # 최근 웹캠 프레임 가져오기
                frames = self.get_frames()

                result = answer(
                    text,
                    frames=frames,
                    intent=intent
                )

                # 화면에 인식 결과 표시
                self.latest_result = result

                return result

            finally:

                self.busy = False

    def close(self):

        self.running = False

        if self.thread is not None:
            self.thread.join()

        self.camera.close()

        print("웹캠 연결 종료")