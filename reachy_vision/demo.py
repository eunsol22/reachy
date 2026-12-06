"""Reachy Mini 시각 인식과 분리배출 시연."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Thread
from time import monotonic, perf_counter, sleep

import cv2
import numpy as np

from camera import Camera
from demo_service import answer, focus_box, route, warmup
from object_detection import load_image, put_texts, window_closed
from speech_output import WindowsSpeech

WINDOW = "Reachy Mini"
QUESTION_VISION = "이거 뭐야?"
QUESTION_RECYCLE = "이거 어떻게 버려?"
FRAME_SPACING = 0.12
MAX_FRAME_AGE = 0.55


class RecentFrames:
    def __init__(self):
        self.frames = deque(maxlen=3)
        self.latest = None

    def push(self, frame, now):
        self.latest = (now, frame)
        if not self.frames or now - self.frames[-1][0] >= FRAME_SPACING:
            self.frames.append(self.latest)

    def snapshot(self, now):
        if self.latest is None or now - self.latest[0] >= MAX_FRAME_AGE:
            return []
        latest_time, latest = self.latest
        previous = [
            frame for timestamp, frame in self.frames
            if now - timestamp < MAX_FRAME_AGE and latest_time - timestamp >= FRAME_SPACING
        ]
        return [*previous[-2:], latest] if previous else []

    def clear(self):
        self.frames.clear()
        self.latest = None


def read_console(questions):
    while True:
        try:
            text = input().strip()
        except (EOFError, OSError):
            break
        questions.put(text or QUESTION_VISION)
        if text.casefold() in {"q", "exit", "종료"}:
            break


def run_turn(text, frames, speaker, mini, *, emit_json=False):
    started = perf_counter()
    result = answer(text, frames)
    if not emit_json and result["speech"]:
        elapsed_ms = (perf_counter() - started) * 1000
        print(f"\n[사용자] {text}\n[리치] {result['speech']} ({elapsed_ms:.0f} ms)", flush=True)
        g = result["data"].get("registered")
        if g:
            print(f"   등록 물건: {g['name']} {g['prob']:.2f} (2위 {g['second']}, 유사도 {g['sim']:.2f}) "
                  + ("→ 인정" if g["accepted"] else f"→ 아님 ({g['reason']}) → 일반 인식") + f"  ({g['ms']} ms)", flush=True)
    elif not emit_json:
        print("물건 이름이나 분리배출 방법을 물어보세요.", flush=True)

    movement = None
    if mini is not None and result["motion"]:
        from motions_stub import play_motion

        def move():
            play_motion(mini, result["motion"])
            if result["motion"] != "nod":
                play_motion(mini, "look_front")

        movement = Thread(target=move, daemon=True)
        movement.start()
    try:
        if speaker is not None:
            speaker.speak(result["speech"])
    except RuntimeError as error:
        print(f"[음성] {error}", file=sys.stderr, flush=True)
        result["data"]["speech_error"] = str(error)
    finally:
        if movement is not None:
            movement.join()
    if emit_json:
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def preview(frame, result, busy):
    view = frame.copy() if frame is not None else np.full((480, 640, 3), 30, dtype=np.uint8)
    x1, y1, x2, y2 = focus_box(view.shape)
    cv2.rectangle(view, (x1, y1), (x2, y2), (150, 225, 120), 2)
    title = "가운데에 물건 하나만 보여 주세요  |  Space 인식  R 분리배출"
    message = "카메라를 연결해 주세요." if frame is None else ""
    if busy:
        message = "답변하는 중이에요."
    elif result and result["speech"]:
        message = result["speech"].split(". ", 1)[0].rstrip(".") + "."
    texts = [(title, (10, 10), (255, 255, 255), 17)]
    if message:
        texts.append((message, (10, view.shape[0] - 32), (255, 255, 255), 19))
    return put_texts(view, texts)


def live(args, stack, speaker, mini):
    print("인식 모델을 준비하고 있어요.", flush=True)
    try:
        warmup()
    except (OSError, RuntimeError, ImportError) as error:
        print(f"[인식 모델] {error}", flush=True)
    camera = Camera(args.index)
    stack.callback(camera.close)
    camera.open()
    from demo_service import registered_names
    names = registered_names()
    print(f"등록 물건: {', '.join(names)} ({len(names)}개)" if names else
          "등록 물건 없음 → python tools\\register_items.py 가위 칫솔 ... 로 시연 물건을 등록하세요", flush=True)
    print("준비됐어요. 공통 분리배출 안내가 켜져 있어요. Space 인식, R 분리배출, Q 종료.", flush=True)
    frames = RecentFrames()
    questions = SimpleQueue()
    Thread(target=read_console, args=(questions,), daemon=True).start()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    pending = None
    latest_result = None
    last_render = 0.0
    next_open = monotonic() + 2
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            while True:
                frame = camera.read()
                now = monotonic()
                if frame is not None:
                    frames.push(frame, now)
                else:
                    frames.clear()
                    if now >= next_open:
                        camera.open()
                        next_open = monotonic() + 2
                if pending is not None and pending.done():
                    latest_result = pending.result()
                    pending = None
                if pending is None:
                    try:
                        text = questions.get_nowait()
                    except Empty:
                        text = None
                    if text is not None:
                        if text.casefold() in {"q", "exit", "종료"}:
                            break
                        pending = worker.submit(run_turn, text, frames.snapshot(monotonic()), speaker, mini)
                if now - last_render >= 1 / 20:
                    cv2.imshow(WINDOW, preview(frame, latest_result, pending is not None))
                    last_render = now
                key = cv2.waitKey(1) & 0xFF
                if key in {ord("q"), ord("Q"), 27} or window_closed(WINDOW):
                    break
                if pending is None and key in {ord(" "), ord("r"), ord("R")}:
                    questions.put(QUESTION_VISION if key == ord(" ") else QUESTION_RECYCLE)
                if frame is None:
                    sleep(0.05)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, help="PC 웹캠 번호")
    parser.add_argument("--no-robot", action="store_true", help="MuJoCo 연결 없이 실행")
    parser.add_argument("--mute", action="store_true", help="콘솔 출력만")
    parser.add_argument("--ask", help="미리보기 창 없이 질문 한 번 실행")
    parser.add_argument("--image", type=Path, action="append", help="답변에 쓸 이미지 (최대 3장, 오래된 순)")
    parser.add_argument("--wave", type=Path, help="--ask 음성을 PC 스피커 대신 지정 WAV로 생성")
    parser.add_argument("--json", action="store_true", help="--ask 결과를 JSON으로 출력")
    args = parser.parse_args()
    if args.ask is None and (args.image or args.wave or args.json):
        parser.error("--image, --wave, --json은 --ask와 함께 사용하세요.")
    if args.image and len(args.image) > 3:
        parser.error("--image는 최대 3장까지 지정할 수 있어요.")
    if args.wave and args.mute:
        parser.error("--wave와 --mute 중 하나만 선택하세요.")
    frames = [load_image(image) for image in args.image or []]
    if any(frame is None for frame in frames):
        parser.error("이미지 파일을 열 수 없어요. 경로를 확인해 주세요.")

    with ExitStack() as stack:
        mini = None
        if not args.no_robot:
            try:
                from motions_stub import connect_for_standalone_test

                mini = stack.enter_context(connect_for_standalone_test())
            except Exception as error:
                print(f"[리치 연결] {error}. PC에서 계속할게요.", file=sys.stderr, flush=True)
        speaker = None
        if not args.mute:
            try:
                speaker = WindowsSpeech(args.wave)
                stack.callback(speaker.close)
            except (OSError, RuntimeError) as error:
                if args.wave:
                    parser.exit(1, f"[음성] {error}\n")
                print(f"[음성] {error}. Windows 설정에서 한국어 음성을 확인해 주세요.",
                      file=sys.stderr, flush=True)
        if args.ask is not None:
            if frames:
                warmup()
            result = run_turn(args.ask, frames, speaker, mini, emit_json=args.json)
            return int(args.wave is not None and ("speech_error" in result["data"] or not result["speech"]))
        try:
            live(args, stack, speaker, mini)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
