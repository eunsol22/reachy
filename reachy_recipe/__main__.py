"""Run the assistant or fetch its recipe CSV."""

import argparse
import os
import sys
from contextlib import ExitStack
from importlib.resources import as_file, files
from pathlib import Path

from .dialogue import EXIT, WELCOME, Conversation, Reply, command_text
from .download import DEFAULT_CSV, download_csv
from .gestures import RobotGestures
from .recipes import RecipeIndex, load_recipes


def arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reachy Mini 한국어 요리 도우미")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="식품안전나라 레시피를 CSV로 저장")
    download.add_argument("--sample", action="store_true", help="공개 샘플 5건을 저장")
    download.add_argument("--output", type=Path, help=f"CSV 경로 (기본값 {DEFAULT_CSV})")

    run = commands.add_parser("run", help="레시피 대화 실행")
    dataset = run.add_mutually_exclusive_group()
    dataset.add_argument("--csv", type=Path, help=f"레시피 CSV 경로 (기본값 {DEFAULT_CSV})")
    dataset.add_argument("--sample", action="store_true", help="동봉된 식품안전나라 공개 샘플 사용")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--robot", action="store_true", help="텍스트 입력과 Reachy Mini 동작")
    mode.add_argument("--voice", action="store_true", help="Reachy Mini 마이크, 스피커 및 동작 사용")
    run.add_argument("--host", help="Reachy Mini 데몬 IP 또는 호스트 이름")
    run.add_argument("--port", type=int, default=8000, help="Reachy Mini 데몬 포트")
    run.add_argument("--robot-name", default="reachy_mini", help="Reachy Mini 데몬에 등록한 이름")
    run.add_argument("--mic-threshold", type=float, default=0.018, help="음성 감지 RMS 임계값")
    args = parser.parse_args(argv)
    if args.command == "run" and not 0 < args.mic_threshold < 1:
        parser.error("--mic-threshold는 0과 1 사이여야 해요.")
    return args


def run(args: argparse.Namespace) -> None:
    with ExitStack() as stack:
        if args.sample:
            dataset = stack.enter_context(as_file(files("reachy_recipe").joinpath("data", "sample.csv")))
            print("식품안전나라 공개 샘플 5건을 사용합니다.")
        else:
            dataset = args.csv or DEFAULT_CSV
            if not dataset.is_file():
                raise ValueError(f"{dataset} 파일이 없어요. download로 CSV를 받거나 run --sample을 실행하세요.")
        conversation = Conversation(RecipeIndex(load_recipes(dataset)))
        gestures = voice = None

        if args.voice:
            if not os.environ.get("OPENAI_API_KEY", "").strip():
                raise ValueError("음성 모드의 OPENAI_API_KEY를 설정해 주세요.")
            try:
                from openai import OpenAI

                from .voice import RobotVoice
            except ImportError:
                raise ValueError("음성 모드에는 pip install '.[voice]'가 필요해요.") from None
            client = stack.enter_context(OpenAI(timeout=20, max_retries=1))

        if args.robot or args.voice:
            try:
                from reachy_mini import ReachyMini
            except ImportError:
                raise ValueError("로봇 모드에는 pip install '.[robot]'과 Reachy Mini SDK 환경이 필요해요.") from None
            connection = {"host": args.host, "connection_mode": "network"} if args.host else {}
            robot = stack.enter_context(ReachyMini(
                robot_name=args.robot_name, port=args.port, automatic_body_yaw=False,
                media_backend="default" if args.voice else "no_media", **connection,
            ))
            gestures = RobotGestures(robot)
            if args.voice:
                voice = RobotVoice(robot.media, client, args.mic_threshold)
                print("사용자 발화의 음성 인식 및 응답 음성 합성에 OpenAI API를 사용합니다.")

        def say(reply: Reply):
            print(f"Reachy [{reply.emotion.value}] {reply.text}", flush=True)

            def move():
                if gestures:
                    try:
                        gestures.play(reply.emotion)
                    except (RuntimeError, ValueError, OSError) as error:
                        print(f"Reachy 동작을 완료하지 못했어요. {error}", file=sys.stderr)

            if voice:
                voice.speak(reply.text, move)
            else:
                move()

        welcome = f"AI 음성으로 요리를 안내해요. {WELCOME}" if voice else WELCOME
        say(Reply(welcome))
        while True:
            if voice:
                print("듣는 중…", flush=True)
                utterance = voice.listen()
                if utterance:
                    print(f"사용자> {utterance}", flush=True)
            else:
                utterance = input("사용자> ").strip()
            if not utterance:
                continue
            if command_text(utterance) in EXIT:
                say(Reply("요리 안내를 종료할게요."))
                return
            say(conversation.respond(utterance))


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    try:
        if args.command == "download":
            path = args.output or (Path("data/recipes-sample.csv") if args.sample else DEFAULT_CSV)
            count = download_csv(path, sample=args.sample)
            print(f"{count}건을 {path}에 저장했어요.")
        else:
            run(args)
    except (EOFError, KeyboardInterrupt):
        print()
    except (ValueError, RuntimeError, OSError) as error:
        print(f"오류. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
