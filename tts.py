import pyttsx3
import subprocess
import sys
import re
from pathlib import Path


def play_voice(text):

    engine = pyttsx3.init("sapi5")

    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)

    for voice in engine.getProperty("voices"):

        name = voice.name.lower()

        if "korean" in name or "heami" in name:
            engine.setProperty("voice", voice.id)
            break

    try:

        engine.say(text)
        engine.runAndWait()

    finally:

        engine.stop()


def speak(text):

    if not text:
        return

    text = str(text).strip()

    # 마크다운 기호 제거
    text = re.sub(r"[*#_`]", "", text)

    if not text:
        return

    print("[TTS] 음성 출력 시작", flush=True)

    try:

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--speak",
                text
            ],
            check=True
        )

        print("[TTS] 음성 출력 완료", flush=True)

    except subprocess.CalledProcessError as e:

        print("[TTS] 음성 출력 실패:", e)


if __name__ == "__main__":

    if len(sys.argv) >= 3 and sys.argv[1] == "--speak":

        play_voice(sys.argv[2])

    else:

        speak("안녕하세요. 리치입니다.")

        speak("오늘 날씨는 맑고 기온은 5도입니다.")

        speak("외출하실 때 따뜻한 옷을 챙기세요.")