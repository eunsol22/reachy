import os
import io
import wave
import time
import requests
import numpy as np
import sounddevice as sd

from pathlib import Path
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parent / ".env")


CLOVA_INVOKE_URL = os.getenv("CLOVA_INVOKE_URL")
CLOVA_SECRET_KEY = os.getenv("CLOVA_SECRET_KEY")

SAMPLE_RATE = 16000
DURATION = 5


# 1. 음성 데이터를 WAV 형식으로 변환
def convert_to_wav(audio):

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav:

        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)

        wav.writeframes(audio.tobytes())

    return buffer.getvalue()


# 2. CLOVA Speech API 호출
def recognize_speech(wav_data):

    if not CLOVA_INVOKE_URL or not CLOVA_SECRET_KEY:

        print("[STT] CLOVA API 설정이 없습니다.")

        return ""

    headers = {
        "X-CLOVASPEECH-API-KEY": CLOVA_SECRET_KEY,
        "Content-Type": "application/octet-stream"
    }

    params = {
        "lang": "Kor"
    }

    try:

        start = time.perf_counter()

        response = requests.post(
            CLOVA_INVOKE_URL,
            headers=headers,
            params=params,
            data=wav_data,
            timeout=30
        )

        if response.status_code != 200:

            print("[STT] API 오류:", response.status_code)
            print("[STT] 상세 오류:", response.text)

            return ""

        result = response.json()

        text = result.get("text", "").strip()

        elapsed = time.perf_counter() - start

        print(f"[STT] 처리 시간: {elapsed:.2f}초")
        print(f"[STT] 인식 결과: {text}")

        return text

    except requests.RequestException as e:

        print("[STT] 네트워크 오류:", e)

        return ""


# 3. 마이크 녹음 및 음성 인식
def listen():

    print("듣고 있어요...", flush=True)

    try:

        audio = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16"
        )

        sd.wait()

        audio = audio.flatten()

        # 입력 음량 검사
        normalized = audio.astype(np.float32) / 32768.0

        rms = float(
            np.sqrt(np.mean(normalized ** 2))
        )

        print(f"[STT] 입력 음량: {rms:.4f}")

        # 무음일 경우 API 호출하지 않음
        if rms < 0.003:

            print("[STT] 음성이 감지되지 않았습니다.")

            return ""

        # WAV 데이터 생성
        wav_data = convert_to_wav(audio)

        # CLOVA Speech 음성 인식
        print("[STT] CLOVA Speech 인식 중...")

        text = recognize_speech(wav_data)

        return text

    except Exception as e:

        print("[STT] 오류:", e)

        return ""


# 4. 단독 실행 테스트
if __name__ == "__main__":

    if not CLOVA_INVOKE_URL or not CLOVA_SECRET_KEY:

        raise SystemExit(
            ".env에 CLOVA API 정보를 설정해 주세요."
        )

    print("[STT] CLOVA Speech 준비 완료")

    try:

        while True:

            text = listen()

            if text:

                print("인식된 문장:", text)

            if "종료" in text:

                break

    except KeyboardInterrupt:

        print("음성 인식을 종료합니다.")