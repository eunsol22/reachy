from reachy_mini import ReachyMini
from stt import listen
from llm import chat, classify_intent
from tts import speak
from wheather import get_weather
from regions import extract_region

from motion import (
    listening,
    thinking,
    speaking,
    idle
)


def main():

    with ReachyMini(media_backend="no_media") as mini:

        print("Reachy Mini 연결 성공!")

        try:

            idle(mini)

            speaking(mini)

            speak("안녕하세요. 리치입니다.")

            while True:

                # 1. 음성 인식
                listening(mini)

                user_text = listen()

                if not user_text:
                    continue

                print("나:", user_text)

                # 2. 종료 명령
                if "종료" in user_text:

                    speaking(mini)

                    speak("다음에 또 만나요.")

                    break

                # 3. 질문 의도 분류
                thinking(mini)

                print("리치가 생각 중입니다...")

                normalized_text = "".join(
                    user_text.split()
                )

                weather_keywords = [
                    "날씨",
                    "기온",
                    "우산",
                    "강수확률",
                    "옷차림"
                ]

                if any(
                    keyword in normalized_text
                    for keyword in weather_keywords
                ):

                    intent = "WEATHER"

                else:

                    intent = classify_intent(
                        user_text
                    ).strip().upper()

                print("질문 의도:", intent)

                # 4. 답변 생성
                if intent == "WEATHER":

                    region = extract_region(user_text)

                    print("추출된 지역:", region)

                    answer = get_weather(region)

                else:

                    answer = chat(user_text)

                if not answer:

                    answer = "죄송해요. 다시 말씀해 주세요."

                print("리치:", answer)

                # 5. 로봇 움직임
                try:

                    speaking(mini)

                except Exception as e:

                    print("움직임 오류:", e)

                # 6. 음성 출력
                speak(answer)

                # 7. 기본 자세 복귀
                idle(mini)

        except KeyboardInterrupt:

            print("프로그램을 종료합니다.")

        finally:

            idle(mini)


if __name__ == "__main__":
    main()