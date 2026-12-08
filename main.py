from reachy_mini import ReachyMini

from stt import listen
from tts import speak

from wheather import get_weather

from llm import (
    chat,
    classify_intent,
    extract_location
)

from motion import (
    listening,
    thinking,
    speaking,
    idle
)

from vision_service import VisionService
from recipe_service import RecipeService
from router import route_intent


def main():

    # 서비스 객체 생성
    vision = VisionService(camera_index=0)

    recipe = RecipeService()

    try:

        # 웹캠 연결
        vision.start()

        # 비전 모델 준비
        try:
            vision.warmup()

        except Exception as e:
            print("비전 모델 초기화 오류:", e)


        # Reachy Mini 연결
        with ReachyMini(
            media_backend="no_media"
        ) as mini:

            print("Reachy Mini 연결 성공!")

            try:

                idle(mini)

                speaking(mini)

                speak(
                    "안녕하세요. 자취생활 도우미 리치입니다."
                )

                while True:

                    # 1. 음성 인식
                    listening(mini)

                    user_text = listen()

                    if not user_text:
                        continue

                    print("나:", user_text)


                    # 2. 질문 의도 분류
                    thinking(mini)

                    try:

                        intent = route_intent(
                            user_text,
                            recipe,
                            vision,
                            classify_intent
                        )

                        print("질문 의도:", intent)


                        # 3. 프로그램 종료
                        if intent == "EXIT":

                            speaking(mini)

                            speak("다음에 또 만나요.")

                            break


                        # 4. 날씨
                        elif intent == "WEATHER":

                            region = extract_location(
                                user_text
                            )

                            print("추출된 지역:", region)

                            answer = get_weather(region)


                        # 5. 물체 인식 및 분리배출
                        elif intent in (
                            "VISION",
                            "RECYCLE"
                        ):

                            result = vision.respond(
                                user_text
                            )

                            answer = result["speech"]

                            print(
                                "비전 결과:",
                                result["data"]
                            )

                            print(
                                "추천 동작:",
                                result["motion"]
                            )


                        # 6. 레시피
                        elif intent == "RECIPE":

                            reply = recipe.respond(
                                user_text
                            )

                            answer = reply.text

                            print(
                                "감정:",
                                reply.emotion.value
                            )


                        # 7. 일반 대화
                        else:

                            answer = chat(user_text)


                    except Exception as e:

                        print("기능 실행 오류:", e)

                        answer = (
                            "죄송해요. 기능 실행 중 "
                            "문제가 발생했어요."
                        )


                    if not answer:

                        answer = (
                            "죄송해요. 다시 말씀해 주세요."
                        )


                    print("리치:", answer)


                    # 8. 로봇 동작
                    try:

                        speaking(mini)

                    except Exception as e:

                        print("동작 오류:", e)


                    # 9. 음성 출력
                    speak(answer)


                    # 10. 기본 자세 복귀
                    idle(mini)


            except KeyboardInterrupt:

                print("프로그램을 종료합니다.")


            finally:

                idle(mini)


    finally:

        vision.close()


if __name__ == "__main__":

    main()