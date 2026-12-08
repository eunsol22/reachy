from reachy_mini import ReachyMini
from speech.stt import listen
from speech.tts import speak
from services.wheather import get_weather
from core.llm import (
    chat,
    classify_intent,
    extract_location
)

from robot.motion import (
    listening,
    thinking,
    speaking,
    idle
)

from services.vision_service import VisionService
from services.recipe_service import RecipeService
from core.router import route_intent


def main():

    # 서비스 객체 생성
    vision = VisionService(camera_index=0)

    recipe = RecipeService()

    try:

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
                "안녕하세요. 자취생활 도우미 리치입니다. "
                "날씨 정보, 분리수거, 요리 레시피를 "
                "도와드릴 수 있어요. 무엇을 도와드릴까요?"
                )

                while True:

                    print("[음성 명령 대기]")
                    user_text = listen()

                    if not user_text:
                        continue

                    print(f"사용자: {user_text}")

                    try:

                        normalized = "".join(user_text.split()).strip("?!.,。")

                        recycle_requests = {
                            "분리수거",
                            "분리배출",
                            "분리수거도와줘",
                            "분리수거좀도와줘",
                            "분리배출도와줘",
                            "분리배출좀도와줘",
                            "유리수거도와줘",
                            "쓰레기분리수거도와줘",
                            "분리수거할래",
                            "분리배출할래"
                        }

                        recipe_requests = {
                            "레시피",
                            "레시피알려줘",
                            "레시피추천해줘",
                            "요리추천해줘",
                            "요리도와줘",
                            "요리할래",
                            "뭐해먹지",
                            "뭐먹지"
                        }

                        force_camera = normalized in recycle_requests

                        # 분리수거 요청
                        if force_camera:

                            intent = "RECYCLE"

                        # 레시피 요청
                        elif normalized in recipe_requests:

                            speaking(mini)

                            speak("냉장고에 어떤 재료가 있나요?")

                            idle(mini)

                            user_text = listen()

                            if not user_text:
                                continue

                            print(f"보유 재료: {user_text}")

                            intent = "RECIPE"

                        # 기존 의도 분류
                        else:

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

                            if intent == "RECYCLE":
                                guide = (
                                    "네, 알겠습니다. "
                                    "분리배출할 물건을 웹캠에 비춰주세요."
                                )

                            else:
                                guide = (
                                    "네, 알겠습니다. "
                                    "인식할 물건을 웹캠에 비춰주세요."
                                )

                            def announce():
                                speaking(mini)
                                speak(guide)
                                idle(mini)

                            result = vision.request(
                                text=user_text,
                                intent=intent,
                                announce=announce,
                                force_camera=force_camera
                            )

                            if result is None:

                                answer = "물체 인식을 종료했어요."

                            else:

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