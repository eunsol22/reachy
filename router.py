from reachy_recipe.dialogue import command_text


def route_intent(text, recipe, vision, fallback):

    cmd = command_text(text)

    # 1. 프로그램 종료
    if cmd in {
        "종료",
        "종료해",
        "종료해줘",
        "프로그램종료",
        "exit",
        "quit"
    }:
        return "EXIT"


    # 2. 분리배출 질문
    vision_intent = vision.classify(text)

    if vision_intent == "recycle":
        return "RECYCLE"


    # 3. 날씨 질문
    weather_keywords = [
        "날씨",
        "기온",
        "우산",
        "강수확률",
        "옷차림"
    ]

    if any(
        word in cmd
        for word in weather_keywords
    ):
        return "WEATHER"


    # 4. 레시피 질문
    if recipe.matches(text):
        return "RECIPE"


    # 5. 물체 인식 질문
    vision_keywords = [
        "이거",
        "이것",
        "저거",
        "저것",
        "물건",
        "보여",
        "인식",
        "카메라",
        "웹캠"
    ]

    if vision_intent == "vision" and any(
        word in cmd
        for word in vision_keywords
    ):
        return "VISION"


    # 6. 나머지는 기존 Ollama 의도 분류
    if fallback(text).strip().upper() == "WEATHER":
        return "WEATHER"

    return "CHAT"