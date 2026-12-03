def recommend_clothes(temp):

    if temp <= 5:
        return "두꺼운 패딩"

    elif temp <= 11:
        return "코트나 두꺼운 외투"

    elif temp <= 16:
        return "재킷이나 니트"

    elif temp <= 22:
        return "가벼운 겉옷"

    elif temp <= 27:
        return "반팔이나 얇은 긴팔"

    else:
        return "시원한 반팔 옷"


def recommend_umbrella(pop):

    if pop >= 50:
        return "우산을 챙기는 것이 좋아요."

    elif pop >= 30:
        return "작은 우산을 챙기는 것도 좋겠어요."

    else:
        return "강수확률은 낮은 편이에요."


def weather_answer(temp, pop):

    clothes = recommend_clothes(temp)
    umbrella = recommend_umbrella(pop)

    return (
        f"예보 기온은 {temp}도예요. "
        f"{clothes}을 추천해요. "
        f"강수확률은 {pop}퍼센트입니다. "
        f"{umbrella}"
    )