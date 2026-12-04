import os
import requests
from regions import get_region_coordinates
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("WEATHER_API_KEY")
DEFAULT_REGION = os.getenv("WEATHER_REGION", "서울")

URL = (
    "https://apis.data.go.kr/1360000/"
    "VilageFcstInfoService_2.0/getVilageFcst"
)


# 기상청 예보 발표 시간 계산
def get_base_datetime():

    now = datetime.utcnow() + timedelta(hours=9)

    # 데이터 제공 지연을 고려
    target = now - timedelta(minutes=20)

    base_times = [2, 5, 8, 11, 14, 17, 20, 23]

    for hour in reversed(base_times):

        if target.hour >= hour:
            return (
                target.strftime("%Y%m%d"),
                f"{hour:02d}00"
            )

    yesterday = target - timedelta(days=1)

    return yesterday.strftime("%Y%m%d"), "2300"


# 옷차림 추천
def recommend_clothes(temp):

    if temp >= 28:
        return "반팔과 반바지"

    elif temp >= 20:
        return "가벼운 긴팔이나 반팔"

    elif temp >= 12:
        return "재킷이나 가디건"

    elif temp >= 5:
        return "코트나 두꺼운 재킷"

    else:
        return "두꺼운 패딩"


# 우산 추천
def recommend_umbrella(pop):

    if pop >= 60:
        return "우산을 챙기는 게 좋아요."

    elif pop >= 30:
        return "혹시 모르니 작은 우산을 챙겨요."

    else:
        return "우산은 필요 없을 것 같아요."


# 실제 날씨 조회
def get_weather(region=None):

    # 지역을 말하지 않은 경우 기본 지역 사용
    if region is None:

        region = DEFAULT_REGION

    coordinates = get_region_coordinates(region)

    if coordinates is None:
        return f"{region} 지역의 좌표 정보가 없어요."

    nx, ny = coordinates

    print(f"[WEATHER] 조회 지역: {region}")
    print(f"[WEATHER] 격자 좌표: {nx}, {ny}")

    base_date, base_time = get_base_datetime()

    params = {
        "serviceKey": API_KEY,
        "pageNo": 1,
        "numOfRows": 1000,
        "dataType": "JSON",
        "base_date": base_date,
        "base_time": base_time,
        "nx": nx,
        "ny": ny
    }

    try:

        response = requests.get(
            URL,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()["response"]

        if data["header"]["resultCode"] != "00":

            print("기상청 API 오류:",
                  data["header"]["resultMsg"])

            return "날씨 정보를 가져오지 못했어요."

        items = data["body"]["items"]["item"]

        now = datetime.utcnow() + timedelta(hours=9)

        forecasts = {}

        for item in items:

            forecast_time = datetime.strptime(
                item["fcstDate"] + item["fcstTime"],
                "%Y%m%d%H%M"
            )

            if forecast_time < now:
                continue

            if forecast_time not in forecasts:
                forecasts[forecast_time] = {}

            forecasts[forecast_time][item["category"]] = (
                item["fcstValue"]
            )

        if not forecasts:
            return "조회 가능한 날씨 정보가 없어요."

        nearest_time = min(forecasts)
        weather = forecasts[nearest_time]

        temp = float(weather["TMP"])
        pop = int(weather["POP"])

        sky = {
            "1": "맑음",
            "3": "구름 많음",
            "4": "흐림"
        }.get(weather.get("SKY"), "정보 없음")

        pty = weather.get("PTY", "0")

        if pty == "1":
            sky = "비"
        elif pty == "2":
            sky = "비 또는 눈"
        elif pty == "3":
            sky = "눈"
        elif pty == "4":
            sky = "소나기"

        return (
        f"{region} 기준 {nearest_time.hour}시 예보를 알려드릴게요. "
        f"기온은 {temp:g}도이고 날씨는 {sky}입니다. "
        f"강수확률은 {pop}퍼센트예요. "
        f"{recommend_clothes(temp)}를 추천해요. "
        f"{recommend_umbrella(pop)}"
        )

    except (
        requests.RequestException,
        KeyError,
        ValueError,
        TypeError
    ) as e:

        print("날씨 조회 오류:", type(e).__name__)

        return "지금은 날씨 정보를 가져올 수 없어요."


if __name__ == "__main__":

    print(get_weather())