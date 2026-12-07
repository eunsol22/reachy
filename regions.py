import os
import math
import requests

from dotenv import load_dotenv

load_dotenv()

KAKAO_API_KEY = os.getenv("KAKAO_REST_API_KEY")

ADDRESS_URL = "https://dapi.kakao.com/v2/local/search/address.json"
KEYWORD_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"

# 카카오 API를 이용한 지역 검색
def search_location(region):

    if not region or not region.strip():
        return None

    if not KAKAO_API_KEY:
        raise ValueError("카카오 REST API 키가 설정되지 않았습니다.")

    headers = {
        "Authorization": f"KakaoAK {KAKAO_API_KEY}"
    }

    params = {
        "query": region.strip()
    }

    # 주소 검색
    response = requests.get(
        ADDRESS_URL,
        headers=headers,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    documents = response.json().get("documents", [])

    # 주소 검색 실패 시 장소명 검색
    if not documents:

        response = requests.get(
            KEYWORD_URL,
            headers=headers,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        documents = response.json().get("documents", [])

    # 검색 결과가 없는 경우
    if not documents:

        print(f"[REGION] 검색 결과 없음: {region}")

        return None

    result = documents[0]

    latitude = float(result["y"])
    longitude = float(result["x"])

    address = result.get("address_name", region)

    print(f"[REGION] 검색 지역: {region}")
    print(f"[REGION] 검색 주소: {address}")
    print(f"[REGION] 위도: {latitude}")
    print(f"[REGION] 경도: {longitude}")

    return {
        "latitude": latitude,
        "longitude": longitude,
        "address": address
    }


# 위도, 경도를 기상청 격자 좌표로 변환
def convert_to_grid(latitude, longitude):

    RE = 6371.00877
    GRID = 5.0

    SLAT1 = 30.0
    SLAT2 = 60.0

    OLON = 126.0
    OLAT = 38.0

    XO = 43
    YO = 136

    DEGRAD = math.pi / 180.0

    re = RE / GRID

    slat1 = SLAT1 * DEGRAD
    slat2 = SLAT2 * DEGRAD

    olon = OLON * DEGRAD
    olat = OLAT * DEGRAD

    sn = math.tan(
        math.pi * 0.25 + slat2 * 0.5
    ) / math.tan(
        math.pi * 0.25 + slat1 * 0.5
    )

    sn = math.log(
        math.cos(slat1) / math.cos(slat2)
    ) / math.log(sn)

    sf = math.tan(
        math.pi * 0.25 + slat1 * 0.5
    )

    sf = math.pow(sf, sn) * math.cos(slat1) / sn

    ro = math.tan(
        math.pi * 0.25 + olat * 0.5
    )

    ro = re * sf / math.pow(ro, sn)

    ra = math.tan(
        math.pi * 0.25 + latitude * DEGRAD * 0.5
    )

    ra = re * sf / math.pow(ra, sn)

    theta = longitude * DEGRAD - olon

    if theta > math.pi:
        theta -= 2.0 * math.pi

    if theta < -math.pi:
        theta += 2.0 * math.pi

    theta *= sn

    nx = math.floor(
        ra * math.sin(theta) + XO + 0.5
    )

    ny = math.floor(
        ro - ra * math.cos(theta) + YO + 0.5
    )

    return nx, ny


# 지역명으로 기상청 격자 좌표 가져오기
def get_region_coordinates(region):

    try:

        location = search_location(region)

        if location is None:
            return None

        nx, ny = convert_to_grid(
            location["latitude"],
            location["longitude"]
        )

        print(f"[REGION] 기상청 격자 좌표: NX={nx}, NY={ny}")

        return nx, ny

    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError
    ) as e:

        print(f"[REGION] 지역 검색 오류: {e}")

        return None


# 단독 실행 테스트
if __name__ == "__main__":

    while True:

        region = input("\n검색할 지역: ").strip()

        if region == "종료":
            break

        coordinates = get_region_coordinates(region)

        if coordinates is None:

            print("지역을 찾을 수 없습니다.")

        else:

            nx, ny = coordinates

            print(f"검색 지역: {region}")
            print(f"NX: {nx}")
            print(f"NY: {ny}")