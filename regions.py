REGIONS = {
    "서울": (60, 127),
    "부산": (98, 76),
    "대구": (89, 90),
    "인천": (55, 124),
    "광주": (58, 74),
    "대전": (67, 100),
    "울산": (102, 84),
    "수원": (60, 121),
    "고양": (57, 128),
    "성남": (63, 124),
    "춘천": (73, 134),
    "강릉": (92, 131),
    "청주": (69, 106),
    "전주": (63, 89),
    "제주": (52, 38)
}


def extract_region(text):

    # Whisper 음성 인식의 띄어쓰기 오류 보완
    text = "".join(text.split())

    for region in REGIONS:

        if region in text:
            return region

    return None


def get_region_coordinates(region):

    return REGIONS.get(region)


if __name__ == "__main__":

    while True:

        text = input("질문: ")

        region = extract_region(text)

        print("추출된 지역:", region)
        print("격자 좌표:", get_region_coordinates(region))