from services.vision_service import VisionService

vision = VisionService()

try:
    vision.start()
    vision.warmup()

    while True:
        text = input("나: ")

        if text == "종료":
            break

        result = vision.respond(text)

        if result is None:
            print("비전 관련 질문이 아닙니다.")
            continue

        print("리치:", result["speech"])
        print("동작:", result["motion"])
        print("상세 정보:", result["data"])

finally:
    vision.close()