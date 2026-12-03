from stt import listen
from llm import chat
from tts import speak


def main():

    speak("안녕하세요. 리치입니다.")

    while True:

        user_text = listen()

        if not user_text:
            continue

        print("나:", user_text)

        if "종료" in user_text:
            speak("다음에 또 만나요.")
            break

        answer = chat(user_text)

        print("리치:", answer)

        speak(answer)


if __name__ == "__main__":
    main()