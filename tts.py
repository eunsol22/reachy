import pyttsx3

engine = pyttsx3.init()

engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)

for voice in engine.getProperty("voices"):

    name = voice.name.lower()

    if "korean" in name or "heami" in name:
        engine.setProperty("voice", voice.id)
        break


def speak(text):

    engine.say(text)
    engine.runAndWait()


if __name__ == "__main__":
    speak("안녕하세요. 자취생 생활 도우미 리치입니다.")