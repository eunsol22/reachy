import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
DURATION = 5

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)


def listen():

    print("듣고 있어요...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    segments, info = model.transcribe(
        audio.flatten(),
        language="ko",
        beam_size=1,
        vad_filter=True
    )

    text = " ".join(
        segment.text for segment in segments
    ).strip()

    return text


if __name__ == "__main__":
    print("인식 결과:", listen())