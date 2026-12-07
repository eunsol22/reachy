"""Capture one utterance and play a Korean reply on the Reachy Mini."""

import io
import math
import time
import wave
from collections import deque
from collections.abc import Callable

import numpy as np
from openai import APIError
from scipy.signal import resample_poly


class RobotVoice:
    def __init__(self, media, client, threshold: float):
        self.media = media
        self.client = client
        self.threshold = threshold
        self.input_rate = media.get_input_audio_samplerate()
        self.output_rate = media.get_output_audio_samplerate()
        if min(self.input_rate, self.output_rate) <= 0:
            raise ValueError("Reachy Mini의 오디오를 열 수 없어요. SDK 미디어 연결을 확인해 주세요.")

    def listen(self) -> str:
        self.media.start_recording()
        try:
            audio = self._record_utterance()
        finally:
            self.media.stop_recording()
        if audio is None:
            return ""
        wav = io.BytesIO()
        with wave.open(wav, "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(self.input_rate)
            stream.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        try:
            transcript = self.client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe", file=("utterance.wav", wav.getvalue(), "audio/wav"),
                language="ko",
            )
        except APIError as error:
            raise ValueError(f"음성 인식 요청에 실패했어요 ({type(error).__name__}).") from None
        return transcript.text.strip()

    def _record_utterance(self) -> np.ndarray | None:
        pre_roll = deque()
        pre_roll_size = 0
        frames = []
        length = 0
        voiced = 0
        trailing_silence = 0
        start_wait = time.monotonic()
        last_sample = start_wait
        while time.monotonic() - start_wait < (22 if frames else 12):
            sample = self.media.get_audio_sample()
            if sample is None or not len(sample):
                if time.monotonic() - last_sample > 5:
                    raise ValueError("Reachy Mini 마이크에서 소리가 들어오지 않아요. 미디어 연결을 확인해 주세요.")
                time.sleep(0.01)
                continue
            last_sample = time.monotonic()
            sample = np.asarray(sample, dtype=np.float32)
            mono = sample.mean(axis=1) if sample.ndim == 2 else sample
            loud = float(np.sqrt(np.mean(mono**2))) >= self.threshold
            if not frames and not loud:
                pre_roll.append(mono)
                pre_roll_size += len(mono)
                while len(pre_roll) > 1 and pre_roll_size - len(pre_roll[0]) >= self.input_rate * 0.25:
                    pre_roll_size -= len(pre_roll.popleft())
                continue
            if not frames:
                frames.extend(pre_roll)
                length = pre_roll_size
            frames.append(mono)
            length += len(mono)
            if loud:
                voiced += len(mono)
                trailing_silence = 0
            else:
                trailing_silence += len(mono)
            if trailing_silence >= self.input_rate * 0.65 or length >= self.input_rate * 10:
                if voiced >= self.input_rate * 0.1:
                    break
                frames.clear()
                pre_roll.clear()
                length = voiced = trailing_silence = pre_roll_size = 0
        return np.concatenate(frames) if frames and voiced >= self.input_rate * 0.1 else None

    def speak(self, text: str, during_playback: Callable[[], None]) -> None:
        try:
            result = self.client.audio.speech.create(
                model="gpt-4o-mini-tts", voice="coral", input=text, response_format="pcm",
                instructions="Speak clearly in Korean at a calm pace. Read recipe steps and quantities as written.",
            )
        except APIError as error:
            raise ValueError(f"음성 합성 요청에 실패했어요 ({type(error).__name__}).") from None
        samples = np.frombuffer(result.content, dtype="<i2").astype(np.float32) / 32768
        if not len(samples):
            raise ValueError("음성 합성 결과가 비어 있어요.")
        source_rate = 24000
        if self.output_rate != source_rate:
            divisor = math.gcd(source_rate, self.output_rate)
            samples = resample_poly(samples, self.output_rate // divisor, source_rate // divisor)
        self.media.start_playing()
        try:
            self.media.push_audio_sample(samples)
            end = time.monotonic() + len(samples) / self.output_rate + 0.4
            during_playback()
            time.sleep(max(0, end - time.monotonic()))
        finally:
            self.media.stop_playing()
