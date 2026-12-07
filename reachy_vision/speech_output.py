"""Offline Korean speech on the PC speaker used by the MuJoCo demo."""

from base64 import b64encode
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread

SCRIPT = Path(__file__).resolve().parent / "tools" / "windows_speech.ps1"


class WindowsSpeech:
    def __init__(self, wave=None):
        if sys.platform != "win32":
            raise RuntimeError("PC 음성 출력은 Windows 한국어 음성을 사용합니다.")
        command = [
            "powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
            "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT),
        ]
        if wave is not None:
            command.extend(["-Wave", str(Path(wave).resolve())])
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.responses = Queue()
        self.reader = Thread(target=self._read_responses, daemon=True)
        self.reader.start()
        try:
            self._expect("ready", 12)
        except RuntimeError:
            self.close()
            raise

    def _read_responses(self):
        for line in self.process.stdout:
            self.responses.put(line.decode("utf-8", errors="replace").strip())
        self.responses.put("음성 프로그램이 종료됐어요.")

    def _expect(self, expected, timeout):
        try:
            response = self.responses.get(timeout=timeout)
        except Empty as error:
            raise RuntimeError("음성 프로그램 응답 시간이 초과됐어요.") from error
        if response != expected:
            raise RuntimeError(response)

    def speak(self, text):
        if text:
            try:
                self.process.stdin.write(b64encode(text.encode("utf-8")) + b"\n")
                self.process.stdin.flush()
            except OSError as error:
                raise RuntimeError("음성 프로그램에 문장을 전달하지 못했어요.") from error
            self._expect("spoken", 35)

    def close(self):
        if not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=3)
        self.reader.join(timeout=1)
        self.process.stdout.close()
