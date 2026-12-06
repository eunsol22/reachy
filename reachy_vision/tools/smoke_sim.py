"""Run a named question with TTS WAV output and a real MuJoCo head motion."""

import argparse
import contextlib
from importlib.metadata import entry_points
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import run_turn
from speech_output import WindowsSpeech


def wait_for_daemon(daemon, port):
    from reachy_mini import ReachyMini

    deadline = monotonic() + 28
    while daemon.poll() is None and monotonic() < deadline:
        with contextlib.suppress(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return ReachyMini(host="127.0.0.1", port=port, media_backend="no_media",
                                  connection_mode="localhost_only", timeout=6)
        sleep(0.3)
    raise RuntimeError(f"MuJoCo daemon did not start (exit={daemon.poll()})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8177)
    parser.add_argument("--image", type=Path, action="append", help="optional framed photo for a vision turn")
    args = parser.parse_args()
    from object_detection import load_image
    frames = [load_image(path) for path in args.image or []]
    if any(frame is None for frame in frames):
        parser.error("cannot open --image")
    if frames:
        from demo_service import warmup

        warmup()

    with TemporaryDirectory(prefix="reachy-sim-") as directory, contextlib.ExitStack() as stack:
        wav_path = Path(directory) / "speech.wav"
        log_path = Path(directory) / "daemon.log"
        daemon_main = next(iter(entry_points(group="console_scripts", name="reachy-mini-daemon")))
        command = [
            sys.executable, "-c", f"from {daemon_main.module} import {daemon_main.attr}; {daemon_main.attr}()",
            "--sim", "--headless", "--no-media",
            "--fastapi-port", str(args.port), "--dataset-update-interval", "0",
            "--no-goto-sleep-on-stop",
        ]
        log = stack.enter_context(log_path.open("w+b"))
        daemon = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        def stop_daemon():
            if daemon.poll() is None:
                daemon.terminate()
                daemon.wait(timeout=10)

        stack.callback(stop_daemon)
        try:
            mini = stack.enter_context(wait_for_daemon(daemon, args.port))
            speaker = WindowsSpeech(wav_path)
            stack.callback(speaker.close)
            text = "이거 어떻게 버려?" if frames else "가위 어떻게 버려?"
            initial_pose = np.asarray(mini.get_current_head_pose())
            excursion = []
            stop_sampling = Event()

            def monitor_pose():
                while not stop_sampling.wait(0.07):
                    pose = np.asarray(mini.get_current_head_pose())
                    excursion.append(float(np.linalg.norm(pose - initial_pose)))

            monitor = Thread(target=monitor_pose, daemon=True)
            monitor.start()
            try:
                result = run_turn(text, frames, speaker, mini)
            finally:
                stop_sampling.set()
                monitor.join(timeout=2)
            expected = {"ok"} if frames else {"text_ok"}
            assert result["data"]["status"] in expected, result
            assert "speech_error" not in result["data"], result
            pose = np.asarray(mini.get_current_head_pose())
            assert pose.shape == (4, 4) and np.isfinite(pose).all(), pose
            assert max(excursion, default=0) > 0.04, excursion
            with wave.open(str(wav_path), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
                signal = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
                assert duration > 1 and np.max(np.abs(signal.astype(np.int32))) > 500
            print(f"MuJoCo pose delta {max(excursion):.2f}; Korean audio {duration:.1f} s; "
                  f"answer {result['data']['elapsed_ms']} ms")
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace")[-5000:])
            raise


if __name__ == "__main__":
    main()
