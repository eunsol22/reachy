"""household_vocab.py의 어휘를 넣은 YOLOE 모델(models/yoloe_household.pt)을 만든다.

보내 준 models/yoloe_household.pt를 그대로 쓰면 이 스크립트는 실행할 필요가 없다.
어휘를 바꿨을 때만 실행한다. 한 번만 하면 되고, 이후 실행에는 아래 준비물이 필요 없다.

준비물 (설치 전에 확인):
    uv pip install --python "C:\\Python312\\python.exe" "git+https://github.com/ultralytics/CLIP.git"
    - 처음 실행할 때 텍스트 인코더(mobileclip2_b.ts, 약 254MB)를 자동으로 내려받는다.

    python tools/build_vocab_model.py                 # 기본: yoloe-26n-seg (nano)
    python tools/build_vocab_model.py --base yoloe-26s-seg.pt --out yoloe_household_s.pt
"""


import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해
import argparse
import time

from household_vocab import PROMPTS
from object_detection import MODEL_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yoloe-26n-seg.pt")
    ap.add_argument("--out", default="yoloe_household.pt")
    args = ap.parse_args()

    from ultralytics import YOLOE

    MODEL_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    model = YOLOE(str(MODEL_DIR / args.base))
    print(f"{len(PROMPTS)}개 어휘의 텍스트 임베딩 계산 중... (처음에는 텍스트 인코더 다운로드)")
    model.set_classes(PROMPTS, model.get_text_pe(PROMPTS))
    out = MODEL_DIR / args.out
    model.save(str(out))
    print(f"저장: {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
