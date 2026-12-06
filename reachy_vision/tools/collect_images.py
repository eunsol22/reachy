"""웹캠 테스트셋 촬영. 클래스당 15~20장.

    python tools/collect_images.py                # 물체 박스(YOLO)를 기준으로 자른다
    python tools/collect_images.py --no-detect    # 화면 가운데를 자른다 (탐지 모델 로딩 없이 빠르게)

키: 1 골판지(cardboard)  2 유리(glass)  3 금속(metal)  4 종이(paper)  5 플라스틱(plastic)  6 일반(trash)
    Space = 저장, Q/ESC = 종료

분류기가 실제로 보는 영역(노란 사각형)을 그대로 잘라 data/webcam/<클래스>/에 저장하고,
원본 프레임은 data/webcam_raw/<클래스>/에 저장한다. 같은 물체만 여러 장 찍지 말고
물체·각도·거리·배경을 바꿔 가며 찍는다(한 물체당 3~4장 이내 권장).

학습·평가:
    python training/train_waste.py --eval-only models/waste_mobilenet_v2_composite.pth --webcam data/webcam
    python training/train_waste.py --eval-only models/waste_mobilenet_v2_trashnet.pth --webcam data/webcam
"""


import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해
import argparse
import time
from pathlib import Path

import cv2

from camera import Camera
from object_detection import put_texts, save_image, window_closed
from waste_classifier import MATERIAL_KO, crop_region

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
KEYS = {ord(str(i + 1)): c for i, c in enumerate(CLASSES)}
WIN = "collect"


def counts(out: Path) -> dict:
    return {c: len(list((out / c).glob("*.jpg"))) if (out / c).exists() else 0 for c in CLASSES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "webcam"))
    ap.add_argument("--no-detect", action="store_true")
    args = ap.parse_args()
    out, raw = Path(args.out), Path(args.out).parent / (Path(args.out).name + "_raw")

    det = None
    if not args.no_detect:
        import vision_assistant as va
        det = va.init_legacy()
        print("탐지 모델:", det.name)
    cam = Camera(args.index)
    if not cam.open():
        raise SystemExit("카메라를 열 수 없습니다.")
    cls = CLASSES[0]
    print(__doc__.split("\n\n")[2])
    try:
        while True:
            frame = cam.read()
            if frame is None:
                break
            box = None
            if det is not None:
                sel = det.select(det.detect(frame))
                box = sel.target.box if sel.target else None
            (x1, y1, x2, y2), mode = crop_region(frame.shape, box)
            view = frame.copy()
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 220, 255), 2)
            n = counts(out)
            status = "  ".join(f"{i + 1}.{MATERIAL_KO[c]} {n[c]}" for i, c in enumerate(CLASSES))
            view = put_texts(view, [(f"현재: {MATERIAL_KO[cls]} ({cls})  자르기: {'물체 박스' if mode == 'box' else '가운데'}",
                                     (8, 8), (0, 255, 255), 20),
                                    (status, (8, view.shape[0] - 34), (255, 255, 255), 16)])
            cv2.imshow(WIN, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or window_closed(WIN):
                break
            if key in KEYS:
                cls = KEYS[key]
            elif key == ord(" "):
                for d in (out / cls, raw / cls):
                    d.mkdir(parents=True, exist_ok=True)
                name = f"{cls}_{time.strftime('%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
                save_image(out / cls / name, frame[y1:y2, x1:x2])
                save_image(raw / cls / name, frame)
                print(f"저장: {cls}/{name}  ({counts(out)[cls]}장)")
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        cv2.destroyAllWindows()
    print("클래스별 장수:", counts(out))


if __name__ == "__main__":
    main()
