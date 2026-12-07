"""시연 물건 등록: 내 웹캠으로 물건마다 두 번(각 6초) 찍고, 그 물건들만 구분하는 인식기를 학습한다.

    python tools/register_items.py 가위 칫솔 페트병 텀블러 "화장품 병"     # 찍기 + 학습 (물건당 약 30초)
    python tools/register_items.py --train                                 # 찍어 둔 사진으로 다시 학습만
    python tools/register_items.py --list                                  # 등록된 물건·정확도 보기
    python tools/register_items.py --delete 가위                           # 물건 지우기 (다시 학습)

찍는 요령 (이게 정확도를 정한다)
- 시연할 때와 같은 자리·조명에서. 물건을 화면 가운데에 들고 천천히 돌리며 앞·옆·뒤를 보여 준다.
- 두 번째는 거리나 드는 손을 바꿔서. 비슷한 물건(텀블러·머그컵, 칫솔·머리빗)은 특히 여러 각도로.
- '없음'은 빈손이나 손을 내린 모습. 처음 한 번 자동으로 묻는다 (모르는 물건·빈손을 거르는 데 쓴다).
- (선택) '기타': 등록하지 않을 물건 여러 개를 번갈아 보여 주며 찍는다. 등록 안 된 물건을 등록 물건 이름으로
  잘못 부르는 일이 줄어든다.  python tools/register_items.py 기타
결과: data/items/<물건>/ 사진, models/items.pt 인식기. demo.py가 자동으로 쓴다.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # reachy_vision 폴더의 모듈을 쓰기 위해

import argparse
import json
import shutil
import time

import cv2

import item_classifier as ic
import vision_assistant as va
from camera import Camera
from object_detection import draw_detections, save_image, window_closed

WINDOW = "Register Items"
SECONDS = 6.0
FPS = 8.0
ROUNDS = 2


def meta_path():
    return ic.DATA_DIR / "items.json"


def load_meta() -> dict:
    p = meta_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_meta(meta: dict):
    ic.DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_path().write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def ask_material(name: str, meta: dict) -> str:
    if name in ic.REJECT:
        return ""
    cur = meta.get(name, {}).get("material") or ic.DEFAULT_MATERIAL.get(name, "")
    opts = " / ".join(ic.MATERIALS)
    while True:
        a = input(f"  '{name}' 재질 [{opts}] (Enter = {cur or '입력 필요'}): ").strip()
        if not a and cur:
            return cur
        if a in ic.MATERIALS:
            return a
        print("  목록에 있는 재질로 입력해 주세요. (여러 재질이 비슷하게 섞였으면 '섞임')")


def next_session(name: str) -> int:
    d = ic.DATA_DIR / name
    used = {f.stem.split("_")[0] for f in d.glob("*.jpg")} if d.exists() else set()
    n = 1
    while f"s{n}" in used:
        n += 1
    return n


def capture(cam: Camera, det, name: str, rnd: int, total: int) -> int:
    """Space를 누르면 SECONDS초 동안 찍는다. 찍은 장수 (Q면 -1)."""
    tip = ("빈손을 보여 주거나 손을 내린 모습" if name == ic.NONE else
           "등록하지 않을 물건 여러 개를 번갈아 보여 주세요" if name == ic.OTHER else
           "물건을 가운데에 들고 천천히 돌려 주세요" if rnd == 1 else "거리나 손을 바꿔서 다시 돌려 주세요")
    sess = f"s{next_session(name)}"
    out = ic.DATA_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    start, n, last = None, 0, 0.0
    while True:
        frame = cam.read()
        if frame is None:
            time.sleep(0.05)
            continue
        sel = det.select(det.detect(frame))
        box = sel.target.box if sel.target else None
        now = time.time()
        if start is None:
            head = f"[{name}] {rnd}/{total}회차: {tip}.  Space: 촬영 시작  Q: 그만"
        else:
            left = SECONDS - (now - start)
            if left <= 0:
                return n
            head = f"[{name}] 촬영 중 {left:.0f}초  {n}장"
            if now - last >= 1 / FPS:
                save_image(out / f"{sess}_{n:03d}.jpg", ic.item_crop(frame, box))
                n, last = n + 1, now
        view = draw_detections(frame, sel.candidates if hasattr(sel, "candidates") else [], sel, header=head)
        crop = ic.item_crop(frame, box)
        view[-150:, -150:] = cv2.resize(crop, (150, 150))                      # 오른쪽 아래: 실제로 저장되는 부분
        cv2.imshow(WINDOW, view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" ") and start is None:
            start, last = time.time(), 0.0
        elif k in (ord("q"), 27) or window_closed(WINDOW):
            return -1


def report(m: dict):
    print(f"\n등록 물건 {len([c for c in m['classes'] if c not in ic.REJECT])}개 ({m['built']}, 특징 추출 {m['backbone']})")
    for c in m["classes"]:
        v = m["val"].get(c)
        acc = f"처음 보는 회차 정확도 {v[0]}/{v[1]} = {v[0] / v[1]:.0%}" if v and v[1] else "회차가 하나뿐이라 검증 못 함"
        print(f"  {c:10s} 사진 {m['n'][c]:4d}장  재질 {m['materials'].get(c, '-'):5s}  {acc}")
    if m["val_acc"] is not None:
        print(f"전체 {m['val_acc']:.1%}" + (f"  헷갈린 것: {dict(list(m['confusions'].items())[:5])}" if m["confusions"] else ""))
    print(f"모르는 물건 거르기 기준: 확률 ≥ {ic.P_MIN}, 1·2위 차 ≥ {ic.MARGIN_MIN}, 유사도 ≥ {m['sim_min']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--delete", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    args = ap.parse_args()

    meta = load_meta()
    if args.list:
        m = ic.model()
        if m is None:
            print("학습된 인식기가 없습니다.")
        else:
            report(m)
        return
    if args.delete:
        for n in args.delete:
            shutil.rmtree(ic.DATA_DIR / n, ignore_errors=True)
            meta.pop(n, None)
            print("지움:", n)
        save_meta(meta)
        args.train = True

    names = [n.strip() for n in args.names if n.strip()]
    have_none = (ic.DATA_DIR / ic.NONE).exists() and any((ic.DATA_DIR / ic.NONE).glob("*.jpg"))
    if names and not have_none:
        names.append(ic.NONE)
    if names:
        for n in names:
            if n not in ic.REJECT:
                meta.setdefault(n, {})["material"] = ask_material(n, meta)
        save_meta(meta)
        va.init_legacy()
        det = va.get_detector()
        cam = Camera(args.index)
        if not cam.open():
            raise SystemExit("카메라를 열 수 없습니다.")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            for n in names:
                rounds = 1 if n in ic.REJECT else args.rounds
                for r in range(1, rounds + 1):
                    got = capture(cam, det, n, r, rounds)
                    if got < 0:
                        print("중단")
                        break
                    print(f"  {n} {r}회차 {got}장")
                else:
                    continue
                break
        finally:
            cam.close()
            cv2.destroyAllWindows()
        args.train = True

    if args.train:
        print("\n학습 중...")
        m = ic.train(log=print)
        report(m)
        items = [c for c in m["classes"] if c not in ic.REJECT]
        print("\n다음: 등록한 물건의 웹 검색 답 만들기 (선택, 물건당 약 1분)\n"
              f'  python tools\\build_web_knowledge.py --items "{",".join(items)}"')
    elif not names:
        ap.print_help()


if __name__ == "__main__":
    main()
