"""시연 물건 등록 인식기: 내 웹캠으로 찍은 사진 몇십 장으로 '이 물건들만큼은' 정확하게 알아본다.

왜 필요한가
- YOLO(COCO 80종)는 목록에 없는 물건을 비슷한 다른 이름으로 부르고(화장품 병 → 휴대폰),
  gemma3(이미지 입력)는 무엇이든 알아보지만 CPU에서 사진 한 장 40초 넘게 걸리고 재질도 자주 틀렸다
  (텀블러 → 스티로폼, 가위 → 옷).
- 시연에 쓸 물건은 정해져 있다. 그래서 그 물건들을 내 웹캠·내 방에서 직접 찍어 등록하고(물건당 약 100장),
  그 물건들만 구분하는 작은 분류기를 학습한다 (강의 chap11 전이학습과 같은 방법).

구조 (전이학습: 특징 추출기 고정 + 마지막 분류층만 학습)
- 특징 추출기: YOLO11s-cls (ImageNet 1000종 분류로 학습된 모델)의 512차원 특징. 학습하지 않는다.
- 분류층: 등록한 물건 + '없음'(빈손·배경) 클래스에 대한 로지스틱 회귀. 몇 초면 학습된다.
- 재질·버리는 법: 등록할 때 정한 재질을 그대로 쓴다 (재질을 추측하지 않는다).
- 모르는 물건 거르기: ① 확률이 낮거나 1·2위 차이가 작으면, ② 그 물건의 평균 특징과 너무 다르면 '등록 안 된 물건'.

    등록·학습: python tools/register_items.py 가위 칫솔 페트병 텀블러 ...
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "items"            # data/items/<물건>/<회차>_<번호>.jpg
MODEL_PATH = ROOT / "models" / "items.pt"
BACKBONE = "yolo11s-cls.pt"                   # 없으면 ultralytics가 내려받는다 (11MB)
NONE = "없음"                                 # 빈손·배경 클래스
OTHER = "기타"                                # (선택) 등록하지 않을 여러 물건을 섞어 찍은 클래스 → 모르는 물건을 더 잘 거른다
REJECT = (NONE, OTHER)
SCALE = 10.0                                  # 코사인 유사도 → 로짓 배율
P_MIN = 0.6                                   # 평균 확률이 이보다 낮으면 '등록 안 된 물건'
MARGIN_MIN = 0.2                              # 1·2위 확률 차이
CROP_MARGIN = 0.25                            # YOLO 박스 주변 여유
CENTER_FRAC = 0.6                             # 박스가 없을 때 가운데에서 자를 비율 (높이 기준 정사각형)

MATERIALS = ["플라스틱", "유리", "금속", "종이", "골판지", "비닐", "스티로폼", "나무", "천", "고무", "도자기", "섞임"]
# 이름만 보고 재질을 아는 물건 (등록할 때 묻지 않는다)
DEFAULT_MATERIAL = {
    "페트병": "플라스틱", "생수병": "플라스틱", "유리병": "유리", "소주병": "유리", "맥주병": "유리", "캔": "금속",
    "음료수 캔": "금속", "통조림 캔": "금속", "종이컵": "종이", "플라스틱 컵": "플라스틱", "우유팩": "종이", "종이팩": "종이",
    "택배 상자": "골판지", "상자": "골판지", "과자 봉지": "비닐", "비닐봉지": "비닐", "스티로폼": "스티로폼",
    "가위": "섞임", "칼": "금속", "숟가락": "금속", "포크": "금속", "칫솔": "플라스틱", "머리빗": "플라스틱",
    "텀블러": "금속", "머그컵": "도자기", "손목시계": "섞임", "시계": "섞임", "유리컵": "유리", "휴대폰": "섞임", "리모컨": "플라스틱", "마우스": "플라스틱",
    "건전지": "금속", "볼펜": "플라스틱", "책": "종이", "공책": "종이", "신문지": "종이", "인형": "천", "곰 인형": "천",
    "우산": "섞임", "마스크": "천", "샴푸 통": "플라스틱", "배달 용기": "플라스틱", "컵라면 용기": "스티로폼",
}


@dataclass
class ItemResult:
    name: str                 # 1위 물건 (없음 포함)
    prob: float               # 프레임 평균 확률
    margin: float             # 1·2위 차이
    sim: float                # 그 물건 평균 특징과의 코사인 유사도 (프레임 평균)
    accepted: bool            # 등록 물건으로 인정했는지
    material: str = ""
    second: str = ""
    ms: int = 0
    reason: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "prob": round(self.prob, 3), "margin": round(self.margin, 3), "sim": round(self.sim, 3),
                "accepted": self.accepted, "material": self.material, "second": self.second, "ms": self.ms,
                "reason": self.reason}


# ------------------------------------------------------------------ 자르기·특징

def item_crop(frame: np.ndarray, box: tuple | None) -> np.ndarray:
    """등록할 때와 인식할 때 똑같이 자른다: YOLO 박스 주변(여유 25%)을 정사각형으로, 박스가 없으면 가운데.
    분류 모델은 가운데 정사각형만 보므로 길쭉한 물건(병)이 잘리지 않게 미리 정사각형으로 만든다."""
    h, w = frame.shape[:2]
    if box is not None:
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1 + 2 * CROP_MARGIN)
    else:
        cx, cy, side = w / 2, h / 2, h * CENTER_FRAC
    side = max(side, 0.25 * min(h, w))
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad = [max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w)]
    if any(pad):
        frame = cv2.copyMakeBorder(frame, *pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x1, x2, y1, y2 = x1 + pad[2], x2 + pad[2], y1 + pad[0], y2 + pad[0]
    return cv2.resize(frame[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA)


_backbone = None


def backbone():
    global _backbone
    if _backbone is None:
        from ultralytics import YOLO
        path = ROOT / "models" / BACKBONE
        _backbone = YOLO(str(path) if path.exists() else BACKBONE)
    return _backbone


def embed(crops: list[np.ndarray]) -> np.ndarray:
    """(N, D) L2 정규화된 특징."""
    out = []
    for i in range(0, len(crops), 32):
        e = backbone().embed(crops[i:i + 32], imgsz=224, verbose=False)
        out += [x.cpu().numpy().ravel() for x in e]
    X = np.stack(out).astype(np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


# ------------------------------------------------------------------ 학습

def _fit(X: np.ndarray, y: np.ndarray, n: int, wd: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    Xt, yt = torch.tensor(X), torch.tensor(y)
    W = torch.zeros(X.shape[1], n, requires_grad=True)
    b = torch.zeros(n, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ W * SCALE + b, yt) + wd * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def _probs(X, W, b):
    z = X @ W * SCALE + b
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_dataset(data_dir: Path | None = None) -> tuple[list[str], list[tuple[str, str, Path]]]:
    """(물건 이름들, [(물건, 회차, 파일)])"""
    data_dir = data_dir or DATA_DIR
    classes, files = [], []
    for d in sorted(p for p in data_dir.iterdir() if p.is_dir()) if data_dir.exists() else []:
        fs = sorted(d.glob("*.jpg"))
        if not fs:
            continue
        classes.append(d.name)
        files += [(d.name, f.stem.split("_")[0], f) for f in fs]
    return classes, files


def _read(path: Path) -> np.ndarray:
    from object_detection import load_image
    return load_image(path)


def train(data_dir: Path | None = None, out: Path | None = None, log=print) -> dict:
    """등록한 사진으로 학습. 회차(세션)를 나눠 검증한 뒤 전체로 다시 학습해서 저장한다."""
    data_dir, out = data_dir or DATA_DIR, out or MODEL_PATH
    classes, files = load_dataset(data_dir)
    items = [c for c in classes if c not in REJECT]
    if len(items) < 1:
        raise RuntimeError(f"{data_dir}에 등록된 물건이 없습니다.")
    if NONE not in classes:
        log(f"주의: '{NONE}'(빈손·배경) 사진이 없습니다. 모르는 물건을 거르는 힘이 약해집니다.")
    meta = json.loads((data_dir / "items.json").read_text(encoding="utf-8")) if (data_dir / "items.json").exists() else {}
    t0 = time.perf_counter()
    imgs = [_read(f) for _, _, f in files]
    X = embed(imgs)
    Xf = embed([cv2.flip(im, 1) for im in imgs])                     # 좌우 뒤집기로 두 배
    y = np.array([classes.index(c) for c, _, _ in files])
    sess = np.array([f"{c}/{s}" for c, s, _ in files])
    log(f"사진 {len(files)}장, 물건 {len(items)}개 + {'없음' if NONE in classes else '-'}, 특징 추출 {time.perf_counter() - t0:.0f}초")

    # 검증: 물건마다 회차 하나씩을 빼고 학습 → 뺀 회차로 시험 (같은 순간 사진끼리 섞이면 너무 쉬워서)
    report, confusions = {}, {}
    correct = total = 0
    sims_val = []
    by_class = {c: sorted(set(s for s, cc in zip(sess, y) if classes[cc] == c)) for c in classes}
    for c in classes:
        if len(by_class[c]) < 2:
            continue
        for held in by_class[c]:
            tr = sess != held
            W, b = _fit(np.concatenate([X[tr], Xf[tr]]), np.concatenate([y[tr], y[tr]]), len(classes))
            te = sess == held
            p = _probs(X[te], W, b)
            pred = p.argmax(1)
            ok = pred == y[te]
            correct += ok.sum()
            total += te.sum()
            report.setdefault(c, [0, 0])
            report[c][0] += ok.sum()
            report[c][1] += te.sum()
            for k in pred[~ok]:
                confusions[(c, classes[k])] = confusions.get((c, classes[k]), 0) + 1
            protos = np.stack([X[tr][y[tr] == k].mean(0) for k in range(len(classes))])
            protos /= np.linalg.norm(protos, axis=1, keepdims=True)
            sims_val += list((X[te] @ protos[y[te][0]]))
    W, b = _fit(np.concatenate([X, Xf]), np.concatenate([y, y]), len(classes))
    protos = np.stack([X[y == k].mean(0) for k in range(len(classes))])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    # 처음 보는 회차에서도 자기 물건과의 유사도가 이 정도는 나온다 → 그보다 훨씬 낮으면 모르는 물건
    sim_min = float(np.percentile(sims_val, 3)) * 0.95 if sims_val else 0.0
    model = {"classes": classes, "W": W, "b": b, "protos": protos, "sim_min": sim_min, "backbone": BACKBONE,
             "materials": {c: meta.get(c, {}).get("material", DEFAULT_MATERIAL.get(c, "")) for c in items},
             "aliases": {c: meta.get(c, {}).get("aliases", []) for c in items},
             "n": {c: int((y == classes.index(c)).sum()) for c in classes},
             "val_acc": float(correct / total) if total else None,
             "val": {c: [int(a), int(t)] for c, (a, t) in report.items()},
             "confusions": {f"{a}→{p}": n for (a, p), n in sorted(confusions.items(), key=lambda kv: -kv[1])},
             "built": time.strftime("%Y-%m-%d %H:%M")}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, out)
    reload()
    return model


# ------------------------------------------------------------------ 인식

_model: dict | None = None
_mtime = 0.0


def reload():
    global _model, _mtime
    _model, _mtime = None, 0.0


def model() -> dict | None:
    """학습된 등록 인식기 (없으면 None). 파일이 바뀌면 다시 읽는다."""
    global _model, _mtime
    try:
        m = MODEL_PATH.stat().st_mtime
    except OSError:
        return None
    if _model is None or m != _mtime:
        _model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        _mtime = m
    return _model


def material_of(name: str) -> str:
    """등록한 물건의 재질. data/items/items.json을 고치면 다시 학습하지 않아도 바로 반영된다."""
    try:
        meta = json.loads((DATA_DIR / "items.json").read_text(encoding="utf-8"))
        if meta.get(name, {}).get("material"):
            return meta[name]["material"]
    except (OSError, ValueError, AttributeError):
        pass
    m = model()
    return (m or {}).get("materials", {}).get(name, "") or DEFAULT_MATERIAL.get(name, "")


def guide_of(name: str) -> str:
    """items.json에 적어 둔 안내 이름 (예: 페트병 → "투명 페트병"). 없으면 빈 문자열."""
    try:
        meta = json.loads((DATA_DIR / "items.json").read_text(encoding="utf-8"))
        return str(meta.get(name, {}).get("guide", "") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def available() -> bool:
    return model() is not None


def registered() -> list[str]:
    m = model()
    return [c for c in m["classes"] if c not in REJECT] if m else []


def predict(frames: list[np.ndarray], boxes: list[tuple | None]) -> ItemResult | None:
    """여러 프레임을 평균해서 등록 물건 중 무엇인지. 인식기가 없으면 None."""
    m = model()
    if m is None or not frames:
        return None
    t0 = time.perf_counter()
    X = embed([item_crop(f, b) for f, b in zip(frames, boxes)])
    p = _probs(X, m["W"], m["b"]).mean(0)
    order = np.argsort(-p)
    k1, k2 = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
    name, prob, margin = m["classes"][k1], float(p[k1]), float(p[k1] - p[k2]) if len(order) > 1 else 1.0
    sim = float((X @ m["protos"][k1]).mean())
    reason = ""
    if name in REJECT:
        reason = "빈손·배경" if name == NONE else "등록하지 않은 물건(기타)"
    elif prob < P_MIN or margin < MARGIN_MIN:
        reason = f"확률 {prob:.2f}, 1·2위 차 {margin:.2f}"
    elif sim < m["sim_min"]:
        reason = f"등록 사진과 달라 보임 (유사도 {sim:.2f} < {m['sim_min']:.2f})"
    return ItemResult(name, prob, margin, sim, reason == "", material_of(name), m["classes"][k2],
                      int((time.perf_counter() - t0) * 1000), reason)
