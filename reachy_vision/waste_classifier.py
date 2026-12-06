"""재질 분류 CNN (TrashNet 6클래스, torchvision 전이학습 모델) 로딩·전처리·분류.

가중치는 training/train_waste.py(또는 train_model.ipynb)가 만든 waste_<arch>.pth 하나면 된다.
웹캠 화면 전체를 넣으면 사람·배경이 섞이므로, 물체 박스(YOLO 결과)를 잘라서 분류한다.
박스가 없으면 화면 가운데 정사각형을 잘라서 분류한다(물체를 카메라 정면에 들고 있다고 가정).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent / "models"
# 기본은 두 모델 앙상블(확률 평균). 작업 공간 평가 (TrashNet 흰 배경 / 학습에 없던 배경 합성 / 실제 페트병 화면):
#   TrashNet만 학습      0.895 / 0.524 / 결합 후 플라스틱 0.67
#   배경 합성 학습        0.837 / 0.663 / 결합 후 유리 0.47 (오답, 투명 페트병을 유리로 봄)
#   두 모델 앙상블        0.863 / 0.608 / 결합 후 플라스틱 0.58
# Colab·웹캠 미세조정으로 새 모델을 만들면 --weights 그 파일 하나만 쓰거나 쉼표로 여러 개를 준다.
DEFAULT_WEIGHTS = "waste_mobilenet_v2_composite.pth,waste_mobilenet_v2_trashnet.pth"

MATERIAL_KO = {
    "cardboard": "골판지 상자", "glass": "유리", "metal": "금속",
    "paper": "종이", "plastic": "플라스틱", "trash": "일반 쓰레기",
}

BOX_MARGIN = 0.15        # 박스를 사방으로 15% 넓혀서 자른다 (물체 가장자리 포함)
CENTER_CROP = 0.6        # 박스가 없을 때 화면 짧은 변의 60% 정사각형을 가운데에서 자른다


@dataclass
class MaterialResult:
    top: list[tuple[str, float]]        # [(클래스, 확률)] 높은 순 전체
    probs: dict[str, float]
    crop_mode: str                      # "box" / "center"
    frames: int = 1

    @property
    def top1(self) -> tuple[str, float]:
        return self.top[0]

    @property
    def top2(self) -> tuple[str, float]:
        return self.top[1]

    @property
    def margin(self) -> float:
        return self.top[0][1] - self.top[1][1]

    def to_dict(self) -> dict:
        return {
            "top1": {"class": self.top[0][0], "ko": MATERIAL_KO[self.top[0][0]], "prob": round(self.top[0][1], 3)},
            "top2": {"class": self.top[1][0], "ko": MATERIAL_KO[self.top[1][0]], "prob": round(self.top[1][1], 3)},
            "probs": {k: round(v, 3) for k, v in self.probs.items()},
            "crop_mode": self.crop_mode,
            "frames": self.frames,
        }


def crop_region(frame_shape, box=None) -> tuple[tuple[int, int, int, int], str]:
    """분류기에 넣을 영역 좌표 (x1, y1, x2, y2)와 방식("box"/"center")."""
    h, w = frame_shape[:2]
    if box is not None:
        x1, y1, x2, y2 = box
        # 정사각형에 가깝게 만들고 여백을 준다 (학습 때 CenterCrop과 비율을 맞추기 위해)
        side = max(x2 - x1, y2 - y1) * (1 + 2 * BOX_MARGIN)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        x1, x2 = int(max(0, cx - side / 2)), int(min(w, cx + side / 2))
        y1, y2 = int(max(0, cy - side / 2)), int(min(h, cy + side / 2))
        if x2 - x1 >= 16 and y2 - y1 >= 16:
            return (x1, y1, x2, y2), "box"
    side = int(min(h, w) * CENTER_CROP)
    y1, x1 = (h - side) // 2, (w - side) // 2
    return (x1, y1, x1 + side, y1 + side), "center"


def crop_for_classification(frame: np.ndarray, box=None) -> tuple[np.ndarray, str]:
    """분류기에 넣을 영역을 잘라 반환. collect_images.py도 같은 함수로 잘라 저장한다."""
    (x1, y1, x2, y2), mode = crop_region(frame.shape, box)
    return frame[y1:y2, x1:x2], mode


class _OneModel:
    def __init__(self, path: Path, device: str):
        import torch
        import torch.nn as nn
        from torchvision import models, transforms
        ckpt = torch.load(path, map_location=device, weights_only=False)
        arch, classes = ckpt["arch"], ckpt["classes"]
        if arch == "resnet18":
            m = models.resnet18(weights=None)
            m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, len(classes)))
        elif arch == "mobilenet_v2":
            m = models.mobilenet_v2(weights=None)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(classes))
        else:
            raise ValueError(f"모르는 arch: {arch}")
        m.load_state_dict(ckpt["state_dict"])
        self.model, self.arch, self.classes, self.path = m.to(device).eval(), arch, list(classes), path
        size = ckpt.get("img_size", 224)
        self.tf = transforms.Compose([
            transforms.Resize(int(size * 1.14)), transforms.CenterCrop(size), transforms.ToTensor(),
            transforms.Normalize(ckpt.get("mean", [0.485, 0.456, 0.406]), ckpt.get("std", [0.229, 0.224, 0.225])),
        ])
        self.info = {k: ckpt.get(k) for k in ("val_acc", "test_acc", "webcam_acc")}


class WasteClassifier:
    """weights: 파일 하나 또는 쉼표로 구분한 여러 파일(앙상블, 확률 평균)."""

    def __init__(self, weights: str | list[str] = DEFAULT_WEIGHTS, device: str = "cpu"):
        import torch
        names = weights if isinstance(weights, (list, tuple)) else [w.strip() for w in str(weights).split(",") if w.strip()]
        paths = []
        for w in names:
            path = Path(w)
            if not path.is_absolute() and path.parent == Path("."):
                path = MODEL_DIR / path.name
            if not path.exists():
                raise FileNotFoundError(f"분류 모델 파일이 없습니다: {path}\n"
                                        f"models 폴더에 waste_*.pth를 넣거나 --weights로 파일을 지정하세요.")
            paths.append(path)
        self.models = [_OneModel(p, device) for p in paths]
        if len({tuple(m.classes) for m in self.models}) != 1:
            raise ValueError("앙상블 모델들의 클래스 목록이 다릅니다.")
        self.torch = torch
        self.device = device
        first = self.models[0]
        self.arch = "+".join(m.arch for m in self.models)
        self.classes = first.classes
        self.path = first.path
        self.info = first.info
        self.classify_crops([np.zeros((64, 64, 3), np.uint8)])   # 워밍업

    @property
    def name(self) -> str:
        return " + ".join(m.path.name for m in self.models)

    def classify_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        """잘라 둔 이미지들의 클래스 확률 (N, 6). 앙상블이면 모델들의 확률 평균.
        전처리는 학습 평가 때와 똑같이 torchvision으로 (OpenCV로 크기를 바꾸면 정확도가 약 1%p 떨어졌다)."""
        rgbs = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
        out = None
        with self.torch.no_grad():
            for m in self.models:
                x = self.torch.stack([m.tf(im) for im in rgbs]).to(self.device)
                p = self.torch.softmax(m.model(x), 1).cpu().numpy()
                out = p if out is None else out + p
        return out / len(self.models)

    def classify(self, frames, boxes=None) -> MaterialResult:
        """프레임 1장 또는 여러 장. boxes는 프레임별 물체 박스(없으면 None). 여러 장이면 확률을 평균낸다."""
        if isinstance(frames, np.ndarray):
            frames = [frames]
        boxes = boxes if boxes is not None else [None] * len(frames)
        crops, modes = zip(*(crop_for_classification(f, b) for f, b in zip(frames, boxes)))
        probs = self.classify_crops(list(crops)).mean(0)
        order = np.argsort(-probs)
        top = [(self.classes[i], float(probs[i])) for i in order]
        mode = "box" if modes.count("box") >= len(modes) / 2 else "center"
        return MaterialResult(top, {c: float(p) for c, p in zip(self.classes, probs)}, mode, len(frames))
