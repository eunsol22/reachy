"""TrashNet 재질 분류 전이학습 (PyTorch / torchvision). Colab GPU와 Windows/Linux CPU 모두에서 동작.

    # 1) TrashNet만 학습
    python train_waste.py --data dataset-resized --arch resnet18 --epochs 15
    python train_waste.py --data dataset-resized --arch mobilenet_v2 --epochs 15

    # 2) 웹캠 테스트셋으로 평가만 (collect_images.py로 찍은 data/webcam)
    python train_waste.py --eval-only runs/resnet18/waste_resnet18.pth --webcam data/webcam

    # 배경 합성 증강 (make_masks.py로 마스크를 먼저 만든다) + 추가 데이터(TrashBusters 등)
    python train_waste.py --data dataset-resized --arch mobilenet_v2 --epochs 15 \
        --mask-dir masks --bg-dir backgrounds --extra-data trashbusters/train

    # 3) 웹캠 사진 일부(기본 50%)를 학습에 추가해 미세조정, 나머지 50%로 전후 비교
    python train_waste.py --data dataset-resized --arch resnet18 --epochs 5 \
        --init runs/resnet18/waste_resnet18.pth --webcam data/webcam --webcam-train-frac 0.5 --tag webcam_ft

출력 (runs/<arch>[_tag]/):
    waste_<arch>.pth      가중치 + 클래스 목록 + 전처리 정보 (추론용으로 이 파일 하나만 있으면 된다)
    metrics.json          정확도, 클래스별 precision/recall/F1, 추론 시간, 모델 크기, 학습 기록
    history.png           학습·검증 손실/정확도 그래프
    confusion_test.png    TrashNet 테스트 혼동행렬
    confusion_webcam.png  웹캠 테스트 혼동행렬 (웹캠 데이터가 있을 때)
    splits.json           train/val/test 파일 목록 (재현용)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------ 재현성·데이터 분할

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_images(root: Path) -> tuple[list[str], list[int]]:
    """root/<class>/*.jpg 구조에서 (경로, 라벨) 목록. 클래스 폴더가 없으면 건너뛴다."""
    paths, labels = [], []
    for ci, c in enumerate(CLASSES):
        d = root / c
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                paths.append(str(p))
                labels.append(ci)
    return paths, labels


def stratified_split(paths, labels, fracs=(0.7, 0.15, 0.15), seed=42):
    """클래스 비율을 유지해 train/val/test로 나눈다."""
    from sklearn.model_selection import train_test_split
    tr_p, rest_p, tr_y, rest_y = train_test_split(
        paths, labels, train_size=fracs[0], stratify=labels, random_state=seed)
    val_ratio = fracs[1] / (fracs[1] + fracs[2])
    va_p, te_p, va_y, te_y = train_test_split(
        rest_p, rest_y, train_size=val_ratio, stratify=rest_y, random_state=seed)
    return (tr_p, tr_y), (va_p, va_y), (te_p, te_y)


def webcam_split(root: Path, train_frac: float, seed=42):
    """웹캠 사진을 학습용/평가용으로 나눈다. train_frac=0이면 전부 평가용."""
    paths, labels = list_images(root)
    if not paths:
        return ([], []), ([], [])
    if train_frac <= 0:
        return ([], []), (paths, labels)
    from sklearn.model_selection import train_test_split
    # 클래스당 사진이 너무 적으면 stratify가 실패하므로 그때는 무작위로 나눈다.
    counts = np.bincount(labels, minlength=len(CLASSES))
    strat = labels if counts[counts > 0].min() >= 2 else None
    tr_p, te_p, tr_y, te_y = train_test_split(paths, labels, train_size=train_frac,
                                              stratify=strat, random_state=seed)
    return (tr_p, tr_y), (te_p, te_y)


# ------------------------------------------------------------------ 데이터셋·증강

def build_transforms(train: bool):
    """TrashNet(흰 배경, 정돈된 사진)과 웹캠(손에 든 물체, 조명·흔들림) 차이를 줄이기 위해 강하게 증강한다."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.4, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),   # 손가락에 가려지는 상황 흉내
        ])
    return transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class Compositor:
    """TrashNet 물체(마스크로 오린 것)를 다양한 배경 위에 붙인다. 흰 배경에만 맞춰지는 것을 막기 위한 증강.
    배경: --bg-dir의 사진(실내, 거리, 사용자 방 화면 등)에서 무작위로 자른 영역 또는 무작위 단색·그라데이션."""

    def __init__(self, mask_dir: str, bg_dir: str | None, prob: float = 0.6):
        self.mask_dir, self.prob = Path(mask_dir), prob
        self.bgs = sorted(p for p in Path(bg_dir).glob("*") if p.suffix.lower() in IMG_EXT) if bg_dir else []
        self._cache = {}

    def _background(self, size: int) -> np.ndarray:
        if self.bgs and random.random() < 0.85:
            p = random.choice(self.bgs)
            if p not in self._cache:
                self._cache[p] = np.array(Image.open(p).convert("RGB"))
            bg = self._cache[p]
            h, w = bg.shape[:2]
            s = random.randint(min(h, w) // 3, min(h, w))
            y, x = random.randint(0, h - s), random.randint(0, w - s)
            return np.array(Image.fromarray(bg[y:y + s, x:x + s]).resize((size, size)))
        c1, c2 = np.random.randint(0, 256, 3), np.random.randint(0, 256, 3)     # 그라데이션 배경
        t = np.linspace(0, 1, size)[:, None, None]
        return (c1 * (1 - t) + c2 * t).repeat(size, 1).astype(np.uint8)

    def __call__(self, path: str, img: Image.Image) -> Image.Image:
        if random.random() >= self.prob:
            return img
        mp = self.mask_dir / Path(path).parent.name / (Path(path).stem + ".png")
        if not mp.exists():
            return img
        obj = np.array(img)
        m = np.array(Image.open(mp).convert("L"))
        ys, xs = np.where(m > 127)
        if len(ys) < 100:
            return img
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        obj, m = obj[y0:y1, x0:x1], m[y0:y1, x0:x1]
        size = 384
        bg = self._background(size)
        scale = random.uniform(0.45, 0.95) * size / max(obj.shape[:2])
        ow, oh = max(8, int(obj.shape[1] * scale)), max(8, int(obj.shape[0] * scale))
        obj = np.array(Image.fromarray(obj).resize((ow, oh)))
        m = np.array(Image.fromarray(m).resize((ow, oh)).filter(ImageFilter.GaussianBlur(1.5))) / 255.0
        cx = int(size / 2 + random.uniform(-0.15, 0.15) * size)
        cy = int(size / 2 + random.uniform(-0.15, 0.15) * size)
        x, y = max(0, min(size - ow, cx - ow // 2)), max(0, min(size - oh, cy - oh // 2))
        region = bg[y:y + oh, x:x + ow].astype(np.float32)
        bg[y:y + oh, x:x + ow] = (obj * m[..., None] + region * (1 - m[..., None])).astype(np.uint8)
        return Image.fromarray(bg)


class ImageList(Dataset):
    def __init__(self, paths, labels, tf, compositor: Compositor | None = None):
        self.paths, self.labels, self.tf, self.comp = list(paths), list(labels), tf, compositor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.comp is not None:
            img = self.comp(self.paths[i], img)
        return self.tf(img), self.labels[i]


# ------------------------------------------------------------------ 모델

def build_model(arch: str, num_classes: int = len(CLASSES), pretrained: bool = True,
                pretrained_path: str | None = None) -> nn.Module:
    """ImageNet 사전학습 모델의 마지막 분류층만 6클래스로 바꾼다.
    pretrained_path: 인터넷으로 가중치를 못 받는 환경에서 미리 받아 둔 ImageNet state_dict 파일."""
    use_hub = pretrained and not pretrained_path
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if use_hub else None)
    elif arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2 if use_hub else None)
    else:
        raise ValueError(f"지원하지 않는 arch: {arch}")
    if pretrained and pretrained_path:
        m.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        print("ImageNet 가중치:", pretrained_path)
    if arch == "resnet18":
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def head_params(model: nn.Module, arch: str):
    return list((model.fc if arch == "resnet18" else model.classifier).parameters())


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


# ------------------------------------------------------------------ 학습·평가

def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(y)
    if not ys:
        return np.array([]), np.zeros((0, len(CLASSES)))
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def report(y, probs, title, out_png: Path | None):
    """정확도, 클래스별 precision/recall/F1, 혼동행렬."""
    from sklearn.metrics import classification_report, confusion_matrix
    if len(y) == 0:
        return None
    pred = probs.argmax(1)
    labels = list(range(len(CLASSES)))
    rep = classification_report(y, pred, labels=labels, target_names=CLASSES,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    print(f"\n[{title}] 정확도 {rep['accuracy']:.3f} (n={len(y)})")
    print(classification_report(y, pred, labels=labels, target_names=CLASSES, digits=3, zero_division=0))
    if out_png is not None:
        plot_confusion(cm, f"{title} (acc {rep['accuracy']:.3f})", out_png)
    return {"accuracy": rep["accuracy"], "n": int(len(y)), "per_class": {c: rep[c] for c in CLASSES},
            "macro_f1": rep["macro avg"]["f1-score"], "confusion": cm.tolist()}


def plot_confusion(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(ep, hist["train_loss"], label="train")
    axes[0].plot(ep, hist["val_loss"], label="val")
    axes[0].set_title("loss")
    axes[1].plot(ep, hist["train_acc"], label="train")
    axes[1].plot(ep, hist["val_acc"], label="val")
    axes[1].set_title("accuracy")
    for a in axes:
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cpu_inference_ms(model, runs=30) -> float:
    """CPU에서 이미지 1장 추론 시간 (ms). 시연 PC 기준을 보려면 그 PC에서 --eval-only로 다시 잰다."""
    m = model.to("cpu").eval()
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            m(x)
    return (time.perf_counter() - t0) / runs * 1000


def loader(paths, labels, train, batch, workers, compositor=None):
    return DataLoader(ImageList(paths, labels, build_transforms(train), compositor if train else None),
                      batch_size=batch, shuffle=train, num_workers=workers, pin_memory=torch.cuda.is_available())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset-resized", help="TrashNet 폴더 (클래스별 하위 폴더)")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v2"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="분류층 학습률 (백본은 1/10)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tag", default="", help="출력 폴더 이름 뒤에 붙일 말 (예: webcam_ft)")
    ap.add_argument("--init", help="이어서 학습할 체크포인트 (미세조정)")
    ap.add_argument("--webcam", help="웹캠 사진 폴더 (data/webcam). 있으면 웹캠 정확도를 따로 보고")
    ap.add_argument("--webcam-train-frac", type=float, default=0.0, help="웹캠 사진 중 학습에 추가할 비율")
    ap.add_argument("--webcam-repeat", type=int, default=4, help="웹캠 학습 사진을 몇 번 반복해 넣을지 (오버샘플링)")
    ap.add_argument("--eval-only", help="체크포인트 평가만")
    ap.add_argument("--threads", type=int, default=0, help="CPU 스레드 수 (0이면 기본)")
    ap.add_argument("--pretrained-path", help="ImageNet 가중치 파일 (인터넷으로 못 받을 때)")
    ap.add_argument("--mask-dir", help="make_masks.py가 만든 TrashNet 물체 마스크 폴더 (배경 합성 증강)")
    ap.add_argument("--bg-dir", help="배경 사진 폴더 (없으면 단색·그라데이션 배경)")
    ap.add_argument("--bg-prob", type=float, default=0.6, help="학습 사진 중 배경을 바꾸는 비율")
    ap.add_argument("--extra-test", help="추가로 정확도를 볼 테스트 폴더 (예: trashbusters/test)")
    ap.add_argument("--extra-data", nargs="*", default=[],
                    help="학습에만 추가할 폴더들 (클래스별 하위 폴더). 예: TrashBusters를 export_trashbusters.py로 저장한 폴더")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    wc_train, wc_test = webcam_split(Path(args.webcam), args.webcam_train_frac, args.seed) if args.webcam else (([], []), ([], []))

    # ---------------- 평가만
    if args.eval_only:
        model, ckpt = load_checkpoint(args.eval_only, device)
        out = Path(args.eval_only).parent
        res = {"arch": ckpt["arch"], "cpu_ms": round(cpu_inference_ms(model), 1)}
        model.to(device)
        if wc_test[0]:
            y, p = predict(model, loader(*wc_test, False, args.batch, args.workers), device)
            res["webcam"] = report(y, p, f"{ckpt['arch']} webcam", out / "confusion_webcam_eval.png")
        print(json.dumps({k: v for k, v in res.items() if k != "webcam"}, indent=2))
        return

    # ---------------- 데이터
    paths, labels = list_images(Path(args.data))
    if not paths:
        raise SystemExit(f"이미지를 찾지 못했습니다: {args.data}/<{'|'.join(CLASSES)}>/*.jpg")
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = stratified_split(paths, labels, seed=args.seed)
    for extra in args.extra_data:
        ep, ey = list_images(Path(extra))
        tr_p, tr_y = tr_p + ep, tr_y + ey
        print(f"추가 학습 데이터 {extra}: {len(ep)}장")
    if wc_train[0]:
        tr_p = tr_p + wc_train[0] * args.webcam_repeat
        tr_y = tr_y + wc_train[1] * args.webcam_repeat
    counts = np.bincount(tr_y, minlength=len(CLASSES))
    print("train/val/test:", len(tr_p), len(va_p), len(te_p), "| train 클래스별:", dict(zip(CLASSES, counts.tolist())))
    print("웹캠 학습/평가:", len(wc_train[0]), len(wc_test[0]))

    out = Path(args.out) / (args.arch + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"train": tr_p, "val": va_p, "test": te_p, "webcam_train": wc_train[0], "webcam_test": wc_test[0]},
              open(out / "splits.json", "w"), ensure_ascii=False)

    comp = Compositor(args.mask_dir, args.bg_dir, args.bg_prob) if args.mask_dir else None
    if comp:
        print(f"배경 합성 증강: 마스크 {args.mask_dir}, 배경 {len(comp.bgs)}장, 비율 {args.bg_prob}")
    tr_loader = loader(tr_p, tr_y, True, args.batch, args.workers, comp)
    va_loader = loader(va_p, va_y, False, args.batch, args.workers)
    te_loader = loader(te_p, te_y, False, args.batch, args.workers)

    # ---------------- 모델·손실·최적화
    model = build_model(args.arch, pretrained_path=args.pretrained_path).to(device)
    if args.init:
        init_model, _ = load_checkpoint(args.init, device)
        model.load_state_dict(init_model.state_dict())
        print("초기 가중치:", args.init)
    # trash가 다른 클래스의 1/4 수준이라 클래스 가중치(빈도의 역수)를 준다.
    weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.1)
    print("클래스 가중치:", dict(zip(CLASSES, weights.numpy().round(2).tolist())))
    head = head_params(model, args.arch)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    lr = args.lr * (0.3 if args.init else 1.0)
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": lr * 0.1}, {"params": head, "lr": lr}],
                                  weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best_acc, best_state = -1.0, None
    plain_ce = nn.CrossEntropyLoss()
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, tr_loader, criterion, device, optimizer)
        vl, va = run_epoch(model, va_loader, plain_ce, device)
        scheduler.step()
        for k, v in zip(hist, [tl, ta, vl, va]):
            hist[k].append(round(v, 4))
        mark = ""
        if va > best_acc:
            best_acc, best_state, mark = va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, " *"
        print(f"epoch {ep:2d}/{args.epochs}  train {tl:.3f}/{ta:.3f}  val {vl:.3f}/{va:.3f}  ({time.time() - t0:.0f}s){mark}", flush=True)

    model.load_state_dict(best_state)
    plot_history(hist, out / "history.png")

    # ---------------- 평가
    y, p = predict(model, te_loader, device)
    test = report(y, p, f"{args.arch} TrashNet test", out / "confusion_test.png")
    webcam = None
    if wc_test[0]:
        y, p = predict(model, loader(*wc_test, False, args.batch, args.workers), device)
        webcam = report(y, p, f"{args.arch} webcam test", out / "confusion_webcam.png")

    extra = None
    if args.extra_test:
        ep, ey = list_images(Path(args.extra_test))
        if ep:
            y, p = predict(model, loader(ep, ey, False, args.batch, args.workers), device)
            extra = report(y, p, f"{args.arch} extra test", out / "confusion_extra.png")

    ckpt_path = out / f"waste_{args.arch}.pth"
    torch.save({"arch": args.arch, "classes": CLASSES, "state_dict": best_state, "img_size": IMG_SIZE,
                "mean": MEAN, "std": STD, "val_acc": best_acc,
                "test_acc": test["accuracy"], "webcam_acc": webcam["accuracy"] if webcam else None}, ckpt_path)
    metrics = {
        "arch": args.arch, "tag": args.tag, "epochs": args.epochs, "seed": args.seed, "device": device,
        "augment": {"composite": bool(args.mask_dir), "bg_images": len(comp.bgs) if comp else 0,
                    "bg_prob": args.bg_prob if comp else 0, "extra_data": args.extra_data},
        "train_minutes": round((time.time() - t_start) / 60, 1),
        "best_val_acc": best_acc, "test": test, "webcam": webcam, "extra_test": extra,
        "cpu_ms_per_image": round(cpu_inference_ms(model), 1),
        "model_mb": round(os.path.getsize(ckpt_path) / 1e6, 1),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "history": hist,
    }
    json.dump(metrics, open(out / "metrics.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n저장: {ckpt_path}  ({metrics['model_mb']} MB, CPU {metrics['cpu_ms_per_image']} ms/장)")


if __name__ == "__main__":
    main()
