"""train_waste.py 내용을 그대로 담은 train_model.ipynb를 만든다 (코드가 한 곳에서만 관리되게)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
code = (HERE / "train_waste.py").read_text(encoding="utf-8")
mask_code = (HERE / "make_masks.py").read_text(encoding="utf-8")
tb_code = (HERE / "export_trashbusters.py").read_text(encoding="utf-8")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def py(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# 분리배출 재질 분류 – TrashNet 전이학습 (ResNet18 vs MobileNetV2)

생활 지원 리치 · 분리배출 안내 기능의 CNN 학습 노트북. **런타임 → 런타임 유형 변경 → GPU(T4)** 로 실행한다.

순서: 데이터 준비 → 학습 코드 저장 → ResNet18·MobileNetV2 학습 → 비교표·그래프·혼동행렬 → (선택) 웹캠 사진 평가·미세조정 → 가중치 다운로드

- 데이터: [TrashNet](https://github.com/garythung/trashnet) 리사이즈 버전, 6클래스 2,527장
- 분할: 클래스 비율 유지 70/15/15, 시드 42
- 증강: 랜덤 크롭, 뒤집기, 회전, 밝기·대비·채도, 블러, 일부 가리기 (흰 배경 사진 ↔ 손에 든 웹캠 사진 차이를 줄이기 위해)
- 불균형: trash가 적어서 클래스 가중치(빈도의 역수) 적용
"""),
    py("!nvidia-smi -L || echo 'GPU 없음 (CPU로도 되지만 느림)'"),
    md("## 1. 데이터 준비"),
    py("""
!git clone --depth 1 https://github.com/garythung/trashnet.git
!mkdir -p data && unzip -q -o trashnet/data/dataset-resized.zip -d data && rm -rf data/__MACOSX
!find data -name '.DS_Store' -delete
!for d in data/dataset-resized/*/; do echo "$d $(ls $d | wc -l)"; done
"""),
    md("## 2. 학습 코드 (로컬의 training/train_waste.py와 같은 내용)"),
    py("%%writefile train_waste.py\n" + code),
    md("""
## 3. (선택) 웹캠 테스트 사진 올리기

PC에서 `collect_images.py`로 찍은 `data/webcam` 폴더를 `webcam.zip`으로 압축해 올린다.
압축 안 구조: `webcam/cardboard/*.jpg`, `webcam/glass/*.jpg` … 없으면 이 셀은 건너뛴다.
"""),
    py("""
import os
WEBCAM = ""
try:
    from google.colab import files
    up = files.upload()                      # webcam.zip 선택 (건너뛰려면 취소)
    for name in up:
        !unzip -q -o "$name" -d data
    WEBCAM = "data/webcam" if os.path.isdir("data/webcam") else ""
except Exception as e:
    print("업로드 건너뜀:", e)
print("웹캠 폴더:", WEBCAM or "(없음)")
"""),
    md("""
## 4. (권장) 웹캠 환경 차이 줄이기 – 배경 합성 + TrashBusters

TrashNet은 흰 판 위 사진이라 웹캠 앞에서 손에 든 물체를 잘 못 맞힌다.
작업 공간 측정: 흰 배경 테스트 0.895 → 학습에 없던 배경 위에 물체를 합성한 테스트 0.524.

1) `make_masks.py`: TrashNet 물체 마스크(GrabCut) → 학습 때 무작위 배경 위에 붙인다 (`--mask-dir`, `--bg-dir`)
2) 배경 사진: 시연할 방을 웹캠으로 찍은 사진을 `backgrounds.zip`으로 올리면 가장 좋다(물체 없이 10~30장). 없으면 단색·그라데이션 배경
3) TrashBusters/combined (MIT, 6클래스 29,849장, 실제 환경 사진 포함)를 학습에 추가 (`--extra-data`), 그 테스트셋으로도 평가 (`--extra-test`)
"""),
    py("%%writefile make_masks.py\n" + mask_code),
    py("%%writefile export_trashbusters.py\n" + tb_code),
    py("!python make_masks.py --data data/dataset-resized --out masks --workers 4"),
    py("""
BG = ""
try:
    from google.colab import files
    up = files.upload()                      # backgrounds.zip (방 사진들). 건너뛰려면 취소
    for name in up:
        !mkdir -p backgrounds && unzip -q -o "$name" -d backgrounds
    BG = "--bg-dir backgrounds"
except Exception as e:
    print("배경 사진 업로드 건너뜀 (그라데이션 배경 사용):", e)
"""),
    py("""
USE_TRASHBUSTERS = True    # 약 2GB 다운로드. 끄려면 False
TB = ""
if USE_TRASHBUSTERS:
    !pip -q install datasets
    !python export_trashbusters.py --out trashbusters
    TB = "--extra-data trashbusters/train --extra-test trashbusters/test"
"""),
    md("## 5. 학습 (ResNet18 vs MobileNetV2, 같은 조건)"),
    py("""
WC = f"--webcam {WEBCAM}" if WEBCAM else ""
EP = 8 if TB else 15       # TrashBusters를 넣으면 데이터가 10배라 에폭을 줄인다
!python train_waste.py --data data/dataset-resized --arch resnet18 --epochs $EP --workers 2 --mask-dir masks $BG $TB $WC
"""),
    py("!python train_waste.py --data data/dataset-resized --arch mobilenet_v2 --epochs $EP --workers 2 --mask-dir masks $BG $TB $WC"),
    md("## 6. 두 모델 비교"),
    py("""
import json, pandas as pd
rows = []
for arch in ["resnet18", "mobilenet_v2"]:
    m = json.load(open(f"runs/{arch}/metrics.json"))
    rows.append({
        "모델": arch,
        "파라미터(M)": m["params_m"],
        "크기(MB)": m["model_mb"],
        "검증 정확도": round(m["best_val_acc"], 3),
        "테스트 정확도": round(m["test"]["accuracy"], 3),
        "테스트 macro F1": round(m["test"]["macro_f1"], 3),
        "trash recall": round(m["test"]["per_class"]["trash"]["recall"], 3),
        "웹캠 정확도": round(m["webcam"]["accuracy"], 3) if m["webcam"] else None,
        "TrashBusters 테스트": round(m["extra_test"]["accuracy"], 3) if m.get("extra_test") else None,
        "CPU 추론(ms/장, Colab CPU)": m["cpu_ms_per_image"],
        "학습 시간(분)": m["train_minutes"],
    })
pd.DataFrame(rows).set_index("모델")
"""),
    py("""
from IPython.display import Image, display
for arch in ["resnet18", "mobilenet_v2"]:
    print(arch)
    display(Image(f"runs/{arch}/history.png"))
    display(Image(f"runs/{arch}/confusion_test.png", width=420))
    if os.path.exists(f"runs/{arch}/confusion_webcam.png"):
        display(Image(f"runs/{arch}/confusion_webcam.png", width=420))
"""),
    py("""
# 클래스별 precision / recall / F1 (테스트셋)
for arch in ["resnet18", "mobilenet_v2"]:
    m = json.load(open(f"runs/{arch}/metrics.json"))
    df = pd.DataFrame(m["test"]["per_class"]).T[["precision", "recall", "f1-score", "support"]].round(3)
    print(arch); display(df)
"""),
    md("""
## 7. (선택) 웹캠 사진으로 미세조정 – 추가 전후 비교

웹캠 사진의 50%를 학습에 추가(4배 반복)하고, 나머지 50%로 전후를 비교한다.
같은 나머지 50%로 비교해야 공정하므로 '전' 모델도 같은 분할로 다시 평가한다.
"""),
    py("""
ARCH = "mobilenet_v2"   # 5번 결과를 보고 고른 모델
if WEBCAM:
    # 전: 웹캠 50% 평가용 분할로 평가
    !python train_waste.py --eval-only runs/$ARCH/waste_$ARCH.pth --webcam $WEBCAM --webcam-train-frac 0.5
    # 후: 웹캠 50%를 학습에 추가해 5에폭 미세조정
    !python train_waste.py --data data/dataset-resized --arch $ARCH --epochs 5 --init runs/$ARCH/waste_$ARCH.pth --webcam $WEBCAM --webcam-train-frac 0.5 --tag webcam_ft --mask-dir masks $BG
else:
    print("웹캠 사진이 없어 건너뜀")
"""),
    md("## 8. 가중치 다운로드 → PC의 `reachy_vision/models/`에 넣는다"),
    py("""
!cd runs && zip -q -r ../waste_runs.zip . && cd ..
from google.colab import files
files.download("waste_runs.zip")     # runs/<arch>/waste_<arch>.pth 와 그래프·지표 전부
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
(HERE / "train_model.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("train_model.ipynb 생성")
