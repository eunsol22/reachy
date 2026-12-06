# 시연판 검증 기록

## 공통 분리배출과 전이학습 보완판

- 분리배출은 첨부된 2018년 환경부 안내서에서 확인한 품목사전과 현재 공통 기준을 함께 사용합니다. 자주 묻는 항목과 수거 방식이 변경된 항목은 최신 자료를 우선 적용합니다. 전용 봉투나 수거처만 확인이 필요한 경우 그 절차를 따로 말합니다. [현행 분리수거 지침](https://www.wasteguide.or.kr/front/bbsList.do?bbsId=BBS_0003)
- YOLO11s 분류기의 ImageNet 특징 추출기를 고정한 채 로지스틱 분류층을 학습했습니다. 캔, 종이팩, 컵, 상자, 플라스틱병, 유리병과 기타 물체의 원본 예시 440개를 사용하고 방향 변화를 추가했습니다. TACO 검증은 사진 ID를 기준으로 학습과 나눴습니다. 실제 시연 사진과 배경에 따라 성능은 달라질 수 있습니다. [TACO 원본](https://github.com/pedropro/TACO) · [TrashNet 원본](https://github.com/garythung/trashnet)
- 첨부 화면에서 가위가 나온 웹캠 영역을 재생했을 때 이름 질문에는 “가위예요”, 분리배출 질문에는 날을 감싸는 방법과 재질에 따른 조건이 나왔습니다.

같은 사진을 시연 화면처럼 가운데에 배치하고, 공개 사진 하나마다 위치와 밝기를 조금씩 바꾼 세 프레임을 동일하게 넣었습니다. 기존판은 새 분류층만 끄고 비교했습니다. Open Images 56장은 이 분류층 학습에 사용하지 않았습니다. TACO 58개 품목은 학습 사진과 사진 ID를 기준으로 나눈 개발 검증 표본입니다.

| 비교 품목 | 기존판 정답 | 보완판 정답 |
| --- | ---: | ---: |
| 상자 12개 | 0 | 10 |
| 캔 20개 | 5 | 12 |
| 컵·머그컵 31개 | 15 | 22 |
| 종이팩 6개 | 0 | 1 |
| 병 29개 | 3 | 4 |
| 전체 114개 | 23 | 49 |

지원 범위 밖의 물건 16개는 전체에 포함했습니다. 전체 오답은 9개에서 8개로 줄었습니다. 병과 종이팩은 이 표본에서 기권이 잦았고, 캔도 오인식과 기권이 있었습니다. Open Images만 따로 보면 정답은 20개에서 29개였습니다. [사진별 정답·기권·처리 시간](verification_transfer.csv)

분류층을 훈련할 때는 프로젝트 루트에서 아래 명령을 사용합니다. 훈련에 쓰는 scikit-learn과 공개 이미지 다운로드는 앱 실행 시 필요하지 않습니다.

```powershell
python tools/train_container_head.py .training-cache --trashnet .\dataset-resized.zip --output models\container_head.npz
python tools/compare_container_head.py "$env:TEMP/reachy_suji_openimages" --limit-per-label 8 --taco-cache .training-cache --output .\comparison.csv
```

## 생활용품 인식 보완판

사용자가 보여 준 화면에서 웹캠 영역만 꺼내 시각 인식과 분리배출 질의를 각각 재생했습니다. 둘 다 가위로 인식했습니다. 카메라를 직접 촬영하는 대신 제공된 화면에서 동일 장면을 재현한 결과입니다.

TrashNet에서 전체 모양을 확인할 수 있는 투명 음료 페트병, 유리병, 캔 사진을 골라 같은 인식기에 입력했습니다. 일부 캔은 눌리거나 비스듬히 놓인 상태였습니다.

| 표본 | 결과 |
| --- | --- |
| 투명 생수 페트병 8장 | 페트병 5장, 병 2장, 기권 1장 |
| 유리병 17장 | 병 7장, 기권 10장, 페트병 오인식 0장 |
| 캔 11장 | 캔 1장, 다른 이름 3장, 기권 7장 |

공개 자료의 제한된 표본이므로 시연용 실물의 인식률은 리허설에서 확인할 수 있습니다. [TrashNet 원본](https://github.com/garythung/trashnet) · [사진별 결과](verification_containers.csv)

## 초판 시험 범위

첨부 프로젝트의 YOLO11s 가중치를 사용했습니다. 화면 용어는 수지구 분리배출 안내와 연결할 수 있는 가위와 우산으로 제한했습니다. 책은 개발 시험에서 기권이 잦았고, 머그컵과 텀블러는 모델이 재질이나 세부 품목을 안정적으로 구분하기 어려워 이름으로 묻는 경로에서 안내합니다.

공개 사진의 정답 박스를 기준으로 물건을 화면 중앙에 둔 장면을 만들었습니다. 사진마다 거리, 위치, 밝기를 조금씩 바꾼 세 프레임을 만들고 실제 서비스 함수를 한 번 실행했습니다. 표본 수는 프레임 수가 아닌 원본 사진 수입니다. 튜닝 과정에서 이 두 데이터셋의 일부 결과를 비교했습니다. 수치는 참가자의 실물이나 별도 맹검 현장 정확도를 뜻하지 않습니다.

## 초판 공개 사진 결과

| 품목 | Open Images 정답 / 표본 | COCO 정답 / 표본 | 합계 | 기권 |
| --- | ---: | ---: | ---: | ---: |
| 가위 | 1 / 1 | 11 / 16 | 12 / 17 | 5 |
| 우산 | 6 / 8 | 13 / 21 | 19 / 29 | 10 |

지원 품목에서 잘못된 이름을 말한 사례는 0건이었습니다. 목록 밖 표본은 274장 모두 기권했습니다. 머그컵 15장, 커피 컵 24장, 병 24장, 캔 15장, 의류 24장이 포함됐습니다. 수업 시연에서는 손잡이와 날이 분명한 가위를 먼저 보여 주고, 우산은 살과 천의 윤곽이 보이게 펴서 보여 주는 순서를 권합니다.

모델을 미리 준비한 뒤 CPU로 세 프레임을 처리한 시간은 Open Images에서 중앙값 432ms, 95백분위 608ms였고, COCO에서는 중앙값 420ms, 95백분위 593ms였습니다. 카메라에서 사진을 수집하는 시간, 프로세스 시작, 음성 재생 시간은 이 수치에 포함되지 않습니다. [Open Images 개별 결과](verification_openimages.csv) · [COCO 개별 결과](verification_coco.csv)

## 초판 실행 경로 확인

- 이름만 응답, 미지원 물건, 화면이 어두운 경우, 여러 물건, 프레임 간 이름 불일치, 오래된 카메라 프레임, 명시 품목 우선 처리, 수지구 답변과 팀 통합 인터페이스를 테스트했습니다. 새 테스트 10개와 기존 v10 회귀 검사를 통과했습니다.
- Windows에서 DirectShow 웹캠 640×480 프레임을 확인했습니다. 공개 가위 사진으로 프로그램을 실행했을 때 Windows 기본 음성 장치에 `가위예요.`가 전달됐습니다. 별도의 머그컵 사진으로 실행했을 때는 이름 대신 다시 보여 달라는 응답이 나왔습니다.
- 실물 사진을 대신한 공개 가위 사진과 이름 질문 양쪽에서 분리배출 응답, MuJoCo 고개 움직임, 정상 파형을 가진 한국어 WAV를 확인했습니다. 가위 안내 음성의 재생 길이는 9.8초였습니다.

## 재현 명령

프로젝트 폴더에서 실행합니다. 첫 두 명령만 공개 파일을 내려받습니다. 평가 이미지와 파일은 실행자가 지정한 임시 폴더에 저장됩니다.

```powershell
python tools/fetch_eval_images.py "$env:TEMP/reachy_suji_openimages"
python tools/fetch_eval_images.py "$env:TEMP/reachy_suji_coco" --coco
python tools/eval_demo.py "$env:TEMP/reachy_suji_openimages" --output "$env:TEMP/reachy_suji_openimages.csv"
python tools/eval_demo.py "$env:TEMP/reachy_suji_coco" --output "$env:TEMP/reachy_suji_coco.csv"
python tools/test_demo.py
python tools/smoke_sim.py
```

생활용품 보완판의 병과 캔 시험은 TrashNet의 `dataset-resized.zip`을 받은 뒤 다음과 같이 실행합니다.

```powershell
python tools/eval_containers.py "$env:TEMP/dataset-resized.zip" --output "$env:TEMP/reachy_containers.csv"
```

공개 이미지의 원본 주소는 일부 만료될 수 있습니다. 검증에는 내려받을 수 있는 표본을 사용했습니다. [Open Images 다운로드](https://storage.googleapis.com/openimages/web/download_v7.html) · [COCO 공식 데이터](https://cocodataset.org/dataset/download.htm)
