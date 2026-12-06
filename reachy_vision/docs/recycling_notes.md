> 이전 버전(v1~v6)의 개발 기록이다. 보고서에 실험 과정·결과를 쓸 때 참고한다. 여기 나오는 rstep·step·run_*_demo 스크립트는 v7에서 demo.py와 tools/로 정리되어 없어졌으니, 실행 방법은 맨 위 README.md를 따른다.

# 분리배출 안내 (생활 지원 리치 – 추가 기능)

사용자가 웹캠에 버릴 물건을 보여 주며 "이거 어떻게 버려?"라고 물으면, 직접 전이학습한 CNN이 재질을 분류하고, YOLO 결과와 합쳐 품목을 추정한 뒤, 분리배출 가이드라인에서 해당 내용을 검색해 근거 있는 배출 방법을 리치가 안내한다.

```
프레임(최근 1초, 최대 6장) → YOLO 탐지·투표(시각 인식 기능의 탐지기 공유) → 물체 박스를 잘라 CNN 재질 분류(확률 평균)
 → item_rules로 품목 추정 → 가이드라인 검색(임베딩 / TF-IDF) → 검색된 청크를 근거로 LLM이 말하듯 2~3문장
 → 근거 검증 (실패하면 사람이 다듬어 둔 '답변 카드'로)
동작: thinking(분석) → antenna_wiggle(검색) → nod(안내) / tilt(실패·애매함) → look_front
```

## 파일 구성

| 파일 | 역할 |
|---|---|
| `training/train_waste.py` | TrashNet 전이학습·평가 (ResNet18 / MobileNetV2). Colab GPU와 PC CPU 모두 동작 |
| `training/train_model.ipynb` | Colab 노트북. `train_waste.py` 내용을 그대로 담고 있다(`make_notebook.py`로 생성) |
| `collect_images.py` | 웹캠 테스트셋 촬영. 분류기가 실제로 보는 영역을 그대로 잘라 저장 |
| `waste_classifier.py` | 분류 모델 로딩, 자르기(물체 박스 또는 가운데), 전처리, 분류(top-2, 여러 장 평균) |
| `item_rules.py` | YOLO + 재질 → 품목 규칙 표, 검색 키워드 |
| `pdf_processor.py` | PDF 텍스트 추출·품질 확인, 품목 단위 청크(`guide_chunks.json`, 페이지 번호 포함) |
| `rag_retriever.py` | 임베딩(ko-sroberta) / TF-IDF 인덱스 생성·저장·검색, 검색 정확도 비교(`--eval`) |
| `answer_generator.py` | Ollama 채팅 호출(모델 자동 선택), 시스템 프롬프트 + 예시 대화, 답 검증, TTS용 후처리, 카드 대체 경로 |
| `answer_cards.py` | 품목별 '말로 한 배출 요령' 카드 19개(근거 청크 표시), 공문서 말투 → 말하는 말투 변환, 인식 상태별 문장 조립 |
| `eval_folder.py` | 사진 폴더(재질별)로 분리배출 인식을 한꺼번에 평가: 정답률, 확신 오답률, 다시 요청 비율 |
| `recycling_assistant.py` | **`handle(text, frame, progress=None) -> dict`** |
| `run_recycling_demo.py` | 단독 시연 (미리보기 계속 켜짐, 실시간 재질 추정 표시) |
| `rstep0`~`rstep6_*.py`, `eval_recycling.py` | 단계별 확인, 시연 테스트 표 |
| `models/waste_mobilenet_v2_trashnet.pth`, `models/waste_mobilenet_v2_composite.pth` | 이 작업 공간 CPU에서 학습한 MobileNetV2 두 개 (TrashNet만 / 배경 합성). 기본은 둘의 앙상블. Colab 결과로 바꿔 끼울 수 있다 |
| `training/make_masks.py`, `training/export_trashbusters.py` | 배경 합성용 물체 마스크 생성, TrashBusters 내려받기 |
| `integration_example.py` | 팀 통합 예시: 카메라·리치를 한 번만 열고 질문에 따라 두 기능으로 분기 (STT·TTS 자리 표시) |

시각 인식 모듈(`camera.py`, `object_detection.py`, `vision_assistant.py`, `motions_stub.py`)을 그대로 재사용한다. YOLO 탐지기는 두 기능이 같은 객체를 공유하므로 메모리에 한 번만 올라간다.

## 설치 (설치 전 확인)

```powershell
uv pip install --python "C:\Python312\python.exe" scikit-learn pymupdf sentence-transformers
```

- `scikit-learn`: TF-IDF 검색, 데이터 분할, 평가 지표
- `pymupdf`: PDF 텍스트 추출
- `sentence-transformers`: 한국어 문장 임베딩. 첫 실행 때 `jhgan/ko-sroberta-multitask`(약 450MB)를 Hugging Face에서 받는다. 설치나 다운로드가 안 되면 자동으로 TF-IDF 검색으로 대신한다.
- Ollama: https://ollama.com 에서 Windows 앱 설치 후 모델 하나 이상 받기. 설치된 것 중 `qwen3.5:4b` → `gemma3:4b` → `exaone3.5:2.4b` 순서로 자동 선택한다(`answer_generator.PREFERRED_MODELS`). 고정하려면 `set RECYCLE_LLM=gemma3:4b` 또는 `--llm-model gemma3:4b`. 파이썬 패키지는 필요 없다(표준 라이브러리로 REST API 호출).
- 학습 그래프용 `matplotlib`은 Colab에만 있으면 된다.

## 실행 순서

| 단계 | 명령 | 확인할 것 |
|---|---|---|
| 0 환경 | `python rstep0_check_env.py` | 패키지, 모델 파일, PDF, Ollama 상태 |
| 1 분류 | `python rstep1_classifier_test.py` | 노란 사각형 영역의 재질 top-2. 초록 글씨 = 확신, 주황 = 애매 |
| 2 로직 | `python rstep2_logic_test.py` | 모두 PASS (카메라·모델·PDF·Ollama 없이 모든 분기 검사) |
| 3 PDF | (이미 해 둠) `python pdf_processor.py data\guide\재활용품_분리배출_가이드라인.pdf` | 청크 357개 (품목 64 + 품목 사전 293). 다시 만들 때만 실행 |
| 4 검색 | `python rag_retriever.py --build --eval --calibrate` | 임베딩 vs TF-IDF 정확도, 임베딩 기준 점수 제안 → `rag_retriever.py`의 `MIN_SCORE["embed"]`에 반영 |
| 5 LLM | `python rstep5_llm_test.py` (`--compare qwen3.5:4b,gemma3:4b`) | 질문 14개의 LLM 답과 카드 답, 검증 통과율, 응답 시간. 모델 비교표 → `outputs/llm_compare.csv` |
| 6 handle | `python rstep6_handle_test.py` | 예외 메시지, 3초 뒤 실제 판단 결과 |
| 시연 | `python run_recycling_demo.py` (`--countdown 3`, `--no-llm`, `--retriever tfidf`) | |
| 표 | `python eval_recycling.py 페트병` … `--summary` | 시연 테스트 표 |
| 사진 평가 | `python eval_folder.py --root data\webcam` | 찍어 둔 웹캠 사진 전체로 정답률·확신 오답률 |

가이드라인 PDF와 청크(`data/guide/guide_chunks.json`)는 zip에 들어 있다. 다른 가이드라인으로 바꿀 때는 PDF를 `data/guide/`에 넣고 `pdf_processor.py <PDF> --title ... --year ...`를 실행하면 제목 줄 기준 자동 분할로 청크를 만든다.

## 1. 데이터셋

- TrashNet 리사이즈 버전(6클래스 2,527장: paper 594, glass 501, plastic 482, metal 410, cardboard 403, trash 137)
- 클래스 비율을 유지해 train 70% / val 15% / test 15%로 나눈다(seed 42, `splits.json`에 파일 목록 저장).
- 흰 배경 사진과 웹캠 사진의 차이를 줄이기 위한 처리
  - 증강: RandomResizedCrop(0.4~1.0), 좌우·상하 뒤집기, 회전 ±25°, 밝기·대비·채도·색조, 가우시안 블러, 흑백, RandomErasing(손가락 가림 흉내)
  - 추론 때 화면 전체가 아니라 YOLO 물체 박스(+15% 여백)를 잘라 분류한다. 박스가 없으면 가운데 60% 정사각형
  - trash 클래스 가중치 3.07(빈도의 역수) + label smoothing 0.1
- 웹캠 테스트셋: `collect_images.py`로 클래스당 15~20장. 분류기가 보는 영역을 그대로 저장하므로 평가 조건과 실제 시연 조건이 같다.
- 웹캠 정확도가 낮으면 웹캠 사진 50%를 학습에 추가(4배 반복)해 미세조정하고, 나머지 50%로 전후를 비교한다(노트북 6번 셀).

## 2. 학습 결과

### 이 작업 공간에서 학습한 MobileNetV2 (`models/waste_mobilenet_v2_trashnet.pth`, TrashNet만)

CPU 2코어로 12에폭(28.4분)을 학습했다. 이 작업 공간에서는 torchvision 가중치 서버가 막혀 있어서, GitHub(d-li14/mobilenetv2.pytorch)에 공개된 같은 구조의 ImageNet 사전학습 가중치(top-1 72.2%)를 torchvision 구조에 맞춰 옮겨 썼다. 레몬·개코원숭이·축구공 사진을 정확히 맞혀 정상 가중치임을 확인했다. Colab에서는 torchvision 공식 가중치를 자동으로 받는다.

| 항목 | 값 |
|---|---|
| 검증 정확도 (최고) | 0.881 |
| **테스트 정확도** | **0.895** (n=380) |
| 테스트 macro F1 | 0.887 |
| CPU 추론 | 20.5 ms/장 (이 작업 공간 기준, 자르기·전처리 포함 약 20 ms) |
| 모델 크기 / 파라미터 | 9.2 MB / 2.23M |
| 웹캠 정확도 | 미측정. `collect_images.py`로 찍은 뒤 측정 |

| 클래스 | precision | recall | F1 | 장수 |
|---|---|---|---|---|
| cardboard | 0.946 | 0.883 | 0.914 | 60 |
| glass | 0.945 | 0.908 | 0.926 | 76 |
| metal | 0.792 | 0.984 | 0.878 | 62 |
| paper | 0.949 | 0.831 | 0.886 | 89 |
| plastic | 0.940 | 0.863 | 0.900 | 73 |
| trash | 0.690 | 1.000 | 0.816 | 20 |

- trash는 재현율 1.0, 정밀도 0.69: 클래스 가중치 때문에 애매한 종이·플라스틱을 trash로 보는 쪽으로 기운다. trash 안내는 원래 "재활용이 어려운 품목일 수 있어요"로 조심스럽게 말하므로, 놓치는 것보다 이쪽이 안전하다.
- 종이 → 금속·trash, 플라스틱 → 금속 혼동이 가장 많다(`training/results/mobilenet_v2/confusion_test.png`).
- 학습 곡선: `training/results/mobilenet_v2/history.png`. 검증 손실이 학습 손실보다 낮은 건, 학습에만 강한 증강·label smoothing·dropout이 들어가서 생기는 정상 현상이다.

### ResNet18과 비교 (Colab에서 할 일)

`training/train_model.ipynb`를 Colab GPU에서 실행하면 ResNet18과 MobileNetV2를 15에폭씩 학습하고 비교표(정확도, macro F1, trash recall, 웹캠 정확도, CPU 시간, 크기)를 만든다. 최종 모델은 웹캠 정확도와 CPU 추론 속도로 고른다. ResNet18을 고르면 `waste_resnet18.pth`를 `models/`에 넣고 `--weights waste_resnet18.pth`로 실행한다.

| 모델 | 테스트 정확도 | macro F1 | 웹캠 정확도 | CPU ms/장 | 크기 MB |
|---|---|---|---|---|---|
| MobileNetV2 (작업 공간 CPU, 12에폭) | 0.895 | 0.887 | | 20.5 | 9.2 |
| ResNet18 (Colab) | | | | | |
| MobileNetV2 (Colab) | | | | | |
| 선택 모델 + 웹캠 미세조정 | | | | | |

## 3. 품목 추정 규칙 (`item_rules.py`)

| YOLO | 재질 | 품목 | 가이드 품목 |
|---|---|---|---|
| bottle, plastic bottle, (확장) plastic water bottle … | plastic | 페트병 | 페트병 |
| (확장) soju bottle, beer bottle | glass | 소주병·맥주병 (보증금 안내) | 유리병류 |
| bottle, glass bottle, (확장) wine bottle, glass jar | glass | 유리병 | 유리병류 |
| cup, paper cup | paper | 종이컵 | 종이팩·종이컵 |
| cup, paper cup, tumbler, mug | plastic | 플라스틱 컵 | 플라스틱류 |
| can | metal | 캔 | 금속캔 |
| milk carton | (무관) | 종이팩 | 종이팩·종이컵 |
| snack bag, plastic bag | (무관) | 비닐류 | 비닐류 |
| cardboard box, (확장) corrugated cardboard, egg carton | (무관) | 종이 상자 | 종이류 |
| (확장) plastic container, takeout food container, shampoo bottle … | (무관) | 그 이름 (배달 용기, 샴푸 통 …) | 플라스틱류 |
| (확장) styrofoam / receipt / tissue | (무관) | 스티로폼 / 영수증 / 휴지 | 발포합성수지 / 종이류 FAQ |
| (없음 또는 규칙 밖) | 재질만 | 재질별 기본 품목 | |

(확장) = YOLOE 확장 어휘 이름. 신뢰도 0.8 이상일 때만 품목 이름으로 쓴다 (7장).

재질 무관 규칙은 TrashNet에 없는 재질(비닐, 종이팩)을 YOLO 생활용품 어휘로 보완한다. 예를 들어 과자 봉지는 CNN이 trash로 분류해도 비닐류로 안내한다(지시서의 "과자 봉지는 비닐류" 요구).

## 4. RAG (환경부 「재활용품 분리배출 가이드라인」)

- 자료: `data/guide/재활용품_분리배출_가이드라인.pdf` (36쪽, 환경부). 표지에 발행 연도가 없어 PDF 생성일(2018-08-30) 기준으로 2018로 기록했다. 출처는 `data["source"]`에 `{"title", "publisher", "year", "file"}`로 들어간다.
- 텍스트 추출 확인: 1·35·36쪽은 그림뿐(텍스트 없음). 품목 페이지는 그림 라벨이 본문 사이에 끼고, 10쪽은 페트병·플라스틱·비닐이 한 페이지에 섞여 있어 제목 줄 자동 분할로는 다른 품목 문장이 섞였다. 그래서 이 문서 전용 생성기(`guide_profile_moe2018.py`)로 구조에 맞춰 원문 그대로 뽑는다. `pdf_processor.py`가 이 문서를 자동으로 알아본다.

| 출처 | 청크 | 내용 |
|---|---|---|
| 13~15쪽 세부요령 표 | 13 | 행 하나 = 청크 하나. 배출방법·해당품목·비해당품목 (가장 정돈된 근거) |
| 6·7·9·11쪽 품목 페이지 | 6 | 표에 없는 비해당 품목, 빈용기보증금, 스티로폼 생활 팁 |
| 5·12·16·19·20쪽 | 9 | 기타: 의류, 폐식용유, 형광등, 건전지, 폐가전, 유해폐기물, 불연성, 아이스팩 |
| 27쪽 부록 머리말 | 1 | "재활용이 어려운 폐기물로서 쓰레기종량제 봉투로 배출", 혼합 재질 분리 원칙 (trash 안내 근거) |
| 21~25쪽 FAQ | 35 | 문답 하나 = 청크 하나 (질문 키워드로 품목 분류) |
| 28~34쪽 부록 품목 사전 | 293 | 품목 하나 = 청크 하나. 유사도 검색이 아니라 **품목 이름으로 직접 찾는다** |

  - 품목 사전은 두 단 표라 읽는 순서로 뽑으면 단이 섞인다. 표 가로선으로 행을 나누고 단어 x좌표로 품목/구분/배출방법 칸을 나눴다. 품목 칸까지 가로지르는 선만 품목 경계로 써서, '컵: 대상 : 도자기·유리 컵 → 불연성 / 대상 : 플라스틱컵 → 플라스틱'처럼 재질별로 나뉜 항목도 한 품목으로 묶인다.
  - PDF에서 딸려 온 제어 문자, 여러 종류의 하이픈을 정리했다. 원문 오타(종투, 대형페기물 등)는 근거 데이터에는 그대로 두고 말할 때만 고친다.
- 검색: 품목 검색어(한국어 키워드)로 추정 품목 청크에서 먼저 찾고, 기준 미달이면 전체에서 찾는다. 페트병은 세부요령 표에서 '합성수지류(PET…)'에 들어 있어 플라스틱류 청크도 같은 품목으로 인정한다.
- 근거 선택: 1위가 세부요령 표면 그것만, FAQ면 FAQ 답 + 같은 품목 세부요령 표, 그 밖이면 1위만. 한 페이지에 여러 품목이 섞인 청크에서 다른 품목 문장을 가져오지 않기 위해서다.
- 규칙표에 없는 물체(휴대폰, 마스크, 칫솔, 가위, 우산, 건전지, 전구, 노트북 …)는 YOLO 한국어 이름으로 품목 사전을 찾아 안내한다(YOLO 신뢰도 0.5 이상). 이름이 다르면 `item_rules.DICT_ALIASES`에서 맞춘다(휴대폰 → 휴대전화).
- 기준 점수: TF-IDF는 실제 가이드라인으로 `--calibrate`를 돌려 정했다. 규칙 검색어의 같은 품목 1위 점수는 최저 0.289(평균 0.374), 관련 없는 검색어는 최고 0.129 → 기준 0.2, 다른 품목 청크면 0.32. 임베딩 기준(0.35 / 0.5)은 PC에서 `python rag_retriever.py --calibrate`로 정해야 한다(아래).
- 인덱스: `data/guide/index_embed.npy`, `index_tfidf.pkl`. 청크가 바뀌거나 파일을 못 읽으면 자동으로 다시 만든다.

### 검색 정확도 (TF-IDF, 실제 가이드라인)

`python rag_retriever.py --eval`: 품목별 질문 19개 top-1 19/19 (페트병, 유리병, 유리잔, 캔, 부탄가스, 종이 상자, 신문·책, 우유팩, 종이컵, 플라스틱 컵, 샴푸 용기, 비닐, 에어캡, 스티로폼, 고철, 건전지, 형광등, 의약품). 임베딩 결과는 PC에서 같은 명령으로 비교해 이 표에 추가한다.

### 답변 예시 (LLM 없이 카드·말투 변환만, 실제 가이드라인 근거)

| 질문 / 인식 | 근거 | 리치 답변 |
|---|---|---|
| 병 + 플라스틱 → 페트병 | 세부요령 p.14, FAQ p.23 | 페트병은 플라스틱류로 분리배출하면 돼요. 안을 비우고 물로 한 번 헹궈 주세요. 라벨이랑 뚜껑은 되도록 떼어서 따로 버려 주세요. |
| "페트병 라벨은 떼야 돼?" | FAQ p.23 | 페트병 라벨이랑 뚜껑은 되도록 분리해서 따로 버려 주세요. 페트병은 플라스틱류로 분리배출하면 돼요. 안을 비우고 물로 한 번 헹궈 주세요. |
| "소주병 어떻게 버려?" | FAQ p.22, p.6 | 소주병은 보증금 대상이라 마트 같은 소매점에 반납하면 보증금을 돌려받을 수 있어요. 무인회수기가 있으면 거기에 넣어도 돼요. … |
| "깨진 유리컵 어떻게 버려?" | FAQ p.22 | 깨진 유리는 재활용이 안 돼서 종량제 봉투에 버려야 해요. 다치지 않게 신문지에 잘 싸서 버려 주세요. |
| "우유팩 어떻게 버려?" | 세부요령 p.15 | 우유팩은 종이팩 전용수거함에 버려 주세요. 안을 비우고 헹군 다음 말려서 납작하게 눌러 주세요. … |
| 컵, 재질 반반 | 세부요령 p.15 | 확실하진 않지만 종이컵 같아요. 그렇다면 종이류로 분리배출하면 돼요. 안을 비우고 물로 헹궈서 깨끗한 상태로 버려 주세요. |
| 물건 모름 + 금속 확실 | 세부요령 p.13 | 금속으로 된 물건 같아요. 캔류로 분리배출하면 돼요. 안을 비우고 물로 한 번 헹궈 주세요. |
| trash | 부록 p.27 | 재활용이 어려운 물건 같아요. 종량제 봉투에 버려 주세요. 여러 재질이 섞여 있으면 되도록 재질별로 나눠서 분리배출해 주세요. |
| "이 빗 어떻게 버려?" (품목 사전) | p.29 | 빗은 재질에 맞게 버리되 나무 빗 같은 건 종량제 봉투에 버려 주세요. |
| "피자박스 어떻게 버려?" (품목 사전) | p.33 | 피자박스의 경우 기름에 오염된 내부 종이는 종량제 봉투에 버려 주세요. |

v5까지는 같은 근거를 "페트병은 이렇게 버려요. 페트병 라벨, 뚜껑은 가급적 분리해서 별도 배출해 주세요. 내용물을 비우고 물로 헹구는 등 이물질을 제거하여 배출해 주세요."처럼 원문 그대로 읽었다.

## 5. 답변 생성 (v6에서 다시 만듦)

예전 RAG 챗봇과 같은 구조로 바꿨다: 검색한 근거를 주고 LLM이 문장을 새로 만든다. 다만 로봇이 소리 내어 말하는 답이라 검증과 대체 경로를 둔다.

1. **LLM** (`/api/chat`): 시스템 프롬프트로 '리치' 말투(해요체, 2~3문장, 110자 안쪽, 공문서 말투 금지, 지어내지 않기)를 정하고, 예시 대화 3쌍(확실함 / 확실하지 않음 / 품목 사전)을 보여 준 뒤 실제 입력을 넣는다. 입력에는 **사용자의 실제 질문**, 인식 상태, 핵심 요령(말투를 바꾼 문장), 가이드 원문과 쪽수가 들어간다. 그래서 "라벨은 떼야 돼?"에는 라벨 이야기부터 한다. qwen 계열의 생각 출력(think)은 끄고, 모델을 30분 동안 메모리에 유지하며, 시작할 때 미리 불러 둔다.
2. **검증** (`check_answer`): 근거에 없는 배출 장소(주민센터·약국·반납·대형폐기물 …)나 숫자, 종량제 품목을 분리배출하라는 말, 영어, 다른 품목 이름으로 시작하는 답, 근거와 겹치는 요령(비우기·헹구기·라벨·뚜껑·종량제 …)이 하나도 없는 답은 버린다. v5의 "글자 2-gram 30% 겹침" 검사는 원문을 거의 베껴야 통과해서 LLM 답도 딱딱해지는 원인이었다.
3. **대체 경로** (Ollama 꺼짐·시간 초과·검증 탈락): `answer_cards.py`의 카드 19개(페트병, 소주병, 깨진 유리, 종이팩, 스프레이, 건전지, 형광등, 의약품 …)로 답하고, 카드가 없는 품목은 가이드 문장을 말투만 바꿔서 답한다. 카드마다 근거 청크 id를 적어 두었고 근거에 없는 장소·숫자는 넣지 않았다. 이 경로만으로도 시연이 된다 (`--card`로 항상 이 경로).
4. 인식 상태별 첫마디: 확실함 "○○은 …", 확실하지 않음 "확실하진 않지만 ○○ 같아요.", 재질만 앎 "플라스틱으로 된 물건 같아요.", 재활용 어려움 "재활용이 어려운 물건 같아요." LLM이 빠뜨리면 코드가 앞에 붙인다.
5. 후처리: 마크다운·기호·괄호 제거, 되묻는 문장("더 궁금한 거 있어요?")·같은 문장 반복 제거, 최대 3문장.
6. LLM 교체: 음성 대화 담당의 LLM 함수를 `answer_generator.set_llm(fn)`으로 끼우면 같은 프롬프트(한 덩어리 문자열)로 그 LLM을 쓴다.

## 6. 웹캠에서 안 되던 문제와 대응 (v5)

실제 웹캠 화면(손에 든 애플사이다 페트병, 나무 빗)으로 원인을 확인했다.

| 문제 | 원인 | 대응 |
|---|---|---|
| 페트병인데 "두 가지 재질이 섞여 있거나…"로 안내 포기 | YOLO는 병 0.90으로 맞혔지만 CNN이 종이 0.37 / 플라스틱 0.18. 흰 배경 사진(TrashNet)으로만 배워서 노란 라벨 붙은 실제 병을 종이로 봄 | **물체별 재질 사전확률 결합** (아래). 같은 화면이 플라스틱 0.67 → 페트병 안내 |
| 빗을 "테니스 라켓 0.51"로 인식 | COCO·확장 어휘 모두 빗을 못 찾음 | 손에 들 가능성이 낮은 클래스는 0.7 이상 요구 → "정확하게 인식하지 못했어요". 대신 **질문에 이름을 말하면**("이 빗 어떻게 버려?") 품목 사전으로 안내 |
| 재질이 섞인 물건은 안 되는 것처럼 들림 | 애매하면 단정하지 말라는 조건을 "두 가지 재질이 섞여 있거나…" 한 문장으로 처리 | 상황을 나눴다 (아래 표). 혼합 재질은 가이드라인 부록 27쪽의 "구성 성분을 분리한 후 재질별로 분리 배출" 원칙으로 안내 |

### 물체별 재질 사전확률 결합 (`item_rules.MATERIAL_PRIOR`, `fuse_material`)

최종 재질 확률 ∝ CNN 확률 × 물체별 사전확률. 병이면 플라스틱 0.6 / 유리 0.3 / 금속 0.1, 컵이면 종이 0.45 / 플라스틱 0.4 / 유리 0.1 / 금속 0.05 등. 물체를 모르면 CNN 그대로. CNN이 유리를 확신하는 소주병(유리 0.9 이상)은 결합해도 유리로 남는다. 미리보기 아래에 "재질 추정: 플라스틱 0.67 ← CNN 종이 0.37"처럼 두 값이 함께 나온다.

### 판단 순서

1. 질문 속 물건 이름 (페트병, 소주병, 우유팩, 택배 박스 … 또는 품목 사전 293개 이름. "이거"처럼 이름이 없으면 건너뜀). 카메라가 없어도 답한다
2. 카메라: YOLO 물체(투표) → 규칙표 물체면 재질 결합 → 규칙표 밖 물체면 품목 사전(휴대폰, 마스크 …)
3. 재질 확신도에 따라 아래 표

| 상황 | 리치 답변 | motion | status |
|---|---|---|---|
| 카메라 없음 / 너무 어두움 | 시각 인식과 같은 문구 | tilt | no_camera / too_dark |
| 물체를 알고 재질 확실 (결합 1위 ≥ 0.5, 1·2위 차 ≥ 0.15) | "페트병은 플라스틱류로 분리배출하면 돼요. …" | nod | ok |
| 물체를 알지만 재질 애매 | "확실하진 않지만 종이컵 같아요. 그렇다면 …" | tilt | uncertain |
| 물체를 모르고 재질 확실 (CNN 1위 ≥ 0.6, 차 ≥ 0.25) | "금속으로 된 물건 같아요. 캔류로 …" (물건 이름을 단정하지 않음) | nod | ok |
| 물체를 모르고 두 재질이 비슷 (2위 ≥ 0.25) | "여러 재질이 섞인 물건 같아요. 되도록 재질별로 나눠서 각각 분리배출해 주세요. 나누기 어려우면 종량제 봉투에 버려 주세요." (27쪽) | tilt | mixed |
| 물체를 모르고 전부 낮음 | "뭔지 잘 모르겠어요. 물건을 화면 가운데에 가까이 보여 주시거나, 이름을 말해 주시면 버리는 방법을 알려 드릴게요." | tilt | unclear |
| trash | "재활용이 어려운 물건 같아요."로 시작, 일반쓰레기라고 단정하지 않음 | nod | ok |
| 검색 점수 기준 미달 | 가이드에서 정확한 방법을 찾지 못했어요. 물건 이름을 말해 주시면 다시 찾아볼게요. | tilt | no_guide |

### CNN 자체 개선: 배경 합성 학습

`training/make_masks.py`로 TrashNet 물체를 GrabCut으로 오려(2,527장 중 2,432장), 학습 때 60~70% 확률로 다양한 배경 위에 무작위 크기·위치로 붙인다(`train_waste.py --mask-dir --bg-dir`).
평가는 학습에 쓰지 않은 배경 8장 위에 테스트셋 380장을 합성한 셋으로 했다.

| 모델 (MobileNetV2, 작업 공간 CPU) | TrashNet 테스트 (흰 배경) | 합성 테스트 (학습에 없던 배경) | 실제 페트병 화면 (병 사전확률 결합 후) |
|---|---|---|---|
| TrashNet만 12에폭 (`_trashnet`) | **0.895** | 0.524 | 플라스틱 0.67 (정답) |
| 위 모델 + 배경 합성 8에폭 미세조정 | 0.855 | 0.587 | 플라스틱 0.66 (정답) |
| ImageNet에서 배경 합성 12에폭 (`_composite`) | 0.837 | **0.663** | 유리 0.47 (오답: 투명 페트병을 유리로 봄) |
| **기본값: `_composite` + `_trashnet` 앙상블 (확률 평균)** | 0.863 | 0.608 | 플라스틱 0.57 (정답) |

- 실제 사진은 한 장뿐이라 결론으로 삼기 어렵다. 합성 테스트에서는 배경 합성 모델이 확실히 낫지만 실제 투명 페트병에서 틀려서, 두 모델의 확률을 평균 내는 앙상블을 기본으로 했다(CNN 두 번, 1장 약 40ms).
- 합성 테스트 클래스별 재현율(배경 합성 모델): 골판지 0.62, 유리 0.61, 금속 0.77, 종이 0.67, 플라스틱 0.63, trash 0.75. 결과 그림: `training/results/mobilenet_v2_composite/`
- 실행 옵션: `--weights waste_mobilenet_v2_trashnet.pth`(하나만), `--weights a.pth,b.pth`(앙상블)

배경 합성만으로는 한계가 있다. 시연 환경 정확도를 실제로 올리려면 아래 둘 중 하나가 필요하다.
- **웹캠 사진으로 미세조정 (가장 효과적, PC에서 가능):** `collect_images.py`로 클래스당 15~20장 → 아래 명령
- **Colab에서 TrashBusters/combined 추가 학습:** 노트북 4~5번 셀. MIT, 6클래스 29,849장, 실제 환경 사진(`real_world`) 포함. 원본 중 Garbage Classification V2는 논문에 CC BY 4.0. TrashNet 사진이 일부 들어 있어 TrashNet 테스트 정확도는 다소 낙관적일 수 있음

```powershell
# PC에서 웹캠 사진으로 미세조정 (TrashNet 원본이 필요: 한 번만 받는다)
git clone --depth 1 https://github.com/garythung/trashnet.git C:\reachy-mini\trashnet
Expand-Archive C:\reachy-mini\trashnet\data\dataset-resized.zip -DestinationPath C:\reachy-mini\trashnet\data -Force
cd C:\reachy-mini\reachy_vision
python training\train_waste.py --data C:\reachy-mini\trashnet\data\dataset-resized --arch mobilenet_v2 --epochs 4 --init models\waste_mobilenet_v2_composite.pth --webcam data\webcam --webcam-train-frac 0.5 --tag webcam_ft --out runs
# 결과 runs\mobilenet_v2_webcam_ft\waste_mobilenet_v2.pth 를 models\waste_mobilenet_v2_webcam.pth 로 복사한 뒤
# python run_recycling_demo.py --weights waste_mobilenet_v2_webcam.pth,waste_mobilenet_v2_trashnet.pth
# (학습 전후 웹캠 정확도가 출력된다)
```

## 7. 물체 인식을 넓히고, 믿을 만큼만 믿기 (v6)

COCO(80종)에 없는 물건은 YOLOE 확장 어휘로 찾는다. v6에서 분리배출 물건 37개(페트병, 소주병, 맥주병, 유리병, 배달 용기, 샴푸 통, 신문지, 영수증, 골판지, 스티로폼, 휴지, 빗 …)를 더해 130종으로 늘렸다 (`household_vocab.py`, 모델 `yoloe_household.pt` / `_s.pt` 다시 생성).

그런데 쓰레기 사진으로 재 보니 **YOLOE 이름은 자주 틀린다**. 실제 페트병 화면을 nano 모델은 "소주병 0.92"라고 했고(small은 "투명 페트병 0.67"), 구겨진 종이를 "랩", 유리병을 "스티로폼"이라고 하는 경우가 많았다. 이름을 그대로 믿게 하면 확실하다며 틀린 안내가 오히려 늘었다. 그래서 확장 어휘 이름은 **신뢰도 0.8 이상일 때만** 품목 이름으로 쓰고, 그보다 낮으면 물체 위치(자르기)에만 쓴다. 이름은 COCO(병·컵·책 …)와 재질 CNN이 정한다.

평가: `eval_folder.py`, 분리배출 handle() 전체 (YOLO → CNN → 결합 → 규칙 → 검색 → 카드). 정답 = 안내한 최종 재질이 폴더 재질과 같음.

| 설정 | TrashNet 테스트 380장: 정답률 / 확신 오답 | 합성 테스트 170장(학습에 없던 배경): 정답률 / 확신 오답 |
|---|---|---|
| v5 (확장 어휘 93종, 이름을 그대로 믿음) | 88.4% / 6.1% | 75.0% / 12.4% |
| 확장 어휘 130종, 이름을 그대로 믿음 | 81.8% / 11.1% | 62.2% / 21.2% |
| 130종, 신뢰도 0.6 이상만 믿음 | 88.6% / 7.1% | 75.5% / 12.9% |
| **130종, 0.8 이상만 믿음 (기본값)** | **94.0% / 3.7%** | **82.6% / 8.8%** |

- 대가: 확실하지 않을 때 다시 보여 달라고 하거나(unclear) 혼합 재질 원칙으로 안내하는(mixed) 비율이 늘었다. 합성 테스트 기준 안내 53%, 다시 요청 25%, 혼합 22%. 틀린 안내보다 "이름을 말해 주시면 알려 드릴게요"가 낫다고 봤다.
- 병·컵을 COCO가 찾은 뒤 YOLOE로 더 구체적인 이름(페트병/소주병/유리병)을 붙이는 방법도 재 봤다. TrashNet에서 병 33개 중 21개만 맞아서(64%) 재질 CNN(약 86%)보다 못해 쓰지 않았다.
- 빗은 확장 어휘에 넣어도 실제 화면에서 nano·small 모두 찾지 못했다. 이름을 말하면("이 빗 어떻게 버려?") 품목 사전으로 바로 안내한다.
- 사진은 모두 쓰레기 근접 사진이라 실제 웹캠(손에 든 물건, 방 배경)과는 다르다. `collect_images.py`로 찍은 사진을 `eval_folder.py --root data\webcam`으로 같은 방식으로 잴 수 있다.
- 시각 인식 기능("뭐야?")은 확장 어휘 이름을 그대로 말하되, 신뢰도가 낮으면(COCO 0.6, 확장 0.7 미만) "컵 같아요."처럼 말한다.
- 더 정확하게(대신 느리게): `object_detection.EXT_MODEL = "yoloe_household_s.pt"`.

## 팀 통합

```python
import recycling_assistant as ra
ra.init()                                              # 시각 인식의 YOLO 탐지기도 함께 준비 (이미 있으면 공유)
play(ra.PRE_MOTION)                                    # thinking
result = ra.handle(text, recent_frames,                # 최근 1초 프레임 리스트 또는 1장
                   progress=lambda s: play(ra.SEARCH_MOTION) if s == "search" else None)
tts(result["speech"]); play(result["motion"]); play(ra.POST_MOTION)
```

- 라우팅 참고: `ra.is_recycling_question(text)` ("버려", "분리수거", "재활용" 등), `vision_assistant.is_vision_question(text)`.
- `data`: `status`(ok / uncertain / mixed / unclear / no_guide / no_camera / too_dark / model_error), `material`(top1·top2·확률·자르기 방식), `yolo`, `item`(품목·규칙·검색어), `retrieval`(방식·기준·상위 3개 청크의 품목·페이지·점수·본문 일부), `answer_source`(llm/template), `llm_error`, `source`(문서명·연도), `elapsed_ms`. `_`로 시작하는 키는 미리보기용 객체.

## 이번에 확인한 것 (작업 공간 검증)

v6 (말투·물체 인식)
- `rstep2_logic_test.py` 103개 통과: 말투 변환, 카드 19개 × 상태 3개에 공문서 말투가 없는지·3문장 150자 이내인지, 세부 질문(라벨)에 FAQ부터 답하는지, LLM 답 검증 9가지(정상 / 근거에 없는 장소 / 숫자 / 요령 없음 / 영어 / 종량제 품목을 분리배출 / '분리배출 대상이 아니라서'는 통과 / 다른 품목 / think 태그), 확장 어휘 신뢰도 분기
- 가짜 Ollama 채팅 서버로: 서버 꺼짐, 설치된 모델 중 자동 선택, 지정 모델 없음 안내, 'think' 옵션을 모르는 예전 Ollama(400) 재시도, 지어낸 답 거부, 2초 시간 초과 → 카드. 요청에 시스템 프롬프트·예시 3쌍·질문이 들어가는지
- 질문 37개(페트병, 라벨, 소주병, 깨진 유리, 부탄가스, 우유팩, 택배 박스, 과자 봉지, 영수증, 휴지, 빗, 우산, 피자박스, 노트북 …)의 답을 하나씩 읽고 어색한 것을 고쳤다 (예: '노트북'이 '노트'로 잡혀 종이류 안내 → 고침, '볼펜'을 '펜'으로 부르던 것, '피자박스는 … 종이는'처럼 주제어가 두 번 나오던 것)
- 보내 준 실제 화면 재생: 페트병 → "페트병은 플라스틱류로 분리배출하면 돼요. 안을 비우고 물로 한 번 헹궈 주세요. 라벨이랑 뚜껑은 되도록 떼어서 따로 버려 주세요." / 빗 → 다시 요청, "이 빗 어떻게 버려?" → 품목 사전 안내
- 7장 표의 사진 평가, 가짜 카메라·리치·Ollama로 run_recycling_demo와 integration_example 전체
- **확인하지 못한 것**: 실제 LLM(qwen3.5·gemma3) 답의 말투와 속도. 이 작업 공간에서는 Ollama 모델을 받을 수 없어 가짜 서버로 경로만 확인했다 → PC에서 `python rstep5_llm_test.py --compare qwen3.5:4b,gemma3:4b`. ko-sroberta 임베딩 검색, 실제 웹캠 정확도도 PC에서 확인 필요

v5까지
- `rstep2_logic_test.py` 70개 항목 통과: 품목 규칙, 자르기, TTS 후처리, 근거 이탈·다른 품목 답변 거부, LLM 실패·시간 초과 → 템플릿, handle()의 모든 분기
- 추론 전처리가 학습 평가 전처리와 380장 모두 같은 확률을 낸다 (처음엔 OpenCV 크기 조절로 1%p 떨어져서 torchvision으로 통일)
- 합성 장면(테스트셋 사진을 실제 배경 사진에 붙인 640×480 프레임 48장)으로 YOLO + 분류 + 검색 + 템플릿까지 handle() 전체 실행. 결과 데이터가 JSON으로 변환되는지도 확인
  - 이 과정에서 두 문제를 찾아 고쳤다: 배경 물체(버스 등) 박스를 잘라 분류하던 것 → 규칙표 물체 우선, 그 외는 화면 가운데에 클 때만. 확장 어휘의 "과자 봉지" 오탐이 CNN의 금속 0.96을 덮어쓰던 것 → CNN이 다른 재질을 0.7 이상 확신하면 YOLO 우선 규칙을 적용하지 않음
- 가짜 Ollama 서버(같은 REST 형식)로 상태 확인, 모델 없음, 정상 응답, 시간 초과, 서버 오류를 확인. `--llm-model` 변경이 무시되던 버그를 고쳤다
- 가짜 카메라·리치로 run_recycling_demo 전체: 동작 순서 thinking → antenna_wiggle → nod → look_front, LLM 실패 시 템플릿으로 계속
- 웹캠 평가 전용 모드, 웹캠 사진 50% 추가 미세조정 경로, collect_images, eval_recycling, rstep0·1·6, integration_example 실행
- 실제 가이드라인 PDF로 청크 생성, 검색(TF-IDF 19/19), 기준 점수 보정, 품목별 템플릿·사전 답변, 합성 장면 48장 handle() 전체(40장 안내, 8장 재질 애매로 재요청), 가짜 카메라·리치·Ollama 시연까지 확인
  - 이 과정에서 고친 것: 금속캔 검색어가 '알루미늄 호일은 별도 배출' FAQ를 찾던 것, 플라스틱 검색어 점수 미달, 전구를 형광등으로 안내하던 것(→ 품목 사전 '백열전구: 불연성'), 템플릿이 FAQ 질문까지 읽던 것, 한 페이지에 섞인 다른 품목 문장을 가져오던 것, '-한다' 끝맺음, PDF 제어 문자
- 확인하지 못한 것: ko-sroberta 임베딩 검색(이 작업 공간에서 Hugging Face 차단. 코드 경로만 가짜 인코더로 확인 → PC에서 `--eval --calibrate`), 실제 gemma3:4b 답변 품질과 속도, 실제 웹캠 정확도

## 자주 나는 오류와 해결

| 증상 | 해결 |
|---|---|
| `분류 모델 파일이 없습니다` | `models/`에 `waste_mobilenet_v2_composite.pth`, `waste_mobilenet_v2_trashnet.pth`가 있는지. Colab 결과를 쓰면 `--weights waste_resnet18.pth` |
| `guide_chunks.json 가 없습니다` | PDF를 `data/guide/`에 넣고 `pdf_processor.py` 실행 |
| `임베딩 검색을 쓸 수 없어 TF-IDF로 대신합니다` | `sentence-transformers` 미설치 또는 모델 다운로드 실패(네트워크). 한 번 받아 두면 이후에는 오프라인으로 된다 |
| `Ollama 서버에 연결할 수 없습니다` | 작업 표시줄에서 Ollama 앱이 켜져 있는지. 시연은 템플릿 답변으로 계속된다 |
| `모델 ○○이 없습니다` | `ollama pull ○○` 또는 `--llm-model`을 설치된 모델로 (`ollama list`로 확인) |
| 첫 질문 답이 카드로 나옴 (TimeoutError) | 시작할 때 모델을 미리 불러 두지만, CPU만 있는 PC에서는 1분 넘게 걸릴 수 있다. 시연 전에 `rstep5_llm_test.py`를 한 번 돌려 두거나 `answer_generator.LLM_TIMEOUT`을 늘린다. 4b가 느리면 `--llm-model gemma3:1b`, 아예 `--card` |
| LLM 답이 자주 카드로 바뀜 (`llm_error`) | `rstep5_llm_test.py --compare`로 탈락 이유를 본다. 모델을 바꾸거나, 이유가 '근거에 없는 배출 장소'면 그 장소가 정말 가이드에 있는지 확인 |
| PDF 텍스트가 깨짐·비어 있음 | 표·이미지로 된 페이지. `guide_pages.txt`로 확인하고 `page_map.json`으로 품목을 지정하거나, 해당 페이지 내용을 `guide_chunks.json`에 직접 보정 |
| 재질이 계속 애매함 / 틀림 | 물체를 화면 가운데에 크게, 손으로 덜 가리게. 질문에 이름을 넣으면("이 페트병 어떻게 버려?") 확실하다. 근본적으로는 웹캠 사진으로 미세조정(6장 마지막 명령) |
| 모르는 물건(빗 등)을 인식 못 함 | COCO·확장 어휘에 없는 물건. "이 빗 어떻게 버려?"처럼 이름을 말하면 품목 사전(293개)으로 안내 |
