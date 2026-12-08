# Reachy Mini — 자취생활 도우미

## 주요 기능

| 기능 | 설명 | 음성 명령 예시 |
| --- | --- | --- |
| 날씨 | 지역별 단기예보, 기온, 강수확률, 옷차림 및 우산 추천 | 오늘 서울 날씨 알려줘 |
| 객체 인식 | 웹캠 영상에서 생활용품의 이름 인식 | 이거 뭐야? |
| 분리배출 | 물건 인식 및 품목별 분리배출 안내 | 분리수거 도와줘 / 페트병 어떻게 버려? |
| 레시피 | 보유 재료 기반 메뉴 추천, 레시피 선택 및 단계별 조리 안내 | 레시피 알려줘 |
| 일반 대화 | 로컬 LLM 기반 한국어 대화 | 너는 누구야? |

요리 기능은 대화 상태를 유지하며 공감·격려·축하 등의 감정 유형을 반환합니다.
현재 통합 실행에서는 기본 말하기 및 대기 자세를 적용하고, 감정 유형과 비전 추천 동작은 터미널에 출력합니다.

## 기술 스택

| 분야 | 기술 |
| --- | --- |
| 개발 환경 | Python 3.12, Windows, PowerShell |
| 로봇 및 시뮬레이션 | Reachy Mini SDK 1.15.1, MuJoCo |
| STT | NAVER Cloud CLOVA Speech, sounddevice |
| TTS | pyttsx3, Windows SAPI5 |
| 자연어 처리 | Ollama, Qwen3.5 4B (`qwen3.5:4b`) |
| 날씨 및 위치 | 기상청 단기예보 API, Kakao Local API |
| 컴퓨터 비전 | OpenCV, Ultralytics YOLO11s, YOLOE, PyTorch |
| 레시피 | 식품안전나라 COOKRCP01, 재료 벡터의 코사인 유사도 |
| 분리배출 지식 | 환경부 분리배출 가이드라인, 품목사전 및 품목별 규칙 |

## 시스템 구조

```mermaid
flowchart TD
    A[사용자 음성] --> B[CLOVA Speech STT]
    B --> C[main.py / 의도 분류]
    C --> D[날씨 서비스]
    C --> E[객체 인식 및 분리배출 서비스]
    C --> F[레시피 서비스]
    C --> G[Ollama 일반 대화]
    D --> H[답변 생성]
    E --> H
    F --> H
    G --> H
    H --> I[pyttsx3 음성 출력]
    H --> J[Reachy Mini 기본 동작]
```

### 기능별 처리 방식

- **날씨**: Ollama로 지역명을 추출하고, Kakao Local API에서 얻은 위·경도를 기상청 격자 좌표로 변환합니다. 기상청 단기예보 중 현재 시각 이후 가장 가까운 예보를 조회합니다.
- **분리배출**: 음성 안내가 끝나면 웹캠을 실행합니다. 최근 프레임을 이용해 등록 물건 인식 또는 YOLO 기반 인식을 수행하며, 품목별 배출 지침을 검색합니다. 인식이 완료되면 웹캠을 종료합니다. 이름을 직접 지정하는 질문은 카메라 없이 처리할 수 있습니다.
- **레시피**: 사용자가 말한 재료와 레시피의 재료 벡터를 비교하여 메뉴를 추천합니다. 메뉴 선택 이후 다음 단계, 반복, 재료 확인 등의 명령을 처리합니다.

## 프로젝트 구조

```text
reachy-integration/
├── main.py                     # 통합 실행 및 서비스 제어
├── core/
│   ├── llm.py                  # Ollama 대화·의도 분류·지역 추출
│   └── router.py               # 기능별 요청 분기
├── speech/
│   ├── stt.py                  # CLOVA Speech 음성 인식
│   └── tts.py                  # Windows SAPI5 음성 합성
├── robot/
│   └── motion.py               # 머리·안테나 기본 동작
├── services/
│   ├── wheather.py             # 기상청 날씨 조회
│   ├── vision_service.py       # 웹캠 및 비전 서비스 통합
│   └── recipe_service.py       # 레시피 서비스 통합
├── utils/
│   └── regions.py              # 지역 검색 및 격자 좌표 변환
├── reachy_recipe/
│   ├── dialogue.py             # 대화 상태 및 감정 처리
│   ├── recipes.py              # 레시피 검색·추천
│   ├── gestures.py             # 독립 레시피 모듈 감정별 동작
│   ├── download.py             # 전체 레시피 데이터 다운로드
│   └── data/sample.csv         # 샘플 레시피
├── reachy_vision/
│   ├── camera.py               # 웹캠 제어
│   ├── demo.py                 # 프레임 및 미리보기
│   ├── demo_service.py         # 통합 비전 추론
│   ├── object_detection.py     # 객체 탐지
│   ├── item_classifier.py      # 등록 물건 인식
│   ├── container_head.py        # 용기 세부 분류
│   ├── suji_guide.py            # 분리배출 지식 검색
│   ├── waste_classifier.py     # 별도 재질 분류 모듈
│   ├── models/                 # 모델 가중치
│   ├── data/guide/             # 분리배출 가이드 데이터
│   ├── tools/                  # 등록·평가·데이터 처리
│   ├── training/               # 재질 분류 학습 코드
│   └── docs/                   # 개발 및 검증 기록
├── tests/
├── test_reachy.py
├── test_vision.py
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

## 설치 및 실행

### 1. 준비 사항

- Windows PC, Python 3.12
- 마이크, 스피커, 웹캠
- Ollama 설치 및 실행
- CLOVA Speech, 기상청 단기예보, Kakao Local API 이용 권한
- `reachy_vision/models/`의 모델 가중치와 `reachy_vision/data/guide/` 데이터

### 2. 가상환경 및 라이브러리 설치

프로젝트 최상위 폴더에서 PowerShell로 실행합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Ollama 모델 준비

Ollama가 실행 중인지 확인하고 모델을 내려받습니다.

```powershell
ollama pull qwen3.5:4b
ollama list
```

### 4. 환경변수 설정

프로젝트 최상위 폴더에 `.env` 파일을 생성합니다.

```dotenv
CLOVA_INVOKE_URL=your_clova_invoke_url
CLOVA_SECRET_KEY=your_clova_secret_key
WEATHER_API_KEY=your_weather_api_key
KAKAO_REST_API_KEY=your_kakao_rest_api_key
WEATHER_REGION=서울
```

`WEATHER_REGION`은 지역을 지정하지 않았을 때 사용하는 기본 지역입니다.
API 키가 포함된 `.env`는 GitHub에 업로드하지 않습니다.

### 5. Reachy Mini 시뮬레이터 실행

PowerShell 터미널 1:

```powershell
.\.venv\Scripts\Activate.ps1
reachy-mini-daemon --sim --no-media
```

### 6. 통합 프로그램 실행

PowerShell 터미널 2:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

시작 시 비전 모델을 미리 준비하고 Reachy Mini에 연결합니다.
음성 명령 대기 메시지가 나오면 질문합니다. 웹캠은 비전 요청이 있을 때만 실행됩니다.

## 사용 예시

### 날씨 정보

```text
사용자: 오늘 서울 날씨 알려줘.
리치: 서울의 기온, 날씨, 강수확률과 추천 옷차림을 안내합니다.
```

### 분리수거

```text
사용자: 분리수거 도와줘.
리치: 네, 알겠습니다. 분리배출할 물건을 웹캠에 비춰주세요.
[웹캠 실행 → 물건을 비춤 → Space → 인식 → 웹캠 종료]
리치: 인식 결과에 맞는 분리배출 방법을 안내합니다.
```

| 키 | 동작 |
| --- | --- |
| Space | 음성으로 요청한 인식 작업 실행 |
| R | 분리배출 안내 실행 |
| Q / Esc | 웹캠 종료 및 음성 명령 대기로 복귀 |

### 레시피

```text
사용자: 레시피 알려줘.
리치: 냉장고에 어떤 재료가 있나요?
사용자: 계란이랑 양파 있어.
리치: 보유 재료로 만들 수 있는 요리를 추천합니다.
사용자: 1번.
사용자: 다음.
사용자: 다시.
사용자: 요리하기 너무 힘들어.
사용자: 완성했어.
```

요리 안내를 중단하려면 `레시피 종료` 또는 `요리 종료`라고 말합니다.
전체 프로그램 종료는 `종료` 또는 `Ctrl+C`를 사용합니다.

## 레시피 데이터 확장 (선택)

기본적으로 `reachy_recipe/data/sample.csv`를 사용할 수 있습니다.
식품안전나라 COOKRCP01의 전체 레시피를 사용하려면 API 키를 PowerShell 환경변수에 설정하고 다운로드합니다.

```powershell
$env:FOODSAFETY_API_KEY = "your_foodsafety_api_key"
python -m reachy_recipe download
```

`data/recipes.csv`가 존재하면 통합 프로그램이 샘플 대신 해당 파일을 자동으로 사용합니다.

## 기능별 테스트

```powershell
# 레시피 단위 테스트
python -m unittest discover -s tests -v

# Reachy Mini 연결 및 동작 테스트 (데몬 실행 필요)
python test_reachy.py

# 객체 인식 테스트 (웹캠 필요)
python test_vision.py
```