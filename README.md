# Reachy Mini 한국어 요리 도우미

냉장고에 있는 재료를 말하면 식품안전나라 레시피 중 재료가 겹치는 메뉴를 최대 3개 추천합니다. 번호나 요리 이름을 고르면 1단계를 읽고, “다음”이라고 할 때마다 다음 단계 하나를 읽습니다.

## 텍스트로 바로 실행

프로젝트 폴더에서 Python 3.11 이상으로 실행합니다.

```bash
python -m reachy_recipe run --sample
```

공개 샘플 5건이 포함되어 있습니다. “계란이랑 양파 있어” → “2번이요” → “다음”을 입력해 보세요. 추가 명령은 “다시 읽어 줘”, “재료 알려 줘”, “다른 레시피”, “종료”입니다.

## 식품안전나라 전체 CSV 준비

[식품안전나라 COOKRCP01](https://www.foodsafetykorea.go.kr/api/newDatasetDetail.do?svc_no=COOKRCP01)에서 이용 신청 후 발급받은 키를 환경 변수 `FOODSAFETY_API_KEY`에 설정합니다. 프로젝트 폴더에서 한 번 실행하면 API의 전체 페이지를 받아 건수와 일련번호를 확인한 후 `data/recipes.csv`에 저장합니다.

```bash
python -m reachy_recipe download
python -m reachy_recipe run
```

COOKRCP01 필드명을 가진 CSV가 이미 있으면 `python -m reachy_recipe run --csv 경로/recipes.csv`로 사용합니다. 앱은 실행할 때 CSV를 읽고 레시피별 재료 멀티핫 벡터를 준비합니다. 사용자 재료와 코사인 유사도를 계산해 가장 가까운 후보를 찾습니다. 검색과 조리 단계는 로컬에서 처리합니다. “달걀”과 “계란”처럼 자주 쓰는 표현은 같은 재료로 처리하며, 추가 재료 안내에는 물·소금 같은 기본 양념을 생략합니다. “재료 알려 줘”라고 하면 원본 재료와 분량을 읽습니다.

## Reachy Mini 마이크와 스피커 사용

Reachy Mini 데몬을 시작하고 로봇을 깨운 상태에서 실행합니다. Linux에는 [Reachy Mini SDK의 GStreamer 설치 안내](https://huggingface.co/docs/reachy_mini/SDK/gstreamer-installation)를 적용합니다. 음성 모드는 OpenAI의 한국어 음성 인식과 음성 합성을 사용합니다. 사용할 OpenAI API 키를 같은 터미널의 환경 변수 `OPENAI_API_KEY`에 설정합니다.

```bash
python -m pip install '.[voice]'
python -m reachy_recipe run --voice
```

다른 컴퓨터에서 데몬에 연결할 때는 `--host <로봇 IP 또는 호스트명>`을 추가합니다. 데몬 이름을 바꿨다면 `--robot-name <이름>`도 지정합니다. 샘플 데이터로 음성 기능을 확인하려면 `--sample`을 함께 사용합니다. Reachy가 답을 읽은 뒤 “듣는 중…”이 표시되면 말하면 됩니다. 말이 자주 누락되면 `--mic-threshold 0.012`, 주변 소리에 자주 반응하면 `--mic-threshold 0.03`으로 조절할 수 있습니다.

키보드로 입력하면서 실기기나 시뮬레이터의 동작을 확인하려면 다음을 실행합니다.

```bash
python -m pip install '.[robot]'
python -m reachy_recipe run --sample --robot
```

로봇 없이 SDK 연결을 확인하려면 별도 터미널에서 `reachy-mini-daemon --mockup-sim --headless --no-media`로 모의 데몬을 실행합니다.

| 대화 예시 | Reachy Mini 동작 |
| --- | --- |
| 추천 결과, “고마워” | 안테나 흔들기 |
| “잘 모르겠어” | 고개 갸우뚱하기 |
| “어려워”, “속상해” | 천천히 끄덕이기 |
| “완성했어”, 조리 안내 완료 | 몸통을 좌우로 돌리고 안테나 올리기 |

동작은 한국어 표현과 대화 상태에 따라 선택되며 중립 자세로 돌아옵니다.

## 검증

```bash
python -m unittest discover -s tests -v
```

프로젝트 설치

프로젝트 폴더에서 가상환경을 생성하고 패키지를 설치합니다.

python -m venv .venv

가상환경 활성화 후 기본 패키지를 설치합니다.

python -m pip install -e .

음성 기능 사용 시 추가 설치:

python -m pip install -e ".[voice]"

로봇 제스처 기능 사용 시 추가 설치:

python -m pip install -e ".[robot]"

API 키 발급

1. 식품안전나라 API

식품안전나라 API 키 발급 https://www.foodsafetykorea.go.kr/api/newDatasetDetail.do?svc_no=COOKRCP01
환경 변수 FOODSAFETY_API_KEY에 설정

2. OpenAI API

API 키 발급 후 환경 변수 OPENAI_API_KEY에 설정